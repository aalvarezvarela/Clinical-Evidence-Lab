#!/usr/bin/env python3
"""
PDF Document-Level Reranker

This script re-ranks PDFs at the document level using both:
1. Expanded document representations (one vector per PDF)
2. Passage-level evidence (chunks and tables)

The goal is to identify which PDFs are most relevant overall, not just the best passages.
"""

import csv
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Import minimal helpers from existing query_chroma.py
from query_chroma import (
    REPO_PATH,
    embed_query,
    flatten_result,
    get_client,
    get_collections,
    load_embedder,
    search_one_section,
)
from sentence_transformers import SentenceTransformer


@dataclass
class PDFMetrics:
    """Container for PDF-level metrics."""
    pdf_id: str
    title: str
    expanded_score: float
    num_hits: int
    avg_chunk_score: float
    max_chunk_score: float
    table_diagram_hits: int
    final_score: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON/CSV output."""
        return {
            'pdf_id': self.pdf_id,
            'title': self.title,
            'expanded_score': self.expanded_score,
            'num_hits': self.num_hits,
            'avg_chunk_score': self.avg_chunk_score,
            'max_chunk_score': self.max_chunk_score,
            'table_diagram_hits': self.table_diagram_hits,
            'final_score': self.final_score
        }


class PDFReranker:
    """Document-level PDF reranker using expanded + chunk evidence."""
    
    def __init__(
        self, 
        chroma_dir: str,
        model_id: str = 'Qwen/Qwen3-Embedding-0.6B',
        k_expanded: int = 5,
        n_chunks: int = 20,
        weights: Optional[Dict[str, float]] = None
    ):
        """Initialize the reranker.
        
        Args:
            chroma_dir: Path to Chroma database
            model_id: Sentence transformer model ID
            k_expanded: Number of top PDFs from expanded search
            n_chunks: Number of chunks to retrieve per PDF
            weights: Scoring weights dict with keys: alpha, beta, gamma, delta, epsilon
        """
        self.chroma_dir = chroma_dir
        self.model_id = model_id
        self.k_expanded = k_expanded
        self.n_chunks = n_chunks
        
        # Default weights
        default_weights = {
            'alpha': 0.40,    # expanded_score weight
            'beta': 0.20,     # num_hits weight
            'gamma': 0.25,    # avg_chunk_score weight
            'delta': 0.10,    # max_chunk_score weight
            'epsilon': 0.05   # table_diagram_hits weight
        }
        self.weights = {**default_weights, **(weights or {})}
        
        # Initialize components
        self.client = get_client(self.chroma_dir)
        self.collections = self._get_collections_with_diagrams(self.client)
        self.embedder = self._load_embedder_safe(self.model_id)
    
    def _get_collections_with_diagrams(self, client):
        """Get collections including diagrams collection."""
        collections = get_collections(client)
        # Add diagrams collection if it exists, otherwise it will be created
        try:
            collections['diagrams'] = client.get_or_create_collection(
                name="guidelines_diagrams", 
                metadata={"hnsw:space": "cosine"}
            )
        except Exception as e:
            print(f"⚠️  Could not create/access diagrams collection: {e}")
            collections['diagrams'] = None
        return collections
    
    def _load_embedder_safe(self, model_id: str) -> SentenceTransformer:
        """Load embedder with CPU fallback for memory issues."""
        import torch
        try:
            # Try to load normally (will use GPU if available and if there's memory)
            return load_embedder(model_id)
        except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
            if "CUDA" in str(e) or "out of memory" in str(e).lower():
                print(f"⚠️  CUDA memory issue, falling back to CPU: {e}")
                # Force CPU usage
                import os
                os.environ['CUDA_VISIBLE_DEVICES'] = ''
                return SentenceTransformer(model_id, device='cpu')
            else:
                raise e
    
    def _distance_to_similarity(self, distance: float) -> float:
        """Convert cosine distance to similarity score."""
        return 1.0 - distance
    
    def _is_table_or_diagram(self, metadata: Dict[str, Any]) -> bool:
        """Check if a chunk represents a table or diagram."""
        section = metadata.get('section', '').lower()
        content_type = metadata.get('content_type', '').lower()
        
        # Check various indicators for tables/diagrams
        table_indicators = ['table', 'figure', 'diagram', 'chart', 'graph']
        return (
            section in table_indicators or
            any(indicator in content_type for indicator in table_indicators) or
            any(indicator in metadata.get('type', '').lower() for indicator in table_indicators)
        )
    
    def _get_pdf_id(self, metadata: Dict[str, Any]) -> str:
        """Extract PDF ID from metadata."""
        return metadata.get('pdf_name', metadata.get('pdf_id', 'unknown'))
    
    def _get_pdf_title(self, metadata: Dict[str, Any]) -> str:
        """Extract PDF title from metadata."""
        return metadata.get('title', metadata.get('pdf_title', self._get_pdf_id(metadata)))
    
    def _normalize_metrics(self, values: List[float]) -> List[float]:
        """Min-max normalize values to [0,1] range, robust to tiny ranges."""
        if not values or len(values) <= 1:
            return [1.0] * len(values)
        
        min_val = min(values)
        max_val = max(values)
        
        # Handle case where all values are the same
        if abs(max_val - min_val) < 1e-9:
            return [1.0] * len(values)
        
        return [(v - min_val) / (max_val - min_val) for v in values]
    
    def full_text_search(self, query: str, max_number = 10) -> List[Tuple[str, str, float]]:
        """Step 1: Search expanded collection with dynamic candidate selection based on score drop-offs.
        
        Strategy:
        1. Get top 10 results from expanded search
        2. Select candidates based on score drop-offs:
           - If 1st to 2nd drop > 20%, select only 1st
           - Otherwise, continue until 20% drop from #1 or 30% drop from #4
           - Maximum of 10 candidates
        
        Returns:
            List of (pdf_id, title, similarity_score) tuples
        """
        print(f"🔹 Step 1: Dynamic expanded search (adaptive candidate selection)")
        
        query_embedding = embed_query(self.embedder, query)
        
        # Search expanded collection for top 10 results
        results = search_one_section(
            self.collections['expanded'],
            query_embedding,
            k=max_number  # Always get top max_number first
        )
        
        hits = flatten_result('expanded', results)
        
        # Convert to candidates with similarity scores
        all_candidates = []
        for hit in hits:
            pdf_id = self._get_pdf_id(hit['metadata'])
            title = self._get_pdf_title(hit['metadata'])
            similarity = self._distance_to_similarity(hit['distance'])
            all_candidates.append((pdf_id, title, similarity))
        
        if not all_candidates:
            print("  ❌ No candidates found")
            return []
        
        # Apply dynamic selection strategy
        selected_candidates = self._apply_dynamic_selection(all_candidates)
        
        # Print results
        print(f"  � Selected {len(selected_candidates)} candidates from {len(all_candidates)} total:")
        for i, (pdf_id, title, similarity) in enumerate(selected_candidates, 1):
            print(f"    {i}. �📄 {pdf_id}: {similarity:.4f}")
        
        return selected_candidates
    
    def _apply_dynamic_selection(
        self,
        candidates: List[Tuple[str, str, float]],
        *,
        drop_prev_pct: float = 20.0,
        drop_top_pct: float = 30.0,
        debug: bool = True,
    ) -> List[Tuple[str, str, float]]:
        """
        Select candidates based on relative score drops.

        Rules:
        - Always include the first (top) candidate.
        - For each subsequent candidate i:
            include if (drop vs previous) < drop_prev_pct  OR  (drop vs top) < drop_top_pct
            Otherwise stop selection.
        - Cap selection at max_candidates.

        Args:
            candidates: List of (id, title, score) sorted by score descending.
            drop_prev_pct: Max allowed % drop vs previous candidate.
            drop_top_pct: Max allowed % drop vs top candidate.
            max_candidates: Upper bound on number of returned items.
            debug: If True, print simple diagnostics.

        Returns:
            List of selected candidates.
        """
        if not candidates:
            return []
        if len(candidates) == 1:
            return candidates

        # Ensure sorted by score desc just in case
        candidates = sorted(candidates, key=lambda c: c[2], reverse=True)
        selected = [candidates[0]]
        top_score = candidates[0][2]

        if debug:
            print(f"Top score: {top_score:.4f}")

        # Guard against zero / negative top score; if non-positive, only use prev-based rule
        use_top_rule = top_score > 0

        for i in range(1, len(candidates)):
            prev_score = candidates[i - 1][2]
            curr_score = candidates[i][2]

            # Avoid division by zero for prev rule
            can_eval_prev = prev_score > 0
            drop_vs_prev = ((prev_score - curr_score) / prev_score * 100) if can_eval_prev else float("inf")
            drop_vs_top = ((top_score - curr_score) / top_score * 100) if use_top_rule else float("inf")

            include = (drop_vs_prev <= drop_prev_pct) and (use_top_rule and drop_vs_top <= drop_top_pct)

            if debug:
                print(
                    f"#{i+1}: score={curr_score:.4f} | "
                    f"drop_prev={drop_vs_prev if drop_vs_prev!=float('inf') else 'NA'}% | "
                    f"drop_top={drop_vs_top if drop_vs_top!=float('inf') else 'NA'}% | "
                    f"include={include}"
                )

            if not include:
                break

            selected.append(candidates[i])

        if debug:
            print(f"Selected {len(selected)} / {len(candidates)}")

        return selected

    def chunk_search(self, query: str, candidates: List[Tuple[str, str, float]]) -> Dict[str, Dict[str, Any]]:
        """Step 2: Search chunks, tables, and diagrams globally to find best pieces and discover new PDFs.
        
        Strategy:
        1. Search ALL chunks/tables/diagrams without PDF filtering
        2. Get top 20 best pieces globally
        3. Extract PDF names from these pieces
        4. Add any newly discovered PDFs to candidates
        5. Then compute metrics for all PDFs (original + discovered)
        
        Returns:
            Dict mapping pdf_id to chunk metrics
        """
        print(f"\n🔹 Step 2: Global multi-collection search (top 20 pieces globally)")
        
        query_embedding = embed_query(self.embedder, query)
        
        # Step 1: Get top pieces globally across all collections
        all_global_hits = []
        
        # Search chunks globally (no PDF filter)
        if self.collections['chunks']:
            chunk_results = search_one_section(
                self.collections['chunks'],
                query_embedding,
                k=50,  # Get more to ensure we have good coverage
                pdf_name_filter=None  # No filtering!
            )
            chunk_hits = flatten_result('chunks', chunk_results)
            all_global_hits.extend(chunk_hits)
            print(f"  📝 Found {len(chunk_hits)} chunk hits globally")
        
        # Search tables globally
        if self.collections['tables']:
            table_results = search_one_section(
                self.collections['tables'],
                query_embedding,
                k=50,  # Get more to ensure we have good coverage
                pdf_name_filter=None  # No filtering!
            )
            table_hits = flatten_result('tables', table_results)
            all_global_hits.extend(table_hits)
            print(f"  📊 Found {len(table_hits)} table hits globally")
        
        # Search diagrams globally
        if self.collections['diagrams']:
            diagram_results = search_one_section(
                self.collections['diagrams'],
                query_embedding,
                k=50,  # Get more to ensure we have good coverage
                pdf_name_filter=None  # No filtering!
            )
            diagram_hits = flatten_result('diagrams', diagram_results)
            all_global_hits.extend(diagram_hits)
            print(f"  🎨 Found {len(diagram_hits)} diagram hits globally")
        
        # Step 2: Get top 20 pieces globally
        all_global_hits = sorted(all_global_hits, key=lambda x: x['distance'])[:20]
        
        # Step 3: Extract PDF names from top pieces
        discovered_pdfs = set()
        original_candidate_pdfs = {candidate[0] for candidate in candidates}
        
        for hit in all_global_hits:
            pdf_id = self._get_pdf_id(hit['metadata'])
            discovered_pdfs.add(pdf_id)
        
        # Step 4: Find newly discovered PDFs
        new_pdfs = discovered_pdfs - original_candidate_pdfs
        
        if new_pdfs:
            print(f"  🔍 Discovered {len(new_pdfs)} new PDFs from global search:")
            for pdf_id in sorted(new_pdfs):
                print(f"    📄 {pdf_id}")
            
            # Add new PDFs to candidates (we'll need to get their expanded scores)
            updated_candidates = list(candidates)  # Copy original candidates
            
            # For new PDFs, we need to get their expanded scores
            for pdf_id in new_pdfs:
                # Find the title from the global hits
                title = "Unknown Title"
                for hit in all_global_hits:
                    if self._get_pdf_id(hit['metadata']) == pdf_id:
                        title = self._get_pdf_title(hit['metadata'])
                        break
                
                # Get expanded score for this PDF
                expanded_score = self._get_expanded_score_for_pdf(query_embedding, pdf_id)
                updated_candidates.append((pdf_id, title, expanded_score))
                print(f"    📄 {pdf_id}: expanded_score={expanded_score:.4f}")
        else:
            print(f"  ✅ No new PDFs discovered (all top pieces from known candidates)")
            updated_candidates = candidates
        
        # Step 5: Now compute metrics for all PDFs (original + discovered)
        print(f"\n  📊 Computing metrics for {len(updated_candidates)} total PDFs:")
        
        chunk_metrics = {}
        
        for pdf_id, title, expanded_score in updated_candidates:
            print(f"  📄 Processing {pdf_id}...")
            
            # Get all hits for this specific PDF from our global search
            pdf_hits = [hit for hit in all_global_hits if self._get_pdf_id(hit['metadata']) == pdf_id]
            
            # If no hits in global top 20, search specifically for this PDF
            if not pdf_hits:
                pdf_hits = self._search_pdf_specifically(query_embedding, pdf_id)
            
            if pdf_hits:
                similarities = [self._distance_to_similarity(hit['distance']) for hit in pdf_hits]
                num_hits = len(pdf_hits)
                avg_chunk_score = np.mean(similarities)
                max_chunk_score = max(similarities)
                
                # Count table/diagram hits
                table_diagram_hits = sum(
                    1 for hit in pdf_hits 
                    if (self._is_table_or_diagram(hit['metadata']) or 
                        hit['section'] in ['tables', 'diagrams'])
                )
            else:
                num_hits = 0
                avg_chunk_score = 0.0
                max_chunk_score = 0.0
                table_diagram_hits = 0
            
            chunk_metrics[pdf_id] = {
                'title': title,
                'expanded_score': expanded_score,
                'num_hits': num_hits,
                'avg_chunk_score': avg_chunk_score,
                'max_chunk_score': max_chunk_score,
                'table_diagram_hits': table_diagram_hits,
                'hits': pdf_hits  # Keep for debugging
            }
            
            # Show breakdown by collection type
            chunk_count = sum(1 for hit in pdf_hits if hit['section'] == 'chunks')
            table_count = sum(1 for hit in pdf_hits if hit['section'] == 'tables')
            diagram_count = sum(1 for hit in pdf_hits if hit['section'] == 'diagrams')
            
            print(f"    Total: {num_hits} (📝{chunk_count} chunks, 📊{table_count} tables, 🎨{diagram_count} diagrams)")
            print(f"    Scores - Avg: {avg_chunk_score:.4f}, Max: {max_chunk_score:.4f}, Visual: {table_diagram_hits}")
        
        return chunk_metrics
    
    def _get_expanded_score_for_pdf(self, query_embedding: List[float], pdf_id: str) -> float:
        """Get the expanded score for a specific PDF."""
        try:
            # Search expanded collection for this specific PDF
            results = search_one_section(
                self.collections['expanded'],
                query_embedding,
                k=1,
                pdf_name_filter=pdf_id
            )
            
            hits = flatten_result('expanded', results)
            if hits:
                return self._distance_to_similarity(hits[0]['distance'])
            else:
                print(f"    ⚠️ No expanded embedding found for {pdf_id}, using default score 0.0")
                return 0.0
                
        except Exception as e:
            print(f"    ⚠️ Error getting expanded score for {pdf_id}: {e}")
            return 0.0
    
    def _search_pdf_specifically(self, query_embedding: List[float], pdf_id: str) -> List[Dict[str, Any]]:
        """Search for a specific PDF across all collections."""
        pdf_hits = []
        
        # Search chunks for this PDF
        if self.collections['chunks']:
            chunk_results = search_one_section(
                self.collections['chunks'],
                query_embedding,
                k=self.n_chunks,
                pdf_name_filter=pdf_id
            )
            chunk_hits = flatten_result('chunks', chunk_results)
            pdf_hits.extend(chunk_hits)
        
        # Search tables for this PDF
        if self.collections['tables']:
            table_results = search_one_section(
                self.collections['tables'],
                query_embedding,
                k=self.n_chunks,
                pdf_name_filter=pdf_id
            )
            table_hits = flatten_result('tables', table_results)
            pdf_hits.extend(table_hits)
        
        # Search diagrams for this PDF
        if self.collections['diagrams']:
            diagram_results = search_one_section(
                self.collections['diagrams'],
                query_embedding,
                k=self.n_chunks,
                pdf_name_filter=pdf_id
            )
            diagram_hits = flatten_result('diagrams', diagram_results)
            pdf_hits.extend(diagram_hits)
        
        # Return top hits sorted by distance
        return sorted(pdf_hits, key=lambda x: x['distance'])[:self.n_chunks]
    
    def normalize_and_score(self, chunk_metrics: Dict[str, Dict[str, Any]]) -> List[PDFMetrics]:
        """Step 3-4: Normalize metrics and compute final scores.
        
        Returns:
            List of PDFMetrics sorted by final score (descending)
        """
        print(f"\n🔹 Step 3-4: Normalizing and scoring")
        
        if not chunk_metrics:
            return []
        
        pdf_ids = list(chunk_metrics.keys())
        
        # Extract raw values for normalization
        expanded_scores = [chunk_metrics[pid]['expanded_score'] for pid in pdf_ids]
        num_hits_values = [chunk_metrics[pid]['num_hits'] for pid in pdf_ids]
        avg_chunk_values = [chunk_metrics[pid]['avg_chunk_score'] for pid in pdf_ids]
        max_chunk_values = [chunk_metrics[pid]['max_chunk_score'] for pid in pdf_ids]
        table_diagram_values = [chunk_metrics[pid]['table_diagram_hits'] for pid in pdf_ids]
        
        # Normalize each metric
        expanded_norm = self._normalize_metrics(expanded_scores)
        num_hits_norm = self._normalize_metrics(num_hits_values)
        avg_chunk_norm = self._normalize_metrics(avg_chunk_values)
        max_chunk_norm = self._normalize_metrics(max_chunk_values)
        table_diagram_norm = self._normalize_metrics(table_diagram_values)
        
        print(f"  Weights: α={self.weights['alpha']:.2f}, β={self.weights['beta']:.2f}, γ={self.weights['gamma']:.2f}, δ={self.weights['delta']:.2f}, ε={self.weights['epsilon']:.2f}")
        
        # Compute final scores and create PDFMetrics objects
        pdf_metrics = []
        for i, pdf_id in enumerate(pdf_ids):
            metrics = chunk_metrics[pdf_id]
            
            final_score = (
                self.weights['alpha'] * expanded_norm[i] +
                self.weights['beta'] * num_hits_norm[i] +
                self.weights['gamma'] * avg_chunk_norm[i] +
                self.weights['delta'] * max_chunk_norm[i] +
                self.weights['epsilon'] * table_diagram_norm[i]
            )
            
            pdf_metric = PDFMetrics(
                pdf_id=pdf_id,
                title=metrics['title'],
                expanded_score=metrics['expanded_score'],
                num_hits=metrics['num_hits'],
                avg_chunk_score=metrics['avg_chunk_score'],
                max_chunk_score=metrics['max_chunk_score'],
                table_diagram_hits=metrics['table_diagram_hits'],
                final_score=final_score
            )
            
            pdf_metrics.append(pdf_metric)
            print(f"  📄 {pdf_id}: {final_score:.4f}")
        
        # Sort by final score (descending)
        pdf_metrics.sort(key=lambda x: x.final_score, reverse=True)
        return pdf_metrics
    
    def rerank(self, query: str) -> List[PDFMetrics]:
        """Main reranking pipeline.
        
        Args:
            query: User query string
            
        Returns:
            List of PDFMetrics sorted by relevance
        """
        print(f"🚀 PDF Document-Level Reranking")
        print(f"📊 Query: {query}")
        print(f"🔧 Config: K_expanded={self.k_expanded}, N_chunks={self.n_chunks}")
        
        # Step 1: Expanded Full text searchsearch
        candidates = self.full_text_search(query)
        
        if not candidates:
            print("❌ No candidates found in expanded search")
            return []
        
        # Step 2: Chunk search
        chunk_metrics = self.chunk_search(query, candidates)
        
        # Steps 3-4: Normalize and score
        final_results = self.normalize_and_score(chunk_metrics)
        
        return final_results
    
    


def print_results(results: List[PDFMetrics], query: str):
    """Pretty print the reranking results."""
    print(f"\n🎯 Final Results for: '{query}'")
    print("=" * 120)
    
    if not results:
        print("No results found.")
        return
    
    # Header
    print(f"{'Rank':<4} {'PDF ID':<30} {'Final Score':<12} {'Exp Score':<10} {'Hits':<6} {'Avg Chunk':<10} {'Max Chunk':<10} {'Tables':<8}")
    print("-" * 120)
    
    # Results
    for i, result in enumerate(results, 1):
        print(f"{i:<4} {result.pdf_id:<30} {result.final_score:<12.4f} {result.expanded_score:<10.4f} "
              f"{result.num_hits:<6} {result.avg_chunk_score:<10.4f} {result.max_chunk_score:<10.4f} {result.table_diagram_hits:<8}")
    
    print("=" * 120)


def rerank_pdfs_by_relevance(
    query: str,
    chroma_dir: str ,
    model_id: str = "Qwen/Qwen3-Embedding-0.6B",
    k_expanded: int = 5,
    n_chunks: int = 20,
    alpha: float = 0.40,
    beta: float = 0.20,
    gamma: float = 0.25,
    delta: float = 0.10,
    epsilon: float = 0.05,

    output_dir: str = './results',

    save_results: bool = False,
    print_output: bool = True
) -> List[PDFMetrics]:
    """
    Re-rank PDFs at document level using expanded + chunk evidence.
    
    Args:
        query: Search query string
        k_expanded: Number of top PDFs from expanded search (default: 5)
        n_chunks: Number of chunks to retrieve per PDF (default: 20)
        alpha: Weight for expanded score (default: 0.40)
        beta: Weight for num hits (default: 0.20)
        gamma: Weight for avg chunk score (default: 0.25)
        delta: Weight for max chunk score (default: 0.10)
        epsilon: Weight for table/diagram hits (default: 0.05)
        output_dir: Output directory for results (default: './results')
        chroma_dir: Chroma database directory
        model_id: Sentence transformer model ID
        save_results: Whether to save results to JSON and CSV files
        print_output: Whether to print results to console (default: True)
        
    Returns:
        List of PDFMetrics sorted by relevance score
        
    Raises:
        Exception: If reranking fails
    """
    # Validate weights sum (optional warning)
    weight_sum = alpha + beta + gamma + delta + epsilon
    if abs(weight_sum - 1.0) > 0.01:
        if print_output:
            print(f"⚠️  Warning: Weights sum to {weight_sum:.3f}, not 1.0")
    
    # Create reranker
    weights = {
        'alpha': alpha,
        'beta': beta,
        'gamma': gamma,
        'delta': delta,
        'epsilon': epsilon
    }
    
    reranker = PDFReranker(
        chroma_dir=chroma_dir,
        model_id=model_id,
        k_expanded=k_expanded,
        n_chunks=n_chunks,
        weights=weights
    )
    
    # Run reranking
    try:
        results = reranker.rerank(query)
        
        # Display results if requested
        if print_output:
            print_results(results, query)
        
        # Save results if requested
        if save_results and results:
            json_path, csv_path = reranker.save_results(results, output_dir, query)
            if print_output:
                print(f"\n💾 Results saved:")
                print(f"   JSON: {json_path}")
                print(f"   CSV:  {csv_path}")
        
        return results
        
    except Exception as e:
        if print_output:
            print(f"❌ Error during reranking: {e}")
        raise e


    
   


if __name__ == "__main__":
    import dotenv
    dotenv.load_dotenv()
    import os
    REPO_PATH = os.getenv("REPO_PATH", "../../")
    
    # Default parameters - configure these as needed
    query = """The workup to establish histology and stage before planning ampullary adenocarcinoma management includes pancreatic protocol CT scan of abdomen and pelvis, followed by EGD with side-viewing scope and biopsy.
"""
    k_expanded = 5
    n_chunks = 20
    alpha = 0.40
    beta = 0.20
    gamma = 0.25
    delta = 0.10
    epsilon = 0.05
    output_dir = './results'
    save_results = False
    print_output = True
    
    CHROMA_DIR = f"{REPO_PATH}/data/clinical_guidelines/guideline_emb/diagrams/chroma_db"
    MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
    
    # Run the PDF reranker with the configured parameters
    results = rerank_pdfs_by_relevance(
        query=query,
        k_expanded=k_expanded,
        n_chunks=n_chunks,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        delta=delta,
        epsilon=epsilon,
        output_dir=output_dir,
        chroma_dir=CHROMA_DIR,
        model_id=MODEL_ID,
        save_results=save_results,
        print_output=print_output
    )
    
    print(f"\n✅ Reranking completed successfully with {len(results)} results")
    
