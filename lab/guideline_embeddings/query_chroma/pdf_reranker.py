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
        self.collections = get_collections(self.client)
        self.embedder = self._load_embedder_safe(self.model_id)
    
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
    
    def expanded_search(self, query: str) -> List[Tuple[str, str, float]]:
        """Step 1: Search expanded collection for top K PDFs.
        
        Returns:
            List of (pdf_id, title, similarity_score) tuples
        """
        print(f"🔹 Step 1: Expanded search (top {self.k_expanded} PDFs)")
        
        query_embedding = embed_query(self.embedder, query)
        
        # Search expanded collection
        results = search_one_section(
            self.collections['expanded'],
            query_embedding,
            k=self.k_expanded
        )
        
        hits = flatten_result('expanded', results)
        
        candidates = []
        for hit in hits:
            pdf_id = self._get_pdf_id(hit['metadata'])
            title = self._get_pdf_title(hit['metadata'])
            similarity = self._distance_to_similarity(hit['distance'])
            candidates.append((pdf_id, title, similarity))
            print(f"  📄 {pdf_id}: {similarity:.4f}")
        
        return candidates
    
    def chunk_search(self, query: str, candidates: List[Tuple[str, str, float]]) -> Dict[str, Dict[str, Any]]:
        """Step 2: Search chunks for each candidate PDF.
        
        Returns:
            Dict mapping pdf_id to chunk metrics
        """
        print(f"\n🔹 Step 2: Chunk search ({self.n_chunks} chunks per PDF)")
        
        query_embedding = embed_query(self.embedder, query)
        chunk_metrics = {}
        
        for pdf_id, title, expanded_score in candidates:
            print(f"  📄 Processing {pdf_id}...")
            
            # Search chunks for this specific PDF
            chunk_results = search_one_section(
                self.collections['chunks'],
                query_embedding,
                k=self.n_chunks,
                pdf_name_filter=pdf_id
            )
            
            # Also search tables for this PDF
            table_results = search_one_section(
                self.collections['tables'],
                query_embedding,
                k=self.n_chunks,
                pdf_name_filter=pdf_id
            )
            
            # Combine chunk and table results
            chunk_hits = flatten_result('chunks', chunk_results)
            table_hits = flatten_result('tables', table_results)
            all_hits = chunk_hits + table_hits
            
            # Sort by distance and take top N
            all_hits = sorted(all_hits, key=lambda x: x['distance'])[:self.n_chunks]
            
            if all_hits:
                similarities = [self._distance_to_similarity(hit['distance']) for hit in all_hits]
                num_hits = len(all_hits)
                avg_chunk_score = np.mean(similarities)
                max_chunk_score = max(similarities)
                
                # Count table/diagram hits
                table_diagram_hits = sum(
                    1 for hit in all_hits 
                    if self._is_table_or_diagram(hit['metadata']) or hit['section'] == 'tables'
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
                'hits': all_hits  # Keep for debugging
            }
            
            print(f"    Hits: {num_hits}, Avg: {avg_chunk_score:.4f}, Max: {max_chunk_score:.4f}, Tables: {table_diagram_hits}")
        
        return chunk_metrics
    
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
        
        # Step 1: Expanded search
        candidates = self.expanded_search(query)
        
        if not candidates:
            print("❌ No candidates found in expanded search")
            return []
        
        # Step 2: Chunk search
        chunk_metrics = self.chunk_search(query, candidates)
        
        # Steps 3-4: Normalize and score
        final_results = self.normalize_and_score(chunk_metrics)
        
        return final_results
    
    def save_results(self, results: List[PDFMetrics], output_dir: str, query: str) -> Tuple[str, str]:
        """Save results to JSON and CSV files.
        
        Returns:
            Tuple of (json_path, csv_path)
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Sanitize query for filename
        safe_query = "".join(c if c.isalnum() or c in (' ', '-', '_') else '' for c in query)
        safe_query = safe_query.replace(' ', '_')[:50]
        
        # JSON output
        json_path = os.path.join(output_dir, f"reranked_pdfs_{safe_query}.json")
        json_data = {
            'query': query,
            'config': {
                'k_expanded': self.k_expanded,
                'n_chunks': self.n_chunks,
                'weights': self.weights
            },
            'results': [result.to_dict() for result in results]
        }
        
        with open(json_path, 'w') as f:
            json.dump(json_data, f, indent=2)
        
        # CSV output
        csv_path = os.path.join(output_dir, f"reranked_pdfs_{safe_query}.csv")
        if results:
            fieldnames = list(results[0].to_dict().keys())
            with open(csv_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for result in results:
                    writer.writerow(result.to_dict())
        
        return json_path, csv_path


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
    query = "Liposomal amphotericin B treatment for leishmaniasis"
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
    
    CHROMA_DIR = f"{REPO_PATH}/data/clinical_guidelines/guideline_emb/second_try/chroma_db"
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
    
