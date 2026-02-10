#!/usr/bin/env python3
"""
PDF Document-Level Reranker

This script re-ranks PDFs at the document level using both:
1. Expanded document representations (one vector per PDF)
2. Passage-level evidence (chunks and tables)

The goal is to identify which PDFs are most relevant overall, not just the best passages.
"""
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Import minimal helpers from existing query_chroma.py
from .query_chroma import (
    embed_query,
    flatten_result,
    get_client,
    get_collections,
    load_embedder,
    search_one_section,
)
from .query_rerankers import rerank_guidelines_chunks
from .query_rerankers import (
    get_reranker_type_from_model,
    load_reranker_assets,
    release_reranker_assets,
)


def _normalize_verbose(verbose: Optional[int], default: int = 1) -> int:
    if verbose is None:
        return default
    try:
        value = int(verbose)
    except (TypeError, ValueError):
        return default
    return max(0, min(2, value))


def _vprint(verbose: int, level: int, *args, **kwargs) -> None:
    if verbose >= level:
        print(*args, **kwargs)


@dataclass
class PDFStats:
    """Container for PDF-level stats (no final scoring)."""
    pdf_id: str
    title: str
    expanded_score: float
    num_hits_in_expanded_list: int
    percentage_hits_in_expanded_list: float
    avg_chunk_score: float
    max_chunk_score: float
    table_diagram_hits: int
    combined_score: float  # Average of expanded_score and percentage_hits_in_expanded_list/100

    def to_dict(self) -> Dict[str, Any]:
        return {
            'pdf_id': self.pdf_id,
            'title': self.title,
            'expanded_score': self.expanded_score,
            'num_hits_in_expanded_list': self.num_hits_in_expanded_list,
            'percentage_hits_in_expanded_list': self.percentage_hits_in_expanded_list,
            'avg_chunk_score': self.avg_chunk_score,
            'max_chunk_score': self.max_chunk_score,
            'table_diagram_hits': self.table_diagram_hits,
            'combined_score': self.combined_score
        }


class PDFReranker:
    """Document-level PDF reranker using expanded + chunk evidence."""
    
    def __init__(
        self, 
        client: Any,
        k_expanded: int = 5,
        top_k_global_search: int = 50,
        top_k_discovery_threshold: int = 20,
        verbose: int = 1,
    ):
        """Initialize the reranker.
        
        Args:
            client: Pre-created Chroma client
            k_expanded: Number of top PDFs from expanded search
            top_k_global_search: Number of top pieces to retrieve globally for expanded list statistics
            top_k_discovery_threshold: Number of top pieces to use for PDF discovery
        """
        self.client = client
        self.k_expanded = k_expanded
        self.top_k_global_search = top_k_global_search
        self.top_k_discovery_threshold = top_k_discovery_threshold
        self.verbose = _normalize_verbose(verbose)
        
        # Initialize collections
        self.collections = self._get_collections_with_diagrams(self.client)

    def _log(self, level: int, *args, **kwargs) -> None:
        _vprint(self.verbose, level, *args, **kwargs)
    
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
            self._log(1, f"⚠️  Could not create/access diagrams collection: {e}")
            collections['diagrams'] = None
        return collections
    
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
    
    def full_text_search(self, query_embedding: List[float]) -> List[Tuple[str, str, float]]:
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
        self._log(2, "🔹 Step 1: Dynamic expanded search (adaptive candidate selection)")
        
        # Search expanded collection for top 10 results
        results = search_one_section(
            self.collections['expanded'],
            query_embedding,
            k=self.k_expanded  # Always get top max_number first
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
            self._log(1, "  ❌ No candidates found")
            return []
        
        # Apply dynamic selection strategy
        selected_candidates = self._apply_dynamic_selection(all_candidates)
        
        # Print results
        self._log(2, f"  Selected {len(selected_candidates)} candidates from {len(all_candidates)} total:")
        for i, (pdf_id, title, similarity) in enumerate(selected_candidates, 1):
            self._log(2, f"    {i}. 📄 {pdf_id}: {similarity:.4f}")
        
        return selected_candidates
    
    def _apply_dynamic_selection(
        self,
        candidates: List[Tuple[str, str, float]],
        *,
        drop_prev_pct: float = 20.0,
        drop_top_pct: float = 30.0,
        debug: bool = False,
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
            self._log(2, f"Top score: {top_score:.4f}")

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
                self._log(
                    2,
                    f"#{i+1}: score={curr_score:.4f} | "
                    f"drop_prev={drop_vs_prev if drop_vs_prev!=float('inf') else 'NA'}% | "
                    f"drop_top={drop_vs_top if drop_vs_top!=float('inf') else 'NA'}% | "
                    f"include={include}"
                )

            if not include:
                break

            selected.append(candidates[i])

        if debug:
            self._log(2, f"Selected {len(selected)} / {len(candidates)}")

        return selected

    def chunk_search(self, query: str, query_embedding: List[float], candidates: List[Tuple[str, str, float]], print_output: bool = False) -> Dict[str, Dict[str, Any]]:
        """Step 2: Search chunks, tables, and diagrams globally to find best pieces and discover new PDFs.
        
        Strategy:
        1. Search ALL chunks/tables/diagrams without PDF filtering
        2. Get top pieces globally for expanded list statistics and PDF discovery
        3. Extract PDF names from discovery pieces
        4. Add any newly discovered PDFs to candidates
        5. Then compute metrics for all PDFs (original + discovered)
        
        Returns:
            Dict mapping pdf_id to chunk metrics
        """
        if print_output:
            self._log(2, f"\n🔹 Step 2: Global multi-collection search (top {self.top_k_discovery_threshold} pieces for discovery, {self.top_k_global_search} for expanded list stats)")
        
        # Step 1: Get top pieces globally across all collections
        all_global_hits = []
        
        # Search chunks globally (no PDF filter)
        if self.collections['chunks']:
            chunk_results = search_one_section(
                self.collections['chunks'],
                query_embedding,
                k=self.top_k_global_search,  # Use configurable parameter
                pdf_name_filter=None  # No filtering!
            )
            chunk_hits = flatten_result('chunks', chunk_results)
            all_global_hits.extend(chunk_hits)
            if print_output:
                self._log(2, f"  📝 Found {len(chunk_hits)} chunk hits globally")
        
        # Search tables globally
        if self.collections['tables']:
            table_results = search_one_section(
                self.collections['tables'],
                query_embedding,
                k=self.top_k_global_search,  # Use configurable parameter
                pdf_name_filter=None  # No filtering!
            )
            table_hits = flatten_result('tables', table_results)
            all_global_hits.extend(table_hits)
            if print_output:
                self._log(2, f"  📊 Found {len(table_hits)} table hits globally")
        
        # Search diagrams globally
        if self.collections['diagrams']:
            diagram_results = search_one_section(
                self.collections['diagrams'],
                query_embedding,
                k=self.top_k_global_search,  # Use configurable parameter
                pdf_name_filter=None  # No filtering!
            )
            diagram_hits = flatten_result('diagrams', diagram_results)
            all_global_hits.extend(diagram_hits)
            if print_output:
                self._log(2, f"  🎨 Found {len(diagram_hits)} diagram hits globally")
        
        # Step 2: Get top pieces globally
        all_global_hits_sorted = sorted(all_global_hits, key=lambda x: x['distance'])
        expanded_list_hits = all_global_hits_sorted[:self.top_k_global_search]
        discovery_hits = all_global_hits_sorted[:self.top_k_discovery_threshold]
        
        # Step 3: Extract PDF names from discovery pieces (discovery set)
        discovered_pdfs = set()
        original_candidate_pdfs = {candidate[0] for candidate in candidates}

        for hit in discovery_hits:
            pdf_id = self._get_pdf_id(hit['metadata'])
            discovered_pdfs.add(pdf_id)
        # Step 4: Find newly discovered PDFs
        new_pdfs = discovered_pdfs - original_candidate_pdfs
        
        if new_pdfs:
            if print_output:
                self._log(2, f"  🔍 Discovered {len(new_pdfs)} new PDFs from global search:")
                for pdf_id in sorted(new_pdfs):
                    self._log(2, f"    📄 {pdf_id}")
            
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
                expanded_score = self._get_expanded_score_for_pdf(query_embedding, pdf_id, print_output)
                updated_candidates.append((pdf_id, title, expanded_score))
                if print_output:
                    self._log(2, f"    📄 {pdf_id}: expanded_score={expanded_score:.4f}")
        else:
            if print_output:
                self._log(2, "  ✅ No new PDFs discovered (all top pieces from known candidates)")
            updated_candidates = candidates
        
        # Step 5: Now compute metrics for all PDFs (original + discovered)
        if print_output:
            self._log(2, f"\n  📊 Computing metrics for {len(updated_candidates)} total PDFs:")
        
        chunk_metrics = {}
        
        for pdf_id, title, expanded_score in updated_candidates:
            if print_output:
                self._log(2, f"  📄 Processing {pdf_id}...")
            # Count how many of the expanded list hits belong to this PDF (for stats)
            expanded_list_hits_for_pdf = [hit for hit in expanded_list_hits if self._get_pdf_id(hit['metadata']) == pdf_id]
            num_hits_in_expanded_list = len(expanded_list_hits_for_pdf)
            percentage_hits_in_expanded_list = (num_hits_in_expanded_list / len(expanded_list_hits) * 100.0) if expanded_list_hits else 0.0

            # Get all hits for this specific PDF from our global search
            pdf_hits = [hit for hit in all_global_hits if self._get_pdf_id(hit['metadata']) == pdf_id]
            
            # If no hits in global discovery list, search specifically for this PDF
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
                'num_hits_in_expanded_list': num_hits_in_expanded_list,
                'percentage_hits_in_expanded_list': percentage_hits_in_expanded_list,
                'avg_chunk_score': avg_chunk_score,
                'max_chunk_score': max_chunk_score,
                'table_diagram_hits': table_diagram_hits,
                'hits': pdf_hits  # Keep for debugging
            }
                        
            # Show breakdown by collection type
            if print_output:
                chunk_count = sum(1 for hit in pdf_hits if hit['section'] == 'chunks')
                table_count = sum(1 for hit in pdf_hits if hit['section'] == 'tables')
                diagram_count = sum(1 for hit in pdf_hits if hit['section'] == 'diagrams')
                
                self._log(2, f"    Total: {num_hits} (📝{chunk_count} chunks, 📊{table_count} tables, 🎨{diagram_count} diagrams)")
                self._log(2, f"    Scores - Avg: {avg_chunk_score:.4f}, Max: {max_chunk_score:.4f}, Visual: {table_diagram_hits}")
        
        return chunk_metrics
    
    def _get_expanded_score_for_pdf(self, query_embedding: List[float], pdf_id: str, print_output: bool = True) -> float:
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
                if print_output:
                    self._log(1, f"    ⚠️ No expanded embedding found for {pdf_id}, using default score 0.0")
                return 0.0
                
        except Exception as e:
            if print_output:
                self._log(1, f"    ⚠️ Error getting expanded score for {pdf_id}: {e}")
            return 0.0
    
    def _search_pdf_specifically(self, query_embedding: List[float], pdf_id: str) -> List[Dict[str, Any]]:
        """Search for a specific PDF across all collections."""
        pdf_hits = []
        
        # Search chunks for this PDF
        if self.collections['chunks']:
            chunk_results = search_one_section(
                self.collections['chunks'],
                query_embedding,
                k=self.top_k_discovery_threshold,
                pdf_name_filter=pdf_id
            )
            chunk_hits = flatten_result('chunks', chunk_results)
            pdf_hits.extend(chunk_hits)
        
        # Search tables for this PDF
        if self.collections['tables']:
            table_results = search_one_section(
                self.collections['tables'],
                query_embedding,
                k=self.top_k_discovery_threshold,
                pdf_name_filter=pdf_id
            )
            table_hits = flatten_result('tables', table_results)
            pdf_hits.extend(table_hits)
        
        # Search diagrams for this PDF
        if self.collections['diagrams']:
            diagram_results = search_one_section(
                self.collections['diagrams'],
                query_embedding,
                k=self.top_k_discovery_threshold,
                pdf_name_filter=pdf_id
            )
            diagram_hits = flatten_result('diagrams', diagram_results)
            pdf_hits.extend(diagram_hits)
        
        # Return top hits sorted by distance
        return sorted(pdf_hits, key=lambda x: x['distance'])[:self.top_k_discovery_threshold]
    
    def build_stats(self, chunk_metrics: Dict[str, Dict[str, Any]]) -> List[PDFStats]:
        """Create PDFStats list from computed chunk metrics (no normalization/scoring)."""
        stats: List[PDFStats] = []
        if not chunk_metrics:
            return stats

        for pdf_id, m in chunk_metrics.items():
            # Calculate combined score: average of expanded_score and percentage_hits_in_expanded_list/100
            combined_score = (m['expanded_score'] + m['percentage_hits_in_expanded_list'] / 100.0) / 2.0
            
            stats.append(
                PDFStats(
                    pdf_id=pdf_id,
                    title=m['title'],
                    expanded_score=m['expanded_score'],
                    num_hits_in_expanded_list=m['num_hits_in_expanded_list'],
                    percentage_hits_in_expanded_list=m['percentage_hits_in_expanded_list'],
                    avg_chunk_score=m['avg_chunk_score'],
                    max_chunk_score=m['max_chunk_score'],
                    table_diagram_hits=m['table_diagram_hits'],
                    combined_score=combined_score,
                )
            )

        # Optional: sort for nicer presentation (no weighted "final score")
        # Here we sort by: combined_score desc, then num_hits_in_expanded_list desc, then avg_chunk_score desc
        stats.sort(key=lambda s: (s.combined_score, s.num_hits_in_expanded_list, s.avg_chunk_score), reverse=True)
        return stats
    
    def document_rerank(self, query: str, query_embedding: List[float], print_output: bool = True) -> List[PDFStats]:
        """Main document-level reranking pipeline.
        
        Args:
            query: User query string
            query_embedding: Pre-computed query embedding
            print_output: Whether to print debug information
            
        Returns:
            List of PDFStats sorted by relevance
        """
        self._log(1, "🚀 Starting PDF Document-Level Reranking")
        if print_output:
            self._log(2, f"📊 Query: {query}")
            self._log(2, f"🔧 Config: K_expanded={self.k_expanded}, top_k_discovery_threshold={self.top_k_discovery_threshold}, Global_search={self.top_k_global_search}, Discovery={self.top_k_discovery_threshold}")
        
        # Step 1: Expanded Full text search
        candidates = self.full_text_search(query_embedding)
        
        if not candidates:
            if print_output:
                self._log(1, "❌ No candidates found in expanded search")
            return []
        
        # Step 2: Chunk search
        chunk_metrics = self.chunk_search(query, query_embedding, candidates, print_output)
        
        # Steps 3-4: Normalize and score
        final_results = self.build_stats(chunk_metrics)
        
        self._log(1, "✅ Finished PDF Document-Level Reranking")
        return final_results
    

def print_results(results: List['PDFStats'], query: str, verbose: int = 1):
    """Pretty print the reranking results (no final score)."""
    verbose = _normalize_verbose(verbose)
    _vprint(verbose, 1, f"\n🎯 Final Stats for: '{query}'")
    _vprint(verbose, 1, "=" * 150)

    if not results:
        _vprint(verbose, 1, "No results found.")
        return

    header = (
        f"{'Rank':<4} {'PDF ID':<30} {'Title':<35} "
        f"{'CombScore':<10} {'ExpScore':<9} {'ExpListHits':<11} {'ExpList%':<9} "
        f"{'AvgChunk':<10} {'MaxChunk':<10} {'Tables/Diags':<12}"
    )
    _vprint(verbose, 1, header)
    _vprint(verbose, 1, "-" * 150)

    for i, r in enumerate(results, 1):
        _vprint(
            verbose,
            1,
            f"{i:<4} {r.pdf_id:<30} {r.title[:35]:<35} "
            f"{r.combined_score:<10.4f} {r.expanded_score:<9.4f} {r.num_hits_in_expanded_list:<11} {r.percentage_hits_in_expanded_list:<9.1f} "
            f"{r.avg_chunk_score:<10.4f} {r.max_chunk_score:<10.4f} {r.table_diagram_hits:<12}"
        )

    _vprint(verbose, 1, "=" * 150)



def clinical_guidelines_context_retrieval(
    query: str,
    query_embedding: List[float],
    client: Any,
    top_n_pdfs: int = 5,
    detail_top_k: int = 20,
    k_expanded: int = 5,
    top_k_global_search: int = 50,
    top_k_discovery_threshold: int = 20,
    split_sentences: bool = False,
    reranker_device: str = 'cuda',
    reranker_model: str = 'ncbi/MedCPT-Cross-Encoder',
    print_output: bool = False,
    verbose: Optional[int] = None,
    top_k_tables: Optional[int] = None,
    top_k_chunks: Optional[int] = None,
    top_k_diagrams: Optional[int] = None,
    min_representation: int = 2
) -> Tuple[List[PDFStats], Dict[int, Dict[str, str]]]:
    """
    Clinical guidelines context retrieval: two-stage process for finding relevant clinical guidelines.
    
    First finds the most relevant clinical guideline PDFs using document-level reranking,
    then retrieves detailed passages (chunks, tables, diagrams) from those selected PDFs.
    
    Args:
        query: Clinical query string
        query_embedding: Pre-computed query embedding
        client: Pre-created Chroma client
        top_n_pdfs: Number of top PDFs to use for detailed search (default: 3)
        detail_top_k: Number of detailed results to return from selected PDFs (default: 20)
        k_expanded: Number of top PDFs from expanded search (default: 5)
        top_k_global_search: Number of top pieces to retrieve globally (default: 50)
        top_k_discovery_threshold: Number of top pieces for PDF discovery (default: 20)
        split_sentences: Whether to split chunks into sentences for reranking
        reranker_device: Device for reranker ('cuda' or 'cpu')
        reranker_model: Reranker model name
        print_output: Whether to print results to console (default: True)
        top_k_tables: Number of tables to retrieve (defaults to detail_top_k)
        top_k_chunks: Number of chunks to retrieve (defaults to detail_top_k)
        top_k_diagrams: Number of diagrams to retrieve (defaults to detail_top_k)
        min_representation: Minimum representation for each content type
        
    Returns:
        Tuple of (PDF stats list, detailed results dict)
        
    Raises:
        Exception: If context retrieval fails
    """
    
    resolved_verbose = _normalize_verbose(
        verbose,
        default=1 if print_output else 0,
    )

    # Stage 1: Document-level PDF reranking
    reranker_assets: Optional[Dict[str, Any]] = None
    try:
        # Reuse the same PDFReranker instance to avoid rebuilding collections.
        pdf_reranker = PDFReranker(
            client=client,
            k_expanded=k_expanded,
            top_k_global_search=top_k_global_search,
            top_k_discovery_threshold=top_k_discovery_threshold,
            verbose=resolved_verbose,
        )
        pdf_stats = pdf_reranker.document_rerank(
            query=query,
            query_embedding=query_embedding,
            print_output=print_output,
        )
        if print_output:
            print_results(pdf_stats, query, verbose=resolved_verbose)
        
        if not pdf_stats:
            if print_output:
                _vprint(resolved_verbose, 1, "❌ No relevant guidelines found in stage 1")
            return [], {}
        
        # Extract top N PDF IDs for filtering
        top_pdf_ids = [stat.pdf_id for stat in pdf_stats[:top_n_pdfs]]
        
        if print_output:
            _vprint(resolved_verbose, 2, f"\n🎯 Stage 1 Results - Top {len(top_pdf_ids)} clinical guidelines selected:")
            for i, stat in enumerate(pdf_stats[:top_n_pdfs], 1):
                _vprint(resolved_verbose, 2, f"   {i}. {stat.pdf_id} (combined_score: {stat.combined_score:.4f}, expanded: {stat.expanded_score:.4f})")
        
        # Stage 2: Detailed search within selected PDFs
        _vprint(resolved_verbose, 1, "\n🔍 Starting Stage 2: Detailed search within selected guidelines...")
        reranker_type = get_reranker_type_from_model(reranker_model)
        reranker_assets = load_reranker_assets(
            model_type=reranker_type,
            model_name=reranker_model,
            device=reranker_device,
            verbose=resolved_verbose,
        )
        detailed_results = rerank_guidelines_chunks(
            query=query,
            query_embedding=query_embedding,
            client=client,
            top_k=detail_top_k,
            pdf_name_filter=top_pdf_ids,  # Use discovered PDFs as filter
            split_sentences=split_sentences,
            reranker_device=reranker_device,
            reranker_model=reranker_model,
            print_results=print_output,
            top_k_tables=top_k_tables,
            top_k_chunks=top_k_chunks,
            top_k_diagrams=top_k_diagrams,
            min_representation=min_representation,
            collections=pdf_reranker.collections,
            reranker_assets=reranker_assets,
            verbose=resolved_verbose,
        )
        
        _vprint(resolved_verbose, 1, "\n✅ Finished clinical guidelines context retrieval")
        if print_output:
            _vprint(resolved_verbose, 2, f"   📄 Found {len(pdf_stats)} total guidelines, selected top {len(top_pdf_ids)}")
            _vprint(resolved_verbose, 2, f"   📝 Retrieved {len(detailed_results)} detailed passages from selected guidelines")
        
        return pdf_stats, detailed_results
        
    except Exception as e:
        if print_output:
            _vprint(resolved_verbose, 1, f"❌ Clinical guidelines context retrieval failed: {e}")
        raise e
    finally:
        release_reranker_assets(reranker_assets)


def document_level_pdf_rerank(
    query: str,
    query_embedding: List[float],
    client: Any,
    k_expanded: int = 5,
    top_k_global_search: int = 50,
    top_k_discovery_threshold: int = 20,
    print_output: bool = True,
    verbose: Optional[int] = None,
) -> List[PDFStats]:
    """
    Document-level PDF reranking using expanded embeddings and chunk evidence.
    
    Args:
        query: Search query string
        query_embedding: Pre-computed query embedding
        client: Pre-created Chroma client
        k_expanded: Number of top PDFs from expanded search (default: 5)
        top_k_global_search: Number of top pieces to retrieve globally for expanded list statistics (default: 50)
        top_k_discovery_threshold: Number of top pieces to use for PDF discovery (default: 20)
        print_output: Whether to print results to console (default: True)
        
    Returns:
        List of PDFStats sorted by relevance score
        
    Raises:
        Exception: If reranking fails
    """
    resolved_verbose = _normalize_verbose(
        verbose,
        default=1 if print_output else 0,
    )

    # Create reranker
    reranker = PDFReranker(
        client=client,
        k_expanded=k_expanded,
        top_k_global_search=top_k_global_search,
        top_k_discovery_threshold=top_k_discovery_threshold,
        verbose=resolved_verbose,
    )
    
    # Run reranking
    try:
        results = reranker.document_rerank(query, query_embedding, print_output)
        
        # Display results if requested
        if print_output:
            print_results(results, query, verbose=resolved_verbose)
        
        return results
        
    except Exception as e:
        if print_output:
            _vprint(resolved_verbose, 1, f"❌ Error during reranking: {e}")
        raise e

if __name__ == "__main__":
    import dotenv
    dotenv.load_dotenv()
    project_root = Path(__file__).resolve().parents[3]
    
    # Default parameters - configure these as needed
    query = "Treatment of Her2 positive breast cancer in elder woman"
    k_expanded = 5
    verbose = 2
    print_output = verbose > 0
    
    CHROMA_DIR = str(project_root / "data/clinical_embeddings/nov25/chroma_db")
    MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
    
    # Initialize client and embedder
    client = get_client(CHROMA_DIR)
    embedder = load_embedder(MODEL_ID, to_cuda=False)
    query_embedding = embed_query(embedder, query)
    
    # Example 1: Original PDF-only reranking
    _vprint(verbose, 1, "=" * 100)
    _vprint(verbose, 1, "EXAMPLE 1: PDF-Level Reranking Only")
    _vprint(verbose, 1, "=" * 100)
    
    pdf_results = document_level_pdf_rerank(
        query=query,
        query_embedding=query_embedding,
        client=client,
        k_expanded=k_expanded,
        top_k_global_search=50,
        top_k_discovery_threshold=25,
        print_output=print_output,
        verbose=verbose,
    )
    
    if print_output:
        _vprint(verbose, 1, f"\n✅ PDF reranking completed with {len(pdf_results)} results")
    
    # Example 2: Clinical guidelines context retrieval (PDF + detailed passages)
    _vprint(verbose, 1, "\n" + "=" * 100)
    _vprint(verbose, 1, "EXAMPLE 2: Clinical Guidelines Context Retrieval")
    _vprint(verbose, 1, "=" * 100)
    
    pdf_stats, detailed_results = clinical_guidelines_context_retrieval(
        query=query,
        query_embedding=query_embedding,
        client=client,
        top_n_pdfs=5,  # Use top 5 PDFs for detailed search
        detail_top_k=60,  # Get 15 detailed passages
        k_expanded=k_expanded,
        top_k_global_search=50,
        top_k_discovery_threshold=25,
        reranker_model='ncbi/MedCPT-Cross-Encoder',
        print_output=print_output,
        verbose=verbose,
    )
    
    if print_output:
        _vprint(verbose, 1, "\n✅ Clinical guidelines context retrieval completed:")
        _vprint(verbose, 1, f"   📄 PDF stats: {len(pdf_stats)} PDFs")
        _vprint(verbose, 1, f"   📝 Detailed results: {len(detailed_results)} passages")
    
