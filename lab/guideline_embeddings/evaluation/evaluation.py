#!/usr/bin/env python3
"""
Evaluation pipeline for assessing retrieval quality of generated claims.

This module evaluates how well the system retrieves the correct guideline content
when using generated claims as queries. It assesses both:
1. Full RAG pipeline (clinical_guidelines_context_retrieval)
2. Document-level reranker (document_level_pdf_rerank)

For each claim type (general_claims, detailed_claims), it computes:
- Chunk rank position (where first correct chunk appears)
- Top-K hit booleans (top1 to top10)
- Aggregate metrics (mean position, mean top-K accuracy)
"""

import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import dotenv

dotenv.load_dotenv()

REPO_PATH = os.getenv("REPO_PATH", "")
sys.path.append(REPO_PATH)

from lab.guideline_embeddings.query_chroma.pdf_reranker import (
    clinical_guidelines_context_retrieval,
    document_level_pdf_rerank,
)
from lab.guideline_embeddings.query_chroma.query_chroma import (
    embed_query,
    get_client,
    load_embedder,
)


@dataclass
class ClaimEvaluation:
    """Evaluation results for a single claim."""
    claim_text: str
    claim_index: int
    correct_pdf: str
    chunk_rank_position: Optional[int]  # None if not found in top results
    top1: int  # 1 if found in top-1, 0 otherwise
    top2: int
    top3: int
    top5: int
    top10: int
    top10_pdfs_retrieved: List[str] = field(default_factory=list)  # List of top-10 PDFs retrieved
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "claim_text": self.claim_text,
            "claim_index": self.claim_index,
            "correct_pdf": self.correct_pdf,
            "chunk_rank_position": self.chunk_rank_position,
            "top1": self.top1,
            "top2": self.top2,
            "top3": self.top3,
            "top5": self.top5,
            "top10": self.top10,
            "top10_pdfs_retrieved": self.top10_pdfs_retrieved,
        }


@dataclass
class ClaimTypeResults:
    """Aggregated results for a claim type (general or detailed)."""
    claim_type: str  # "general" or "detailed"
    evaluations: List[ClaimEvaluation] = field(default_factory=list)
    mean_rank_position: Optional[float] = None
    mean_top1: Optional[float] = None
    mean_top2: Optional[float] = None
    mean_top3: Optional[float] = None
    mean_top5: Optional[float] = None
    mean_top10: Optional[float] = None
    
    def compute_aggregates(self):
        """Compute aggregate metrics from evaluations."""
        if not self.evaluations:
            return
        
        # Compute mean rank position (excluding None values)
        positions = [e.chunk_rank_position for e in self.evaluations if e.chunk_rank_position is not None]
        self.mean_rank_position = sum(positions) / len(positions) if positions else None
        
        # Compute mean top-K accuracies
        n = len(self.evaluations)
        self.mean_top1 = sum(e.top1 for e in self.evaluations) / n
        self.mean_top2 = sum(e.top2 for e in self.evaluations) / n
        self.mean_top3 = sum(e.top3 for e in self.evaluations) / n
        self.mean_top5 = sum(e.top5 for e in self.evaluations) / n
        self.mean_top10 = sum(e.top10 for e in self.evaluations) / n
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "claim_type": self.claim_type,
            "evaluations": [e.to_dict() for e in self.evaluations],
            "aggregates": {
                "mean_rank_position": self.mean_rank_position,
                "mean_top1": self.mean_top1,
                "mean_top2": self.mean_top2,
                "mean_top3": self.mean_top3,
                "mean_top5": self.mean_top5,
                "mean_top10": self.mean_top10,
            }
        }


@dataclass
class PDFEvaluation:
    """Complete evaluation results for one PDF's claims."""
    pdf_name: str
    full_pipeline_general: ClaimTypeResults
    full_pipeline_detailed: ClaimTypeResults
    document_level_ranker_general: ClaimTypeResults
    document_level_ranker_detailed: ClaimTypeResults
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "pdf_name": self.pdf_name,
            "full_pipeline": {
                "general_claims": self.full_pipeline_general.to_dict(),
                "detailed_claims": self.full_pipeline_detailed.to_dict(),
            },
            "document_level_ranker": {
                "general_claims": self.document_level_ranker_general.to_dict(),
                "detailed_claims": self.document_level_ranker_detailed.to_dict(),
            }
        }


class ClaimsEvaluator:
    """Evaluator for assessing retrieval quality using generated claims."""
    
    def __init__(
        self,
        chroma_dir: str,
        model_id: str,
        to_cuda: bool = False,
        top_n_pdfs: int = 5,
        detail_top_k: int = 100,
        k_expanded: int = 5,
        top_k_global_search: int = 100,
        top_k_discovery_threshold: int = 20,
    ):
        """Initialize the evaluator.
        
        Args:
            chroma_dir: Path to Chroma database
            model_id: Embedding model ID
            to_cuda: Whether to use CUDA for embeddings
            top_n_pdfs: Number of top PDFs for full pipeline
            detail_top_k: Number of detailed results
            k_expanded: Number of top PDFs from expanded search
            top_k_global_search: Number of top pieces to retrieve globally
            top_k_discovery_threshold: Number of top pieces for PDF discovery
        """
        self.chroma_dir = chroma_dir
        self.model_id = model_id
        self.to_cuda = to_cuda
        
        # Pipeline parameters
        self.top_n_pdfs = top_n_pdfs
        self.detail_top_k = detail_top_k
        self.k_expanded = k_expanded
        self.top_k_global_search = top_k_global_search
        self.top_k_discovery_threshold = top_k_discovery_threshold
        
        # Initialize client and embedder
        self.client = get_client(chroma_dir)
        self.embedder = load_embedder(model_id, to_cuda=to_cuda)
        
        print(f"✓ Initialized evaluator")
        print(f"  - Chroma DB: {chroma_dir}")
        print(f"  - Model: {model_id}")
        print(f"  - CUDA: {to_cuda}")
    
    def evaluate_claim(
        self,
        claim_text: str,
        claim_index: int,
        correct_pdf: str,
        retrieval_results: List[Dict[str, Any]],
        max_k: int = 10
    ) -> ClaimEvaluation:
        """Evaluate a single claim against retrieval results.
        
        Args:
            claim_text: The claim text
            claim_index: Index of the claim (0-5)
            correct_pdf: The PDF name this claim should retrieve
            retrieval_results: List of retrieved results with 'pdf_name' field
            max_k: Maximum K to evaluate (default: 10)
            
        Returns:
            ClaimEvaluation with metrics
        """
        # Find first occurrence of correct PDF and collect top-10 PDFs
        chunk_rank_position = None
        top10_pdfs = []
        
        for rank, result in enumerate(retrieval_results, 1):
            pdf_name = result.get('pdf_name', result.get('pdf_id', ''))
            
            # Collect top-10 PDFs
            if rank <= max_k:
                top10_pdfs.append(pdf_name)
            
            # Find first occurrence of correct PDF
            if pdf_name == correct_pdf and chunk_rank_position is None:
                chunk_rank_position = rank
        
        # Compute top-K booleans
        top1 = 1 if chunk_rank_position and chunk_rank_position <= 1 else 0
        top2 = 1 if chunk_rank_position and chunk_rank_position <= 2 else 0
        top3 = 1 if chunk_rank_position and chunk_rank_position <= 3 else 0
        top5 = 1 if chunk_rank_position and chunk_rank_position <= 5 else 0
        top10 = 1 if chunk_rank_position and chunk_rank_position <= 10 else 0
        
        return ClaimEvaluation(
            claim_text=claim_text,
            claim_index=claim_index,
            correct_pdf=correct_pdf,
            chunk_rank_position=chunk_rank_position,
            top1=top1,
            top2=top2,
            top3=top3,
            top5=top5,
            top10=top10,
            top10_pdfs_retrieved=top10_pdfs,
        )
    
    def evaluate_claims_with_full_pipeline(
        self,
        claims: Dict[str, str],
        correct_pdf: str,
        claim_type: str,
        print_output: bool = False
    ) -> ClaimTypeResults:
        """Evaluate claims using the full RAG pipeline.
        
        Args:
            claims: Dictionary mapping claim indices to claim texts
            correct_pdf: The PDF name these claims should retrieve
            claim_type: "general" or "detailed"
            print_output: Whether to print detailed output
            
        Returns:
            ClaimTypeResults with all evaluations
        """
        results = ClaimTypeResults(claim_type=claim_type)
        
        for claim_idx_str, claim_text in claims.items():
            claim_idx = int(claim_idx_str)
            
            if print_output:
                print(f"\n  Evaluating {claim_type} claim {claim_idx}: {claim_text[:80]}...")
            
            # Embed query
            query_embedding = embed_query(self.embedder, claim_text)
            
            # Run full pipeline
            try:
                pdf_stats, detailed_results = clinical_guidelines_context_retrieval(
                    query=claim_text,
                    query_embedding=query_embedding,
                    client=self.client,
                    top_n_pdfs=self.top_n_pdfs,
                    detail_top_k=self.detail_top_k,
                    k_expanded=self.k_expanded,
                    top_k_global_search=self.top_k_global_search,
                    top_k_discovery_threshold=self.top_k_discovery_threshold,
                    print_output=False,
                )
                
                # Convert detailed_results to list format for evaluation
                retrieval_results = []
                for rank, result_dict in detailed_results.items():
                    retrieval_results.append(result_dict)
                
                # Evaluate
                evaluation = self.evaluate_claim(
                    claim_text=claim_text,
                    claim_index=claim_idx,
                    correct_pdf=correct_pdf,
                    retrieval_results=retrieval_results,
                )
                
                results.evaluations.append(evaluation)
                
                if print_output:
                    print(f"    ✓ Rank: {evaluation.chunk_rank_position}, Top-1: {evaluation.top1}, Top-5: {evaluation.top5}")
                
            except Exception as e:
                print(f"    ✗ Error evaluating claim {claim_idx}: {e}")
                raise e
        
        # Compute aggregates
        results.compute_aggregates()
        return results
    
    def evaluate_claims_with_document_level_ranker(
        self,
        claims: Dict[str, str],
        correct_pdf: str,
        claim_type: str,
        print_output: bool = False
    ) -> ClaimTypeResults:
        """Evaluate claims using document-level ranker only.
        
        Args:
            claims: Dictionary mapping claim indices to claim texts
            correct_pdf: The PDF name these claims should retrieve
            claim_type: "general" or "detailed"
            print_output: Whether to print detailed output
            
        Returns:
            ClaimTypeResults with all evaluations
        """
        results = ClaimTypeResults(claim_type=claim_type)
        
        for claim_idx_str, claim_text in claims.items():
            claim_idx = int(claim_idx_str)
            
            if print_output:
                print(f"\n  Evaluating {claim_type} claim {claim_idx}: {claim_text[:80]}...")
            
            # Embed query
            query_embedding = embed_query(self.embedder, claim_text)
            
            # Run reranker
            try:
                pdf_stats = document_level_pdf_rerank(
                    query=claim_text,
                    query_embedding=query_embedding,
                    client=self.client,
                    k_expanded=self.k_expanded,
                    top_k_global_search=self.top_k_global_search,
                    top_k_discovery_threshold=self.top_k_discovery_threshold,
                    print_output=False,
                )
                
                # Convert PDFStats to result format for evaluation
                retrieval_results = [
                    {"pdf_name": stat.pdf_id, "title": stat.title}
                    for stat in pdf_stats
                ]
                
                # Evaluate
                evaluation = self.evaluate_claim(
                    claim_text=claim_text,
                    claim_index=claim_idx,
                    correct_pdf=correct_pdf,
                    retrieval_results=retrieval_results,
                )
                
                results.evaluations.append(evaluation)
                
                if print_output:
                    print(f"    ✓ Rank: {evaluation.chunk_rank_position}, Top-1: {evaluation.top1}, Top-5: {evaluation.top5}")
                
            except Exception as e:
                print(f"    ✗ Error evaluating claim {claim_idx}: {e}")
                raise e
        
        # Compute aggregates
        results.compute_aggregates()
        return results
    
    def evaluate_pdf_claims(
        self,
        claims_file: str,
        print_output: bool = True
    ) -> PDFEvaluation:
        """Evaluate all claims from a PDF claims file.
        
        Args:
            claims_file: Path to the claims JSON file
            print_output: Whether to print detailed output
            
        Returns:
            PDFEvaluation with complete results
        """
        # Load claims
        with open(claims_file, 'r', encoding='utf-8') as f:
            claims_data = json.load(f)
        
        pdf_name = claims_data['pdf_name']
        general_claims = claims_data['general_claims']
        detailed_claims = claims_data['detailed_claims']
        
        print(f"\n{'='*80}")
        print(f"Evaluating PDF: {pdf_name}")
        print(f"{'='*80}")
        
        # Evaluate with full pipeline
        print(f"\n🔹 Full Pipeline Evaluation")
        print(f"  General claims:")
        full_pipeline_general = self.evaluate_claims_with_full_pipeline(
            claims=general_claims,
            correct_pdf=pdf_name,
            claim_type="general",
            print_output=print_output
        )
        
        print(f"\n  Detailed claims:")
        full_pipeline_detailed = self.evaluate_claims_with_full_pipeline(
            claims=detailed_claims,
            correct_pdf=pdf_name,
            claim_type="detailed",
            print_output=print_output
        )
        
        # Evaluate with document-level ranker
        print(f"\n🔹 Document-Level Ranker Evaluation")
        print(f"  General claims:")
        document_level_ranker_general = self.evaluate_claims_with_document_level_ranker(
            claims=general_claims,
            correct_pdf=pdf_name,
            claim_type="general",
            print_output=print_output
        )
        
        print(f"\n  Detailed claims:")
        document_level_ranker_detailed = self.evaluate_claims_with_document_level_ranker(
            claims=detailed_claims,
            correct_pdf=pdf_name,
            claim_type="detailed",
            print_output=print_output
        )
        
        # Create PDFEvaluation
        pdf_eval = PDFEvaluation(
            pdf_name=pdf_name,
            full_pipeline_general=full_pipeline_general,
            full_pipeline_detailed=full_pipeline_detailed,
            document_level_ranker_general=document_level_ranker_general,
            document_level_ranker_detailed=document_level_ranker_detailed,
        )
        
        # Print summary
        self._print_summary(pdf_eval)
        
        return pdf_eval
    
    def _print_summary(self, pdf_eval: PDFEvaluation):
        """Print summary of evaluation results."""
        print(f"\n{'='*80}")
        print(f"SUMMARY: {pdf_eval.pdf_name}")
        print(f"{'='*80}")
        
        print(f"\n📊 Full Pipeline Results:")
        print(f"  General Claims:")
        self._print_claim_type_summary(pdf_eval.full_pipeline_general)
        print(f"  Detailed Claims:")
        self._print_claim_type_summary(pdf_eval.full_pipeline_detailed)
        
        print(f"\n📊 Document-Level Ranker Results:")
        print(f"  General Claims:")
        self._print_claim_type_summary(pdf_eval.document_level_ranker_general)
        print(f"  Detailed Claims:")
        self._print_claim_type_summary(pdf_eval.document_level_ranker_detailed)
    
    def _print_claim_type_summary(self, results: ClaimTypeResults):
        """Print summary for one claim type."""
        print(f"    Mean Rank Position: {results.mean_rank_position:.2f}" if results.mean_rank_position else "    Mean Rank Position: N/A")
        print(f"    Top-1 Accuracy: {results.mean_top1:.2%}" if results.mean_top1 is not None else "    Top-1 Accuracy: N/A")
        print(f"    Top-3 Accuracy: {results.mean_top3:.2%}" if results.mean_top3 is not None else "    Top-3 Accuracy: N/A")
        print(f"    Top-5 Accuracy: {results.mean_top5:.2%}" if results.mean_top5 is not None else "    Top-5 Accuracy: N/A")
        print(f"    Top-10 Accuracy: {results.mean_top10:.2%}" if results.mean_top10 is not None else "    Top-10 Accuracy: N/A")


def evaluate_claims_file(
    claims_file: str,
    chroma_dir: str,
    model_id: str,
    output_dir: str,
    to_cuda: bool = False,
    print_output: bool = True
) -> dict:
    """Evaluate a single claims file and save results.
    
    Args:
        claims_file: Path to claims JSON file
        chroma_dir: Path to Chroma database
        model_id: Embedding model ID
        output_dir: Directory to save evaluation results
        to_cuda: Whether to use CUDA
        print_output: Whether to print detailed output
        
    Returns:
        Path to saved evaluation file
    """
    # Create evaluator
    evaluator = ClaimsEvaluator(
        chroma_dir=chroma_dir,
        model_id=model_id,
        to_cuda=to_cuda,
    )
    
    # Evaluate
    pdf_eval = evaluator.evaluate_pdf_claims(
        claims_file=claims_file,
        print_output=print_output
    )
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    basename = os.path.basename(claims_file).replace('_claims.json', '_evaluation.json')
    output_path = os.path.join(output_dir, basename)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(pdf_eval.to_dict(), f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Saved evaluation to: {output_path}")
    return pdf_eval.to_dict()


def batch_evaluate_claims(
    input_dir: str,
    output_dir: str,
    chroma_dir: str,
    model_id: str,
    to_cuda: bool = False,
    print_output: bool = True
) -> Dict[str, str]:
    """Batch evaluate all claims files in a directory.
    
    Args:
        input_dir: Directory containing claims JSON files
        output_dir: Directory to save evaluation results
        chroma_dir: Path to Chroma database
        model_id: Embedding model ID
        to_cuda: Whether to use CUDA
        max_files: Maximum number of files to process
        print_output: Whether to print detailed output
        
    Returns:
        Dictionary mapping PDF names to output file paths
    """
    import glob

    # Get all claims files
    claims_files = glob.glob(os.path.join(input_dir, "*_claims.json"))
    
    print(f"Processing {len(claims_files)} claims files...")
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print("=" * 80)
    
    # Create evaluator once
    evaluator = ClaimsEvaluator(
        chroma_dir=chroma_dir,
        model_id=model_id,
        to_cuda=to_cuda,
    )
    
    saved_files = {}
    skipped_files = {}
    
    for i, claims_file in enumerate(claims_files, 1):
        basename = os.path.basename(claims_file)
        output_basename = basename.replace('_claims.json', '_evaluation.json')
        output_path = os.path.join(output_dir, output_basename)
        
        # Check if evaluation already exists
        if os.path.exists(output_path):
            print(f"\n[{i}/{len(claims_files)}] Skipping: {basename} (already evaluated)")
            # Load existing evaluation to get PDF name
            try:
                with open(output_path, 'r', encoding='utf-8') as f:
                    existing_eval = json.load(f)
                    skipped_files[existing_eval['pdf_name']] = output_path
            except Exception as e:
                print(f"  ⚠ Warning: Could not load existing evaluation: {e}")
                skipped_files[basename] = output_path
            continue
        
        print(f"\n[{i}/{len(claims_files)}] Processing: {basename}")
        
        # try:
            # Evaluate
        pdf_eval = evaluator.evaluate_pdf_claims(
            claims_file=claims_file,
            print_output=print_output
        )
        
        # Save results
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(pdf_eval.to_dict(), f, indent=2, ensure_ascii=False)
        
        saved_files[pdf_eval.pdf_name] = output_path
        print(f"  ✓ Saved to: {output_path}")
            
        # except Exception as e:
        #     print(f"  ✗ Error processing {basename}: {e}")
    
    print("\n" + "=" * 80)
    print(f"Completed!")
    print(f"  Newly evaluated: {len(saved_files)} files")
    print(f"  Skipped (already done): {len(skipped_files)} files")
    print(f"  Total: {len(saved_files) + len(skipped_files)} files")
    print(f"Results saved to: {output_dir}")
    
    # Merge both dictionaries for return
    all_files = {**saved_files, **skipped_files}
    return all_files


# ============================================================================
# MULTI-CLAIM EVALUATION (Joined Claims from Different PDFs)
# ============================================================================


@dataclass
class MultiClaimEvaluation:
    """Evaluation results for a multi-claim query (target + N random claims)."""
    target_claim_text: str
    target_claim_index: int
    target_correct_pdf: str
    added_claims: List[Dict[str, Any]] = field(default_factory=list)  # [{"claim_text": ..., "pdf_name": ...}, ...]
    joined_query: str = ""
    
    # Individual evaluations for each claim in the joined query
    target_evaluation: Optional[ClaimEvaluation] = None
    added_evaluations: List[ClaimEvaluation] = field(default_factory=list)
    
    # Aggregate metrics across all claims in this joined query
    mean_chunk_rank_position: Optional[float] = None
    mean_top1: Optional[float] = None
    mean_top2: Optional[float] = None
    mean_top3: Optional[float] = None
    mean_top5: Optional[float] = None
    mean_top10: Optional[float] = None
    
    def compute_aggregates(self):
        """Compute aggregate metrics across target and added claims."""
        all_evals = [self.target_evaluation] + self.added_evaluations
        all_evals = [e for e in all_evals if e is not None]
        
        if not all_evals:
            return
        
        # Compute mean rank position (excluding None values)
        positions = [e.chunk_rank_position for e in all_evals if e.chunk_rank_position is not None]
        self.mean_chunk_rank_position = sum(positions) / len(positions) if positions else None
        
        # Compute mean top-K accuracies
        n = len(all_evals)
        self.mean_top1 = sum(e.top1 for e in all_evals) / n
        self.mean_top2 = sum(e.top2 for e in all_evals) / n
        self.mean_top3 = sum(e.top3 for e in all_evals) / n
        self.mean_top5 = sum(e.top5 for e in all_evals) / n
        self.mean_top10 = sum(e.top10 for e in all_evals) / n
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "target_claim_text": self.target_claim_text,
            "target_claim_index": self.target_claim_index,
            "target_correct_pdf": self.target_correct_pdf,
            "added_claims": self.added_claims,
            "joined_query": self.joined_query,
            "target_evaluation": self.target_evaluation.to_dict() if self.target_evaluation else None,
            "added_evaluations": [e.to_dict() for e in self.added_evaluations],
            "aggregates": {
                "mean_chunk_rank_position": self.mean_chunk_rank_position,
                "mean_top1": self.mean_top1,
                "mean_top2": self.mean_top2,
                "mean_top3": self.mean_top3,
                "mean_top5": self.mean_top5,
                "mean_top10": self.mean_top10,
            }
        }


@dataclass
class MultiClaimTypeResults:
    """Aggregated results for multi-claim evaluations of a claim type."""
    claim_type: str  # "general" or "detailed"
    num_added_claims: int  # Number of random claims added to each target claim
    evaluations: List[MultiClaimEvaluation] = field(default_factory=list)
    
    # Aggregates across all multi-claim evaluations
    mean_rank_position: Optional[float] = None
    mean_top1: Optional[float] = None
    mean_top2: Optional[float] = None
    mean_top3: Optional[float] = None
    mean_top5: Optional[float] = None
    mean_top10: Optional[float] = None
    
    def compute_aggregates(self):
        """Compute aggregate metrics from all multi-claim evaluations."""
        if not self.evaluations:
            return
        
        # Aggregate across all multi-claim evaluations
        positions = [e.mean_chunk_rank_position for e in self.evaluations if e.mean_chunk_rank_position is not None]
        self.mean_rank_position = sum(positions) / len(positions) if positions else None
        
        n = len(self.evaluations)
        self.mean_top1 = sum(e.mean_top1 for e in self.evaluations if e.mean_top1 is not None) / n
        self.mean_top2 = sum(e.mean_top2 for e in self.evaluations if e.mean_top2 is not None) / n
        self.mean_top3 = sum(e.mean_top3 for e in self.evaluations if e.mean_top3 is not None) / n
        self.mean_top5 = sum(e.mean_top5 for e in self.evaluations if e.mean_top5 is not None) / n
        self.mean_top10 = sum(e.mean_top10 for e in self.evaluations if e.mean_top10 is not None) / n
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "claim_type": self.claim_type,
            "num_added_claims": self.num_added_claims,
            "evaluations": [e.to_dict() for e in self.evaluations],
            "aggregates": {
                "mean_rank_position": self.mean_rank_position,
                "mean_top1": self.mean_top1,
                "mean_top2": self.mean_top2,
                "mean_top3": self.mean_top3,
                "mean_top5": self.mean_top5,
                "mean_top10": self.mean_top10,
            }
        }


@dataclass
class MultiClaimPDFEvaluation:
    """Complete multi-claim evaluation results for one PDF's claims."""
    pdf_name: str
    num_added_claims: int
    full_pipeline_general: MultiClaimTypeResults
    full_pipeline_detailed: MultiClaimTypeResults
    document_level_ranker_general: MultiClaimTypeResults
    document_level_ranker_detailed: MultiClaimTypeResults
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "pdf_name": self.pdf_name,
            "num_added_claims": self.num_added_claims,
            "full_pipeline": {
                "general_claims": self.full_pipeline_general.to_dict(),
                "detailed_claims": self.full_pipeline_detailed.to_dict(),
            },
            "document_level_ranker": {
                "general_claims": self.document_level_ranker_general.to_dict(),
                "detailed_claims": self.document_level_ranker_detailed.to_dict(),
            }
        }


class MultiClaimEvaluator(ClaimsEvaluator):
    """Evaluator for assessing retrieval quality using joined claims from different PDFs."""
    
    def __init__(
        self,
        chroma_dir: str,
        model_id: str,
        to_cuda: bool = False,
        top_n_pdfs: int = 5,
        detail_top_k: int = 100,
        k_expanded: int = 5,
        top_k_global_search: int = 100,
        top_k_discovery_threshold: int = 20,
        num_added_claims: int = 1,
        join_separator: str = " ",
    ):
        """Initialize the multi-claim evaluator.
        
        Args:
            num_added_claims: Number of random claims to add to each target claim
            join_separator: Separator to use when joining claims (default: single space)
            (other args inherited from ClaimsEvaluator)
        """
        super().__init__(
            chroma_dir=chroma_dir,
            model_id=model_id,
            to_cuda=to_cuda,
            top_n_pdfs=top_n_pdfs,
            detail_top_k=detail_top_k,
            k_expanded=k_expanded,
            top_k_global_search=top_k_global_search,
            top_k_discovery_threshold=top_k_discovery_threshold,
        )
        
        self.num_added_claims = num_added_claims
        self.join_separator = join_separator
        
        print(f"✓ Multi-claim evaluator initialized with {num_added_claims} added claims per query")
    
    def load_all_claims_from_directory(self, claims_dir: str) -> Dict[str, Dict[str, Any]]:
        """Load all claims from all JSON files in a directory.
        
        Args:
            claims_dir: Directory containing claims JSON files
            
        Returns:
            Dictionary mapping pdf_name to claims data
        """
        import glob
        
        all_claims = {}
        claims_files = glob.glob(os.path.join(claims_dir, "*_claims.json"))
        
        for claims_file in claims_files:
            with open(claims_file, 'r', encoding='utf-8') as f:
                claims_data = json.load(f)
                pdf_name = claims_data['pdf_name']
                all_claims[pdf_name] = claims_data
        
        return all_claims
    
    def select_random_claims(
        self,
        all_claims_data: Dict[str, Dict[str, Any]],
        exclude_pdf: str,
        num_claims: int,
        claim_type: str = "general"
    ) -> List[Dict[str, str]]:
        """Select random claims from other PDFs.
        
        Args:
            all_claims_data: Dictionary of all claims data
            exclude_pdf: PDF name to exclude (the target PDF)
            num_claims: Number of random claims to select
            claim_type: "general" or "detailed"
            
        Returns:
            List of dicts with {"claim_text": ..., "pdf_name": ..., "claim_index": ...}
        """
        import random

        # Get all eligible PDFs (excluding target)
        eligible_pdfs = [pdf for pdf in all_claims_data.keys() if pdf != exclude_pdf]
        
        if len(eligible_pdfs) < num_claims:
            raise ValueError(
                f"Not enough PDFs to select {num_claims} random claims. "
                f"Only {len(eligible_pdfs)} PDFs available (excluding target)."
            )
        
        # Randomly select PDFs
        selected_pdfs = random.sample(eligible_pdfs, num_claims)
        
        # Select one random claim from each selected PDF
        selected_claims = []
        claim_key = "general_claims" if claim_type == "general" else "detailed_claims"
        
        for pdf_name in selected_pdfs:
            claims_dict = all_claims_data[pdf_name][claim_key]
            claim_indices = list(claims_dict.keys())
            selected_index = random.choice(claim_indices)
            
            selected_claims.append({
                "claim_text": claims_dict[selected_index],
                "pdf_name": pdf_name,
                "claim_index": int(selected_index),
            })
        
        return selected_claims
    
    def evaluate_multi_claim_with_full_pipeline(
        self,
        target_claim_text: str,
        target_claim_index: int,
        target_correct_pdf: str,
        added_claims: List[Dict[str, str]],
        print_output: bool = False
    ) -> MultiClaimEvaluation:
        """Evaluate a joined multi-claim query using the full RAG pipeline.
        
        Args:
            target_claim_text: The target claim
            target_claim_index: Index of target claim
            target_correct_pdf: Correct PDF for target claim
            added_claims: List of dicts with added claims
            print_output: Whether to print detailed output
            
        Returns:
            MultiClaimEvaluation with results
        """
        # Join claims
        all_claim_texts = [target_claim_text] + [c["claim_text"] for c in added_claims]
        joined_query = self.join_separator.join(all_claim_texts)
        
        if print_output:
            print(f"    Joined query: {joined_query[:100]}...")
        
        # Embed query
        query_embedding = embed_query(self.embedder, joined_query)
        
        # Run full pipeline
        pdf_stats, detailed_results = clinical_guidelines_context_retrieval(
            query=joined_query,
            query_embedding=query_embedding,
            client=self.client,
            top_n_pdfs=self.top_n_pdfs,
            detail_top_k=self.detail_top_k,
            k_expanded=self.k_expanded,
            top_k_global_search=self.top_k_global_search,
            top_k_discovery_threshold=self.top_k_discovery_threshold,
            print_output=False,
        )
        
        # Convert detailed_results to list format
        retrieval_results = [result_dict for rank, result_dict in detailed_results.items()]
        
        # Evaluate target claim
        target_evaluation = self.evaluate_claim(
            claim_text=target_claim_text,
            claim_index=target_claim_index,
            correct_pdf=target_correct_pdf,
            retrieval_results=retrieval_results,
        )
        
        # Evaluate each added claim
        added_evaluations = []
        for added_claim in added_claims:
            added_eval = self.evaluate_claim(
                claim_text=added_claim["claim_text"],
                claim_index=added_claim["claim_index"],
                correct_pdf=added_claim["pdf_name"],
                retrieval_results=retrieval_results,
            )
            added_evaluations.append(added_eval)
        
        # Create multi-claim evaluation
        multi_eval = MultiClaimEvaluation(
            target_claim_text=target_claim_text,
            target_claim_index=target_claim_index,
            target_correct_pdf=target_correct_pdf,
            added_claims=added_claims,
            joined_query=joined_query,
            target_evaluation=target_evaluation,
            added_evaluations=added_evaluations,
        )
        multi_eval.compute_aggregates()
        
        return multi_eval
    
    def evaluate_multi_claim_with_document_level_ranker(
        self,
        target_claim_text: str,
        target_claim_index: int,
        target_correct_pdf: str,
        added_claims: List[Dict[str, str]],
        print_output: bool = False
    ) -> MultiClaimEvaluation:
        """Evaluate a joined multi-claim query using document-level ranker.
        
        Args:
            target_claim_text: The target claim
            target_claim_index: Index of target claim
            target_correct_pdf: Correct PDF for target claim
            added_claims: List of dicts with added claims
            print_output: Whether to print detailed output
            
        Returns:
            MultiClaimEvaluation with results
        """
        # Join claims
        all_claim_texts = [target_claim_text] + [c["claim_text"] for c in added_claims]
        joined_query = self.join_separator.join(all_claim_texts)
        
        if print_output:
            print(f"    Joined query: {joined_query[:100]}...")
        
        # Embed query
        query_embedding = embed_query(self.embedder, joined_query)
        
        # Run reranker
        pdf_stats = document_level_pdf_rerank(
            query=joined_query,
            query_embedding=query_embedding,
            client=self.client,
            k_expanded=self.k_expanded,
            top_k_global_search=self.top_k_global_search,
            top_k_discovery_threshold=self.top_k_discovery_threshold,
            print_output=False,
        )
        
        # Convert PDFStats to result format
        retrieval_results = [
            {"pdf_name": stat.pdf_id, "title": stat.title}
            for stat in pdf_stats
        ]
        
        # Evaluate target claim
        target_evaluation = self.evaluate_claim(
            claim_text=target_claim_text,
            claim_index=target_claim_index,
            correct_pdf=target_correct_pdf,
            retrieval_results=retrieval_results,
        )
        
        # Evaluate each added claim
        added_evaluations = []
        for added_claim in added_claims:
            added_eval = self.evaluate_claim(
                claim_text=added_claim["claim_text"],
                claim_index=added_claim["claim_index"],
                correct_pdf=added_claim["pdf_name"],
                retrieval_results=retrieval_results,
            )
            added_evaluations.append(added_eval)
        
        # Create multi-claim evaluation
        multi_eval = MultiClaimEvaluation(
            target_claim_text=target_claim_text,
            target_claim_index=target_claim_index,
            target_correct_pdf=target_correct_pdf,
            added_claims=added_claims,
            joined_query=joined_query,
            target_evaluation=target_evaluation,
            added_evaluations=added_evaluations,
        )
        multi_eval.compute_aggregates()
        
        return multi_eval
    
    def evaluate_multi_claims_with_full_pipeline(
        self,
        claims: Dict[str, str],
        correct_pdf: str,
        claim_type: str,
        all_claims_data: Dict[str, Dict[str, Any]],
        print_output: bool = False
    ) -> MultiClaimTypeResults:
        """Evaluate multiple claims with random additions using full pipeline.
        
        Args:
            claims: Dictionary mapping claim indices to claim texts
            correct_pdf: The PDF name these claims should retrieve
            claim_type: "general" or "detailed"
            all_claims_data: All claims data for random selection
            print_output: Whether to print detailed output
            
        Returns:
            MultiClaimTypeResults with all evaluations
        """
        results = MultiClaimTypeResults(
            claim_type=claim_type,
            num_added_claims=self.num_added_claims
        )
        
        for claim_idx_str, claim_text in claims.items():
            claim_idx = int(claim_idx_str)
            
            if print_output:
                print(f"\n  Evaluating {claim_type} claim {claim_idx} with {self.num_added_claims} added claims...")
            
            # Select random claims from other PDFs
            try:
                added_claims = self.select_random_claims(
                    all_claims_data=all_claims_data,
                    exclude_pdf=correct_pdf,
                    num_claims=self.num_added_claims,
                    claim_type=claim_type,
                )
            except ValueError as e:
                print(f"    ✗ Error selecting random claims: {e}")
                continue
            
            # Evaluate multi-claim
            try:
                multi_eval = self.evaluate_multi_claim_with_full_pipeline(
                    target_claim_text=claim_text,
                    target_claim_index=claim_idx,
                    target_correct_pdf=correct_pdf,
                    added_claims=added_claims,
                    print_output=print_output,
                )
                
                results.evaluations.append(multi_eval)
                
                if print_output:
                    print(f"    ✓ Avg rank: {multi_eval.mean_chunk_rank_position:.2f if multi_eval.mean_chunk_rank_position else 'N/A'}, "
                          f"Avg top-1: {multi_eval.mean_top1:.2%}, Avg top-5: {multi_eval.mean_top5:.2%}")
                
            except Exception as e:
                print(f"    ✗ Error evaluating multi-claim {claim_idx}: {e}")
                raise e
        
        # Compute aggregates
        results.compute_aggregates()
        return results
    
    def evaluate_multi_claims_with_document_level_ranker(
        self,
        claims: Dict[str, str],
        correct_pdf: str,
        claim_type: str,
        all_claims_data: Dict[str, Dict[str, Any]],
        print_output: bool = False
    ) -> MultiClaimTypeResults:
        """Evaluate multiple claims with random additions using document-level ranker.
        
        Args:
            claims: Dictionary mapping claim indices to claim texts
            correct_pdf: The PDF name these claims should retrieve
            claim_type: "general" or "detailed"
            all_claims_data: All claims data for random selection
            print_output: Whether to print detailed output
            
        Returns:
            MultiClaimTypeResults with all evaluations
        """
        results = MultiClaimTypeResults(
            claim_type=claim_type,
            num_added_claims=self.num_added_claims
        )
        
        for claim_idx_str, claim_text in claims.items():
            claim_idx = int(claim_idx_str)
            
            if print_output:
                print(f"\n  Evaluating {claim_type} claim {claim_idx} with {self.num_added_claims} added claims...")
            
            # Select random claims from other PDFs
            try:
                added_claims = self.select_random_claims(
                    all_claims_data=all_claims_data,
                    exclude_pdf=correct_pdf,
                    num_claims=self.num_added_claims,
                    claim_type=claim_type,
                )
            except ValueError as e:
                print(f"    ✗ Error selecting random claims: {e}")
                continue
            
            # Evaluate multi-claim
            try:
                multi_eval = self.evaluate_multi_claim_with_document_level_ranker(
                    target_claim_text=claim_text,
                    target_claim_index=claim_idx,
                    target_correct_pdf=correct_pdf,
                    added_claims=added_claims,
                    print_output=print_output,
                )
                
                results.evaluations.append(multi_eval)
                
                if print_output:
                    print(f"    ✓ Avg rank: {multi_eval.mean_chunk_rank_position:.2f if multi_eval.mean_chunk_rank_position else 'N/A'}, "
                          f"Avg top-1: {multi_eval.mean_top1:.2%}, Avg top-5: {multi_eval.mean_top5:.2%}")
                
            except Exception as e:
                print(f"    ✗ Error evaluating multi-claim {claim_idx}: {e}")
                raise e
        
        # Compute aggregates
        results.compute_aggregates()
        return results
    
    def evaluate_pdf_multi_claims(
        self,
        claims_file: str,
        all_claims_data: Dict[str, Dict[str, Any]],
        print_output: bool = True
    ) -> MultiClaimPDFEvaluation:
        """Evaluate all claims from a PDF with random additions.
        
        Args:
            claims_file: Path to the claims JSON file
            all_claims_data: All claims data for random selection
            print_output: Whether to print detailed output
            
        Returns:
            MultiClaimPDFEvaluation with complete results
        """
        # Load claims
        with open(claims_file, 'r', encoding='utf-8') as f:
            claims_data = json.load(f)
        
        pdf_name = claims_data['pdf_name']
        general_claims = claims_data['general_claims']
        detailed_claims = claims_data['detailed_claims']
        
        print(f"\n{'='*80}")
        print(f"Multi-Claim Evaluation: {pdf_name}")
        print(f"Adding {self.num_added_claims} random claim(s) per query")
        print(f"{'='*80}")
        
        # Evaluate with full pipeline
        print(f"\n🔹 Full Pipeline Multi-Claim Evaluation")
        print(f"  General claims:")
        full_pipeline_general = self.evaluate_multi_claims_with_full_pipeline(
            claims=general_claims,
            correct_pdf=pdf_name,
            claim_type="general",
            all_claims_data=all_claims_data,
            print_output=print_output
        )
        
        print(f"\n  Detailed claims:")
        full_pipeline_detailed = self.evaluate_multi_claims_with_full_pipeline(
            claims=detailed_claims,
            correct_pdf=pdf_name,
            claim_type="detailed",
            all_claims_data=all_claims_data,
            print_output=print_output
        )
        
        # Evaluate with document-level ranker
        print(f"\n🔹 Document-Level Ranker Multi-Claim Evaluation")
        print(f"  General claims:")
        document_level_ranker_general = self.evaluate_multi_claims_with_document_level_ranker(
            claims=general_claims,
            correct_pdf=pdf_name,
            claim_type="general",
            all_claims_data=all_claims_data,
            print_output=print_output
        )
        
        print(f"\n  Detailed claims:")
        document_level_ranker_detailed = self.evaluate_multi_claims_with_document_level_ranker(
            claims=detailed_claims,
            correct_pdf=pdf_name,
            claim_type="detailed",
            all_claims_data=all_claims_data,
            print_output=print_output
        )
        
        # Create MultiClaimPDFEvaluation
        pdf_eval = MultiClaimPDFEvaluation(
            pdf_name=pdf_name,
            num_added_claims=self.num_added_claims,
            full_pipeline_general=full_pipeline_general,
            full_pipeline_detailed=full_pipeline_detailed,
            document_level_ranker_general=document_level_ranker_general,
            document_level_ranker_detailed=document_level_ranker_detailed,
        )
        
        # Print summary
        self._print_multi_claim_summary(pdf_eval)
        
        return pdf_eval
    
    def _print_multi_claim_summary(self, pdf_eval: MultiClaimPDFEvaluation):
        """Print summary of multi-claim evaluation results."""
        print(f"\n{'='*80}")
        print(f"MULTI-CLAIM SUMMARY: {pdf_eval.pdf_name}")
        print(f"Number of added claims: {pdf_eval.num_added_claims}")
        print(f"{'='*80}")
        
        print(f"\n📊 Full Pipeline Multi-Claim Results:")
        print(f"  General Claims:")
        self._print_multi_claim_type_summary(pdf_eval.full_pipeline_general)
        print(f"  Detailed Claims:")
        self._print_multi_claim_type_summary(pdf_eval.full_pipeline_detailed)
        
        print(f"\n📊 Document-Level Ranker Multi-Claim Results:")
        print(f"  General Claims:")
        self._print_multi_claim_type_summary(pdf_eval.document_level_ranker_general)
        print(f"  Detailed Claims:")
        self._print_multi_claim_type_summary(pdf_eval.document_level_ranker_detailed)
    
    def _print_multi_claim_type_summary(self, results: MultiClaimTypeResults):
        """Print summary for one multi-claim type."""
        print(f"    Mean Rank Position: {results.mean_rank_position:.2f}" if results.mean_rank_position else "    Mean Rank Position: N/A")
        print(f"    Top-1 Accuracy: {results.mean_top1:.2%}" if results.mean_top1 is not None else "    Top-1 Accuracy: N/A")
        print(f"    Top-3 Accuracy: {results.mean_top3:.2%}" if results.mean_top3 is not None else "    Top-3 Accuracy: N/A")
        print(f"    Top-5 Accuracy: {results.mean_top5:.2%}" if results.mean_top5 is not None else "    Top-5 Accuracy: N/A")
        print(f"    Top-10 Accuracy: {results.mean_top10:.2%}" if results.mean_top10 is not None else "    Top-10 Accuracy: N/A")


def batch_evaluate_multi_claims(
    input_dir: str,
    output_dir: str,
    chroma_dir: str,
    model_id: str,
    num_added_claims: int = 1,
    join_separator: str = " ",
    to_cuda: bool = False,
    print_output: bool = True,
    random_seed: Optional[int] = None,
) -> Dict[str, str]:
    """Batch evaluate all claims files with random claim additions.
    
    Args:
        input_dir: Directory containing claims JSON files
        output_dir: Directory to save evaluation results
        chroma_dir: Path to Chroma database
        model_id: Embedding model ID
        num_added_claims: Number of random claims to add to each target claim
        join_separator: Separator for joining claims
        to_cuda: Whether to use CUDA
        print_output: Whether to print detailed output
        random_seed: Random seed for reproducibility (optional)
        
    Returns:
        Dictionary mapping PDF names to output file paths
    """
    import glob
    import random
    
    if random_seed is not None:
        random.seed(random_seed)
        print(f"🎲 Random seed set to: {random_seed}")
    
    # Get all claims files
    claims_files = glob.glob(os.path.join(input_dir, "*_claims.json"))
    
    print(f"Processing {len(claims_files)} claims files with multi-claim evaluation...")
    print(f"Number of added claims per query: {num_added_claims}")
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print("=" * 80)
    
    # Create evaluator
    evaluator = MultiClaimEvaluator(
        chroma_dir=chroma_dir,
        model_id=model_id,
        to_cuda=to_cuda,
        num_added_claims=num_added_claims,
        join_separator=join_separator,
    )
    
    # Load all claims data once for random selection
    print("\n📂 Loading all claims data...")
    all_claims_data = evaluator.load_all_claims_from_directory(input_dir)
    print(f"✓ Loaded {len(all_claims_data)} PDF claims files")
    
    saved_files = {}
    skipped_files = {}
    
    for i, claims_file in enumerate(claims_files, 1):
        basename = os.path.basename(claims_file)
        output_basename = basename.replace('_claims.json', f'_multi_claim_evaluation_n{num_added_claims}.json')
        output_path = os.path.join(output_dir, output_basename)
        
        # Check if evaluation already exists
        if os.path.exists(output_path):
            print(f"\n[{i}/{len(claims_files)}] Skipping: {basename} (already evaluated)")
            try:
                with open(output_path, 'r', encoding='utf-8') as f:
                    existing_eval = json.load(f)
                    skipped_files[existing_eval['pdf_name']] = output_path
            except Exception as e:
                print(f"  ⚠ Warning: Could not load existing evaluation: {e}")
                skipped_files[basename] = output_path
            continue
        
        print(f"\n[{i}/{len(claims_files)}] Processing: {basename}")
        
        try:
            # Evaluate
            pdf_eval = evaluator.evaluate_pdf_multi_claims(
                claims_file=claims_file,
                all_claims_data=all_claims_data,
                print_output=print_output
            )
            
            # Save results
            os.makedirs(output_dir, exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(pdf_eval.to_dict(), f, indent=2, ensure_ascii=False)
            
            saved_files[pdf_eval.pdf_name] = output_path
            print(f"  ✓ Saved to: {output_path}")
            
        except Exception as e:
            print(f"  ✗ Error processing {basename}: {e}")
    
    print("\n" + "=" * 80)
    print(f"Multi-Claim Evaluation Completed!")
    print(f"  Newly evaluated: {len(saved_files)} files")
    print(f"  Skipped (already done): {len(skipped_files)} files")
    print(f"  Total: {len(saved_files) + len(skipped_files)} files")
    print(f"Results saved to: {output_dir}")
    
    # Merge both dictionaries for return
    all_files = {**saved_files, **skipped_files}
    return all_files


if __name__ == "__main__":
    # Configuration
    REPO_PATH = os.getenv("REPO_PATH", "")
    CHROMA_DIR = f"{REPO_PATH}/data/clinical_embeddings/nov25/chroma_db/"
    MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
    
    input_directory = f"{REPO_PATH}/data/clinical_guideline_evaluation/raw_text/"
    output_directory = f"{REPO_PATH}/data/clinical_guideline_evaluation/evaluations/"
    multi_claim_output_directory = f"{REPO_PATH}/data/clinical_guideline_evaluation/multi_claim_evaluations/"
    
    # Example: Evaluate single file (single-claim mode - original behavior)
    single_file = f"{input_directory}/kaposi_claims.json"
    
    # result = evaluate_claims_file(
    #     claims_file=single_file,
    #     chroma_dir=CHROMA_DIR,
    #     model_id=MODEL_ID,
    #     output_dir=output_directory,
    #     to_cuda=True,
    #     print_output=True
    # )
    
    # Example: Batch evaluate single claims (original behavior - uncomment to use)
    # batch_evaluate_claims(
    #     input_dir=input_directory,
    #     output_dir=output_directory,
    #     chroma_dir=CHROMA_DIR,
    #     model_id=MODEL_ID,
    #     to_cuda=True,
    #     print_output=False
    # )
    
    # Example: Batch evaluate multi-claims (NEW - with 1 added claim)
    batch_evaluate_multi_claims(
        input_dir=input_directory,
        output_dir=multi_claim_output_directory,
        chroma_dir=CHROMA_DIR,
        model_id=MODEL_ID,
        num_added_claims=1,
        to_cuda=True,
        print_output=False,
        random_seed=42,  # For reproducibility
    )
    
    # Example: Batch evaluate multi-claims with 2 added claims (uncomment to use)
    # batch_evaluate_multi_claims(
    #     input_dir=input_directory,
    #     output_dir=multi_claim_output_directory,
    #     chroma_dir=CHROMA_DIR,
    #     model_id=MODEL_ID,
    #     num_added_claims=2,
    #     to_cuda=True,
    #     print_output=False,
    #     random_seed=42,
    # )
