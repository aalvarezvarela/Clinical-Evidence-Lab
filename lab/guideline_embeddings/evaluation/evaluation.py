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


if __name__ == "__main__":
    # Configuration
    REPO_PATH = os.getenv("REPO_PATH", "")
    CHROMA_DIR = f"{REPO_PATH}/data/clinical_embeddings/nov25/chroma_db/"
    MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
    
    input_directory = f"{REPO_PATH}/data/clinical_guideline_evaluation/raw_text/"
    output_directory = f"{REPO_PATH}/data/clinical_guideline_evaluation/evaluations/"
    
    # Example: Evaluate single file
    single_file = f"{input_directory}/kaposi_claims.json"
    
    # result = evaluate_claims_file(
    #     claims_file=single_file,
    #     chroma_dir=CHROMA_DIR,
    #     model_id=MODEL_ID,
    #     output_dir=output_directory,
    #     to_cuda=True,
    #     print_output=True
    # )
    
    # Example: Batch evaluate (uncomment to use)
    batch_evaluate_claims(
        input_dir=input_directory,
        output_dir=output_directory,
        chroma_dir=CHROMA_DIR,
        model_id=MODEL_ID,
        to_cuda=True,
        print_output=False
    )
