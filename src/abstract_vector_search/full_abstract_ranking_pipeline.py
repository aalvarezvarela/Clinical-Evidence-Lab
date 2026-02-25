"""
Full pipeline for drug ranking using PubMed abstracts:
1. Retrieve and rerank relevant abstracts from vector database
2. Rank candidate drugs using LLM with abstract evidence
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import dotenv

dotenv.load_dotenv()
REPO_PATH = os.getenv("REPO_PATH")
if REPO_PATH:
    sys.path.append(REPO_PATH)

from src.abstract_vector_search.abstract_retrieval_pipeline import (
    retrieve_rerank_select_abstracts,
)
from src.abstract_vector_search.call_pubmed_abstract_evaluator import (
    rank_drugs_with_pubmed_abstracts_llm,
    print_abstract_ranking_results,
)

# ============================================================================
# CONFIGURATION VARIABLES - Modify these to change pipeline behavior
# ============================================================================

# File paths
REPO_ROOT = Path(__file__).resolve().parents[2]
PAYLOAD_PATH = str(REPO_ROOT / "data/output_examples/drug-alternatives-2026-02-10T15-28-28.json")
ABSTRACTS_CHROMA_DIR = str(REPO_ROOT / "db/db_test_abstracts/2024_2025_chroma")

# Abstract retrieval parameters
EMBEDDER_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
RERANKER_MODEL = "ncbi/MedCPT-Cross-Encoder"
RERANKER_DEVICE = "cuda"  # "cuda" or "cpu"
RETRIEVAL_TOP_K = 40
MAX_TOTAL_ABSTRACTS = 50
PER_QUERY_TOP_N = 2
PER_QUERY_POSITIVE_SCORE_ONLY = True
PATIENT_MINIMAL = False

# LLM ranking parameters
MAX_EVIDENCE_ABSTRACTS = 60
INFERENCE_MODEL = "gpt-5.2"
SERVICE_TIER = "default"
PRINT_MESSAGES = False
VERBOSE = 1  # 0=quiet, 1=normal, 2=detailed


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


def run_full_abstract_ranking_pipeline(
    payload_path: Optional[str] = None,
    abstracts_chroma_dir: Optional[str] = None,
    # Abstract retrieval parameters
    embedder_model_id: Optional[str] = None,
    reranker_model: Optional[str] = None,
    reranker_device: Optional[str] = None,
    retrieval_top_k: Optional[int] = None,
    max_total_abstracts: Optional[int] = None,
    per_query_top_n: Optional[int] = None,
    per_query_positive_score_only: Optional[bool] = None,
    patient_minimal: Optional[bool] = None,
    # LLM ranking parameters
    max_evidence_abstracts: Optional[int] = None,
    inference_model: Optional[str] = None,
    service_tier: Optional[str] = None,
    print_messages: Optional[bool] = None,
    verbose: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Execute full pipeline: retrieve abstracts and rank drugs with LLM.

    All parameters are optional and will use configuration variables if not provided.
    Pass parameters to override the default configuration.

    Args:
        payload_path: Path to JSON payload with drug substitution request
        abstracts_chroma_dir: Path to Chroma vector database with abstracts
        output_path: Optional path to save results JSON
        embedder_model_id: Embedding model for retrieval
        reranker_model: Reranker model for abstract selection
        reranker_device: Device for reranker (cuda/cpu)
        retrieval_top_k: Number of candidates to retrieve per query
        max_total_abstracts: Maximum total abstracts to select
        per_query_top_n: Top N abstracts to keep per query
        per_query_positive_score_only: Only keep abstracts with positive reranker score
        patient_minimal: Use minimal patient context in queries
        max_evidence_abstracts: Maximum abstracts to send to LLM
        inference_model: LLM model for ranking
        temperature: LLM temperature
        service_tier: OpenAI service tier
        print_messages: Print LLM messages
        verbose: Verbosity level (0=quiet, 1=normal, 2=detailed)

    Returns:
        Dictionary with complete results including retrieval and ranking
    """
    # Use configuration variables as defaults
    payload_path = payload_path or PAYLOAD_PATH
    abstracts_chroma_dir = abstracts_chroma_dir or ABSTRACTS_CHROMA_DIR
    embedder_model_id = embedder_model_id or EMBEDDER_MODEL_ID
    reranker_model = reranker_model or RERANKER_MODEL
    reranker_device = reranker_device or RERANKER_DEVICE
    retrieval_top_k = retrieval_top_k if retrieval_top_k is not None else RETRIEVAL_TOP_K
    max_total_abstracts = max_total_abstracts if max_total_abstracts is not None else MAX_TOTAL_ABSTRACTS
    per_query_top_n = per_query_top_n if per_query_top_n is not None else PER_QUERY_TOP_N
    per_query_positive_score_only = per_query_positive_score_only if per_query_positive_score_only is not None else PER_QUERY_POSITIVE_SCORE_ONLY
    patient_minimal = patient_minimal if patient_minimal is not None else PATIENT_MINIMAL
    max_evidence_abstracts = max_evidence_abstracts if max_evidence_abstracts is not None else MAX_EVIDENCE_ABSTRACTS
    inference_model = inference_model or INFERENCE_MODEL
    service_tier = service_tier or SERVICE_TIER
    print_messages = print_messages if print_messages is not None else PRINT_MESSAGES
    verbose = verbose if verbose is not None else VERBOSE
    
    verbose = _normalize_verbose(verbose)
    
    _vprint(verbose, 1, "\n" + "=" * 100)
    _vprint(verbose, 1, "FULL ABSTRACT RANKING PIPELINE")
    _vprint(verbose, 1, "=" * 100)

    # Step 1: Retrieve and rerank abstracts
    _vprint(verbose, 1, "\n[Step 1/2] Retrieving and reranking PubMed abstracts...")
    retrieval_result = retrieve_rerank_select_abstracts(
        payload_path=payload_path,
        abstracts_chroma_dir=abstracts_chroma_dir,
        model_id=embedder_model_id,
        reranker_model=reranker_model,
        reranker_device=reranker_device,
        retrieval_top_k=retrieval_top_k,
        max_total_abstracts=max_total_abstracts,
        per_query_top_n=per_query_top_n,
        per_query_positive_score_only=per_query_positive_score_only,
        patient_minimal=patient_minimal,
        verbose=verbose,
    )

    selected_abstracts = retrieval_result.get("selected_abstracts", {})
    queries_dict = retrieval_result.get("queries", {})
    
    _vprint(verbose, 1, f"✓ Selected {len(selected_abstracts)} abstracts")

    # Step 2: Rank drugs with LLM using abstract evidence
    _vprint(verbose, 1, "\n[Step 2/2] Ranking drugs with LLM using abstract evidence...")
    
    # Extract information from queries_dict (already computed in Step 1)
    original_request = queries_dict.get("substitution_statement", {}).get("query", "")
    patient_information = queries_dict.get("patient_information", "")
    accepted_candidates = queries_dict.get("drugs_accepted", {}).get("query", "No accepted candidates")
    flagged_candidates = queries_dict.get("drugs_flagged", {}).get("query", "No flagged candidates")
    
    # Rank drugs with LLM
    ranking_result = rank_drugs_with_pubmed_abstracts_llm(
        original_request=original_request,
        patient_information=patient_information,
        accepted_candidates=accepted_candidates,
        flagged_candidates=flagged_candidates,
        selected_abstracts=selected_abstracts,
        max_evidence_abstracts=max_evidence_abstracts,
        inference_model=inference_model,
        service_tier=service_tier,
        print_messages=print_messages,
        verbose=verbose,
    )
    
    _vprint(verbose, 1, f"✓ Ranked {len(ranking_result.get('ranked_alternatives', []))} alternatives")

    # Combine results
    final_result = {
        "ranked_alternatives": ranking_result.get("ranked_alternatives", []),
        "retrieval_info": {
            "num_abstracts_selected": len(selected_abstracts),
            "num_queries_executed": len(queries_dict.get("candidate_queries", [])),
            "embedder_model": embedder_model_id,
            "reranker_model": reranker_model,
        },
        "ranking_info": ranking_result.get("model_info", {}),
        "original_request": original_request,
        "patient_information": patient_information,
        "selected_abstracts": selected_abstracts,
        "raw_llm_response": ranking_result.get("raw_response", ""),
    }

    # Print results
    if verbose >= 1:
        print_abstract_ranking_results(ranking_result, verbose=verbose)


    return final_result


def main():
    """
    Run the pipeline with configured variables.
    
    To customize behavior, either:
    1. Modify the configuration variables at the top of this file, or
    2. Import and call run_full_abstract_ranking_pipeline() with custom parameters
    """
    result = run_full_abstract_ranking_pipeline()
    
    print(f"\n✓ Pipeline completed. Ranked {len(result['ranked_alternatives'])} alternatives.")


if __name__ == "__main__":
    main()
