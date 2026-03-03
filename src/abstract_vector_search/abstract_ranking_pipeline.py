from typing import Any, Callable, Dict, Optional
import sys
import os
import dotenv

dotenv.load_dotenv()

REPO_PATH = os.getenv("REPO_PATH", "")

repo_src_path = os.path.join(REPO_PATH, "src")

sys.path.append(repo_src_path)



from abstract_vector_search.evaluator.call_pubmed_abstract_evaluator import (
    print_abstract_ranking_results,
    rank_drugs_with_pubmed_abstracts_llm,
)
from abstract_vector_search.full_pipeline.config import PipelineConfig, normalize_verbose, load_pipeline_config
from abstract_vector_search.retrieval.abstract_retrieval_pipeline import retrieve_rerank_select_abstracts


def _vprint(verbose: int, level: int, *args, **kwargs) -> None:
    if verbose >= level:
        print(*args, **kwargs)


def run_full_abstract_ranking_pipeline(
    payload_path: str,
    abstracts_chroma_dir: str,
    embedder_model_id: str,
    reranker_model: str,
    reranker_device: str,
    retrieval_top_k: int,
    max_total_abstracts: int,
    per_query_top_n: int,
    per_query_positive_score_only: bool,
    patient_minimal: bool,
    max_evidence_abstracts: int,
    inference_model: str,
    service_tier: str,
    print_messages: bool,
    progress_callback: Optional[Callable[[str, float], None]] = None,
    verbose: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute full pipeline: retrieve abstracts and rank drugs with LLM."""
    verbose = normalize_verbose(verbose)

    def _notify(stage: str, progress: float) -> None:
        if progress_callback is None:
            return
        progress_callback(stage, max(0.0, min(1.0, float(progress))))

    _vprint(verbose, 1, "\n" + "=" * 100)
    _vprint(verbose, 1, "FULL ABSTRACT RANKING PIPELINE")
    _vprint(verbose, 1, "=" * 100)

    _notify("Loading retrieval components", 0.08)
    _vprint(verbose, 1, "\n[Step 1/2] Retrieving and reranking PubMed abstracts...")
    _notify("Retrieving and reranking PubMed abstracts", 0.25)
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
    _notify("Preparing evidence and candidate context", 0.70)

    _vprint(verbose, 1, "\n[Step 2/2] Ranking drugs with LLM using abstract evidence...")
    _notify("Ranking substitution candidates with LLM", 0.85)
    original_request = queries_dict.get("substitution_statement", {}).get("query", "")
    patient_information = queries_dict.get("patient_information", "")
    accepted_candidates = queries_dict.get("drugs_accepted", {}).get("query", "No accepted candidates")
    flagged_candidates = queries_dict.get("drugs_flagged", {}).get("query", "No flagged candidates")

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
    _notify("Pipeline complete", 1.0)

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

    if verbose >= 1:
        print_abstract_ranking_results(ranking_result, verbose=verbose)

    return final_result




if __name__ == "__main__":
    
    cfg = load_pipeline_config()

    result = run_full_abstract_ranking_pipeline(
        payload_path=cfg.payload_path,
        abstracts_chroma_dir=cfg.abstracts_chroma_dir,
        embedder_model_id=cfg.embedder_model_id,
        reranker_model=cfg.reranker_model,
        reranker_device=cfg.reranker_device,
        retrieval_top_k=cfg.retrieval_top_k,
        max_total_abstracts=cfg.max_total_abstracts,
        per_query_top_n=cfg.per_query_top_n,
        per_query_positive_score_only=cfg.per_query_positive_score_only,
        patient_minimal=cfg.patient_minimal,
        max_evidence_abstracts=cfg.max_evidence_abstracts,
        inference_model=cfg.inference_model,
        service_tier=cfg.service_tier,
        print_messages=cfg.print_messages,
        verbose=cfg.verbose,
    )
