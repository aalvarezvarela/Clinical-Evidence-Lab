import os
import configparser
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Optional
import time
import dotenv

dotenv.load_dotenv()
REPO_PATH = os.getenv("REPO_PATH")
sys.path.append(REPO_PATH)

from drug_evaluator.call_drug_evaluator import rank_drugs_with_llm
from query_chroma.create_queries import RAGQueryBuilder, load_json
from query_chroma.pdf_reranker import document_level_pdf_rerank
from query_chroma.query_rerankers import (
    embed_query,
    get_collections,
    get_client,
    get_reranker_type_from_model,
    load_embedder,
    load_reranker_assets,
    release_reranker_assets,
    rerank_guidelines_chunks,
)


DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.ini")


def _normalize_verbose(verbose: Optional[int], default: int = 1) -> int:
    """Clamp verbose to supported levels: 0 (silent), 1 (summary), 2 (debug)."""
    if verbose is None:
        return default
    try:
        value = int(verbose)
    except (TypeError, ValueError):
        return default
    return max(0, min(2, value))


def _vprint(verbose: int, level: int, *args, **kwargs) -> None:
    """Print only when the configured verbosity reaches the required level."""
    if verbose >= level:
        print(*args, **kwargs)


def _load_pipeline_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load pipeline defaults from INI config."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    parser = configparser.ConfigParser()
    parser.read(path)

    section = parser["pipeline"] if "pipeline" in parser else {}

    def _get_str(key: str, fallback: str) -> str:
        return section.get(key, fallback) if hasattr(section, "get") else fallback

    def _get_int(key: str, fallback: int) -> int:
        if hasattr(section, "getint"):
            return section.getint(key, fallback=fallback)
        return fallback

    def _get_float(key: str, fallback: float) -> float:
        if hasattr(section, "getfloat"):
            return section.getfloat(key, fallback=fallback)
        return fallback

    def _get_bool(key: str, fallback: bool) -> bool:
        if hasattr(section, "getboolean"):
            return section.getboolean(key, fallback=fallback)
        return fallback

    return {
        "chroma_name": _get_str("chroma_name", "nov25"),
        "model_id": _get_str("model_id", "Qwen/Qwen3-Embedding-0.6B"),
        "top_n_pdfs": _get_int("top_n_pdfs", 6),
        "detail_top_k": _get_int("detail_top_k", 60),
        "max_evidence_passages": _get_int("max_evidence_passages", 120),
        "evaluation_max_evidence_passages": _get_int("evaluation_max_evidence_passages", 60),
        "reranker_device": _get_str("reranker_device", "cuda"),
        "reranker_model": _get_str("reranker_model", "ncbi/MedCPT-Cross-Encoder"),
        "min_representation": _get_int("min_representation", 1),
        "inference_model": _get_str("inference_model", "gpt-5.2"),
        "service_tier": _get_str("service_tier", "flex"),
        "verbose": _get_int("verbose", 1),
        "print_messages": _get_bool("print_messages", True),
        "repo_path": _get_str("repo_path", ""),
        "candidates_per_query": _get_int("candidates_per_query", 6),
        "categories_per_query": _get_int("categories_per_query", 25),
        "similarity_threshold": _get_float("similarity_threshold", 0.95),
        "k_expanded": _get_int("k_expanded", 5),
        "top_k_global_search": _get_int("top_k_global_search", 50),
        "top_k_discovery_threshold": _get_int("top_k_discovery_threshold", 20),
    }


def create_all_queries(
    query_builder: RAGQueryBuilder,
    embedder,
    candidates_per_query: int = 6,
    categories_per_query: int = 15,
    similarity_threshold: float = 0.95,
) -> Dict[str, Any]:
    """Generate and embed all retrieval queries from a payload-backed query builder."""
    disease_query = query_builder.build_disease_query()
    patient_data_query = query_builder.patient_record()
    candidate_queries_list = query_builder.candidate_classification_queries(
        similarity_threshold=similarity_threshold,
        candidates_per_query=candidates_per_query,
        categories_per_query=categories_per_query,
    )
    summary = query_builder.candidate_decision_summary_sentences()

    return {
        "disease_query": {
            "query": disease_query,
            "embedding": embed_query(embedder, disease_query) if disease_query else None,
        },
        "patient_data_query": {
            "query": patient_data_query,
            "embedding": embed_query(embedder, patient_data_query) if patient_data_query else None,
        },
        "candidate_queries": [
            {"query": query, "embedding": embed_query(embedder, query)}
            for query in candidate_queries_list
        ],
        "drugs_accepted": {
            "query": summary.get("accepted", ""),
        },
        "drugs_flagged": {
            "query": summary.get("flagged", ""),
        },
        "substitution_statement": {
            "query": query_builder.build_disease_query(include_prev=False),
        },
    }


def get_combined_reranked_results(
    queries_dict: Dict[str, Any],
    client,
    top_pdf_ids,
    detail_top_k: int = 20,
    max_evidence_passages: int = 40,
    reranker_device: str = "cuda",
    reranker_model: str = "ncbi/MedCPT-Cross-Encoder",
    min_representation: int = 1,
    only_positive_scores: bool = True,
    verbose: int = 1,
) -> Dict[int, Dict[str, Any]]:
    """Merge and deduplicate reranked evidence collected from query variants."""
    all_results = []
    cols = get_collections(client, verbose=verbose)
    reranker_type = get_reranker_type_from_model(reranker_model)
    reranker_assets = load_reranker_assets(
        model_type=reranker_type,
        model_name=reranker_model,
        device=reranker_device,
        verbose=verbose,
    )

    try:
        if queries_dict["disease_query"]["query"]:
            _vprint(verbose, 2, "   Searching with disease query...")
            disease_results = rerank_guidelines_chunks(
                query=queries_dict["disease_query"]["query"],
                query_embedding=queries_dict["disease_query"]["embedding"],
                client=client,
                top_k=detail_top_k,
                pdf_name_filter=top_pdf_ids,
                reranker_device=reranker_device,
                reranker_model=reranker_model,
                print_results=False,
                min_representation=min_representation,
                collections=cols,
                reranker_assets=reranker_assets,
                verbose=verbose,
            )
            for _, data in disease_results.items():
                data["query_type"] = "disease"
                all_results.append(data)

        if queries_dict["patient_data_query"]["query"]:
            _vprint(verbose, 2, "   Searching with patient data query...")
            patient_results = rerank_guidelines_chunks(
                query=queries_dict["patient_data_query"]["query"],
                query_embedding=queries_dict["patient_data_query"]["embedding"],
                client=client,
                top_k=detail_top_k,
                pdf_name_filter=top_pdf_ids,
                reranker_device=reranker_device,
                reranker_model=reranker_model,
                print_results=False,
                min_representation=min_representation,
                collections=cols,
                reranker_assets=reranker_assets,
                verbose=verbose,
            )
            for _, data in patient_results.items():
                data["query_type"] = "patient_data"
                all_results.append(data)

        for idx, candidate_query_item in enumerate(queries_dict["candidate_queries"]):
            if candidate_query_item["query"]:
                _vprint(verbose, 2, f"   Searching with candidate query {idx + 1}...")
                candidate_results = rerank_guidelines_chunks(
                    query=candidate_query_item["query"],
                    query_embedding=candidate_query_item["embedding"],
                    client=client,
                    top_k=detail_top_k,
                    pdf_name_filter=top_pdf_ids,
                    reranker_device=reranker_device,
                    reranker_model=reranker_model,
                    print_results=False,
                    min_representation=min_representation,
                    collections=cols,
                    reranker_assets=reranker_assets,
                    verbose=verbose,
                )
                for _, data in candidate_results.items():
                    data["query_type"] = f"candidate_{idx}"
                    all_results.append(data)
    finally:
        release_reranker_assets(reranker_assets)

    all_results.sort(key=lambda x: x.get("reranker_score", 0), reverse=True)

    seen_texts = set()
    deduplicated_results = []
    query_types_seen = set()

    for result in all_results:
        query_type = result.get("query_type", "unknown")
        text = result.get("text", "")
        reranker_score = result.get("reranker_score", 0)

        if query_type not in query_types_seen and text and text not in seen_texts and reranker_score > 0:
            seen_texts.add(text)
            query_types_seen.add(query_type)
            deduplicated_results.append(result)

    for result in all_results:
        text = result.get("text", "")
        if text and text not in seen_texts:
            seen_texts.add(text)
            deduplicated_results.append(result)

    final_results = deduplicated_results[:max_evidence_passages]

    if only_positive_scores:
        final_results = [r for r in final_results if r.get("reranker_score", 0) > 0]

    final_results = sorted(final_results, key=lambda x: x.get("reranker_score", 0), reverse=True)
    ranked_passages = {i: result for i, result in enumerate(final_results)}

    _vprint(verbose, 1, "\nFinished combined reranking")
    _vprint(verbose, 1, f"   Combined {len(all_results)} results from all queries")
    _vprint(verbose, 1, f"   After deduplication: {len(deduplicated_results)} unique results")
    _vprint(verbose, 1, f"   Final top-{max_evidence_passages}: {len(ranked_passages)} passages")

    return ranked_passages


def run_drug_substitution_pipeline(
    payload_path: str,
    chroma_name: Optional[str] = None,
    model_id: Optional[str] = None,
    top_n_pdfs: Optional[int] = None,
    detail_top_k: Optional[int] = None,
    max_evidence_passages: Optional[int] = None,
    evaluation_max_evidence_passages: Optional[int] = None,
    reranker_device: Optional[str] = None,
    reranker_model: Optional[str] = None,
    min_representation: Optional[int] = None,
    inference_model: Optional[str] = None,
    service_tier: Optional[str] = None,
    print_messages: Optional[bool] = None,
    verbose: Optional[int] = None,
    repo_path: Optional[str] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> Dict[str, Any]:
    """End-to-end retrieval + LLM ranking pipeline from a JSON payload file."""
    chroma_name = chroma_name or "nov25"
    model_id = model_id or "Qwen/Qwen3-Embedding-0.6B"
    top_n_pdfs = top_n_pdfs if top_n_pdfs is not None else 6
    detail_top_k = detail_top_k if detail_top_k is not None else 60
    max_evidence_passages = (
        max_evidence_passages
        if max_evidence_passages is not None
        else 120
    )
    evaluation_max_evidence_passages = (
        evaluation_max_evidence_passages
        if evaluation_max_evidence_passages is not None
        else 60
    )
    reranker_device = reranker_device or "cuda"
    reranker_model = reranker_model or "ncbi/MedCPT-Cross-Encoder"
    min_representation = (
        min_representation if min_representation is not None else 1
    )
    inference_model = inference_model or "gpt-5.2"
    service_tier = service_tier or "flex"
    default_verbose = 2 if print_messages else 1
    if print_messages is None:
        default_verbose = 1
    verbose = _normalize_verbose(verbose, default=default_verbose)
    print_messages = print_messages if print_messages is not None else verbose >= 2

    resolved_repo_path = repo_path or str(Path(__file__).resolve().parents[2])
    chroma_dir = f"{resolved_repo_path}/data/clinical_embeddings/{chroma_name}/chroma_db"

    def _notify(stage: str, progress: float) -> None:
        if progress_callback is None:
            return
        progress_callback(stage, max(0.0, min(1.0, float(progress))))

    _notify("Connecting to vector database and loading embedder", 0.05)
    client = get_client(chroma_dir)
    embedder = load_embedder(model_id)

    _notify("Parsing payload and building retrieval queries", 0.15)
    payload = load_json(payload_path)
    query_builder = RAGQueryBuilder(payload)

    queries_dict = create_all_queries(
        query_builder,
        embedder,
        candidates_per_query=6,
        categories_per_query=25,
        similarity_threshold=0.95,
    )

    start_time = time.time()

    _notify("Selecting top clinical guidelines", 0.35)
    pdf_stats = document_level_pdf_rerank(
        query=queries_dict["disease_query"]["query"],
        query_embedding=queries_dict["disease_query"]["embedding"],
        client=client,
        k_expanded=5,
        top_k_global_search=50,
        top_k_discovery_threshold=20,
        verbose=verbose,
    )
    top_pdf_ids = [stat.pdf_id for stat in pdf_stats[:top_n_pdfs]]

    _notify("Running detailed passage retrieval and reranking", 0.60)
    ranked_passages = get_combined_reranked_results(
        queries_dict=queries_dict,
        client=client,
        top_pdf_ids=top_pdf_ids,
        detail_top_k=detail_top_k,
        max_evidence_passages=max_evidence_passages,
        reranker_device=reranker_device,
        reranker_model=reranker_model,
        min_representation=min_representation,
        verbose=verbose,
    )

    _vprint(verbose, 1, f"\nTotal retrieval and reranking time: {time.time() - start_time:.2f} seconds")
    
    _notify("Ranking substitution candidates with LLM", 0.85)
    ranking_result = rank_drugs_with_llm(
        original_request=queries_dict["substitution_statement"]["query"],
        patient_information=queries_dict["patient_data_query"]["query"],
        accepted_candidates=queries_dict["drugs_accepted"]["query"],
        flagged_candidates=queries_dict["drugs_flagged"]["query"],
        ranked_passages=ranked_passages,
        max_evidence_passages=evaluation_max_evidence_passages,
        inference_model=inference_model,
        service_tier=service_tier,
        print_messages=print_messages,
        verbose=verbose,
    )
    _vprint(verbose, 1, f"\nTotal time {time.time() - start_time:.2f} seconds")
    _notify("Pipeline complete", 1.0)

    return {
        "queries": queries_dict,
        "pdf_stats": pdf_stats,
        "top_pdf_ids": top_pdf_ids,
        "ranked_passages": ranked_passages,
        "ranking_result": ranking_result,
    }



def print_ranking_results(result: Dict[str, Any], verbose: int = 1):
    """
    Pretty print the ranking results.
    
    Args:
        result: Result dictionary from rank_drugs_with_llm
    """
    verbose = _normalize_verbose(verbose)
    _vprint(verbose, 1, "\n" + "="*100)
    _vprint(verbose, 1, "DRUG RANKING RESULTS")
    _vprint(verbose, 1, "="*100)
    
    model_info = result.get("model_info", {})
    _vprint(verbose, 1, f"\nModel: {model_info.get('model', 'unknown')}")
    _vprint(verbose, 1, f"Temperature: {model_info.get('temperature', 'unknown')}")
    _vprint(verbose, 1, f"Evidence passages used: {model_info.get('num_evidence_passages', 0)}")
    _vprint(verbose, 1, f"Accepted candidates: {model_info.get('num_accepted_candidates', 0)}")
    _vprint(verbose, 1, f"Flagged candidates: {model_info.get('num_flagged_candidates', 0)}")
    
    ranked_alternatives = result.get("ranked_alternatives", [])
    
    _vprint(verbose, 1, f"\n{'='*100}")
    _vprint(verbose, 1, "RANKED ALTERNATIVES (Best to Worst)")
    _vprint(verbose, 1, f"{'='*100}")
    
    for rank, alt in enumerate(ranked_alternatives, 1):
        drug_name = alt.get("drug_name", "Unknown")
        group = alt.get("group", "unknown")
        support = alt.get("support", "unknown")
        passage_ids = alt.get("passage_ids_used", [])
        rationale = alt.get("rationale", "")
        flagged_because = alt.get("flagged_because", None)
        
        _vprint(verbose, 1, f"\n[Rank {rank}] {drug_name}")
        _vprint(verbose, 1, f"  Group: {group}")
        if flagged_because:
            _vprint(verbose, 1, f"  Flagged Because: {flagged_because}")
        _vprint(verbose, 1, f"  Support: {support}")
        _vprint(verbose, 1, f"  Passage IDs Used: {passage_ids}")
        _vprint(verbose, 1, f"  Rationale: {rationale}")



if __name__ == "__main__":
    cfg = _load_pipeline_config()
    default_payload_path = str(
        Path(__file__).resolve().parents[2]
        / "data/output_examples/drug-alternatives-2026-02-10T15-28-28.json"
    )

    pipeline_result = run_drug_substitution_pipeline(
        payload_path=default_payload_path,
        chroma_name=cfg["chroma_name"],
        model_id=cfg["model_id"],
        top_n_pdfs=cfg["top_n_pdfs"],
        detail_top_k=cfg["detail_top_k"],
        max_evidence_passages=cfg["max_evidence_passages"],
        evaluation_max_evidence_passages=cfg["evaluation_max_evidence_passages"],
        reranker_device=cfg["reranker_device"],
        reranker_model=cfg["reranker_model"],
        min_representation=cfg["min_representation"],
        inference_model=cfg["inference_model"],
        service_tier=cfg["service_tier"],
        print_messages=cfg["print_messages"],
        verbose=cfg["verbose"],
        repo_path=cfg["repo_path"] or None,
    )
    print_ranking_results(pipeline_result["ranking_result"], verbose=cfg["verbose"])
