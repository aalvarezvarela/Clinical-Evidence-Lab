import os
from pathlib import Path
import sys
from typing import Any, Dict, Optional

import dotenv

dotenv.load_dotenv()
REPO_PATH = os.getenv("REPO_PATH")
sys.path.append(REPO_PATH)

from drug_evaluator.call_drug_evaluator import rank_drugs_with_llm
from query_chroma.create_queries import RAGQueryBuilder, load_json
from query_chroma.pdf_reranker import document_level_pdf_rerank
from query_chroma.query_rerankers import (
    embed_query,
    get_client,
    load_embedder,
    rerank_guidelines_chunks,
)

def create_all_queries(
    query_builder: RAGQueryBuilder,
    embedder,
    candidates_per_query: int = 5,
    categories_per_query: int = 10,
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
) -> Dict[int, Dict[str, Any]]:
    """Merge and deduplicate reranked evidence collected from query variants."""
    all_results = []

    if queries_dict["disease_query"]["query"]:
        print("   Searching with disease query...")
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
        )
        for _, data in disease_results.items():
            data["query_type"] = "disease"
            all_results.append(data)

    if queries_dict["patient_data_query"]["query"]:
        print("   Searching with patient data query...")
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
        )
        for _, data in patient_results.items():
            data["query_type"] = "patient_data"
            all_results.append(data)

    for idx, candidate_query_item in enumerate(queries_dict["candidate_queries"]):
        if candidate_query_item["query"]:
            print(f"   Searching with candidate query {idx + 1}...")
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
            )
            for _, data in candidate_results.items():
                data["query_type"] = f"candidate_{idx}"
                all_results.append(data)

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

    print("\nFinished combined reranking")
    print(f"   Combined {len(all_results)} results from all queries")
    print(f"   After deduplication: {len(deduplicated_results)} unique results")
    print(f"   Final top-{max_evidence_passages}: {len(ranked_passages)} passages")

    return ranked_passages


def run_drug_substitution_pipeline(
    payload_path: str,
    chroma_name: str = "nov25",
    model_id: str = "Qwen/Qwen3-Embedding-0.6B",
    top_n_pdfs: int = 6,
    detail_top_k: int = 60,
    max_evidence_passages: int = 120,
    evaluation_max_evidence_passages: int = 60,
    reranker_device: str = "cuda",
    reranker_model: str = "ncbi/MedCPT-Cross-Encoder",
    min_representation: int = 1,
    inference_model: str = "gpt-5.2",
    service_tier: str = "flex",
    print_messages: bool = True,
    repo_path: Optional[str] = None,
) -> Dict[str, Any]:
    """End-to-end retrieval + LLM ranking pipeline from a JSON payload file."""
    resolved_repo_path = repo_path or str(Path(__file__).resolve().parents[2])
    chroma_dir = f"{resolved_repo_path}/data/clinical_embeddings/{chroma_name}/chroma_db"

    client = get_client(chroma_dir)
    embedder = load_embedder(model_id)

    payload = load_json(payload_path)
    query_builder = RAGQueryBuilder(payload)

    queries_dict = create_all_queries(query_builder, embedder, categories_per_query=20)

    pdf_stats = document_level_pdf_rerank(
        query=queries_dict["disease_query"]["query"],
        query_embedding=queries_dict["disease_query"]["embedding"],
        client=client,
        k_expanded=5,
        top_k_global_search=50,
        top_k_discovery_threshold=20,
    )
    top_pdf_ids = [stat.pdf_id for stat in pdf_stats[:top_n_pdfs]]

    ranked_passages = get_combined_reranked_results(
        queries_dict=queries_dict,
        client=client,
        top_pdf_ids=top_pdf_ids,
        detail_top_k=detail_top_k,
        max_evidence_passages=max_evidence_passages,
        reranker_device=reranker_device,
        reranker_model=reranker_model,
        min_representation=min_representation,
    )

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
    )

    return {
        "queries": queries_dict,
        "pdf_stats": pdf_stats,
        "top_pdf_ids": top_pdf_ids,
        "ranked_passages": ranked_passages,
        "ranking_result": ranking_result,
    }



def print_ranking_results(result: Dict[str, Any]):
    """
    Pretty print the ranking results.
    
    Args:
        result: Result dictionary from rank_drugs_with_llm
    """
    print("\n" + "="*100)
    print("DRUG RANKING RESULTS")
    print("="*100)
    
    model_info = result.get("model_info", {})
    print(f"\nModel: {model_info.get('model', 'unknown')}")
    print(f"Temperature: {model_info.get('temperature', 'unknown')}")
    print(f"Evidence passages used: {model_info.get('num_evidence_passages', 0)}")
    print(f"Accepted candidates: {model_info.get('num_accepted_candidates', 0)}")
    print(f"Flagged candidates: {model_info.get('num_flagged_candidates', 0)}")
    
    ranked_alternatives = result.get("ranked_alternatives", [])
    
    print(f"\n{'='*100}")
    print(f"RANKED ALTERNATIVES (Best to Worst)")
    print(f"{'='*100}")
    
    for rank, alt in enumerate(ranked_alternatives, 1):
        drug_name = alt.get("drug_name", "Unknown")
        group = alt.get("group", "unknown")
        support = alt.get("support", "unknown")
        passage_ids = alt.get("passage_ids_used", [])
        rationale = alt.get("rationale", "")
        flagged_because = alt.get("flagged_because", None)
        
        print(f"\n[Rank {rank}] {drug_name}")
        print(f"  Group: {group}")
        if flagged_because:
            print(f"  Flagged Because: {flagged_because}")
        print(f"  Support: {support}")
        print(f"  Passage IDs Used: {passage_ids}")
        print(f"  Rationale: {rationale}")



if __name__ == "__main__":
    default_payload_path ="/home/panchojasen/Projects/Watson-Holmes-Lab/data/output_examples/drug-alternatives-2026-02-10T15-28-28.json"

    pipeline_result = run_drug_substitution_pipeline(payload_path=default_payload_path)
    print_ranking_results(pipeline_result["ranking_result"])