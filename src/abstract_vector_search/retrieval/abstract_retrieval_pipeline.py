from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import sys
import os
import dotenv

dotenv.load_dotenv()
REPO_PATH = os.getenv("REPO_PATH")
if REPO_PATH:
    sys.path.append(REPO_PATH)

from src.clinical_guideline_vector_search.query_chroma.create_queries import (
    RAGQueryBuilder,
    load_json,
)
from src.clinical_guideline_vector_search.query_chroma.query_rerankers import (
    embed_query,
    get_client,
    get_reranker_type_from_model,
    load_embedder,
    load_reranker_assets,
    release_reranker_assets,
    rerank_with_model,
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


def _normalize_doi(doi: Any) -> Optional[str]:
    if doi is None:
        return None
    cleaned = str(doi).strip()
    if not cleaned:
        return None
    # Some records store multiple DOI values separated by newlines.
    return cleaned.splitlines()[0].strip() or None


class AbstractRAGQueryBuilder(RAGQueryBuilder):
    """Abstract retrieval specific query builder."""

    def candidate_drug_rag_queries(
        self,
        *,
        include_accepted: bool = True,
        include_flagged: bool = True,
        patient_minimal: bool = False,
    ) -> List[Dict[str, str]]:
        patient_context = self.patient_record(minimal=patient_minimal)
        disease = self.disease
        substituted_drug = self.drug_name()
        candidates_block = self.payload.get("candidates") or {}

        all_candidates: List[Dict[str, str]] = []
        for group_name, include_group in [("accepted", include_accepted), ("flagged", include_flagged)]:
            if not include_group:
                continue
            for candidate in candidates_block.get(group_name) or []:
                candidate_name = str(candidate.get("candidateName", "")).strip()
                if not candidate_name:
                    continue
                all_candidates.append({"group": group_name, "candidate_name": candidate_name})

        seen_names: set[str] = set()
        deduped_candidates: List[Dict[str, str]] = []
        for item in all_candidates:
            key = self._normalize_text(item["candidate_name"])
            if key in seen_names:
                continue
            seen_names.add(key)
            deduped_candidates.append(item)

        queries: List[Dict[str, str]] = []
        for item in deduped_candidates:
            candidate_name = item["candidate_name"]
            group_name = item["group"]

            if disease:
                disease_query = (
                    f"Clinical evidence for treatment of {disease} with {candidate_name}."
                )
            else:
                disease_query = f"Clinical evidence for treatment with {candidate_name}."

            if substituted_drug and disease:
                disease_plus_patient_query = (
                    f"Clinical evidence for substitution of {substituted_drug} with {candidate_name} "
                    f"for treatment of {disease}."
                )
            elif substituted_drug:
                disease_plus_patient_query = (
                    f"Clinical evidence for substitution of {substituted_drug} with {candidate_name}."
                )
            elif disease:
                disease_plus_patient_query = (
                    f"Clinical evidence for substitution to {candidate_name} for treatment of {disease}."
                )
            else:
                disease_plus_patient_query = f"Clinical evidence for substitution to {candidate_name}."

            if patient_context:
                disease_plus_patient_query = (
                    f"{disease_plus_patient_query} Patient data includes: {patient_context}"
                )

            queries.append(
                {
                    "candidate_name": candidate_name,
                    "group": group_name,
                    "variant": "disease_only",
                    "query": disease_query,
                }
            )
            queries.append(
                {
                    "candidate_name": candidate_name,
                    "group": group_name,
                    "variant": "disease_plus_patient_and_substitution",
                    "query": disease_plus_patient_query,
                }
            )

        return queries


def create_all_queries(
    query_builder: AbstractRAGQueryBuilder,
    embedder,
    patient_minimal: bool = False,
) -> Dict[str, Any]:
    """
    Abstract-specific query generation:
    - Build candidate_queries only from candidate drug names
    - Generate exactly two RAG-oriented variants per candidate:
      disease_only and disease_plus_patient_and_substitution
    """
    candidate_query_rows = query_builder.candidate_drug_rag_queries(
        patient_minimal=patient_minimal
    )
    summary = query_builder.candidate_decision_summary_sentences()
    patient_info = query_builder.patient_record(minimal=False)

    candidate_queries = []
    for row in candidate_query_rows:
        query_text = row.get("query", "")
        candidate_queries.append(
            {
                "query": query_text,
                "embedding": embed_query(embedder, query_text) if query_text else None,
                "candidate_name": row.get("candidate_name"),
                "group": row.get("group"),
                "variant": row.get("variant"),
                "query_type": f"{row.get('group', 'unknown')}_{row.get('candidate_name', 'candidate')}_{row.get('variant', 'variant')}",
            }
        )

    return {
        "disease_query": {"query": "", "embedding": None},
        "patient_data_query": {"query": "", "embedding": None},
        "candidate_queries": candidate_queries,
        "drugs_accepted": {
            "query": summary.get("accepted", ""),
        },
        "drugs_flagged": {
            "query": summary.get("flagged", ""),
        },
        "substitution_statement": {
            "query": query_builder.build_disease_query(include_prev=False),
        },
        "patient_information": patient_info,
    }


def _collection_for_embedder_model(model_id: str) -> str:
    """Map embedding model id to abstracts collection name."""
    mapping = {
        "Qwen/Qwen3-Embedding-0.6B": "qwen3_embedding",
    }
    if model_id in mapping:
        return mapping[model_id]
    # Fallback to a safe normalized name to ease future model additions.
    return model_id.split("/")[-1].replace("-", "_").lower()


def _get_abstract_collection(client: Any, model_id: str):
    collection_name = _collection_for_embedder_model(model_id)
    return client.get_or_create_collection(name=collection_name)


def _query_collection(
    collection: Any,
    query_embedding: List[float],
    top_k: int,
) -> List[Dict[str, Any]]:
    """Query abstracts collection and convert results into reranker-ready candidates."""
    res = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    ids = (res.get("ids") or [[]])[0]
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]

    candidates: List[Dict[str, Any]] = []
    for idx, abstract_id in enumerate(ids):
        metadata = metas[idx] if idx < len(metas) and metas[idx] else {}
        document = docs[idx] if idx < len(docs) else None
        abstract_text = metadata.get("abstract") or document or ""
        if not abstract_text:
            continue

        candidates.append(
            {
                "id": abstract_id,
                "document": abstract_text,
                "distance": dists[idx] if idx < len(dists) else None,
                "metadata": metadata,
            }
        )
    return candidates


def _format_selected_abstract(
    selected: Dict[str, Any],
    query_type: str,
) -> Dict[str, Any]:
    metadata = selected.get("metadata", {}) or {}
    title = metadata.get("title")
    doi = _normalize_doi(metadata.get("doi"))
    normalized_metadata = dict(metadata)
    normalized_metadata["doi"] = doi

    return {
        "text": selected.get("document", ""),
        "category": "paper abstract",
        "pdf_name": title or doi or "Unknown paper",
        "page_number": None,
        "reranker_score": selected.get("reranker_score"),
        "similarity": (
            1.0 - selected["distance"]
            if selected.get("distance") is not None
            else None
        ),
        "query_type": query_type,
        "paper_id": selected.get("id"),
        "title": title,
        "doi": doi,
        "journal": metadata.get("journal"),
        "publication_date": metadata.get("publication_date"),
        "year": metadata.get("year"),
        "authors": metadata.get("authors"),
        "keywords": metadata.get("keywords"),
        "mesh_terms": metadata.get("mesh_terms"),
        "publication_types": metadata.get("publication_types"),
        "metadata": normalized_metadata,
    }


def _iter_generated_queries(queries_dict: Dict[str, Any]) -> List[Tuple[str, str, List[float]]]:
    all_queries: List[Tuple[str, str, List[float]]] = []

    for idx, item in enumerate(queries_dict.get("candidate_queries", [])):
        if item.get("query") and item.get("embedding") is not None:
            query_type = item.get("query_type") or f"candidate_query_{idx}"
            all_queries.append((query_type, item["query"], item["embedding"]))

    return all_queries


def retrieve_rerank_select_abstracts(
    payload_path: str,
    abstracts_chroma_dir: str,
    model_id: str = "Qwen/Qwen3-Embedding-0.6B",
    reranker_model: str = "ncbi/MedCPT-Cross-Encoder",
    reranker_device: str = "cuda",
    retrieval_top_k: int = 40,
    max_total_abstracts: int = 50,
    per_query_top_n: int = 2,
    per_query_positive_score_only: bool = True,
    patient_minimal: bool = False,
    print_counts: bool = False,
    verbose: int = 1,
) -> Dict[str, Any]:
    """
    Main draft skeleton for abstract retrieval + rerank + selection.

    Behavior:
    - Uses abstract-specific candidate-drug query generation.
    - Retrieves abstract candidates from an abstracts Chroma collection.
    - Reranks candidates with the same reranker stack.
    - For each query, keeps top-N reranked abstracts with score > 0 (configurable).
    - Aggregates deduplicated results up to max_total_abstracts.
    """
    verbose = _normalize_verbose(verbose)
    payload = load_json(payload_path)
    query_builder = AbstractRAGQueryBuilder(payload)
    client = get_client(abstracts_chroma_dir)
    embedder = load_embedder(model_id)
    collection = _get_abstract_collection(client, model_id=model_id)
    if print_counts:
        total_docs = collection.count()
        _vprint(verbose, 1, f"Chroma collection contains {total_docs} documents.")
    

    queries_dict = create_all_queries(
        query_builder=query_builder,
        embedder=embedder,
        patient_minimal=patient_minimal,
    )

    reranker_type = get_reranker_type_from_model(reranker_model)
    reranker_assets = load_reranker_assets(
        model_type=reranker_type,
        model_name=reranker_model,
        device=reranker_device,
        verbose=verbose,
    )

    selected_abstracts: Dict[int, Dict[str, Any]] = {}
    seen_ids: set = set()
    seen_texts: set = set()

    try:
        for query_type, query_text, query_embedding in _iter_generated_queries(queries_dict):
            if len(selected_abstracts) >= max_total_abstracts:
                break

            candidates = _query_collection(
                collection=collection,
                query_embedding=query_embedding,
                top_k=retrieval_top_k,
            )
            if not candidates:
                continue

            reranked = rerank_with_model(
                query=query_text,
                results=candidates,
                device=reranker_device,
                model_type=reranker_type,
                model_name=reranker_model,
                reranker_assets=reranker_assets,
                verbose=verbose,
            )

            kept_for_query = 0
            for item in reranked:
                score = float(item.get("reranker_score", 0.0))
                if per_query_positive_score_only and score <= 0:
                    continue
                item_id = item.get("id")
                item_text = item.get("document")
                if (item_id and item_id in seen_ids) or (item_text and item_text in seen_texts):
                    continue

                idx = len(selected_abstracts)
                selected_abstracts[idx] = _format_selected_abstract(item, query_type=query_type)
                if item_id:
                    seen_ids.add(item_id)
                if item_text:
                    seen_texts.add(item_text)
                kept_for_query += 1

                if kept_for_query >= per_query_top_n or len(selected_abstracts) >= max_total_abstracts:
                    break

            _vprint(
                verbose,
                2,
                f"Query {query_type}: {len(candidates)} candidates, {kept_for_query} selected.",
            )
    finally:
        release_reranker_assets(reranker_assets)

    _vprint(verbose, 1, f"Selected {len(selected_abstracts)} abstracts in total.")

    return {
        "queries": queries_dict,
        "selected_abstracts": selected_abstracts,
    }


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[2]
    example_payload = repo_root / "data/output_examples/drug-alternatives-2026-02-10T15-28-28.json"
    example_chroma = repo_root / "db/db_test_abstracts/2024_2025_chroma"
    
    result = retrieve_rerank_select_abstracts(
        payload_path=str(example_payload),
        abstracts_chroma_dir=str(example_chroma),
        verbose=2,
    )
    print(f"Selected abstracts: {len(result['selected_abstracts'])}")
