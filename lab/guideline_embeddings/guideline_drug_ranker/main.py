import json
import os
import sys

import dotenv
import openai

dotenv.load_dotenv()

# Set up paths before imports
REPO_PATH = os.getenv("REPO_PATH", "/home/panchojasen/Projects/Watson-Holmes-Lab")
sys.path.append(REPO_PATH)

from lab.guideline_embeddings.query_chroma.query_rerankers import (
    embed_query,
    get_client,
    load_embedder,
    rerank_guidelines_chunks,
    
)
from create_queries import RAGQueryBuilder, load_json
from lab.guideline_embeddings.query_chroma.pdf_reranker import (
    document_level_pdf_rerank,
)
from call_drug_evaluator import (
    rank_drugs_with_llm,
    print_ranking_results
)


def create_all_queries(
    query_builder: RAGQueryBuilder, 
    embedder,
    candidates_per_query: int = 5,
    categories_per_query: int = 10,
    similarity_threshold: float = 0.95
):
    """
    Generate and embed all queries from the RAGQueryBuilder.
    
    Args:
        query_builder: Instance of RAGQueryBuilder with loaded payload
        embedder: Embedder model instance for computing embeddings
        candidates_per_query: Number of candidate names to batch per query
        categories_per_query: Number of therapeutic categories to batch per query
        similarity_threshold: Threshold for deduplicating similar categories
        
    Returns:
        Dictionary with structure:
        {
            'disease_query': {
                'query': str,
                'embedding': List[float]
            },
            'patient_data_query': {
                'query': str,
                'embedding': List[float]
            },
            'candidate_queries': [
                {
                    'query': str,
                    'embedding': List[float]
                },
                ...
            ],
            'summary_accepted': {
                'query': str,
                'embedding': List[float]
            },
            'summary_flagged': {
                'query': str,
                'embedding': List[float]
            }
        }
    """
    # Generate all queries
    disease_query = query_builder.build_disease_query()
    patient_data_query = query_builder.patient_record()
    candidate_queries_list = query_builder.candidate_classification_queries(
        similarity_threshold=similarity_threshold,
        candidates_per_query=candidates_per_query,
        categories_per_query=categories_per_query
    )
    summary = query_builder.candidate_decision_summary_sentences()
    
    # Build result dictionary with embeddings
    result = {
        'disease_query': {
            'query': disease_query,
            'embedding': embed_query(embedder, disease_query) if disease_query else None
        },
        'patient_data_query': {
            'query': patient_data_query,
            'embedding': embed_query(embedder, patient_data_query) if patient_data_query else None
        },
        'candidate_queries': [
            {
                'query': query,
                'embedding': embed_query(embedder, query)
            }
            for query in candidate_queries_list
        ],
        'drugs_accepted': {
            'query': summary.get("accepted", ""),
        },
        'drugs_flagged': {
            'query': summary.get("flagged", ""),
        },
        'substitution_statement': {
            'query': query_builder.build_disease_query(include_prev=False),
        },
    }
    
    return result


def get_combined_reranked_results(
    queries_dict,
    client,
    top_pdf_ids,
    detail_top_k=20,
    max_evidence_passages=40,
    reranker_device="cuda",
    reranker_model="ncbi/MedCPT-Cross-Encoder",
    min_representation=1,
    only_positive_scores=True
):
    """
    Get combined reranked results from multiple query types.
    
    Performs reranking for disease_query, patient_data_query, and each candidate_query.
    Keeps top 1 from each query type (avoiding duplicates), then fills up to max_evidence_passages.
    
    Args:
        queries_dict: Dictionary containing query variations with embeddings from create_all_queries
        client: ChromaDB client instance
        top_pdf_ids: List of PDF IDs to filter results
        detail_top_k: Number of results to retrieve per query
        max_evidence_passages: Maximum number of final passages to return
        reranker_device: Device for reranker ('cuda' or 'cpu')
        reranker_model: Reranker model name
        min_representation: Minimum representation for each content type
        only_positive_scores: If True, only return results with positive reranker scores
        
    Returns:
        Dictionary with integer keys mapping to ranked passages
    """
    all_results = []
    
    # Search with disease query
    if queries_dict['disease_query']['query']:
        print(f"   🔹 Searching with disease query...")
        disease_results = rerank_guidelines_chunks(
            query=queries_dict['disease_query']['query'],
            query_embedding=queries_dict['disease_query']['embedding'],
            client=client,
            top_k=detail_top_k,
            pdf_name_filter=top_pdf_ids,
            reranker_device=reranker_device,
            reranker_model=reranker_model,
            print_results=False,
            min_representation=min_representation
        )
        for rank, data in disease_results.items():
            data['query_type'] = 'disease'
            all_results.append(data)
    
    # Search with patient data query
    if queries_dict['patient_data_query']['query']:
        print(f"   🔹 Searching with patient data query...")
        patient_results = rerank_guidelines_chunks(
            query=queries_dict['patient_data_query']['query'],
            query_embedding=queries_dict['patient_data_query']['embedding'],
            client=client,
            top_k=detail_top_k,
            pdf_name_filter=top_pdf_ids,
            reranker_device=reranker_device,
            reranker_model=reranker_model,
            print_results=False,
            min_representation=min_representation
        )
        for rank, data in patient_results.items():
            data['query_type'] = 'patient_data'
            all_results.append(data)
    
    # Search with each candidate query
    for idx, candidate_query_item in enumerate(queries_dict['candidate_queries']):
        if candidate_query_item['query']:
            print(f"   🔹 Searching with candidate query {idx + 1}...")
            candidate_results = rerank_guidelines_chunks(
                query=candidate_query_item['query'],
                query_embedding=candidate_query_item['embedding'],
                client=client,
                top_k=detail_top_k,
                pdf_name_filter=top_pdf_ids,
                reranker_device=reranker_device,
                reranker_model=reranker_model,
                print_results=False,
                min_representation=min_representation
            )
            for rank, data in candidate_results.items():
                data['query_type'] = f'candidate_{idx}'
                all_results.append(data)
    
    # Sort all results by reranker_score (descending)
    all_results.sort(key=lambda x: x.get('reranker_score', 0), reverse=True)
    
    # First, collect the top 1 result from each query type
    seen_texts = set()
    deduplicated_results = []
    query_types_seen = set()
    
    # Add top result from each query type first (only if score is positive)
    for result in all_results:
        query_type = result.get('query_type', 'unknown')
        text = result.get('text', '')
        reranker_score = result.get('reranker_score', 0)
        
        if query_type not in query_types_seen and text and text not in seen_texts and reranker_score > 0:
            seen_texts.add(text)
            query_types_seen.add(query_type)
            deduplicated_results.append(result)
    
    # Then add remaining results sorted by reranker_score, avoiding duplicates
    for result in all_results:
        text = result.get('text', '')
        if text and text not in seen_texts:
            seen_texts.add(text)
            deduplicated_results.append(result)
    
    # Take only top max_evidence_passages results
    final_results = deduplicated_results[:max_evidence_passages]
    
    # Filter out negative scores if requested
    if only_positive_scores:
        final_results = [r for r in final_results if r.get('reranker_score', 0) > 0]
    
    # rerank again
    final_results = sorted(final_results, key=lambda x: x.get('reranker_score', 0), reverse=True)
    # Convert back to the expected dictionary format with integer keys  
    ranked_passages = {i: result for i, result in enumerate(final_results)}
    
    print(f"\n✅ Finished combined reranking")
    print(f"   📊 Combined {len(all_results)} results from all queries")
    print(f"   🔄 After deduplication: {len(deduplicated_results)} unique results")
    print(f"   📝 Final top-{max_evidence_passages}: {len(ranked_passages)} passages")
    
    return ranked_passages


CHROMA_NAME = 'nov25'
MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"

chroma_dir = f"{REPO_PATH}/data/clinical_embeddings/{CHROMA_NAME}/chroma_db"

# Create client and embeddings
client = get_client(chroma_dir)
embedder = load_embedder(MODEL_ID)

path = "/home/panchojasen/Projects/Watson-Holmes-Lab/data/output_examples/coloncancer_5FU.json"
path = "/home/panchojasen/Projects/Watson-Holmes-Lab/data/output_examples/drug-alternatives-2026-01-09T16-36-41.json" 
payload = load_json(path)

qb = RAGQueryBuilder(payload)

# Generate and embed all queries
queries_dict = create_all_queries(qb, embedder, categories_per_query = 20)
#print only text of queries_dict
for key, value in queries_dict.items():
    if isinstance(value, dict):
        print(f"{key}: {value['query']}")
    elif isinstance(value, list):
        print(f"{key}:")
        for item in value:
            print(f"  - {item['query']}")


top_n_pdfs = 6

pdf_stats = document_level_pdf_rerank(
    query=queries_dict['disease_query']['query'],
    query_embedding=queries_dict['disease_query']['embedding'],
    client=client,
    k_expanded=5,
    top_k_global_search=50,
    top_k_discovery_threshold=20,
)

top_pdf_ids = [stat.pdf_id for stat in pdf_stats[:top_n_pdfs]]

# Call the combined reranking function
ranked_passages = get_combined_reranked_results(
    queries_dict=queries_dict,
    client=client,
    top_pdf_ids=top_pdf_ids,
    detail_top_k=60,
    max_evidence_passages=120,
    reranker_device="cuda",
    reranker_model="ncbi/MedCPT-Cross-Encoder",
    min_representation=1
)

print("\n" + "="*100)
print("FINAL RANKED PASSAGES")
print("="*100)
for idx, passage in ranked_passages.items():
    print(f"\n[Rank {idx}] Query Type: {passage.get('query_type', 'unknown')}")
    print(f"PDF: {passage.get('pdf_name', 'unknown')} | Page: {passage.get('page_number', 'N/A')}")
    print(f"Reranker Score: {passage.get('reranker_score', 0):.4f}")
    print(f"Text: {passage.get('text', '')[:200]}...")

# ============================================================================
# Call Drug Evaluator LLM
# ============================================================================

print("\n" + "="*100)
print("CALLING DRUG EVALUATOR LLM")
print("="*100)


# Call the drug evaluator
ranking_result = rank_drugs_with_llm(
    original_request=queries_dict['substitution_statement']['query'],
    patient_information=queries_dict['patient_data_query']['query'],
    accepted_candidates=queries_dict['drugs_accepted']['query'],
    flagged_candidates=queries_dict['drugs_flagged']['query'],
    ranked_passages=ranked_passages,
    max_evidence_passages=60,
    inference_model="gpt-5.2",
    service_tier="flex",
    print_messages=True
)

# Print the ranking results
print_ranking_results(ranking_result)
