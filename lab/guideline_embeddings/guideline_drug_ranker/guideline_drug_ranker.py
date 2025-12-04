import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

import dotenv
import openai

dotenv.load_dotenv()

# Set up paths before imports
REPO_PATH = os.getenv("REPO_PATH", "/home/panchojasen/Projects/Watson-Holmes-Lab")
sys.path.append(REPO_PATH)

# Add the parent directory (guideline_embeddings) to path for local imports
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from prompts_drug_ranker import OUTPUT_JSON_SCHEMA_DRUG_SUPPORT, RERANKER_PROMPT
from query_chroma.pdf_reranker import (
    PDFStats,
    clinical_guidelines_context_retrieval,
    document_level_pdf_rerank,
)
from query_chroma.query_rerankers import (
    embed_query,
    get_client,
    load_embedder,
    rerank_guidelines_chunks,
)

from src.prompts.Prompt import Prompt


def format_evidence_passages(ranked_passages: Dict[int, Dict[str, str]], max_passages: int = 10) -> str:
    """
    Format the ranked passages from query_rerankers.py output for the LLM.
    
    Args:
        ranked_passages: Dictionary with integer keys and values containing "text", "category", and "pdf_name"
        max_passages: Maximum number of passages to include
        
    Returns:
        Formatted string of evidence passages
    """
    lines = []
    
    # Sort by key to maintain ranking order, take only top max_passages
    sorted_passages = sorted(ranked_passages.items())[:max_passages]
    
    for passage_id, passage_data in sorted_passages:
        text = passage_data.get("text", "")
        category = passage_data.get("category", "unknown")
        pdf_name = passage_data.get("pdf_name", "unknown")
        page_number = passage_data.get("page_number", None)
        
        if text.strip():  # Only include non-empty passages
            # Create header with PDF name, category, and optionally page number
            header_parts = [f"ID: {passage_id}", category.upper(), f"PDF: {pdf_name}"]
            if page_number is not None:
                header_parts.append(f"Page: {page_number}")
            
            lines.append(f"[{' | '.join(header_parts)}]")
            lines.append(f"{text.strip()}")
            lines.append("")  # Add blank line for readability
    
    return "\n".join(lines)


def create_drug_substitution_query(
    disease: str,
    candidate_drugs: Union[str, List[str]] = "",
    target_drug: str = "",
    substitution_reasons: str = "",
    patient_information: str = ""
) -> str:
    """
    Create a structured query for drug substitution evidence retrieval.
    
    Format: "Substitution of {target_drug} for {candidate_drugs} for treatment of disease {disease}. 
             Reason: {substitution_reasons}. Additional patient info is {patient_information}"
    
    Args:
        disease: The disease to treat
        candidate_drugs: List of candidate drug names or a formatted string
        target_drug: The current drug being replaced/substituted
        substitution_reasons: Reason(s) for drug substitution
        patient_information: Patient-specific context (age, biomarkers, comorbidities, etc.)
        
    Returns:
        Formatted query string for evidence retrieval
    """
    # Format candidate drugs if it's a list
    if isinstance(candidate_drugs, list):
        candidate_drugs_str = ", ".join(candidate_drugs)
    else:
        candidate_drugs_str = candidate_drugs
    
    # Create a combined query for evidence retrieval
    query_parts = []
    
    if target_drug and candidate_drugs_str:
        query_parts.append(f"Substitution of {target_drug} for {candidate_drugs_str}")
    
    elif candidate_drugs_str:
        query_parts.append(f"Alternative drugs: {candidate_drugs_str}")
    
    elif target_drug and not candidate_drugs_str:
        query_parts.append(f"Substitution of {target_drug}")
    
    if disease:
        query_parts.append(f"for treatment of disease {disease}")
    
    if substitution_reasons:
        query_parts.append(f"Reason: {substitution_reasons}")
    
    combined_query = " ".join(query_parts)
    
    if patient_information:
        combined_query += f". Additional patient info is {patient_information}"
    
    return combined_query


def create_drug_substitution_queries(
    disease: str,
    candidate_drugs: Union[str, List[str]],
    embedder: Any,
    target_drug: str = "",
    substitution_reasons: str = "",
    patient_information: str = ""
) -> Dict[str, Any]:
    """
    Create a dictionary of queries with embeddings for drug substitution evidence retrieval.
    
    Generates multiple query variations with their embeddings:
    1. Original query with target_drug and all candidate_drugs
    2. Query with only target_drug (no candidate drugs mentioned)
    3. One query per candidate_drug (without target_drug)
    
    Args:
        disease: The disease to treat
        candidate_drugs: List of candidate drug names or a formatted string
        embedder: Embedder model instance for computing embeddings
        target_drug: The current drug being replaced/substituted
        substitution_reasons: Reason(s) for drug substitution
        patient_information: Patient-specific context (age, biomarkers, comorbidities, etc.)
        
    Returns:
        Dictionary with structure:
        {
            'original_query': {'query': str, 'embedding': List[float]},
            'target_drug_query': {'query': str, 'embedding': List[float]} or None,
            'candidate_drugs_queries': [
                {'candidate_drug': str, 'query': str, 'embedding': List[float]},
                ...
            ]
        }
    """
    # Ensure candidate_drugs is a list
    if isinstance(candidate_drugs, str):
        candidate_drugs_list = [drug.strip() for drug in candidate_drugs.split(",")]
    else:
        candidate_drugs_list = candidate_drugs
    
    # Query 1: Original query with target_drug and all candidate_drugs
    query_original = create_drug_substitution_query(
        disease=disease,
        candidate_drugs=candidate_drugs_list,
        target_drug=target_drug,
        substitution_reasons=substitution_reasons,
        patient_information=patient_information
    )
    
    # Query 2: Query with only target_drug (no candidate drugs)
    query_target_only = None
    if target_drug:
        query_target_only = create_drug_substitution_query(
            disease=disease,
            candidate_drugs="",
            target_drug=target_drug,
            substitution_reasons=substitution_reasons,
            patient_information=patient_information
        )
    
    # Queries 3+: One query per candidate_drug (without target_drug)
    candidate_queries = []
    for candidate_drug in candidate_drugs_list:
        if candidate_drug:  # Skip empty strings
            query_per_candidate = create_drug_substitution_query(
                disease=disease,
                candidate_drugs=candidate_drug,
                target_drug="",
                substitution_reasons=substitution_reasons,
                patient_information=patient_information
            )
            candidate_queries.append({
                'candidate_drug': candidate_drug,
                'query': query_per_candidate,
                'embedding': embed_query(embedder, query_per_candidate) if embedder else None
            })
    
    # Build the result dictionary
    queries_dict = {
        'original_query': {
            'query': query_original,
            'embedding': embed_query(embedder, query_original) if embedder else None
        },
        'target_drug_query': {
            'query': query_target_only,
            'embedding': embed_query(embedder, query_target_only) if embedder and query_target_only else None
        } if target_drug else None,
        'candidate_drugs_queries': candidate_queries
    }
    
    return queries_dict



def validate_drug_ranking_response(response_text: str) -> Dict[str, Any]:
    """
    Validate and parse the JSON response from the model for drug ranking.
    
    Args:
        response_text: Raw response text from the model
        
    Returns:
        Parsed JSON dictionary
        
    Raises:
        ValueError: If response is not valid JSON or missing required fields
    """
    try:
        # Try to parse as JSON
        response_data = json.loads(response_text.strip())
        
        # Validate that we have at least one drug entry
        if not response_data:
            raise ValueError("Response contains no drug entries")
        
        # Validate each drug entry has the required structure
        for key, value in response_data.items():
            # Keys should be stringified integers like "1", "2", "3"
            try:
                int(key)  # Verify key is a valid integer string
            except ValueError:
                raise ValueError(f"Invalid key format: {key}. Must be a stringified integer like '1', '2', etc.")
            
            required_fields = ["drug_name", "is_supported", "passage_ids_used", "reason"]
            for field in required_fields:
                if field not in value:
                    raise ValueError(f"Missing required field '{field}' in drug entry {key}")
            
            # Validate is_supported field
            if value["is_supported"] not in ["yes", "no", "partially"]:
                raise ValueError(f"Invalid is_supported value in drug entry {key}: {value['is_supported']}. Must be 'yes', 'no', or 'partially'")
            
            # Validate passage_ids_used field
            if not isinstance(value["passage_ids_used"], list):
                raise ValueError(f"Invalid passage_ids_used in drug entry {key}: must be a list")
        
        return response_data
        
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON response: {e}")
    except Exception as e:
        raise ValueError(f"Response validation error: {e}")

def rank_drugs_with_context_retrieval(
    disease: str,
    candidate_drugs: Union[str, List[str]],
    target_drug: str = "",
    substitution_reasons: str = "",
    patient_information: str = "",
    client: Optional[Any] = None,
    embedder: Optional[Any] = None,
    max_evidence_passages: int = 10,
    top_n_pdfs: int = 5,
    detail_top_k: int = 20,
    k_expanded: int = 5,
    top_k_global_search: int = 50,
    top_k_discovery_threshold: int = 20,
    split_sentences: bool = False,
    reranker_device: str = "cuda",
    reranker_model: str = "ncbi/MedCPT-Cross-Encoder",
    min_representation: int = 2,
    inference_model: str = "gpt-5.1",
    temperature: float = 1,
    service_tier: str = "default", #"default" or "flex"
) -> Dict[str, Any]:
    """
    Rank candidate drugs based on clinical guideline evidence using two-stage context retrieval.
    
    This function first finds the most relevant clinical guideline PDFs using document-level
    reranking, then retrieves detailed passages from those selected PDFs for drug evaluation.
    
    Args:
        disease: The disease to treat
        candidate_drugs: List of candidate drug names or a formatted string
        target_drug: The current drug being replaced/substituted
        substitution_reasons: Reason(s) for drug substitution
        patient_information: Patient-specific context (age, biomarkers, comorbidities, etc.)
        client: ChromaDB client instance
        query_embedding: Pre-computed query embedding. If None, will be computed
        embedder: Embedder model instance for computing embeddings
        query_params: Additional parameters for clinical_guidelines_context_retrieval
        pdf_name_filter: Filter to limit search to specific PDF files (applied in stage 2)
        max_evidence_passages: Maximum number of evidence passages to send to the model
        top_n_pdfs: Number of top PDFs to use for detailed search in stage 2
        detail_top_k: Number of detailed results to return from selected PDFs
        k_expanded: Number of top PDFs from expanded search
        top_k_global_search: Number of top pieces to retrieve globally
        top_k_discovery_threshold: Number of top pieces for PDF discovery
        split_sentences: Whether to split chunks into sentences for reranking
        reranker_device: Device for reranker ('cuda' or 'cpu')
        reranker_model: Reranker model name
        min_representation: Minimum representation for each content type
        inference_model: OpenAI model to use for evaluation
        temperature: Temperature for model generation (lower = more deterministic)
        service_tier: OpenAI service tier
        print_evaluation: Whether to print the evaluation process
        
    Returns:
        Dictionary containing the ranking result with keys:
        - drug_1, drug_2, etc.: Each containing drug_name, is_supported, and reason
        - raw_response: The raw model response (for debugging)
        - ranked_passages: The ranked passages used for evaluation
        - pdf_stats: The PDF-level statistics from stage 1
    """
    
    # Generate all query variations with embeddings
    queries_dict = create_drug_substitution_queries(
        disease=disease,
        candidate_drugs=candidate_drugs,
        embedder=embedder,
        target_drug=target_drug,
        substitution_reasons=substitution_reasons,
        patient_information=patient_information
    )
    
    # Stage 1: Document-level PDF reranking
 
    pdf_stats = document_level_pdf_rerank(
        query= queries_dict['original_query']['query'],
        query_embedding= queries_dict['original_query']['embedding'],
        client=client,
        k_expanded=k_expanded,
        top_k_global_search=top_k_global_search,
        top_k_discovery_threshold=top_k_discovery_threshold,
    )
    
    
    # Extract top N PDF IDs for filtering
    top_pdf_ids = [stat.pdf_id for stat in pdf_stats[:top_n_pdfs]]
    
    # Stage 2: Detailed search within selected PDFs using all query variations
    print(f"\n🔍 Starting Stage 2: Detailed search within selected guidelines...")
    print(f"   Running searches with {1 + (1 if queries_dict['target_drug_query'] else 0) + len(queries_dict['candidate_drugs_queries'])} query variations...")
    
    all_results = []
    
    # Search with original query
    print(f"   🔹 Searching with original query...")
    original_results = rerank_guidelines_chunks(
        query=queries_dict['original_query']['query'],
        query_embedding=queries_dict['original_query']['embedding'],
        client=client,
        top_k=detail_top_k,
        pdf_name_filter=top_pdf_ids,
        split_sentences=split_sentences,
        reranker_device=reranker_device,
        reranker_model=reranker_model,
        print_results=False,
        min_representation=min_representation
    )
    # Convert to list of dicts with metadata
    for rank, data in original_results.items():
        data['query_type'] = 'original'
        all_results.append(data)
    
    # Search with target drug query if available
    if queries_dict['target_drug_query'] and queries_dict['target_drug_query']['query']:
        print(f"   🔹 Searching with target drug query...")
        target_results = rerank_guidelines_chunks(
            query=queries_dict['target_drug_query']['query'],
            query_embedding=queries_dict['target_drug_query']['embedding'],
            client=client,
            top_k=detail_top_k,
            pdf_name_filter=top_pdf_ids,
            split_sentences=split_sentences,
            reranker_device=reranker_device,
            reranker_model=reranker_model,
            print_results=False,
            min_representation=min_representation
        )
        for rank, data in target_results.items():
            data['query_type'] = 'target_drug'
            all_results.append(data)
    
    # Search with each candidate drug query
    for idx, candidate_query in enumerate(queries_dict['candidate_drugs_queries']):
        candidate_drug = candidate_query['candidate_drug']
        print(f"   🔹 Searching with candidate drug query: {candidate_drug}...")
        candidate_results = rerank_guidelines_chunks(
            query=candidate_query['query'],
            query_embedding=candidate_query['embedding'],
            client=client,
            top_k=detail_top_k,
            pdf_name_filter=top_pdf_ids,
            split_sentences=split_sentences,
            reranker_device=reranker_device,
            reranker_model=reranker_model,
            print_results=False,
            min_representation=min_representation
        )
        for rank, data in candidate_results.items():
            data['query_type'] = f'candidate_{candidate_drug}'
            all_results.append(data)
    
    # Sort all results by reranker_score (descending)
    all_results.sort(key=lambda x: x.get('reranker_score', 0), reverse=True)
    
    # First, collect the top 1 result from each query type
    seen_texts = set()
    deduplicated_results = []
    query_types_seen = set()
    
    # Add top result from each query type first
    for result in all_results:
        query_type = result.get('query_type', 'unknown')
        text = result.get('text', '')
        
        if query_type not in query_types_seen and text and text not in seen_texts:
            seen_texts.add(text)
            query_types_seen.add(query_type)
            deduplicated_results.append(result)
    
    # Then add remaining results sorted by reranker_score, avoiding duplicates
    for result in all_results:
        text = result.get('text', '')
        if text and text not in seen_texts:
            seen_texts.add(text)
            deduplicated_results.append(result)
    
    # Take only top detail_top_k results
    final_results = deduplicated_results[:max(detail_top_k, max_evidence_passages)]
    
    # Convert back to the expected dictionary format with integer keys
    ranked_passages = {i: result for i, result in enumerate(final_results)}
    
    print(f"\n✅ Finished drug substitution context retrieval")
    print(f"   📊 Combined {len(all_results)} results from all queries")
    print(f"   🔄 After deduplication: {len(deduplicated_results)} unique results")
    print(f"   📝 Final top-{detail_top_k}: {len(ranked_passages)} passages")
 
    # Stage 3: Prepare evidence and call the LLM for drug ranking    
    # Format evidence for the model
    evidence_text = format_evidence_passages(ranked_passages, max_evidence_passages)
        
    openai.api_key = os.getenv("OPENAI_API_KEY")

    # Format candidate drugs as bulleted list for the prompt
    if isinstance(candidate_drugs, list):
        candidate_drugs_for_prompt = "\n".join([f"- {drug}" for drug in candidate_drugs])
    else:
        candidate_drugs_for_prompt = candidate_drugs

    prompt_obj = RERANKER_PROMPT
    messages = prompt_obj.create_completion_messages_for_api_call(
        disease=disease,
        candidate_drugs=candidate_drugs_for_prompt,
        substitution_reasons=substitution_reasons,
        patient_information=patient_information,
        evidence_passages=evidence_text
    )
    
    try:       
        # Call the OpenAI API
        response = openai.chat.completions.create(
            model=inference_model,
            messages=messages,
            temperature=temperature,
            service_tier=service_tier,
            max_completion_tokens=10_000,
            response_format={"type": "json_schema", "json_schema": OUTPUT_JSON_SCHEMA_DRUG_SUPPORT}
        )
        
        raw_response = response.choices[0].message.content
        
        if not raw_response:
            raise ValueError("Received empty response from the model.")
        
        raw_response = raw_response.strip()
        
        # Validate and parse the JSON response
        try:
            reranked_drugs = validate_drug_ranking_response(raw_response)
            
            # Extract unique passage IDs from all drug assessments
            unique_passage_ids = set()
            for drug_entry in reranked_drugs.values():
                if "passage_ids_used" in drug_entry and isinstance(drug_entry["passage_ids_used"], list):
                    for passage_id in drug_entry["passage_ids_used"]:
                        try:
                            # Convert to int to ensure it's a valid passage ID
                            unique_passage_ids.add(int(passage_id))
                        except (ValueError, TypeError):
                            # Skip invalid passage IDs
                            pass
            
            # Build final result
            ranking_result = {
                'reranked_drugs': reranked_drugs,
                'ranked_passages': ranked_passages,
                'pdf_stats': pdf_stats,
                'unique_passage_ids_highlight': sorted(list(unique_passage_ids))
            }
        
            return ranking_result
            
        except ValueError as e:
            # If JSON parsing fails, return a fallback response
            print(f"⚠️ Warning: Failed to parse model response as JSON: {e}")
            print(f"Raw response was: {raw_response}")
            return {
                "error": f"Model response parsing failed: {str(e)}",
                "raw_response": raw_response,
                "ranked_passages": ranked_passages,
                "pdf_stats": pdf_stats
            }
    
    except Exception as e:
        print(f"❌ Error during model inference: {e}")
        return {
            "error": f"Model inference failed: {str(e)}",
            "ranked_passages": ranked_passages,
            "pdf_stats": pdf_stats
        }



# Example usage and testing
if __name__ == "__main__":
    # Example test case for drug ranking
    test_disease = "HER2-positive breast cancer"
    test_target_drug = "Trastuzumab"
    test_drugs = ["Pertuzumab", "Ado-trastuzumab emtansine", "Lapatinib", "Neratinib"]
    test_substitution_reasons = "Patient experienced cardiotoxicity with current HER2-targeted therapy"
    test_patient_info = "Postmenopausal female, age 58, LVEF 48%, previously treated with trastuzumab + chemotherapy"
    
    print("🧪 Testing Guideline Drug Ranker...")
    
    # Test query generation
    print("\n" + "=" * 100)
    print("TESTING QUERY GENERATION: create_drug_substitution_queries")
    print("=" * 100)
    
   
    
 
    CHROMA_NAME = 'diagrams'
    MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"

    chroma_dir = f"{REPO_PATH}/data/clinical_guidelines/guideline_emb/{CHROMA_NAME}/chroma_db"
    
    # Create client and embeddings
    client = get_client(chroma_dir)
    embedder = load_embedder(MODEL_ID)
    
    
    # Test new method with context retrieval
    result_context = rank_drugs_with_context_retrieval(
        disease=test_disease,
        candidate_drugs=test_drugs,
        target_drug=test_target_drug,
        substitution_reasons=test_substitution_reasons,
        patient_information=test_patient_info,
        client=client,
        embedder=embedder,
        max_evidence_passages=20,
        top_n_pdfs=3,
        detail_top_k=40,
        k_expanded=5,
        top_k_global_search=50,
        top_k_discovery_threshold=20,
    )
    
    # Print formatted results for new method
    print(result_context)   
    
