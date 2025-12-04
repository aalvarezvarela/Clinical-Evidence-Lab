import json
import os
import sys
from typing import Any, Dict, List, Optional, Union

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

from query_chroma.pdf_reranker import clinical_guidelines_context_retrieval
from query_chroma.query_rerankers import (
    embed_query,
    get_client,
    load_embedder,
    rerank_guidelines_chunks,
)
from utils.prompts import (
    GUIDELINE_EVIDENCE_CHECKER_PROMPT,
    OUTPUT_JSON_SCHEMA_CLAIM_SUPPORT,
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
                # Ensure page_number is an integer for arithmetic
                page_num = int(page_number) if isinstance(page_number, str) else page_number
                header_parts.append(f"Page: {page_num + 1}")  # Convert to 1-based page numbering
            
            lines.append(f"[{' | '.join(header_parts)}]")
            lines.append(f"{text.strip()}")
            lines.append("")  # Add blank line for readability
    
    return "\n".join(lines)


def validate_json_response(response_text: str) -> Dict[str, Any]:
    """
    Validate and parse the JSON response from the model.
    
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
        
        # Validate required fields for new 4-field structure
        required_fields = ["assessment_type", "evidence_support", "reason", "passage_ids_to_highlight"]
        for field in required_fields:
            if field not in response_data:
                raise ValueError(f"Missing required field: {field}")
        
        # Validate assessment_type field
        if response_data["assessment_type"] not in ["claim", "question"]:
            raise ValueError(f"Invalid assessment_type value: {response_data['assessment_type']}. Must be 'claim' or 'question'")
        
        # Validate evidence_support field
        if response_data["evidence_support"] not in ["supported", "partially_supported", "not_supported"]:
            raise ValueError(f"Invalid evidence_support value: {response_data['evidence_support']}. Must be 'supported', 'partially_supported', or 'not_supported'")
        
        # Validate passage_ids_to_highlight is a list
        if not isinstance(response_data["passage_ids_to_highlight"], list):
            raise ValueError("passage_ids_to_highlight must be a list")
        
        # Ensure all passage IDs are integers
        response_data["passage_ids_to_highlight"] = [int(id_) for id_ in response_data["passage_ids_to_highlight"]]
        
        return response_data
        
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON response: {e}")
    except Exception as e:
        raise ValueError(f"Response validation error: {e}")


def evaluate_claim_with_guidelines(
    user_input: str,
    client: Optional[Any] = None,
    query_embedding: Optional[List[float]] = None,
    query_params: Optional[Dict[str, Any]] = None,
    pdf_name_filter: Optional[Union[str, List[str]]] = None,
    max_evidence_passages: int = 10,
    top_k: int = 50,
    min_representation: int = 3,
    inference_model: str = "gpt-5",
    temperature: float = 1,
    service_tier = "default",
    print_evaluation: bool = False
) -> Dict[str, Any]:
    """
    Evaluate whether clinical guideline evidence supports a given user input (claim or question).
    
    Args:
        user_input: The clinical claim or question to evaluate
        client: ChromaDB client instance
        query_embedding: Pre-computed query embedding. If None, will be computed
        ranked_passages: Pre-retrieved ranked passages. If None, will call query_rerankers
        query_params: Parameters for query_rerankers.py if ranked_passages is None
        pdf_name_filter: Filter to limit search to specific PDF files
        max_evidence_passages: Maximum number of evidence passages to send to the model
        top_k: Number of top results to retrieve from ChromaDB for reranking
        min_representation: Minimum number of tables/diagrams to ensure representation
        inference_model: OpenAI model to use for evaluation
        temperature: Temperature for model generation (lower = more deterministic)
        print_evaluation: Whether to print the evaluation process
        
    Returns:
        Dictionary containing the evaluation result with keys:
        - assessment_type: "claim" or "question"
        - evidence_support: "supported", "partially_supported", or "not_supported"
        - reason: Detailed explanation
        - passage_ids_to_highlight: List of passage IDs that justify the conclusion
        - raw_response: The raw model response (for debugging)
        - ranked_passages: The ranked passages used for evaluation
    """
    

    if print_evaluation:
        print("🔹 Retrieving evidence from clinical guidelines...")
    
    # Set default query parameters for rerank_guidelines_chunks
    default_params = {
        "query": user_input,
        "query_embedding": query_embedding,
        "client": client,
        "top_k": top_k,
        "pdf_name_filter": pdf_name_filter,
        "split_sentences": False,
        "reranker_device": "cuda",
        "reranker_model": "ncbi/MedCPT-Cross-Encoder",
        "min_representation": min_representation
    }
    
    if query_params:
        default_params.update(query_params)
    
    # Call query_rerankers to get evidence
    ranked_passages = rerank_guidelines_chunks(**default_params)
    
    if not ranked_passages:
        return {
            "assessment_type": "claim",  # Default assumption
            "evidence_support": "not_supported",
            "reason": "No relevant evidence passages were found in the clinical guidelines.",
            "passage_ids_to_highlight": [],
            "raw_response": "No evidence retrieved"
        }
    
    # Format evidence for the model
    evidence_text = format_evidence_passages(ranked_passages, max_evidence_passages)
    
    if print_evaluation:
        print(f"🔹 Evaluating claim with {max_evidence_passages} evidence passages...")
        print(f"🔹 Using model: {inference_model}")
    
    # Prepare the prompt
    openai.api_key = os.getenv("OPENAI_API_KEY")

    prompt_obj = GUIDELINE_EVIDENCE_CHECKER_PROMPT
    messages = prompt_obj.create_completion_messages_for_api_call(
        user_input=user_input,
        evidence_passages=evidence_text
    )
    
    try:       
        # Call the OpenAI API
        response = openai.chat.completions.create(
            model=inference_model,
            messages=messages,
            temperature=temperature,
            service_tier=service_tier,
            max_completion_tokens=5000,
            response_format= {"type": "json_schema", "json_schema": OUTPUT_JSON_SCHEMA_CLAIM_SUPPORT}
        )
        
        raw_response = response.choices[0].message.content
        print(f"Raw answer was: {raw_response}")
        print(f"Raw response is {response}")
        if not raw_response:
            raise ValueError("Received empty response from the model.")
        if raw_response is None:
            raw_response = ""
        else:
            raw_response = raw_response.strip()
        
        if print_evaluation:
            print(f"\n📋 Model evaluation result:")
            print(raw_response)
            print("\n" + "─" * 80 + "\n")
        
        # Validate and parse the JSON response
        try:
            evaluation_result = validate_json_response(raw_response)
            evaluation_result["raw_response"] = raw_response
            
            # Validate that highlighted passage IDs exist in the original passages
            valid_ids = set(ranked_passages.keys())
            evaluation_result["passage_ids_to_highlight"] = [
                id_ for id_ in evaluation_result["passage_ids_to_highlight"] 
                if id_ in valid_ids
            ]
            # incorportate ranked_passages into evaluation_result
            evaluation_result["ranked_passages"] = ranked_passages
            
            return evaluation_result
            
        except ValueError as e:
            # If JSON parsing fails, return a fallback response
            print(f"⚠️ Warning: Failed to parse model response as JSON: {e}")
            print(f"Raw response was: {raw_response}")
            return {
                "assessment_type": "claim",  # Default assumption
                "evidence_support": "not_supported",
                "reason": f"Model response parsing failed: {str(e)}. Raw response: {raw_response}",
                "passage_ids_to_highlight": [],
                "raw_response": raw_response
            }
    
    except Exception as e:
        print(f"❌ Error calling OpenAI API: {e}")
        return {
            "assessment_type": "claim",  # Default assumption
            "evidence_support": "not_supported", 
            "reason": f"API call failed: {str(e)}",
            "passage_ids_to_highlight": [],
            "raw_response": f"API Error: {str(e)}"
        }


def evaluate_claim_with_context_retrieval(
    user_input: str,
    client: Optional[Any] = None,
    query_embedding: Optional[List[float]] = None,
    query_params: Optional[Dict[str, Any]] = None,
    pdf_name_filter: Optional[Union[str, List[str]]] = None,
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
    inference_model: str = "gpt-5",
    temperature: float = 1,
    service_tier = "default",
    print_evaluation: bool = False
) -> Dict[str, Any]:
    """
    Evaluate whether clinical guideline evidence supports a given user input (claim or question)
    using clinical_guidelines_context_retrieval for two-stage retrieval.
    
    This function first finds the most relevant clinical guideline PDFs using document-level
    reranking, then retrieves detailed passages from those selected PDFs for evaluation.
    
    Args:
        user_input: The clinical claim or question to evaluate
        client: ChromaDB client instance
        query_embedding: Pre-computed query embedding. If None, will be computed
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
        Dictionary containing the evaluation result with keys:
        - assessment_type: "claim" or "question"
        - evidence_support: "supported", "partially_supported", or "not_supported"
        - reason: Detailed explanation
        - passage_ids_to_highlight: List of passage IDs that justify the conclusion
        - raw_response: The raw model response (for debugging)
        - ranked_passages: The ranked passages used for evaluation
        - pdf_stats: The PDF-level statistics from stage 1
    """
    
    if print_evaluation:
        print("🔹 Retrieving evidence using clinical guidelines context retrieval...")
    
    # Set default query parameters for clinical_guidelines_context_retrieval
    default_params = {
        "query": user_input,
        "query_embedding": query_embedding,
        "client": client,
        "top_n_pdfs": top_n_pdfs,
        "detail_top_k": detail_top_k,
        "k_expanded": k_expanded,
        "top_k_global_search": top_k_global_search,
        "top_k_discovery_threshold": top_k_discovery_threshold,
        "split_sentences": split_sentences,
        "reranker_device": reranker_device,
        "reranker_model": reranker_model,
        "min_representation": min_representation,
        "print_output": print_evaluation
    }
    
    # Add pdf_name_filter to stage 2 if provided (this will be applied after PDF discovery)
    if pdf_name_filter:
        default_params["pdf_name_filter"] = pdf_name_filter
    
    if query_params:
        default_params.update(query_params)
    
    try:
        # Call clinical_guidelines_context_retrieval to get evidence
        pdf_stats, ranked_passages = clinical_guidelines_context_retrieval(**default_params)
        
        if not ranked_passages:
            return {
                "assessment_type": "claim",  # Default assumption
                "evidence_support": "not_supported",
                "reason": "No relevant evidence passages were found in the clinical guidelines.",
                "passage_ids_to_highlight": [],
                "raw_response": "No evidence retrieved",
                "pdf_stats": pdf_stats
            }
        
        # Format evidence for the model
        evidence_text = format_evidence_passages(ranked_passages, max_evidence_passages)
        
        if print_evaluation:
            print(f"🔹 Found {len(pdf_stats)} relevant PDFs and {len(ranked_passages)} evidence passages")
            print(f"🔹 Evaluating claim with {min(max_evidence_passages, len(ranked_passages))} evidence passages...")
            print(f"🔹 Using model: {inference_model}")
        
        # Prepare the prompt
        openai.api_key = os.getenv("OPENAI_API_KEY")

        prompt_obj = GUIDELINE_EVIDENCE_CHECKER_PROMPT
        messages = prompt_obj.create_completion_messages_for_api_call(
            user_input=user_input,
            evidence_passages=evidence_text
        )
        
        try:       
            # Call the OpenAI API
            response = openai.chat.completions.create(
                model=inference_model,
                messages=messages,
                temperature=temperature,
                service_tier=service_tier,
                max_completion_tokens=5000,
                response_format= {"type": "json_schema", "json_schema": OUTPUT_JSON_SCHEMA_CLAIM_SUPPORT}
            )
            
            raw_response = response.choices[0].message.content
            if print_evaluation:
                print(f"Raw answer was: {raw_response}")
                print(f"Raw response is {response}")
                
            if not raw_response:
                raise ValueError("Received empty response from the model.")
            if raw_response is None:
                raw_response = ""
            else:
                raw_response = raw_response.strip()
            
            if print_evaluation:
                print(f"\n📋 Model evaluation result:")
                print(raw_response)
                print("\n" + "─" * 80 + "\n")
            
            # Validate and parse the JSON response
            try:
                evaluation_result = validate_json_response(raw_response)
                evaluation_result["raw_response"] = raw_response
                
                # Validate that highlighted passage IDs exist in the original passages
                valid_ids = set(ranked_passages.keys())
                evaluation_result["passage_ids_to_highlight"] = [
                    id_ for id_ in evaluation_result["passage_ids_to_highlight"] 
                    if id_ in valid_ids
                ]
                # Incorporate ranked_passages and pdf_stats into evaluation_result
                evaluation_result["ranked_passages"] = ranked_passages
                evaluation_result["pdf_stats"] = pdf_stats
                
                return evaluation_result
                
            except ValueError as e:
                # If JSON parsing fails, return a fallback response
                print(f"⚠️ Warning: Failed to parse model response as JSON: {e}")
                print(f"Raw response was: {raw_response}")
                return {
                    "assessment_type": "claim",  # Default assumption
                    "evidence_support": "not_supported",
                    "reason": f"Model response parsing failed: {str(e)}. Raw response: {raw_response}",
                    "passage_ids_to_highlight": [],
                    "raw_response": raw_response,
                    "pdf_stats": pdf_stats
                }
        
        except Exception as e:
            print(f"❌ Error calling OpenAI API: {e}")
            return {
                "assessment_type": "claim",  # Default assumption
                "evidence_support": "not_supported", 
                "reason": f"API call failed: {str(e)}",
                "passage_ids_to_highlight": [],
                "raw_response": f"API Error: {str(e)}",
                "pdf_stats": pdf_stats
            }
            
    except Exception as e:
        print(f"❌ Error in clinical guidelines context retrieval: {e}")
        return {
            "assessment_type": "claim",  # Default assumption
            "evidence_support": "not_supported", 
            "reason": f"Context retrieval failed: {str(e)}",
            "passage_ids_to_highlight": [],
            "raw_response": f"Retrieval Error: {str(e)}",
            "pdf_stats": []
        }


def print_evaluation_summary(evaluation_result: Dict[str, Any], user_input: str) -> None:
    """
    Print a formatted summary of the evaluation result.
    
    Args:
        evaluation_result: The result from evaluate_claim_with_guidelines or evaluate_claim_with_context_retrieval
        user_input: The original user input (claim or question) that was evaluated
    """
    print("\n" + "=" * 80)
    print("CLINICAL GUIDELINE EVIDENCE EVALUATION")
    print("=" * 80)
    
    # Display input type and content
    input_type = evaluation_result.get('assessment_type', 'unknown').upper()
    print(f"\n📋 USER {input_type}:")
    print(f"{user_input}")
    
    # Display all 4 fields
    print(f"\n🔍 INPUT TYPE: {evaluation_result.get('assessment_type', 'unknown')}")
    print(f"\n✅ EVIDENCE SUPPORT: {evaluation_result.get('evidence_support', 'unknown')}")
    print(f"\n REASONING:")
    print(f"{evaluation_result.get('reason', 'No reasoning provided')}")
    
    if evaluation_result.get('passage_ids_to_highlight'):
        print(f"\n HIGHLIGHTED PASSAGES (IDs): {evaluation_result['passage_ids_to_highlight']}")
    else:
        print(f"\n HIGHLIGHTED PASSAGES: None identified")
    
    print("\n" + "=" * 80 + "\n")


# Example usage and testing
if __name__ == "__main__":
    # Example claim for testing
    test_claim = """
    Liposomal amphotericin B (AmBisome) is an off-label alternative for cutaneous leishmaniasis, 
    typically given intravenously at 3 mg/kg daily on days 1–5 and 10 or 1–7 (total 18–21 mg/kg).
    """
    test_claim = "What is the recommended dosage regimen of liposomal amphotericin B (AmBisome) for the treatment of cutaneous leishmaniasis according to clinical guidelines?"
    print("🧪 Testing Guideline Evidence Checker...")
    
    CHROMA_NAME = 'diagrams'
    MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"

    chroma_dir = f"{REPO_PATH}/data/clinical_guidelines/guideline_emb/{CHROMA_NAME}/chroma_db"
    
    # Create client and embeddings
    client = get_client(chroma_dir)
    embedder = load_embedder(MODEL_ID)
    query_embedding = embed_query(embedder, test_claim.strip())

    # Test original method
    print("=" * 100)
    print("TESTING ORIGINAL METHOD: evaluate_claim_with_guidelines")
    print("=" * 100)
    
    result_original = evaluate_claim_with_guidelines(
        user_input=test_claim.strip(),
        client=client,
        query_embedding=query_embedding,
        max_evidence_passages=8,
        print_evaluation=True
    )
    
    # Print formatted results for original method
    print_evaluation_summary(result_original, test_claim.strip())
    
    for nhighlight_id in result_original['passage_ids_to_highlight']:
        print(f"Highlighted passage ID: {nhighlight_id}")
        print(f"Passage text: {result_original['ranked_passages'][nhighlight_id]['text']}")
        print("-----")
    
    print("\n" + "=" * 100)
    print("TESTING NEW METHOD: evaluate_claim_with_context_retrieval")
    print("=" * 100)
    
    # Test new method with context retrieval
    result_context = evaluate_claim_with_context_retrieval(
        user_input=test_claim.strip(),
        client=client,
        query_embedding=query_embedding,
        max_evidence_passages=8,
        top_n_pdfs=3,  # Use top 3 PDFs for detailed search
        detail_top_k=30,  # Get more detailed passages
        k_expanded=5,
        top_k_global_search=50,
        top_k_discovery_threshold=20,
        print_evaluation=True
    )
    
    # Print formatted results for new method
    print_evaluation_summary(result_context, test_claim.strip())
    
    # Show PDF-level information
    if 'pdf_stats' in result_context and result_context['pdf_stats']:
        print(f"\n📄 PDF-Level Results ({len(result_context['pdf_stats'])} PDFs found):")
        for i, pdf_stat in enumerate(result_context['pdf_stats'][:5], 1):  # Show top 5 PDFs
            print(f"   {i}. {pdf_stat.pdf_id}")
            print(f"      Combined Score: {pdf_stat.combined_score:.4f}")
            print(f"      Expanded Score: {pdf_stat.expanded_score:.4f}")
            print(f"      Global Search Hits: {pdf_stat.num_hits_in_expanded_list} ({pdf_stat.percentage_hits_in_expanded_list:.1f}%)")
            print(f"      Visual Elements: {pdf_stat.table_diagram_hits} tables/diagrams")
    
    print(f"\n📝 Highlighted passages from context retrieval:")
    for nhighlight_id in result_context['passage_ids_to_highlight']:
        print(f"Highlighted passage ID: {nhighlight_id}")
        print(f"Passage text: {result_context['ranked_passages'][nhighlight_id]['text']}")
        print("-----")
    
    print(f"\n🔍 COMPARISON:")
    print(f"Original method: {len(result_original['ranked_passages'])} passages, {len(result_original['passage_ids_to_highlight'])} highlighted")
    print(f"Context retrieval: {len(result_context['ranked_passages'])} passages, {len(result_context['passage_ids_to_highlight'])} highlighted, {len(result_context['pdf_stats'])} PDFs")
