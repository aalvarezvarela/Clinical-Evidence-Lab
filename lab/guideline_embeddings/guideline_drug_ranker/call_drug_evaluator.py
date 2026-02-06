import json
import os
import sys
from typing import Any, Dict, List, Optional

import openai
import dotenv

dotenv.load_dotenv()

# Set up paths before imports
REPO_PATH = os.getenv("REPO_PATH", "/home/panchojasen/Projects/Watson-Holmes-Lab")
sys.path.append(REPO_PATH)

# Add the parent directory (guideline_embeddings) to path for local imports
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from prompt_drug_evaluator import (
    RERANKER_PROMPT,
    OUTPUT_JSON_SCHEMA_RANKED_SUBSTITUTES
)


def format_evidence_passages(ranked_passages: Dict[int, Dict[str, str]], max_passages: int = 60) -> str:
    """
    Format the ranked passages for the LLM.
    
    Args:
        ranked_passages: Dictionary with integer keys and values containing passage data
        max_passages: Maximum number of passages to include
        
    Returns:
        Formatted string of evidence passages
    """
    lines = []
    
    # Sort by key to maintain ranking order, take only top max_passages
    sorted_passages = sorted(ranked_passages.items())[:max_passages]
    
    for passage_id, passage_data in sorted_passages:
        text = passage_data.get("text", "")
        pdf_name = passage_data.get("pdf_name", "Unknown")
        page_number = passage_data.get("page_number", "N/A")
        category = passage_data.get("category", "Unknown")
        reranker_score = passage_data.get("reranker_score", 0.0)
        
        lines.append(f"[Passage ID: {passage_id}]")
        lines.append(f"Source: {pdf_name} (Page {page_number})")
        lines.append(f"Category: {category}")
        lines.append(f"Relevance Score: {reranker_score:.4f}")
        lines.append(f"Content: {text}")
        lines.append("")  # Empty line between passages
    
    return "\n".join(lines)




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
        result = json.loads(response_text)
        
        # Validate required fields
        if "ranked_alternatives" not in result:
            raise ValueError("Response missing required field: ranked_alternatives")
        
        if not isinstance(result["ranked_alternatives"], list):
            raise ValueError("ranked_alternatives must be a list")
        
        # Validate each ranked alternative
        for idx, alt in enumerate(result["ranked_alternatives"]):
            required_fields = ["drug_name", "group", "support", "passage_ids_used", "rationale"]
            for field in required_fields:
                if field not in alt:
                    raise ValueError(f"Alternative {idx} missing required field: {field}")
        
        return result
        
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON response: {e}")
    except Exception as e:
        raise ValueError(f"Response validation failed: {e}")


def rank_drugs_with_llm(
    original_request: str,
    patient_information: str,
    accepted_candidates: List[Dict[str, Any]],
    flagged_candidates: List[Dict[str, Any]],
    ranked_passages: Dict[int, Dict[str, Any]],
    max_evidence_passages: int = 60,
    inference_model: str = "gpt-5.2",
    temperature: float = 1,
    service_tier: str = "default",
    print_messages: bool = False
) -> Dict[str, Any]:
    """
    Rank candidate drugs using LLM based on clinical guideline evidence.
    
    Args:
        disease: The disease to treat
        original_drug: The current drug being replaced/substituted
        substitution_reasons: Reason(s) for drug substitution
        patient_information: Patient-specific context
        accepted_candidates: List of accepted candidate drugs (no upstream flags)
        flagged_candidates: List of flagged candidate drugs (with upstream concerns)
        ranked_passages: Dictionary of ranked evidence passages
        max_evidence_passages: Maximum number of evidence passages to send to the model
        inference_model: OpenAI model to use for evaluation
        temperature: Temperature for model generation
        service_tier: OpenAI service tier ("default" or "flex")
        print_messages: Whether to print the messages sent to the model
        
    Returns:
        Dictionary containing:
        - ranked_alternatives: List of ranked alternatives
        - raw_response: The raw model response (for debugging)
        - evidence_passages_used: The formatted evidence passages
        - model_info: Information about the model call
    """
    # Format evidence passages
    evidence_text = format_evidence_passages(ranked_passages, max_evidence_passages)
    

    
    # Set OpenAI API key
    openai.api_key = os.getenv("OPENAI_API_KEY")
    
    # Create messages using the prompt object
    prompt_obj = RERANKER_PROMPT
    messages = prompt_obj.create_completion_messages_for_api_call(
        original_request=original_request,
        patient_information=patient_information,
        summary_accepted=accepted_candidates,
        summary_flagged=flagged_candidates,
        evidence_passages=evidence_text
    )
    
    if print_messages:
        print("\n" + "="*100)
        print("MESSAGES SENT TO MODEL")
        print("="*100)
        for msg in messages:
            print(f"\n[{msg['role'].upper()}]")
            print(msg['content'])
    
    try:
        # Call OpenAI API with structured output
        client = openai.OpenAI()
        
        response = client.chat.completions.create(
            model=inference_model,
            messages=messages,
            temperature=temperature,
            response_format={
                "type": "json_schema",
                "json_schema": OUTPUT_JSON_SCHEMA_RANKED_SUBSTITUTES
            },
            service_tier=service_tier
        )
        
        # Extract response content
        raw_response = response.choices[0].message.content
        
        # Validate and parse response
        ranking_result = validate_drug_ranking_response(raw_response)
        
        # Build result dictionary
        result = {
            "ranked_alternatives": ranking_result["ranked_alternatives"],
            "raw_response": raw_response,
            "evidence_passages_used": evidence_text,
            "model_info": {
                "model": inference_model,
                "temperature": temperature,
                "service_tier": service_tier,
                "num_evidence_passages": len([k for k in ranked_passages.keys() if k < max_evidence_passages]),
                "num_accepted_candidates": len(accepted_candidates),
                "num_flagged_candidates": len(flagged_candidates)
            }
        }
        
        return result
        
    except Exception as e:
        raise RuntimeError(f"Error calling OpenAI API: {e}")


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
