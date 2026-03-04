import json
import os
from typing import Any, Dict, List, Optional, Union

import dotenv
import openai

dotenv.load_dotenv()

from abstract_vector_search.prompts.prompt_pubmed_abstract_evaluator import (
    OUTPUT_JSON_SCHEMA_RANKED_SUBSTITUTES,
    RERANKER_PROMPT,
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


def format_evidence_abstracts(
    selected_abstracts: Dict[int, Dict[str, Any]],
    max_abstracts: int = 60,
) -> str:
    """
    Format selected PubMed abstracts for LLM evidence input.
    Includes only title, journal, and abstract text.
    Passage IDs are represented as bracketed IDs (e.g., [12]).
    """
    lines: List[str] = []
    sorted_abstracts = sorted(selected_abstracts.items())[:max_abstracts]

    for abstract_id, abstract_data in sorted_abstracts:
        text = abstract_data.get("text", "")
        title = abstract_data.get("title") or abstract_data.get("pdf_name", "Unknown")
        journal = abstract_data.get("journal", "N/A")
        publication_date = abstract_data.get("publication_date")
        year = abstract_data.get("year")

        if publication_date:
            date_fragment = str(publication_date).strip()
        elif year:
            date_fragment = str(year).strip()
        else:
            date_fragment = None

        lines.append(f"[{abstract_id}]")
        lines.append(f"Title: {title}")
        if date_fragment:
            lines.append(f"Journal: {journal} ({date_fragment})")
        else:
            lines.append(f"Journal: {journal}")
        lines.append(f"Abstract: {text}")
        lines.append("")

    return "\n".join(lines)


def validate_abstract_ranking_response(response_text: str) -> Dict[str, Any]:
    """
    Validate and parse model JSON response for PubMed abstract ranking.
    """
    try:
        result = json.loads(response_text)

        if "ranked_alternatives" not in result:
            raise ValueError("Response missing required field: ranked_alternatives")

        if not isinstance(result["ranked_alternatives"], list):
            raise ValueError("ranked_alternatives must be a list")

        for idx, alt in enumerate(result["ranked_alternatives"]):
            required_fields = [
                "drug_name",
                "group",
                "support",
                "passage_ids_used",
                "rationale",
            ]
            for field in required_fields:
                if field not in alt:
                    raise ValueError(
                        f"Alternative {idx} missing required field: {field}"
                    )

        return result

    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON response: {exc}")
    except Exception as exc:
        raise ValueError(f"Response validation failed: {exc}")


def rank_drugs_with_pubmed_abstracts_llm(
    original_request: str,
    patient_information: str,
    accepted_candidates: Union[str, List[Dict[str, Any]]],
    flagged_candidates: Union[str, List[Dict[str, Any]]],
    selected_abstracts: Dict[int, Dict[str, Any]],
    max_evidence_abstracts: int = 60,
    inference_model: str = "gpt-5.2",
    service_tier: str = "default",
    print_messages: bool = False,
    verbose: int = 1,
) -> Dict[str, Any]:
    """
    Rank candidate drugs using LLM based on clinical PubMed abstract evidence.
    """

    def _count_candidates(value: Union[str, List[Dict[str, Any]]]) -> int:
        if isinstance(value, list):
            return len(value)
        if isinstance(value, str):
            return len(
                [line for line in value.splitlines() if line.strip().startswith("- ")]
            )
        return 0

    verbose = _normalize_verbose(verbose)
    should_print_messages = print_messages or verbose >= 2
    evidence_text = format_evidence_abstracts(selected_abstracts, max_evidence_abstracts)

    openai.api_key = os.getenv("OPENAI_API_KEY")

    prompt_obj = RERANKER_PROMPT
    messages = prompt_obj.create_completion_messages_for_api_call(
        original_request=original_request,
        patient_information=patient_information,
        summary_accepted=accepted_candidates,
        summary_flagged=flagged_candidates,
        evidence_passages=evidence_text,
    )

    if should_print_messages:
        _vprint(verbose, 2, "\n" + "=" * 100)
        _vprint(verbose, 2, "MESSAGES SENT TO MODEL")
        _vprint(verbose, 2, "=" * 100)
        for msg in messages:
            _vprint(verbose, 2, f"\n[{msg['role'].upper()}]")
            _vprint(verbose, 2, msg["content"])

    try:
        client = openai.OpenAI()

        response = client.chat.completions.create(
            model=inference_model,
            messages=messages,
            response_format={
                "type": "json_schema",
                "json_schema": OUTPUT_JSON_SCHEMA_RANKED_SUBSTITUTES,
            },
            service_tier=service_tier,
        )

        raw_response = response.choices[0].message.content
        ranking_result = validate_abstract_ranking_response(raw_response)

        result = {
            "ranked_alternatives": ranking_result["ranked_alternatives"],
            "raw_response": raw_response,
            "evidence_abstracts_used": evidence_text,
            "model_info": {
                "model": inference_model,
                "service_tier": service_tier,
                "num_evidence_abstracts": len(
                    [k for k in selected_abstracts.keys() if k < max_evidence_abstracts]
                ),
                "num_accepted_candidates": _count_candidates(accepted_candidates),
                "num_flagged_candidates": _count_candidates(flagged_candidates),
            },
        }

        return result

    except Exception as exc:
        raise RuntimeError(f"Error calling OpenAI API: {exc}")


def print_abstract_ranking_results(result: Dict[str, Any], verbose: int = 1) -> None:
    """
    Pretty print ranking results from rank_drugs_with_pubmed_abstracts_llm.
    """
    verbose = _normalize_verbose(verbose)
    _vprint(verbose, 1, "\n" + "=" * 100)
    _vprint(verbose, 1, "PUBMED ABSTRACT DRUG RANKING RESULTS")
    _vprint(verbose, 1, "=" * 100)

    model_info = result.get("model_info", {})
    _vprint(verbose, 1, f"\nModel: {model_info.get('model', 'unknown')}")
    _vprint(verbose, 1, f"Temperature: {model_info.get('temperature', 'unknown')}")
    _vprint(
        verbose,
        1,
        f"Evidence abstracts used: {model_info.get('num_evidence_abstracts', 0)}",
    )
    _vprint(
        verbose,
        1,
        f"Accepted candidates: {model_info.get('num_accepted_candidates', 0)}",
    )
    _vprint(
        verbose,
        1,
        f"Flagged candidates: {model_info.get('num_flagged_candidates', 0)}",
    )

    ranked_alternatives = result.get("ranked_alternatives", [])
    _vprint(verbose, 1, f"\n{'=' * 100}")
    _vprint(verbose, 1, "RANKED ALTERNATIVES (Best to Worst)")
    _vprint(verbose, 1, f"{'=' * 100}")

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
