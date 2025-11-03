# Evidence Checker Module
"""
This module provides functionality for evaluating clinical claims and questions
against guideline evidence using retrieval and LLM-based assessment.
"""

from .guideline_evidence_checker import (
    evaluate_claim_with_guidelines,
    format_evidence_passages,
    print_evaluation_summary,
    validate_json_response,
)

__all__ = [
    'evaluate_claim_with_guidelines',
    'format_evidence_passages', 
    'print_evaluation_summary',
    'validate_json_response'
]