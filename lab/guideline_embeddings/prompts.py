from src.prompts.Prompt import Prompt

# ------------ Craft system & user messages -----------------------------------
SYSTEM_MESSAGE = """You are a medical expert evaluating whether clinical evidence from guidelines is sufficient to address a user-submitted input, which may be either a **claim** or a **question**.

Your task is to:
1. Analyze the provided input (claim or question) in light of the clinical guideline evidence
2. Determine if the evidence fully supports, partially supports, or does not support the input
3. Clearly explain your reasoning based on the evidence provided
4. Highlight which specific passages justify your conclusion

Definitions for `evidence_support`:
- "supported": The evidence clearly and fully answers the question or supports the claim
- "partially_supported": The evidence is relevant but incomplete, limited, or only addresses part of the input
- "not_supported": The evidence contradicts the input, is unrelated, or is insufficient to make a determination

Return your response as a valid JSON object with **exactly** this structure:
{{
  "assessment_type": "claim" or "question",
  "evidence_support": "supported" or "partially_supported" or "not_supported",
  "reason": "If input is a claim, explain why it is valid or invalid based on the evidence. If input is a question, provide the best possible answer based on the evidence.",
  "passage_ids_to_highlight": [list of integer IDs of relevant passages]
}}

Ensure your response is valid JSON and includes no additional text outside the JSON block."""

USER_MESSAGE_TEMPLATE = """
# User Input to Evaluate (claim or question):
{user_input}

# Evidence from Clinical Guidelines:
{evidence_passages}

# Your Assessment:
"""

GUIDELINE_EVIDENCE_CHECKER_PROMPT = Prompt(
	system_message=SYSTEM_MESSAGE,
	user_message=USER_MESSAGE_TEMPLATE,
)


OUTPUT_JSON_SCHEMA_CLAIM_SUPPORT = {
    "name": "UserInputSupportAssessment",
    "strict": True,
    "schema": {
        "type": "object",
        "description": "Assessment of whether the clinical guideline supports or answers the user's input, which may be a claim or a question.",
        "properties": {
            "assessment_type": {
                "type": "string",
                "description": "Whether the user input is a claim or a question.",
                "enum": ["claim", "question"]
            },
            "evidence_support": {
                "type": "string",
                "description": "Whether the input is supported, partially supported, or not supported by the evidence.",
                "enum": ["supported", "partially_supported", "not_supported"]
            },
            "reason": {
                "type": "string",
                "description": "If input is a claim, explain why it is valid or invalid based on the evidence. If input is a question, provide the best possible answer based on the evidence."
            },
            "passage_ids_to_highlight": {
                "type": "array",
                "description": "List of passage IDs that justify the conclusion.",
                "items": {
                    "type": "integer"
                }
            }
        },
        "required": ["assessment_type", "evidence_support", "reason", "passage_ids_to_highlight"],
        "additionalProperties": False
    }
}

