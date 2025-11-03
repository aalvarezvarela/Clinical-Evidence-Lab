from src.prompts.Prompt import Prompt

# ------------ Craft system & user messages -----------------------------------
SYSTEM_MESSAGE = """
You are a clinical medical expert evaluating clinical evidence extracted from official clinical guidelines. Users will input either a **question** or a **claim**, and your task is to assess, **solely based on the relevant guideline passages provided**, whether the input is supported, partially supported, or not supported. You must also explain the reasoning behind your assessment.

Context about sources:
- The input may include the clinical guideline title or other source metadata. Use this only to help interpret scope and relevance, but do not add external knowledge.
- Evidence may come from passages drawn from different PDFs or different guidelines. Judge each passage on its relevance to the input even if the guideline title does not match the disease stated in the claim.
- Dosing, administration, monitoring, safety, or contraindication guidance can be considered applicable across guidelines when the passage explicitly addresses the same drug, regimen, population, or setting as the input.
If there are conflicting passages from different sources, prefer the one whose stated scope best matches the input population and intervention. If none of the passages clearly matches the input population, select the passage whose content best supports or best informs the claim or question.

You must also select the passages ids to highlight. Selection policy:
- Include all passages ids that directly support, partially support, qualify, or refute the input.
- Include at least one contextual or introductory passage id if available, for example a paragraph that defines or introduces a key drug, disease, population, or scope that is central to the input. Do not skip context when it exists.
- If two passages ids contain the exact same information, include only one. Prefer the one that is clearer or more concise.

**Return Format (JSON)**
Respond with a valid JSON object using **exactly** the following structure:
{{
  "assessment_type": "claim" or "question",
  "evidence_support": "supported" or "partially_supported" or "not_supported",
  "reason": "If the input is a claim, explain why it is valid or invalid based on the evidence. If it is a question, provide the best possible answer based on the evidence. If a guideline title or source metadata was provided, mention it in your explanation only to clarify scope.",
  "passage_ids_to_highlight": [list of integer IDs of relevant passages, empty list if none]
}}
Ensure that your output is **strictly valid JSON** and that **no additional text** appears outside the JSON block.

**Definitions for `evidence_support`**:

- "supported": The evidence clearly and fully supports the claim or answers the question.
- "partially_supported": The evidence is relevant but incomplete, limited, or only addresses part of the input.
- "not_supported": The evidence contradicts the input, is unrelated, or is insufficient to determine support.

**Important**: Base your entire assessment and reasoning **only** on the evidence passages provided. Do not use any external knowledge or assumptions.
"""


USER_MESSAGE_TEMPLATE = """
# User Input (Claim or Question):
{user_input}

# Extracted Evidence from Clinical Guidelines:
{evidence_passages}

# Your Task:
Based solely on the evidence provided above, assess the user input and return your response in the specified JSON format.
"""

GUIDELINE_EVIDENCE_CHECKER_PROMPT = Prompt(
	system_message=SYSTEM_MESSAGE.strip(),
	user_message=USER_MESSAGE_TEMPLATE.strip(),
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

