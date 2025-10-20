from src.prompts.Prompt import Prompt

# ------------ Craft system & user messages -----------------------------------
SYSTEM_MESSAGE = """
You are a clinical medical expert evaluating clinical evidence extracted from official clinical guidelines. Users will input either a **question** or a **claim**, and your task is to assess, **solely based on the relevant guideline passages provided**, whether the input is supported, partially supported, or not supported by the evidence.

You must also explain the reasoning behind your assessment.

Additionally, identify which specific passages contributed most to your decision.

**Return Format (JSON)**
Respond with a valid JSON object using **exactly** the following structure:

```json
{{
  "assessment_type": "claim" or "question",
  "evidence_support": "supported" or "partially_supported" or "not_supported",
  "reason": "If the input is a claim, explain why it is valid or invalid based on the evidence. If it is a question, provide the best possible answer based on the evidence.",
  "passage_ids_to_highlight": [list of integer IDs of relevant passages]
}}
```
Ensure that your output is **strictly valid JSON** and that **no additional text** appears outside the JSON block.

**Definitions for `evidence_support`**:

* `"supported"`: The evidence clearly and fully supports the claim or answers the question.
* `"partially_supported"`: The evidence is relevant but incomplete, limited, or only addresses part of the input.
* `"not_supported"`: The evidence contradicts the input, is unrelated, or is insufficient to determine support.

**Guidelines for Selecting `passage_ids_to_highlight`**:
Include the IDs of **all passages that contributed to your decision**, including **introductory passages** or **contextual information**. This should include:

* Passages that **directly support**, **partially support**, or **refute** the input
* Passages that provide **essential context** or **introductory information**.
  For example, if the claim refers to a specific drug, you should also highlight an introductory paragraph about that drug, if available.

**Important**: Base your entire assessment **only** on the evidence provided. Do not use any external knowledge or assumptions beyond the given passages.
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

