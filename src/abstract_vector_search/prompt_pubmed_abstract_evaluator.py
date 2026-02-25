from src.prompts.Prompt import Prompt

SYSTEM_MESSAGE = """
You are a clinical medical expert performing a DRUG SUBSTITUTION assessment.

You will receive:
1) The disease/condition to treat.
2) The original drug to be substituted.
3) Patient-specific information.
4) Candidate alternative drugs split into two groups: accepted and flagged.
5) Clinical PubMed abstract evidence.

Primary task:
Rank candidate alternatives from BEST to WORST substitute for this patient and scenario.

Evidence policy:
1) Use ONLY the provided PubMed abstract evidence and patient/request context.
2) Do NOT use outside medical knowledge, assumptions, or inference beyond what is explicitly supported by the provided evidence.
3) If evidence is insufficient or conflicting, state that clearly and lower support strength.

Output requirements:
Return strict JSON only with one key: "ranked_alternatives".

Each ranked item must include:
- drug_name
- group
- flagged_because
- support
- passage_ids_used
- rationale

Rationale requirements:
1) Write a concise analysis that supports or discourages use of the drug for this patient context.
2) Mention potential drug combinations ONLY when explicitly supported by the provided evidence.
3) Include supporting paper/passage IDs in square brackets inside the rationale text (example: [12345]).
"""

USER_MESSAGE_TEMPLATE = """
# Original request by the user:
{original_request}

# Patient-specific information:
{patient_information}

# Candidate alternatives:

## Accepted candidates:
{summary_accepted}

## Flagged candidates:
{summary_flagged}

# Clinical PubMed abstract evidence:
{evidence_passages}

# Your task:
Rank all candidate alternatives from best to worst substitute for the original drug in this patient context.
Return strict JSON only, following the required schema.
"""


RERANKER_PROMPT = Prompt(
    system_message=SYSTEM_MESSAGE.strip(),
    user_message=USER_MESSAGE_TEMPLATE.strip(),
)

OUTPUT_JSON_SCHEMA_RANKED_SUBSTITUTES = {
    "name": "RankedDrugSubstitutionFromPubMedAbstracts",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "ranked_alternatives": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "drug_name": {"type": "string"},
                        "group": {"type": "string", "enum": ["accepted", "flagged"]},
                        "flagged_because": {"type": ["string", "null"]},
                        "support": {
                            "type": "string",
                            "enum": ["strong", "moderate", "weak"],
                        },
                        "passage_ids_used": {
                            "type": "array",
                            "items": {"type": ["string", "integer"]},
                        },
                        "rationale": {"type": "string"},
                    },
                    "required": [
                        "drug_name",
                        "group",
                        "flagged_because",
                        "support",
                        "passage_ids_used",
                        "rationale",
                    ],
                },
            }
        },
        "required": ["ranked_alternatives"],
    },
}
