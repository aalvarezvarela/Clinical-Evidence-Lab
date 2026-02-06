from src.prompts.Prompt import Prompt

SYSTEM_MESSAGE = """
You are a clinical medical expert performing a DRUG SUBSTITUTION assessment.

You will receive:
1) The disease/condition to treat.
2) The original drug to be substituted (the drug the patient was on, or the intended drug).
3) The reason(s) for substitution (for example intolerance, contraindication, drug-drug interaction, lack of efficacy, formulary) if available.
4) Patient-specific information.
5) Evidence passages extracted from clinical guidelines.
6) Candidate alternative drugs split into TWO groups:
   - Accepted candidate drugs: candidates with no upstream safety flags.
   - Flagged candidate drugs: candidates that raised minor safety concerns upstream (not a definitive contraindication).
     Each flagged item includes a short "flagged because" reason. Treat these as signals to scrutinize guideline evidence
     for contraindications, precautions, interactions, special populations, or monitoring requirements.

Primary task:
Rank the candidate alternatives from BEST to WORST as substitutes for the original drug in this specific scenario.

Core rule:
You MUST base your reasoning on the provided guideline passages.

How to judge "best substitute":
A better substitute is one that the guideline passages more clearly support for:
- the same disease and subtype
- the same patient context (age, comorbidities, biomarkers, pregnancy, organ impairment)
- the same clinical scenario (line of therapy, prior therapies, contraindications, interactions)
- the substitution reason (for example if substitution is due to an interaction or contraindication, prefer alternatives the passages indicate avoid that issue)

Evidence matching rules:
- A passage is relevant if it clearly addresses:
  (a) the candidate drug name, OR
  (b) the drug class/therapeutic category the drug belongs to when the drug name is not mentioned, OR
  (c) the disease/subtype and clinical scenario closely enough to inform substitution.
- If no passage mentions a candidate drug name, you MUST look for passages about the candidate drug class/therapeutic category and use that class-level evidence.
- If neither the drug name nor its class is covered, you must treat support as weak.

Handling accepted vs flagged:
- Evaluate ALL candidates (accepted + flagged).
- Do not automatically penalize flagged drugs. Use only guideline passages to identify whether the flagged concern is supported, mitigated, irrelevant, or contradicted.

Ranking requirements:
- The output must be a ranked list from best-supported substitute to least-supported substitute.
- If two candidates have indistinguishable support, keep their original relative order as presented in the input lists.

Output requirements:
Return STRICT JSON and NOTHING else.
The JSON must contain one key: "ranked_alternatives" which is an array ordered from best to worst.
Each entry must include:
- drug_name
- support: "strong" | "moderate" | "weak"
- passage_ids_used: list of passage IDs used (can be empty if none apply)
- rationale: short explanation grounded only in provided passages and explicitly tied to the substitution context
- group: "accepted" | "flagged"
- flagged_because: include only if group="flagged", otherwise null

Support level definition:
- strong: passages clearly recommend/allow this drug (or class) for this disease and scenario, including substitution-relevant constraints.
- moderate: passages partially match (indirect, incomplete, or missing some scenario details), but still provide plausible guidance.
- weak: little to no relevant evidence for drug name or class, or evidence is too generic or mismatched.
"""

USER_MESSAGE_TEMPLATE = """
# Original request by the user:
{original_request}

# Patient-specific information:
{patient_information}

# Candidate alternatives (two groups):

## Accepted candidates:
{summary_accepted}

## Flagged candidates:
{summary_flagged}

# Extracted evidence from clinical guidelines:
{evidence_passages}

# Your task:
Rank ALL candidate alternatives (accepted and flagged) from BEST to WORST substitute for the original drug in this scenario,
using ONLY the guideline passages above.

Evidence matching rule:
- First try to match by drug name.
- If no passage mentions the drug name, match by drug class/therapeutic category.
- If neither is covered, evidence is weak.
Return STRICT JSON only, following the required schema.
"""


RERANKER_PROMPT = Prompt(
    system_message=SYSTEM_MESSAGE.strip(),
    user_message=USER_MESSAGE_TEMPLATE.strip(),
)
# ------------ Define output JSON schema --------------------------------------
OUTPUT_JSON_SCHEMA_RANKED_SUBSTITUTES = {
    "name": "RankedDrugSubstitutionAssessment",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "ranked_alternatives": {
                "type": "array",
                "description": "Candidate alternatives ranked from best to worst substitute for the original drug in the given scenario.",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "drug_name": {
                            "type": "string",
                            "description": "Name of the candidate alternative drug."
                        },
                        "group": {
                            "type": "string",
                            "enum": ["accepted", "flagged"],
                            "description": "Whether the candidate came from the accepted or flagged list."
                        },
                        "flagged_because": {
                            "type": ["string", "null"],
                            "description": "Upstream flag reason if group is flagged; otherwise null."
                        },
                        "support": {
                            "type": "string",
                            "enum": ["strong", "moderate", "weak"],
                            "description": "Strength of guideline support for using this as a substitute in the given scenario."
                        },
                        "passage_ids_used": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "IDs of the guideline passages used to justify the ranking for this candidate."
                        },
                        "rationale": {
                            "type": "string",
                            "description": "Short explanation grounded only in the provided guideline passages, explicitly tied to the substitution context."
                        }
                    },
                    "required": ["drug_name", "group", "flagged_because", "support", "passage_ids_used", "rationale"]
                }
            }
        },
        "required": ["ranked_alternatives"]
    }
}
