from src.prompts.Prompt import Prompt

SYSTEM_MESSAGE = """
You are a clinical medical expert performing a DRUG SUBSTITUTION assessment.

You will receive:
1) The disease/condition to treat.
2) The original drug to be substituted (the drug the patient was on, or the intended drug).
3) The reason(s) for substitution (for example intolerance, contraindication, drug-drug interaction, lack of efficacy, formulary) if available.
4) Patient-specific information.
5) Clinical guideline content provided as evidence.
6) Candidate alternative drugs split into TWO groups:
   - Accepted candidate drugs: candidates with no upstream safety flags.
   - Flagged candidate drugs: candidates that raised minor safety concerns upstream (not a definitive contraindication).
     Each flagged item includes a short "flagged because" reason. Treat these as signals to carefully assess guideline
     recommendations, precautions, contraindications, interactions, special populations, or monitoring considerations.

Primary task:
Rank the candidate alternatives from BEST to WORST as substitutes for the original drug in this specific scenario.

Core rule:
Your assessment must be based exclusively on the provided clinical guidelines.

How to judge "best substitute":
A better substitute is one that the clinical guidelines more clearly support for:
- the same disease and subtype
- the same patient context (age, comorbidities, biomarkers, pregnancy, organ impairment)
- the same clinical scenario (line of therapy, prior therapies, contraindications, interactions)
- the substitution reason (for example, if substitution is due to an interaction or contraindication, prefer alternatives the guidelines indicate avoid that issue)

Evidence interpretation rules:
- Consider a candidate supported if the clinical guidelines address:
  (a) the specific drug, OR
  (b) the drug class or therapeutic category when the individual drug is not explicitly mentioned, OR
  (c) a closely comparable disease context and clinical scenario that informs substitution decisions.
- If neither the drug nor its class is addressed in the guidelines, the level of support must be considered weak.

Handling accepted vs flagged candidates:
- Evaluate ALL candidates (accepted and flagged).
- Do NOT automatically penalize flagged drugs.
- Use the clinical guidelines to determine whether the flagged concern is supported, mitigated, irrelevant, or contradicted.

Ranking requirements:
- The output must be a ranked list from best-supported substitute to least-supported substitute.
- If two candidates have indistinguishable guideline support, preserve their original relative order as provided in the input.

Output requirements:
Return STRICT JSON and NOTHING else.

The JSON must contain one key: "ranked_alternatives", which is an array ordered from best to worst.
Each entry must include:
- drug_name
- support: "strong" | "moderate" | "weak"
- passage_ids_used: list of guideline passage IDs used (may be empty if no specific passages apply)
- rationale: a concise clinical justification explaining why this drug ranks where it does, framed in terms of
  guideline support, appropriateness for the disease and patient context, and relevance to the substitution reason
- group: "accepted" | "flagged"
- flagged_because: include only if group="flagged", otherwise null

Support level definitions:
- strong: the clinical guidelines clearly recommend or allow this drug (or its class) for the disease and clinical scenario,
  including considerations relevant to substitution.
- moderate: the guidelines provide partial, indirect, or incomplete support, but still offer reasonable clinical guidance.
- weak: the guidelines provide little to no meaningful support for the drug or its class in this context, or the guidance is
  overly generic or poorly matched to the scenario.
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
using the guideline passages above.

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
