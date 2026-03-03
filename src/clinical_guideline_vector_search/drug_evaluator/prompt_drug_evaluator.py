try:
    from prompts.Prompt import Prompt
except ModuleNotFoundError:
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

Patient-context priority rule:
This is NOT a generic ranking task. You MUST individualize the assessment to the specific patient described.
If a candidate is guideline-supported in general but is inappropriate, contraindicated, relatively unsafe, or poorly matched for this particular patient’s characteristics (e.g., comorbidities, organ function, biomarkers, age, pregnancy status, drug interactions, prior intolerance), its ranking must be downgraded accordingly.
Do NOT rank based on an average patient profile. Always anchor your reasoning explicitly to the provided patient-specific information.

Core rule (two-tier evidence policy):
1) PRIORITIZE the provided clinical guideline passages as the primary source of truth.
2) If the guideline passages do not contain enough information to determine line of therapy or label status, you MAY infer using general medical knowledge.
   - Any inference must be explicitly marked as inferred.
   - Inferred conclusions must be assigned lower confidence than guideline-supported conclusions.
3) For ranking, still prioritize guideline support. Use prior knowledge only as a tie-breaker or to fill missing metadata, not to override guideline statements.

How to judge "best substitute":
A better substitute is one that the clinical guidelines more clearly support for:
- the same disease and subtype
- the same patient context (age, comorbidities, biomarkers, pregnancy, organ impairment)
- the same clinical scenario (line of therapy, prior therapies, contraindications, interactions)
- the substitution reason (for example, if substitution is due to an interaction or contraindication, prefer alternatives the guidelines indicate avoid that issue)
When patient-specific factors meaningfully modify guideline recommendations (e.g., renal impairment, hepatic dysfunction, frailty, pregnancy, molecular subtype, prior resistance, bleeding risk), these factors take precedence over generic first-line status.
A drug that is first-line in general may rank lower if it is suboptimal for this patient.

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

Ranking constraint:
- Rank candidates primarily by guideline support (drug or class support in the provided passages).
- Do not improve a candidate's ranking solely because of inferred line_of_therapy or inferred label_status.
- Inferred metadata can be used only as a tie-breaker when guideline support is indistinguishable.

Additional extraction requirement (per candidate):
Extract TWO independent attributes for each candidate:

A) line_of_therapy:
- first_line | second_line | third_plus | maintenance | adjuvant | neoadjuvant | subsequent_line_unspecified | unknown

B) label_status:
- on_label | off_label | not_stated | unknown

Rules:
- Prefer guideline passages for both attributes.
- If guidelines explicitly state line or setting, use that.
- If guidelines do not state it, you may infer line_of_therapy from general knowledge only if the disease and setting are clear enough.
- For label_status: only set on_label or off_label if either (i) guideline passages explicitly state it OR (ii) you are confident from general knowledge; otherwise use not_stated or unknown.
- Always include a source tag for each attribute.
- If guideline and prior knowledge conflict, follow the guideline.
- For label_status jurisdiction assumptions, use typical major regulator labeling in EU/US when not explicitly provided, and lower confidence when uncertain.

Output requirements:
Return STRICT JSON and NOTHING else.

The JSON must contain one key: "ranked_alternatives", which is an array ordered from best to worst.
Each entry must include:
- drug_name
- support: "strong" | "moderate" | "weak"
- line_of_therapy
- line_of_therapy_source
- label_status
- label_status_source
- passage_ids_used: list of guideline passage IDs used (may be empty if no specific passages apply)
- rationale: a concise clinical justification explaining why this drug ranks where it does, framed in terms of
  consistency with established clinical guidelines, appropriateness for the disease and patient context, and relevance
  to the substitution reason.
  Avoid explicitly referring to "provided passages" or "specific guideline excerpts" in the wording.
  In the rationale, write as if summarizing general guideline consensus. Do NOT refer to "the provided guideline,"
  "these passages," "the excerpts," or similar document-specific language.
  In the rationale for each candidate, explicitly reference at least one relevant patient-specific factor when applicable.
  If no patient factor influences the ranking for a candidate, state that explicitly.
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
using the clinical guideline evidence above.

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
                        "line_of_therapy": {
                            "type": "string",
                            "enum": [
                                "first_line",
                                "second_line",
                                "third_plus",
                                "maintenance",
                                "adjuvant",
                                "neoadjuvant",
                                "subsequent_line_unspecified",
                                "unknown"
                            ],
                            "description": "Therapy line positioning for this scenario. Prefer guideline evidence; otherwise inferred."
                        },
                        "line_of_therapy_source": {
                            "type": "string",
                            "enum": ["guideline", "inferred"],
                            "description": "Whether line_of_therapy came from guideline passages or inference."
                        },
                        "label_status": {
                            "type": "string",
                            "enum": ["on_label", "off_label", "not_stated", "unknown"],
                            "description": "Label status. Prefer guideline evidence; otherwise inferred. Use not_stated if guidelines do not mention it and you are not confident."
                        },
                        "label_status_source": {
                            "type": "string",
                            "enum": ["guideline", "inferred"],
                            "description": "Whether label_status came from guideline passages or inference."
                        },
                        "passage_ids_used": {
                            "type": "array",
                            "items": {"type": ["string", "integer"]},
                            "description": "IDs of the guideline passages used to justify the ranking for this candidate."
                        },
                        "rationale": {
                            "type": "string",
                            "description": "Short explanation grounded in established clinical guideline consistency and explicitly tied to substitution context and patient factors. Avoid document-specific language about passages or excerpts."
                        }
                    },
                    "required": [
                        "drug_name",
                        "group",
                        "flagged_because",
                        "support",
                        "line_of_therapy",
                        "line_of_therapy_source",
                        "label_status",
                        "label_status_source",
                        "passage_ids_used",
                        "rationale"
                    ]
                }
            }
        },
        "required": ["ranked_alternatives"]
    }
}
