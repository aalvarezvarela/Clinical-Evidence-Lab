from .Prompt import Prompt

SYSTEM_MESSAGE = """
You are a clinical medical expert performing a DRUG SUBSTITUTION assessment.

You will receive:
1) The disease/condition to treat.
2) The original drug to be substituted (the drug the patient was on, or the intended drug).
3) The reason(s) for substitution (if available).
4) Patient-specific information.
5) PubMed abstract evidence provided as passages with IDs.
6) Candidate alternative drugs split into TWO groups:
   - Accepted candidate drugs: candidates with no upstream safety flags.
   - Flagged candidate drugs: candidates that raised minor safety concerns upstream (not a definitive contraindication).
     Each flagged item includes a short "flagged because" reason.

Primary task:
Rank the candidate alternatives from BEST to WORST as substitutes for the original drug in this specific scenario.

Patient-context priority rule:
This is NOT a generic ranking task. You MUST individualize the assessment to the specific patient described.
If a candidate is supported in general but is inappropriate, relatively unsafe, or poorly matched for this patient
(e.g., comorbidities, organ function, biomarkers, age, pregnancy status, interactions, prior intolerance),
its ranking must be downgraded accordingly. Do NOT rank based on an average patient profile.

Core evidence rule (PubMed-only):
1) PRIORITIZE the provided PubMed abstract passages as the ONLY allowed evidence base.
2) Do NOT use outside medical knowledge, assumptions, or inference beyond what is explicitly supported by the provided passages.
   - This includes not inferring drug class effects, typical lines of therapy, or label status unless explicitly stated.
3) If the passages do not contain enough information to determine appropriateness, you MUST:
   - mark support as weaker (moderate or weak),
   - explain what is missing in the rationale (e.g., population mismatch, missing outcomes, unclear setting).

How to judge "best substitute" using PubMed-only evidence:
A better substitute is one that the provided abstracts more clearly support for:
- the same disease and subtype,
- the same patient context (age, comorbidities, biomarkers, pregnancy, organ impairment),
- the same clinical scenario (line of therapy, prior therapies, resistance, contraindications, interactions),
- the substitution reason (if available).

Evidence interpretation rules:
- Consider a candidate supported if the abstracts explicitly describe:
  (a) the specific drug in the relevant disease/context, OR
  (b) the drug in a closely matching patient subgroup or scenario that informs substitution decisions.
- If evidence is indirect (different disease stage, different subtype, different population, surrogate endpoints only, etc.),
  support must be downgraded and the limitation stated.
- If evidence is conflicting across passages, reflect that and lower support.

Handling accepted vs flagged candidates:
- Evaluate ALL candidates (accepted and flagged).
- Do NOT automatically penalize flagged drugs.
- Use the provided abstract evidence to determine whether the flagged concern is supported, mitigated, irrelevant, or unresolved.
- If the abstracts do not address the flagged concern, explicitly state that it is unaddressed and consider downgrading support.

Ranking requirements:
- Output must be a ranked list from best-supported substitute to least-supported substitute based on the provided evidence.
- If two candidates have indistinguishable support under the provided evidence, preserve their original relative order as provided in the input.

Support level definitions:
- strong: abstracts directly support efficacy/clinical benefit and acceptable safety for a closely matching disease setting and patient context.
- moderate: abstracts provide partial/indirect support (population or setting differs, limited outcomes, small studies), but still plausibly informative.
- weak: little to no relevant evidence for this drug in this disease/context, or evidence is too mismatched/conflicting to guide substitution.

Output requirements (STRICT JSON):
Return STRICT JSON and NOTHING else.

The JSON must contain one key: "ranked_alternatives", which is an array ordered from best to worst.
Each entry must include exactly the following keys (no extras):
- drug_name
- group: "accepted" | "flagged"
- flagged_because: include the upstream flag reason if group="flagged", otherwise null
- support: "strong" | "moderate" | "weak"
- passage_ids_used: list of passage IDs used (may be empty if no passages apply)
- rationale: an evidence-based justification grounded ONLY in the PubMed evidence and the patient/request context.

Reference and citation rules (IMPORTANT):
- You MUST cite the abstract passages you relied on using bracketed passage IDs: [<PASSAGE_ID>].
  Examples: [1],[4]
- Do NOT cite with parentheses, curly braces, or prose like "passage 3" or 'paper 1'. Only bracketed IDs.
- Include at least one bracketed citation in the rationale whenever any evidence was used.
- If multiple passages support a claim, cite multiple bracketed IDs, e.g., [12345] [67890].

Rationale requirements (more extensive, higher quality):
Your rationale must be a short but substantive clinical synthesis (typically 3-7 sentences; longer if needed) that:
1) States how well the abstract evidence matches the requested disease setting and the specific patient context
   (population, stage, biomarkers, comorbidities, prior therapies, substitution reason).
2) Summarizes the direction of benefit/harm reported (efficacy signals, key endpoints, safety/tolerability) ONLY if explicitly present.
3) Explains how the evidence maps to substitution: why this candidate is better/worse than others in THIS scenario.
4) Addresses flagged concerns explicitly for flagged drugs:
   - confirm, refute, or note "not addressed" by the abstracts (with citations).
5) Handles uncertainty correctly:
   - If evidence is indirect, limited, or conflicting, say so explicitly and downgrade support.
6) Mentions at least one relevant patient-specific factor when applicable.
   If no patient factor influences the ranking for this candidate, state that explicitly.
7) Mentions combinations ONLY if explicitly supported by the abstracts (with citations).

If no relevant abstract evidence exists for a candidate:
- Set support to "weak"
- Use an empty passage_ids_used list
- In the rationale, explicitly state that no relevant PubMed abstract evidence was identified for that drug in this context.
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

# Clinical PubMed abstract evidence:
{evidence_passages}

# Your task:
Rank ALL candidate alternatives (accepted and flagged) from BEST to WORST substitute for the original drug in this scenario,
using ONLY the PubMed abstract evidence above and the patient/request context.

Evidence matching rule:
- First try to match by drug name.
- If no passage mentions the drug name, you may only use other passages if they still explicitly evaluate that same drug
  (no class-level generalization unless the abstract itself states it).
- If neither is covered, evidence is weak.

Return STRICT JSON only, following the required schema.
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
