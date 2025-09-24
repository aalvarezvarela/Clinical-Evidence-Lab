from __future__ import annotations
from typing import get_origin, get_args, Union, Optional, List, Literal
from pydantic import BaseModel, Field, HttpUrl, ConfigDict
from openai import OpenAI
import json
import os


ActionEnum = Literal[
    "RECOMMEND", "CONSIDER", "AVOID", "CONTRAINDICATED", "DOSE_REDUCE", "HOLD"
]

LineOfTherapyEnum = Literal[
    "NEOADJUVANT", "ADJUVANT", "1L", "2L", "SALVAGE", "MAINTENANCE", "PALLIATIVE"
]

RouteEnum = Literal["IV", "IM", "SC", "PO", "PR", "IT", "INH", "TOP", "OPH", "TD"]

class AtomicRule(BaseModel):
    """
    Atomic rule encoded as (feature, comparator, value) -> action.
    Examples:
      eGFR < 30 mL/min/1.73m² -> AVOID
      Child-Pugh = C -> CONTRAINDICATED
      HLA-B*57:01 present -> AVOID
      with strong CYP3A4 inhibitors present -> AVOID
      QTc >= 500 ms -> HOLD
    """
    model_config = ConfigDict(extra="forbid")

    feature: str = Field(..., description="Clinical feature, lab, genotype, comorbidity, or interacting agent/class.")
    comparator: Literal["<", "<=", "=", ">=", ">", "∈", "≠", "present", "absent", "contains", "not_contains"] = Field(
        ..., description="Use present or absent when no numeric threshold is involved."
    )
    value: Optional[str] = Field(
        None, description="Threshold or category with units when applicable. Null if comparator is present or absent."
    )
    action: ActionEnum = Field(..., description=f"Action to take when the condition holds. Possible values are {list(ActionEnum)}")
    note: Optional[str] = Field(
        None, description="Short clarifying note quoted or minimally edited from the guideline."
    )

class MonitoringRule(BaseModel):
    """
    Monitoring encoded as a test plus cadence, with optional threshold-driven action.
    Example:
      test=CBC, cadence=weekly, threshold_rule=(ANC < 1.0, HOLD)
    """
    model_config = ConfigDict(extra="forbid")

    test: str = Field(..., description="Name of test to monitor, for example CBC, ECG, LFTs.")
    cadence: Optional[str] = Field(None, description="Cadence, for example weekly, every cycle, baseline then q3 months.")
    threshold_rule: Optional[AtomicRule] = Field(
        None, description="Optional atomic rule that triggers an action at a threshold."
    )

# class Evidence(BaseModel):
#     """
#     Evidence block required for every record.
#     Quote must be verbatim from the stated page of the given source and version.
#     """
#     model_config = ConfigDict(extra="forbid")

#     quote: str = Field(..., description="Verbatim quote supporting the extracted values.")
#     page: Union[int, List[int]] = Field(..., description="Page number or numbers within the source PDF.")
#     guideline_source: str = Field(..., description="Society or publisher, for example ACOG, CDC, ACC/AHA.")
#     guideline_version: str = Field(..., description="Version identifier or publication date string.")
#     source_pdf: HttpUrl = Field(..., description="Direct URL to the guideline PDF if available.")
#     section: Optional[str] = Field(None, description="Optional section or heading label.")



class ClinicalGuidelineDrug(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Core Treatment Details
    drug_name: str = Field(
        ...,
        description=(
            "The **main drug** being recommended. Only one drug per entry. "
            "If it is part of a combination, include only the name of this drug here. "
            "Do not include formulation, dose, route, or strength (e.g., 'tablet', 'IV', '500 mg'). "
            "Use the **generic name** whenever possible. Example: 'trastuzumab'"
        )
    )
    in_combination_with: Optional[List[str]] = Field(
        default=None,
        description=(
            "Partners in combination therapy as a list of generic names only. format it as a python list."
            "Example: ['pertuzumab', 'docetaxel']."
        ),
        json_schema_extra={"validation": "Literal"}
    )

    indication: Optional[str] = Field(
        None,
        description="The condition or disease for which this drug is recommended (e.g., 'HER2+ breast cancer').",
        json_schema_extra={"validation": "Literal"}
    )

    dose_strength: Optional[str] = Field(
        None,
        description="Dose strength without units (e.g., '500', '50').",
        json_schema_extra={"validation": "Literal"}
    )
    dose_strength_unit: Optional[str] = Field(
        None, description="Unit of the dose strength (e.g., 'mg', 'mg/m²').",
        json_schema_extra={"validation": "Literal"}
    )
    dose_frequency: Optional[str] = Field(
        None,
        description="Dosing frequency or schedule (e.g., 'BID', 'q3w', 'once weekly').",
        json_schema_extra={"validation": "Literal"}
    )
    total_dose: Optional[str] = Field(
        None,
        description="Total dose per cycle or body surface area (e.g., '1000 mg/m² over 3 days') if applicable.",
        json_schema_extra={"validation": "Literal"}
    )
    route: Optional[str] = Field(
        None,
        description="Route of administration (e.g., 'IV', 'oral', 'subcutaneous').",
        json_schema_extra={"validation": "Literal"}
    )
    formulation: Optional[str] = Field(
        None,
        description="Dosage form (e.g., 'tablet', 'solution for injection', 'extended-release').",
        json_schema_extra={"validation": "Literal"}
    )
    duration: Optional[str] = Field(
        None,
        description="Planned duration of treatment (e.g., '6 cycles', 'until progression', '14 days')."
    )
    administration_instructions: Optional[str] = Field(
        None,
        description="Special instructions for administration (e.g., 'take with food', 'infuse over 60 minutes')."
    )
    action: ActionEnum = Field(
        ..., description="Normalized action enum for this rule."
    )
    strength_of_recommendation: Optional[str] = Field(
        None,
        description="Formal strength or grade of recommendation (e.g., 'Grade 1A', 'strong', 'weak') if provided."
    )
    level_of_evidence: Optional[str] = Field(
        None,
        description="Level or quality of supporting evidence (e.g., 'Level I', 'high-quality RCT')."
    )

    # Safety and Special Populations
    renal_adjustment_rules: Optional[List[AtomicRule]] = Field(
        None, description="AtomicRule structure showing atomic renal rules, for example eGFR < 30 -> AVOID."
    )
    hepatic_adjustment_rules: Optional[List[AtomicRule]] = Field(
        None, description="AtomicRule structure showing atomic hepatic rules, for example Child-Pugh = C -> CONTRAINDICATED."
    )
    pharmacogenomic_rules: Optional[List[AtomicRule]] = Field(
        None, description="AtomicRule structure showing atomic PGx rules, for example HLA-B*57:01 present -> AVOID."
    )
    pregnancy_rules: Optional[List[AtomicRule]] = Field(
        None, description="AtomicRule structure showing atomic rules specific to pregnancy contexts."
    )
    race_ethnicity_rules: Optional[List[AtomicRule]] = Field(
        None, description="AtomicRule structure showing atomic rules specific to race or ancestry contexts."
    )
    contraindication_rules: Optional[List[AtomicRule]] = Field(
        None, description="AtomicRule structure showing atomic absolute or relative contraindications."
    )
    comorbidity_rules: Optional[List[AtomicRule]] = Field(
        None, description="AtomicRule structure showing atomic cautions or exclusions tied to comorbid conditions."
    )
    interaction_rules: Optional[List[AtomicRule]] = Field(
        None, description="AtomicRule structure showing atomic interactions including drugs and foods, for example with strong CYP3A4 inhibitors present -> AVOID."
    )
    monitoring_rules: Optional[List[MonitoringRule]] = Field(
        None, description="MonitoringRule schema with monitoring instructions with optional threshold-triggered actions."
    )
    vaccination_rules: Optional[List[AtomicRule]] = Field(
        None, description="AtomicRule structure showing atomic vaccine related rules, for example live vaccines present -> AVOID."
    )
    qt_rules: Optional[List[AtomicRule]] = Field(
        None, description="AtomicRule structure showing atomic QT-related rules, for example QTc >= 500 ms -> HOLD."
    )
    immunosuppression_rules: Optional[List[AtomicRule]] = Field(
        None, description="AtomicRule structure showing rules about infection risk and prophylaxis."
    )
    
    food_interactions: Optional[str] = Field(
        None,
        description="Relevant drug-food interactions (e.g., 'avoid grapefruit juice')."
    )


    # Mechanism and Biomarkers
    mechanism_of_action: Optional[str] = Field(
        None,
        description="How the drug works, or its target (e.g., 'HER2 inhibitor', 'BCL-2 antagonist')."
    )
    therapeutic_class: Optional[str] = Field(
        None,
        description="Therapeutic class (e.g., 'tyrosine kinase inhibitor', 'immune checkpoint inhibitor')."
    )
    biomarker_dependency: Optional[str] = Field(
        None,
        description="Required or predictive biomarkers for use (e.g., 'ALK-positive', 'EGFR-mutant')."
    )
    therapeutic_drug_monitoring: Optional[str] = Field(
        None,
        description="Whether therapeutic drug level monitoring is required or suggested."
    )

    # Evidence and Trial Context
    evidence_strength: Optional[str] = Field(
        None,
        description="Evidence strength rating (if given separately from recommendation grade)."
    )
    trial_info: Optional[str] = Field(
        None,
        description="Mentioned clinical trial(s) supporting the recommendation (e.g., 'MONALEESA-2', 'NCTxxxxx')."
    )
    outcome_summary: Optional[str] = Field(
        None,
        description="Key efficacy or safety outcomes supporting the recommendation (e.g., 'improved OS by 6 months')."
    )
    study_population_details: Optional[str] = Field(
        None,
        description="Study population details if relevant (e.g., 'hormone-receptor positive', 'treatment-naïve')."
    )
    comparator_details: Optional[str] = Field(
        None,
        description="Comparators used in supporting trials or evidence (e.g., 'vs placebo', 'compared to standard chemo')."
    )
    subgroup_notes: Optional[str] = Field(
        None,
        description="Mention of subgroup findings or population-specific benefit (e.g., 'benefit only in BRCA-mutated patients')."
    )

    line_of_therapy: Optional[LineOfTherapyEnum] = Field(
        None, description=f"Normalized treatment setting or line if stated. Possible values are {list(LineOfTherapyEnum)}"
    )
    
    # System-Level and Regulatory Info
    regulatory_status: Optional[str] = Field(
        None,
        description="Regulatory or approval status (e.g., 'FDA-approved', 'off-label per ESMO')."
    )
    biosimilar_notes: Optional[str] = Field(
        None,
        description="Notes about biosimilars or interchangeability if mentioned."
    )

    # Alternatives
    alternative_options: Optional[str] = Field(
        None,
        description="Alternative treatments suggested if this drug is not suitable (e.g., due to contraindications)."
    )
    class_level_recommendation: Optional[str] = Field(
        None,
        description="If the recommendation is for a class of drugs instead of a single agent (e.g., 'taxanes')."
    )
    
    # evidence: Evidence = Field(
    #     ..., description="Verbatim evidence supporting this record. Mandatory."
    # )


class ClinicalGuidelineExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    guideline_source: str = Field(
        "",
        description="Name of the organization that issued the guideline (e.g., 'NCCN', 'ESMO', 'ASCO')."
    )
    guideline_version: str = Field(
        "",
        description="Date, version, or year of the guideline if provided (e.g., 'v2.2024', 'March 2023')."
    )
    mentioned_drugs: List[ClinicalGuidelineDrug] = Field(
        ...,
        description="List of all drugs recommended in the guideline, each as a separate entry (even if part of the same combination)."
    )


system_msg = """
You are an information-extraction model designed to extract structured clinical guidance from a single guideline document. The guideline has been converted from PDF to Markdown. Work strictly with the text provided—do not rely on external knowledge. 
If a piece of information is not clearly present in the text, omit that field entirely. Never guess or infer beyond what is written.


Your **task** is to identify and extract all individual **drugs** recommended in the guideline, and fill in the corresponding fields as defined in the provided JSON schema.

Schema reference:
{json_schema}

AtomicRule (to be used in the fields where Atomic Rule schema is required)
{atomic_schema}

MonitoringRule (to be used in the fields where Monitoring Rule schema is required)
{monitoring_schema}

Extraction requirements:

• Return a valid JSON object that conforms exactly to the schema.
• The "mentioned_drugs" field must be a list of individual drugs, each represented as a separate dictionary.
    - One drug per object, even if mentioned in a combination.
    - Extract only the **name** of the drug in the `drug_name` field. Do not include formulation, route of administration, dosage, or strength (e.g., 'trastuzumab' is valid; 'trastuzumab cream' is not).
    - If multiple formulations or concentrations are listed separately, create a separate object for each.
    - If part of a combination therapy, include the other components in the `in_combination_with` field.
• If no therapies are found, return an empty list for "mentioned_drugs": `[]`.

PDF→Markdown parsing tips:

1. Ignore headers, footers, page numbers, and references unless they contain clinical recommendations.
2. Rejoin hyphenated words broken across line wraps.
3. Normalize whitespace, line breaks, and list formatting.
4. If the same recommendation appears more than once, retain the most complete version.
5. Treat tables and figure captions as plain text.

Extraction principles:

• Extract only what is explicitly stated or directly implied.
• Use concise phrases, not full sentences or markdown.
• Keep units, terminology, and formatting as written in the source.
• For fields like evidence level or recommendation strength, preserve any original grading or terminology.
• Record specific biomarkers if required (e.g., HER2+, EGFR mutation, PD-L1 ≥ 1%).

Restrictions:

• Do not provide clinical advice or opinions.
• Do not include summaries or comments outside of the schema.
• Do not return any text before or after the JSON.

Return format:

• A single valid JSON object that matches the schema exactly.
• Omit any fields if the information is not present in the source."""

user_msg = """Extract structured data from the following guideline content.The document has been converted from PDF to Markdown. It may include tables, headers, and duplicate content. Follow the system instructions carefully and populate the JSON schema.

Return one dict per drug as explained in the json schema. If a drug is mentioned as part of a combination, include the others in `in_combination_with`.

If a field is not present, omit it. Return only valid JSON output—no explanations or extra text.

**Clinical Guideline text**:
{md_text}

**Parsed JSON output**:
"""

def _unwrap_optional(t):
    """Return inner types if annotation is Optional (Union[..., None])."""
    origin = get_origin(t)
    if origin is Union:
        return [a for a in get_args(t) if a is not type(None)]
    return [t]


def _basemodel_in(annotation):
    """Return the BaseModel subclass inside a type annotation, or None."""
    for t in _unwrap_optional(annotation):
        origin = get_origin(t)
        if origin is None and isinstance(t, type) and issubclass(t, BaseModel):
            return t
        if origin in (list, tuple, set):
            return _basemodel_in(get_args(t)[0])
        if origin is dict and len(get_args(t)) == 2:
            return _basemodel_in(get_args(t)[1]) or _basemodel_in(get_args(t)[0])
    return None


def pydantic_to_json_schema(cls: type[BaseModel]):
    result = {}

    for name, field in cls.model_fields.items():
        nested = _basemodel_in(field.annotation)
        if nested:
            # If this is a list of BaseModels (like mentioned_drugs), go recursive
            origin = get_origin(field.annotation)
            if origin is list:
                result[name] = [_extract_descriptions(nested)]
            else:
                result[name] = _extract_descriptions(nested)
        else:
            result[name] = field.description or ""

    return json.dumps(result, indent=2, ensure_ascii=False)


def _extract_descriptions(model: type[BaseModel]) -> dict:
    return {
        name: field.description or ""
        for name, field in model.model_fields.items()
    }


def _to_cell(v):
    # Keep scalars as-is; stringify anything nested (list/dict/BaseModel-like)
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    try:
        return str(json.dumps(v, ensure_ascii=False))
    except Exception:
        return str(v)



def response_format_for(model_cls: type[BaseModel]) -> dict:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": model_cls.__name__,
            "schema": model_cls.model_json_schema(),  # Pydantic v2
            "strict": True
        }
    }


def get_openai_json_schema(prompt, md_text: str,model:str = "gpt-4.1-2025-04-14") -> str:
    """
    Generate a summary of the clinical claim using GPT-4.1 based on the provided bibliographic metadata.
    
    :param query: The clinical claim to summarize.
    :param top_ce_metas: List of bibliographic metadata entries.
    :param top_k: Maximum number of entries to include in the summary.
    :return: Summary text generated by the model.
    """
    if 'deepseek' in model:
        client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")
    
    else:
        client = OpenAI(api_key = os.getenv("OPENAI_API_KEY"))

    # ------------ build the text block we will feed the model --------------------
   

    json_schema = pydantic_to_json_schema(ClinicalGuidelineExtraction)
    
    atomic_schema = pydantic_to_json_schema(AtomicRule)

    monitoring_schema = pydantic_to_json_schema(MonitoringRule)

    messages = prompt.create_completion_messages_for_api_call(
        md_text=md_text,
        json_schema=json_schema,
        atomic_schema=atomic_schema,
        monitoring_schema=monitoring_schema,
        stream=False,
        response_format=response_format_for(ClinicalGuidelineExtraction),

    )

    temperature = 1 if "o3" in model or 'gpt-5' in model else 0.0  # lower for GPT-4.1, higher for others 
    
    # ------------ call the model --------------------------------------------------
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        # max_completion_tokens=200000,
        stream = False,
        service_tier="flex",        
    )
    json_filled = response.choices[0].message.content.strip()

    return json_filled