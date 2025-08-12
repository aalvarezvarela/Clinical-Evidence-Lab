from __future__ import annotations
from typing import get_origin, get_args, Union, Optional, List
from pydantic import BaseModel, Field
from openai import OpenAI
import json
import os

class ClinicalGuidelineDrug(BaseModel):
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
    in_combination_with: Optional[str] = Field(
        None,
        description=(
            "Other drug(s) this drug is explicitly recommended to be used with, as part of a combination therapy. "
            "List them in the same format as `drug_name`, using generic names only. "
            "Use ' + ' to separate multiple drugs. Example: 'pertuzumab + docetaxel'. "
            "Leave empty if no combination is mentioned."
        )
    )
    indication: Optional[str] = Field(
        None,
        description="The condition or disease for which this drug is recommended (e.g., 'HER2+ breast cancer')."
    )
    line_of_therapy: Optional[str] = Field(
        None,
        description="Treatment setting or line (e.g., '1st-line', 'salvage', 'adjuvant', 'maintenance') if stated."
    )
    dose_strength: Optional[str] = Field(
        None,
        description="Dose strength and unit (e.g., '500 mg', '50 mg/m²'). Exclude frequency or duration."
    )
    dose_frequency: Optional[str] = Field(
        None,
        description="Dosing frequency or schedule (e.g., 'BID', 'q3w', 'once weekly')."
    )
    total_dose: Optional[str] = Field(
        None,
        description="Total dose per cycle or body surface area (e.g., '1000 mg/m² over 3 days') if applicable."
    )
    route: Optional[str] = Field(
        None,
        description="Route of administration (e.g., 'IV', 'oral', 'subcutaneous')."
    )
    formulation: Optional[str] = Field(
        None,
        description="Dosage form (e.g., 'tablet', 'solution for injection', 'extended-release')."
    )
    duration: Optional[str] = Field(
        None,
        description="Planned duration of treatment (e.g., '6 cycles', 'until progression', '14 days')."
    )
    administration_instructions: Optional[str] = Field(
        None,
        description="Special instructions for administration (e.g., 'take with food', 'infuse over 60 minutes')."
    )
    action_intent: Optional[str] = Field(
        None,
        description="Nature of the recommendation (e.g., 'recommended', 'optional', 'not recommended')."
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
    renal_adjustment: Optional[str] = Field(
        None,
        description="Recommendations for dose adjustment in patients with renal impairment."
    )
    hepatic_adjustment: Optional[str] = Field(
        None,
        description="Recommendations for dose adjustment in patients with hepatic (liver) impairment."
    )
    contraindications: Optional[str] = Field(
        None,
        description="Major contraindications or situations where the drug should not be used."
    )
    comorbidity_conditions: Optional[str] = Field(
        None,
        description="Comorbidities requiring caution or avoidance (e.g., 'heart failure', 'G6PD deficiency')."
    )
    pregnancy_use: Optional[str] = Field(
        None,
        description="Guidance on use during pregnancy (e.g., 'contraindicated in pregnancy')."
    )
    lactation_use: Optional[str] = Field(
        None,
        description="Guidance on use during breastfeeding (e.g., 'not recommended during lactation')."
    )
    age_restrictions: Optional[str] = Field(
        None,
        description="Age-related restrictions or considerations (e.g., 'approved only for adults')."
    )
    race_ethnicity_considerations: Optional[str] = Field(
        None,
        description="Specific guidance based on race or ethnicity (e.g., genetic testing in East Asian populations)."
    )
    pharmacogenomics: Optional[str] = Field(
        None,
        description="Pharmacogenomic requirements (e.g., 'test for HLA-B*5701', 'CYP2D6 metabolizer status')."
    )
    qt_prolongation_risk: Optional[str] = Field(
        None,
        description="QT prolongation risk and monitoring requirements if stated."
    )
    monitoring_parameters: Optional[str] = Field(
        None,
        description="Required monitoring during treatment (e.g., 'LFTs every cycle', 'baseline ECG')."
    )
    vaccination_considerations: Optional[str] = Field(
        None,
        description="Vaccine guidance (e.g., 'avoid live vaccines during therapy')."
    )
    drug_interactions: Optional[str] = Field(
        None,
        description="Relevant drug-drug interactions to consider or avoid."
    )
    food_interactions: Optional[str] = Field(
        None,
        description="Relevant drug-food interactions (e.g., 'avoid grapefruit juice')."
    )
    immunosuppression_risk: Optional[str] = Field(
        None,
        description="Mention of immunosuppression risk or infection prophylaxis (e.g., 'consider PJP prophylaxis')."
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


class ClinicalGuidelineExtraction(BaseModel):
    guideline_source: Optional[str] = Field(
        None,
        description="Name of the organization that issued the guideline (e.g., 'NCCN', 'ESMO', 'ASCO')."
    )
    guideline_version: Optional[str] = Field(
        None,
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


def pydantic_to_json_schema(cls: type[BaseModel]) -> dict:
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


    messages = prompt.create_completion_messages_for_api_call(
        md_text=md_text,
        json_schema=json_schema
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