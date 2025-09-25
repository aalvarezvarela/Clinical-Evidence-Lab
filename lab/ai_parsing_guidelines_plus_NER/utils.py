from __future__ import annotations

import ast
import io
import json
import os
from typing import Dict, List, Literal, Optional, Tuple, Union, get_args, get_origin

import fitz  # PyMuPDF
import requests
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field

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
    action: Optional[ActionEnum] = Field(..., description=f"Action to take when the condition holds. Possible values are {list(ActionEnum)}")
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
        ),
        json_schema_extra={"validation": "Literal"}

    )
    
    identified_by_NER: bool = Field(..., description="Indicates if the drug was part of the provided NER input")
    correctly_identified_by_NER: Optional[bool] = Field(True, description="Indicates if the drug was correctly identified by NER, or the name was too broad")

    in_combination_with: Optional[List[str]] = Field(
        default=[],
        description=(
            "Partners in combination therapy as a list of generic names only. format it as a python list."
            "Example: ['pertuzumab', 'docetaxel']."
        ),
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
        description="Dose strength without units (e.g., '500', '50').",
        json_schema_extra={"validation": "Literal"}
    )
    dose_strength_unit: Optional[str] = Field(
        None, description="Unit of the dose strength (e.g., 'mg', 'mg/m²').",
        json_schema_extra={"validation": "Literal"}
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
    action: Optional[ActionEnum] = Field(
        None, description="Normalized action enum for this rule."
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



class ClinicalGuidelineExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    guideline_source: str = Field(
        '',
        description="Name of the organization that issued the guideline (e.g., 'NCCN', 'ESMO', 'ASCO')."
    )
    guideline_version: str = Field(
        '',
        description="Date, version, or year of the guideline if provided (e.g., 'v2.2024', 'March 2023')."
    )
    mentioned_drugs: List[ClinicalGuidelineDrug] = Field(
        ...,
        description="List of all drugs recommended in the guideline, each as a separate entry (even if part of the same combination)."
    )


system_msg = """You are an information-extraction model designed to extract structured clinical guidance from a single guideline document. 
The guideline has been converted from PDF to Markdown. Work strictly with the provided text and NER outputs—do not rely on external knowledge. 
If a piece of information is not clearly present in the text, omit that field entirely. Never guess or infer beyond what is written.

Your **task** is to merge the NER-identified drug list with the drugs explicitly mentioned in the guideline and populate the provided JSON schema.

Schema reference:
{json_schema}

AtomicRule (to be used in the fields where Atomic Rule schema is required):
{atomic_schema}

MonitoringRule (to be used in the fields where Monitoring Rule schema is required):
{monitoring_schema}

Extraction requirements:

• Return a valid JSON object that conforms exactly to the schema.  
• The output must include all drugs either from:
    1. The NER-detected list of drugs/dosages, OR
    2. The guideline text itself.

For each drug object:
    - Populate `drug_name` with only the drug name (e.g., "trastuzumab"). Do not include formulation, route, dosage, or strength.  
    - If the same drug appears multiple times with different formulations or concentrations, create a separate object for each.  
    - If part of a combination therapy, record the co-administered drugs in `in_combination_with`.  
    - If a drug is mentioned only in the guideline (not in the NER list), set `"identified_by_NER": false`.  
    - If a drug comes from the NER list but is too generic (e.g., "placebo", "chemotherapy", "immunotherapy"), set `"correctly_identified_by_NER": false`.  
    - Otherwise, set `"correctly_identified_by_NER": true`.  

Additional guidance:
• If no drugs are found, return `"mentioned_drugs": []`.  
• Do not output any explanations or text outside the JSON.  
• Always normalize text by removing headers, footers, page numbers, and hyphenation artifacts from the PDF→Markdown conversion.  

Restrictions:
• Do not provide clinical advice or interpretations.  
• Do not include summaries, comments, or free text outside of the schema.  

Return format:
• A single valid JSON object that matches the schema exactly.  
• Omit fields if information is not present in the source.
"""

user_msg = """Extract structured drug information from the following guideline content. 
Use both the NER-provided drug/dosage list and the guideline text. Follow the system instructions carefully.

- Return one dict per drug as explained in the JSON schema.  
- If a drug is identified by NER but is vague or generic, mark `"correctly_identified_by_NER": false`.  
- If a drug appears in the guideline but not in the NER list, include it and mark `"identified_by_NER": false`.  
- If a drug appears in both, mark `"correctly_identified_by_NER": true`.  

Return only valid JSON output—no explanations or extra text.

**NER-identified drugs and dosages**:
{ner_drugs}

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


def extract_json_from_string(s: str):
    """
    Extracts the first and last curly braces from a string and attempts to load the JSON object.
    Returns the loaded object or None if not possible.
    """
    start = s.find('{')
    end = s.rfind('}')
    if start != -1 and end != -1 and end > start:
        json_str = s[start:end+1]
        try:
            return json.loads(json_str)
        except Exception:
            print(f"Failed to parse JSON: {json_str}")
            print(f'This was original answer: {s}')
            try:
                return ast.literal_eval(json_str)
                
            except Exception:
                print(f"Failed to parse JSON with ast.literal_eval: {json_str}")
            return {"error": "Failed to parse JSON"}
    return {"error": "Failed to parse JSON"}


def get_openai_json_schema(prompt, md_text: str, ner_drugs, model:str = "gpt-4.1-2025-04-14", request_timeout: int = 900, max_retries: int = 1):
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
        client = OpenAI(api_key = os.getenv("OPENAI_API_KEY"), timeout=request_timeout,  max_retries=max_retries,
    )

    # ------------ build the text block we will feed the model --------------------
   
    print('LLM response test')

    json_schema = pydantic_to_json_schema(ClinicalGuidelineExtraction)
    
    atomic_schema = pydantic_to_json_schema(AtomicRule)

    monitoring_schema = pydantic_to_json_schema(MonitoringRule)

    messages = prompt.create_completion_messages_for_api_call(
        md_text=md_text,
        json_schema=json_schema,
        atomic_schema=atomic_schema,
        monitoring_schema=monitoring_schema,
        ner_drugs=ner_drugs,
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
        # service_tier="flex",        
    )
    json_filled = response.choices[0].message.content.strip()
    print('LLM response received, now parsing JSON...')
    try:
        json_answer = json.loads(json_filled)
    except json.JSONDecodeError:
        json_answer = extract_json_from_string(json_filled)
    print('parsed_response done')
    return json_answer



def extract_text_from_pdf_by_blocks(doc: fitz.Document, page_range: Tuple[int, int]) -> str:
    """
    Extract text page-by-page, block-ordered (top-to-bottom, left-to-right),
    preserving paragraph breaks. Accepts 1-based inclusive page_range.
    """
    all_text: List[str] = []

    # Convert to 0-based [start-1:end) for PyMuPDF
    start, end = page_range
    for page in doc[start-1:end]:
        blocks = page.get_text("blocks")
        page_paragraphs: List[str] = []
        for b in sorted(blocks, key=lambda bb: (bb[1], bb[0])):  # sort by (y, x)
            text = (b[4] or "").strip()
            if text:
                page_paragraphs.append(text.replace("\n", " "))
        if page_paragraphs:
            all_text.append("\n\n".join(page_paragraphs))

    return "\n\n".join(all_text)


def format_ner_drugs(ner_output: dict) -> str:
    """
    Pretty-format the NER output for use in LLM prompts.
    Produces a readable bullet-point list of drugs and doses.
    """
    drugs = ner_output.get("drugs", [])
    doses = ner_output.get("doses", [])

    formatted = ["NER-identified drugs:", ""]
    for drug in drugs:
        formatted.append(f"- {drug}")

    formatted.append("\nNER-identified doses:\n")
    for dose in doses:
        formatted.append(f"- {dose}")

    return "\n".join(formatted)

PdfInput = Union[str, bytes, io.IOBase]

def call_med7_api_for_pdf(
    pdf: PdfInput,
    *,
    api_url: str = "http://localhost:8000/extract",
    model_name: str = "en_core_med7_trf",
    prefer_gpu: bool = True,
    max_chunk_chars: int = 20000,
    max_ner_chars_per_chunk: int = 30000,
    timeout: int = 600,
    page_range: tuple[int, int] = (1, 10)
) -> Dict[str, List[str]]:
    """
    Extract text from a PDF and send it to a med7 API that accepts only JSON {"text": "..."}.

    Args:
        pdf: Path to a PDF, raw PDF bytes, or a file-like object opened in binary mode.
        api_url: FastAPI endpoint that expects a JSON payload with "text".
        model_name, prefer_gpu, max_chunk_chars, max_ner_chars_per_chunk: forwarded as query params.
        timeout: request timeout in seconds.

    Returns:
        {"drugs": [...], "doses": [...]}
    """
    # Open PDF from different input types
    if isinstance(pdf, str):
        doc = fitz.open(pdf)
        should_close = True
    elif isinstance(pdf, bytes):
        doc = fitz.open(stream=pdf, filetype="pdf")
        should_close = True
    elif hasattr(pdf, "read"):
        # file-like object
        data = pdf.read()
        if isinstance(data, str):
            data = data.encode("utf-8")
        doc = fitz.open(stream=data, filetype="pdf")
        should_close = True
    else:
        raise TypeError("pdf must be a file path, bytes, or a binary file-like object")

    try:
        text = extract_text_from_pdf_by_blocks(doc, page_range)
    finally:
        if should_close:
            doc.close()

    params = {
        "model_name": model_name,
        "prefer_gpu": str(prefer_gpu).lower(),
        "max_chunk_chars": max_chunk_chars,
        "max_ner_chars_per_chunk": max_ner_chars_per_chunk,
    }
    payload = {"text": text}

    resp = requests.post(api_url, json=payload, params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.json()
