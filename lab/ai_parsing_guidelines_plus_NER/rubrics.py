import os
import sys

from dotenv import load_dotenv

load_dotenv()

REPO_PATH = os.getenv("REPO_PATH", '')
sys.path.append(REPO_PATH)

from demo import test_answer
from utils import ClinicalGuidelineDrug

test_answer = {'guideline_source': 'NCCN', 'guideline_version': 'Version 1.2025', 'mentioned_drugs': [{'drug_name': 'lenvatinib', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': [], 'indication': 'radioactive iodine–refractory differentiated thyroid carcinoma (DTC) that is progressive and/or symptomatic', 'line_of_therapy': '1st-line (preferred)', 'action': 'RECOMMEND', 'strength_of_recommendation': 'Category 1'}, {'drug_name': 'sorafenib', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': [], 'indication': 'radioactive iodine–refractory differentiated thyroid carcinoma (DTC) that is progressive and/or symptomatic', 'line_of_therapy': '1st-line (other recommended)', 'action': 'RECOMMEND', 'strength_of_recommendation': 'Category 1'}, {'drug_name': 'cabozantinib', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': [], 'indication': 'radioactive iodine–refractory DTC with progression after lenvatinib and/or sorafenib', 'line_of_therapy': '2nd-line', 'action': 'RECOMMEND', 'strength_of_recommendation': 'Category 1 (papillary); Category 2A (follicular, oncocytic)', 'contraindication_rules': [{'feature': 'history of severe hemorrhage', 'comparator': 'present', 'value': None, 'action': 'CONTRAINDICATED', 'note': 'Cabozantinib is contraindicated in any patient with a history of severe hemorrhage.'}]}, {'drug_name': 'pembrolizumab', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': ['lenvatinib'], 'indication': 'RAI-refractory DTC with disease progression on lenvatinib', 'line_of_therapy': 'after progression on lenvatinib', 'action': 'CONSIDER'}, {'drug_name': 'axitinib', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': [], 'indication': 'progressive and/or symptomatic DTC when clinical trials or other systemic therapies are not available or appropriate', 'action': 'CONSIDER'}, {'drug_name': 'everolimus', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': [], 'indication': 'progressive and/or symptomatic DTC when clinical trials or other systemic therapies are not available or appropriate', 'action': 'CONSIDER'}, {'drug_name': 'pazopanib', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': [], 'indication': 'progressive and/or symptomatic DTC when clinical trials or other systemic therapies are not available or appropriate', 'action': 'CONSIDER'}, {'drug_name': 'sunitinib', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': [], 'indication': 'progressive and/or symptomatic DTC when clinical trials or other systemic therapies are not available or appropriate', 'action': 'CONSIDER'}, {'drug_name': 'vandetanib', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': [], 'indication': 'recurrent or persistent medullary thyroid carcinoma (MTC) that is symptomatic or progressive; locally advanced or metastatic MTC not eligible for surgery', 'action': 'RECOMMEND', 'strength_of_recommendation': 'Category 1'}, {'drug_name': 'cabozantinib', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': [], 'indication': 'recurrent or persistent medullary thyroid carcinoma (MTC)', 'action': 'RECOMMEND', 'strength_of_recommendation': 'Category 1', 'contraindication_rules': [{'feature': 'history of severe hemorrhage', 'comparator': 'present', 'value': None, 'action': 'CONTRAINDICATED', 'note': 'Cabozantinib is contraindicated in any patient with a history of severe hemorrhage.'}]}, {'drug_name': 'selpercatinib', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': [], 'indication': 'RET-mutant medullary thyroid carcinoma (MTC)', 'line_of_therapy': '1st-line (preferred)', 'action': 'RECOMMEND', 'strength_of_recommendation': 'Category 1'}, {'drug_name': 'pralsetinib', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': [], 'indication': 'RET-mutant medullary thyroid carcinoma (MTC)', 'action': 'CONSIDER', 'strength_of_recommendation': 'Category 2B'}, {'drug_name': 'selpercatinib', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': [], 'indication': 'RET gene fusion–positive thyroid carcinoma (including ATC or DTC requiring systemic therapy)', 'action': 'RECOMMEND'}, {'drug_name': 'pralsetinib', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': [], 'indication': 'RET gene fusion–positive thyroid carcinoma (including ATC or DTC requiring systemic therapy)', 'action': 'RECOMMEND'}, {'drug_name': 'entrectinib', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': [], 'indication': 'NTRK gene fusion–positive thyroid carcinoma', 'action': 'RECOMMEND'}, {'drug_name': 'larotrectinib', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': [], 'indication': 'NTRK gene fusion–positive thyroid carcinoma', 'action': 'RECOMMEND'}, {'drug_name': 'repotrectinib', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': [], 'indication': 'NTRK gene fusion–positive thyroid carcinoma', 'action': 'RECOMMEND'}, {'drug_name': 'dabrafenib', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': ['trametinib'], 'indication': 'BRAF V600E–mutated DTC that has progressed following prior treatment with no satisfactory alternative treatment options', 'action': 'CONSIDER'}, {'drug_name': 'trametinib', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': ['dabrafenib'], 'indication': 'BRAF V600E–mutated DTC that has progressed following prior treatment with no satisfactory alternative treatment options', 'action': 'CONSIDER'}, {'drug_name': 'dabrafenib', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': ['trametinib'], 'indication': 'BRAF V600E–mutated anaplastic thyroid carcinoma (ATC)', 'line_of_therapy': 'Preferred', 'action': 'RECOMMEND'}, {'drug_name': 'trametinib', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': ['dabrafenib'], 'indication': 'BRAF V600E–mutated anaplastic thyroid carcinoma (ATC)', 'line_of_therapy': 'Preferred', 'action': 'RECOMMEND'}, {'drug_name': 'vemurafenib', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': [], 'indication': 'BRAF-positive DTC', 'action': 'CONSIDER', 'strength_of_recommendation': 'Category 2B'}, {'drug_name': 'doxorubicin', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': [], 'indication': 'metastatic anaplastic thyroid carcinoma (ATC)', 'line_of_therapy': 'Other recommended regimen', 'action': 'RECOMMEND'}, {'drug_name': 'paclitaxel', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': [], 'indication': 'metastatic anaplastic thyroid carcinoma (ATC)', 'line_of_therapy': 'Other recommended regimen', 'dose_strength': '60 to 90', 'dose_strength_unit': 'mg/m²', 'dose_frequency': 'weekly', 'route': 'IV', 'action': 'RECOMMEND', 'administration_instructions': 'If weekly paclitaxel is administered, dose 60 to 90 mg/m² intravenously weekly.'}, {'drug_name': 'carboplatin', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': ['paclitaxel'], 'indication': 'metastatic anaplastic thyroid carcinoma (ATC)', 'line_of_therapy': 'Other recommended regimen (category 2B)', 'action': 'RECOMMEND', 'strength_of_recommendation': 'Category 2B'}, {'drug_name': 'docetaxel', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': ['doxorubicin'], 'indication': 'metastatic anaplastic thyroid carcinoma (ATC)', 'line_of_therapy': 'Other recommended regimen (category 2B)', 'action': 'RECOMMEND', 'strength_of_recommendation': 'Category 2B'}, {'drug_name': 'cisplatin', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': ['doxorubicin'], 'indication': 'metastatic anaplastic thyroid carcinoma (ATC)', 'line_of_therapy': 'Useful in certain circumstances', 'action': 'CONSIDER'}, {'drug_name': 'pemetrexed', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': ['carboplatin'], 'indication': 'advanced DTC with disease progression following prior treatment', 'line_of_therapy': 'Useful in certain circumstances (salvage)', 'action': 'CONSIDER'}, {'drug_name': 'pemetrexed', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': ['carboplatin'], 'indication': 'metastatic anaplastic thyroid carcinoma (ATC) with progression following prior treatment', 'line_of_therapy': 'Useful in certain circumstances (salvage)', 'action': 'CONSIDER'}, {'drug_name': 'nivolumab', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': [], 'indication': 'metastatic anaplastic thyroid carcinoma (ATC)', 'line_of_therapy': 'Useful in certain circumstances', 'action': 'CONSIDER'}, {'drug_name': 'pembrolizumab', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': [], 'indication': 'metastatic anaplastic thyroid carcinoma (ATC)', 'line_of_therapy': 'Useful in certain circumstances', 'action': 'CONSIDER'}, {'drug_name': 'pembrolizumab', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': ['lenvatinib'], 'indication': 'metastatic anaplastic thyroid carcinoma (ATC)', 'line_of_therapy': 'Useful in certain circumstances', 'action': 'CONSIDER'}, {'drug_name': 'dacarbazine', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': [], 'indication': 'medullary thyroid carcinoma (MTC) for symptomatic disease or progression (DTIC-based chemotherapy)', 'line_of_therapy': 'Other recommended regimen', 'action': 'RECOMMEND'}, {'drug_name': 'streptozocin', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': ['doxorubicin'], 'indication': 'medullary thyroid carcinoma (MTC) for symptomatic disease or progression (alternating regimen)', 'line_of_therapy': 'Other recommended regimen', 'action': 'RECOMMEND'}, {'drug_name': 'fluorouracil', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': ['dacarbazine'], 'indication': 'medullary thyroid carcinoma (MTC) for symptomatic disease or progression (alternating regimen)', 'line_of_therapy': 'Other recommended regimen', 'action': 'RECOMMEND'}, {'drug_name': 'doxorubicin', 'identified_by_NER': True, 'correctly_identified_by_NER': True, 'in_combination_with': ['streptozocin'], 'indication': 'medullary thyroid carcinoma (MTC) for symptomatic disease or progression (alternating regimen)', 'line_of_therapy': 'Other recommended regimen', 'action': 'RECOMMEND'}, {'drug_name': 'spartalizumab', 'identified_by_NER': False, 'correctly_identified_by_NER': None, 'in_combination_with': [], 'indication': 'anaplastic thyroid carcinoma (ATC)'}, {'drug_name': 'fosbretabulin', 'identified_by_NER': False, 'correctly_identified_by_NER': None, 'in_combination_with': [], 'indication': 'anaplastic thyroid carcinoma (ATC)'}, {'drug_name': 'placebo', 'identified_by_NER': True, 'correctly_identified_by_NER': False, 'in_combination_with': []}, {'drug_name': 'zantinib', 'identified_by_NER': True, 'correctly_identified_by_NER': False, 'in_combination_with': []}, {'drug_name': 'bozantinib', 'identified_by_NER': True, 'correctly_identified_by_NER': False, 'in_combination_with': []}, {'drug_name': 'trametinibe', 'identified_by_NER': True, 'correctly_identified_by_NER': False, 'in_combination_with': []}, {'drug_name': 'pembrolizumabg', 'identified_by_NER': True, 'correctly_identified_by_NER': False, 'in_combination_with': []}, {'drug_name': 'everolimus pazopanib', 'identified_by_NER': True, 'correctly_identified_by_NER': False, 'in_combination_with': []}, {'drug_name': 'withtrametinib', 'identified_by_NER': True, 'correctly_identified_by_NER': False, 'in_combination_with': []}, {'drug_name': 'larotrectinib6,d', 'identified_by_NER': True, 'correctly_identified_by_NER': False, 'in_combination_with': []}, {'drug_name': 'respondedtolarotrectinib', 'identified_by_NER': True, 'correctly_identified_by_NER': False, 'in_combination_with': []}, {'drug_name': 'chemotherapy', 'identified_by_NER': True, 'correctly_identified_by_NER': False, 'in_combination_with': []}, {'drug_name': 'chemotherapeutic drugs', 'identified_by_NER': True, 'correctly_identified_by_NER': False, 'in_combination_with': []}, {'drug_name': 'VEGF inhibitors', 'identified_by_NER': True, 'correctly_identified_by_NER': False, 'in_combination_with': []}, {'drug_name': 'anti–pd1 antibodies', 'identified_by_NER': True, 'correctly_identified_by_NER': False, 'in_combination_with': []}, {'drug_name': 'braf inhibitors', 'identified_by_NER': True, 'correctly_identified_by_NER': False, 'in_combination_with': []}, {'drug_name': 'trk inhibitors', 'identified_by_NER': True, 'correctly_identified_by_NER': False, 'in_combination_with': []}, {'drug_name': 'ret inhibitors', 'identified_by_NER': True, 'correctly_identified_by_NER': False, 'in_combination_with': []}, {'drug_name': 'tyrosine kinase inhibitors', 'identified_by_NER': True, 'correctly_identified_by_NER': False, 'in_combination_with': []}, {'drug_name': 'cytotoxic chemotherapy', 'identified_by_NER': True, 'correctly_identified_by_NER': False, 'in_combination_with': []}, {'drug_name': 'radioactive iodine', 'identified_by_NER': True, 'correctly_identified_by_NER': False, 'in_combination_with': []}, {'drug_name': 'radioiodine', 'identified_by_NER': True, 'correctly_identified_by_NER': False, 'in_combination_with': []}, {'drug_name': 'Radiation-Sensitizing Agents', 'identified_by_NER': True, 'correctly_identified_by_NER': False, 'in_combination_with': []}, {'drug_name': 'Taxoids', 'identified_by_NER': True, 'correctly_identified_by_NER': False, 'in_combination_with': []}]}
pdf_path = f"{REPO_PATH}/data/clinical_guidelines/Thyroid Carcinoma.pdf"
from docling.document_converter import DocumentConverter

converter = DocumentConverter()
result = converter.convert(pdf_path)
md_text = result.document.export_to_markdown()

import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple, Union, Literal, get_args, get_origin

from pydantic import BaseModel

# --------- text normalization / search ---------



def normalize_text(s: str) -> str:
    if s is None:
        return ""
    s = unicodedata.normalize("NFKC", s)
    # Replace all non-alphanumerical characters with a single space
    s = re.sub(r"[^a-zA-Z0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s

def is_in_text(val: str, ref_text: str) -> bool:
    """Check if a value is (approximately) in the reference text."""
    # Very basic: case-insensitive, ignore accents
    val_norm = normalize_text(val)
    ref_norm = normalize_text(ref_text)
    is_in_text = val_norm in ref_norm
    print(f"Checking if '{val_norm}' is in text: {is_in_text}")
    if not is_in_text:
        # Try checking if individual words are in text
        words = val_norm.split()
        if all(word in ref_norm for word in words):
            is_in_text = True
        print(f"Second Checking if '{val}' is in text: {is_in_text}")
    return is_in_text

def is_enum_valid(value, typ):
    if get_origin(typ) is Union:
        # Allow for Optional[EnumType] (i.e., Union[EnumType, NoneType])
        allowed = set()
        for t in get_args(typ):
            if t is type(None): continue
            if get_origin(t) is Literal:
                allowed |= set(get_args(t))
        if allowed:
            return value in allowed
    elif get_origin(typ) is Literal:
        return value in get_args(typ)
    return True  # Not a literal/enum type


def validate_model_fields(
    obj: BaseModel,
    ref_text: str,
    path: str = "",
) -> BaseModel:
    """
    Mutates the obj in-place: sets fields to None if hallucinated, resets invalid enums.
    Only applies hallucination check to fields where json_schema_extra.validation == 'Literal'.
    """
    for name, field in obj.__class__.model_fields.items():
        val = getattr(obj, name)
        typ = field.annotation

        if val is None:
            continue

        if get_origin(typ) is list:
            subtype = get_args(typ)[0]
            if issubclass(subtype, BaseModel) and isinstance(val, list):
                for i, subval in enumerate(val):
                    if isinstance(subval, BaseModel):
                        val[i] = validate_model_fields(subval, ref_text, path=f"{path}.{name}[{i}]")
                setattr(obj, name, val)
            elif subtype == str and isinstance(val, list):
                extra = getattr(field, "json_schema_extra", None) or {}
                validate_field = extra.get("validation") == "Literal"
                if validate_field:
                    val2 = [x for x in val if is_in_text(str(x), ref_text)]
                    setattr(obj, name, val2 if val2 else None)
            continue

        if isinstance(val, BaseModel):
            validate_model_fields(val, ref_text, path=f"{path}.{name}")
            continue

        if get_origin(typ) is Literal or (get_origin(typ) is Union and any(get_origin(t) is Literal for t in get_args(typ))):
            if not is_enum_valid(val, typ):
                setattr(obj, name, None)
                continue

        extra = getattr(field, "json_schema_extra", None) or {}
        literal_validate_field = extra.get("validation") == "Literal"
        if isinstance(val, str) and literal_validate_field:
            if not is_in_text(val, ref_text):
                setattr(obj, name, None)

    return obj

filtered_drugs = []
for drug_details in test_answer['mentioned_drugs']:
    drug_action = ClinicalGuidelineDrug(**drug_details)
 
    if drug_action.correctly_identified_by_NER is False:
        print(f"Skipping drug '{drug_action.drug_name}' as incorrectly identified by NER")
        continue
    #here go field by field, get the action described in ClinicalGuidelineDrug class
    drug_action = validate_model_fields(drug_action, md_text)
    
    if drug_action.drug_name is None:
        print(f"Skipping drug as drug_name is None after validation")
        continue
    
    filtered_drugs.append(drug_action)
