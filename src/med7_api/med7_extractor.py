import io
import re
from pathlib import Path
from typing import Dict, List, Union, Optional
from drug_named_entity_recognition import find_drugs


import fitz  # PyMuPDF
import spacy
import gc

# Command: uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1

def _open_pdf(pdf_obj_or_path: Union[str, Path, bytes, io.IOBase, fitz.Document]) -> fitz.Document:
    """
    Open a PDF from various input types. If a fitz.Document is passed, return it unchanged.
    The caller is responsible for closing only if we opened it here (handled by _opened_here flag).
    """
    if isinstance(pdf_obj_or_path, fitz.Document):
        pdf_obj_or_path._opened_here = False  # type: ignore[attr-defined]
        return pdf_obj_or_path

    if isinstance(pdf_obj_or_path, (str, Path)):
        doc = fitz.open(str(pdf_obj_or_path))
        doc._opened_here = True  # type: ignore[attr-defined]
        return doc

    if isinstance(pdf_obj_or_path, bytes):
        doc = fitz.open(stream=pdf_obj_or_path, filetype="pdf")
        doc._opened_here = True  # type: ignore[attr-defined]
        return doc

    if isinstance(pdf_obj_or_path, io.IOBase):
        data = pdf_obj_or_path.read()
        if isinstance(data, str):
            data = data.encode("utf-8")
        doc = fitz.open(stream=data, filetype="pdf")
        doc._opened_here = True  # type: ignore[attr-defined]
        return doc

    raise TypeError("pdf_obj_or_path must be a path, bytes, file-like object, or fitz.Document.")


def _extract_text_from_pdf_by_blocks(doc: fitz.Document) -> str:
    """Extract text page-by-page, block-ordered (top-to-bottom, left-to-right), preserving paragraph breaks."""
    all_text: List[str] = []
    for page in doc:
        blocks = page.get_text("blocks")
        page_paragraphs: List[str] = []
        for b in sorted(blocks, key=lambda bb: (bb[1], bb[0])):  # (y, x)
            text = (b[4] or "").strip()
            if text:
                page_paragraphs.append(text.replace("\n", " "))
        if page_paragraphs:
            all_text.append("\n\n".join(page_paragraphs))
    return "\n\n".join(all_text)


def _chunk_paragraphs_by_char_limit(text: str, max_characters: int = 20000) -> List[str]:
    """Group paragraphs so each chunk stays under max_characters, preserving paragraph boundaries with double newlines."""
    paragraphs = [p.strip() for p in text.split("\n")]
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for p in paragraphs:
        if not p:
            continue
        plen = len(p) + 2  # account for '\n\n' joiner
        if current and current_len + plen > max_characters:
            chunks.append("\n\n".join(current))
            current, current_len = [p], plen
        else:
            current.append(p)
            current_len += plen

    if current:
        chunks.append("\n\n".join(current))
    
    return chunks


def _run_med7_ner(nlp, text: str, max_chars: int = 30000) -> Dict[str, List[str]]:
    """
    Run med7 NER over (optionally truncated) text and return deduped drugs and strengths.
    """
    if len(text) > max_chars:
        text = text[:max_chars]

    doc = nlp(text)

    drugs: List[str] = []
    strengths: List[str] = []
    seen_drugs = set()
    seen_strengths = set()

    for ent in doc.ents:
        if ent.label_ == "DRUG":
            norm = ent.text.lower().replace("-", "").strip()
            if norm and norm not in seen_drugs:
                drugs.append(norm)
                seen_drugs.add(norm)
        elif ent.label_ == "STRENGTH":
            norm = " ".join(ent.text.split())  # collapse whitespace
            if norm and norm not in seen_strengths:
                strengths.append(norm)
                seen_strengths.add(norm)

    return {"drugs": drugs, "strengths": strengths}


def _clean_drugs(drug_list: List[str]) -> List[str]:
    """
    Remove near-duplicates where drug names differ only by non-letters.
    Keep first occurrence of each alpha-only key to preserve order.
    """
    cleaned: List[str] = []
    seen_keys = set()
    for d in drug_list:
        key = re.sub(r"[^a-z]", "", d.lower())
        key = key.strip()
        if not key:
            continue
        if key not in seen_keys:
            cleaned.append(d)
            seen_keys.add(key)
    return cleaned


def extract_drugs_and_doses_from_pdf(
    text: str,
    *,
    model_name: str = "en_core_med7_trf",
    prefer_gpu: bool = True,
    max_chunk_chars: int = 20000,
    max_ner_chars_per_chunk: int = 30000,
) -> Dict[str, List[str]]:
    """
    Open the PDF if needed, extract text, chunk it, run med7 NER, clean results, and return JSON-ready dict.

    Returns:
        {
          "drugs": [list of cleaned drug names],
          "doses": [list of unique strengths as extracted]
        }
    """
    if prefer_gpu:
        spacy.prefer_gpu()

    try:
        nlp = spacy.load(model_name)
    except Exception as e:
        raise RuntimeError(
            f"Could not load spaCy model '{model_name}'. Make sure it is installed. Original error: {e}"
        )


    results_basic_NER = find_drugs(text.split(" "), is_ignore_case=True)
    parsed_results= [result[0] for result in results_basic_NER]

    name_drugs_fast_data_science = [result['name'] for result in parsed_results if 'name' in result]
    name_drugs_fast_data_science= list(set(name_drugs_fast_data_science))

    chunks = _chunk_paragraphs_by_char_limit(text, max_characters=max_chunk_chars)

    all_drugs: List[str] = []
    all_strengths: List[str] = []
    seen_drugs = set()
    seen_strengths = set()

    for ch in chunks:
        res = _run_med7_ner(nlp, ch, max_chars=max_ner_chars_per_chunk)
        for d in res["drugs"]:
            if d not in seen_drugs:
                all_drugs.append(d)
                seen_drugs.add(d)
        for s in res["strengths"]:
            if s not in seen_strengths:
                all_strengths.append(s)
                seen_strengths.add(s)
    del nlp
    gc.collect()
    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    
    drugs_med7 =  _clean_drugs(all_drugs)
    for drugs_fast in name_drugs_fast_data_science:
        if drugs_fast not in drugs_med7:
            drugs_med7.append(drugs_fast)
    #convert parsed_results into a dict with the name as the key
    parsed_results_dict = {result['name']: result for result in parsed_results if 'name' in result}
    gc.collect()
    return {"drugs": _clean_drugs(drugs_med7), "doses": all_strengths, 'info': parsed_results_dict}


# # Example usage:
# pdf_path= "/home/panchojasen/Projects/Watson-Holmes-Lab/data/clinical_guidelines/Thyroid Carcinoma.pdf"
# result = extract_drugs_and_doses_from_pdf(pdf_path)
# print(result)

