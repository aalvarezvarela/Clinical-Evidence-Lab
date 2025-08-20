import requests
from docling.document_converter import DocumentConverter

API_URL = "http://localhost:8000/extract"

pdf_path = "/home/panchojasen/Projects/Watson-Holmes-Lab/data/clinical_guidelines/Thyroid Carcinoma.pdf"
converter = DocumentConverter()
result = converter.convert(pdf_path)
md_text = result.document.export_to_markdown()
# files = {"file": (pdf_path, f, "application/pdf")}
payload = {"text": md_text}

query = {
    "model_name": "en_core_med7_trf",
    "prefer_gpu": "true",  # or "false"
    "max_chunk_chars": 20000,
    "max_ner_chars_per_chunk": 30000,
}

response = requests.post(API_URL, json=payload, params=query, timeout=600)
response.raise_for_status()
result = response.json()

print(result)
# result will be like:
# {"drugs": ["tamoxifen", "letrozole"], "doses": ["10 mg", "2.5 mg"]}

import fitz
from typing import Dict, List
def extract_text_from_pdf_by_blocks(doc: fitz.Document) -> str:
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


#open doc
doc = fitz.open(pdf_path)
text = extract_text_from_pdf_by_blocks(doc)
payload2 = {"text": text}

response = requests.post(API_URL, json=payload2, params=query, timeout=600)
response.raise_for_status()
result2 = response.json()

print(result2)

