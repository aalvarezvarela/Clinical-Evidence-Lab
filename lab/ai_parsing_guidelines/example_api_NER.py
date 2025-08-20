import requests
from docling.document_converter import DocumentConverter

API_URL = "http://localhost:8000/extract"

pdf_path = "/home/panchojasen/Projects/Watson-Holmes-Lab/data/clinical_guidelines/Thyroid Carcinoma.pdf"
converter = DocumentConverter()
result = converter.convert(pdf_path)
md_text = result.document.export_to_markdown()
# files = {"file": (pdf_path, f, "application/pdf")}
params = {
    "text": md_text,
    "model_name": "en_core_med7_trf",
    "prefer_gpu": "true",  # or "false"
    "max_chunk_chars": 20000,
    "max_ner_chars_per_chunk": 30000,
}

response = requests.post(API_URL, params=params, timeout=600)
response.raise_for_status()
result = response.json()

print(result)
# result will be like:
# {"drugs": ["tamoxifen", "letrozole"], "doses": ["10 mg", "2.5 mg"]}
