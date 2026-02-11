import os
from typing import Dict, List, Tuple


def build_pdf_path_mapping(guidelines_dir: str) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    mapping: Dict[str, str] = {}
    duplicates: Dict[str, List[str]] = {}

    for root, _, files in os.walk(guidelines_dir):
        for filename in files:
            if not filename.lower().endswith(".pdf"):
                continue
            path = os.path.join(root, filename)
            stem = os.path.splitext(filename)[0]
            key = stem.lower()
            if key in mapping:
                duplicates.setdefault(stem, [mapping[key]]).append(path)
                continue
            mapping[key] = path
    return mapping, duplicates


def resolve_pdf_path(pdf_name: str, mapping: Dict[str, str]) -> str:
    if not pdf_name:
        return ""
    return mapping.get(pdf_name.lower(), "")

