import gc
import re
import unicodedata
from html import unescape
from typing import Dict

import fitz  # PyMuPDF
import torch
from docling.document_converter import DocumentConverter
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from tqdm import tqdm
from lab.guideline_embeddings.utils.utils_preprocessing import (
    expand_abbreviations_excluding_parens,
    normalize_text_for_abbreviations,
)

_UNI_HEX_RE = re.compile(r"/?uni([0-9A-Fa-f]{4,6})(?![0-9A-Fa-f])", re.IGNORECASE)

_GLYPH_MAP = {
    "/ff": "ff",
    "/fi": "fi",
    "/fl": "fl",
    "/ffi": "ffi",
    "/ffl": "ffl",
}


def _decode_uni_hex(m: re.Match) -> str:
    try:
        return chr(int(m.group(1), 16))
    except Exception:
        return m.group(0)  # leave as-is if weird

def normalize_pdf_text(text: str, remove_images_tag:bool = True) -> str:
    clean_text = unescape(text)
    clean_text = re.sub(
        r"(?<=[A-Za-z])\s+(/?uni[0-9A-Fa-f]{4,6})\s+(?=[A-Za-z])",
        r"\1",
        clean_text,
    )
    # 1) Decode /uniXXXX or uniXXXX → actual Unicode char
    clean_text = _UNI_HEX_RE.sub(_decode_uni_hex, clean_text)

    # # 2) Replace common glyph-name tokens like /fi, /fl, etc.
    for k, v in _GLYPH_MAP.items():
        clean_text = clean_text.replace(k, v)

    # 3) Unicode compatibility normalization expands ligatures (ﬁ → fi, ﬄ → ffl)
    clean_text = unicodedata.normalize("NFKC", clean_text)

    # 4) Remove soft hyphen and join hyphenated line-breaks
    fixes = {
        # --- Ligatures ---
        "/uniFB01": "fi",
        "/uniFB02": "fl",
        "ﬁ": "fi",       # U+FB01
        "ﬂ": "fl",       # U+FB02
        "ﬃ": "ffi",      # U+FB03
        "ﬄ": "ffl",      # U+FB04
        "ﬅ": "ft",       # U+FB05
        "ﬆ": "st",       # U+FB06

        # --- HTML entities (sometimes appear if text extracted via XML/HTML layer) ---
        "&gt;": ">",
        "&lt;": "<",
        "&amp;": "&",
        "&quot;": "\"",
        "&apos;": "'",
        "&nbsp;": " ",   # non-breaking space in HTML

        # --- Spaces and invisible chars ---
        "\u00A0": " ",   # non-breaking space
        "\u200B": "",    # zero-width space
        "\u200C": "",    # zero-width non-joiner
        "\u200D": "",    # zero-width joiner
        "\uFEFF": "",    # zero-width no-break space (BOM)

        "\ue19a": "i",    #miscoded i

        # --- Hyphens & dashes ---
        "\u00AD": "",    # soft hyphen
        "–": "-",        # en dash
        "—": "-",        # em dash
        "−": "-",        # minus sign (different from ASCII -)

        # --- Quotes ---
        "“": "\"",
        "”": "\"",
        "„": "\"",
        "‟": "\"",
        "‘": "'",
        "’": "'",
        "‚": "'",
        "‛": "'",

        # --- Misc punctuation often mis-encoded ---
        "…": "...",
        "·": "-",   # sometimes used as bullet
    }
    for k, v in fixes.items():
        clean_text = clean_text.replace(k, v)
   
    if remove_images_tag:
        clean_text = clean_text.replace("\n<!-- image -->\n", "")
    return clean_text.strip()



def pdf_to_markdown(pdf_path, page_range=None, normalize=False):
    converter = DocumentConverter()
       
    if page_range is None:
        result = converter.convert(pdf_path)
    else:
        result = converter.convert(pdf_path, page_range=page_range)
    doc = result.document
    md_text = doc.export_to_markdown()
    if normalize:
        md_text = normalize_pdf_text(md_text)
    del converter, result
    gc.collect()
    gc.collect()
    torch.cuda.empty_cache()
    
    return doc, md_text

def get_num_pages(pdf_path: str) -> int:
    doc = fitz.open(pdf_path)
    return doc.page_count

def pdf_to_markdown_per_page(pdf_path, normalize=False):
    text_per_page = {}
    docs = {}
    converter = DocumentConverter()

    n_total_pages = get_num_pages(pdf_path)
    for npage in tqdm(range(n_total_pages), desc="Processing PDF pages", unit="page"):
        result = converter.convert(pdf_path, page_range=(npage+1, npage+1))
        page_doc = result.document
        md_text = page_doc.export_to_markdown()
        if normalize:
            md_text = normalize_pdf_text(md_text)
        text_per_page[npage] = md_text
        docs[npage] = page_doc
        # del result
        # gc.collect()
        # torch.cuda.empty_cache()
    try:
        del result
    except:
        pass
    del converter
    gc.collect()
    torch.cuda.empty_cache()
    
    return docs, text_per_page



class PreprocessingHybridChunker(HybridChunker):
    """Runs your custom text preprocessing on the chunk's contextualized text."""
    def __init__(self, *, abbr_map: Dict[str, dict], **kwargs):
        super().__init__(**kwargs)
        self._abbr_map = abbr_map

    def contextualize(self, chunk):
        # 1) Ask HybridChunker to produce the context-enriched string
        base = super().contextualize(chunk)
        clean = normalize_pdf_text(base)
        clean = normalize_text_for_abbreviations(clean)
        # 3) Apply your preprocessing on that string
        #    (expand abbreviations but keep matches inside (…) untouched)
        expanded = expand_abbreviations_excluding_parens(clean, self._abbr_map)

        return expanded



