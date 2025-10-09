#!/usr/bin/env python3
"""
Highlight all occurrences of a given text in a PDF.

Set the variables in the script:
- input_pdf_path: path to the input PDF file
- output_pdf_path: path to save the highlighted PDF
- texts_to_highlight: list of strings to highlight
- case_sensitive: whether to match case sensitively
- whole_words: whether to match whole words only
"""

import re
import unicodedata
from html import unescape
from typing import List

import fitz  # PyMuPDF


def normalize_text_for_matching(text: str) -> str:
    """
    Normalize text similar to utils_pdf.py for better matching.
    """
    # HTML unescape
    clean_text = unescape(text)
    
    # Unicode compatibility normalization (expands ligatures)
    clean_text = unicodedata.normalize("NFKC", clean_text)
    
    # Common PDF text fixes
    fixes = {
        # Ligatures
        "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "ft", "ﬆ": "st",
        "/uniFB01": "fi", "/uniFB02": "fl",
        
        # Spaces and invisible chars
        "\u00A0": " ",   # non-breaking space
        "\u200B": "",    # zero-width space
        "\u200C": "",    # zero-width non-joiner
        "\u200D": "",    # zero-width joiner
        "\uFEFF": "",    # zero-width no-break space
        
        # Hyphens & dashes
        "\u00AD": "",    # soft hyphen
        "–": "-", "—": "-", "−": "-",
        
        # Quotes
        """: "\"", """: "\"", "„": "\"", "‟": "\"",
        "'": "'", "'": "'", "‚": "'", "‛": "'",
        
        # Misc
        "…": "...", "·": "-",
    }
    
    for k, v in fixes.items():
        clean_text = clean_text.replace(k, v)
    
    return clean_text.strip()


def create_flexible_pattern(text: str, fuzzy_level: int = 1) -> str:
    """
    Create a regex pattern for flexible matching.
    fuzzy_level:
    0 = exact match
    1 = ignore extra whitespace and soft hyphens
    2 = allow character substitutions for common PDF issues
    """
    normalized = normalize_text_for_matching(text)
    escaped = re.escape(normalized)
    
    if fuzzy_level == 0:
        return escaped
    
    # Level 1: Handle whitespace and hyphenation issues
    pattern = escaped.replace(r'\ ', r'\s+')  # Multiple whitespace
    pattern = pattern.replace(r'\-', r'[\-\u00AD]?')  # Optional hyphens/soft hyphens
    
    if fuzzy_level >= 2:
        # Level 2: Handle common character substitutions
        char_substitutions = {
            'fi': r'(?:fi|ﬁ)',
            'fl': r'(?:fl|ﬂ)',
            'ff': r'(?:ff|ﬀ)',
            "'": r"['\u2019\u2018]",
            '"': r'["\u201C\u201D]',
            '-': r'[\-\u2013\u2014\u00AD]',
        }
        
        for original, replacement in char_substitutions.items():
            pattern = pattern.replace(re.escape(original), replacement)
    
    return pattern


def highlight_text_in_pdf(
    input_pdf_path: str,
    output_pdf_path: str,
    texts_to_highlight: List[str],
    case_sensitive: bool = False,
    whole_words: bool = False,
    fuzzy_level: int = 1,
) -> int:
    """
    Highlights `texts_to_highlight` across the whole PDF with flexible matching.
    
    Args:
        fuzzy_level: 0=exact, 1=flexible whitespace/hyphens, 2=character substitutions
    
    Returns the number of highlight annotations created.
    """
    doc = fitz.open(input_pdf_path)
    total_annots = 0

    # Build base flags to improve matching across line breaks and ligatures
    flags = fitz.TEXT_DEHYPHENATE | fitz.TEXT_PRESERVE_LIGATURES
    if not case_sensitive:
        flags |= fitz.TEXT_IGNORECASE

    for page in doc:
        for raw_text in texts_to_highlight:
            if not raw_text:
                continue
            
            if fuzzy_level > 0:
                # For fuzzy matching, extract page text and use regex to find matches
                page_text = page.get_text(flags=flags)
                pattern = create_flexible_pattern(raw_text, fuzzy_level)
                
                if whole_words:
                    pattern = rf"\b{pattern}\b"
                
                # Find all matches using regex
                regex_flags = re.IGNORECASE if not case_sensitive else 0
                matches = list(re.finditer(pattern, page_text, regex_flags))
                
                # For each regex match, search for the actual matched text in the PDF
                for match in matches:
                    matched_text = match.group()
                    # Search for the exact matched text in the PDF
                    quads = page.search_for(matched_text, quads=True, flags=flags)
                    
                    if quads:
                        annot = page.add_highlight_annot(quads)
                        annot.set_colors(stroke=(1, 1, 0))  # yellow
                        annot.update()
                        total_annots += 1
            else:
                # Exact matching (original behavior)
                pattern = raw_text
                if whole_words:
                    # For exact matching with whole words, we need to extract text and check
                    page_text = page.get_text(flags=flags)
                    word_pattern = rf"\b{re.escape(raw_text)}\b"
                    regex_flags = re.IGNORECASE if not case_sensitive else 0
                    matches = list(re.finditer(word_pattern, page_text, regex_flags))
                    
                    for match in matches:
                        matched_text = match.group()
                        quads = page.search_for(matched_text, quads=True, flags=flags)
                        if quads:
                            annot = page.add_highlight_annot(quads)
                            annot.set_colors(stroke=(1, 1, 0))  # yellow
                            annot.update()
                            total_annots += 1
                else:
                    # Simple search without word boundaries
                    quads = page.search_for(pattern, quads=True, flags=flags)
                    if quads:
                        annot = page.add_highlight_annot(quads)
                        annot.set_colors(stroke=(1, 1, 0))  # yellow
                        annot.update()
                        total_annots += 1

    # Save out
    doc.save(output_pdf_path, deflate=True, garbage=4)
    doc.close()
    return total_annots





if __name__ == "__main__":
    
    test = """ecause the ASCO guideline a priori criteria to include
evidence in this guideline were not met for local therapy
and the original 2014 recommendations were developed
with formal exper"""
    # Set these variables to configure the highlighting
    input_pdf_path = "/home/panchojasen/Projects/Watson-Holmes-Lab/data/clinical_guidelines/ASCO/her2.pdf"  # Change this to your input PDF path
    output_pdf_path = "/home/panchojasen/Projects/Watson-Holmes-Lab/data/clinical_guidelines/ASCO/her2_highlighted.pdf"  # Change this to your output PDF path
    texts_to_highlight = ["RESULTS", test]  # Add texts to highlight
    case_sensitive = True  # Set to True for case-sensitive matching
    whole_words = False  # Set to True to match whole words only
    fuzzy_level = 1  # 0=exact, 1=flexible whitespace/hyphens, 2=character substitutions
    
    count = highlight_text_in_pdf(
        input_pdf_path=input_pdf_path,
        output_pdf_path=output_pdf_path,
        texts_to_highlight=texts_to_highlight,
        case_sensitive=case_sensitive,
        whole_words=whole_words,
        fuzzy_level=fuzzy_level,
    )
    print(f"Done. Created {count} highlight annotation(s).")
