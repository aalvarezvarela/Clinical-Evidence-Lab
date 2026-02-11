import re
import unicodedata
from dataclasses import dataclass
from html import unescape
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import fitz  # PyMuPDF
from rapidfuzz import fuzz


def _normalize_text_for_matching(text: str) -> str:
    clean_text = unescape(text or "")
    clean_text = unicodedata.normalize("NFKC", clean_text)
    fixes = {
        "\u00A0": " ",
        "\u200B": "",
        "\u200C": "",
        "\u200D": "",
        "\uFEFF": "",
        "\u00AD": "",
        "–": "-",
        "—": "-",
        "−": "-",
        "…": "...",
    }
    for src, dst in fixes.items():
        clean_text = clean_text.replace(src, dst)
    return clean_text.strip()


def _create_flexible_pattern(text: str, fuzzy_level: int = 2) -> str:
    pattern = re.escape(_normalize_text_for_matching(text))
    if fuzzy_level == 0:
        return pattern

    pattern = pattern.replace(r"\ ", r"\s+")
    pattern = pattern.replace(r"\-", r"(?:\-|\u00AD)?")

    if fuzzy_level >= 2:
        pattern = pattern.replace(re.escape("fi"), r"(?:fi|ﬁ)")
        pattern = pattern.replace(re.escape("fl"), r"(?:fl|ﬂ)")
        pattern = pattern.replace(re.escape("ff"), r"(?:ff|ﬀ)")
        pattern = pattern.replace(re.escape("'"), r"(?:'|\u2019|\u2018)")
        pattern = pattern.replace(re.escape('"'), r'(?:"|\u201C|\u201D)')

    return pattern


def _is_word_boundary_safe(text: str, full_text: str, start_pos: int) -> bool:
    end_pos = start_pos + len(text)
    if start_pos > 0 and full_text[start_pos - 1].isalpha():
        return False
    if end_pos < len(full_text) and full_text[end_pos].isalpha():
        return False
    return True


@dataclass
class FuzzyHit:
    start: int
    end: int
    matched_text: str
    score: float


def _find_best_fuzzy_match(
    full_text: str,
    query: str,
    threshold: float = 85.0,
    case_insensitive: bool = True,
) -> Optional[FuzzyHit]:
    if not full_text or not query:
        return None

    txt = full_text.lower() if case_insensitive else full_text
    q = query.lower() if case_insensitive else query
    align = fuzz.partial_ratio_alignment(q, txt, score_cutoff=threshold)
    if align is None:
        return None
    return FuzzyHit(
        start=align.dest_start,
        end=align.dest_end,
        matched_text=full_text[align.dest_start : align.dest_end],
        score=align.score,
    )


def _parse_diagram_coordinates(coords: Any) -> Optional[Tuple[float, float, float, float]]:
    if coords is None:
        return None
    try:
        if isinstance(coords, str):
            vals = [float(x.strip()) for x in coords.strip("()").split(",")]
        elif isinstance(coords, (list, tuple)):
            vals = [float(x) for x in coords]
        else:
            return None
        if len(vals) < 4:
            return None
        return vals[0], vals[1], vals[2], vals[3]
    except (ValueError, TypeError):
        return None


def highlight_text_in_pdf_to_bytes(
    input_pdf_path: str,
    passages_to_highlight: List[Dict[str, Any]],
    case_sensitive: bool = False,
    whole_words: bool = False,
    fuzzy_fallback: bool = True,
    fuzzy_threshold: float = 0.8,
    character_limit: int = 3,
) -> Tuple[bytes, int]:
    doc = fitz.open(input_pdf_path)
    total_annots = 0

    flags = fitz.TEXT_DEHYPHENATE | fitz.TEXT_PRESERVE_LIGATURES
    if not case_sensitive:
        flags |= fitz.TEXT_IGNORECASE

    texts_found = set()

    for passage in passages_to_highlight:
        if passage.get("category") != "diagram":
            continue
        page_number = passage.get("page_number")
        coords = _parse_diagram_coordinates(passage.get("diagram_coordinates"))
        if page_number is None or coords is None or not (0 <= int(page_number) < len(doc)):
            continue
        rect = fitz.Rect(*coords)
        annot = doc[int(page_number)].add_rect_annot(rect)
        annot.set_colors(stroke=(1, 0, 0))
        annot.set_border(width=2)
        annot.update()
        total_annots += 1
        if passage.get("text"):
            texts_found.add(str(passage["text"]))

    regex_flags = re.IGNORECASE if not case_sensitive else 0
    for passage in passages_to_highlight:
        if passage.get("category") == "diagram":
            continue
        raw_text = str(passage.get("text", ""))
        page_number = passage.get("page_number")
        if not raw_text or raw_text in texts_found or len(raw_text.strip()) < character_limit:
            continue

        pattern = _create_flexible_pattern(raw_text, fuzzy_level=2)
        if whole_words:
            pattern = rf"\b{pattern}\b"

        for i, page in enumerate(doc):
            if page_number is not None and int(page_number) != i:
                continue
            page_text = page.get_text(flags=flags)
            for match in re.finditer(pattern, page_text, regex_flags):
                matched_text = match.group()
                if len(raw_text.split()) == 1 and not _is_word_boundary_safe(matched_text, page_text, match.start()):
                    continue
                quads = page.search_for(matched_text, quads=True, flags=flags)
                if not quads:
                    continue
                annot = page.add_highlight_annot(quads)
                annot.set_colors(stroke=(1, 1, 0))
                annot.update()
                total_annots += 1
                texts_found.add(raw_text)

    if fuzzy_fallback:
        threshold_percent = fuzzy_threshold * 100
        for passage in passages_to_highlight:
            if passage.get("category") == "diagram":
                continue
            raw_text = str(passage.get("text", ""))
            page_number = passage.get("page_number")
            if not raw_text or raw_text in texts_found or len(raw_text.strip()) < character_limit:
                continue

            pages = [doc[int(page_number)]] if page_number is not None and 0 <= int(page_number) < len(doc) else doc
            for page in pages:
                page_text = page.get_text(flags=flags)
                hit = _find_best_fuzzy_match(
                    page_text,
                    raw_text,
                    threshold=threshold_percent,
                    case_insensitive=not case_sensitive,
                )
                if hit is None:
                    continue
                quads = page.search_for(hit.matched_text, quads=True, flags=flags)
                if not quads:
                    continue
                annot = page.add_highlight_annot(quads)
                annot.set_colors(stroke=(1, 1, 0))
                annot.update()
                total_annots += 1
                texts_found.add(raw_text)
                break

    pdf_bytes = doc.tobytes(deflate=True, garbage=4)
    doc.close()
    return pdf_bytes, total_annots


def extract_texts_from_pipeline_result(
    pipeline_result: Dict[str, Any],
    passage_ids: Optional[Sequence[int]] = None,
) -> List[Dict[str, Any]]:
    ranked_passages: Dict[int, Dict[str, Any]] = pipeline_result.get("ranked_passages", {}) or {}
    if not ranked_passages:
        return []

    ids: Iterable[int]
    if passage_ids is None:
        ids = sorted(ranked_passages.keys())
    else:
        ids = [int(pid) for pid in passage_ids if int(pid) in ranked_passages]

    output: List[Dict[str, Any]] = []
    for pid in ids:
        passage = ranked_passages[pid]
        category = passage.get("category", "")
        page_number = passage.get("page_number")
        base_item = {"category": category, "page_number": page_number, "pdf_name": passage.get("pdf_name")}

        if category == "table":
            table_text = str(passage.get("original_table_text", "") or "")
            cells = [cell.strip() for cell in table_text.split("||") if cell.strip()]
            for cell in cells:
                output.append({**base_item, "text": cell})
        elif category == "diagram":
            output.append(
                {
                    **base_item,
                    "text": str(passage.get("text", "") or ""),
                    "diagram_coordinates": passage.get("diagram_coordinates"),
                }
            )
        else:
            output.append(
                {
                    **base_item,
                    "text": str(passage.get("original_text") or passage.get("text") or ""),
                }
            )
    return output

