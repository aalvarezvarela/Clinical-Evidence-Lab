import re
from collections import Counter, defaultdict
from html import unescape
from typing import Any, Dict, List, Tuple

# ---------- 1) Normalization ----------

def normalize_text_for_abbreviations(text: str) -> str:
    # Fix common PDF ligatures and artifacts
    fixes = {
        "/uniFB01": "fi",
        "/uniFB02": "fl",
        "ﬁ": "fi",
        "ﬂ": "fl",
        "&gt;": ">",
        "&lt;": "<",
        "&amp;": "&",
        "\u00A0": " ",  # non-breaking space
    }
    t = unescape(text)
    for k, v in fixes.items():
        t = t.replace(k, v)
    # Collapse whitespace and weird spaced parentheses like " ( V. ) "
    t = re.sub(r"\s+\)", ")", t)
    t = re.sub(r"\(\s+", "(", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\s{2,}", " ", t)
    return t

# ---------- 2) Abbreviation validation (Schwartz–Hearst style) ----------

def validates_short_long(short: str, long: str) -> bool:
    if not short or not long:
        return False
    # Heuristic length limits
    if len(short) < 2 or len(long) < 2:
        return False
    
    return True

# ---------- 3) Pattern extractors ----------

# Long (Short)
LONG_SHORT_RE = re.compile(
    r"""
    (?P<long>\b[ A-Za-z][A-Za-z0-9 ,/\-\–&\.\s]+?)   # allow whitespace (incl. newlines)
    \s*\(\s*
    (?P<short>[A-Za-z][A-Za-z0-9\-. ]{1,15})
    \s*\)
    """,
    re.VERBOSE,
)


SHORT_LONG_RE = re.compile(
    r"""
    (?P<short>\b[A-Za-z][A-Za-z0-9\-. ]{2,15})
    \s*\(\s*
    (?P<long>[A-Za-z][A-Za-z0-9 ,/\-\–&\.\s]{3,250}?)
    \s*\)
    """,
    re.VERBOSE,
)
# ---------- 4) Helpers ----------


def looks_like_acronym(tok: str) -> bool:
    # Uppercase heavy or alnum-short tokens
    core = re.sub(r"[^A-Za-z0-9]", "", tok)
    return (
        2 <= len(core) <= 10
        and any(c.isalpha() for c in core)
        and (core.isupper() or sum(c.isupper() for c in tok) >= max(2, len(core)//2))
    )

def tokenize_upper_like(text: str):
    # Simple tokenization for unresolved scan
    for m in re.finditer(r"\b[A-Za-z0-9][A-Za-z0-9\-. ]{1,15}\b", text):
        tok = m.group(0)
        if looks_like_acronym(tok):
            yield tok

STOPWORDS = {
    "a","an","the","and","or","of","for","to","in","on","with","without","by","at",
    "from","as","are","is","be","that","this","these","those","via","per","vs","et","al"
}
# ---------- 5) Main extractor ----------
def correct_short_long(long: str, short: str) -> str:
    # First split into words
    long_words = long.strip().split()
    final_words = []
    counter = 0
    corrected_form = ''
    for i, word in enumerate(long_words):
        # If the word matches the short form (ignoring case and punctuation), return the long form up to that word
        if counter == len(short):
            corrected_form = ' '.join(final_words)
            break
        
        if word.lower() in STOPWORDS:
            if counter > 0:
                final_words.append(word)
                    
        elif word[0].lower() == short[counter].lower():
            final_words.append(word)
            counter += 1
            
        else:
            final_words = []
            counter = 0
        
        if counter == len(short):
            corrected_form = ' '.join(final_words)
            break
 
    return corrected_form

def extract_abbreviations(text: str):
    t = normalize_text_for_abbreviations(text)
    t = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1\2", t)

    # Turn remaining newlines into single spaces so long forms can span lines
    t = re.sub(r"\s*\n+\s*", " ", t)
    candidates = []
    for m in LONG_SHORT_RE.finditer(t):
        long = m.group("long").strip()
        short = m.group("short").strip()
        
        if len(long.split()) > 12:
            long = " ".join(long.split()[-12:])
        # filter out obvious false positives like volume(issue) patterns
        if re.search(r"\d+\s*[:/]\s*\d+", long):
            continue
        if validates_short_long(short, long):
            long = correct_short_long(long, short)
            if long:
                candidates.append(("L2S", short, long, m.start()))

    for m in SHORT_LONG_RE.finditer(t):
        short = m.group("short").strip()
        long = m.group("long").strip()
        if len(long.split()) > 12:
            long = " ".join(long.split()[:12])
        if validates_short_long(short, long):
            long = correct_short_long(long, short)
            if long:
                candidates.append(("S2L", short, long, m.start()))

    # Consolidate
    by_short = {}
    counts = Counter()
    # positions = defaultdict(list)
    long_forms = defaultdict(Counter)

    for _, short, long, pos in candidates:
        short_clean = short.strip()
        counts[short_clean] += 1
        # positions[short_clean].append(pos)
        long_forms[short_clean][long] += 1

    for short, lf_counter in long_forms.items():
        # choose the most common long form, tie-break by longest
        best_long = max(lf_counter.items(), key=lambda kv: (kv[1], len(kv[0])))[0]
        by_short[short] = {
            "long_form": best_long,
            "count": counts[short],
            # "positions": sorted(positions[short]),
        }  

    return by_short




ALIGN_RX = re.compile(r'^\s*:?-{3,}:?\s*$')

def _split_md_row(line: str):
    line = line.strip()
    if line.startswith('|'):
        line = line[1:]
    if line.endswith('|'):
        line = line[:-1]
    parts = re.split(r'(?<!\\)\|', line)
    return [p.replace(r'\|', '|').strip() for p in parts]

def _looks_like_table_line(line: str) -> bool:
    return len(re.findall(r'(?<!\\)\|', line)) >= 2

def _is_alignment_row(cells: List[str]) -> bool:
    return all(bool(ALIGN_RX.match(c)) for c in cells)

def extract_markdown_tables(text: str) -> List[Dict[str, Any]]:
    """
    Scan the text and extract markdown tables.
    Returns a list of dicts: {"headers": [...], "rows": [[...], ...], "start": i, "end": j}
    where start/end are line indices of the table block (inclusive/exclusive).
    """
    lines = text.splitlines()
    tables = []
    i, n = 0, len(lines)

    in_code = False
    fence_rx = re.compile(r'^\s*```')

    while i < n:
        line = lines[i]
        if fence_rx.match(line):
            in_code = not in_code
            i += 1
            continue

        if not in_code and _looks_like_table_line(line):
            start = i
            block = [line]
            i += 1
            while i < n and _looks_like_table_line(lines[i]):
                block.append(lines[i])
                i += 1

            if not block:
                continue

            header_cells = _split_md_row(block[0])
            row_start_idx = 1

            if len(block) >= 2:
                second_cells = _split_md_row(block[1])
                if _is_alignment_row(second_cells):
                    row_start_idx = 2

            data_rows = []
            for k in range(row_start_idx, len(block)):
                cells = _split_md_row(block[k])
                if len(cells) == 1 and not cells[0].strip():
                    continue
                data_rows.append(cells)

            num_cols = max(len(header_cells), max((len(r) for r in data_rows), default=0))
            if not header_cells or all(not c.strip() for c in header_cells):
                headers = [f"Column_{c+1}" for c in range(num_cols)]
            else:
                headers = header_cells + [f"Column_{c+1}" for c in range(len(header_cells), num_cols)]

            norm_rows = []
            for r in data_rows:
                if len(r) < num_cols:
                    r = r + [""] * (num_cols - len(r))
                elif len(r) > num_cols:
                    r = r[:num_cols]
                norm_rows.append(r)

            tables.append({"headers": headers, "rows": norm_rows, "start": start, "end": i})
        else:
            i += 1

    return tables

def _detect_caption(lines: List[str], table_start_idx: int) -> int:
    """
    Heuristic: the closest previous non-empty line that is not table-like
    within up to 4 lines above. Returns its index or -1 if none.
    """
    for j in range(table_start_idx - 1, max(-1, table_start_idx - 5), -1):
        if j < 0:
            break
        prev = lines[j].strip()
        if not prev:
            continue
        if _looks_like_table_line(prev):
            break
        return j
    return -1

def table_to_row_sentences(headers, rows, table_title=None):
    """
    One sentence per row.
    Format: "<Title> – Col1: Val1; Col2: Val2; ..."
    If a cell is empty, replaces it with 'Empty'.
    """
    sentences = []
    for row in rows:
        parts = []
        for h, c in zip(headers, row):
            val = c.strip() if c.strip() else "Empty"
            parts.append(f"{h}: {val}")
        sent = "; ".join(parts)
        if table_title:
            sent = f"{table_title} – {sent}"
        sentences.append(sent)
    return sentences

def table_to_json_records(headers: List[str], rows: List[List[str]]) -> List[Dict[str, Any]]:
    recs = []
    for row in rows:
        rec = {}
        for h, c in zip(headers, row):
            rec[h] = c.strip()
        recs.append(rec)
    return recs

def convert_all_tables(text: str) -> Tuple[List[str], List[Dict[str, Any]], List[Tuple[int, int, str]]]:
    """
    Extract all tables and convert them.
    Returns (all_sentences, all_records, table_spans)
      where table_spans is a list of (start_line, end_line, detected_title)
    """
    tables = extract_markdown_tables(text)
    all_sentences, all_records = [], []
    lines = text.splitlines()
    spans = []

    for t in tables:
        # Caption heuristic
        title = None
        cap_idx = _detect_caption(lines, t["start"])
        if cap_idx != -1:
            prev = lines[cap_idx].strip()
            if prev:
                title = prev if len(prev) <= 120 else prev[:117] + "..."
        # Build outputs
        sentences = table_to_row_sentences(t["headers"], t["rows"], table_title=title)
        records = table_to_json_records(t["headers"], t["rows"])
        all_sentences.extend(sentences)
        all_records.extend(records)
        spans.append((t["start"], t["end"], title or "Table"))

    return all_sentences, all_records, spans

def clean_tables_from_text(
    text: str,
    table_spans: List[Tuple[int, int, str]],
    keep_captions: bool = True,
    insert_placeholder: bool = False,
    placeholder_fmt: str = "[Removed table: {title}]",
    collapse_blank_lines: bool = True,
) -> str:
    """
    Remove tables using known spans. Uses the same caption heuristic.
    """
    lines = text.splitlines()
    to_remove = set()
    placeholders = {}

    for start, end, title in table_spans:
        for idx in range(start, end):
            to_remove.add(idx)
        # Find caption again to decide if we keep or drop it
        cap_idx = _detect_caption(lines, start)
        if not keep_captions and cap_idx != -1:
            to_remove.add(cap_idx)

        if insert_placeholder:
            insert_at = start
            placeholders.setdefault(insert_at, placeholder_fmt.format(title=title))

    cleaned_lines = []
    for i, line in enumerate(lines):
        if i in to_remove:
            continue
        if i in placeholders:
            cleaned_lines.append(placeholders[i])
        cleaned_lines.append(line)

    cleaned_text = "\n".join(cleaned_lines)

    if collapse_blank_lines:
        cleaned_text = re.sub(r'\n[ \t]*\n[ \t]*\n+', '\n\n', cleaned_text)
        cleaned_text = re.sub(r'\n[ \t]*\n+', '\n\n', cleaned_text)

    return cleaned_text

def process_tables(
    text: str,
    keep_captions: bool = True,
    insert_placeholder: bool = False,
    placeholder_fmt: str = "[Removed table: {title}]",
    collapse_blank_lines: bool = True,
) -> Tuple[List[str], List[Dict[str, Any]], str]:
    """
    End to end. Extracts tables to sentences and records, then returns the text without tables.
    Returns (all_sentences, all_records, clean_text)
    """
    all_sentences, all_records, spans = convert_all_tables(text)
    clean_text = clean_tables_from_text(
        text=text,
        table_spans=spans,
        keep_captions=keep_captions,
        insert_placeholder=insert_placeholder,
        placeholder_fmt=placeholder_fmt,
        collapse_blank_lines=collapse_blank_lines,
    )
    return all_sentences, all_records, clean_text


def expand_abbreviations_excluding_parens(full_text: str, abbr_map: dict, case_insensitive: bool = False) -> str:
    text = full_text
    text = ' ' + text.strip() + ' ' # Padding to simplify boundary conditions, no alphanum at start or end
    # Build mapping from key -> long form
    if case_insensitive:
        long_by_key = {k.lower(): v["long_form"] for k, v in abbr_map.items()}
        keys = sorted(long_by_key.keys(), key=len, reverse=True)
        flags = re.IGNORECASE
    else:
        long_by_key = {k: v["long_form"] for k, v in abbr_map.items()}
        keys = sorted(long_by_key.keys(), key=len, reverse=True)
        flags = 0

    if not keys:
        return text.strip()

    # Match only when not surrounded by alphanumerics
    # Left boundary: start or non-alnum. Right boundary: end or non-alnum.
    # This allows FDA-approved, IDSA/ASTMH, CL, but blocks XIDSA or IDSA2.
    pat = re.compile(r'(?<![A-Za-z0-9])(?:' + '|'.join(map(re.escape, keys)) + r')(?![A-Za-z0-9])', flags)

    # Precompute a mask of positions that are inside parentheses for O(1) checks per match
    paren_mask = [False] * len(text)
    depth = 0
    for i, ch in enumerate(text):
        if ch == '(':
            depth += 1
        if depth > 0:
            paren_mask[i] = True
        if ch == ')' and depth > 0:
            paren_mask[i] = True
            depth -= 1

    def repl(m: re.Match) -> str:
        start, end = m.start(), m.end()
        # Skip if any character of the match is inside parentheses
        if any(paren_mask[start:end]):
            return m.group(0)
        seen = m.group(0)
        key = seen if not case_insensitive else seen.lower()
        long_form = long_by_key.get(key)
        if not long_form:
            return seen
        return f"{long_form} ({seen})"

    return str(pat.sub(repl, text).strip())