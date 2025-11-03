import re
import unicodedata
from dataclasses import dataclass
from html import unescape
from typing import List, Optional, Tuple

import fitz  # PyMuPDF
from rapidfuzz import fuzz


def is_word_boundary_safe(text: str, full_text: str, start_pos: int) -> bool:
    """
    Check if a matched text respects word boundaries (not preceded or followed by alphabetical characters).
    """
    end_pos = start_pos + len(text)
    
    # Check if preceded by alphabetical character
    if start_pos > 0 and full_text[start_pos - 1].isalpha():
        return False
    
    # Check if followed by alphabetical character
    if end_pos < len(full_text) and full_text[end_pos].isalpha():
        return False
    
    return True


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
    # Escape user text first
    pattern = re.escape(normalized)

    if fuzzy_level == 0:
        return pattern

    # Level 1: tolerant whitespace and optional hyphen/soft-hyphen
    # Replace literal escaped space with one-or-more whitespace
    pattern = pattern.replace(r'\ ', r'\s+')
    # Replace literal escaped hyphen with an OPTIONAL group that covers hyphen and soft hyphen
    # Use alternation, not a character class
    pattern = pattern.replace(r'\-', r'(?:\-|\u00AD)?')

    if fuzzy_level >= 2:
        # Use alternations everywhere, never character classes
        subs = {
            'fi': r'(?:fi|ﬁ)',
            'fl': r'(?:fl|ﬂ)',
            'ff': r'(?:ff|ﬀ)',
            "'":  r"(?:'|\u2019|\u2018)",
            '"':  r'(?:"|\u201C|\u201D)',
            # Hyphens and dashes already handled, but include en/em dashes here too
            r'\-': r'(?:\-|\u2013|\u2014|\u00AD)',
        }
        # Apply the multi-char ones first to avoid partial overlaps
        # Order matters: longer keys first
        for original, replacement in [('fi', subs['fi']),
                                      ('fl', subs['fl']),
                                      ('ff', subs['ff'])]:
            pattern = pattern.replace(re.escape(original), replacement)
        # Then single-char replacements
        pattern = pattern.replace(re.escape("'"), subs["'"])
        pattern = pattern.replace(re.escape('"'), subs['"'])
        pattern = pattern.replace(r'\-', subs[r'\-'])

    return pattern



@dataclass
class FuzzyHit:
    start: int
    end: int
    matched_text: str
    score: float  # 0..100
    context_left: str
    context_right: str


def find_best_text_fragment_by_density(
    full_text: str,
    query: str,
    fragment_size_multiplier: float = 1.1,
    case_insensitive: bool = True,
    min_fragment_size: int = 500,
) -> Tuple[str, int]:
    """
    Find the most promising text fragment using word density analysis.
    Returns (fragment_text, start_offset_in_full_text).
    """
    if not full_text or not query:
        return full_text, 0
    
    # Normalize for analysis
    def _normalize(s: str) -> str:
        s = re.sub(r"\s+", " ", s).strip()
        return s.lower() if case_insensitive else s
    
    norm_text = _normalize(full_text)
    norm_query = _normalize(query)
    
    # Calculate target fragment size
    target_size = max(
        min_fragment_size,
        int(len(norm_query) * fragment_size_multiplier)
    )
    
    # If text is already small enough, return as-is
    if len(norm_text) <= target_size:
        return full_text, 0
    
    # Extract unique words from query (filter out very short words)
    query_words = [w for w in norm_query.split() if len(w) >= 2]
    if not query_words:
        # Fallback: return first fragment
        return full_text[:target_size], 0
    
    # Create sliding window to find word density
    window_size = 50  # Overlap windows for better coverage
    best_score = -1
    best_start = 0
    
    for start in range(0, len(norm_text) - target_size + 1, window_size):
        fragment = norm_text[start:start + target_size]
        
        # Count query words in this fragment
        word_matches = 0
        total_query_chars = 0
        
        for word in query_words:
            count = fragment.count(word)
            word_matches += count
            total_query_chars += count * len(word)
        
        # Score based on word frequency and character coverage
        density_score = word_matches * 10 + total_query_chars
        
        if density_score > best_score:
            best_score = density_score
            best_start = start
    
    # Extract the best fragment from original text, mapping normalized indices back
    # Simple approach: find approximate position in original text
    chars_before = best_start
    chars_after = target_size
    
    # Find approximate start position in original text
    orig_start = 0
    norm_chars_counted = 0
    for i, char in enumerate(full_text):
        if norm_chars_counted >= chars_before:
            orig_start = i
            break
        if not char.isspace() or norm_chars_counted == 0 or full_text[i-1] != ' ':
            norm_chars_counted += 1 if char != ' ' else 1
    
    # Extract fragment from original text
    orig_end = min(len(full_text), orig_start + target_size + 200)  # Add buffer for normalization differences
    fragment = full_text[orig_start:orig_end]
    

    return fragment, orig_start


def find_best_fuzzy_match(
    full_text: str,
    query: str,
    threshold: float = 85.0,
    context_chars: int = 80,
    case_insensitive: bool = True,
    use_density_optimization: bool = True,
) -> Optional[FuzzyHit]:
    """
    Find the closest substring in full_text to query.
    threshold is a percentage similarity [0..100].
    Returns None if no match reaches the threshold.
    
    If use_density_optimization is True, first finds the most promising text fragment
    using word density analysis to speed up processing.
    """
    if not full_text or not query:
        return None

    # Optimize by finding the best text fragment first
    search_text = full_text
    text_offset = 0
    
    if use_density_optimization and len(full_text) > len(query) * 3:
        search_text, text_offset = find_best_text_fragment_by_density(
            full_text, query, 
            fragment_size_multiplier=1.2,
            case_insensitive=case_insensitive,
        )

    txt = search_text.lower() if case_insensitive else search_text
    q = query.lower() if case_insensitive else query

    # 3) get best substring + score in a single call
    # returns an Alignment with fields: src_start, src_end, dest_start, dest_end, score
    align = fuzz.partial_ratio_alignment(q, txt, score_cutoff=threshold)
    if align is None:
        return None

    start_local = align.dest_start
    end_local = align.dest_end
    score = align.score

    # 4) map back to original full_text
    start = start_local + text_offset
    end = end_local + text_offset

    matched_text = full_text[start:end]
    left = full_text[max(0, start - context_chars):start]
    right = full_text[end:min(len(full_text), end + context_chars)]

    return FuzzyHit(
        start=start,
        end=end,
        matched_text=matched_text,
        score=score,
        context_left=left,
        context_right=right,
    )


def highlight_text_in_pdf(
    input_pdf_path: str,
    output_pdf_path: str,
    texts_to_highlight: List[dict],
    case_sensitive: bool = False,
    whole_words: bool = False,
    fuzzy_fallback: bool = True,
    fuzzy_threshold: float = 0.8,
    character_limit:int = 3
) -> int:
    """
    Highlights `texts_to_highlight` across the whole PDF with flexible matching and fuzzy fallback.
    
    Args:
        fuzzy_fallback: If True, apply fuzzy matching for texts that weren't found with exact/flexible matching
        fuzzy_threshold: Similarity threshold for fuzzy matching (0.0 to 1.0)
    
    Returns the number of highlight annotations created.
    """
    doc = fitz.open(input_pdf_path)
    total_annots = 0

    # Build base flags to improve matching across line breaks and ligatures
    flags = fitz.TEXT_DEHYPHENATE | fitz.TEXT_PRESERVE_LIGATURES
    if not case_sensitive:
        flags |= fitz.TEXT_IGNORECASE

    # Track which texts have been found across all pages
    texts_found = set()
    
    # PHASE 0: Handle diagram highlighting first (before text matching)
    print("Phase 0: Processing diagram annotations...")
    diagram_passages = [p for p in texts_to_highlight if p.get('category') == 'diagram']
    
    for passage in diagram_passages:
        page_number = passage.get('page_number')
        diagram_coordinates = passage.get('diagram_coordinates')
        
        if page_number is not None and diagram_coordinates:
            try:
                # Parse coordinates - they can be in various formats
                if isinstance(diagram_coordinates, str):
                    # Remove parentheses and split by comma
                    coords_str = diagram_coordinates.strip('()')
                    coords = [float(x.strip()) for x in coords_str.split(',')]
                elif isinstance(diagram_coordinates, (list, tuple)):
                    coords = [float(x) for x in diagram_coordinates]
                else:
                    print(f"⚠️ Warning: Invalid diagram coordinates format: {diagram_coordinates}")
                    continue
                
                if len(coords) >= 4:
                    x0, y0, x1, y1 = coords[:4]
                    
                    # Get the page
                    if page_number < len(doc):
                        page = doc[page_number]
                        
                        # Create rectangle annotation for diagram
                        rect = fitz.Rect(x0, y0, x1, y1)
                        
                        # Add rectangle annotation
                        annot = page.add_rect_annot(rect)
                        annot.set_colors(stroke=(1, 0, 0))  # red border for diagrams
                        annot.set_border(width=2)  # Make border more visible
                        annot.update()
                        
                        total_annots += 1
                        print(f"Added diagram annotation on page {page_number + 1} at coordinates ({x0}, {y0}, {x1}, {y1})")
                        
                        # Mark this passage as processed
                        if passage.get('text'):
                            texts_found.add(passage['text'])
                    else:
                        print(f"⚠️ Warning: Page number {page_number} out of range for document with {len(doc)} pages")
                        
            except (ValueError, IndexError) as e:
                print(f"⚠️ Warning: Could not parse diagram coordinates '{diagram_coordinates}': {e}")
                continue
    
    # PHASE 1: Normal matching across all pages
    print("Phase 1: Normal pattern matching across all pages...")
    for passage in texts_to_highlight:
        raw_text = passage['text']
        page_number = passage.get('page_number', None)
        
        # Skip diagram passages - they're already handled in Phase 0
        if passage.get('category') == 'diagram':
            continue

        if not raw_text or raw_text in texts_found or len(raw_text.strip()) < character_limit:
            continue
        
        # Try flexible matching (fuzzy_level=2 by default)
        pattern = create_flexible_pattern(raw_text, fuzzy_level=2)
        
        if whole_words:
            pattern = rf"\b{pattern}\b"
        
        # Find all matches using regex
        regex_flags = re.IGNORECASE if not case_sensitive else 0
        for i, page in enumerate(doc):
            if page_number is not None and i != (page_number):
                continue
            page_text = page.get_text(flags=flags)
            matches = list(re.finditer(pattern, page_text, regex_flags))
            
            # For each regex match, search for the actual matched text in the PDF
            for match in matches:
                matched_text = match.group()
                
                # For single words, check word boundaries
                if len(raw_text.split()) == 1:
                    if not is_word_boundary_safe(matched_text, page_text, match.start()):
                        continue
                
                # Search for the exact matched text in the PDF
                quads = page.search_for(matched_text, quads=True, flags=flags)
                
                if quads:
                    annot = page.add_highlight_annot(quads)
                    annot.set_colors(stroke=(1, 1, 0))  # yellow
                    annot.update()
                    total_annots += 1
                    texts_found.add(raw_text)

    # PHASE 2: Fuzzy matching for unmatched texts
    unmatched_passages = []
    for passage in texts_to_highlight:
        # Skip diagram passages - they're already handled in Phase 0
        if passage.get('category') == 'diagram':
            continue
            
        if passage['text'] and passage['text'] not in texts_found and len(passage['text'].strip()) >= character_limit:
            unmatched_passages.append(passage)
    
    
    if unmatched_passages and fuzzy_fallback:
        print(f"Phase 2: Fuzzy matching for {len(unmatched_passages)} unmatched texts...")
        # Convert fuzzy_threshold from 0.0-1.0 to 0-100 scale
        threshold_percent = fuzzy_threshold * 100
        
        for passage in unmatched_passages:
            raw_text = passage['text']
            page_number = passage.get('page_number')
            found_fuzzy_match = False

            # Pre-filter for long queries: check if enough words are present
            words = raw_text.split()
            if len(words) >= 2:
                # Need 80% of words to be present in the page
                min_words_required = int(len(words) * 0.8)
            else:
                min_words_required = 0  # Skip pre-filtering for short queries
            
            # Search page by page for fuzzy matches
            pages_to_search = [doc[page_number]] if page_number is not None else doc
            
            for page in pages_to_search:
                
                if page_number is not None and page.number != page_number:
                    continue
                
                page_text = page.get_text(flags=flags)
                
                # Pre-filter: check word presence for long queries
                if min_words_required > 0 and page_number is None:
                    page_text_lower = page_text.lower() if not case_sensitive else page_text
                    raw_text_lower = raw_text.lower() if not case_sensitive else raw_text
                    words_lower = raw_text_lower.split()
                    
                    words_found = 0
                    for word in words_lower:
                        if word in page_text_lower:
                            words_found += 1
                    
                    if words_found < min_words_required:
                        print(f"  Skipping page {int(page.number) + 1} for '{raw_text[:50]}...' - only {words_found}/{len(words)} words found (need {min_words_required})")
                        continue

                page_restriction = f" (restricted to page {page_number})" if page_number is not None else ""
                print(f"  Searching page {int(page.number) + 1} for fuzzy match of '{raw_text[:50]}...'{page_restriction}")

                # Use density-optimized fuzzy matching (automatically finds best text fragment)
                fuzzy_hit = find_best_fuzzy_match(
                    page_text, 
                    raw_text, 
                    threshold=threshold_percent,
                    case_insensitive=not case_sensitive,
                    use_density_optimization=False,
                )
                
                if fuzzy_hit:
                    # For single words, check word boundaries in the fuzzy match
                    if len(raw_text.split()) == 1:
                        match_pos = page_text.find(fuzzy_hit.matched_text)
                        if match_pos != -1 and not is_word_boundary_safe(fuzzy_hit.matched_text, page_text, match_pos):
                            continue
                    
                    # Try to highlight the fuzzy matched text
                    quads = page.search_for(fuzzy_hit.matched_text, quads=True, flags=flags)
                    
                    if quads:
                        annot = page.add_highlight_annot(quads)
                        annot.set_colors(stroke=(1, 1, 0))  # yellow
                        annot.update()
                        total_annots += 1
                        found_fuzzy_match = True
                        print(f"Fuzzy match found (score: {fuzzy_hit.score:.1f}%): '{raw_text[:50]}...' -> '{fuzzy_hit.matched_text[:50]}...'")
                        break  # Exit after finding the first fuzzy match
                    
                    # If direct search fails, try searching for substrings of the matched text
                    words = fuzzy_hit.matched_text.split()
                    if len(words) >= 2:
                        # Try searching for the first few words
                        for word_count in [min(3, len(words)), min(5, len(words)), len(words)]:
                            partial_text = " ".join(words[:word_count])
                            
                            # For single words, check word boundaries in partial match
                            if len(raw_text.split()) == 1 and word_count == 1:
                                match_pos = page_text.find(partial_text)
                                if match_pos != -1 and not is_word_boundary_safe(partial_text, page_text, match_pos):
                                    continue
                            
                            quads = page.search_for(partial_text, quads=True, flags=flags)
                            if quads:
                                annot = page.add_highlight_annot(quads)
                                annot.set_colors(stroke=(1, 1, 0))  # yellow for fuzzy matches
                                annot.update()
                                total_annots += 1
                                found_fuzzy_match = True
                                print(f"Fuzzy match found (partial, score: {fuzzy_hit.score:.1f}%): '{raw_text[:50]}...' -> '{partial_text[:50]}...'")
                                break
                    
                    if found_fuzzy_match:
                        break  # Exit page loop if found
            
            if found_fuzzy_match:
                texts_found.add(raw_text)
                continue  # Move to next passage

    # Final unmatched texts
    final_unmatched = []
    for passage in texts_to_highlight:
        if passage['text'] and passage['text'] not in texts_found:
            page_info = f" (page {passage['page_number']})" if passage.get('page_number') else ""
            final_unmatched.append(f"'{passage['text'][:100]}...'{page_info}")

    
    if final_unmatched:
        print(f"Warning: {len(final_unmatched)} text(s) could not be highlighted:")
        for text in final_unmatched[:5]:  # Show first 5
            print(f"  - {text}")
        if len(final_unmatched) > 5:
            print(f"  ... and {len(final_unmatched) - 5} more")

    # Save out
    doc.save(output_pdf_path, deflate=True, garbage=4)
    doc.close()
    return total_annots


def highlight_text_in_pdf_to_bytes(
    input_pdf_path: str,
    texts_to_highlight: List[dict],
    case_sensitive: bool = False,
    whole_words: bool = False,
    fuzzy_fallback: bool = True,
    fuzzy_threshold: float = 0.8,
    character_limit: int = 3
) -> Tuple[bytes, int]:
    """
    Highlights texts_to_highlight in PDF and returns the result as binary data.
    
    Returns:
        Tuple of (pdf_bytes, highlight_count)
    """
    doc = fitz.open(input_pdf_path)
    total_annots = 0

    # Build base flags to improve matching across line breaks and ligatures
    flags = fitz.TEXT_DEHYPHENATE | fitz.TEXT_PRESERVE_LIGATURES
    if not case_sensitive:
        flags |= fitz.TEXT_IGNORECASE

    # Track which texts have been found across all pages
    texts_found = set()
    
    # PHASE 0: Handle diagram highlighting first (before text matching)
    diagram_passages = [p for p in texts_to_highlight if p.get('category') == 'diagram']
    
    for passage in diagram_passages:
        page_number = passage.get('page_number')
        diagram_coordinates = passage.get('diagram_coordinates')
        
        if page_number is not None and diagram_coordinates:
            try:
                # Parse coordinates - they can be in various formats  
                if isinstance(diagram_coordinates, str):
                    # Remove parentheses and split by comma
                    coords_str = diagram_coordinates.strip('()')
                    coords = [float(x.strip()) for x in coords_str.split(',')]
                elif isinstance(diagram_coordinates, (list, tuple)):
                    coords = [float(x) for x in diagram_coordinates]
                else:
                    continue
                
                if len(coords) >= 4:
                    x0, y0, x1, y1 = coords[:4]
                    
                    # Get the page
                    if page_number < len(doc):
                        page = doc[page_number]
                        
                        # Create rectangle annotation for diagram
                        rect = fitz.Rect(x0, y0, x1, y1)
                        
                        # Add rectangle annotation
                        annot = page.add_rect_annot(rect)
                        annot.set_colors(stroke=(1, 0, 0))  # red border for diagrams
                        annot.set_border(width=2)  # Make border more visible
                        annot.update()
                        
                        total_annots += 1
                        
                        # Mark this passage as processed
                        if passage.get('text'):
                            texts_found.add(passage['text'])
                        
            except (ValueError, IndexError):
                continue
    
    # PHASE 1: Normal matching across all pages
    for passage in texts_to_highlight:
        raw_text = passage['text']
        page_number = passage.get('page_number', None)
        
        # Skip diagram passages - they're already handled in Phase 0
        if passage.get('category') == 'diagram':
            continue

        if not raw_text or raw_text in texts_found or len(raw_text.strip()) < character_limit:
            continue
        
        # Try flexible matching (fuzzy_level=2 by default)
        pattern = create_flexible_pattern(raw_text, fuzzy_level=2)
        
        if whole_words:
            pattern = rf"\b{pattern}\b"
        
        # Find all matches using regex
        regex_flags = re.IGNORECASE if not case_sensitive else 0
        for i, page in enumerate(doc):
            if page_number is not None and i != (page_number):
                continue
            page_text = page.get_text(flags=flags)
            matches = list(re.finditer(pattern, page_text, regex_flags))
            
            # For each regex match, search for the actual matched text in the PDF
            for match in matches:
                matched_text = match.group()
                
                # For single words, check word boundaries
                if len(raw_text.split()) == 1:
                    if not is_word_boundary_safe(matched_text, page_text, match.start()):
                        continue
                
                # Search for the exact matched text in the PDF
                quads = page.search_for(matched_text, quads=True, flags=flags)
                
                if quads:
                    annot = page.add_highlight_annot(quads)
                    annot.set_colors(stroke=(1, 1, 0))  # yellow
                    annot.update()
                    total_annots += 1
                    texts_found.add(raw_text)

    # PHASE 2: Fuzzy matching for unmatched texts (simplified for binary version)
    unmatched_passages = []
    for passage in texts_to_highlight:
        # Skip diagram passages - they're already handled in Phase 0
        if passage.get('category') == 'diagram':
            continue
            
        if passage['text'] and passage['text'] not in texts_found and len(passage['text'].strip()) >= character_limit:
            unmatched_passages.append(passage)
    
    if unmatched_passages and fuzzy_fallback:
        threshold_percent = fuzzy_threshold * 100
        
        for passage in unmatched_passages:
            raw_text = passage['text']
            page_number = passage.get('page_number')
            print("This is page_number: ", page_number)
            # Search page by page for fuzzy matches
            pages_to_search = [doc[page_number]] if page_number is not None else doc
            
            for page in pages_to_search:
                if page_number is not None and page.number != page_number:
                    continue
                
                page_text = page.get_text(flags=flags)
                
                fuzzy_hit = find_best_fuzzy_match(
                    page_text, 
                    raw_text, 
                    threshold=threshold_percent,
                    case_insensitive=not case_sensitive,
                    use_density_optimization=False,
                )
                
                if fuzzy_hit:
                    quads = page.search_for(fuzzy_hit.matched_text, quads=True, flags=flags)
                    if quads:
                        annot = page.add_highlight_annot(quads)
                        annot.set_colors(stroke=(1, 1, 0))  # yellow
                        annot.update()
                        total_annots += 1
                        texts_found.add(raw_text)
                        break

    # Return PDF as bytes
    pdf_bytes = doc.tobytes(deflate=True, garbage=4)
    doc.close()
    return pdf_bytes, total_annots



def extract_texts_from_evaluation_result(result: dict) -> List[dict]:
    """
    Extract texts to highlight from evaluate_claim_with_guidelines result.
    
    Args:
        result: Result dictionary from evaluate_claim_with_guidelines
        verbose: If True, print passage information during extraction
        
    Returns:
        List of passage dictionaries with 'text', 'category', and 'page_number' keys
    """
    texts_to_highlight = []

    for nhighlight_id in result['passage_ids_to_highlight']:
        individual_passage = {'text': '', 'category': '', 'page_number': None}
        
        passage = result['ranked_passages'][nhighlight_id]
        individual_passage['category'] = passage['category']
        individual_passage['page_number'] = passage['page_number']
        
        if passage['category'] == 'table':
            text_passage = passage['original_table_text'].split('||')
            for i, cell in enumerate(text_passage):
                table_passage = individual_passage.copy()
                table_passage['text'] = cell.strip()
                table_passage['category'] = passage['category']
                table_passage['page_number'] = passage['page_number']
                texts_to_highlight.append(table_passage)

        elif passage['category'] == 'main text chunk':
            individual_passage['text'] = passage['original_text']
            texts_to_highlight.append(individual_passage)
            
        elif passage['category'] == 'diagram':
            # For diagrams, include the coordinate information instead of text
            individual_passage['text'] = passage.get('text', '')  # This is the diagram description
            individual_passage['diagram_coordinates'] = passage.get('diagram_coordinates')
            individual_passage['diagram_bbox'] = passage.get('diagram_bbox') 
            individual_passage['diagram_area'] = passage.get('diagram_area')
            texts_to_highlight.append(individual_passage)
    
    return texts_to_highlight

if __name__ == "__main__":
    import os
    import sys

    import dotenv
    
    dotenv.load_dotenv()
    REPO_PATH = os.getenv("REPO_PATH")
    sys.path.append(REPO_PATH)
   
    # Set these variables to configure the highlighting
    input_pdf_path = f"{REPO_PATH}/data/clinical_guidelines/NCCN/ampullary.pdf" 
    name_pdf = input_pdf_path.split("/")[-1].replace(".pdf", "")
    
    # Change this to your input PDF path
    output_pdf_path = f"{REPO_PATH}/data/clinical_guidelines/NCCN/ampullary_highlighted.pdf"
    case_sensitive = True  # Set to True for case-sensitive matching
    whole_words = False  # Set to True to match whole words only
    fuzzy_fallback = True  # Enable fuzzy matching fallback
    fuzzy_threshold = 0.8  # Similarity threshold for fuzzy matching
    
 
    
    # Advanced test with guideline evidence checker (uncomment to use)
    
    from lab.guideline_embeddings.evidence_checker.guideline_evidence_checker import (
        evaluate_claim_with_guidelines,
    )
    test_claim = '''
In resectable localized ampullary adenocarcinoma, the NCCN recommends proceeding to pancreatoduodenectomy performed at a high-volume tertiary center (≈15–20 pancreatic resections/year), with pathologic assessment aiming to retrieve at least 17 regional lymph nodes, and—if the patient is medically fit—starting adjuvant systemic therapy within 12 weeks after surgery.
    '''
    # test_claim = "What is the recommended dosage regimen of liposomal amphotericin B (AmBisome) for the treatment of cutaneous leishmaniasis according to clinical guidelines?"
    print("🧪 Testing Guideline Evidence Checker...")
    
    test_claim = """
    workup to establish the histology and stage before planning management. The initial imaging step is a pancreatic protocol CT scan of the abdomen and pelvis to evaluate the local anatomy and potential spread. Following imaging, endoscopic evaluation is performed with esophagogastroduodenoscopy (EGD) using a side-viewing scope, with biopsy taken from visualized lesions; endoscopic ultrasound (EUS) may be performed in conjunction with biopsy as indicated. If colonoscopy has not been performed previously according to established guidelines, it is recommended as part of the evaluation. Based on the biopsy and histopathology, the diagnostic pathway divides into two main paths: if the lesion is benign or there is high-grade dysplasia, the finding is categorized as an ampullary adenoma (AMP-2). If biopsy confirms invasive adenocarcinoma
    """
    
    CHROMA_NAME = 'diagrams'

    chroma_dir = f"{REPO_PATH}/data/clinical_guidelines/guideline_emb/{CHROMA_NAME}/chroma_db"
    # Evaluate the claim
    result = evaluate_claim_with_guidelines(
        user_input=test_claim.strip(),
        pdf_name_filter=name_pdf,
        chroma_dir=chroma_dir,
        max_evidence_passages=5,
        print_evaluation=True,
        service_tier='flex'
    )
    

    texts_to_highlight = extract_texts_from_evaluation_result(result)
    
#     texts_to_highlight = ['cutaneous leishmaniasis (CL)',
#  'Liposomal amphotericin B',
#  'AmBisome',
#  'Astellas',
#  'IV',
#  '3 mg/kg/day on days 1 - 5 and 10 or on days 1 - 7 (total 18 - 21 mg/kg)',
#  'Yes, but not for cutaneous leishmaniasis (CL); off- label use',
#  'No standard dosage regimens have been established; other regimens have been described in case reports/ series from various settings.',
#  'Table 3. Approach to Syndromic Treatment of Leishmaniasis in North America a,b – Syndrome: cutaneous leishmaniasis (CL); Treatment Classification: Empty; Drug/Treatment: Liposomal amphotericin B; Proprietary Name: AmBisome; Source: Astellas; Route of Administration: IV; Regimen: 3 mg/kg/day on days 1 - 5 and 10 or on days 1 - 7 (total 18 - 21 mg/kg); Food and Drug Administration (FDA) Approval and Availability: Yes, but not for cutaneous leishmaniasis (CL); off- label use; Comments: No standard dosage regimens have been established; other regimens have been described in case reports/ series from various settings.',
#  'antimoniate. CL, Proprietary Name = Glucantime. CL, Source = Sanofi. CL, Route of Administration = IV, IM (IV preferred\nin North America a ). CL, Regimen = As per Pentostam. CL, FDA Approval and Availability = No; in US, would require investigator- sponsored IND\nprotocol.. CL, Comments = Supplied as 81 mg Sb V /mL. Dilute dose in D5W ( ∼ 50 -\n100 mL) for IV, ∼ 10 - 30- minute infusion.. , Treatment Classification = . , Drug/Treatment = . ,\nProprietary Name = . , Source = via Special Access Program in Canada. , Route of Administration = . , Regimen = . , FDA Approval and Availability = In\nCanada, via Special Access Program. , Comments = . CL, Treatment Classification = . CL, Drug/Treatment = Liposomal amphotericin B. CL,\nProprietary Name = AmBisome. CL, Source = Astellas. CL, Route of Administration = IV. CL, Regimen = 3 mg/kg/day\non days 1 - 5 and 10 or on days 1 - 7 (total 18 - 21 mg/kg). CL, FDA Approval\nand Availability = Yes, but not for CL; off- label use. CL, Comments = No standard dosage regimens have been established; other regimens have been described in\ncase reports/ series from various settings.. CL, Treatment Classification = . CL, Drug/Treatment = Pentamidine isethionate. CL, Proprietary Name =',
#  'Liposomal amphotericin B (AmBisome) was approved by the FDA in 1997 for treatment of VL, on the basis of review of Mediterranean L. infantum dose-ranging, open-label treatment studies and case series, comprising 65% of pediatric cases [283, 284]. The FDA analysis found that the response rates among persons who received a total dose of >21 mg/kg or of 18 mg/kg were 100% and 97%, respectively. Data from a large case series of L. donovani -infected persons treated in a very rudimentary Sudanese /uniFB01 eld setting were also provided [285]. The regimen of L-AmB that the FDA approved for treatment of VL in immunocompetent persons (3 mg/kg/day on days 1 -5, 14, and 21; total dose of 21 mg/kg) does not appear to have been used in any of the studies that were reviewed, but it has been shown to be effective in subsequent studies [276, 277]. A number of different dosage regimens have been studied, including regimens with shorter durations of therapy (eg, even just a single infusion) and various total L-AmB doses; the FDA-approved regimen is recommended for persons treated in North America (Table 3).']
    
    count = highlight_text_in_pdf(
        input_pdf_path=input_pdf_path,
        output_pdf_path=output_pdf_path,
        texts_to_highlight=texts_to_highlight,
        case_sensitive=case_sensitive,
        whole_words=whole_words,
        fuzzy_fallback=fuzzy_fallback,
        fuzzy_threshold=fuzzy_threshold,
    )
    print(f"Done. Created {count} highlight annotation(s).")
