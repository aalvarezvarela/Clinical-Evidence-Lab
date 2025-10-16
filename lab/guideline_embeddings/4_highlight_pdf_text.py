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
from dataclasses import dataclass
from html import unescape
from typing import List, Optional, Tuple

import fitz  # PyMuPDF
from fuzzysearch import find_near_matches
from rapidfuzz.distance import Levenshtein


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
    window_size = target_size // 2  # Overlap windows for better coverage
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
    max_candidates: int = 2000,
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
            fragment_size_multiplier=1.1,
            case_insensitive=case_insensitive
        )

    # Normalize whitespace to improve robustness
    def _normalize(s: str) -> str:
        s = re.sub(r"\s+", " ", s).strip()
        return s.lower() if case_insensitive else s

    norm_text = _normalize(search_text)
    norm_query = _normalize(query)

    # Convert similarity threshold to a max Levenshtein distance for fuzzysearch
    # score = 100 * (1 - dist/len(query))  =>  dist = len(query) * (1 - score/100)
    max_dist = int(len(norm_query) * (1.0 - threshold / 100.0))

    # Guard for very strict thresholds on short queries
    max_dist = max(0, max_dist)

    # Find candidate near-matches
    # note: find_near_matches returns all segments within max_dist edits
    matches = find_near_matches(
        norm_query,
        norm_text,
        max_l_dist=max_dist,
    )
    if not matches:
        return None

    # Score each candidate precisely and pick the best
    best = None
    best_score = -1.0

    for m in matches:
        # Compute normalized similarity on the original substring length
        cand = norm_text[m.start:m.end]
        # normalized_similarity returns [0..100]
        score = 100.0 * (1.0 - Levenshtein.normalized_distance(norm_query, cand))
        if score > best_score:
            best_score = score
            best = m

    if best is None or best_score < threshold:
        return None

    # Basic context on normalized text
    left_i = max(0, best.start - context_chars)
    right_i = min(len(norm_text), best.end + context_chars)
    norm_left = norm_text[left_i:best.start]
    norm_right = norm_text[best.end:right_i]
    norm_match = norm_text[best.start:best.end]

    # Adjust positions to account for text fragment offset
    adjusted_start = best.start + text_offset
    adjusted_end = best.end + text_offset

    # Return normalized version for consistency
    return FuzzyHit(
        start=adjusted_start,
        end=adjusted_end,
        matched_text=norm_match,
        score=best_score,
        context_left=norm_left,
        context_right=norm_right,
    )


def highlight_text_in_pdf(
    input_pdf_path: str,
    output_pdf_path: str,
    texts_to_highlight: List[str],
    case_sensitive: bool = False,
    whole_words: bool = False,
    fuzzy_fallback: bool = True,
    fuzzy_threshold: float = 0.8,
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
    
    # PHASE 1: Normal matching across all pages
    print("Phase 1: Normal pattern matching across all pages...")
    for page in doc:
        page_text = page.get_text(flags=flags)
        
        for raw_text in texts_to_highlight:
            if not raw_text or raw_text in texts_found:
                continue
            
            # Try flexible matching (fuzzy_level=2 by default)
            pattern = create_flexible_pattern(raw_text, fuzzy_level=2)
            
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
                    texts_found.add(raw_text)

    # PHASE 2: Fuzzy matching for unmatched texts
    unmatched_texts = [text for text in texts_to_highlight if text and text not in texts_found]
    
    if unmatched_texts and fuzzy_fallback:
        print(f"Phase 2: Fuzzy matching for {len(unmatched_texts)} unmatched texts...")
        # Convert fuzzy_threshold from 0.0-1.0 to 0-100 scale
        threshold_percent = fuzzy_threshold * 100
        
        for raw_text in unmatched_texts:
            found_fuzzy_match = False
            import time

            # Pre-filter for long queries: check if enough words are present
            words = raw_text.split()
            if len(words) >= 5:
                # Need 80% of words to be present in the page
                min_words_required = int(len(words) * 0.8)
            else:
                min_words_required = 0  # Skip pre-filtering for short queries
            
            # Search page by page for fuzzy matches
            for page in doc:
                page_text = page.get_text(flags=flags)
                
                # Pre-filter: check word presence for long queries
                if min_words_required > 0:
                    page_text_lower = page_text.lower() if not case_sensitive else page_text
                    raw_text_lower = raw_text.lower() if not case_sensitive else raw_text
                    words_lower = raw_text_lower.split()
                    
                    words_found = 0
                    for word in words_lower:
                        if word in page_text_lower:
                            words_found += 1
                    
                    if words_found < min_words_required:
                        print(f"  Skipping page {page.number + 1} for '{raw_text[:50]}...' - only {words_found}/{len(words)} words found (need {min_words_required})")
                        continue
                
                print(f"  Searching page {page.number + 1} for fuzzy match of '{raw_text[:50]}...'")
                start = time.time()
                # Use density-optimized fuzzy matching (automatically finds best text fragment)
                if page.number == 42:
                    pass
                fuzzy_hit = find_best_fuzzy_match(
                    page_text, 
                    raw_text, 
                    threshold=threshold_percent,
                    case_insensitive=not case_sensitive
                )
                print(f"    Search took {time.time() - start:.2f} seconds")
                
                if fuzzy_hit:
                    # Try to highlight the fuzzy matched text
                    quads = page.search_for(fuzzy_hit.matched_text, quads=True, flags=flags)
                    
                    if quads:
                        annot = page.add_highlight_annot(quads)
                        annot.set_colors(stroke=(1, 0.5, 0))  # orange for fuzzy matches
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
                            quads = page.search_for(partial_text, quads=True, flags=flags)
                            if quads:
                                annot = page.add_highlight_annot(quads)
                                annot.set_colors(stroke=(1, 0.5, 0))  # orange for fuzzy matches
                                annot.update()
                                total_annots += 1
                                found_fuzzy_match = True
                                print(f"Fuzzy match found (partial, score: {fuzzy_hit.score:.1f}%): '{raw_text[:50]}...' -> '{partial_text[:50]}...'")
                                break
                    
                    if found_fuzzy_match:
                        break  # Exit page loop if found
            
            if found_fuzzy_match:
                texts_found.add(raw_text)

    # Final unmatched texts
    final_unmatched = [text for text in texts_to_highlight if text and text not in texts_found]
    if final_unmatched:
        print(f"Warning: {len(final_unmatched)} text(s) could not be highlighted:")
        for text in final_unmatched[:5]:  # Show first 5
            print(f"  - '{text[:100]}...'")
        if len(final_unmatched) > 5:
            print(f"  ... and {len(final_unmatched) - 5} more")

    # Save out
    doc.save(output_pdf_path, deflate=True, garbage=4)
    doc.close()
    return total_annots





def simple_highlight_test():
    """Simple test function for basic highlighting functionality."""
    test = """ecause the ASCO guideline a priori criteria to include
evidence in this guideline were not met for local therapy
and the original 2014 recommendations were developed
with formal exper"""
    
    # Set these variables to configure the highlighting
    input_pdf_path = "/home/panchojasen/Projects/Watson-Holmes-Lab/data/clinical_guidelines/IDSA/Leishmaniasis.pdf"
    output_pdf_path = "/home/panchojasen/Projects/Watson-Holmes-Lab/data/clinical_guidelines/IDSA/Leishmaniasis_highlighted.pdf"
    texts_to_highlight = ["RESULTS", test]  # Add texts to highlight
    case_sensitive = True  # Set to True for case-sensitive matching
    whole_words = False  # Set to True to match whole words only
    fuzzy_fallback = True  # Enable fuzzy matching fallback
    fuzzy_threshold = 0.8  # Similarity threshold for fuzzy matching
    
    count = highlight_text_in_pdf(
        input_pdf_path=input_pdf_path,
        output_pdf_path=output_pdf_path,
        texts_to_highlight=texts_to_highlight,
        case_sensitive=case_sensitive,
        whole_words=whole_words,
        fuzzy_fallback=fuzzy_fallback,
        fuzzy_threshold=fuzzy_threshold,
    )
    print(f"Simple test done. Created {count} highlight annotation(s).")


if __name__ == "__main__":
    
    test = """ecause the ASCO guideline a priori criteria to include
evidence in this guideline were not met for local therapy
and the original 2014 recommendations were developed
with formal exper"""
    # Set these variables to configure the highlighting
    input_pdf_path = "/home/panchojasen/Projects/Watson-Holmes-Lab/data/clinical_guidelines/IDSA/Leishmaniasis.pdf"  # Change this to your input PDF path
    output_pdf_path = "/home/panchojasen/Projects/Watson-Holmes-Lab/data/clinical_guidelines/IDSA/Leishmaniasis_highlighted.pdf"
    texts_to_highlight = ["RESULTS", test]  # Add texts to highlight
    case_sensitive = True  # Set to True for case-sensitive matching
    whole_words = False  # Set to True to match whole words only
    fuzzy_fallback = True  # Enable fuzzy matching fallback
    fuzzy_threshold = 0.8  # Similarity threshold for fuzzy matching
    
    # Uncomment to run simple test
    # simple_highlight_test()
    
    # Advanced test with guideline evidence checker (uncomment to use)
    
    from guideline_evidence_checker import evaluate_claim_with_guidelines
    test_claim_1 = '''
    Liposomal amphotericin B (AmBisome) is an off-label alternative for cutaneous leishmaniasis, 
    typically given intravenously at 3 mg/kg daily on days 1-5 and 10 or 1-7 (total 18-21 mg/kg).
    '''
    test_claim = "What is the recommended dosage regimen of liposomal amphotericin B (AmBisome) for the treatment of cutaneous leishmaniasis according to clinical guidelines?"
    print("🧪 Testing Guideline Evidence Checker...")
    
    # Evaluate the claim
    # result = evaluate_claim_with_guidelines(
    #     user_input=test_claim.strip(),
    #     max_evidence_passages=8,
    #     print_evaluation=True,
    #     service_tier='flex'
    # )
    
    # texts_to_highlight = []
    # for nhighlight_id in result['passage_ids_to_highlight'] +[0]:
    #     print(f"Highlighted passage ID: {nhighlight_id}")
    #     # print(f"Passage text: {result['ranked_passages'][nhighlight_id]}")
    #     print("-----")
    #     passage = result['ranked_passages'][nhighlight_id]
    #     if passage['category'] == 'table':
    #         text_passage = passage['original_table_text'].split('||')
    #         texts_to_highlight.extend(text_passage)
        
    #     if passage['category'] == 'main text chunk':
    #         texts_to_highlight.append(passage['original_text'])
        
    #     else:
    #         texts_to_highlight.append(passage['text'])
    
    texts_to_highlight = ['cutaneous leishmaniasis (CL)',
 'Liposomal amphotericin B',
 'AmBisome',
 'Astellas',
 'IV',
 '3 mg/kg/day on days 1 - 5 and 10 or on days 1 - 7 (total 18 - 21 mg/kg)',
 'Yes, but not for cutaneous leishmaniasis (CL); off- label use',
 'No standard dosage regimens have been established; other regimens have been described in case reports/ series from various settings.',
 'Table 3. Approach to Syndromic Treatment of Leishmaniasis in North America a,b – Syndrome: cutaneous leishmaniasis (CL); Treatment Classification: Empty; Drug/Treatment: Liposomal amphotericin B; Proprietary Name: AmBisome; Source: Astellas; Route of Administration: IV; Regimen: 3 mg/kg/day on days 1 - 5 and 10 or on days 1 - 7 (total 18 - 21 mg/kg); Food and Drug Administration (FDA) Approval and Availability: Yes, but not for cutaneous leishmaniasis (CL); off- label use; Comments: No standard dosage regimens have been established; other regimens have been described in case reports/ series from various settings.',
 'antimoniate. CL, Proprietary Name = Glucantime. CL, Source = Sanofi. CL, Route of Administration = IV, IM (IV preferred\nin North America a ). CL, Regimen = As per Pentostam. CL, FDA Approval and Availability = No; in US, would require investigator- sponsored IND\nprotocol.. CL, Comments = Supplied as 81 mg Sb V /mL. Dilute dose in D5W ( ∼ 50 -\n100 mL) for IV, ∼ 10 - 30- minute infusion.. , Treatment Classification = . , Drug/Treatment = . ,\nProprietary Name = . , Source = via Special Access Program in Canada. , Route of Administration = . , Regimen = . , FDA Approval and Availability = In\nCanada, via Special Access Program. , Comments = . CL, Treatment Classification = . CL, Drug/Treatment = Liposomal amphotericin B. CL,\nProprietary Name = AmBisome. CL, Source = Astellas. CL, Route of Administration = IV. CL, Regimen = 3 mg/kg/day\non days 1 - 5 and 10 or on days 1 - 7 (total 18 - 21 mg/kg). CL, FDA Approval\nand Availability = Yes, but not for CL; off- label use. CL, Comments = No standard dosage regimens have been established; other regimens have been described in\ncase reports/ series from various settings.. CL, Treatment Classification = . CL, Drug/Treatment = Pentamidine isethionate. CL, Proprietary Name =',
 'Liposomal amphotericin B (AmBisome) was approved by the FDA in 1997 for treatment of VL, on the basis of review of Mediterranean L. infantum dose-ranging, open-label treatment studies and case series, comprising 65% of pediatric cases [283, 284]. The FDA analysis found that the response rates among persons who received a total dose of >21 mg/kg or of 18 mg/kg were 100% and 97%, respectively. Data from a large case series of L. donovani -infected persons treated in a very rudimentary Sudanese /uniFB01 eld setting were also provided [285]. The regimen of L-AmB that the FDA approved for treatment of VL in immunocompetent persons (3 mg/kg/day on days 1 -5, 14, and 21; total dose of 21 mg/kg) does not appear to have been used in any of the studies that were reviewed, but it has been shown to be effective in subsequent studies [276, 277]. A number of different dosage regimens have been studied, including regimens with shorter durations of therapy (eg, even just a single infusion) and various total L-AmB doses; the FDA-approved regimen is recommended for persons treated in North America (Table 3).']
    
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
