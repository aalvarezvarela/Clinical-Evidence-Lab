"""
Streamlit App: Clinical Guideline NER with med7
=============================================
Upload a PDF **or** paste raw text, and highlight medication‑related entities using the
`en_core_med7_trf` spaCy model.

Quick start
-----------
```bash
pip install streamlit pymupdf spacy med7
python -m spacy download en_core_med7_trf
streamlit run streamlit_med7_app.py
```
"""

from __future__ import annotations

import fitz  # PyMuPDF
import streamlit as st
import spacy
from spacy import displacy
from typing import List

# -----------------------------------------------------------------------------
# Streamlit page config & constants
# -----------------------------------------------------------------------------

st.set_page_config(page_title="Clinical Guideline NER", layout="wide")
MAX_CHARS_PER_CHUNK = 25_000  # backend constant (not user‑configurable)

# -----------------------------------------------------------------------------
# Load med7 ONCE at startup (GPU if available)
# -----------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading med7 model …")
def load_med7():
    """Return a cached med7 model; prefers GPU if present."""
    spacy.prefer_gpu()
    return spacy.load("en_core_med7_trf")

nlp = load_med7()  # ← model is initialised before any user interaction

# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------

def extract_text_from_pdf_by_blocks(file_bytes: bytes) -> str:
    """Extract text block‑wise from a PDF and return it as a single string."""
    all_text: List[str] = []
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page in doc:
            blocks = page.get_text("blocks")
            page_paragraphs: List[str] = []
            for block in sorted(blocks, key=lambda b: (b[1], b[0])):  # top‑down, left‑right
                text = block[4].strip()
                if text:
                    clean_text = text.replace("\n", " ")
                    page_paragraphs.append(clean_text)
            all_text.append("\n\n".join(page_paragraphs))
    return "\n\n".join(all_text)


def chunk_paragraphs_by_char_limit(text: str, *, max_characters: int = MAX_CHARS_PER_CHUNK) -> List[str]:
    """Split *text* into chunks no longer than *max_characters* while preserving paragraphs."""
    paragraphs = text.split("\n\n")
    chunks, current_chunk = [], []
    current_len = 0

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        para_len = len(para) + 2  # account for the '\n\n' separator
        if current_len + para_len > max_characters and current_chunk:
            chunks.append("\n\n".join(current_chunk))
            current_chunk, current_len = [para], para_len
        else:
            current_chunk.append(para)
            current_len += para_len

    if current_chunk:
        chunks.append("\n\n".join(current_chunk))
    return chunks


def get_ent_colors() -> dict[str, str]:
    """Return a consistent colour map for the model's entity labels."""
    palette = [
        "#e6194B", "#3cb44b", "#ffe119", "#ffd8b1", "#f58231", "#f032e6", "#42d4f4",
    ]
    labels = nlp.get_pipe("ner").labels
    return {label: palette[i % len(palette)] for i, label in enumerate(labels)}


def render_docs_html(docs: List[spacy.tokens.Doc], color_map: dict[str, str]) -> str:
    """Concatenate displaCy HTML for *docs* into a single block."""
    options = {"ents": list(color_map.keys()), "colors": color_map}
    html_parts = [displacy.render(doc, style="ent", options=options) for doc in docs]
    joined_html = "<br/><hr style='margin:2rem 0'/>".join(html_parts)
    return f"<div style='padding:1rem'>{joined_html}</div>"

# -----------------------------------------------------------------------------
# Main UI
# -----------------------------------------------------------------------------

def main() -> None:
    st.title("Clinical Guideline NER with med7 🩺💊")
    st.markdown(
        "Upload a **PDF** *or* paste text below, then click **Process document** to see "
        "medication‑related entities highlighted."
    )

    col_pdf, col_text = st.columns(2)
    with col_pdf:
        pdf_file = st.file_uploader("PDF document", type=["pdf"])
    with col_text:
        text_input = st.text_area("…or paste raw text here", height=200, placeholder="Paste plain text …")

    if st.button("Process document", type="primary"):
        # ------------------------------------------------------------------
        # Input handling
        # ------------------------------------------------------------------
        if pdf_file is not None:
            with st.spinner("Extracting text from PDF …"):
                raw_text = extract_text_from_pdf_by_blocks(pdf_file.read())
        else:
            raw_text = text_input.strip()

        if not raw_text:
            st.warning("Please upload a PDF or paste some text first.")
            return

        # ------------------------------------------------------------------
        # Chunking & NER
        # ------------------------------------------------------------------
        chunks = chunk_paragraphs_by_char_limit(raw_text)
        docs: List[spacy.tokens.Doc] = []
        for idx, chunk in enumerate(chunks, start=1):
            with st.spinner(f"Running NER ({idx}/{len(chunks)}) …"):
                docs.append(nlp(chunk))

        # ------------------------------------------------------------------
        # Display results (single full‑width block)
        # ------------------------------------------------------------------
        color_map = get_ent_colors()
        st.markdown("### Results")
        st.components.v1.html(render_docs_html(docs, color_map), height=600, scrolling=True)

        with st.expander("Raw text"):
            st.write(raw_text)


if __name__ == "__main__":
    main()
