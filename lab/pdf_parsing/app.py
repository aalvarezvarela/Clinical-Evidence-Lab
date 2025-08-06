"""
Streamlit App: Clinical Guideline NER with med7
=============================================
Upload a PDF *or* paste raw text. The app highlights medication‑related entities
using spaCy's **en_core_med7_trf** model.

Run locally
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
MAX_CHARS_PER_CHUNK = 25_000  # backend constant

# -----------------------------------------------------------------------------
# Load med7 ONCE at startup (GPU if available)
# -----------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading med7 model …")
def load_med7():
    spacy.prefer_gpu()
    return spacy.load("en_core_med7_trf")

nlp = load_med7()

# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------

def extract_text_from_pdf_by_blocks(file_bytes: bytes) -> str:
    """Extract block‑wise text from a PDF."""
    all_text: List[str] = []
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page in doc:
            blocks = page.get_text("blocks")
            page_paragraphs: List[str] = []
            for block in sorted(blocks, key=lambda b: (b[1], b[0])):
                txt = block[4].strip()
                if txt:
                    page_paragraphs.append(txt.replace("\n", " "))
            all_text.append("\n\n".join(page_paragraphs))
    return "\n\n".join(all_text)


def chunk_paragraphs(text: str, *, max_chars: int = MAX_CHARS_PER_CHUNK) -> List[str]:
    paras = text.split("\n\n")
    chunks, current, length = [], [], 0
    for p in paras:
        p = p.strip()
        if not p:
            continue
        p_len = len(p) + 2
        if length + p_len > max_chars and current:
            chunks.append("\n\n".join(current))
            current, length = [p], p_len
        else:
            current.append(p)
            length += p_len
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def ent_colors() -> dict[str, str]:
    palette = ["#e6194B", "#3cb44b", "#ffe119", "#ffd8b1", "#f58231", "#f032e6", "#42d4f4"]
    labels = nlp.get_pipe("ner").labels
    return {lbl: palette[i % len(palette)] for i, lbl in enumerate(labels)}


def render_docs_html(docs: List[spacy.tokens.Doc]) -> str:
    """Return concatenated displaCy HTML for a list of docs (full‑width container)."""
    colors = ent_colors()
    options = {"ents": list(colors.keys()), "colors": colors}
    fragments = [displacy.render(d, style="ent", options=options) for d in docs]
    body = "<br/><hr style='margin:2rem 0'/>".join(fragments)
    # Wrap to guarantee full‑width but avoid overriding displaCy's own inline styles.
    return f"<div style='padding:1rem; width:100%; box-sizing:border-box;'>{body}</div>"

# -----------------------------------------------------------------------------
# Main UI
# -----------------------------------------------------------------------------

def main() -> None:
    st.title("Clinical Guideline NER with med7 🩺💊")
    st.markdown(
        "Upload a **PDF** *or* paste text, then click **Process document** to see entities highlighted."
    )

    col_pdf, col_txt = st.columns(2)
    with col_pdf:
        pdf_file = st.file_uploader("PDF document", type=["pdf"])
    with col_txt:
        pasted_text = st.text_area("…or paste raw text here", height=200, placeholder="Paste plain text …")

    if st.button("Process document", type="primary"):
        # ------------------------------------------------------------------
        # Gather input
        # ------------------------------------------------------------------
        if pdf_file is not None:
            with st.spinner("Extracting text from PDF …"):
                raw_text = extract_text_from_pdf_by_blocks(pdf_file.read())
        else:
            raw_text = pasted_text.strip()

        if not raw_text:
            st.warning("Please upload a PDF or paste text first.")
            return

        # ------------------------------------------------------------------
        # NER processing
        # ------------------------------------------------------------------
        chunks = chunk_paragraphs(raw_text)
        docs: List[spacy.tokens.Doc] = []
        for i, chunk in enumerate(chunks, 1):
            with st.spinner(f"Running NER ({i}/{len(chunks)}) …"):
                docs.append(nlp(chunk))

        # ------------------------------------------------------------------
                # ------------------------------------------------------------------
                # ------------------------------------------------------------------
        # Display results inline (page scrolls naturally)
        # ------------------------------------------------------------------
        st.markdown("### Results")
        st.markdown(render_docs_html(docs), unsafe_allow_html=True)

        with st.expander("Raw text"):
            st.write(raw_text)


if __name__ == "__main__":
    main()
