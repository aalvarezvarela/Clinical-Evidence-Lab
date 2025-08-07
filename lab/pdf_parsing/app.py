"""
Streamlit App: Clinical Guideline NER with med7
=============================================
Upload a PDF *or* paste raw text. The app highlights medication‑related entities
using spaCy's **en_core_med7_trf** model and shows the original document and
annotated text **in full‑width columns** for maximum readability.

Run locally
-----------
```bash
pip install streamlit pymupdf spacy med7 streamlit-pdf-viewer
python -m spacy download en_core_med7_trf
streamlit run streamlit_med7_app.py
```
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import fitz  # PyMuPDF
import streamlit as st
import spacy
from spacy import displacy
from streamlit_pdf_viewer import pdf_viewer  # pdf.js‑based component
from typing import List
import dotenv
import sys

dotenv.load_dotenv()

REPO_PATH = os.getenv("REPO_PATH", ".")
sys.path.append(os.path.join(REPO_PATH))

REPO_PATH = os.getenv("REPO_PATH", ".")

# ---------------------------------------------------------
# gpu_utils.py  – put this near the top of your script
# ---------------------------------------------------------
import gc
import torch
import cupy as cp

def clear_gpu_memory() -> None:
    """
    Frees as much GPU/CPU memory as possible.

    * torch.cuda.empty_cache(): releases un-referenced PyTorch tensors
    * cp.get_default_memory_pool().free_all_blocks(): releases CuPy buffers
    * gc.collect(): triggers the Python garbage collector
    """
    torch.cuda.empty_cache()

    try:
        cp.get_default_memory_pool().free_all_blocks()
        # optional but nice: make sure all kernels are done
        cp.cuda.Device().synchronize()
    except Exception:
        # CuPy not in use / CPU-only box → just ignore
        pass

    gc.collect()

clear_gpu_memory()

# -----------------------------------------------------------------------------
# Streamlit page config & global CSS tweaks
# -----------------------------------------------------------------------------



@st.spinner("🔌 Loading med7 model onto GPU …")
def get_med7():
    
    try:
        spacy.require_gpu(0)          # forces GPU 0 and raises if not available
        return spacy.load("en_core_med7_trf")
    
    except Exception as e:
        st.error(f"Failed to load med7 model: {e}")
        st.info("GPU temporarily unavailable... Loading into CPU. It will take longer to process.")
        spacy.require_cpu()           # fallback to CPU if GPU is not available
        return spacy.load("en_core_med7_trf")


st.set_page_config(page_title="Clinical Guideline NER", layout="wide")

# Stretch the central container to the full browser width
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1rem;
        padding-bottom: 1rem;
        padding-left: 1rem;
        padding-right: 1rem;
        max-width: 100%;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

MAX_CHARS_PER_CHUNK = 25_000  # backend constant
PDF_HEIGHT = 1100  # px – PDF pane height
TEXT_HEIGHT = 1100  # px – annotated pane height (scrollable)

# -----------------------------------------------------------------------------
# Load med7 once (GPU if available)
# -----------------------------------------------------------------------------

# @st.cache_resource(show_spinner="Loading med7 model …")
# def load_med7():
#     spacy.require_gpu()
#     return spacy.load("en_core_med7_trf")

# med7 = load_med7()

# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------

def extract_text_from_pdf_by_blocks(file_bytes: bytes) -> str:
    """Extract block‑wise text from a PDF and preserve paragraph breaks."""
    paragraphs: List[str] = []
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page in doc:
            blocks = page.get_text("blocks")
            page_paragraphs: List[str] = []
            for block in sorted(blocks, key=lambda b: (b[1], b[0])):
                txt = block[4].strip()
                if txt:
                    page_paragraphs.append(txt.replace("\n", " "))
            paragraphs.append("\n\n".join(page_paragraphs))
    return "\n\n".join(paragraphs)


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


def ent_colors(med7) -> dict[str, str]:
    palette = [
        "#e6194B", "#3cb44b", "#ffe119", "#ffd8b1", "#f58231", "#f032e6", "#42d4f4",
    ]
    labels = med7.get_pipe("ner").labels
    return {lbl: palette[i % len(palette)] for i, lbl in enumerate(labels)}


def render_docs_html(docs: List[spacy.tokens.Doc], med7) -> str:
    """Return concatenated displaCy HTML for docs."""
    colors = ent_colors(med7)
    options = {"ents": list(colors.keys()), "colors": colors}
    fragments = [displacy.render(d, style="ent", options=options) for d in docs]
    body = "<br/><hr style='margin:2rem 0'/>".join(fragments)
    return (
        "<div style='padding:1rem; width:100%; box-sizing:border-box; line-height:1.6; font-size:1rem;'>"
        + body + "</div>"
    )

# -----------------------------------------------------------------------------
# Main UI
# -----------------------------------------------------------------------------


def main() -> None:
    # # inside main()
   
    st.title("Clinical Guideline NER with med7 🩺💊")
    st.markdown(
        "Upload a **PDF** *or* paste text, then click **Process document** to see entity highlights."
    )

    col_pdf, col_txt = st.columns(2)
    with col_pdf:
        uploaded_pdf = st.file_uploader("PDF document", type=["pdf"])
        use_sample = st.checkbox("Use sample PDF (Pain Management for In-Office Uterine and Cervical Procedures)", value=False)

    with col_txt:
        pasted_text = st.text_area(
            "…or paste raw text here", height=200, placeholder="Paste plain text …"
        )

    if st.button("Process document", type="primary"):
        med7 = get_med7()
        # --------------------------------------------------------------
        # Gather input
        # --------------------------------------------------------------
        pdf_bytes: bytes | None = None
        if uploaded_pdf is not None:
            pdf_bytes = uploaded_pdf.read()
            with st.spinner("Extracting text from PDF …"):
                raw_text = extract_text_from_pdf_by_blocks(pdf_bytes)
        
        elif use_sample:
            # Load your sample PDF from disk
            sample_path = f"{REPO_PATH}/data/clinical_guidelines/test_guideline.pdf"  # or "samples/sample.pdf"
            with open(sample_path, "rb") as f:
                pdf_bytes = f.read()
            with st.spinner("Extracting text from sample PDF …"):
                raw_text = extract_text_from_pdf_by_blocks(pdf_bytes)
        
        else:
            raw_text = pasted_text.strip()

        if not raw_text:
            st.warning("Please upload a PDF or paste text first.")
            return

        # --------------------------------------------------------------
        # NER processing
        # --------------------------------------------------------------
        chunks = chunk_paragraphs(raw_text)
        docs: List[spacy.tokens.Doc] = []
        for i, chunk in enumerate(chunks, 1):
            with st.spinner(f"Running NER ({i}/{len(chunks)}) …"):
                docs.append(med7(chunk))

        # --------------------------------------------------------------
        # Full‑width side‑by‑side display
        # --------------------------------------------------------------
        pdf_col, text_col = st.columns([4, 8])  # PDF 33%, Text 67%

        with pdf_col:
            st.markdown("#### Original PDF")
            if pdf_bytes is not None:
                pdf_viewer(pdf_bytes, width="100%", height=PDF_HEIGHT)
            else:
                st.info("No PDF uploaded — showing pasted text only.")
                st.markdown(
                    f"<div style='white-space:pre-wrap'>{raw_text}</div>", unsafe_allow_html=True
                )

        with text_col:
            st.markdown("#### Annotated Text")
            scroll_html = (
                f"<div style='height:{TEXT_HEIGHT}px; overflow:auto;'>"
                f"{render_docs_html(docs, med7)}</div>"
            )
            st.markdown(scroll_html, unsafe_allow_html=True)

        # Optional raw text
        with st.expander("Raw extracted text"):
            st.write(raw_text)
        # Clear GPU memory after processing
        del med7        # drop model weights first
        clear_gpu_memory()


if __name__ == "__main__":
    main()
