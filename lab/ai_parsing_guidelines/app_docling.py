import os
import sys
import tempfile
import streamlit as st
from dotenv import load_dotenv

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions, TableStructureOptions, TableFormerMode,
)

os.environ["CUDA_VISIBLE_DEVICES"] = "0"


# Load environment variables
load_dotenv()
REPO_PATH = os.getenv("REPO_PATH", "")

# Make repo modules importable for password gate
if REPO_PATH and REPO_PATH not in sys.path:
    sys.path.append(REPO_PATH)

from lab.utils.streamlit_utils import password_gate  

APP_NAME = "Clinical Guideline Markdown Viewer"
password_gate(title=APP_NAME)

st.set_page_config(page_title=APP_NAME, layout="wide")
st.title(APP_NAME)

# Keep markdown text across reruns
if "md_text" not in st.session_state:
    st.session_state.md_text = None

# Source PDF: sample or upload
use_sample = st.checkbox("Use sample PDF (Thyroid Carcinoma)")
pdf_path = None

if use_sample:
    if not REPO_PATH:
        st.error("REPO_PATH is not set. Cannot locate sample PDF.")
        st.stop()
    sample_pdf_path = os.path.join(REPO_PATH, "data/clinical_guidelines/Thyroid Carcinoma.pdf")
    if not os.path.exists(sample_pdf_path):
        st.error(f"Sample PDF not found at: {sample_pdf_path}")
        st.stop()
    pdf_path = os.path.abspath(sample_pdf_path)
    st.success("Using sample PDF: Thyroid Carcinoma Clinical Guideline")
else:
    uploaded_file = st.file_uploader("Upload a clinical guideline PDF", type=["pdf"])
    if uploaded_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.read())
            pdf_path = tmp_file.name
        st.success(f"PDF uploaded: {uploaded_file.name}")

if not pdf_path:
    st.info("Please upload a PDF or select the sample PDF to continue.")
    st.stop()

# Run conversion
run = st.button("Run")

pipeline_options = PdfPipelineOptions(
    do_table_structure=True,
    # For scanned PDFs only; keep False for programmatic PDFs
    do_ocr=False
)

# Table extraction accuracy settings
pipeline_options.table_structure_options = TableStructureOptions(
    mode=TableFormerMode.ACCURATE,     # most accurate table model
    do_cell_matching=False              # map structure back to PDF cells
)


converter = DocumentConverter(
    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
)

if run:
    try:
        with st.spinner("Converting entire PDF to Markdown..."):
            result = converter.convert(pdf_path)  # full document
            st.session_state.md_text = result.document.export_to_markdown()
    
    except Exception as e:
        st.error(f"Error converting PDF: {e}")
        st.stop()

# Show output (persists across reruns thanks to session_state)
if st.session_state.md_text:
    st.subheader("Markdown output")
    render_option = st.radio(
        "Display mode:",
        ["Rendered Markdown", "Raw Markdown"],
        horizontal=True,
        key="display_mode"
    )
    if render_option == "Rendered Markdown":
        st.markdown(st.session_state.md_text, unsafe_allow_html=True)
    else:
        st.code(st.session_state.md_text, language="markdown")
else:
    st.info("Click Run to convert and display the PDF.")


result = converter.convert(pdf_path)