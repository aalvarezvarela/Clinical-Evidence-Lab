import streamlit as st
import ast
import os
import tempfile
from dotenv import load_dotenv
from utils import system_msg, user_msg, get_openai_json_schema

# Load environment variables
load_dotenv()

REPO_PATH = os.getenv("REPO_PATH")


import sys
sys.path.append(REPO_PATH)
from src.prompts.Prompt import Prompt

st.set_page_config(page_title="Clinical Guideline Extractor", layout="wide")
st.title("Clinical Guideline Extraction App")


# --- Sample PDF Option ---
use_sample = st.checkbox("Use sample PDF from computer")
sample_pdf_path = f"{REPO_PATH}/data/clinical_guidelines/test_guideline.pdf"

pdf_path = None
if use_sample:
    pdf_path = os.path.abspath(sample_pdf_path)
    st.success(f"Using sample PDF: {pdf_path}")
else:
    uploaded_file = st.file_uploader("Upload a clinical guideline PDF", type=["pdf"])
    if uploaded_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.read())
            pdf_path = tmp_file.name
        st.success(f"PDF uploaded: {uploaded_file.name}")


if not pdf_path:
    st.info("Please upload a PDF or select the sample PDF to begin.")
    st.stop()

# --- Model Selection ---
all_models = [
    "deepseek-chat",
    "gpt-5",
    "deepseek-reasoner",
    "gpt-4.1-2025-04-14",
    "o3"
]

with st.container():
    st.markdown("<style>.small-select label, .small-select div {font-size: 14px !important;}</style>", unsafe_allow_html=True)
    selected_models = st.multiselect(
        "Select models:",
        options=all_models,
        default=["deepseek-chat"],
        key="model_select",
        help="Choose which models to use for extraction.",
        # No direct size param, but we can style with CSS
    )

if not selected_models:
    st.warning("Please select at least one model.")
    st.stop()

# --- Run Button ---
run_extraction = st.button("Run Extraction")

if run_extraction:
    # --- PDF to Markdown Conversion ---
    try:
        with st.spinner("Converting PDF to Markdown... Might take a minute or two."):
            from docling.document_converter import DocumentConverter
            converter = DocumentConverter()
            result = converter.convert(pdf_path, page_range=(1,5))
            md_text = result.document.export_to_markdown()
    except Exception as e:
        st.error(f"Error converting PDF: {e}")
        st.stop()

    st.markdown("## Extraction Results")
    cols = st.columns(len(selected_models))

    for i, model in enumerate(selected_models):
        with cols[i]:
            st.markdown(f"### {model}")
            prompt = Prompt(system_msg, user_msg)
            with st.spinner(f"Extracting with {model}..."):
                try:
                    answer = get_openai_json_schema(prompt, md_text, model=model)
                    # Parse JSON from answer
                    import json
                    import pandas as pd
                    start = answer.find('{')
                    end = answer.rfind('}')
                    parsed = None
                    if start != -1 and end != -1 and end > start:
                        try:
                            try:
                                parsed = json.loads(answer[start:end+1])
                            except Exception as e:
                                parsed = ast.literal_eval(answer[start:end+1])
                          
                            # --- Fill missing fields with empty values ---
                            # Get all fields from ClinicalGuidelineDrug and ClinicalGuidelineExtraction
                            from utils import ClinicalGuidelineDrug, ClinicalGuidelineExtraction
                            drug_fields = list(ClinicalGuidelineDrug.model_fields.keys())
                            extraction_fields = list(ClinicalGuidelineExtraction.model_fields.keys())
                            # Fill missing fields in extraction
                            for field in extraction_fields:
                                if field not in parsed:
                                    parsed[field] = ""
                            # Fill missing fields in each drug
                            drugs = parsed.get("mentioned_drugs", [])
                            filled_drugs = []
                            for drug in drugs:
                                filled_drug = {f: drug.get(f, "") for f in drug_fields}
                                filled_drugs.append(filled_drug)
                            # Create DataFrame
                            df = pd.DataFrame(filled_drugs)
                            st.dataframe(df, use_container_width=True)
                        
                        except Exception as e:
                            st.warning(f"Could not parse JSON or create table: {e}")
                
                except Exception as e:
                    st.error(f"Error with {model}: {e}")

    st.markdown("---")
    st.caption("Upload a new PDF to update the results.")
