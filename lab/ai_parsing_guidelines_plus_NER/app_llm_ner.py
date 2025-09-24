import ast
import gc
import io
import json
import os
import sys
import tempfile
from typing import Any, Dict, List, Tuple

import streamlit as st
from dotenv import load_dotenv

# --- Environment and repo path setup ---
load_dotenv()
REPO_PATH = os.getenv("REPO_PATH", "")
sys.path.append(REPO_PATH)

from utils import (
    AtomicRule,
    ClinicalGuidelineDrug,
    ClinicalGuidelineExtraction,
    _to_cell,
    call_med7_api_for_pdf,
    format_ner_drugs,
    get_openai_json_schema,
    pydantic_to_json_schema,
    system_msg,
    user_msg,
)

from src.prompts.Prompt import Prompt
from lab.utils.streamlit_utils import password_gate

password_gate('NER + LLM pdf parsing')

# ---------- Helpers ----------
def docling_markdown_from_pdf_bytes(pdf_bytes: bytes, page_range: Tuple[int, int]) -> str:
    """
    Convert a PDF (bytes) to Markdown using Docling.
    Tries pure in-memory BytesIO first; if unsupported, uses a temp file that is auto-deleted.
    Accepts 1-based inclusive page_range.
    """
    from docling.document_converter import DocumentConverter

    converter = DocumentConverter()
    try:
        bio = io.BytesIO(pdf_bytes)
        result = converter.convert(bio, page_range=page_range)  # some Docling builds accept file-like
        md = result.document.export_to_markdown()
        del result, converter
        gc.collect()  # Proactively free memory

        return md
    except Exception:
        # Fallback: short-lived temp file; not persisted beyond this block
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=True) as tmp:
            tmp.write(pdf_bytes)
            tmp.flush()
            result = converter.convert(tmp.name, page_range=page_range)
            md = result.document.export_to_markdown()
            del result, converter
            gc.collect()  # Proactively free memory
            return md


def _ensure_dict(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    if isinstance(obj, str):
        s = obj
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end != -1 and end > start:
            frag = s[start : end + 1]
            try:
                return json.loads(frag)
            except Exception:
                try:
                    return ast.literal_eval(frag)
                except Exception:
                    pass
    print('error in _ensure_dict')
    print(obj)
    raise ValueError("Could not parse response into a dictionary.")


# ---------- Page config ----------
st.set_page_config(page_title="Clinical Guideline Extractor", layout="wide")
st.title("🧪 Clinical Guideline Extraction App")

if "results" not in st.session_state:
    st.session_state["results"] = {}
if "meta" not in st.session_state:
    st.session_state["meta"] = {}

# ---------- Page Range Selection (1-based inclusive) ----------
st.markdown("**ℹ️ Only 10 pages will be processed.**")
start_page = st.number_input("📄 Select starting page:", min_value=1, value=1, step=1)
# End page inclusive: start + 9 to get exactly 10 pages
page_range = (int(start_page), int(start_page) + 10)

# ---------- Sample or Upload (bytes only) ----------
sample_pdf_path = os.path.abspath(os.path.join(REPO_PATH, "data/clinical_guidelines/Thyroid Carcinoma.pdf"))
use_sample = st.checkbox("📂 Use sample PDF (Thyroid Carcinoma)")

pdf_bytes: bytes | None = None
if use_sample:
    try:
        with open(sample_pdf_path, "rb") as f:
            pdf_bytes = f.read()
        st.success("✅ Using sample PDF: Thyroid Carcinoma.pdf")
    except Exception as e:
        st.error(f"❌ Could not read sample PDF: {e}")
else:
    uploaded_file = st.file_uploader("⬆️ Upload a clinical guideline PDF", type=["pdf"])
    if uploaded_file:
        pdf_bytes = uploaded_file.getvalue()
        st.success(f"✅ PDF uploaded: {uploaded_file.name}")

if not pdf_bytes:
    st.info("📥 Please upload a PDF or select the sample PDF to begin.")
    st.stop()

# ---------- Model Selection ----------
all_models = [
    "gpt-5",
    "gpt-5-mini",
]

selected_models = st.multiselect(
    "🤖 Select models:",
    options=all_models,
    default=["gpt-5"],
    help="Choose which models to use for extraction.",
)

if not selected_models:
    st.warning("⚠️ Please select at least one model.")
    st.stop()

# ---------- Run Button ----------
run_extraction = st.button("🚀 Run Extraction")

if run_extraction:
    # 1) PDF to Markdown with Docling (in-memory)
    try:
        with st.spinner(f"🔄 Converting PDF pages {page_range[0]} to {page_range[1]} to Markdown…"):
            md_text = docling_markdown_from_pdf_bytes(pdf_bytes, page_range=page_range)
            # Proactively free memory/VRAM
            gc.collect()
            try:
                import torch  # type: ignore
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        st.success("📑 PDF converted to Markdown.")
    except Exception as e:
        st.error(f"❌ Error converting PDF: {e}")
        st.stop()

    # 2) NER with med7 API (in-memory)
    try:
        with st.spinner("🧬 Running med7 NER API on PDF…"):
            ner_raw = call_med7_api_for_pdf(pdf_bytes, page_range=page_range)
            formatted_ner_drugs = format_ner_drugs(ner_raw)
        st.success("🟢 NER extraction completed.")
        print("🟢 NER extraction completed.")
    except Exception as e:
        print('❌ Error during med7 API call: ')
        print(e)
        st.error(f"❌ Error during med7 API call: {e}")
        st.stop()

    # Persist meta so UI survives reruns (e.g., after downloads)
    st.session_state["meta"] = {
        "md_text": md_text,
        "ner_raw": ner_raw,
        "formatted_ner_drugs": formatted_ner_drugs,
        "ner_drugs_list": [d.lower() for d in ner_raw.get("drugs", [])],
        "page_range": page_range,
        # We intentionally do NOT persist pdf_bytes in session_state to save memory.
        # If you need it later, you can store it, but be aware of memory usage.
    }

    # 3) LLM calls per model and store results
    results: Dict[str, Dict[str, Any]] = {}
    for model in selected_models:
        prompt = Prompt(system_msg, user_msg)
        try:
            st.info(f"🟢 Running LLM {model} extraction... Might take some minutes")
            print(f"🟢 LLM {model} extraction...")
            llm_resp = get_openai_json_schema(
                prompt,
                md_text,
                ner_drugs=formatted_ner_drugs,
                model=model,
            )
            print('parsing results')
            answer = _ensure_dict(llm_resp)
            st.success("🟢 LLM extraction completed.")
            print("🟢 LLM extraction completed.")
        except Exception as e:
            print('something went off')
            print('❌ MODEL ERROR: ')
            print(e)
            st.error(f"❌ Model call failed for {model}: {e}")
            raise e

        # Merge med7 info into LLM drugs
        try:
            drug_bank_info = ner_raw.get("info", {})
            drug_bank_info = {k.lower(): v for k, v in drug_bank_info.items()}
            complete_answer = json.loads(json.dumps(answer))  # deep copy
            med7_field_names: set[str] = set()
            for i, d in enumerate(complete_answer.get("mentioned_drugs", [])):
                key = str(d.get("drug_name", "")).lower()
                if key and key in drug_bank_info:
                    extra = {k: v for k, v in drug_bank_info[key].items() if k != "name"}
                    med7_field_names.update(extra.keys())
                    complete_answer["mentioned_drugs"][i].update(extra)
        except Exception:
            complete_answer = answer
            med7_field_names = set()

        # Sets for comparison
        ner_set = set(st.session_state["meta"]["ner_drugs_list"])
        llm_set = set(
            [
                d.get("drug_name", "").lower()
                for d in complete_answer.get("mentioned_drugs", [])
                if isinstance(d, dict)
            ]
        )
        llm_only = sorted(llm_set - ner_set)
        ner_only = sorted(ner_set - llm_set)

        results[model] = {
            "complete_answer": complete_answer,
            "llm_only": llm_only,
            "ner_only": ner_only,
            "med7_field_names": sorted(list(med7_field_names)),
        }

    print('Finished all models. NNow storing results in session state.')
    st.session_state["results"] = results

# -------- Rendering (from state so UI doesn't vanish on reruns/downloads) --------
if st.session_state.get("results"):
    ner_drugs = st.session_state["meta"].get("ner_drugs_list", [])

    st.markdown("## Extraction Results")

    for model, pack in st.session_state["results"].items():
        try:
            st.markdown(f"### Model: {model}")
            complete_answer = pack.get("complete_answer", {}) or {}
            med7_fields = pack.get("med7_field_names", []) or []
            llm_only = pack.get("llm_only", []) or []
            ner_only = pack.get("ner_only", []) or []

            cols = st.columns(2)
            with cols[0]:
                st.markdown("**LLM, not in NER**")
                st.code("\n".join(llm_only) if llm_only else "None")
            with cols[1]:
                st.markdown("**NER, not in LLM**")
                st.code("\n".join(ner_only) if ner_only else "None")

            # Table: ensure order -> drug_name, NER/meta flags, med7 fields, then the rest
            import pandas as pd

            drug_fields = list(ClinicalGuidelineDrug.model_fields.keys())

            ner_flag_candidates = [
                "identified_by_NER",
                "correctly_identified_by_NER",
            ]

            priority = ["drug_name"]
            priority += [
                f
                for f in ner_flag_candidates
                if f in drug_fields or any(isinstance(d, dict) and f in d for d in complete_answer.get("mentioned_drugs", []))
            ]
            priority += med7_fields  # med7 info right after drug name + flags

            remaining = [f for f in drug_fields if f not in priority]
            ordered_cols = priority + remaining + ["llm_model"]

            # Build rows
            rows: List[Dict[str, Any]] = []
            for d in complete_answer.get("mentioned_drugs", []):
                if not isinstance(d, dict):
                    continue
                row: Dict[str, Any] = {}
                for f in drug_fields:
                    row[f] = _to_cell(d.get(f, None))
                for f in med7_fields:
                    if f in d:
                        row[f] = _to_cell(d.get(f))
                row["llm_model"] = model
                rows.append(row)

            if rows:
                try:
                    df = pd.DataFrame(rows)

                    # Reorder columns
                    extras = [c for c in df.columns if c not in ordered_cols]
                    df = df[[c for c in ordered_cols if c in df.columns] + extras]

                    # Normalize common boolean-like columns to pandas nullable boolean
                    for col in ["identified_by_NER", "correctly_identified_by_NER"]:
                        if col in df.columns:
                            df[col] = (
                                df[col]
                                .replace({"": pd.NA, "true": True, "false": False, "True": True, "False": False})
                                .astype("boolean")
                            )

                    # Optional: convert lists/dicts to JSON strings for Arrow
                    def _clean_obj(v):
                        if v == "":
                            return pd.NA
                        if isinstance(v, (list, dict)):
                            try:
                                return json.dumps(v, ensure_ascii=False)
                            except Exception:
                                return str(v)
                        return v

                    for c in df.columns:
                        if df[c].dtype == "object":
                            df[c] = df[c].map(_clean_obj)

                    st.dataframe(df, use_container_width=True)
                except Exception as e:
                    print(f"❌ Error rendering DataFrame for model {model}: {e}")
                    print(df)
                    st.error(f"Failed to render DataFrame for model {model}. See details below.")
                    st.exception(e)
            else:
                st.info("No drugs found in the extraction.")

            with st.expander("Full merged JSON"):
                try:
                    st.json(complete_answer)
                except Exception as e:
                    print(f"❌ Error displaying JSON: {e}")
                    st.error("Failed to display JSON.")
                    st.exception(e)

            try:
                st.download_button(
                    label=f"Download JSON for {model}",
                    file_name=f"extraction_{model}.json",
                    mime="application/json",
                    data=json.dumps(complete_answer, ensure_ascii=False, indent=2),
                    key=f"download_{model}",
                )
            except Exception as e:
                print(f"❌ Failed to create download for {model}: {e}")
                st.error(f"Failed to create download for {model}.")
                st.exception(e)

        except Exception as e:
            # Catch any unexpected error in this model block so the loop continues
            print(f"❌ Unexpected error while rendering results for {model}: {e}")
            st.error(f"Unexpected error while rendering results for {model}.")
            st.exception(e)

    st.markdown("\n")
    st.caption("Upload a new PDF or change the page range to update the results.")