import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import streamlit as st
from dotenv import load_dotenv

from evaluate_reasoning_engine_main import _load_pipeline_config, run_drug_substitution_pipeline
from src.clinical_guideline_vector_search.pdf_processing.pdf_highlighter import extract_texts_from_pipeline_result, highlight_text_in_pdf_to_bytes
from src.clinical_guideline_vector_search.pdf_processing.pdf_path_mapping import build_pdf_path_mapping, resolve_pdf_path
from src.utils.streamlit_utils import password_gate
try:
    from streamlit_pdf_viewer import pdf_viewer

    HAS_PDF_VIEWER = True
except Exception:
    HAS_PDF_VIEWER = False


load_dotenv()
REPO_PATH = os.getenv("REPO_PATH", str(Path(__file__).resolve().parents[2]))
GUIDELINES_DIR = f"{REPO_PATH}/data/clinical_guidelines"


st.set_page_config(
    page_title="Drug Substitution Reasoning Engine",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=IBM+Plex+Mono:wght@400;500&display=swap');
        :root {
            --bg: #f4f8f7;
            --card: #ffffff;
            --ink: #112320;
            --muted: #4b615c;
            --accent: #0d7a61;
            --accent-soft: #d7efe7;
            --warn: #b1472f;
        }
        .stApp {
            background: radial-gradient(circle at 8% 8%, #e0f5ee 0, #f4f8f7 45%);
            color: var(--ink);
            font-family: "Space Grotesk", sans-serif;
        }
        h1, h2, h3, .stMarkdown p {
            color: var(--ink);
        }
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 1.3rem;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f2f2b 0%, #173b35 100%);
        }
        [data-testid="stSidebar"] * {
            color: #e9f4f2;
        }
        .app-card {
            background: var(--card);
            border: 1px solid #d6e5e1;
            border-radius: 14px;
            padding: 14px 16px;
            margin-bottom: 0.7rem;
            box-shadow: 0 8px 24px rgba(17, 35, 32, 0.06);
        }
        .rank-card {
            background: #f8fbfa;
            border: 1px solid #d7e6e1;
            border-radius: 14px;
            padding: 14px 16px;
            margin-bottom: 12px;
            box-shadow: 0 6px 14px rgba(16, 47, 43, 0.06);
        }
        .rank-title {
            font-weight: 700;
            color: #0f2f2b;
            font-size: 1.35rem;
            margin-bottom: 7px;
        }
        .rank-meta {
            color: #2a4a44;
            font-size: 1.02rem;
            margin-bottom: 6px;
        }
        .rank-rationale {
            margin-top: 10px;
            background: #ffffff;
            border-left: 4px solid #0d7a61;
            border-radius: 10px;
            padding: 10px 12px;
            color: #132b27;
            font-size: 1.05rem;
            line-height: 1.6;
        }
        .rank-rationale-label {
            font-size: 0.82rem;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: #0d7a61;
            font-weight: 700;
            margin-bottom: 4px;
        }
        .rank-strong {
            background: linear-gradient(90deg, #e8f7ef 0%, #f5fbf8 100%);
            border: 1px solid #9bd3b5;
        }
        .rank-pill {
            display: inline-block;
            font-size: 0.86rem;
            font-weight: 700;
            border-radius: 999px;
            padding: 3px 10px;
            margin-left: 8px;
            vertical-align: middle;
        }
        .rank-pill-green {
            background: #dff4e8;
            color: #0b6a4b;
            border: 1px solid #8fceaf;
        }
        .rank-pill-blue {
            background: #e6f1ff;
            color: #144c8a;
            border: 1px solid #a8c6eb;
        }
        .rank-pill-amber {
            background: #fff3de;
            color: #7b5400;
            border: 1px solid #e8c98b;
        }
        .mono {
            font-family: "IBM Plex Mono", monospace;
        }
        /* Ensure option panel fields have black text on white controls */
        div[data-baseweb="select"] > div {
            background: #ffffff !important;
            color: #111111 !important;
        }
        div[data-baseweb="select"] span {
            color: #111111 !important;
        }
        /* Opened select menu items (portal) */
        div[role="listbox"] *,
        ul[role="listbox"] *,
        li[role="option"] *,
        div[role="option"] * {
            color: #111111 !important;
        }
        div[data-baseweb="base-input"] > div,
        div[data-baseweb="base-input"] input,
        .stTextInput input,
        .stNumberInput input,
        .stTextArea textarea {
            background: #ffffff !important;
            color: #111111 !important;
            -webkit-text-fill-color: #111111 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _pdf_key(pdf_bytes: bytes) -> str:
    return f"pdf_{hashlib.md5(pdf_bytes[:4096]).hexdigest()}_{len(pdf_bytes)}"


def _format_payload_summary(payload: Dict[str, Any]) -> Dict[str, Any]:
    params = (payload.get("responseMetadata") or {}).get("params") or {}
    patient = params.get("patient") or {}
    return {
        "drug": params.get("drugName", "Unknown"),
        "target_condition": ", ".join(params.get("targetCondition") or []) or "Unknown",
        "age": patient.get("age", "N/A"),
        "sex": patient.get("sex", "N/A"),
        "country": patient.get("country", "N/A"),
    }


def _extract_patient_info(payload: Dict[str, Any]) -> Dict[str, Any]:
    params = (payload.get("responseMetadata") or {}).get("params") or {}
    patient = params.get("patient") or {}
    return {
        "age": patient.get("age", "N/A"),
        "sex": patient.get("sex", "N/A"),
        "country": patient.get("country", "N/A"),
        "conditions": patient.get("conditions") or [],
        "medications": patient.get("medications") or [],
        "allergies": patient.get("allergies") or [],
        "route_restrictions": patient.get("routeRestrictions") or [],
        "target_condition": params.get("targetCondition") or [],
        "drug_name": params.get("drugName", "Unknown"),
    }


def _collect_passage_ids(ranking_result: Dict[str, Any], selected_indices: Sequence[int]) -> List[int]:
    out = set()
    ranked = ranking_result.get("ranked_alternatives", []) or []
    for idx in selected_indices:
        if idx < 0 or idx >= len(ranked):
            continue
        ids = ranked[idx].get("passage_ids_used", []) or []
        for pid in ids:
            try:
                out.add(int(pid))
            except (TypeError, ValueError):
                continue
    return sorted(out)


def _build_highlighted_pdfs(
    pipeline_result: Dict[str, Any],
    selected_passage_ids: Sequence[int],
    guidelines_dir: str,
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    path_mapping, _ = build_pdf_path_mapping(guidelines_dir)
    passages = extract_texts_from_pipeline_result(pipeline_result, passage_ids=selected_passage_ids)

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for passage in passages:
        pdf_name = str(passage.get("pdf_name") or "").strip()
        if not pdf_name:
            continue
        grouped.setdefault(pdf_name, []).append(passage)

    highlighted: Dict[str, Dict[str, Any]] = {}
    unresolved: List[str] = []
    for pdf_name, pdf_passages in grouped.items():
        pdf_path = resolve_pdf_path(pdf_name, path_mapping)
        if not pdf_path:
            unresolved.append(pdf_name)
            continue
        pdf_bytes, count = highlight_text_in_pdf_to_bytes(
            input_pdf_path=pdf_path,
            passages_to_highlight=pdf_passages,
            case_sensitive=True,
            whole_words=False,
            fuzzy_fallback=True,
            fuzzy_threshold=0.8,
            character_limit=3,
        )
        highlighted[pdf_name] = {
            "bytes": pdf_bytes,
            "highlight_count": count,
            "passage_count": len(pdf_passages),
            "path": pdf_path,
        }
    return highlighted, unresolved


def _run_pipeline(
    uploaded_file_bytes: bytes,
    settings: Dict[str, Any],
    progress_callback: Callable[[str, float], None] | None = None,
) -> Dict[str, Any]:
    with tempfile.NamedTemporaryFile(mode="wb", suffix=".json", delete=False) as tmp:
        tmp.write(uploaded_file_bytes)
        tmp_path = tmp.name
    try:
        return run_drug_substitution_pipeline(
            payload_path=tmp_path,
            chroma_name=settings["chroma_name"],
            model_id=settings["model_id"],
            top_n_pdfs=settings["top_n_pdfs"],
            detail_top_k=settings["detail_top_k"],
            max_evidence_passages=settings["max_evidence_passages"],
            evaluation_max_evidence_passages=settings["evaluation_max_evidence_passages"],
            reranker_device=settings["reranker_device"],
            reranker_model=settings["reranker_model"],
            inference_model=settings["inference_model"],
            service_tier=settings["service_tier"],
            verbose=0,
            print_messages=False,
            repo_path=REPO_PATH,
            progress_callback=progress_callback,
        )
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

password_gate(title="Clinical Guideline Engine")

_inject_styles()
st.title("Clinical Guideline Engine: JSON Upload + PDF Evidence Highlights")
st.caption("Runs the clinical guideline pipeline and generates highlighted guideline PDFs from evidence passages used by ranked alternatives.")
cfg = _load_pipeline_config()

if "pipeline_result" not in st.session_state:
    st.session_state.pipeline_result = None
if "payload_summary" not in st.session_state:
    st.session_state.payload_summary = None
if "highlighted_pdfs" not in st.session_state:
    st.session_state.highlighted_pdfs = {}
if "unresolved_pdfs" not in st.session_state:
    st.session_state.unresolved_pdfs = []
if "reference_highlight_cache" not in st.session_state:
    st.session_state.reference_highlight_cache = {}
if "payload_raw" not in st.session_state:
    st.session_state.payload_raw = None


with st.sidebar:
    st.header("Options")
    service_tier_default = cfg.get("service_tier", "flex")
    service_tier = st.selectbox(
        "Service tier",
        options=["flex", "default"],
        index=0 if service_tier_default == "flex" else 1,
    )

st.markdown('<div class="app-card">', unsafe_allow_html=True)
uploaded = st.file_uploader("Upload patient JSON payload", type=["json"])
run_btn = st.button("Run Clinical Guideline Pipeline", type="primary")
st.markdown("</div>", unsafe_allow_html=True)


if run_btn:
    if uploaded is None:
        st.error("Upload a JSON payload first.")
    else:
        try:
            raw_bytes = uploaded.getvalue()
            payload = json.loads(raw_bytes.decode("utf-8"))
            settings = {
                "chroma_name": cfg["chroma_name"],
                "model_id": cfg["model_id"],
                "top_n_pdfs": cfg["top_n_pdfs"],
                "detail_top_k": cfg["detail_top_k"],
                "max_evidence_passages": cfg["max_evidence_passages"],
                "evaluation_max_evidence_passages": cfg["evaluation_max_evidence_passages"],
                "reranker_device": cfg["reranker_device"],
                "reranker_model": cfg["reranker_model"],
                "inference_model": cfg["inference_model"],
                "service_tier": service_tier,
            }
            start_time = time.time()
            with st.status("Running clinical guideline pipeline...", expanded=True) as status_box:
                print('Starting Case')
                stage_text = st.empty()
                progress_bar = st.progress(0)

                def _update_progress(stage: str, progress: float) -> None:
                    progress_pct = int(max(0, min(100, round(progress * 100))))
                    stage_text.markdown(f"**Current stage:** {stage}")
                    progress_bar.progress(progress_pct, text=f"{progress_pct}%")

                _update_progress("Preparing pipeline run", 0.01)
                result = _run_pipeline(raw_bytes, settings, progress_callback=_update_progress)
                elapsed = time.time() - start_time
                _update_progress("Finalizing output", 1.0)
                status_box.update(
                    label=f"Pipeline completed in {elapsed:.1f}s",
                    state="complete",
                    expanded=False,
                )
            st.session_state.pipeline_result = result
            st.session_state.payload_summary = _format_payload_summary(payload)
            st.session_state.payload_raw = payload
            st.session_state.highlighted_pdfs = {}
            st.session_state.unresolved_pdfs = []
            st.session_state.reference_highlight_cache = {}
            st.success("Pipeline finished.")
        
        except Exception as exc:
            st.error(f"Pipeline failed: {exc}")


if st.session_state.pipeline_result:
    pipeline_result = st.session_state.pipeline_result
    ranking_result = pipeline_result.get("ranking_result", {}) or {}
    ranked_alternatives = ranking_result.get("ranked_alternatives", []) or []
    ranked_passages = pipeline_result.get("ranked_passages", {}) or {}

    patient_info = _extract_patient_info(st.session_state.payload_raw or {})
    st.markdown('<div class="app-card">', unsafe_allow_html=True)
    st.subheader("Patient Information")
    pcol1, pcol2, pcol3 = st.columns(3)
    pcol1.metric("Age", patient_info.get("age", "N/A"))
    pcol2.metric("Sex", patient_info.get("sex", "N/A"))
    pcol3.metric("Country", patient_info.get("country", "N/A"))
    st.markdown(
        f"**Drug to replace:** `{patient_info.get('drug_name', 'Unknown')}`  \n"
        f"**Target condition:** `{', '.join(patient_info.get('target_condition', [])) or 'Unknown'}`"
    )
    st.markdown(f"**Conditions:** {', '.join(patient_info.get('conditions', [])) or 'None'}")
    st.markdown(f"**Current medications:** {', '.join(patient_info.get('medications', [])) or 'None'}")
    st.markdown(f"**Allergies:** {', '.join(patient_info.get('allergies', [])) or 'None'}")
    st.markdown(f"**Route restrictions:** {', '.join(patient_info.get('route_restrictions', [])) or 'None'}")
    st.markdown("</div>", unsafe_allow_html=True)

    summary = st.session_state.payload_summary or {}
    top_cards = st.columns(4)
    top_cards[0].metric("Drug", summary.get("drug", "Unknown"))
    top_cards[1].metric("Target Condition", summary.get("target_condition", "Unknown"))
    top_cards[2].metric("Retrieved Passages", len(ranked_passages))
    top_cards[3].metric("Ranked Alternatives", len(ranked_alternatives))

    st.markdown('<div class="app-card">', unsafe_allow_html=True)
    st.subheader("Ranked Alternatives")
    if ranked_alternatives:
        for i, alt in enumerate(ranked_alternatives):
            drug_name = alt.get("drug_name", "Unknown")
            group = str(alt.get("group", "unknown"))
            support = str(alt.get("support", "unknown"))
            passage_ids_used = [str(x) for x in alt.get("passage_ids_used", [])]
            rationale = alt.get("rationale", "")
            flagged_because = alt.get("flagged_because")
            line_of_therapy = str(alt.get("line_of_therapy", "unknown"))
            line_source = str(alt.get("line_of_therapy_source", "inferred"))
            label_status = str(alt.get("label_status", "unknown"))
            label_source = str(alt.get("label_status_source", "inferred"))

            is_strong_accept = group.lower() == "accepted" or "strong" in support.lower()
            card_class = "rank-card rank-strong" if is_strong_accept else "rank-card"
            strong_pill = '<span class="rank-pill rank-pill-green">Strong / Accepted</span>' if is_strong_accept else ""
            flagged_line = f'<div class="rank-meta"><b>Flagged because:</b> {flagged_because}</div>' if flagged_because else ""
            line_pill_class = "rank-pill-blue" if line_source == "guideline" else "rank-pill-amber"
            label_pill_class = "rank-pill-blue" if label_source == "guideline" else "rank-pill-amber"
            st.markdown(
                f"""
                <div class="{card_class}">
                  <div class="rank-title">#{i + 1} {drug_name} {strong_pill}</div>
                  <div class="rank-meta"><b>Group:</b> {group} | <b>Support:</b> {support}</div>
                  <div class="rank-meta">
                    <b>Line of therapy:</b> {line_of_therapy}
                    <span class="rank-pill {line_pill_class}">{line_source}</span>
                  </div>
                  <div class="rank-meta">
                    <b>Label status:</b> {label_status}
                    <span class="rank-pill {label_pill_class}">{label_source}</span>
                  </div>
                  <div class="rank-meta"><b>Passage IDs:</b> {", ".join(passage_ids_used) if passage_ids_used else "None"}</div>
                  {flagged_line}
                  <div class="rank-rationale">
                    <div class="rank-rationale-label">Clinical Reasoning</div>
                    {rationale}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Guide -> Drug selectors for targeted PDF reference viewing
        drug_to_guides: Dict[str, List[str]] = {}
        drug_order: List[str] = []
        for alt in ranked_alternatives:
            drug_name = str(alt.get("drug_name", "")).strip()
            if not drug_name:
                continue
            if drug_name not in drug_order:
                drug_order.append(drug_name)
            for pid in alt.get("passage_ids_used", []) or []:
                try:
                    pid_int = int(pid)
                except (TypeError, ValueError):
                    continue
                passage = ranked_passages.get(pid_int, {})
                pdf_name = str(passage.get("pdf_name", "")).strip()
                if pdf_name:
                    guides = drug_to_guides.setdefault(drug_name, [])
                    if pdf_name not in guides:
                        guides.append(pdf_name)

        if drug_to_guides:
            st.markdown("---")
            st.subheader("Show PDF References")

            selected_drug = st.selectbox(
                "Select drug",
                options=drug_order,
                key="reference_drug_select",
            )

            guideline_options = drug_to_guides.get(selected_drug, [])
            if not guideline_options:
                st.info("No guideline references available for this drug.")
                selected_guide = None
            else:
                selected_guide = st.selectbox(
                    "Select guideline",
                    options=guideline_options,
                    key=f"reference_guide_select_{selected_drug}",
                )

            selected_passage_ids: List[int] = []
            if selected_guide:
                for alt in ranked_alternatives:
                    if str(alt.get("drug_name", "")).strip() != selected_drug:
                        continue
                    for pid in alt.get("passage_ids_used", []) or []:
                        try:
                            pid_int = int(pid)
                        except (TypeError, ValueError):
                            continue
                        passage = ranked_passages.get(pid_int, {})
                        if str(passage.get("pdf_name", "")).strip() == selected_guide:
                            selected_passage_ids.append(pid_int)

                selected_passage_ids = sorted(set(selected_passage_ids))
                cache_key = f"{selected_drug}::{selected_guide}"
                if cache_key not in st.session_state.reference_highlight_cache:
                    with st.spinner("Highlighting selected drug references in PDF..."):
                        highlighted_pdfs, unresolved = _build_highlighted_pdfs(
                            pipeline_result,
                            selected_passage_ids,
                            GUIDELINES_DIR,
                        )
                    st.session_state.reference_highlight_cache[cache_key] = {
                        "highlighted_pdfs": highlighted_pdfs,
                        "unresolved": unresolved,
                        "passage_ids": selected_passage_ids,
                    }

                cached = st.session_state.reference_highlight_cache[cache_key]
                st.session_state.highlighted_pdfs = cached["highlighted_pdfs"]
                st.session_state.unresolved_pdfs = cached["unresolved"]
                st.caption(
                    f"Showing references for {selected_drug} in {selected_guide} ({len(cached['passage_ids'])} passage IDs)."
                )
        else:
            st.info("No guideline references found in ranked alternatives.")
    else:
        st.warning("No ranked alternatives returned by the model.")
    st.markdown("</div>", unsafe_allow_html=True)

    left, right = st.columns([2, 3])

    with left:
        st.markdown('<div class="app-card">', unsafe_allow_html=True)
        st.subheader("Highlighted PDF Viewer")
        highlighted = st.session_state.highlighted_pdfs
        unresolved = st.session_state.unresolved_pdfs

        if unresolved:
            st.warning("Could not resolve PDF paths for: " + ", ".join(unresolved))

        if highlighted:
            pdf_names = list(highlighted.keys())
            selected_pdf = st.selectbox("Select PDF", options=pdf_names)
            item = highlighted[selected_pdf]
            st.metric("Highlight Annotations", int(item["highlight_count"]))
            st.metric("Passage Fragments", int(item["passage_count"]))
            st.download_button(
                "Download Highlighted PDF",
                data=item["bytes"],
                file_name=f"highlighted_{selected_pdf}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
            if HAS_PDF_VIEWER:
                pdf_viewer(item["bytes"], width=980, height=1100, key=_pdf_key(item["bytes"]))
            else:
                st.info("Install `streamlit-pdf-viewer` to preview PDFs in-app.")
        else:
            st.info("Generate highlighted PDFs to preview evidence overlays.")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="app-card">', unsafe_allow_html=True)
        st.subheader("Retrieved Evidence Passages")
        for pid, passage in sorted(ranked_passages.items()):
            title = f"Passage {pid} | {passage.get('pdf_name', 'Unknown')} | p.{passage.get('page_number', 'N/A')}"
            with st.expander(title):
                st.write(f"Category: `{passage.get('category', 'unknown')}`")
                st.write(f"Reranker score: `{passage.get('reranker_score', 0):.4f}`")
                st.write(passage.get("text", ""))
        st.markdown("</div>", unsafe_allow_html=True)
