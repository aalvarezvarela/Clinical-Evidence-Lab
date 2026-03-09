import html
import json
import os
import re
import sys
import tempfile
import time
from datetime import datetime
from typing import Any, Callable, Dict, List

import streamlit as st
from dotenv import load_dotenv
load_dotenv()

REPO_PATH = os.getenv("REPO_PATH", "")
sys.path.append(REPO_PATH)
sys.path.append(REPO_PATH + "/src")

from src.abstract_vector_search.abstract_ranking_pipeline import run_full_abstract_ranking_pipeline
from src.abstract_vector_search.full_pipeline.config import load_pipeline_config
from src.utils.streamlit_utils import password_gate


st.set_page_config(
    page_title="PubMed Abstract Ranking Engine",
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
        .rank-pill-amber {
            background: #fff3de;
            color: #7b5400;
            border: 1px solid #e8c98b;
        }
        /* Ensure option panel fields have black text on white controls */
        div[data-baseweb="select"] > div {
            background: #ffffff !important;
            color: #111111 !important;
        }
        div[data-baseweb="select"] span {
            color: #111111 !important;
        }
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


def _run_pipeline(
    uploaded_file_bytes: bytes,
    settings: Dict[str, Any],
    progress_callback: Callable[[str, float], None] | None = None,
) -> Dict[str, Any]:
    with tempfile.NamedTemporaryFile(mode="wb", suffix=".json", delete=False) as tmp:
        tmp.write(uploaded_file_bytes)
        tmp_path = tmp.name

    try:
        return run_full_abstract_ranking_pipeline(
            payload_path=tmp_path,
            abstracts_chroma_dir=settings["abstracts_chroma_dir"],
            embedder_model_id=settings["embedder_model_id"],
            reranker_model=settings["reranker_model"],
            reranker_device=settings["reranker_device"],
            retrieval_top_k=settings["retrieval_top_k"],
            max_total_abstracts=settings["max_total_abstracts"],
            per_query_top_n=settings["per_query_top_n"],
            per_query_positive_score_only=settings["per_query_positive_score_only"],
            patient_minimal=settings["patient_minimal"],
            max_evidence_abstracts=settings["max_evidence_abstracts"],
            inference_model=settings["inference_model"],
            service_tier=settings["service_tier"],
            print_messages=settings["print_messages"],
            progress_callback=progress_callback,
            verbose=0,
        )
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _resolve_abstract(selected_abstracts: Dict[Any, Dict[str, Any]], abstract_id: Any) -> Dict[str, Any] | None:
    if abstract_id in selected_abstracts:
        return selected_abstracts[abstract_id]
    as_str = str(abstract_id)
    if as_str in selected_abstracts:
        return selected_abstracts[as_str]
    try:
        as_int = int(abstract_id)
    except (TypeError, ValueError):
        return None
    return selected_abstracts.get(as_int)


def _doi_to_url(doi: Any) -> str | None:
    if doi is None:
        return None
    cleaned = str(doi).strip()
    if not cleaned:
        return None
    cleaned = cleaned.splitlines()[0].strip()
    if not cleaned:
        return None
    cleaned = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^doi:\s*", "", cleaned, flags=re.IGNORECASE)
    return f"https://doi.org/{cleaned}"


def _format_rationale_with_clickable_refs(
    rationale: str,
    selected_abstracts: Dict[Any, Dict[str, Any]],
) -> str:
    escaped = html.escape(rationale or "")
    pattern = re.compile(r"\[([^\[\]]+)\]")

    def _replace(match: re.Match[str]) -> str:
        raw_ids = match.group(1).strip()
        if re.fullmatch(r"\d+(?:\s*,\s*\d+)*", raw_ids):
            ids = [x.strip() for x in raw_ids.split(",") if x.strip()]
        elif re.fullmatch(r"(?i)paper\s+\d+(?:\s*,\s*(?:paper\s+)?\d+)*", raw_ids):
            ids = re.findall(r"\d+", raw_ids)
        else:
            return match.group(0)
        rendered: List[str] = []
        for abstract_id in ids:
            abstract = _resolve_abstract(selected_abstracts, abstract_id) or {}
            doi_url = _doi_to_url(abstract.get("doi"))
            label = html.escape(abstract_id)
            if doi_url:
                rendered.append(f'<a href="{html.escape(doi_url)}" target="_blank">[{label}]</a>')
            else:
                rendered.append(f"[{label}]")
        return " ".join(rendered) if rendered else match.group(0)

    return pattern.sub(_replace, escaped).replace("\n", "<br>")


password_gate(title="Abstract Ranking Engine")

_inject_styles()
st.title("PubMed Abstract Ranking Engine: JSON Upload")
st.caption("Runs abstract retrieval + reranking + LLM candidate ranking from uploaded patient payload.")
cfg = load_pipeline_config()

if "pipeline_result" not in st.session_state:
    st.session_state.pipeline_result = None
if "payload_summary" not in st.session_state:
    st.session_state.payload_summary = None
if "payload_raw" not in st.session_state:
    st.session_state.payload_raw = None


with st.sidebar:
    st.header("Options")
    service_tier_options = ["default", "flex"]
    default_index = service_tier_options.index(cfg.service_tier) if cfg.service_tier in service_tier_options else 0
    service_tier = st.selectbox(
        "Service tier",
        options=service_tier_options,
        index=default_index,
    )

st.markdown('<div class="app-card">', unsafe_allow_html=True)
uploaded = st.file_uploader("Upload patient JSON payload", type=["json"])
run_btn = st.button("Run Abstract Ranking Pipeline", type="primary")
st.markdown("</div>", unsafe_allow_html=True)


if run_btn:
    if uploaded is None:
        st.error("Upload a JSON payload first.")
    else:
        try:
            try:
                eval_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(f"\n{'='*60}")
                print(f"CASE STARTED: {uploaded.name}")
                print(f"DATE EVALUATED: {eval_date}")
                print(f"{'='*60}\n")
            except Exception as e:
                print(f"Error printing case start info: {e}")
            
            raw_bytes = uploaded.getvalue()
            payload = json.loads(raw_bytes.decode("utf-8"))
            settings = {
                "abstracts_chroma_dir": cfg.abstracts_chroma_dir,
                "embedder_model_id": cfg.embedder_model_id,
                "reranker_model": cfg.reranker_model,
                "reranker_device": cfg.reranker_device,
                "retrieval_top_k": cfg.retrieval_top_k,
                "max_total_abstracts": cfg.max_total_abstracts,
                "per_query_top_n": cfg.per_query_top_n,
                "per_query_positive_score_only": cfg.per_query_positive_score_only,
                "patient_minimal": cfg.patient_minimal,
                "max_evidence_abstracts": cfg.max_evidence_abstracts,
                "inference_model": cfg.inference_model,
                "service_tier": service_tier,
                "print_messages": cfg.print_messages,
            }
            start_time = time.time()
            with st.status("Running abstract ranking pipeline...", expanded=True) as status_box:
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
            st.success("Pipeline finished.")
        except Exception as exc:
            st.error(f"Pipeline failed: {exc}")


if st.session_state.pipeline_result:
    pipeline_result = st.session_state.pipeline_result
    ranked_alternatives = pipeline_result.get("ranked_alternatives", []) or []
    selected_abstracts = pipeline_result.get("selected_abstracts", {}) or {}
    retrieval_info = pipeline_result.get("retrieval_info", {}) or {}
    ranking_info = pipeline_result.get("ranking_info", {}) or {}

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
    top_cards[2].metric("Retrieved Abstracts", len(selected_abstracts))
    top_cards[3].metric("Ranked Alternatives", len(ranked_alternatives))

    info_cards = st.columns(2)
    info_cards[0].metric("Retrieval Queries", retrieval_info.get("num_queries_executed", 0))
    info_cards[1].metric("LLM Evidence Abstracts", ranking_info.get("num_evidence_abstracts", 0))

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
            formatted_rationale = _format_rationale_with_clickable_refs(rationale, selected_abstracts)

            is_strong_accept = group.lower() == "accepted" or "strong" in support.lower()
            strong_pill = '<span class="rank-pill rank-pill-green">Strong / Accepted</span>' if is_strong_accept else ""
            support_pill = f'<span class="rank-pill rank-pill-amber">{support}</span>'
            flagged_line = (
                f'<div class="rank-meta"><b>Flagged because:</b> {flagged_because}</div>'
                if flagged_because
                else ""
            )
            st.markdown(
                f"""
                <div class="rank-card">
                  <div class="rank-title">#{i + 1} {drug_name} {strong_pill}</div>
                  <div class="rank-meta"><b>Group:</b> {group} {support_pill}</div>
                  <div class="rank-meta"><b>Abstract IDs:</b> {", ".join(passage_ids_used) if passage_ids_used else "None"}</div>
                  {flagged_line}
                  <div class="rank-rationale">
                    <div class="rank-rationale-label">Clinical Reasoning</div>
                    {formatted_rationale}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.warning("No ranked alternatives returned by the model.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="app-card">', unsafe_allow_html=True)
    st.subheader("Retrieved Evidence Abstracts")
    if selected_abstracts:
        for aid in sorted(selected_abstracts.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x)):
            abstract = selected_abstracts[aid]
            title = abstract.get("title") or abstract.get("pdf_name") or "Unknown paper"
            journal = abstract.get("journal") or "N/A"
            year = abstract.get("publication_date") or abstract.get("year") or "N/A"
            query_type = abstract.get("query_type") or "unknown"
            reranker_score = abstract.get("reranker_score")
            doi_value = abstract.get("doi")
            doi_url = _doi_to_url(doi_value)
            header = f"Abstract {aid} | {title}"
            with st.expander(header):
                meta_l, meta_m, meta_r = st.columns([4, 3, 2])
                meta_l.markdown(f"**Journal**: `{journal}`  \n**Date**: `{year}`")
                meta_m.markdown(
                    f"**Query type**: `{query_type}`  \n"
                    f"**Paper ID**: `{abstract.get('paper_id') or 'N/A'}`"
                )
                if doi_url:
                    meta_r.markdown(f"[Open paper]({doi_url})")
                else:
                    meta_r.caption("No DOI link")
                if doi_value:
                    st.markdown(f"DOI: [`{doi_value}`]({doi_url})" if doi_url else f"DOI: `{doi_value}`")
                if reranker_score is not None:
                    st.markdown(f"Reranker score: `{float(reranker_score):.4f}`")
                if abstract.get("similarity") is not None:
                    st.markdown(f"Similarity: `{float(abstract.get('similarity')):.4f}`")
                st.markdown("---")
                st.write(abstract.get("text", ""))
    else:
        st.info("No abstracts were retrieved.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="app-card">', unsafe_allow_html=True)
    st.subheader("Abstract References by Ranked Drug")
    if ranked_alternatives and selected_abstracts:
        drug_to_abstract_ids: Dict[str, List[str]] = {}
        for alt in ranked_alternatives:
            drug_name = str(alt.get("drug_name", "")).strip()
            if not drug_name:
                continue
            ids = drug_to_abstract_ids.setdefault(drug_name, [])
            for pid in alt.get("passage_ids_used", []) or []:
                if _resolve_abstract(selected_abstracts, pid) is None:
                    continue
                pid_str = str(pid)
                if pid_str not in ids:
                    ids.append(pid_str)

        if drug_to_abstract_ids:
            selected_drug = st.selectbox("Select drug", options=list(drug_to_abstract_ids.keys()))
            selected_ids = drug_to_abstract_ids.get(selected_drug, [])
            st.caption(f"Showing {len(selected_ids)} abstract references for {selected_drug}.")

            for pid in selected_ids:
                abstract = _resolve_abstract(selected_abstracts, pid) or {}
                title = abstract.get("title") or abstract.get("pdf_name") or "Unknown paper"
                with st.expander(f"Abstract {pid} | {title}"):
                    st.write(f"Journal: `{abstract.get('journal') or 'N/A'}`")
                    if abstract.get("doi"):
                        doi_url = _doi_to_url(abstract.get("doi"))
                        if doi_url:
                            st.markdown(f"DOI: [`{abstract.get('doi')}`]({doi_url})")
                        else:
                            st.write(f"DOI: `{abstract.get('doi')}`")
                    if abstract.get("publication_date") or abstract.get("year"):
                        st.write(f"Date: `{abstract.get('publication_date') or abstract.get('year')}`")
                    st.write(abstract.get("text", ""))
        else:
            st.info("No abstract references found in ranked alternatives.")
    else:
        st.info("Run the pipeline to inspect abstract references per drug.")
    st.markdown("</div>", unsafe_allow_html=True)
