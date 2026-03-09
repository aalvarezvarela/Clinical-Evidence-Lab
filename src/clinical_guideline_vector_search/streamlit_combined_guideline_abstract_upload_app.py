import html
import json
import os
import re
import sys
import tempfile
import time
import gc
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import streamlit as st
from dotenv import load_dotenv

load_dotenv()
REPO_PATH = os.getenv("REPO_PATH", str(Path(__file__).resolve().parents[2]))
sys.path.append(REPO_PATH)
sys.path.append(f"{REPO_PATH}/src")

from evaluate_reasoning_engine_main import _load_pipeline_config, run_drug_substitution_pipeline
from src.abstract_vector_search.abstract_ranking_pipeline import run_full_abstract_ranking_pipeline
from src.abstract_vector_search.full_pipeline.config import load_pipeline_config
from src.utils.streamlit_utils import password_gate


st.set_page_config(
    page_title="Guideline + Abstract Ranking Engine",
    layout="wide",
    initial_sidebar_state="expanded",
)

RUN_MODE_BOTH = "Both (default)"
RUN_MODE_CLINICAL = "Clinical guidelines only"
RUN_MODE_PUBMED = "PubMed abstracts only"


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
            font-size: 1.2rem;
            margin-bottom: 7px;
        }
        .rank-meta {
            color: #2a4a44;
            font-size: 0.98rem;
            margin-bottom: 6px;
        }
        .rank-rationale {
            margin-top: 10px;
            background: #ffffff;
            border-left: 4px solid #0d7a61;
            border-radius: 10px;
            padding: 10px 12px;
            color: #132b27;
            font-size: 0.98rem;
            line-height: 1.55;
        }
        .rank-rationale-label {
            font-size: 0.8rem;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: #0d7a61;
            font-weight: 700;
            margin-bottom: 4px;
        }
        .rank-pill {
            display: inline-block;
            font-size: 0.82rem;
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
        .panel-title {
            font-size: 1.3rem;
            font-weight: 700;
            margin-bottom: 0.4rem;
        }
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


def _run_clinical_pipeline(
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


def _run_abstract_pipeline(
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


def _best_effort_release_memory() -> None:
    gc.collect()

    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    try:
        from chromadb.api.client import SharedSystemClient

        clear_fn = getattr(SharedSystemClient, "clear_system_cache", None)
        if callable(clear_fn):
            clear_fn()
    except Exception:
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


def _render_patient_info(payload_raw: Dict[str, Any]) -> None:
    patient_info = _extract_patient_info(payload_raw)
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


def _render_clinical_results(result: Dict[str, Any], payload_summary: Dict[str, Any]) -> None:
    ranking_result = result.get("ranking_result", {}) or {}
    ranked_alternatives = ranking_result.get("ranked_alternatives", []) or []
    ranked_passages = result.get("ranked_passages", {}) or {}

    st.markdown('<div class="app-card">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Clinical Guideline Ranking</div>', unsafe_allow_html=True)

    metrics = st.columns(2)
    metrics[0].metric("Retrieved Passages", len(ranked_passages))
    metrics[1].metric("Ranked Alternatives", len(ranked_alternatives))

    st.caption(
        f"Drug: {payload_summary.get('drug', 'Unknown')} | "
        f"Target: {payload_summary.get('target_condition', 'Unknown')}"
    )

    if ranked_alternatives:
        for i, alt in enumerate(ranked_alternatives):
            drug_name = alt.get("drug_name", "Unknown")
            group = str(alt.get("group", "unknown"))
            support = str(alt.get("support", "unknown"))
            passage_ids_used = [str(x) for x in alt.get("passage_ids_used", [])]
            rationale = alt.get("rationale", "")
            flagged_because = alt.get("flagged_because")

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
    else:
        st.info("No ranked alternatives returned by the model.")

    st.subheader("Evidence Passages")
    if ranked_passages:
        for pid, passage in sorted(ranked_passages.items()):
            title = f"Passage {pid} | {passage.get('pdf_name', 'Unknown')} | p.{passage.get('page_number', 'N/A')}"
            with st.expander(title):
                st.write(f"Category: `{passage.get('category', 'unknown')}`")
                st.write(f"Reranker score: `{passage.get('reranker_score', 0):.4f}`")
                st.write(passage.get("text", ""))
    else:
        st.info("No passages were retrieved.")

    st.markdown("</div>", unsafe_allow_html=True)


def _render_abstract_results(result: Dict[str, Any], payload_summary: Dict[str, Any]) -> None:
    ranked_alternatives = result.get("ranked_alternatives", []) or []
    selected_abstracts = result.get("selected_abstracts", {}) or {}
    retrieval_info = result.get("retrieval_info", {}) or {}
    ranking_info = result.get("ranking_info", {}) or {}

    st.markdown('<div class="app-card">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">PubMed Abstract Ranking</div>', unsafe_allow_html=True)

    metrics1 = st.columns(2)
    metrics1[0].metric("Retrieved Abstracts", len(selected_abstracts))
    metrics1[1].metric("Ranked Alternatives", len(ranked_alternatives))

    metrics2 = st.columns(2)
    metrics2[0].metric("Retrieval Queries", retrieval_info.get("num_queries_executed", 0))
    metrics2[1].metric("Evidence Abstracts", ranking_info.get("num_evidence_abstracts", 0))

    st.caption(
        f"Drug: {payload_summary.get('drug', 'Unknown')} | "
        f"Target: {payload_summary.get('target_condition', 'Unknown')}"
    )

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
        st.info("No ranked alternatives returned by the model.")

    st.subheader("Evidence Abstracts")
    if selected_abstracts:
        sorted_ids = sorted(selected_abstracts.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x))
        for aid in sorted_ids:
            abstract = selected_abstracts[aid]
            title = abstract.get("title") or abstract.get("pdf_name") or "Unknown paper"
            with st.expander(f"Abstract {aid} | {title}"):
                st.write(f"Journal: `{abstract.get('journal') or 'N/A'}`")
                if abstract.get("publication_date") or abstract.get("year"):
                    st.write(f"Date: `{abstract.get('publication_date') or abstract.get('year')}`")
                if abstract.get("query_type"):
                    st.write(f"Query type: `{abstract.get('query_type')}`")
                if abstract.get("reranker_score") is not None:
                    st.write(f"Reranker score: `{float(abstract.get('reranker_score')):.4f}`")
                doi_value = abstract.get("doi")
                doi_url = _doi_to_url(doi_value)
                if doi_value:
                    if doi_url:
                        st.markdown(f"DOI: [`{doi_value}`]({doi_url})")
                    else:
                        st.write(f"DOI: `{doi_value}`")
                st.markdown("---")
                st.write(abstract.get("text", ""))
    else:
        st.info("No abstracts were retrieved.")

    st.markdown("</div>", unsafe_allow_html=True)


def _summarize_alternatives(alternatives: List[Dict[str, Any]], max_items: int = 8) -> List[Dict[str, Any]]:
    summary_items: List[Dict[str, Any]] = []
    for alt in alternatives[:max_items]:
        summary_items.append(
            {
                "drug_name": alt.get("drug_name", "Unknown"),
                "group": alt.get("group", "unknown"),
                "support": alt.get("support", "unknown"),
                "passage_ids_used": alt.get("passage_ids_used", []) or [],
                "flagged_because": alt.get("flagged_because"),
            }
        )
    return summary_items


def _build_run_summary(
    payload_summary: Dict[str, Any],
    run_mode: str,
    service_tier: str,
    run_timestamp: Optional[str],
    elapsed_seconds: Optional[float],
    clinical_result: Optional[Dict[str, Any]],
    abstract_result: Optional[Dict[str, Any]],
    clinical_error: Optional[str],
    abstract_error: Optional[str],
) -> Dict[str, Any]:
    clinical_ranked = ((clinical_result or {}).get("ranking_result") or {}).get("ranked_alternatives", []) or []
    clinical_passages = (clinical_result or {}).get("ranked_passages", {}) or {}

    abstract_ranked = (abstract_result or {}).get("ranked_alternatives", []) or []
    abstract_selected = (abstract_result or {}).get("selected_abstracts", {}) or {}
    abstract_retrieval_info = (abstract_result or {}).get("retrieval_info", {}) or {}
    abstract_ranking_info = (abstract_result or {}).get("ranking_info", {}) or {}

    return {
        "run": {
            "timestamp": run_timestamp,
            "elapsed_seconds": round(elapsed_seconds, 2) if elapsed_seconds is not None else None,
            "mode": run_mode,
            "service_tier": service_tier,
        },
        "case": {
            "drug": payload_summary.get("drug", "Unknown"),
            "target_condition": payload_summary.get("target_condition", "Unknown"),
            "patient_age": payload_summary.get("age", "N/A"),
            "patient_sex": payload_summary.get("sex", "N/A"),
            "patient_country": payload_summary.get("country", "N/A"),
        },
        "clinical_guidelines": {
            "ran": run_mode in (RUN_MODE_BOTH, RUN_MODE_CLINICAL),
            "error": clinical_error,
            "num_ranked_alternatives": len(clinical_ranked),
            "num_retrieved_passages": len(clinical_passages),
            "top_alternatives": _summarize_alternatives(clinical_ranked),
        },
        "pubmed_abstracts": {
            "ran": run_mode in (RUN_MODE_BOTH, RUN_MODE_PUBMED),
            "error": abstract_error,
            "num_ranked_alternatives": len(abstract_ranked),
            "num_retrieved_abstracts": len(abstract_selected),
            "num_retrieval_queries": abstract_retrieval_info.get("num_queries_executed", 0),
            "num_evidence_abstracts_used": abstract_ranking_info.get("num_evidence_abstracts", 0),
            "top_alternatives": _summarize_alternatives(abstract_ranked),
        },
    }


def _summary_to_text(summary: Dict[str, Any]) -> str:
    run = summary.get("run", {}) or {}
    case = summary.get("case", {}) or {}
    clinical = summary.get("clinical_guidelines", {}) or {}
    pubmed = summary.get("pubmed_abstracts", {}) or {}

    lines = [
        "GUIDELINE + PUBMED RUN SUMMARY",
        "==============================",
        f"Timestamp: {run.get('timestamp') or 'N/A'}",
        f"Elapsed seconds: {run.get('elapsed_seconds') if run.get('elapsed_seconds') is not None else 'N/A'}",
        f"Run mode: {run.get('mode', 'N/A')}",
        f"Service tier: {run.get('service_tier', 'N/A')}",
        "",
        "Case",
        f"- Drug: {case.get('drug', 'Unknown')}",
        f"- Target condition: {case.get('target_condition', 'Unknown')}",
        f"- Patient: age={case.get('patient_age', 'N/A')}, sex={case.get('patient_sex', 'N/A')}, country={case.get('patient_country', 'N/A')}",
        "",
        "Clinical Guidelines",
        f"- Ran: {clinical.get('ran', False)}",
        f"- Error: {clinical.get('error') or 'None'}",
        f"- Ranked alternatives: {clinical.get('num_ranked_alternatives', 0)}",
        f"- Retrieved passages: {clinical.get('num_retrieved_passages', 0)}",
        "",
        "PubMed Abstracts",
        f"- Ran: {pubmed.get('ran', False)}",
        f"- Error: {pubmed.get('error') or 'None'}",
        f"- Ranked alternatives: {pubmed.get('num_ranked_alternatives', 0)}",
        f"- Retrieved abstracts: {pubmed.get('num_retrieved_abstracts', 0)}",
        f"- Retrieval queries: {pubmed.get('num_retrieval_queries', 0)}",
        f"- Evidence abstracts used: {pubmed.get('num_evidence_abstracts_used', 0)}",
        "",
        "Top Clinical Alternatives",
    ]

    clinical_top = clinical.get("top_alternatives", []) or []
    if clinical_top:
        for idx, alt in enumerate(clinical_top, 1):
            lines.append(
                f"{idx}. {alt.get('drug_name', 'Unknown')} | group={alt.get('group', 'unknown')} | support={alt.get('support', 'unknown')}"
            )
    else:
        lines.append("None")

    lines.append("")
    lines.append("Top PubMed Alternatives")
    pubmed_top = pubmed.get("top_alternatives", []) or []
    if pubmed_top:
        for idx, alt in enumerate(pubmed_top, 1):
            lines.append(
                f"{idx}. {alt.get('drug_name', 'Unknown')} | group={alt.get('group', 'unknown')} | support={alt.get('support', 'unknown')}"
            )
    else:
        lines.append("None")

    return "\n".join(lines)


password_gate(title="Guideline + Abstract Ranking Engine")

_inject_styles()
st.title("Guideline + Abstract Ranking: JSON Upload")
st.caption("Use the buttons below to run both pipelines or either pipeline individually.")

clinical_cfg = _load_pipeline_config()
abstract_cfg = load_pipeline_config()

if "combined_payload_raw" not in st.session_state:
    st.session_state.combined_payload_raw = None
if "combined_payload_summary" not in st.session_state:
    st.session_state.combined_payload_summary = None
if "clinical_result" not in st.session_state:
    st.session_state.clinical_result = None
if "abstract_result" not in st.session_state:
    st.session_state.abstract_result = None
if "clinical_error" not in st.session_state:
    st.session_state.clinical_error = None
if "abstract_error" not in st.session_state:
    st.session_state.abstract_error = None
if "last_run_mode" not in st.session_state:
    st.session_state.last_run_mode = RUN_MODE_BOTH
if "last_service_tier" not in st.session_state:
    st.session_state.last_service_tier = "default"
if "last_run_timestamp" not in st.session_state:
    st.session_state.last_run_timestamp = None
if "last_run_elapsed" not in st.session_state:
    st.session_state.last_run_elapsed = None

with st.sidebar:
    st.header("Options")
    service_tier = st.selectbox(
        "Service tier",
        options=["default", "flex"],
        index=0,
    )

st.markdown('<div class="app-card">', unsafe_allow_html=True)
uploaded = st.file_uploader("Upload patient JSON payload", type=["json"])
run_both_btn = st.button("Run Both Pipelines", type="primary", use_container_width=True)
mode_cols = st.columns(2)
run_clinical_btn = mode_cols[0].button("Run Clinical Only", use_container_width=True)
run_pubmed_btn = mode_cols[1].button("Run PubMed Only", use_container_width=True)
st.markdown("</div>", unsafe_allow_html=True)

run_mode = None
if run_both_btn:
    run_mode = RUN_MODE_BOTH
elif run_clinical_btn:
    run_mode = RUN_MODE_CLINICAL
elif run_pubmed_btn:
    run_mode = RUN_MODE_PUBMED


if run_mode:
    if uploaded is None:
        st.error("Upload a JSON payload first.")
    else:
        raw_bytes = uploaded.getvalue()
        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            st.error(f"Invalid JSON payload: {exc}")
            payload = None

        if payload is not None:
            st.session_state.last_run_mode = run_mode
            st.session_state.last_service_tier = service_tier
            st.session_state.last_run_timestamp = datetime.now().isoformat(timespec="seconds")
            st.session_state.last_run_elapsed = None
            st.session_state.combined_payload_raw = payload
            st.session_state.combined_payload_summary = _format_payload_summary(payload)
            st.session_state.clinical_result = None
            st.session_state.abstract_result = None
            st.session_state.clinical_error = None
            st.session_state.abstract_error = None

            try:
                eval_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(f"\n{'=' * 60}")
                print(f"CASE STARTED: {uploaded.name}")
                print(f"DATE EVALUATED: {eval_date}")
                print(f"RUN MODE: {run_mode}")
                print(f"SERVICE TIER: {service_tier}")
                print(f"{'=' * 60}\n")
            except Exception as exc:
                print(f"Error printing case start info: {exc}")

            clinical_settings = {
                "chroma_name": clinical_cfg["chroma_name"],
                "model_id": clinical_cfg["model_id"],
                "top_n_pdfs": clinical_cfg["top_n_pdfs"],
                "detail_top_k": clinical_cfg["detail_top_k"],
                "max_evidence_passages": clinical_cfg["max_evidence_passages"],
                "evaluation_max_evidence_passages": clinical_cfg["evaluation_max_evidence_passages"],
                "reranker_device": clinical_cfg["reranker_device"],
                "reranker_model": clinical_cfg["reranker_model"],
                "inference_model": clinical_cfg["inference_model"],
                "service_tier": service_tier,
            }
            abstract_settings = {
                "abstracts_chroma_dir": abstract_cfg.abstracts_chroma_dir,
                "embedder_model_id": abstract_cfg.embedder_model_id,
                "reranker_model": abstract_cfg.reranker_model,
                "reranker_device": abstract_cfg.reranker_device,
                "retrieval_top_k": abstract_cfg.retrieval_top_k,
                "max_total_abstracts": abstract_cfg.max_total_abstracts,
                "per_query_top_n": abstract_cfg.per_query_top_n,
                "per_query_positive_score_only": abstract_cfg.per_query_positive_score_only,
                "patient_minimal": abstract_cfg.patient_minimal,
                "max_evidence_abstracts": abstract_cfg.max_evidence_abstracts,
                "inference_model": abstract_cfg.inference_model,
                "service_tier": service_tier,
                "print_messages": abstract_cfg.print_messages,
            }

            run_clinical = run_mode in (RUN_MODE_BOTH, RUN_MODE_CLINICAL)
            run_abstract = run_mode in (RUN_MODE_BOTH, RUN_MODE_PUBMED)
            status_title = (
                "Running combined pipeline..."
                if run_mode == RUN_MODE_BOTH
                else "Running selected pipeline..."
            )

            start = time.time()
            _best_effort_release_memory()
            with st.status(status_title, expanded=True) as status_box:
                stage_text = st.empty()
                progress_bar = st.progress(0)

                def _set_progress(stage: str, progress: float) -> None:
                    p = int(max(0, min(100, round(progress * 100))))
                    stage_text.markdown(f"**Current stage:** {stage}")
                    progress_bar.progress(p, text=f"{p}%")

                if run_clinical:
                    _set_progress("Clinical pipeline: preparing", 0.02 if run_abstract else 0.05)
                    try:
                        def _clinical_progress(stage: str, progress: float) -> None:
                            if run_abstract:
                                _set_progress(f"Clinical pipeline: {stage}", 0.05 + (0.45 * progress))
                            else:
                                _set_progress(f"Clinical pipeline: {stage}", 0.05 + (0.90 * progress))

                        st.session_state.clinical_result = _run_clinical_pipeline(
                            raw_bytes,
                            clinical_settings,
                            progress_callback=_clinical_progress,
                        )
                    except Exception as exc:
                        st.session_state.clinical_error = str(exc)

                if run_clinical and run_abstract:
                    _set_progress("Releasing memory after clinical pipeline", 0.53)
                    _best_effort_release_memory()

                if run_abstract:
                    _set_progress("Abstract pipeline: preparing", 0.55 if run_clinical else 0.05)
                    try:
                        def _abstract_progress(stage: str, progress: float) -> None:
                            if run_clinical:
                                _set_progress(f"Abstract pipeline: {stage}", 0.55 + (0.45 * progress))
                            else:
                                _set_progress(f"Abstract pipeline: {stage}", 0.05 + (0.90 * progress))

                        st.session_state.abstract_result = _run_abstract_pipeline(
                            raw_bytes,
                            abstract_settings,
                            progress_callback=_abstract_progress,
                        )
                    except Exception as exc:
                        st.session_state.abstract_error = str(exc)
                    finally:
                        _best_effort_release_memory()

                elapsed = time.time() - start
                st.session_state.last_run_elapsed = elapsed
                _set_progress("Completed", 1.0)
                status_box.update(
                    label=f"Combined run finished in {elapsed:.1f}s",
                    state="complete",
                    expanded=False,
                )

            if st.session_state.clinical_error or st.session_state.abstract_error:
                st.warning("Run finished with errors in one or more pipelines. See each panel for details.")
            else:
                if run_mode == RUN_MODE_BOTH:
                    st.success("Both pipelines finished.")
                elif run_mode == RUN_MODE_CLINICAL:
                    st.success("Clinical pipeline finished.")
                else:
                    st.success("PubMed pipeline finished.")


if st.session_state.combined_payload_raw:
    _render_patient_info(st.session_state.combined_payload_raw)

payload_summary = st.session_state.combined_payload_summary or {}
last_run_mode = st.session_state.last_run_mode

has_run_output = any(
    [
        bool(st.session_state.clinical_result),
        bool(st.session_state.abstract_result),
        bool(st.session_state.clinical_error),
        bool(st.session_state.abstract_error),
    ]
)

if payload_summary and has_run_output:
    summary_data = _build_run_summary(
        payload_summary=payload_summary,
        run_mode=last_run_mode,
        service_tier=st.session_state.last_service_tier,
        run_timestamp=st.session_state.last_run_timestamp,
        elapsed_seconds=st.session_state.last_run_elapsed,
        clinical_result=st.session_state.clinical_result,
        abstract_result=st.session_state.abstract_result,
        clinical_error=st.session_state.clinical_error,
        abstract_error=st.session_state.abstract_error,
    )
    summary_json = json.dumps(summary_data, indent=2)
    summary_text = _summary_to_text(summary_data)
    summary_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    st.markdown('<div class="app-card">', unsafe_allow_html=True)
    st.subheader("Run Summary")
    st.caption("Summary is available in-app and can be downloaded as JSON or TXT.")
    dl_cols = st.columns(2)
    dl_cols[0].download_button(
        "Download Summary (JSON)",
        data=summary_json,
        file_name=f"pipeline_summary_{summary_stamp}.json",
        mime="application/json",
        use_container_width=True,
    )
    dl_cols[1].download_button(
        "Download Summary (TXT)",
        data=summary_text,
        file_name=f"pipeline_summary_{summary_stamp}.txt",
        mime="text/plain",
        use_container_width=True,
    )
    with st.expander("Preview Summary"):
        st.json(summary_data)
    st.markdown("</div>", unsafe_allow_html=True)

left, right = st.columns(2, gap="large")

with left:
    if st.session_state.clinical_error:
        st.error(f"Clinical pipeline failed: {st.session_state.clinical_error}")
    elif st.session_state.clinical_result:
        _render_clinical_results(st.session_state.clinical_result, payload_summary)
    else:
        if last_run_mode == RUN_MODE_PUBMED:
            st.info("Clinical pipeline was skipped (PubMed-only mode).")
        else:
            st.info("Run the pipeline to see clinical guideline results.")

with right:
    if st.session_state.abstract_error:
        st.error(f"Abstract pipeline failed: {st.session_state.abstract_error}")
    elif st.session_state.abstract_result:
        _render_abstract_results(st.session_state.abstract_result, payload_summary)
    else:
        if last_run_mode == RUN_MODE_CLINICAL:
            st.info("PubMed pipeline was skipped (Clinical-only mode).")
        else:
            st.info("Run the pipeline to see abstract ranking results.")
