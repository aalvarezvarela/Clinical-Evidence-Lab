# app_query_all_database.py  ────────────────────────────────────────────────
import streamlit as st, chromadb, torch, gc, os, sys
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np
from dotenv import load_dotenv

PASSWORD = "Watson Holmes"
def password_gate():
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False
    if not st.session_state["authenticated"]:
        st.title("🔐 Model Comparator Login")
        pwd = st.text_input("Enter password to access the app:", type="password")
        if st.button("Login"):
            if pwd == PASSWORD:
                st.session_state["authenticated"] = True
                st.rerun()
            else:
                st.error("Incorrect password.")
        st.stop()
password_gate()

# ─── env & paths ───────────────────────────────────────────────────────────
load_dotenv()
REPO_PATH = os.getenv("REPO_PATH") or "."
sys.path.append(REPO_PATH)
from src.rerankers.QwenReranker import QwenReranker

DB_PATH     = "all_abstracts_chroma_db"
DEVICE      = "cpu"            # change to "cuda" if you have a GPU
TOP_SHOW    = 10
CANDS_CE    = 120              # docs passed from vector search to CE stage

# ─── model menus ───────────────────────────────────────────────────────────
EMBED_OPTIONS = ["Qwen/Qwen3-Embedding-0.6B"]                    # easily extend later
CE_OPTIONS    = [
    "ncbi/MedCPT-Cross-Encoder",
    # "cross-encoder/nli-deberta-v3-large",
    # "BAAI/bge-reranker-large",
]
LLM_MODEL = "Qwen/Qwen3-Reranker-0.6B"
def render(meta, metric_name, metric_val):
    title  = meta.get("title", "<no title>")
    date   = meta.get("publication_date", meta.get("date", "<no date>"))
    ptype  = meta.get("publication_types", meta.get("publication_type","<no type>"))

    # DOI: keep only first token, build clickable link
    doi_raw  = meta.get("doi", "").split("\n")[0].strip()
    doi_html = (
        f'<a href="https://doi.org/{doi_raw}" target="_blank">🔗 {doi_raw}</a>'
        if doi_raw else "🔗 <no doi>"
    )

    abstract = meta.get("abstract", "No abstract")

    # card header
    st.markdown(
        f"**{title}**<br>"
        f"<span style='font-size:0.9em;'>"
        f"📅 {date} &nbsp;|&nbsp; "
        f"🏷️ {ptype} &nbsp;|&nbsp; "
        f"{doi_html} &nbsp;|&nbsp; "
        f"📊 <b>{metric_name}: {metric_val:.4f}</b>"
        f"</span>",
        unsafe_allow_html=True,
    )

    # collapsible abstract
    with st.expander("📝 Abstract"):
        st.markdown(abstract)

    st.markdown("---")

@st.cache_resource(show_spinner=False)
def get_embedder(name):
    return SentenceTransformer(name, device=DEVICE, trust_remote_code=True)

@st.cache_resource(show_spinner=False)
def get_ce(model_name):
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    mod = AutoModelForSequenceClassification.from_pretrained(
        model_name, trust_remote_code=True
    ).to(DEVICE).eval()
    return tok, mod

def ce_rerank(query, passages, tok, mod):
    pairs = [(query, p) for p in passages]
    # avoid OverflowError from huge model_max_length
    mlen = getattr(tok, "model_max_length", 512)
    mlen = mlen if mlen < 100_000 else 512
    enc = tok.batch_encode_plus(
        pairs, padding=True, truncation=True, max_length=min(512, mlen),
        return_tensors="pt"
    )
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    with torch.no_grad():
        logits = mod(**enc).logits.squeeze(-1)
        if logits.dim() > 1:
            logits = logits[:, 1]          # pick “relevant” logit for bi‑class models
    return logits.cpu().numpy()

# ─── UI ────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Vector → CE → LLM Demo", layout="wide")
st.title("🔍 Three‑step Semantic Search")

with st.sidebar:
    embed_choice = st.selectbox("Embedding model", EMBED_OPTIONS, index=0)
    ce_choice    = st.selectbox("Cross‑Encoder",    CE_OPTIONS,    index=0)
    use_llm      = st.checkbox("Enable Qwen‑LLM reranker", value=True)

query = st.text_area("Query", height=80,
                     placeholder="Paste your biomedical question…", value = "Use of lapatinib as an alternative to trastuzumab in HER2-positive breast cancer management due to concerns about cardiotoxicity")


if st.button("Run"):

    if len(query.strip()) < 5:
        st.error("Please enter a query ≥ 5 characters.")
        st.stop()

    # ─ Vector search ──────────────────────────────────────────────────────
    embedder = get_embedder(embed_choice)
    q_vec = embedder.encode(query, normalize_embeddings=True)

    client = chromadb.PersistentClient(DB_PATH)
    coll   = client.get_collection("qwen3_embedding")   # (fixed name for now)

    res = coll.query(
        query_embeddings=[q_vec.tolist()],
        n_results=CANDS_CE,
        include=["metadatas","distances"],
    )
    metas = res["metadatas"][0]
    dists = res["distances"][0]

    # ─ Column layout adapts to LLM flag ───────────────────────────────────
    cols = st.columns(3 if use_llm else 2)
    col_vec, col_ce, col_llm = cols[0], cols[1], (cols[2] if use_llm else None)

    # ─ Step 1: vector baseline ────────────────────────────────────────────
    with col_vec:
        st.subheader("Vector search")
        for m, d in zip(metas[:TOP_SHOW], dists[:TOP_SHOW]):
            render(m, "Cos dist", d)

    # ─ Step 2: CE rerank ─────────────────────────────────────────────────
    with st.spinner(f"Cross‑Encoder reranking ({ce_choice})…"):
        tok_ce, mod_ce = get_ce(ce_choice)
        abstracts = [m.get("abstract","") for m in metas]
        ce_scores = ce_rerank(query, abstracts, tok_ce, mod_ce)
    ranked_ce = sorted(zip(ce_scores, metas), key=lambda x: -x[0])[:TOP_SHOW]

    with col_ce:
        st.subheader("Cross‑Encoder")
        for score, meta in ranked_ce:
            render(meta, "CE score", score)

    # ─ Step 3: LLM rerank (optional) ─────────────────────────────────────
    if use_llm:
        with st.spinner("LLM reranking (Qwen)…"):
            qwen = QwenReranker(LLM_MODEL, device=DEVICE)
            passages = [f"Title: {m.get('title','')}. Abstract: {m.get('abstract','')}"
                        for _, m in ranked_ce]
            llm_scores = qwen.score(query, passages)
        ranked_llm = sorted(zip(llm_scores, [m for _,m in ranked_ce]), key=lambda x:-x[0])

        with col_llm:
            st.subheader("LLM (Qwen)")
            for score, meta in ranked_llm:
                render(meta, "Qwen score", score)

    st.success("Pipeline complete ✔")

