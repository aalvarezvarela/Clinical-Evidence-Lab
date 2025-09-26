# app_query_all_database.py  ────────────────────────────────────────────────
import streamlit as st, chromadb, torch, gc, os, sys
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import re
import gc
import torch
import numpy as np

import pandas as pd
import io

from dotenv import load_dotenv
from get_openai_summary import get_openai_summary  



# ─── env & paths ───────────────────────────────────────────────────────────
load_dotenv()
REPO_PATH = os.getenv("REPO_PATH") or "."
sys.path.append(REPO_PATH)
from src.rerankers.QwenReranker import QwenReranker

# DB_PATH     = "all_abstracts_chroma_db"
DB_PATH = "2013_2025_chroma"
DEVICE      = "cpu"            # change to "cuda" if you have a GPU
# Show Results Count (TOP_SHOW) is now a frontend parameter
# Remove static TOP_SHOW and set via sidebar
CANDS_CE    = 250              # docs passed from vector search to CE stage

# ─── model menus ───────────────────────────────────────────────────────────
EMBED_OPTIONS = ["Qwen/Qwen3-Embedding-0.6B"]                    # easily extend later
CE_OPTIONS    = [
    "ncbi/MedCPT-Cross-Encoder",
    # "cross-encoder/nli-deberta-v3-large",
    # "BAAI/bge-reranker-large",
]
LLM_MODEL = "Qwen/Qwen3-Reranker-0.6B"

# OpenAI model identifiers
GPT_4_MODEL = "gpt-4.1-2025-04-14"
GPT_5_MODEL = "gpt-5"

default_query = 'Safety of a single 1 mg intramuscular haloperidol dose in a pediatric patient with acute agitation.'

def cleanup_memory():
    # Clean up Streamlit cache (optional)
    # st.cache_resource.clear()  # Uncomment if you want to clear Streamlit cache as well

    # Clean up Python memory
    gc.collect()
    # # Clean up PyTorch CUDA memory
    # if torch.cuda.is_available():
    #     torch.cuda.empty_cache()
    #     torch.cuda.ipc_collect()

def linkify_dois(text):
    """
    Convert DOIs in the text to Markdown links.
    E.g., '10.1016/j.jacc.2020.01.001' -> '[10.1016/j.jacc.2020.01.001](https://doi.org/10.1016/j.jacc.2020.01.001)'
    """
    # DOI pattern: matches standard DOIs (case-insensitive)
    doi_regex = r'10\.\d{4,9}/[-._;()/:A-Z0-9]+'
    # Substitute DOI with Markdown link
    return re.sub(doi_regex, lambda m: f'[{m.group(0)}](https://doi.org/{m.group(0)})', text, flags=re.I)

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

# @st.cache_resource(show_spinner=False)
# def get_embedder(name):
#     return SentenceTransformer(name, device=DEVICE, trust_remote_code=True)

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

@st.cache_resource(show_spinner=True)     # ① keep it alive across reruns
def get_collection(db_path: str, name: str):
    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_collection(name)
    try:
        sample = collection.peek(1)  # forces metadata/index load
        
        dim = len(sample["embeddings"][0]) if "embeddings" in sample else 1536
        _ = collection.query(
            query_embeddings=[np.zeros(dim).tolist()],
            n_results=1,
            include=["distances"]
        )
    except Exception as e:
        print("Warm-up failed:", e)
        raise e
    
    return collection


#Load Vectorial Database
collection = get_collection(DB_PATH, "qwen3_embedding")   

PASSWORD = "Watson Holmes"
def password_gate():
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False
    if not st.session_state["authenticated"]:
        st.title("🔐 Scientific Evidence Module")
        pwd = st.text_input("Enter password to access the app:", type="password")
        if st.button("Login"):
            if pwd == PASSWORD:
                st.session_state["authenticated"] = True
                st.rerun()
            else:
                st.error("Incorrect password.")
        st.stop()
password_gate()


# ─── UI ────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Vector → CE → LLM Demo", layout="wide")
st.title("🔍 Three‑step Semantic Search")

with st.sidebar:
    embed_choice = st.selectbox("Embedding model", EMBED_OPTIONS, index=0)
    ce_choice    = st.selectbox("Cross‑Encoder", CE_OPTIONS, index=0)
    use_summary_4  = st.checkbox("Show bibliography summary (GPT‑4.1)", value=False)
    use_summary_gpt5 = st.checkbox("Show bibliography summary (GPT‑5)", value=True)
    use_llm      = st.checkbox("Enable Qwen‑LLM reranker", value=True)

    top_show = st.number_input(
        "Number of Results to Display (Top N)",
        min_value=10,
        max_value=40,
        value=20,
        step=1,
        help="Set how many top results to show in each section."
    )



query = st.text_area("Query", height=80,
                     placeholder="Paste your biomedical question…", value = default_query)

# Use sidebar parameter for TOP_SHOW
if 'top_show' in locals():
    TOP_SHOW = int(top_show)
else:
    TOP_SHOW = 20


if st.button("Run"):

    if len(query.strip()) < 5:
        st.error("Please enter a valid query (at least 5 characters)")
        st.stop()
    st.info("Running pipeline…")

    # ─ Vector search ──────────────────────────────────────────────────────
    embedder = SentenceTransformer(embed_choice, device=DEVICE, trust_remote_code=True)
    q_vec = embedder.encode(query, normalize_embeddings=True)
    del embedder  # free memory
    # Cleanup memory after embedding
    cleanup_memory()
    
    #print a message that the pipeline is starting
    st.info("Starting vectorial database search...")

    topkpapers = collection.query(
        query_embeddings=[q_vec.tolist()],
        n_results=CANDS_CE,
        include=["metadatas","distances"],
    )
    
    metas = topkpapers["metadatas"][0]
    dists = topkpapers["distances"][0]
    st.success(f"Found {len(metas):,} candidates in vector search. Computing rerankers…")

    # ─ Step 2: CE rerank ─────────────────────────────────────────────────
    with st.spinner(f"Cross‑Encoder reranking ({ce_choice})…"):
        tok_ce, mod_ce = get_ce(ce_choice)
        abstracts = [m.get("abstract","") for m in metas]
        ce_scores = ce_rerank(query, abstracts, tok_ce, mod_ce)
    ranked_ce = sorted(zip(ce_scores, metas), key=lambda x: -x[0])[:TOP_SHOW]
    del tok_ce, mod_ce, topkpapers
    with st.spinner("Cleaning memory..."):
        cleanup_memory()
# ─ Summaries (GPT‑4.1 / GPT‑o1) ───────────────────────────────────────
    if use_summary_4 or use_summary_gpt5:
        st.subheader("Summary of Bibliography")
        top_ce_metas = [m for _, m in ranked_ce[:int(TOP_SHOW//2)]]

        if use_summary_4:
            with st.spinner("Generating summary with GPT‑4.1…"):
                summary_4 = get_openai_summary(
                    query=query,
                    top_ce_metas=top_ce_metas,
                    top_k=TOP_SHOW,
                    model=GPT_4_MODEL,
                    print_summary=False,
                )
            st.markdown("#### GPT‑4.1 Summary")
            st.markdown(linkify_dois(summary_4))

        if use_summary_gpt5:
            with st.spinner("Generating summary with GPT‑5…"):
                summary_gpt5 = get_openai_summary(
                    query=query,
                    top_ce_metas=top_ce_metas,
                    top_k=TOP_SHOW,
                    model=GPT_5_MODEL,
                    print_summary=False,
                )
            st.markdown("#### GPT‑5 Summary")
            st.markdown(linkify_dois(summary_gpt5))

        st.markdown("---")

    if use_llm:
        st.info("Running LLM reranking (Qwen)…")
    
        # ─ Column layout adapts to LLM flag ───────────────────────────────────
    cols = st.columns(3 if use_llm else 2)
    col_vec, col_ce, col_llm = cols[0], cols[1], (cols[2] if use_llm else None)

    # ─ Step 1: vector baseline ────────────────────────────────────────────
    with col_vec:
        st.subheader("Initial Vector search")
        vec_results = []
        for m, d in zip(metas[:TOP_SHOW], dists[:TOP_SHOW]):
            render(m, "Cosine distance", d)
            vec_results.append({
                "Title": m.get("title", "<no title>"),
                "Date": m.get("publication_date", m.get("date", "<no date>")),
                "Type": m.get("publication_types", m.get("publication_type","<no type>")),
                "DOI": m.get("doi", ""),
                "Abstract": m.get("abstract", "No abstract"),
                "Cosine Distance": d
            })
        if vec_results:
            vec_df = pd.DataFrame(vec_results)
            st.session_state["vec_df"] = vec_df
            vec_buffer = io.BytesIO()
            vec_df.to_excel(vec_buffer, index=False)
            st.download_button(
                label="Download Vector Search Results as Excel",
                data=vec_buffer.getvalue(),
                file_name="vector_search_results.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
    
    with col_ce:
        st.subheader("Cross‑Encoder ranking")
        ce_results = []
        for score, meta in ranked_ce:
            render(meta, "CE score", score)
            ce_results.append({
                "Title": meta.get("title", "<no title>"),
                "Date": meta.get("publication_date", meta.get("date", "<no date>")),
                "Type": meta.get("publication_types", meta.get("publication_type","<no type>")),
                "DOI": meta.get("doi", ""),
                "Abstract": meta.get("abstract", "No abstract"),
                "CE Score": score
            })
        if ce_results:
            ce_df = pd.DataFrame(ce_results)
            st.session_state["ce_df"] = ce_df
            ce_buffer = io.BytesIO()
            ce_df.to_excel(ce_buffer, index=False)
            st.download_button(
                label="Download CE Ranking Results as Excel",
                data=ce_buffer.getvalue(),
                file_name="ce_ranking_results.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

    # ─ Step 3: LLM rerank (optional) ─────────────────────────────────────
    if use_llm and col_llm:
        with st.spinner("LLM reranking (Qwen)…"):

            qwen = QwenReranker(LLM_MODEL, device=DEVICE)

            passages = [
                f"Title: {m.get('title','')}. Abstract: {m.get('abstract','')}"
                for _, m in ranked_ce
            ]

            BATCH = 2                       # tune to your GPU/CPU memory
            llm_scores = np.empty(len(passages), dtype=np.float32)

            prog = st.progress(0.0, text="Scoring passages…")
            for i in range(0, len(passages), BATCH):
                chunk = passages[i : i + BATCH]
                scores_chunk = qwen.score(query, chunk)   # → list/ndarray

                llm_scores[i : i + len(scores_chunk)] = scores_chunk

                gc.collect()
                prog.progress((i + len(chunk)) / len(passages))
            prog.empty()

        ranked_llm = sorted(
            zip(llm_scores, [m for _, m in ranked_ce]), key=lambda x: -x[0]
        )

        with col_llm:
            st.subheader("LLM (Qwen) ranking")
            llm_results = []
            for score, meta in ranked_llm:
                render(meta, "Qwen score", score)
                llm_results.append({
                    "Title": meta.get("title", "<no title>"),
                    "Date": meta.get("publication_date", meta.get("date", "<no date>")),
                    "Type": meta.get("publication_types", meta.get("publication_type","<no type>")),
                    "DOI": meta.get("doi", ""),
                    "Abstract": meta.get("abstract", "No abstract"),
                    "LLM Score": score
                })
            if llm_results:
                llm_df = pd.DataFrame(llm_results)
                st.session_state["llm_df"] = llm_df 
                llm_buffer = io.BytesIO()
                llm_df.to_excel(llm_buffer, index=False)
                st.download_button(
                    label="Download LLM Ranking Results as Excel",
                    data=llm_buffer.getvalue(),
                    file_name="llm_ranking_results.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )
        del qwen, ranked_llm, llm_scores
        with st.spinner("Cleaning memory..."):
            cleanup_memory()

    st.success("Pipeline complete ✔")

