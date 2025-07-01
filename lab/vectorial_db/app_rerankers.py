import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
import torch
import gc
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np

# --- CONFIGURABLE PASSWORD ---
PASSWORD = "Watson Holmes"

# --- Password logic ---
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

# --- Constants ---
DB_PATH = "chroma_db"
DEVICE = 'cpu'

MODEL_COLLECTIONS = {
    "Qwen/Qwen3-Embedding-0.6B": "qwen3_embedding",
    "abhinand/MedEmbed-large-v0.1": "medembed_large",
    "NeuML/pubmedbert-base-embeddings": "pubmedbert",
    "intfloat/e5-base-v2": "e5_base_v2",
    "Alibaba-NLP/gte-large-en-v1.5": "gte_large_en",
    "BAAI/bge-large-en-v1.5": "bge_large_en",
    
}

RERANKER_MODELS = [
    "ncbi/MedCPT-Cross-Encoder",
    "cross-encoder/nli-deberta-v3-large",
    "BAAI/bge-reranker-large",
    "BAAI/bge-reranker-v2-gemma",
    
]

# --- Functions ---
@st.cache_resource
def load_reranker(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, trust_remote_code=True)
    model.eval().to(DEVICE)
    return tokenizer, model


def rerank_cross_encoder(query, passages, tokenizer, model):
    pairs = [(query, passage) for passage in passages]
    max_len = getattr(tokenizer, "model_max_length", None)
    if max_len is None or max_len > 1e5: 
        max_len = 512
    encodings = tokenizer.batch_encode_plus(
        pairs,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors='pt'
    )
    encodings = {k: v.to(model.device) for k, v in encodings.items()}
    with torch.no_grad():
        outputs = model(**encodings)
        # Some models output logits, some scores; handle both
        if hasattr(outputs, "logits"):
            scores = outputs.logits.squeeze(-1)
        else:
            scores = outputs[0].squeeze(-1)
        # If scores is multi-class, take the relevant class (usually class 1)
        if scores.dim() > 1:
            scores = scores[:, 1]
        scores = scores.cpu().numpy()
    return scores


def rerank_avg_title_abstract(query, metadatas, tokenizer, model):
    titles = [m.get("title", "") for m in metadatas]
    abstracts = [m.get("abstract", "") for m in metadatas]
    title_scores = rerank_cross_encoder(query, titles, tokenizer, model)
    abstract_scores = rerank_cross_encoder(query, abstracts, tokenizer, model)
    avg_scores = (title_scores + abstract_scores) / 2
    return avg_scores, title_scores, abstract_scores

    
# --- UI ---
st.set_page_config(page_title="Semantic Search & Reranker", layout="wide")
st.title("🔍 Embedding & Reranker Comparator")

query = st.text_area(
    "Enter your query:",
    "Use of chlorthalidone as an alternative to hydrochlorothiazide in the management of hypertension in adult patients with concern for hydrochlorothiazide-induced hypokalemia"
)

col1, col2 = st.columns(2)
with col1:
    embed_model_choice = st.selectbox("Embedding Model", list(MODEL_COLLECTIONS.keys()))
with col2:
    reranker_choices = st.multiselect(
        "Reranker Models",
        options=RERANKER_MODELS,
        default=RERANKER_MODELS
    )

top_k = st.sidebar.slider("Retrieve top K (before reranking):", 5, 50, 30)
top_n = st.sidebar.slider("Show top N (after reranking):", 5, 20, 6)


if st.button("Run"):
    client = chromadb.PersistentClient(DB_PATH)
    collection = client.get_collection(MODEL_COLLECTIONS[embed_model_choice])

    with st.spinner("Encoding query..."):
        embed_model = SentenceTransformer(embed_model_choice, device=DEVICE)
        query_vec = embed_model.encode(query, normalize_embeddings=True)

    results = collection.query(
        [query_vec.tolist()], n_results=top_k, include=["metadatas", "distances"]
    )
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    # Prepare pre-ranked results (cosine)
    baseline_results = list(zip(distances, metadatas))[:top_n]

    # Create columns: first is baseline, then one per reranker
    cols = st.columns(1 + len(reranker_choices))

    # Print baseline immediately in first column
    with cols[0]:
        st.info(f"Baseline results for query: {query}")
        
        st.markdown(f"#### Baseline (Cosine Distance)")
        for rank, (dist, meta) in enumerate(baseline_results, 1):
            title = meta.get("title", "<No Title>")
            date = meta.get("date", "<no date>")
            publication_type = meta.get("publication_type", "<no publication_type>")
            abstract = meta.get("abstract", "<no abstract>")
            st.markdown(
                f"**{rank}. {title}**  \n"
                f"<span style='font-size:0.9em;'>"
                f"🗓️ {date} &nbsp;&nbsp;|&nbsp; "
                f"Type: {publication_type} &nbsp;&nbsp;|&nbsp; "
                f"Cosine distance: <b>{dist:.4f}</b>"
                f"</span>",
                unsafe_allow_html=True
            )
            with st.expander("Show Abstract"):
                st.markdown(abstract)
            st.markdown("---")
        st.success("Query encoding and initial retrieval done.")

    # For each reranker, compute and print immediately in its own column
    for idx, reranker_choice in enumerate(reranker_choices):
        with cols[1 + idx]:
            st.info(f"Running reranker: {reranker_choice}")
            tokenizer, reranker_model = load_reranker(reranker_choice)
            avg_scores, title_scores, abstract_scores = rerank_avg_title_abstract(
                query, metadatas, tokenizer, reranker_model
            )
            sorted_results = sorted(
                zip(avg_scores, title_scores, abstract_scores, metadatas),
                key=lambda x: -x[0]
            )[:top_n]
            st.success(f"{reranker_choice} done.")
            st.markdown(f"#### {reranker_choice}")
            for rank, (avg, title_score, abstract_score, meta) in enumerate(sorted_results, 1):
                title = meta.get('title', '<No Title>')
                date = meta.get("date", "<no date>")
                publication_type = meta.get('publication_type', 'N/A')
                abstract = meta.get("abstract", "No abstract available")
                st.markdown(
                    f"**{rank}. {title}**  \n"
                    f"<span style='font-size:0.9em;'>"
                    f"🗓️ {date} &nbsp;&nbsp;|&nbsp; "
                    f"Avg Score: <b>{avg:.4f}</b> &nbsp;&nbsp;|&nbsp; "
                    f"Title: {title_score:.4f} &nbsp;&nbsp;|&nbsp; "
                    f"Abstract: {abstract_score:.4f} &nbsp;&nbsp;|&nbsp; "
                    f"Type: {publication_type}"
                    f"</span>",
                    unsafe_allow_html=True
                )
                with st.expander("Show Abstract"):
                    st.markdown(abstract)
                st.markdown("---")


    gc.collect()
