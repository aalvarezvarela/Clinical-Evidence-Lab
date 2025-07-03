import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
import numpy as np

from ClinicalEvidenceReranker import ClinicalEvidenceReranker
from CrossEncoderReranker import CrossEncoderReranker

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

# --- CONFIG ----
DB_PATH = "chroma_db"
DEVICE = "cpu"

MODEL_COLLECTIONS = {
    "Qwen/Qwen3-Embedding-0.6B": "qwen3_embedding",
    "NeuML/pubmedbert-base-embeddings": "pubmedbert",
    # add more if needed
}
RERANKER_MODELS = [
    "Qwen/Qwen3-Reranker-0.6B",  
    "ncbi/MedCPT-Cross-Encoder",  
    "cross-encoder/nli-deberta-v3-large",# cross-encoder
    "BAAI/bge-reranker-large",               # reranker
               # LLM reranker
    # ...add more as needed
]

# --- UI ---
st.set_page_config(page_title="Semantic Search & Reranker", layout="wide")
st.title("🔍 Embedding & Reranker Comparator")

query = st.text_area(
    "Enter your query:",
    ""
)
if not query:
    # Raise error if no query is provided
    st.warning("Please enter a query to proceed.")


col1, col2 = st.columns(2)
with col1:
    embed_model_choice = st.selectbox("Embedding Model", list(MODEL_COLLECTIONS.keys()))
with col2:
        reranker_choices = st.multiselect(
        "Reranker Models (CrossEncoder & LLM)", 
        options=RERANKER_MODELS,
        default=RERANKER_MODELS
    )

top_k = st.sidebar.slider("Retrieve top K (before reranking):", 5, 50, 20)
top_n = st.sidebar.slider("Show top N (after reranking):", 5, 20, 10)

if top_k < top_n:
    st.warning("Top K should be greater than or equal to Top N. Adjusting Top K to match Top N.")
    top_k = top_n

if st.button("Run"):
    if len(query) < 5:
        st.error("Enter a Valid Query (at least 5 characters).")
        st.stop()
    client = chromadb.PersistentClient(DB_PATH)
    collection = client.get_collection(MODEL_COLLECTIONS[embed_model_choice])

    with st.spinner("Encoding query..."):
        embed_model = SentenceTransformer(embed_model_choice, device=DEVICE)
        input_text = f"query: {query}" if "e5" in embed_model_choice else query
        query_vec = embed_model.encode(input_text, normalize_embeddings=True)

    results = collection.query(
        [query_vec.tolist()], n_results=top_k, include=["metadatas", "distances"]
    )
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    # Prepare pre-ranked results (cosine)
    baseline_results = list(zip(distances, metadatas))[:top_n]

    # How many result columns to make
    rerank_cols = reranker_choices.copy()

    cols = st.columns(1 + len(rerank_cols))

    # ---- Baseline (Cosine) column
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

    # ---- CrossEncoder rerankers
    for idx, reranker_choice in enumerate(reranker_choices):
        with cols[1 + idx]:
            st.info(f"Running reranker: {reranker_choice}")
            
            #LLM reranker logic
            if "Qwen/Qwen3-Reranker" in reranker_choice:
                st.info("This is an LLM reranker, it may take a while to compute scores.")
                reranker = ClinicalEvidenceReranker(reranker_choice, device=DEVICE)
                docs_for_rerank = [
                    f"Title: {m.get('title', '')}. Abstract: {m.get('abstract', '')}"
                    for m in metadatas
                ]
                pairs = [(query, doc) for doc in docs_for_rerank]
                score_matrix = reranker.compute_scores(pairs)
                labels = list(reranker.label_token_ids.keys())
                enriched = [
                    {
                        "meta": meta,
                        "probs": probs,
                        "best": labels[int(np.argmax(probs))],
                    }
                    for meta, probs in zip(metadatas, score_matrix)
                ]
                # Sort by "support"
                enriched.sort(key=lambda x: -x["probs"][0])
                st.success(f"{reranker_choice} done.")
                st.markdown(f"#### {reranker_choice} (LLM)")
                for rank, entry in enumerate(enriched[:top_n], 1):
                    p_sup, p_against, p_neu = entry["probs"]
                    meta = entry["meta"]
                    title = meta.get("title", "<no title>")
                    date = meta.get("date", "<no date>")
                    publication_type = meta.get("publication_type", "<no publication_type>")
                    best = entry["best"]
                    abstract = meta.get("abstract", "No abstract available")
                    st.markdown(
                        f"**{rank}. {title}**  \n"
                        f"<span style='font-size:0.9em;'>"
                        f"🗓️ {date} &nbsp;&nbsp;|&nbsp; "
                        f"Type: {publication_type} &nbsp;&nbsp;|&nbsp; "
                        f"support={p_sup:.2%} | against={p_against:.2%} | neutral={p_neu:.2%} "
                        f"→ <b>{best}</b>"
                        f"</span>",
                        unsafe_allow_html=True
                    )
                    with st.expander("Show Abstract"):
                        st.markdown(abstract)
                    st.markdown("---")
                del reranker
            # CrossEncoder reranker logic
            else:
                reranker = CrossEncoderReranker(reranker_choice, device=DEVICE)
                docs_for_rerank = [
                    f"Title: {m.get('title', '')}. Abstract: {m.get('abstract', '')}"
                    for m in metadatas
                ]
                scores = reranker.score(query, docs_for_rerank)
                sorted_results = sorted(
                    zip(scores, metadatas),
                    key=lambda x: -x[0]
                )[:top_n]
                st.success(f"{reranker_choice} done.")
                st.markdown(f"#### {reranker_choice}")
                for rank, (score, meta) in enumerate(sorted_results, 1):
                    title = meta.get('title', '<No Title>')
                    date = meta.get("date", "<no date>")
                    publication_type = meta.get('publication_type', 'N/A')
                    abstract = meta.get("abstract", "No abstract available")
                    st.markdown(
                        f"**{rank}. {title}**  \n"
                        f"<span style='font-size:0.9em;'>"
                        f"🗓️ {date} &nbsp;&nbsp;|&nbsp; "
                        f"Score: <b>{score:.4f}</b> &nbsp;&nbsp;|&nbsp; "
                        f"Type: {publication_type}"
                        f"</span>",
                        unsafe_allow_html=True
                    )
                    with st.expander("Show Abstract"):
                        st.markdown(abstract)
                    st.markdown("---")
                # Clean up
                del reranker

  