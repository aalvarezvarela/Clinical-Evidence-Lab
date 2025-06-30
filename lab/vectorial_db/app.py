import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
import torch
import gc

device = 'cpu'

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

password_gate()  # Call the password check first



DB_PATH = "chroma_db"

MODEL_COLLECTIONS = {
    "Qwen/Qwen3-Embedding-0.6B": "qwen3_embedding",
    "abhinand/MedEmbed-large-v0.1": "medembed_large",
    "NeuML/pubmedbert-base-embeddings": "pubmedbert",
    "intfloat/e5-base-v2": "e5_base_v2",
    "Alibaba-NLP/gte-large-en-v1.5": "gte_large_en",
    "BAAI/bge-large-en-v1.5": "bge_large_en",

}

# --- Custom labels for clarity (optional, you can edit or expand this) ---
MODEL_LABELS = {
    "Qwen/Qwen3-Embedding-0.6B": "Qwen3-Embedding-0.6B (general, 1024d)",
    "abhinand/MedEmbed-large-v0.1": "MedEmbed-large (biomedical, 1024d)",
    "NeuML/pubmedbert-base-embeddings": "PubMedBERT (biomedical, 768d)",
    "intfloat/e5-base-v2": "E5-base-v2 (general-purpose, 768d)",
    "Alibaba-NLP/gte-large-en-v1.5": "GTE-large-en-v1.5 (general, 1024d)",
    "BAAI/bge-large-en-v1.5": "BGE-large-en-v1.5 (general, 1024d)",
}

# --- Enlarge multiselect width with CSS ---
st.markdown("""
    <style>
    div[data-baseweb="select"] > div {
        min-width: 450px !important;
        max-width: 900px !important;
        width: 700px !important;
    }
    </style>
""", unsafe_allow_html=True)

st.set_page_config(
    page_title="Embedding Model Comparison Demo",
    layout="wide"
)

st.title("🔍 Semantic Search Model Comparator")

# --- Query Input (Top, prominent) ---
st.markdown("#### Enter your search query *")
query = st.text_area(
    "Query (required)",
    value="Use of chlorthalidone as an alternative to hydrochlorothiazide in the management of hypertension in adult patients with concern for hydrochlorothiazide-induced hypokalemia",
    height=100,
    key="query_input",
    help="Type your biomedical or scientific query here."
)
if not query.strip():
    st.warning("Please enter a query to proceed.")

# --- Model selection in main page (searchable) ---
st.markdown("#### 1. Select embedding models to compare")
selected_models = st.multiselect(
    label="Choose one or more embedding models",
    options=list(MODEL_COLLECTIONS.keys()),
    format_func=lambda x: f"{MODEL_LABELS.get(x, x)}   [{x}]",  # Full label plus HF model name
    default=list(MODEL_COLLECTIONS.keys()),
    help="Select which embedding models you want to run the semantic search with. You can select multiple for side-by-side comparison.",
    key="model_selector"
)

# --- Top K in sidebar for compactness ---
st.sidebar.header("Options")
top_k = st.sidebar.slider(
    "Number of top results (Top K):",
    min_value=1, max_value=50, value=15,
)

run_search = st.button("Run Search", disabled=not (query.strip() and selected_models))

if not selected_models:
    st.info("Select at least one model above.")
    st.stop()

if not run_search or not query.strip():
    st.stop()

# --- ChromaDB connection ---
client = chromadb.PersistentClient(path=DB_PATH)

cols = st.columns(len(selected_models))

for idx, hf_name in enumerate(selected_models):
    coll_name = MODEL_COLLECTIONS[hf_name]
    with cols[idx]:
        st.markdown(f"### {MODEL_LABELS.get(hf_name, hf_name)}")
        try:
            collection = client.get_collection(coll_name)
        except Exception as e:
            st.error(f"Could not load collection '{coll_name}': {e}")
            continue

        try:
                
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
                gc.collect()
            
            model = SentenceTransformer(
                hf_name,
                trust_remote_code=True,
                device = device
            )
        except Exception as e:
            st.error(f"Could not load embedding model '{hf_name}': {e}")
            continue

        # e5-style models require "query:" prefix
        if "e5" in hf_name:
            input_text = f"query: {query}"
        else:
            input_text = query

        try:
            query_vec = model.encode(input_text, normalize_embeddings=True, device = device)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
                gc.collect()
        
        except Exception as e:
            st.error(f"Failed to embed query: {e}")
            continue

        try:
            res = collection.query(
                query_embeddings=[query_vec.tolist()],
                n_results=top_k,
                include=["metadatas", "distances"],
            )
        except Exception as e:
            st.error(f"ChromaDB search error: {e}")
            continue

        for rank, (meta, dist) in enumerate(zip(res["metadatas"][0], res["distances"][0]), start=1):
            title = meta.get("title", "<no title>")
            date = meta.get("date", "<no date>")
            publication_type = meta.get("publication_type", "<no publication_type>")

            abstract = meta.get("abstract", "<no abstract>")
            st.markdown(
                f"**{rank}. {title}**  \n"
                f"<span style='font-size:0.9em;'>"
                f"🗓️ {date} &nbsp;&nbsp;|&nbsp; "
                f"**Type:** {publication_type} &nbsp;&nbsp;|&nbsp; "
                f"Cosine distance: <b>{dist:.4f}</b></span>",
                unsafe_allow_html=True,
            )
            with st.expander("Show abstract"):
                st.write(abstract)
            st.markdown("---")
        