import chromadb
from sentence_transformers import SentenceTransformer
import torch
import gc
# ─── Query & runtime parameters ────────────────────────────────────────────────
QUERY = "Use of trastuzumab-emtansine (T-DM1) as an alternative to Pertuzumab in HER2-positive breast cancer Bolivian patients"  # your query here
TOP_K = 5  # how many results per model
DB_PATH = "chroma_db"  # path to your persistent DB

# Mapping MUST match the collections you created earlier
MODEL_COLLECTIONS = {
    "NeuML/pubmedbert-base-embeddings": "pubmedbert",
    "intfloat/e5-base-v2": "e5_base_v2",
    "Alibaba-NLP/gte-large-en-v1.5": "gte_large_en",
    "abhinand/MedEmbed-large-v0.1": "medembed_large",
    "BAAI/bge-large-en-v1.5": "bge_large_en",
    "Qwen/Qwen3-Embedding-0.6B": "qwen3_embedding",
}

# ─── Connect to the database ───────────────────────────────────────────────────
client = chromadb.PersistentClient(path=DB_PATH)

print(f"\n🔍  Query: “{QUERY}”   (top {TOP_K})\n" + "=" * 78)

# ─── Loop through every model / collection ─────────────────────────────────────
for hf_name, coll_name in MODEL_COLLECTIONS.items():
    print(f"\n▶︎ Model: {hf_name}   (collection: {coll_name})\n" + "-" * 78)

    # 1. Load collection (assumes it exists)
    collection = client.get_collection(coll_name)
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        gc.collect()
    # 2. Load embedding model through SentenceTransformers
    model = SentenceTransformer(
        hf_name,
        trust_remote_code=True,  # allow custom HF model code
        # device will auto-select GPU if available
    )

    if "e5" in hf_name:
        input_text = f"query: {QUERY}"
    else:
        input_text = QUERY
    # 3. Embed query (unit-norm thanks to normalize_embeddings=True)
    query_vec = model.encode(input_text, normalize_embeddings=True)

    # 4. Similarity search in Chroma
    res = collection.query(
        query_embeddings=[query_vec.tolist()],
        n_results=TOP_K,
        include=["metadatas", "distances"],
    )

    # 5. Pretty-print results
    for rank, (meta, dist) in enumerate(zip(res["metadatas"][0], res["distances"][0]), start=1):
        title = meta.get("title", "<no title>")
        abstract = meta.get("abstract", "<no abstract>")
        print(f"{rank:2}. {title}\n    cosine dist: {dist:.4f}\n    abstract: {abstract}\n")
