import chromadb
from sentence_transformers import SentenceTransformer
import torch
import numpy as np
from ClinicalEvidenceReranker import ClinicalEvidenceReranker
from CrossEncoderReranker import CrossEncoderReranker
# ─── Query & runtime parameters ────────────────────────────────────────────────
QUERY =  "Chlorthalidone is an alternative to hydrochlorothiazide in hypertension treatment. Chlorthalidone treatment does not trigger hypokalemia."

TOP_K = 25
TOP_N = 10
DB_PATH = "chroma_db"

# ─── Force device selection ────────────────────────────────────────────────────
USE_CPU = True  # ← ← ← Set this to False to use GPU if available

DEVICE = "cpu" if USE_CPU else ("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on device: {DEVICE}")


MODEL_COLLECTIONS = {
    "NeuML/pubmedbert-base-embeddings": "pubmedbert",
    # "intfloat/e5-base-v2": "e5_base_v2",
    # "Alibaba-NLP/gte-large-en-v1.5": "gte_large_en",
    # "abhinand/MedEmbed-large-v0.1": "medembed_large",
    # "BAAI/bge-large-en-v1.5": "bge_large_en",
    "Qwen/Qwen3-Embedding-0.6B": "qwen3_embedding",
}

RERANKER_MODELS = [
    # "BAAI/bge-reranker-large",
    # "BAAI/bge-reranker-v2-gemma",
    "ncbi/MedCPT-Cross-Encoder",
]
LLM_RERANKER_MODELS = [
    "Qwen/Qwen3-Reranker-0.6B"]

client = chromadb.PersistentClient(path=DB_PATH)

print(f"\n🔍  Query: “{QUERY}”   (top {TOP_K})\n" + "=" * 78)

for hf_name, coll_name in MODEL_COLLECTIONS.items():
    print(f"\n▶︎ Model: {hf_name}   (collection: {coll_name})\n" + "-" * 78)
    collection = client.get_collection(coll_name)
   
    model = SentenceTransformer(hf_name, trust_remote_code=True, device=DEVICE)
    input_text = f"query: {QUERY}" if "e5" in hf_name else QUERY

    query_vec = model.encode(input_text, normalize_embeddings=True)
    res = collection.query(
        query_embeddings=[query_vec.tolist()],
        n_results=TOP_K,
        include=["metadatas", "distances"],
    )

    metadatas = []
    for meta in res["metadatas"][0]:
        metadatas.append(meta)


    # 5. Pretty-print results
    for rank, (meta, dist) in enumerate(zip(res["metadatas"][0], res["distances"][0]), start=1):
        title = meta.get("title", "<no title>")
        # abstract = meta.get("abstract", "<no abstract>")
        print(f"{rank:2}. {title}\n    cosine dist: {dist:.4f}\n  \n")
        if rank >= TOP_N:
            break


    # For each reranker model
    for reranker_name in RERANKER_MODELS:
        print(f"\nReranking with: {reranker_name}")
        
        
        
        reranker = CrossEncoderReranker(reranker_name, device=DEVICE)

        # Build doc strings (title + abstract) and run the reranker
        docs_for_rerank = [
            f"Title: {m.get('title', '')}. Abstract: {m.get('abstract', '')}"
            for m in metadatas
        ]
        reranked_scores = reranker.score(QUERY, docs_for_rerank)

        # Combine with metadata and sort
        reranked = sorted(zip(reranked_scores, metadatas), key=lambda x: -x[0])

        for i, (s, meta) in enumerate(reranked, 1):
            print(
                f"{i:2}. {meta.get('title','<no title>')}\n"
                f"    Reranker score: {s:.4f}\n"
                f"    publication_type: {meta.get('publication_type','<no publication_type>')}\n"
            )
            if i >= TOP_N:
                break
    # Run the LLM reranker
    for reranker_name in LLM_RERANKER_MODELS:
        print(f"\nReranking with LLM: {reranker_name}")
        
        reranker = ClinicalEvidenceReranker(reranker_name, device=DEVICE)

        # Build doc strings (title + abstract) and run the reranker
        docs_for_rerank = [
            f"Title: {m.get('title', '')}. Abstract: {m.get('abstract', '')}"
            for m in metadatas
        ]
        pairs            = [(QUERY, doc) for doc in docs_for_rerank]
        score_matrix     = reranker.compute_scores(pairs)     
        
        labels = list(reranker.label_token_ids.keys())
        enriched = [
            {
                "meta"  : meta,
                "probs" : probs,                    # [support, neutral, against]
                "best"  : labels[int(np.argmax(probs))],
            }
            for meta, probs in zip(metadatas, score_matrix)
        ]
            
            
        # Combine with metadata and sort
        reranked = sorted(zip(reranked_scores, metadatas), key=lambda x: -x[0])
        enriched.sort(key=lambda x: -x["probs"][0])

        

        print(f"\nTop {TOP_N} ranked by support of claim:")
        for rank, entry in enumerate(enriched[:TOP_N], 1):
            p_sup, p_against, p_neu = entry["probs"]
            title   = entry["meta"].get("title", "<no title>")
            best    = entry["best"]
            print(
                f"{rank:2}. {title}\n"
                f"      support={p_sup:.2%} | against={p_against:.2%} | neutral={p_neu:.2%}"
                f"   →  {best}"
            )