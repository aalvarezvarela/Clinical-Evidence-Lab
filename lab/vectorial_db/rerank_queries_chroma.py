import chromadb
from sentence_transformers import SentenceTransformer
import torch
import gc
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F
import numpy as np
import time
from QwenReranker import QwenReranker 
# ─── Query & runtime parameters ────────────────────────────────────────────────
QUERY = "Use of chlorthalidone as an alternative to hydrochlorothiazide in hypertension management due to hypokalemia concerns",

TOP_K = 10
TOP_N = 10
DB_PATH = "chroma_db"

# ─── Force device selection ────────────────────────────────────────────────────
USE_CPU = True  # ← ← ← Set this to False to use GPU if available

DEVICE = "cpu" if USE_CPU else ("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on device: {DEVICE}")


MODEL_COLLECTIONS = {
    # "NeuML/pubmedbert-base-embeddings": "pubmedbert",
    # "intfloat/e5-base-v2": "e5_base_v2",
    # "Alibaba-NLP/gte-large-en-v1.5": "gte_large_en",
    # "abhinand/MedEmbed-large-v0.1": "medembed_large",
    "BAAI/bge-large-en-v1.5": "bge_large_en",
    # "Qwen/Qwen3-Embedding-0.6B": "qwen3_embedding",
}

RERANKER_MODELS = [
    # "BAAI/bge-reranker-large",
    # "BAAI/bge-reranker-v2-gemma",
    "ncbi/MedCPT-Cross-Encoder",
]

def load_reranker(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, trust_remote_code=True)
    model.eval()
    model.to(DEVICE)
    return tokenizer, model


def rerank_cross_encoder(query, passages, tokenizer, model):
    pairs = [(query, passage) for passage in passages]
    max_len = getattr(tokenizer, "model_max_length", 512)
    # print(f"Max length for {model.__class__.__name__}: {max_len}")
    if max_len is None or max_len > 1e5:  # Sometimes it's set to a huge placeholder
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
    titles = [meta.get("title", None) for meta in metadatas]
    abstracts = [meta.get("abstract", None) for meta in metadatas]
    
    # Compute scores for titles
    title_scores = rerank_cross_encoder(query, titles, tokenizer, model)
    # Compute scores for abstracts
    abstract_scores = rerank_cross_encoder(query, abstracts, tokenizer, model)
    # Average
    avg_scores = (np.array(title_scores) + np.array(abstract_scores)) / 2.0
    return avg_scores, title_scores, abstract_scores

client = chromadb.PersistentClient(path=DB_PATH)

print(f"\n🔍  Query: “{QUERY}”   (top {TOP_K})\n" + "=" * 78)

for hf_name, coll_name in MODEL_COLLECTIONS.items():
    print(f"\n▶︎ Model: {hf_name}   (collection: {coll_name})\n" + "-" * 78)
    collection = client.get_collection(coll_name)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        gc.collect()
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
        tokenizer, reranker = load_reranker(reranker_name)
        start = time.time()
        avg_scores, title_scores, abstract_scores = rerank_avg_title_abstract(QUERY, metadatas, tokenizer, reranker)
        print(f"Reranking took {time.time() - start:.2f} seconds")
        # Combine and sort
        reranked = sorted(zip(avg_scores, title_scores, abstract_scores, metadatas), key=lambda x: -x[0])
        for i, (avg, title_score, abstract_score, meta) in enumerate(reranked, 1):
            title = meta.get("title",None)
            abstract = meta.get("abstract", None)
            publication_type = meta.get("publication_type", "<no publication_type>")

            print(
                f"{i:2}. {title}\n"
                f"    avg score: {avg:.4f} | title: {title_score:.4f} | abstract: {abstract_score:.4f}\n"
                f"    title: {title}\n"
                f"    publication_type: {publication_type}\n"
            )
            if i >= TOP_N:
                break
        del tokenizer, reranker
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            gc.collect()


    qwen_reranker = QwenReranker("Qwen/Qwen3-Reranker-0.6B", device=DEVICE)

    # … inside your current for-loop over MODEL_COLLECTIONS …
    # after you already collected `metadatas` from ChromaDB:

    # ------------------------------------------------------------------
    # Build doc strings (title + abstract) and run the LLM reranker
    # ------------------------------------------------------------------
    docs_for_llm = [
        f"Title: {m.get('title', '')}. Abstract: {m.get('abstract', '')}"
        for m in metadatas
    ]
    llm_scores = qwen_reranker.score(QUERY, docs_for_llm)

    # Combine with metadata and sort
    llm_reranked = sorted(zip(llm_scores, metadatas), key=lambda x: -x[0])

    print(f"\nReranking with: Qwen3-Reranker-4B")
    for i, (s, meta) in enumerate(llm_reranked, 1):
        print(
            f"{i:2}. {meta.get('title','<no title>')}\n"
            f"    LLM score: {s:.4f}\n"
            f"    publication_type: {meta.get('publication_type','<no publication_type>')}\n"
        )
        if i >= TOP_N:
            break