import chromadb
from sentence_transformers import SentenceTransformer
import torch
import gc
from dotenv import load_dotenv
import sys
import os

load_dotenv()

REPO_PATH = os.getenv("REPO_PATH")
sys.path.append(REPO_PATH)

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F
from src.rerankers.QwenReranker import QwenReranker
from get_openai_summary import get_openai_summary

# ─── Query & runtime parameters ────────────────────────────────────────────────
QUERY = "Use of lapatinib as an alternative to trastuzumab in HER2-positive breast cancer management due to concerns about cardiotoxicity"

TOP_N = 100  # Number of candidates for first reranker
TOP_K = 10   # Number for final output (after second reranker)

DB_PATH = "all_abstracts_chroma_db"

USE_CPU = True
DEVICE = "cpu" if USE_CPU else ("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on device: {DEVICE}")

COLLECTION_NAME = "qwen3_embedding"  # change as appropriate for your db

FIRST_RERANKER = "ncbi/MedCPT-Cross-Encoder"
SECOND_RERANKER = "Qwen/Qwen3-Reranker-0.6B"

# ─── Helper functions ─────────────────────────────────────────────────────────

def load_reranker(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, trust_remote_code=True)
    model.eval()
    model.to(DEVICE)
    return tokenizer, model

def rerank_cross_encoder(query, passages, tokenizer, model):
    pairs = [(query, passage) for passage in passages]
    max_len = getattr(tokenizer, "model_max_length", 512)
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
        scores = outputs.logits.squeeze(-1) if hasattr(outputs, "logits") else outputs[0].squeeze(-1)
        if scores.dim() > 1:
            scores = scores[:, 1]
        scores = scores.cpu().numpy()
    return scores

# ─── MAIN LOGIC ───────────────────────────────────────────────────────────────

client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_collection(COLLECTION_NAME)

# 1. Encode query with correct model
model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", trust_remote_code=True, device=DEVICE)
input_text = QUERY
query_vec = model.encode(input_text, normalize_embeddings=True)

# 2. Get top N candidates by vector similarity
res = collection.query(
    query_embeddings=[query_vec.tolist()],
    n_results=TOP_N,
    include=["metadatas", "documents", "distances"],
)

metadatas = res["metadatas"][0]
documents = res["documents"][0]

# Print Top K after ChromaDB search (vector similarity)
print(f"\nTop {TOP_K} after ChromaDB vector search:")
for i, (meta, dist) in enumerate(zip(metadatas[:TOP_K], res["distances"][0][:TOP_K]), 1):
    print(
        f"{i:2}. {meta.get('title', '<no title>')}\n"
        f"    cosine distance: {dist:.4f}\n"
        f"    publication_type: {meta.get('publication_types', '<no publication_type>')}\n"
        f"    publication_date: {meta.get('publication_date', '<no publication_date>')}\n"
    )

# 3. First reranking: Cross-Encoder
tokenizer, ce_model = load_reranker(FIRST_RERANKER)
abstracts = [meta.get("abstract", "") for meta in metadatas]
ce_scores = rerank_cross_encoder(QUERY, abstracts, tokenizer, ce_model)
del tokenizer, ce_model
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()

# 4. Sort by cross-encoder scores, select top K
sorted_ce = sorted(zip(ce_scores, metadatas, documents), key=lambda x: -x[0])
top_ce = sorted_ce[:TOP_K]
top_ce_metas = [m for _, m, _ in top_ce]

print(f"\nTop {TOP_K} after first reranking (Cross-Encoder):")
for i, (score, meta, _) in enumerate(top_ce, 1):
    print(f"{i:2}. {meta.get('title', '<no title>')}  [CE score: {score:.4f}]")


summary = get_openai_summary(
    query=QUERY,
    top_ce_metas=top_ce_metas,
    top_k=4,
    model= "o3-2025-04-16",
    print_summary=True
)

# 5. Second reranking: Qwen3-Reranker-0.6B
qwen_reranker = QwenReranker(SECOND_RERANKER, device=DEVICE)
docs_for_llm = [
    f"Title: {m.get('title', '')}. Abstract: {m.get('abstract', '')}"
    for m in top_ce_metas
]
llm_scores = qwen_reranker.score(QUERY, docs_for_llm)
final_ranking = sorted(zip(llm_scores, top_ce_metas), key=lambda x: -x[0])
print(f"\nFinal Top {TOP_K} after Qwen3-Reranker:")
for i, (score, meta) in enumerate(final_ranking, 1):
    print(
        f"{i:2}. {meta.get('title','<no title>')}\n"
        f"    Qwen score: {score:.4f}\n"
        f"    publication_type: {meta.get('publication_types','<no publication_type>')}\n"
        f"    publication_date: {meta.get('publication_date', '<no publication_date>')}\n"
        f"    doi: {meta.get('doi', '<no doi>').split('\n')[0]}\n"
        f"    abstract: {meta.get('abstract', '<no abstract>')}\n"
    )