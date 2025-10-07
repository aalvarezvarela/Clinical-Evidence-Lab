import os
import sys
import time
from typing import Any, Dict, List, Optional

import chromadb
import dotenv
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

dotenv.load_dotenv()

# Add the src directory to the path to import QwenReranker
REPO_PATH = os.getenv("REPO_PATH", "/home/panchojasen/Projects/Watson-Holmes-Lab")
sys.path.append(REPO_PATH)


from src.rerankers.QwenReranker import QwenReranker

# ------------------------------------------------------------------------------
# Configuration variables (edit these)
# ------------------------------------------------------------------------------

CHROMA_DIR = f"{REPO_PATH}/data/clinical_guidelines/guideline_emb/first_try/chroma_db"
MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"

QUERY = """
Liposomal amphotericin B (AmBisome) is an off-label alternative for cutaneous leishmaniasis, typically given intravenously at 3 mg/kg daily on days 1–5 and 10 or 1–7 (total 18–21 mg/kg).
"""

# SECTION = "chunks"        # options: "chunks", "tables", "expanded", "all"
PDF_NAME_FILTER = None    # e.g. "Leishmaniasis" or None
TOP_K = 10
USE_RERANKER = True       # Whether to use QwenReranker for reranking
SPLIT_SENTENCES = True   # Whether to split chunks into sentences for reranking
RERANKER_DEVICE = "cpu"   # Device for QwenReranker: "cpu" or "cuda"
# ------------------------------------------------------------------------------


SECTIONS = ("chunks", "tables", "expanded")


def load_embedder(model_id: str) -> SentenceTransformer:
    """Load the embedding model."""
    return SentenceTransformer(model_id)


def get_client(chroma_dir: str) -> Any:
    """Connect to Chroma persistent client."""
    return chromadb.PersistentClient(path=chroma_dir, settings=Settings(allow_reset=True))


def get_collections(client: Any) -> Dict[str, Any]:
    """Retrieve or create the Chroma collections."""
    return {
        "chunks": client.get_or_create_collection(name="guidelines_chunks", metadata={"hnsw:space": "cosine"}),
        "tables": client.get_or_create_collection(name="guidelines_tables", metadata={"hnsw:space": "cosine"}),
        "expanded": client.get_or_create_collection(name="guidelines_expanded", metadata={"hnsw:space": "cosine"}),
    }

def embed_query(embedder: SentenceTransformer, text: str) -> List[float]:
    """Encode a text query into an embedding."""
    vec = embedder.encode([text], convert_to_numpy=True, normalize_embeddings=True)
    return vec[0].tolist()

def search_one_section(
    collection,
    query_embedding: list[float],
    k: int,
    pdf_name_filter: str | None = None,
) -> dict:
    where = {"pdf_name": pdf_name_filter} if pdf_name_filter else None
    return collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        where=where,
        include=["documents", "metadatas", "distances"],  # removed "ids"
    )


def flatten_result(section_name: str, res: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flatten Chroma query result into a list of dictionaries."""
    if not res or not res.get("ids"):
        return []
    out = []
    ids = res["ids"][0]
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]
    for i in range(len(ids)):
        out.append(
            {
                "id": ids[i],
                "section": section_name,
                "document": docs[i],
                "metadata": metas[i],
                "distance": dists[i],
            }
        )
    return out


def merge_and_topk(all_hits: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
    """Merge results from all sections and take top-k by cosine distance."""
    all_hits_sorted = sorted(all_hits, key=lambda x: x["distance"])
    return all_hits_sorted[:k]

def split_into_sentences(text: str) -> List[str]:
    """Split text into sentences using period followed by space or newline as delimiter."""
    import re

    # Split on period followed by whitespace (space, newline, tab, etc.)
    sentences = re.split(r'\.\s+', text)
    # Clean up and filter out empty sentences
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences


def rerank_with_qwen(query: str, results: List[Dict[str, Any]], 
                     split_sentences: bool = False, device: str = "cpu") -> List[Dict[str, Any]]:
    """Rerank results using QwenReranker."""
    if not results:
        return results
    
    print(f"🔹 Loading QwenReranker on device: {device}")
    reranker = QwenReranker(device=device)
    start_time = time.time()
    documents_to_score = []
    result_mapping = []  # To map back to original results
    
    if split_sentences:
        print("🔹 Splitting chunks into sentences for reranking...")
        for i, result in enumerate(results):
            if result["metadata"].get("section") == "chunks":
                sentences = split_into_sentences(result["document"])
                for j, sentence in enumerate(sentences):
                    documents_to_score.append(sentence)
                    result_mapping.append({
                        "original_index": i,
                        "sentence_index": j,
                        "is_sentence": True,
                        "original_result": result
                    })
            else:
                # For non-chunk sections, keep as is
                documents_to_score.append(result["document"])
                result_mapping.append({
                    "original_index": i,
                    "sentence_index": None,
                    "is_sentence": False,
                    "original_result": result
                })
    else:
        # No sentence splitting
        documents_to_score = [result["document"] for result in results]
        result_mapping = [{
            "original_index": i,
            "sentence_index": None,
            "is_sentence": False,
            "original_result": result
        } for i, result in enumerate(results)]
    
    print(f"🔹 Reranking {len(documents_to_score)} documents...")
    scores = reranker.score(query, documents_to_score)
    
    # Create new results with reranker scores
    reranked_results = []
    for i, (score, mapping) in enumerate(zip(scores, result_mapping)):
        result_copy = mapping["original_result"].copy()
        result_copy["reranker_score"] = score
        
        if mapping["is_sentence"]:
            result_copy["document"] = documents_to_score[i]  # Use the sentence
            result_copy["sentence_index"] = mapping["sentence_index"]
            result_copy["original_document"] = mapping["original_result"]["document"]
        
        reranked_results.append(result_copy)
    
    # Sort by reranker score (descending)
    reranked_results.sort(key=lambda x: x["reranker_score"], reverse=True)
    print(f"🔹 Reranking completed in {time.time() - start_time:.2f} seconds.")
    return reranked_results


def pretty_print(results: list[dict], query: str, show_reranker_score: bool = False) -> None:
    print("\nQuery:", query)
    if not results:
        print("No results.")
        return
    print(f"Top {len(results)} results")
    if show_reranker_score:
        print("Results ranked by QwenReranker score:")
    print("=" * 80)
    for i, r in enumerate(results, 1):
        meta = r.get("metadata", {})
        pdf_name = meta.get("pdf_name", "unknown")
        section = meta.get("section", "unknown")
        position = meta.get("position", "na")
        distance = r.get("distance", None)
        sim = r.get("similarity", None)
        reranker_score = r.get("reranker_score", None)
        sentence_idx = r.get("sentence_index", None)
        
        snippet = (r["document"] or "")[:600].replace("\n", " ")
        if len(r["document"] or "") > 600:
            snippet += "..."
        
        # Build the info line
        info_parts = [f"pdf_name={pdf_name}", f"section={section}", f"position={position}"]
        
        if reranker_score is not None:
            info_parts.append(f"reranker_score={reranker_score:.4f}")
        if sim is not None:
            info_parts.append(f"similarity={sim:.4f}")
        elif distance is not None:
            info_parts.append(f"distance={distance:.4f}")
        if sentence_idx is not None:
            info_parts.append(f"sentence={sentence_idx}")
        
        print(f"{i}. {' | '.join(info_parts)}")
        print(f"    {snippet}")
        print("-" * 80)


def rerank_guidelines(query: str = QUERY, top_k: int = TOP_K, 
         pdf_name_filter: Optional[str] = PDF_NAME_FILTER,
         split_sentences: bool = SPLIT_SENTENCES, reranker_device: str = RERANKER_DEVICE):
    
    
    print(f"🔹 Loading Chroma from: {CHROMA_DIR}")
    print(f"🔹 Model: {MODEL_ID}")
    print(f"🔹 Query: '{query}' ")
    if pdf_name_filter:
        print(f"🔹 PDF Filter: {pdf_name_filter}")
    
    print(f"🔹 Using QwenReranker on device: {reranker_device}")
    if split_sentences:
        print(f"🔹 Will split chunks into sentences for reranking")

    client = get_client(CHROMA_DIR)
    cols = get_collections(client)
    embedder = load_embedder(MODEL_ID)
    q_emb = embed_query(embedder, query)

    # For the new requirements: get top 10 chunks and top 10 tables specifically
   
    print("🔹 Getting top 10 chunks and top 10 tables...")
    
    # Get chunks
    chunks_res = search_one_section(cols["chunks"], q_emb, k=5, pdf_name_filter=pdf_name_filter)
    chunks_hits = flatten_result("chunks", chunks_res)
    
    # Get tables
    tables_res = search_one_section(cols["tables"], q_emb, k=5, pdf_name_filter=pdf_name_filter)
    tables_hits = flatten_result("tables", tables_res)
    
    # Combine all hits
    all_hits = chunks_hits + tables_hits
    
    print(f"🔹 Retrieved {len(chunks_hits)} chunks and {len(tables_hits)} tables")
    
    # Rerank using QwenReranker
    reranked_results = rerank_with_qwen(query, all_hits, split_sentences, reranker_device)
    
    # Take top_k from reranked results
    final_results = reranked_results[:top_k]
    
    pretty_print(final_results, query, show_reranker_score=True)
        


if __name__ == "__main__":

    query = QUERY
    top_k = TOP_K
    pdf_name_filter = PDF_NAME_FILTER  # e.g. "Leishmaniasis" or None
    split_sentences = SPLIT_SENTENCES
    reranker_device = RERANKER_DEVICE
    
    rerank_guidelines(query=query, top_k=top_k, pdf_name_filter=pdf_name_filter,
         split_sentences=split_sentences, 
         reranker_device=reranker_device)

    if split_sentences:
        
        print("\n🔹 Running again without sentence splitting for comparison...\n")
        rerank_guidelines(query=query, top_k=top_k, pdf_name_filter=pdf_name_filter,
         split_sentences=False, 
         reranker_device=reranker_device)
