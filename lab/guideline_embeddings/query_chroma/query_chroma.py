import os
from typing import Any, Dict, List, Optional

import chromadb
import dotenv
import numpy as np
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

dotenv.load_dotenv()
# ------------------------------------------------------------------------------
# Configuration variables (edit these)
# ------------------------------------------------------------------------------
REPO_PATH = os.getenv("REPO_PATH", "/home/panchojasen/Projects/Watson-Holmes-Lab")

CHROMA_DIR = f"{REPO_PATH}/data/clinical_guidelines/guideline_emb/second_try/chroma_db"
MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"

QUERY = """
Liposomal amphotericin B (AmBisome) is an off-label alternative for cutaneous leishmaniasis, typically given intravenously at 3 mg/kg daily on days 1–5 and 10 or 1–7 (total 18–21 mg/kg).
"""

SECTION = "tables"        # options: "chunks", "tables", "expanded", "all"
PDF_NAME_FILTER = None    # e.g. "Leishmaniasis" or None
TOP_K = 5
TO_CUDA = True            # Load model on GPU (True) or CPU (False)
# ------------------------------------------------------------------------------


SECTIONS = ("chunks", "tables", "expanded")


def load_embedder(model_id: str, to_cuda: bool = True) -> SentenceTransformer:
    """Load the embedding model."""
    model = SentenceTransformer(model_id, device = 'cuda' if to_cuda else 'cpu')
    return model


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

def pretty_print(results: list[dict], query: str) -> None:
    print("\nQuery:", query)
    if not results:
        print("No results.")
        return
    print(f"Top {len(results)} results")
    print("=" * 80)
    for i, r in enumerate(results, 1):
        meta = r.get("metadata", {})
        pdf_name = meta.get("pdf_name", "unknown")
        section = meta.get("section", "unknown")
        position = meta.get("position", "na")
        distance = r.get("distance", None)
        sim = r.get("similarity", None)
        snippet = (r["document"] or "")[:300].replace("\n", " ")
        if len(r["document"] or "") > 300:
            snippet += "..."
        # NEW: Print original_table_text for tables
        if section == "tables":
            original_table_text = meta.get("original_table_text", None)
            print(f"{i}. pdf_name={pdf_name} | section={section} | position={position} | distance={distance}")
            print(f"    Table Text: {snippet}")
            print(f"    Original Table: {original_table_text}")
        else:
            if sim is not None:
                print(f"{i}. pdf_name={pdf_name} | section={section} | position={position} | similarity={sim:.4f}")
            else:
                print(f"{i}. pdf_name={pdf_name} | section={section} | position={position} | distance={distance}")
            print(f"    {snippet}")
        print("-" * 80)



def main(query: str = QUERY, section: str = SECTION, top_k: int = TOP_K, pdf_name_filter: Optional[str] = PDF_NAME_FILTER, to_cuda: bool = TO_CUDA):
    
    print(f"🔹 Loading Chroma from: {CHROMA_DIR}")
    print(f"🔹 Model: {MODEL_ID}")
    print(f"🔹 Device: {'CUDA' if to_cuda else 'CPU'}")
    print(f"🔹 Query: '{query}' | Section: {section}")
    if pdf_name_filter:
        print(f"🔹 PDF Filter: {pdf_name_filter}")

    client = get_client(CHROMA_DIR)
    cols = get_collections(client)
    embedder = load_embedder(MODEL_ID, to_cuda=to_cuda)
    q_emb = embed_query(embedder, query)

    if section == "all" or isinstance(section, list):
        if section == "all":
            section = SECTIONS
        hits: List[Dict[str, Any]] = []
        for sec in section:
            res = search_one_section(cols[sec], q_emb, k=top_k, pdf_name_filter=pdf_name_filter)
            hits.extend(flatten_result(sec, res))
        topk = merge_and_topk(hits, top_k)
        pretty_print(topk, query)
    else:
        res = search_one_section(cols[section], q_emb, k=top_k, pdf_name_filter=pdf_name_filter)
        hits = flatten_result(section, res)
        pretty_print(hits, query)


if __name__ == "__main__":
    # Configuration variables - modify these as needed
    query = QUERY
    section = SECTION  # "chunks", "tables", "expanded", or "all"
    top_k = TOP_K
    pdf_name_filter = PDF_NAME_FILTER  # e.g. "Leishmaniasis" or None
    to_cuda = TO_CUDA  # Load model on GPU (True) or CPU (False)
    
    main(query=query, section=['chunks', 'tables'], top_k=top_k, pdf_name_filter=pdf_name_filter, to_cuda=to_cuda)
