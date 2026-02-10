from pathlib import Path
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
PROJECT_ROOT = Path(__file__).resolve().parents[3]

CHROMA_DIR = str(PROJECT_ROOT / "data/clinical_guidelines/guideline_emb/second_try/chroma_db")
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


def _normalize_verbose(verbose: Optional[int], default: int = 1) -> int:
    if verbose is None:
        return default
    try:
        value = int(verbose)
    except (TypeError, ValueError):
        return default
    return max(0, min(2, value))


def _vprint(verbose: int, level: int, *args, **kwargs) -> None:
    if verbose >= level:
        print(*args, **kwargs)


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

def pretty_print(results: list[dict], query: str, verbose: int = 1) -> None:
    verbose = _normalize_verbose(verbose)
    _vprint(verbose, 1, "\nQuery:", query)
    if not results:
        _vprint(verbose, 1, "No results.")
        return
    _vprint(verbose, 1, f"Top {len(results)} results")
    _vprint(verbose, 1, "=" * 80)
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
            _vprint(verbose, 1, f"{i}. pdf_name={pdf_name} | section={section} | position={position} | distance={distance}")
            _vprint(verbose, 1, f"    Table Text: {snippet}")
            _vprint(verbose, 2, f"    Original Table: {original_table_text}")
        else:
            if sim is not None:
                _vprint(verbose, 1, f"{i}. pdf_name={pdf_name} | section={section} | position={position} | similarity={sim:.4f}")
            else:
                _vprint(verbose, 1, f"{i}. pdf_name={pdf_name} | section={section} | position={position} | distance={distance}")
            _vprint(verbose, 1, f"    {snippet}")
        _vprint(verbose, 1, "-" * 80)



def main(
    query: str = QUERY,
    section: str = SECTION,
    top_k: int = TOP_K,
    pdf_name_filter: Optional[str] = PDF_NAME_FILTER,
    to_cuda: bool = TO_CUDA,
    verbose: int = 1,
):
    verbose = _normalize_verbose(verbose)
    
    _vprint(verbose, 1, f"🔹 Loading Chroma from: {CHROMA_DIR}")
    _vprint(verbose, 1, f"🔹 Model: {MODEL_ID}")
    _vprint(verbose, 1, f"🔹 Device: {'CUDA' if to_cuda else 'CPU'}")
    _vprint(verbose, 1, f"🔹 Query: '{query}' | Section: {section}")
    if pdf_name_filter:
        _vprint(verbose, 2, f"🔹 PDF Filter: {pdf_name_filter}")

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
        pretty_print(topk, query, verbose=verbose)
    else:
        res = search_one_section(cols[section], q_emb, k=top_k, pdf_name_filter=pdf_name_filter)
        hits = flatten_result(section, res)
        pretty_print(hits, query, verbose=verbose)


if __name__ == "__main__":
    # Configuration variables - modify these as needed
    query = QUERY
    section = SECTION  # "chunks", "tables", "expanded", or "all"
    top_k = TOP_K
    pdf_name_filter = PDF_NAME_FILTER  # e.g. "Leishmaniasis" or None
    to_cuda = TO_CUDA  # Load model on GPU (True) or CPU (False)
    verbose = 2
    
    main(
        query=query,
        section=['chunks', 'tables'],
        top_k=top_k,
        pdf_name_filter=pdf_name_filter,
        to_cuda=to_cuda,
        verbose=verbose,
    )
