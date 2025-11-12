import os
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Union

import chromadb
from chromadb.config import Settings
from tqdm import tqdm


# ---------------------
# Utility functions
# ---------------------
def _mk_id(pdf_name: str, section: str, i: int) -> str:
    """Stable ID for each record in Chroma."""
    return f"{pdf_name}::{section}::{i:06d}"


def _pdf_exists_in_collection(collection, pdf_name: str) -> bool:
    """Return True if this PDF already exists in the given collection."""
    try:
        results = collection.get(where={"pdf_name": pdf_name}, limit=1)
        return len(results.get("ids", [])) > 0
    except Exception:
        return False


def join_row_values(rec: Dict) -> str:
    # Join all values in a row dictionary with '||' if other than None or empty
    joined = "||".join(v.strip() for v in rec.values() if v.strip())
    return joined

def serialize_tables_values_only(
    table_records: List[Dict],
) -> List[str]:
    """
    Returns one string per table:
      row1_values_joined || row2_values_joined ... joined by '\n'
    Handles:
      - Nested shape: List[List[Dict]]  (preferred)
      - Flat  shape:  List[Dict] with len == n_tables (fallback)
    """
    # Case 1: already grouped per table
    
    out: List[str] = []
    for tbl in table_records:  # tbl is List[Dict]
        rows = join_row_values(tbl)
        out.append(rows)

    return out


def save_payload_to_chroma(payload: Dict[str, Any], client) -> Dict[str, Any]:
    """
    Store a single PDF payload into four collections: chunks, tables, diagrams, expanded.
    Skips if pdf_name already exists in each collection.
    """
    pdf_name = payload["pdf_name"]
    model_id = payload["model_id"]

    # Create or get collections (persisted client)
    col_chunks = client.get_or_create_collection(name="guidelines_chunks", metadata={"hnsw:space": "cosine"})
    col_tables = client.get_or_create_collection(name="guidelines_tables", metadata={"hnsw:space": "cosine"})
    col_diagrams = client.get_or_create_collection(name="guidelines_diagrams", metadata={"hnsw:space": "cosine"})
    col_expanded = client.get_or_create_collection(name="guidelines_expanded", metadata={"hnsw:space": "cosine"})

    # Check if PDF already processed
    already_chunks = _pdf_exists_in_collection(col_chunks, pdf_name)
    already_tables = _pdf_exists_in_collection(col_tables, pdf_name)
    already_diagrams = _pdf_exists_in_collection(col_diagrams, pdf_name)
    already_expanded = _pdf_exists_in_collection(col_expanded, pdf_name)
    if all([already_chunks, already_tables, already_diagrams, already_expanded]):
        print(f"⚠️  Skipping '{pdf_name}' — already exists in Chroma.")
        return {"skipped": True, "pdf_name": pdf_name}

    # --- Chunks ---
    chunk_texts = payload["chunks"]["texts"]
    chunk_embs = payload["chunks"]["embeddings"]
    chunk_page_numbers = payload["chunks"].get("page_numbers", [None] * len(chunk_texts))
    if len(chunk_texts) > 0 and not already_chunks:
        ids = [_mk_id(pdf_name, "chunks", i) for i in range(len(chunk_texts))]
        metas = [{"pdf_name": pdf_name, "section": "chunks", "position": i, "model_id": model_id, 
                  'original_text': payload["chunks"]["original_texts"][i], 
                  'page_number': chunk_page_numbers[i] if i < len(chunk_page_numbers) else None}
                 for i in range(len(chunk_texts))]
        col_chunks.add(
            ids=ids,
            embeddings=[e.tolist() for e in chunk_embs],
            documents=chunk_texts,
            metadatas=metas,
        )
        tqdm.write(f"    📝 Added {len(chunk_texts)} chunks")

    # --- Tables ---
    table_texts = payload["tables"]["texts"]
    table_embs = payload["tables"]["embeddings"]
    table_records = payload["tables"]["original_texts"]
    table_page_numbers = payload["tables"].get("page_numbers", [None] * len(table_texts))
    original_table_values = serialize_tables_values_only(table_records)
    if len(table_texts) > 0 and not already_tables:
        ids = [_mk_id(pdf_name, "tables", i) for i in range(len(table_texts))]
        # metas = [{"pdf_name": pdf_name, "section": "tables", "position": i, "model_id": model_id}
        #          for i in range(len(table_texts))]
        metas = [
            {
                "pdf_name": pdf_name,
                "section": "tables",
                "position": i,
                "model_id": model_id,
                "original_table_text": original_table_values[i],
                "page_number": table_page_numbers[i] if i < len(table_page_numbers) else None,
            }
            for i in range(len(table_texts))
        ]
        col_tables.add(
            ids=ids,
            embeddings=[e.tolist() for e in table_embs],
            documents=table_texts,
            metadatas=metas,
        )
        tqdm.write(f"    📊 Added {len(table_texts)} tables")

    # --- Diagrams ---
    diagram_texts = payload.get("diagrams", {}).get("texts", [])
    diagram_embs = payload.get("diagrams", {}).get("embeddings", [])
    diagram_page_numbers = payload.get("diagrams", {}).get("page_numbers", [])
    diagram_metadata = payload.get("diagrams", {}).get("metadata", [])
    
    if len(diagram_texts) > 0 and not already_diagrams:
        ids = [_mk_id(pdf_name, "diagrams", i) for i in range(len(diagram_texts))]
        metas = []
        for i in range(len(diagram_texts)):
            meta = {
                "pdf_name": pdf_name,
                "section": "diagrams",
                "position": i,
                "model_id": model_id,
                "page_number": diagram_page_numbers[i] if i < len(diagram_page_numbers) else None,
            }
            
            # Add coordinates and other metadata if available
            if i < len(diagram_metadata) and diagram_metadata[i]:
                metadata_item = diagram_metadata[i]
                if metadata_item.get('coordinates'):
                    coordinates = metadata_item['coordinates']
                    meta.update({
                        "coordinates": str(coordinates),  # Store as string for ChromaDB compatibility
                        "x0": coordinates[0] if len(coordinates) >= 4 else None,
                        "y0": coordinates[1] if len(coordinates) >= 4 else None,
                        "x1": coordinates[2] if len(coordinates) >= 4 else None,
                        "y1": coordinates[3] if len(coordinates) >= 4 else None,
                    })
                meta.update({
                    "width": metadata_item.get('width', None),
                    "height": metadata_item.get('height', None),
                    "area": metadata_item.get('area', None),
                    "diag_ratio": metadata_item.get('diag_ratio', None),
                    "type": metadata_item.get('type', 'drawing_based'),
                    "original_diagram_text": metadata_item.get('original_diagram_text', ''),
                })
            
            metas.append(meta)
        
        col_diagrams.add(
            ids=ids,
            embeddings=[e.tolist() for e in diagram_embs],
            documents=diagram_texts,
            metadatas=metas,
        )
        tqdm.write(f"    🎨 Added {len(diagram_texts)} diagrams")

    # --- Expanded ---
    expanded_text = payload["expanded_text"]["text"]
    expanded_emb = payload["expanded_text"]["embedding"]
    if expanded_text and expanded_emb is not None and expanded_emb.size > 0 and not already_expanded:
        ids = [_mk_id(pdf_name, "expanded", 0)]
        metas = [{"pdf_name": pdf_name, "section": "expanded", "position": 0, "model_id": model_id}]
        col_expanded.add(
            ids=ids,
            embeddings=[expanded_emb[0].tolist()],
            documents=[expanded_text],
            metadatas=metas,
        )
        tqdm.write(f"    📄 Added expanded text")

    return {"skipped": False, "pdf_name": pdf_name}


def build_chroma_from_pickles(pkl_folder: Union[str, Path], chroma_dir: str):
    """
    Iterate over .pkl files, load payloads, and ingest them into Chroma.
    Creates four collections: chunks, tables, diagrams, and expanded.
    """
    client = chromadb.PersistentClient(path=chroma_dir, settings=Settings(allow_reset=True))
    pkl_folder = Path(pkl_folder)
    added, skipped = 0, 0

    # Get list of all pickle files
    pkl_files = sorted(pkl_folder.glob("*.pkl"))
    
    print(f"🔄 Processing {len(pkl_files)} pickle files...")
    
    # Use tqdm for progress tracking
    for pkl_file in tqdm(pkl_files, desc="Building Chroma DB", unit="files"):
        try:
            with open(pkl_file, "rb") as f:
                payload = pickle.load(f)

            res = save_payload_to_chroma(payload, client)
            if res["skipped"]:
                skipped += 1
                tqdm.write(f"⏭️  Skipped '{res['pdf_name']}' (already exists)")
            else:
                added += 1
                tqdm.write(f"✅ Added '{res['pdf_name']}' to Chroma")

        except Exception as e:
            tqdm.write(f"❌ Error reading {pkl_file.name}: {e}")

    print(f"\n🎉 Processing complete!")
    print(f"📊 Summary: Added={added}, Skipped={skipped}, Total={len(pkl_files)}")
    print(f"💾 Chroma path: {chroma_dir}")


if __name__ == "__main__":
    import dotenv
    dotenv.load_dotenv()
    REPO_PATH = os.getenv("REPO_PATH", "../../")
    # pkl_folder = f"{REPO_PATH}/data/clinical_guidelines/guideline_emb/second_try/"
    pkl_folder = f"{REPO_PATH}/data/clinical_embeddings/nov25/"
    chroma_dir = f"{pkl_folder}/chroma_db/"

    build_chroma_from_pickles(pkl_folder, chroma_dir)
