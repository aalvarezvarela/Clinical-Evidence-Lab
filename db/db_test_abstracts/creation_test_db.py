import glob
import os
from pathlib import Path
from typing import Dict, List, Iterator

import json 

import chromadb
from tqdm import tqdm
from chromadb.errors import DuplicateIDError

# ── CONFIG ────────────────────────────────────────────────────────────────────
INPUT_FOLDER = Path("/media/panchojasen/TOSHIBA EXT1/Watson Holmes/")
INCLUDE_YEARS  = {2021,2022,2023,2024, 2025}  # set of years to include, empty for all

MODEL_COLLECTIONS: Dict[str, str] = {
    "Qwen/Qwen3-Embedding-0.6B": "qwen3_embedding",
    # add more models → collection names here if needed
}

CHROMA_PATH = "last_5_years_chroma"  # path to the ChromaDB persistent storage
BATCH_SIZE = 2000
# ──────────────────────────────────────────────────────────────────────────────


def discover_files() -> List[str]:
    """
    Return the list of *.jsonl paths, newest files first, **restricted to
    directories whose name is in INCLUDE_YEARS**.  
    If INCLUDE_YEARS is empty, everything is returned.
    """
    paths = [
        p
        for p in glob.glob(f"{INPUT_FOLDER}/**/*.jsonl", recursive=True)
        if (not INCLUDE_YEARS)                           # ← all years if the set is empty
           or any(f"/{year}/" in p                      # ← otherwise keep only the wanted years
                  or p.startswith(f"{INPUT_FOLDER}{year}/")
                  for year in INCLUDE_YEARS)
    ]
    paths.sort(reverse=True)
    return paths



def extract_descriptor_names(mesh_dict):
    if not mesh_dict:
        return ""
    return ", ".join(entry["descriptor_name"] for entry in mesh_dict.values())


def prepare_metadata(raw: Dict) -> Dict[str, str]:
    """Select wanted keys, normalise lists → comma‑separated strings, flatten once."""
    keep_keys = {
        "abstract",
        "authors",
        "doi",
        "journal",
        "keywords",
        "mesh_terms",
        "publication_date",
        "publication_types",
        "title",
    }

    meta = {k: raw[k] for k in keep_keys if k in raw}

    # ── harmonise mesh_terms & publication_types ──
    meta["mesh_terms"] = extract_descriptor_names(raw.get("mesh_terms"))
    pub_types = raw.get("publication_types", {})
    meta["publication_types"] = (
        ", ".join(pub_types.values()) if isinstance(pub_types, dict) else str(pub_types)
    )

    # ── flatten list‑valued fields ──
    for k, v in list(meta.items()):
        if isinstance(v, list):
            meta[k] = ", ".join(map(str, v))
    meta['year'] = meta.get("publication_date", "")[:4]
    return meta


def stream_records(path: str) -> Iterator[Dict]:
    """
    Yield one parsed JSON object per non‑blank line.
    Handles the rare case where the line is itself a JSON‑encoded string.
    """
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            # first decode
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                tqdm.write(f"⚠️  Corrupt JSON in {path}, skipping line.")
                continue

            # second decode if still a string
            if isinstance(obj, str):
                try:
                    obj = json.loads(obj)
                    tqdm.write(f"ℹ️  Double‑decoded a record in {path}")
                except json.JSONDecodeError:
                    tqdm.write(f"⚠️  Second decode failed in {path}, skipping record.")
                    continue

            if not isinstance(obj, dict):
                tqdm.write(f"⚠️  Unexpected type {type(obj)} in {path}, skipping.")
                continue

            yield obj


# ── set‑up collections ──
client = chromadb.PersistentClient(path=CHROMA_PATH)
collections = {
    model: client.get_or_create_collection(col_name)
    for model, col_name in MODEL_COLLECTIONS.items()
}

# ── discover dataset ──
input_paths = discover_files()
input_paths = list(reversed(input_paths))
tqdm.write(f"Found {len(input_paths):,} files to ingest (reversed order).")

# ── main ingest loop ──
for model_name, collection in collections.items():
    ids, embs, metas = [], [], []  # current batch buffers
    # existing_ids = set(collection.get(include=[])["ids"])
    existing_ids = set()
    tqdm.write(f"🔍 {len(existing_ids):,} existing IDs retrieved from collection '{model_name}'.")

    for path in tqdm(input_paths, desc=f"Ingesting for {model_name}", unit="file"):
        for rec in stream_records(path):
            doi = (rec.get("doi") or "").split("\n")[0].strip()
            if not doi:
                continue
            if doi in existing_ids:
                # print(f"⚠️ Skipping existing DOI: {doi}")
                continue  # Skip duplicates or empty DOIs
            
            if model_name not in rec or not rec[model_name]:
                continue  # record has no embedding for this model

            meta = prepare_metadata(rec)
            abstract = meta.get("abstract", "")
            if not abstract:
                continue  # empty abstract → not useful

            if "letter" in meta["publication_types"].lower():
                print(f"⚠️ Skipping Letter: {meta.get('title', 'No title')} DOI: {doi}")
                continue  # skip publication type "Letter"

            # add to batch
            ids.append(doi)
            embs.append(rec[model_name])
            metas.append(meta)

            # existing_ids.add(doi) #to ensure no duplicates arises

            if len(ids) >= BATCH_SIZE:
                try:
                    collection.upsert(ids=ids, embeddings=embs, metadatas=metas)
                
                except DuplicateIDError as e:
                    tqdm.write(f"⚠️ Batch insertion failed due to duplicates. Attempting individual inserts. Error: {e}")
                    # Try inserting each item individually
                    for id_single, emb_single, meta_single in zip(ids, embs, metas):
                        try:
                            collection.upsert(ids=[id_single], embeddings=[emb_single], metadatas=[meta_single])
                        except DuplicateIDError:
                            tqdm.write(f"⚠️ Skipping duplicate DOI during individual insert: {id_single}")
                            continue
                        except Exception as e:
                            tqdm.write(f"❌ Individual insertion failed with unexpected error: {e}")
                            continue
                   
                except Exception as e:
                    tqdm.write(f"❌ Batch insertion failed with unexpected error: {e}")
                    continue
                
                finally:
                    ids.clear(); embs.clear(); metas.clear()

    # flush tail of last batch
    if ids:
        collection.upsert(ids=ids, embeddings=embs, metadatas=metas)

    tqdm.write(f"✅ Finished ingesting {model_name}: {collection.count()} vectors total")

tqdm.write("🎉 All done!")


