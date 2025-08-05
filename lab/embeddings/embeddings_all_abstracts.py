import json
import torch
from pathlib import Path
from typing import Iterable, Dict, List
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import glob
import os

# ---- CONFIG ----
input_folder = '/media/panchojasen/TOSHIBA EXT1/Watson Holmes/'
input_paths = [
    p for p in glob.glob(f"{input_folder}/**/*.jsonl", recursive=True)
    if not any(
        f"/{year}/" in p or p.startswith(f"{input_folder}{year}/")
        for year in ["2010", "2011", "2012",  "2024", "2023", '2021', '2020', '2022', "2019", "2018", '2017',]
    )
]

# Only include files that contain "/2013/" in the path
input_paths = [
    p for p in glob.glob(f"{input_folder}/**/*.jsonl", recursive=True)
    if "/2013/" in p
]

input_paths.reverse()

BATCH_SIZE = 1
MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"

# ---- FUNCTIONS ----
def read_jsonl_lines(path: Path) -> List[Dict]:
    lines = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                # If still a string, parse again!
                if isinstance(rec, str):
                    rec2 = json.loads(rec)
                    if isinstance(rec2, dict):
                        lines.append(rec2)
                    else:
                        print(f"⚠️ Skipping double-parsed non-dict in {path}: {line[:100]}")
                elif isinstance(rec, dict):
                    lines.append(rec)
                else:
                    print(f"⚠️ Skipping non-dict line in {path}: {line[:100]}")
            except Exception as ex:
                print(f"⚠️ Skipping corrupt line in {path}: {ex}")
    return lines

def write_jsonl_lines(path: Path, records: List[Dict]):
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            json.dump(rec, f)
            f.write("\n")

def encode_texts(texts: List[str], model, batch_size: int = 8) -> List[List[float]]:
    vecs = []
    for start in tqdm(range(0, len(texts), batch_size), desc="Embedding", unit="sample"):
        chunk = texts[start : start + batch_size]
        vecs.extend(
            model.encode(
                chunk,
                batch_size=len(chunk),
                convert_to_numpy=True,
                normalize_embeddings=True,
            ).tolist()
        )
    return vecs

def process_jsonl_file(input_path: Path, model, batch_size: int, model_name: str):
    records = read_jsonl_lines(input_path)
    abstracts = []
    indexes = []

    # Collect abstracts that need embedding
    for idx, rec in enumerate(records):
        
        if model_name not in rec:
            abstract = (rec.get("abstract") or "").replace("\n", " ").strip()
            if abstract:
                abstracts.append(abstract[:16384])  # Limit to 16384 characters
                indexes.append(idx)
        else:
            print(f"✓ Skipped (no new to embed): {input_path.name}")
            return
    if not abstracts:
        print(f"✓ Skipped (no new to embed): {input_path.name}")
        return

    print(f"Embedding {len(abstracts)} abstracts for {input_path.name}")
    embeddings = encode_texts(abstracts, model, batch_size)

    for idx, vec in zip(indexes, embeddings):
        records[idx][model_name] = vec

    write_jsonl_lines(input_path, records)
    print(f"✓ Overwrote: {input_path.name} ({len(records)} records)")

# ---- MAIN ----
if __name__ == "__main__":
    import time
    start = time.time()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(MODEL_NAME, device=device, trust_remote_code=True)

    for path in tqdm(input_paths, desc="Files", unit="file"):
        
        process_jsonl_file(Path(path), model, BATCH_SIZE, MODEL_NAME)


    end = time.time()
    print('------')
    print(f"✓ Total time taken: {(end - start) / 3600:.2f} hours")
    print(f"✓ Model used: {MODEL_NAME}")
    print(f"✓ Device: {device}")
    print(f"✓ Processed {len(input_paths)} files")
    print('------')
