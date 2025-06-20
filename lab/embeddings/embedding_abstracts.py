import json, torch
from pathlib import Path
from typing import Iterable, Dict, List
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# ---- CONFIG ----

input_folder = '/home/panchojasen/Projects/Watson-Holmes-Lab/data/selected_abstracts'
#get a list of all jsonl files
import glob
INPUT_FILES = glob.glob(f"{input_folder}/*.jsonl")



OUTPUT_DIR = "/home/panchojasen/Projects/Watson-Holmes-Lab/data/embeddings"
BATCH_SIZE = 2
MODEL_NAME = "NeuML/pubmedbert-base-embeddings"
MODEL_NAME = "intfloat/e5-base-v2"
MODEL_NAME = "Alibaba-NLP/gte-large-en-v1.5"
MODEL_NAME = "abhinand/MedEmbed-large-v0.1"
MODEL_NAME = "BAAI/bge-large-en-v1.5"
MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"

# ---- CORE FUNCTIONS ----
def read_jsonl(path: Path) -> Iterable[Dict]:
    """Stream JSON objects from a .jsonl file (skips blank lines)."""
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def encode_texts(texts: List[str], model, batch_size: int = 64) -> List[List[float]]:
    """Return L2-normalised embeddings as plain Python lists."""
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

def load_existing(out: Path) -> Dict[str, Dict]:
    """Load existing output into a dict by DOI."""
    doi_to_entry = {}
    if out.exists():
        for rec in read_jsonl(out):
            doi = rec.get("doi", "")
            if doi:
                doi = doi.split("\n")[0].strip()
                doi_to_entry[doi] = rec
    return doi_to_entry


def truncate_abstract(text: str, tokenizer, max_tokens: int) -> str:
    tokens = tokenizer.encode(text, add_special_tokens=True)
    if len(tokens) > max_tokens:
        tokens = tokens[:max_tokens+1]
        return tokenizer.decode(tokens, skip_special_tokens=True)
    return text


def process_file(inp: Path, out: Path, model, batch_size: int):
    # Load existing data if available
    doi_to_entry = load_existing(out)
    # To embed: (doi, abstract)
    to_embed = []
    tokenizer = model.tokenizer
    max_tokens = tokenizer.model_max_length
    print(f"max tokens for {MODEL_NAME}: {max_tokens}")
    
    for rec in read_jsonl(inp):
        doi = rec.get("doi", "")
        if doi:
            doi = doi.split("\n")[0].strip()
        abstract = (rec.get("abstract") or "").replace("\n", " ").strip()
        if not doi or not abstract:
            continue
        # Check if this model's embedding is already present
        if doi in doi_to_entry and MODEL_NAME in doi_to_entry[doi]:
            print(f"✓ {doi} already embedded, skipping")
            continue
        abstract = truncate_abstract(abstract, tokenizer, max_tokens)
        
        
        to_embed.append((doi, abstract))
        # Add base if not present
        if doi not in doi_to_entry:
            doi_to_entry[doi] = {"doi": doi}

    if to_embed:
        dois, abstracts = zip(*to_embed)
        print(f"✓ {len(dois):,} DOIs to embed from {inp}")
        embeddings = encode_texts(list(abstracts), model, batch_size)
        for doi, vec in zip(dois, embeddings):
            doi_to_entry[doi][MODEL_NAME] = vec

    # Write all (existing and new) back to file
    with out.open("w", encoding="utf-8") as f:
        for entry in doi_to_entry.values():
            json.dump(entry, f)
            f.write("\n")
    print(f"✓ {len(doi_to_entry):,} DOIs written to {out}")

# ---- MAIN ----
if __name__ == "__main__":
    import time
    start = time.time()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(MODEL_NAME, device=device, trust_remote_code=True)

    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    for in_file in INPUT_FILES:
        print(f"Processing file: {in_file}")
        inp = Path(in_file)
        outfile = out_dir / f"{inp.stem}_embeddings.jsonl"
        process_file(inp, outfile, model, BATCH_SIZE)
        print(f"✓ Finished processing {inp.name}\n")
    print('------')
    end = time.time()
    #print time in hours
    
    print(f"Total time taken: {(end - start) / 3600:.2f} hours")
    print(f"✓ All files processed and embeddings saved to {OUTPUT_DIR}")
    print(f"✓ Model used: {MODEL_NAME}")
    print(f"✓ Batch size: {BATCH_SIZE}")
    print(f"✓ Input files: {len(INPUT_FILES)}")
    print(f"✓ Output directory: {OUTPUT_DIR}")
    print(f"✓ Device used: {device}")
    print('------')