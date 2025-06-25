import json
import os
from tqdm import tqdm

import chromadb

client = chromadb.PersistentClient(path="chroma_db")

model_collections = {
    "NeuML/pubmedbert-base-embeddings": "pubmedbert",
    "intfloat/e5-base-v2": "e5_base_v2",
    "Alibaba-NLP/gte-large-en-v1.5": "gte_large_en",
    "abhinand/MedEmbed-large-v0.1": "medembed_large",
    "BAAI/bge-large-en-v1.5": "bge_large_en",
    "Qwen/Qwen3-Embedding-0.6B": "qwen3_embedding",
}

# Directory containing embedding files
embeddings_dir = "/home/panchojasen/Projects/Watson-Holmes-Lab/data/embeddings/"
filtered_dir = "/home/panchojasen/Projects/Watson-Holmes-Lab/data/selected_abstracts/"

# 1. Delete collections if they already exist
for collection_name in model_collections.values():
    if collection_name in [c.name for c in client.list_collections()]:
        client.delete_collection(collection_name)

# 2. Create collections
collections = {
    model: client.get_or_create_collection(collection_name) for model, collection_name in model_collections.items()
}


def extract_descriptor_names(mesh_dict):
    """
    Extracts the descriptor_name values from a MeSH dictionary.

    Args:
        mesh_dict (dict): The dictionary as shown above.

    Returns:
        list: A list of descriptor_name values.
    """
    return [entry['descriptor_name'] for entry in mesh_dict.values()]

def flatten_metadata(metadata):
    flat = {}
    for k, v in metadata.items():
        if isinstance(v, list):
            flat[k] = ", ".join(str(x) for x in v)  # or use another delimiter
        else:
            flat[k] = v
    return flat

# Loop through embedding files in the embeddings directory, extract the year, load the corresponding filtered metadata file, and upsert all models found in each embedding file.
for filename in os.listdir(embeddings_dir):
    if not filename.endswith("_embeddings.jsonl"):
        continue
    # Extract year from filename (assuming format: filtered_papers_YEAR_..._embeddings.jsonl)
    parts = filename.split('_')
    year = None
    for part in parts:
        if part.isdigit() and len(part) == 4:
            year = part
            break
    if not year:
        continue
    path_to_json = os.path.join(embeddings_dir, filename)
    # Find corresponding filtered metadata file (replace _embeddings.jsonl with .jsonl)
    filtered_metadata_jsonl = os.path.join(filtered_dir, filename.replace('_embeddings.jsonl', '.jsonl'))
    if not os.path.exists(filtered_metadata_jsonl):
        print(f"Metadata file not found for {filename}")
        raise Exception

    # Load metadata for this year
    doi_to_metadata = {}
    with open(filtered_metadata_jsonl) as f:
        for line in f:
            entry = json.loads(line)
            print(entry.keys())
            
            doi = entry.get("doi") # Ensure DOI is clean
            if doi:
                doi = doi.split(("\n"))[0].strip()
                doi_to_metadata[doi] = {
                    "doi": doi,
                    "date": entry.get("publication_date"),
                    "abstract": entry.get("abstract"),
                    "title": entry.get("title"),
                    "mesh" : extract_descriptor_names(entry.get('mesh_terms')),
                    'publication_type': ", ".join(entry.get('publication_types', []).values()),
                }

    with open(path_to_json) as f_count:
        num_lines = sum(1 for _ in f_count)

    # Upsert embeddings with metadata
    with open(path_to_json) as f:
        for line in tqdm(f, total=num_lines, desc=f"{filename} ({year})"):
            entry = json.loads(line)
            doi = entry.get("doi")
            if not doi:
                continue
            doi = doi.split(("\n"))[0].strip()
            metadata = doi_to_metadata.get(doi, {"doi": doi})
            metadata = flatten_metadata(metadata)
            if 'abstract' not in metadata or not metadata['abstract']:
                print(f"Skipping DOI {doi} due to missing abstract.")
                continue
            for model_name in model_collections.keys():
                if model_name in entry:
                    collection = collections[model_name]
                    collection.upsert(
                        ids=[doi],
                        embeddings=[entry[model_name]],
                        metadatas=[metadata],
                    )
