import json
import os
import glob
from tqdm import tqdm
import json
import chromadb

# --- CONFIG ---
input_folder = '/media/panchojasen/TOSHIBA EXT1/Watson Holmes/'
input_paths = [
    p for p in glob.glob(f"{input_folder}/**/*.jsonl", recursive=True)
    if not any(
        f"/{year}/" in p or p.startswith(f"{input_folder}{year}/")
        for year in ["2010", "2011", "2012", "2013", "2014", "2015", "2016", "2017", "2018", "2019", "2022", "2023"]
    )
]
# input_paths.reverse()

# All possible model names and their Chroma collection names
model_collections = {
    "Qwen/Qwen3-Embedding-0.6B": "qwen3_embedding",
    # "NeuML/pubmedbert-base-embeddings": "pubmedbert",
    # "intfloat/e5-base-v2": "e5_base_v2",
    # "Alibaba-NLP/gte-large-en-v1.5": "gte_large_en",
    # "abhinand/MedEmbed-large-v0.1": "medembed_large",
    # "BAAI/bge-large-en-v1.5": "bge_large_en",
}

client = chromadb.PersistentClient(path="all_abstracts_chroma_db")


# 1. Create collections (do not delete)
collections = {
    model: client.get_or_create_collection(collection_name) for model, collection_name in model_collections.items()
}


# --- Helper functions ---
def extract_descriptor_names(mesh_dict):
    if not mesh_dict:
        return []
    return [entry['descriptor_name'] for entry in mesh_dict.values()]

def flatten_metadata(metadata):
    flat = {}
    for k, v in metadata.items():
        if isinstance(v, list):
            flat[k] = ", ".join(str(x) for x in v)
        else:
            flat[k] = v
    return flat

def filter_metadata(metadata):
    keep_keys = [
        'abstract',
        'authors',
        'doi',
        'journal',
        'keywords',
        'mesh_terms',
        'publication_date',
        'publication_types',
        'title'
    ]
    return {k: metadata[k] for k in keep_keys if k in metadata}


# --- Main loop over all input_paths ---
for path in tqdm(input_paths, desc="Files", unit="file"):
    # Read all records in the file
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    
    # For each record, upsert all available embedding vectors
    for entry in records:
        if not isinstance(entry, dict):
            #convert to dict if it's a string
            try:
                entry = json.loads(entry)
                print(f"Converted string to dict in {path}")
            except json.JSONDecodeError:
                print(f"⚠️ Skipping corrupt entry in {path}: {entry}")
                continue
        
        doi = entry.get("doi")
        
        if not doi:
            continue
        
        doi = doi.split("\n")[0].strip()
        
        metadata = filter_metadata(entry)
        
        if 'abstract' not in metadata or not metadata['abstract']:
            continue
        
        metadata = flatten_metadata(metadata)
        
         # --- Harmonize 'mesh_terms' and 'publication_types' ---
        metadata['mesh_terms'] = extract_descriptor_names(metadata.get('mesh_terms'))
        publication_types_dict = metadata.get('publication_types', {})
        if isinstance(publication_types_dict, dict):
            metadata['publication_types'] = ", ".join(publication_types_dict.values())
        else:
            metadata['publication_types'] = str(publication_types_dict)

        # Optionally flatten (if you want every value to be a string)
        metadata = flatten_metadata(metadata)
        
        if 'letter' in metadata["publication_types"].lower():
            print(f"⚠️ Skipping Letter: {metadata.get('title', 'No title')} DOI: {doi}")
            continue

        for model_name, collection_name in model_collections.items():
            if model_name in entry and entry[model_name]:
                collection = collections[model_name]
                # Check if DOI is already present in the collection
                existing = collection.get(ids=[doi])
                if existing and existing.get('ids') and doi in existing['ids']:
                    print(f"DOI {doi} already exists in {model_name} collection, skipping upsert.")
                    continue  # Already present, skip
                collection.upsert(
                    ids=[doi],
                    embeddings=[entry[model_name]],
                    metadatas=[metadata],
                )
            else:
                print(f"⚠️ No embedding found for {doi} in model {model_name}, skipping upsert.")
                continue
