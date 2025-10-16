"""
PDF to Embeddings Converter

This script converts PDF documents to vector embeddings for clinical guidelines.
It processes PDFs through chunking, table extraction, and creates embeddings
using a specified embedding model.
"""

import os
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import dotenv
import numpy as np
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer
from utils_pdf import PreprocessingHybridChunker, pdf_to_markdown
from utils_preprocessing import (
    expand_abbreviations_excluding_parens,
    extract_abbreviations,
    process_tables,
)

dotenv.load_dotenv()
REPO_PATH = os.getenv('REPO_PATH')

sys.path.append(REPO_PATH)

def load_embedder(model_id: str) -> SentenceTransformer:
    """
    Loads a SentenceTransformers model. If your model_id is not a SentenceTransformers
    checkpoint, point model_id to a compatible embedding model such as:
      - 'sentence-transformers/all-MiniLM-L6-v2'
      - 'sentence-transformers/all-mpnet-base-v2'
    """
    return SentenceTransformer(model_id)


def encode_texts(
    model: SentenceTransformer,
    texts: List[str],
    batch_size: Optional[int] = None,
    normalize: bool = True
) -> np.ndarray:
    """
    Batched embedding with normalization.
    """
    if len(texts) == 0:
        return np.empty((0, 0), dtype=np.float32)

    bs = batch_size or min(64, len(texts))
    emb = model.encode(
        texts,
        batch_size=bs,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
        show_progress_bar=True,
    )
    # Ensure float32 for smaller .pkl
    if emb.dtype != np.float32:
        emb = emb.astype(np.float32)
    return emb



def pdf_to_embeddings(
    pdf_path: str | Path,
    output_folder: str | Path,
    embed_model_id: str = "Qwen/Qwen3-Embedding-0.6B",
    max_tokens: int = 600,
    max_tokens_expanded: int = 12000,
    batch_size: int = 2,
    keep_table_captions: bool = False,
    insert_table_placeholder: bool = False,
    merge_peers: bool = True
) -> Dict[str, Any]:
    """
    Convert a PDF document to embeddings and save the results.
    
    Args:
        pdf_path (str): Path to the input PDF file
        output_path (str): Path where to save the embeddings (.pkl file)
        embed_model_id (str): HuggingFace model ID for embeddings
        max_tokens (int): Maximum tokens per chunk
        max_tokens_expanded (int): Maximum tokens for expanded text embedding
        batch_size (int): Batch size for embedding computation
        keep_table_captions (bool): Whether to keep table captions in processing
        insert_table_placeholder (bool): Whether to insert table placeholders
        merge_peers (bool): Whether to merge undersized sibling chunks
        
    Returns:
        Dict[str, Any]: The payload dictionary that was saved
    """
    pdf_path = Path(pdf_path)
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    output_file = output_folder / f"{pdf_path.stem}.pkl"

    print(f"Processing PDF: {pdf_path}")
    
    # 1) Convert PDF to markdown
    doc, md_text = pdf_to_markdown(pdf_path)
    print("✓ PDF converted to markdown")
    
    # 2) Extract abbreviations
    abbr_map = extract_abbreviations(md_text)
    print(f"✓ Found {len(abbr_map)} abbreviations")
    
    # 3) Expand abbreviations
    expanded_text = expand_abbreviations_excluding_parens(md_text, abbr_map)
    print("✓ Abbreviations expanded")
    
    # 4) Process tables
    table_to_text, all_records_table_to_text, clean_text = process_tables(
        text=md_text,
        keep_captions=keep_table_captions,
        insert_placeholder=insert_table_placeholder
    )
    print(f"✓ Processed {len(table_to_text)} tables")
    
    # 5) Set up tokenizer and chunker
    hf_tok = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(embed_model_id),
        max_tokens=max_tokens,
    )
    
    chunker = PreprocessingHybridChunker(
        tokenizer=hf_tok,
        merge_peers=merge_peers,
        abbr_map=abbr_map
    )
    
    # 6) Chunk the document
    chunks_iter = chunker.chunk(dl_doc=doc)
    chunks = list(chunks_iter)
    
    chunks_to_embed = []
    original_texts = []
    for ch in chunks:
        ctx_text = chunker.contextualize(chunk=ch)  # enriched with headings/captions
        chunks_to_embed.append(ctx_text)
        original_texts.append(ch.text)  # keep track of original text

    print(f"✓ Created {len(chunks_to_embed)} chunks")
    
    # 7) Load embedding model
    print(f"Loading embedding model: {embed_model_id}")
    embedder = load_embedder(embed_model_id)
    
    # 8) Create chunk embeddings
    print("Computing chunk embeddings...")
    chunk_embeddings = encode_texts(
        model=embedder,
        texts=chunks_to_embed,
        batch_size=batch_size,
        normalize=True,
    )
    
    # 9) Create table embeddings
    print("Computing table embeddings...")
    #expand abbreviations of table texts 
    table_to_text_exp = [expand_abbreviations_excluding_parens(t, abbr_map) for t in table_to_text]
    
    table_embeddings = encode_texts(
        model=embedder,
        texts=table_to_text_exp,
        batch_size=batch_size,
        normalize=True,
    )
    
    # 10) Create expanded text embedding
    print("Computing expanded text embedding...")
    tokenizer = AutoTokenizer.from_pretrained(embed_model_id)
    
    # Tokenize and truncate expanded_text
    tokens = tokenizer(
        expanded_text,
        truncation=True,
        max_length=max_tokens_expanded,
        return_tensors=None,
        return_attention_mask=False,
    )
    
    # Decode back to text (only the first max_tokens_expanded tokens)
    truncated_text = tokenizer.decode(tokens["input_ids"], skip_special_tokens=True)
    
    # Compute embedding
    expanded_embedding = encode_texts(
        model=embedder,
        texts=[truncated_text],
        batch_size=1,
        normalize=True,
    )
    
    # 11) Package results
    payload: Dict[str, Any] = {
        "pdf_name": Path(pdf_path).stem,
        "model_id": embed_model_id,
        "tokenizer_id": embed_model_id,
        "max_tokens": max_tokens,
        "chunks": {
            "original_texts": original_texts,  # list[str], original chunk texts
            "texts": chunks_to_embed,               # list[str], one per chunk
            "embeddings": chunk_embeddings,        # np.ndarray [n_chunks, d]
        },
        "tables": {
            "texts": table_to_text_exp,                # list[str], one per table serialization. Expanded to LLMs
            "embeddings": table_embeddings,        # np.ndarray [n_tables, d]
            "original_texts": all_records_table_to_text,  # table in json format, with columns and values. Perfect for retrieving. Not Expanded
        },
        "expanded_text": {
            "text": truncated_text,
            "embedding": expanded_embedding,       # shape [1, d]
        },
    }
        
    with open(output_file, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        
    embedding_dim = chunk_embeddings.shape[1] if chunk_embeddings.size else "n/a"
    print(f"✓ Saved embeddings to: {output_file}")
    print(f"Summary: {len(chunks_to_embed)} chunks | {len(table_to_text)} tables | Embedding dim: {embedding_dim}")
    
    return payload


def main(pdf_path: str, output_folder: str = f'{REPO_PATH}/data/clinical_guidelines/guideline_emb/first_try/'):
    """Example usage of the pdf_to_embeddings function."""
    result = pdf_to_embeddings(
        pdf_path=pdf_path,
        output_folder=output_folder,
        embed_model_id="Qwen/Qwen3-Embedding-0.6B",
        max_tokens=600,
        batch_size=2
    )
    print("Processing complete!")
    return result


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3:
        print("Usage: python pdf_to_embeddings.py <pdf_path> <output_folder>")
        main(sys.argv[1], sys.argv[2])
    else:
        pdf_path = f"{REPO_PATH}/data/clinical_guidelines/IDSA/Leishmaniasis.pdf"
        # pdf_path = f"{REPO_PATH}/data/clinical_guidelines/ASCO/her2.pdf"
        # pdf_path = f"{REPO_PATH}/data/clinical_guidelines/Thyroid Carcinoma.pdf"
        output_file = f'{REPO_PATH}/data/clinical_guidelines/guideline_emb/second_try/'
        main(pdf_path, output_file)