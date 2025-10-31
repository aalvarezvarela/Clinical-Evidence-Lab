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
from docling_core.types.doc.document import DoclingDocument
from schema_to_text.schema_to_text import process_pdf_diagrams_to_text
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

from lab.guideline_embeddings.utils.utils_pdf import (
    PreprocessingHybridChunker,
    pdf_to_markdown,
    pdf_to_markdown_per_page,
)
from lab.guideline_embeddings.utils.utils_preprocessing import (
    expand_abbreviations_excluding_parens,
    extract_abbreviations,
    process_tables,
)

dotenv.load_dotenv()
REPO_PATH = os.getenv('REPO_PATH')

if REPO_PATH:
    sys.path.append(REPO_PATH)

def create_page_filtered_document(doc: DoclingDocument, page_number: int) -> DoclingDocument:
    """
    Create a filtered document containing only items from the specified page.
    
    Args:
        doc: Original DoclingDocument
        page_number: Page number to filter (0-based)
        
    Returns:
        DoclingDocument: Filtered document with items only from the specified page
    """
    # Create a new document with the same structure but filtered content
    filtered_doc = DoclingDocument(
        name=f"{doc.name}_page_{page_number}",
        origin=doc.origin,
        pages={page_number: doc.pages[page_number]} if page_number in doc.pages else {}
    )
    
    # Filter items by page number
    for item_list_name in ['texts', 'pictures', 'tables', 'key_value_items', 'form_items']:
        item_list = getattr(doc, item_list_name)
        filtered_items = []
        
        for item in item_list:
            # Check if any provenance reference is from the target page
            if hasattr(item, 'prov') and item.prov:
                item_pages = [prov.page_no for prov in item.prov if hasattr(prov, 'page_no')]
                if page_number in item_pages:
                    filtered_items.append(item)
        
        setattr(filtered_doc, item_list_name, filtered_items)
    
    # Filter groups by checking their child items
    filtered_groups = []
    for group in doc.groups:
        # For each group, check if it contains items from the target page
        if hasattr(group, 'content') and group.content:
            group_has_page_items = False
            for ref_item in group.content:
                # Try to resolve the reference and check its page
                try:
                    resolved = ref_item.resolve(doc)
                    if hasattr(resolved, 'prov') and resolved.prov:
                        item_pages = [prov.page_no for prov in resolved.prov if hasattr(prov, 'page_no')]
                        if page_number in item_pages:
                            group_has_page_items = True
                            break
                except:
                    # If resolution fails, skip this group
                    continue
            
            if group_has_page_items:
                filtered_groups.append(group)
    
    filtered_doc.groups = filtered_groups
    
    return filtered_doc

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
    max_tokens_expanded: int = 10000,
    batch_size: int = 2,
    keep_table_captions: bool = False,
    insert_table_placeholder: bool = False,
    merge_peers: bool = True,
    diagram_to_text:bool = True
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

    docs, text_per_page = pdf_to_markdown_per_page(pdf_path)
    print("✓ PDF converted to markdown")
    
    total_md_text = "\n\n".join(text_per_page[i] for i in range(len(text_per_page)))
    # 2) Extract abbreviations
    abbr_map = extract_abbreviations(total_md_text)
    print(f"✓ Found {len(abbr_map)} abbreviations")
    
    # 3) Expand abbreviations
    expanded_text = expand_abbreviations_excluding_parens(total_md_text, abbr_map)
    print("✓ Abbreviations expanded")
    

    # 5) Set up tokenizer and chunker (cached for reuse)
    hf_tok = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(embed_model_id),
        max_tokens=max_tokens,
    )
    
    chunker = PreprocessingHybridChunker(
        tokenizer=hf_tok,
        merge_peers=merge_peers,
        abbr_map=abbr_map
    )
    
    # 6) Chunk each page individually and track page numbers
    chunks_to_embed = []
    original_texts = []
    chunk_page_numbers = []
    
    print(f"Processing {len(text_per_page)} pages for chunking...")
    
    for page_num in docs:
        print(f"  Chunking page {page_num + 1}...")
        
        # Create a page-filtered document
        page_doc = docs[page_num]
        
        # Chunk this page's document
      
        page_chunks_iter = chunker.chunk(dl_doc=page_doc)
        page_chunks = list(page_chunks_iter)
        
        # Process chunks from this page
        for chunk in page_chunks:
            ctx_text = chunker.contextualize(chunk=chunk)  # enriched with headings/captions
            chunks_to_embed.append(ctx_text)
            original_texts.append(chunk.text)  # keep track of original text
            chunk_page_numbers.append(page_num)  # track which page this chunk came from
                
    table_to_text = []
    all_records_table_to_text = []
    table_page_num = []
    
    for page_number in text_per_page:
        page_md_text = text_per_page[page_number]
        table_to_text_page, all_records_table_to_text_page, clean_text = process_tables(
            text=page_md_text,
            keep_captions=keep_table_captions,
            insert_placeholder=insert_table_placeholder
        )
        if table_to_text_page:
            print(f"✓ Processed {len(table_to_text_page)} rows in page {page_number + 1}")
        
        table_to_text.extend(table_to_text_page)
        all_records_table_to_text.extend(all_records_table_to_text_page)
        table_page_num.extend([page_number]*len(table_to_text_page))

    print(f"✓ Created {len(chunks_to_embed)} chunks from {len(text_per_page)} pages")
    assert len(chunks_to_embed) == len(original_texts) == len(chunk_page_numbers)
    assert len(table_to_text) == len(table_page_num) == len(all_records_table_to_text)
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
    
    # 11) Process diagrams to text
    diagram_texts = []
    diagram_embeddings = np.empty((0, 0), dtype=np.float32)
    diagram_page_numbers = []
    diagram_metadata = []
    
    if diagram_to_text:
        print("Processing diagrams to text...")
        diagram_results = process_pdf_diagrams_to_text(str(pdf_path))
        
        if diagram_results:
            print(f"✓ Processed {len(diagram_results)} diagrams")
            
            # Extract diagram texts and metadata
            for diagram in diagram_results:
                if diagram.get('schema_description') == 'not a diagram':
                    continue
                
                if diagram.get('success', False) and diagram.get('schema_description'):
                    # Expand abbreviations in diagram text
                    diagram_text = diagram['schema_description']
                    expanded_diagram_text = expand_abbreviations_excluding_parens(diagram_text, abbr_map)
                    diagram_texts.append(expanded_diagram_text)
                    
                    # Store page number (convert to 0-based if needed)
                    diagram_page_numbers.append(diagram['page'])
                    
                    # Store metadata (bbox, area, ratio, etc.)
                    metadata = {
                        'coordinates': diagram.get('coordinates', None),  # (x0, y0, x1, y1)
                        'width': diagram.get('width', 0),
                        'height': diagram.get('height', 0),
                        'area': diagram.get('area', 0),
                        'diag_ratio': diagram.get('diag_ratio', 0),
                        'type': diagram.get('type', 'drawing_based'),
                        'original_diagram_text': diagram.get('diagram_text', ''),  # OCR text from diagram region
                    }
                    diagram_metadata.append(metadata)
            
            # Compute diagram embeddings if we have texts
            if diagram_texts:
                print("Computing diagram embeddings...")
                diagram_embeddings = encode_texts(
                    model=embedder,
                    texts=diagram_texts,
                    batch_size=batch_size,
                    normalize=True,
                )
                print(f"✓ Created {len(diagram_texts)} diagram embeddings")
                
                # Validate diagram data consistency
                assert len(diagram_texts) == len(diagram_page_numbers) == len(diagram_metadata)
        else:
            print("⚠️ No diagrams found in PDF")
    
    # 12) Package results
    payload: Dict[str, Any] = {
        "pdf_name": Path(pdf_path).stem,
        "model_id": embed_model_id,
        "tokenizer_id": embed_model_id,
        "max_tokens": max_tokens,
        "chunks": {
            "original_texts": original_texts,  # list[str], original chunk texts
            "texts": chunks_to_embed,               # list[str], one per chunk
            "embeddings": chunk_embeddings,        # np.ndarray [n_chunks, d]
            "page_numbers": chunk_page_numbers,           # list[int], page number for each chunk (0-based)
        },
        "tables": {
            "texts": table_to_text_exp,                # list[str], one per table serialization. Expanded to LLMs
            "embeddings": table_embeddings,        # np.ndarray [n_tables, d]
            "original_texts": all_records_table_to_text,
            "page_numbers": table_page_num,                # list[int], page number for each table (0-based)
        },
        "diagrams": {
            "texts": diagram_texts,                    # list[str], converted diagram descriptions. Expanded to LLMs
            "embeddings": diagram_embeddings,          # np.ndarray [n_diagrams, d]
            "page_numbers": diagram_page_numbers,      # list[int], page number for each diagram (0-based)
            "metadata": diagram_metadata,              # list[dict], metadata for each diagram (coordinates, area, etc.)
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
    print(f"Summary: {len(chunks_to_embed)} chunks | {len(table_to_text)} tables | {len(diagram_texts)} diagrams | Embedding dim: {embedding_dim}")
    
    return payload


def main(pdf_path: str, output_folder: Optional[str] = None):
    """Example usage of the pdf_to_embeddings function."""
    
    # Ensure output folder exists
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    result = pdf_to_embeddings(
        pdf_path=pdf_path,
        output_folder=output_folder,
        embed_model_id="Qwen/Qwen3-Embedding-0.6B",
        max_tokens=600,
        batch_size=6
    )
    print("Processing complete!")
    return result


if __name__ == "__main__":

    pdf_path = f"{REPO_PATH}/data/clinical_guidelines/IDSA/Leishmaniasis.pdf"
    # pdf_path = f"{REPO_PATH}/data/clinical_guidelines/ASCO/her2.pdf"
    # pdf_path = f"{REPO_PATH}/data/clinical_guidelines/Thyroid Carcinoma.pdf"
    pdf_path = f"{REPO_PATH}/data/clinical_guidelines/NCCN/ampullary.pdf"
    # pdf_path = f"{REPO_PATH}/data/clinical_guidelines/diabetes.pdf"
    output_path = f'{REPO_PATH}/data/clinical_guidelines/guideline_emb/diagrams/'
    main(pdf_path, output_path)
