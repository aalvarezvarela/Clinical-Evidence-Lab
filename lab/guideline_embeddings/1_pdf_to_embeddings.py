"""
PDF to Embeddings Converter

This script converts PDF documents to vector embeddings for clinical guidelines.
It processes PDFs through chunking, table extraction, and creates embeddings
using a specified embedding model.
"""

import os
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import Process, Queue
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
    pdf_to_markdown_per_page,
)
from lab.guideline_embeddings.utils.utils_preprocessing import (
    expand_abbreviations_excluding_parens,
    extract_abbreviations,
    process_tables,
)

# Disable tokenizers parallelism to avoid fork warnings when using multiprocessing
os.environ["TOKENIZERS_PARALLELISM"] = "false"

dotenv.load_dotenv()
REPO_PATH = os.getenv('REPO_PATH')

if REPO_PATH:
    sys.path.append(REPO_PATH)

class SimpleChunk:
    """Simple chunk object to mimic the interface expected by the processing pipeline."""
    def __init__(self, text, meta=None):
        self.text = text
        self.meta = meta or {}

class BasicTokenizerChunker:
    def __init__(self, tokenizer, max_tokens=800, overlap=80):
        assert 0 <= overlap < max_tokens
        self.tok = tokenizer
        self.max_tokens = max_tokens
        self.overlap = overlap

    def chunk(self, dl_doc):
        # Get plain text from the page/document
        text = dl_doc.export_text() if hasattr(dl_doc, "export_text") else getattr(dl_doc, "text", "")
        text = (text or "").strip()
        if not text:
            return []
        ids = self.tok.encode(text, add_special_tokens=False)
        step = self.max_tokens - self.overlap
        out = []
        for start in range(0, len(ids), step):
            end = min(start + self.max_tokens, len(ids))
            piece = self.tok.decode(ids[start:end])
            out.append(SimpleChunk(text=piece, meta=getattr(dl_doc, "meta", {})))
        return out

def _chunk_with_timeout_worker(doc, chunker, result_queue):
    """Worker function to execute chunking in a separate process."""
    try:
        chunks = chunker.chunk(dl_doc=doc)
        result_queue.put(('success', list(chunks)))
    except Exception as e:
        result_queue.put(('error', e))

class TimeoutException(Exception):
    """Exception raised when a process times out."""
    pass

def robust_chunk_page(doc, chunker, fallback_chunker=None, timeout=30, timeout_count_ref=None):
    """Attempts to chunk a document using the provided chunker with timeout protection.

    Args:
        doc: Document to chunk
        chunker: Primary chunker to use
        fallback_chunker: Optional fallback chunker for error cases
        timeout: Maximum seconds to wait for chunking (default: 5)
        timeout_count_ref: Dict with 'count' key to track timeout occurrences

    Returns:
        List[BaseChunk]: list of extracted chunks
    """
    try:
        # Try chunking with timeout protection
        result_queue = Queue()
        p = Process(target=_chunk_with_timeout_worker, args=(doc, chunker, result_queue))
        p.start()
        p.join(timeout=timeout)
        
        if p.is_alive():
            print(f"⚠️ Chunking is taking longer than {timeout} seconds... terminating")
            p.terminate()
            p.join()  # Ensure cleanup
            
            # Increment timeout counter
            if timeout_count_ref is not None:
                timeout_count_ref['count'] += 1
            
            raise TimeoutException(f"Chunking timeout after {timeout} seconds")
        
        # Check if we got a result
        if not result_queue.empty():
            status, result = result_queue.get()
            if status == 'success':
                return result
            elif status == 'error':
                # Check if it's a known encoding error that should trigger fallback
                if isinstance(result, (TypeError, ValueError)) and ('TextEncodeInput' in str(result) or 'InputSequence' in str(result)):
                    print(f"⚠️ Encoding error in chunking: {result}")
                    raise TimeoutException(f"Encoding error, using fallback: {result}")
                else:
                    raise result
        else:
            raise TimeoutException("No result returned from chunking process")
            
    except (RecursionError, TimeoutException, TypeError, ValueError) as e:
        # Fallback: basic tokenizer-based chunking
        if isinstance(e, RecursionError):
            error_type = "RecursionError"
        elif isinstance(e, TimeoutException):
            error_type = "TimeoutException"
        else:
            error_type = f"{type(e).__name__}"
        
        print(f"⚠️ {error_type} in chunking, falling back to BasicTokenizerChunker")
        if fallback_chunker is None:
            # Use a simple text splitting approach if no chunker available
            text = doc.export_text() if hasattr(doc, "export_text") else getattr(doc, "text", "")
            text = (text or "").strip()
            if not text:
                return []
            # Simple word-based chunking as last resort
            words = text.split()
            chunk_size = 500  # words
            chunks = []
            for i in range(0, len(words), chunk_size):
                chunk_text = " ".join(words[i:i + chunk_size])
                chunks.append(SimpleChunk(text=chunk_text, meta=getattr(doc, "meta", {})))
            return chunks
        else:
            result = fallback_chunker.chunk(doc)
            return list(result) if result is not None else []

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


def process_docling_to_embeddings(
    pdf_path: Path,
    embed_model_id: str,
    max_tokens: int,
    max_tokens_expanded: int,
    batch_size: int,
    keep_table_captions: bool,
    insert_table_placeholder: bool,
    merge_peers: bool,
) -> Dict[str, Any]:
    """
    Process PDF through docling pipeline to create text and table embeddings.
    This function runs in parallel with diagram processing.
    """
    print("🔄 Starting docling processing...")
    
    # 1) Convert PDF to markdown per page (sequential processing)
    docs, text_per_page = pdf_to_markdown_per_page(pdf_path, normalize=False)
    print("✓ PDF converted to markdown")
    
    total_md_text = "\n\n".join(text_per_page[i] for i in text_per_page)
    
    # 2) Extract and expand abbreviations
    abbr_map = extract_abbreviations(total_md_text)
    print(f"✓ Found {len(abbr_map)} abbreviations")
    expanded_text = expand_abbreviations_excluding_parens(total_md_text, abbr_map)
    print("✓ Abbreviations expanded")
    
    # 3) Set up tokenizer and chunker
    hf_tok = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(embed_model_id),
        max_tokens=max_tokens,
    )
    
    chunker = PreprocessingHybridChunker(
        tokenizer=hf_tok,
        merge_peers=merge_peers,
        abbr_map=abbr_map
    )
    
    # Create fallback chunker once to reuse in case of recursion errors
    fallback_chunker = BasicTokenizerChunker(hf_tok.tokenizer, max_tokens=max_tokens, overlap=60)
    
    # 4) Process chunks
    chunks_to_embed = []
    original_texts = []
    chunk_page_numbers = []
    timeout_count_ref = {'count': 0}  # Track number of pages that hit timeout
    current_timeout = 45  # Initial timeout value
    
    print(f"Processing {len(text_per_page)} pages for chunking...")
    
    for page_num in docs:
        print(f"  Chunking page {page_num + 1}...")
        page_doc = docs[page_num]

        page_chunks = robust_chunk_page(
            doc=page_doc, 
            chunker=chunker, 
            fallback_chunker=fallback_chunker,
            timeout=current_timeout,
            timeout_count_ref=timeout_count_ref
        )
        
        # Ensure we have a valid result
        if page_chunks is None:
            page_chunks = []
        
        new_timeout = 1
        # After 3 timeouts, reduce timeout to 0.5 seconds
        if timeout_count_ref['count'] >= 3 and current_timeout != new_timeout:
            current_timeout = new_timeout
            print(f"⚠️ 3 pages have hit timeout limit. Reducing timeout to {new_timeout} seconds for remaining pages.")
        
        for chunk in page_chunks:
            try:
                ctx_text = chunker.contextualize(chunk=chunk)
                chunks_to_embed.append(ctx_text)
                original_texts.append(chunk.text)
                chunk_page_numbers.append(page_num)
            except RecursionError as re:
                print(f"⚠️ RecursionError during contextualization on page {page_num + 1}, chunk skipped")
                print(f"   Chunk preview: {chunk.text[:100]}...")
                # Skip this problematic chunk but continue processing
                continue
            
                    

    # 5) Process tables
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
    
    # 6) Load embedding model and compute embeddings
    print(f"Loading embedding model: {embed_model_id}")
    embedder = load_embedder(embed_model_id)
    
    print("Computing chunk embeddings...")
    chunk_embeddings = encode_texts(
        model=embedder,
        texts=chunks_to_embed,
        batch_size=batch_size,
        normalize=True,
    )
    
    print("Computing table embeddings...")
    table_to_text_exp = [expand_abbreviations_excluding_parens(t, abbr_map) for t in table_to_text]
    table_embeddings = encode_texts(
        model=embedder,
        texts=table_to_text_exp,
        batch_size=batch_size,
        normalize=True,
    )
    
    # 7) Create expanded text embedding
    print("Computing expanded text embedding...")
    tokenizer = AutoTokenizer.from_pretrained(embed_model_id)
    
    tokens = tokenizer(
        expanded_text,
        truncation=True,
        max_length=max_tokens_expanded,
        return_tensors=None,
        return_attention_mask=False,
    )
    
    truncated_text = tokenizer.decode(tokens["input_ids"], skip_special_tokens=True)
    expanded_embedding = encode_texts(
        model=embedder,
        texts=[truncated_text],
        batch_size=1,
        normalize=True,
    )
    
    print("✓ Docling processing completed")
    
    return {
        'embedder': embedder,
        'abbr_map': abbr_map,
        'chunks': {
            'original_texts': original_texts,
            'texts': chunks_to_embed,
            'embeddings': chunk_embeddings,
            'page_numbers': chunk_page_numbers,
        },
        'tables': {
            'texts': table_to_text_exp,
            'embeddings': table_embeddings,
            'original_texts': all_records_table_to_text,
            'page_numbers': table_page_num,
        },
        'expanded_text': {
            'text': truncated_text,
            'embedding': expanded_embedding,
        }
    }


def process_diagrams_to_text(pdf_path: Path) -> Dict[str, Any]:
    """
    Process PDF diagrams to text descriptions.
    This function runs in parallel with docling processing.
    """
    print("🔄 Starting diagram processing...")
    
    diagram_texts = []
    diagram_page_numbers = []
    diagram_metadata = []
    
    diagram_results = process_pdf_diagrams_to_text(str(pdf_path))
    
    if diagram_results:
        print(f"✓ Processed {len(diagram_results)} diagrams")
        
        for diagram in diagram_results:
            if diagram.get('schema_description') == 'not a diagram':
                continue
            
            if diagram.get('success', False) and diagram.get('schema_description'):
                diagram_text = diagram['schema_description']
                diagram_texts.append(diagram_text)
                
                # Store page number (convert to 0-based if needed)
                diagram_page_numbers.append(diagram['page'])
                
                # Store metadata (bbox, area, ratio, etc.)
                metadata = {
                    'coordinates': diagram.get('coordinates', None),
                    'width': diagram.get('width', 0),
                    'height': diagram.get('height', 0),
                    'area': diagram.get('area', 0),
                    'diag_ratio': diagram.get('diag_ratio', 0),
                    'type': diagram.get('type', 'drawing_based'),
                    'original_diagram_text': diagram.get('diagram_text', ''),
                }
                diagram_metadata.append(metadata)
    else:
        print("⚠️ No diagrams found in PDF")
    
    print("✓ Diagram processing completed")
    
    return {
        'diagram_texts': diagram_texts,
        'diagram_page_numbers': diagram_page_numbers,
        'diagram_metadata': diagram_metadata,
    }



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
    diagram_to_text: bool = True,
    parallel_diagram_processing: bool = True,
) -> Dict[str, Any]:
    """
    Convert a PDF document to embeddings and save the results.
    Uses parallel processing for docling pipeline and diagram processing.
    
    Args:
        pdf_path (str): Path to the input PDF file
        output_folder (str): Path where to save the embeddings (.pkl file)
        embed_model_id (str): HuggingFace model ID for embeddings
        max_tokens (int): Maximum tokens per chunk
        max_tokens_expanded (int): Maximum tokens for expanded text embedding
        batch_size (int): Batch size for embedding computation
        keep_table_captions (bool): Whether to keep table captions in processing
        insert_table_placeholder (bool): Whether to insert table placeholders
        merge_peers (bool): Whether to merge undersized sibling chunks
        diagram_to_text (bool): Whether to process diagrams to text
        parallel_diagram_processing (bool): Whether to process diagrams in parallel
        
    Returns:
        Dict[str, Any]: The payload dictionary that was saved
    """
    pdf_path = Path(pdf_path)
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    output_file = output_folder / f"{pdf_path.stem}.pkl"

    print(f"Processing PDF: {pdf_path}")
    print("🚀 Starting parallel processing...")

    # Start both processes in parallel using ThreadPoolExecutor
    max_workers = 1
    if parallel_diagram_processing:
        max_workers = 2
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit both tasks
        docling_future = executor.submit(
            process_docling_to_embeddings,
            pdf_path,
            embed_model_id,
            max_tokens,
            max_tokens_expanded,
            batch_size,
            keep_table_captions,
            insert_table_placeholder,
            merge_peers
        )
        
        diagram_future = None
        if diagram_to_text:
            diagram_future = executor.submit(
                process_diagrams_to_text,
                pdf_path
            )
        
        # Wait for both tasks to complete
        print("⏳ Waiting for parallel tasks to complete...")
        docling_result = docling_future.result()
        print("✅ Docling processing completed")
        
        diagram_result = None
        if diagram_future:
            diagram_result = diagram_future.result()
            print("✅ Diagram processing completed")
        
    # Now process diagram embeddings using the embedder from docling_result
    diagram_embeddings = np.empty((0, 0), dtype=np.float32)
    diagram_texts_expanded = []
    diagram_page_numbers = []
    diagram_metadata = []
    
    if diagram_to_text and diagram_result:
        diagram_texts = diagram_result['diagram_texts']
        diagram_page_numbers = diagram_result['diagram_page_numbers']
        diagram_metadata = diagram_result['diagram_metadata']
        
        if diagram_texts:
            print("Computing diagram embeddings...")
            # Expand abbreviations in diagram texts using abbr_map from docling processing
            abbr_map = docling_result['abbr_map']
            diagram_texts_expanded = [
                expand_abbreviations_excluding_parens(text, abbr_map) 
                for text in diagram_texts
            ]
            
            # Use the embedder from docling processing
            embedder = docling_result['embedder']
            diagram_embeddings = encode_texts(
                model=embedder,
                texts=diagram_texts_expanded,
                batch_size=batch_size,
                normalize=True,
            )
            print(f"✓ Created {len(diagram_texts_expanded)} diagram embeddings")
            
            # Validate diagram data consistency
            assert len(diagram_texts_expanded) == len(diagram_page_numbers) == len(diagram_metadata)
    
    # Package results
    payload: Dict[str, Any] = {
        "pdf_name": Path(pdf_path).stem,
        "model_id": embed_model_id,
        "tokenizer_id": embed_model_id,
        "max_tokens": max_tokens,
        "chunks": docling_result['chunks'],
        "tables": docling_result['tables'],
        "diagrams": {
            "texts": diagram_texts_expanded,
            "embeddings": diagram_embeddings,
            "page_numbers": diagram_page_numbers,
            "metadata": diagram_metadata,
        },
        "expanded_text": docling_result['expanded_text'],
    }
        
    with open(output_file, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        
    embedding_dim = docling_result['chunks']['embeddings'].shape[1] if docling_result['chunks']['embeddings'].size else "n/a"
    print(f"✓ Saved embeddings to: {output_file}")
    
    chunk_count = len(docling_result['chunks']['texts'])
    table_count = len(docling_result['tables']['texts'])
    diagram_count = len(diagram_texts_expanded)
    
    print(f"Summary: {chunk_count} chunks | {table_count} tables | {diagram_count} diagrams | Embedding dim: {embedding_dim}")
    
    return payload


def main(pdf_path: str, output_folder: str):
    """Example usage of the pdf_to_embeddings function."""
    
    # Ensure output folder exists
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    result = pdf_to_embeddings(
        pdf_path=pdf_path,
        output_folder=output_folder,
        embed_model_id="Qwen/Qwen3-Embedding-0.6B",
        max_tokens=600,
        batch_size=1,
    )
    print("Processing complete!")
    return result


if __name__ == "__main__":
    import glob

    # Define input directory - All Guidelines folder
    all_guidelines_path = f"{REPO_PATH}/data/clinical_guidelines/All Guidelines/"
    output_path = f'{REPO_PATH}/data/clinical_embeddings/nov25/'
    
    # Ensure output directory exists
    Path(output_path).mkdir(parents=True, exist_ok=True)
    
    # Collect all PDFs from each subfolder in All Guidelines
    pdf_files = []
    if os.path.exists(all_guidelines_path):
        # Get all subdirectories in All Guidelines
        subfolders = [f for f in os.listdir(all_guidelines_path) 
                     if os.path.isdir(os.path.join(all_guidelines_path, f))]
        
        print(f"Found {len(subfolders)} subfolders in All Guidelines/")
        
        for subfolder in subfolders:
            subfolder_path = os.path.join(all_guidelines_path, subfolder)
            # Get all PDFs in this subfolder
            folder_pdfs = glob.glob(os.path.join(subfolder_path, "*.pdf"))
            
            if folder_pdfs:
                # Take all PDFs from this folder
                pdf_files.extend(folder_pdfs)
                print(f"📁 {subfolder}: Found {len(folder_pdfs)} PDF(s)")
            else:
                print(f"📁 {subfolder}: No PDFs found")
    else:
        print(f"⚠️ All Guidelines directory not found: {all_guidelines_path}")
    
    print(f"\nFound {len(pdf_files)} PDF files to process (all PDFs from all subfolders)")
    
    # Process each PDF file
    processed_count = 0
    skipped_count = 0
    failed_count = 0
    
    for pdf_path in pdf_files:
        pdf_name = Path(pdf_path).stem
        output_file = Path(output_path) / f"{pdf_name}.pkl"
        
        # Check if output file already exists
        if output_file.exists():
            print(f"⏭️  Skipping {pdf_name} - output file already exists: {output_file}")
            skipped_count += 1
            continue
        
      
        print(f"\n📄 Processing {pdf_name} ({processed_count + 1}/{len(pdf_files) - skipped_count})...")
        try:
            result = main(pdf_path, output_path)
            processed_count += 1
            print(f"✅ Successfully processed {pdf_name}")
        except Exception as e:
            # Check if it's a corrupted PDF error
            error_msg = str(e)
            if "FileDataError" in str(type(e).__name__) or "Failed to open file" in error_msg or "corrupted" in error_msg.lower():
                print(f"⚠️ Skipping {pdf_name} - PDF file appears to be corrupted or unreadable")
                print(f"   Error: {error_msg}")
                failed_count += 1
            else:
                # Re-raise other types of errors
                raise

    
    print(f"\n🎉 Processing complete!")
    print(f"📊 Summary: {processed_count} processed, {skipped_count} skipped, {failed_count} failed (corrupted), {len(pdf_files)} total")
