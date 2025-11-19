#!/usr/bin/env python3
"""
Dataset creation utilities for working with the Chroma database.
"""
import json
import os
import random
from typing import Any, Dict, List, Optional

import chromadb
import dotenv
from chromadb.config import Settings

dotenv.load_dotenv()

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------
REPO_PATH = os.getenv("REPO_PATH", "/home/panchojasen/Projects/Watson-Holmes-Lab")

# Default Chroma database path (can be overridden by passing chroma_dir parameter)
def get_default_chroma_path(chroma_name: str = "nov25") -> str:
    """Get the default Chroma database path for a given database name."""
    return f"{REPO_PATH}/data/clinical_embeddings/{chroma_name}/chroma_db/"

# Default path
CHROMA_DB_PATH = get_default_chroma_path()


# ------------------------------------------------------------------------------
# Chroma Client and Collections
# ------------------------------------------------------------------------------

def get_client(chroma_dir: str = CHROMA_DB_PATH) -> Any:
    """Connect to Chroma persistent client."""
    return chromadb.PersistentClient(path=chroma_dir, settings=Settings(allow_reset=True))


def get_collections(client: Any) -> Dict[str, Any]:
    """Retrieve or create the Chroma collections."""
    return {
        "chunks": client.get_or_create_collection(name="guidelines_chunks", metadata={"hnsw:space": "cosine"}),
        "tables": client.get_or_create_collection(name="guidelines_tables", metadata={"hnsw:space": "cosine"}),
        "expanded": client.get_or_create_collection(name="guidelines_expanded", metadata={"hnsw:space": "cosine"}),
    }


# ------------------------------------------------------------------------------
# PDF List Extraction
# ------------------------------------------------------------------------------

def get_pdf_list(chroma_dir: str = CHROMA_DB_PATH) -> List[str]:
    """
    Get all unique PDF names from the Chroma database.
    
    Args:
        chroma_dir: Path to the Chroma database directory
        
    Returns:
        List of unique PDF names found in the database
    """
    client = get_client(chroma_dir)
    collections = get_collections(client)
    
    pdf_names = set()
    
    # Check each collection for PDF names
    for collection_name, collection in collections.items():
        try:
            # Get a sample of documents to find PDF names
            results = collection.get(limit=1000)  # Get first 1000 entries
            
            if results and results.get('metadatas'):
                for metadata in results['metadatas']:
                    if metadata and 'pdf_name' in metadata:
                        pdf_names.add(metadata['pdf_name'])
                        
            print(f"Collection {collection_name}: Found {len([m for m in results.get('metadatas', []) if m and 'pdf_name' in m])} entries with pdf_name")
                        
        except Exception as e:
            print(f"Error accessing collection {collection_name}: {e}")
    
    return sorted(list(pdf_names))


# ------------------------------------------------------------------------------
# Sample Data Extraction
# ------------------------------------------------------------------------------

def get_sample_data_from_pdf(
    pdf_name: str,
    chroma_dir: str = CHROMA_DB_PATH,
    num_first_chunks: int = 3,
    num_random_chunks: int = 5,
    num_tables: int = 2,
    num_diagrams: int = 2,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Get sample data from a specific PDF in the Chroma database.
    
    Args:
        pdf_name: Name of the PDF to extract data from
        chroma_dir: Path to the Chroma database directory
        num_first_chunks: Number of first chunks to retrieve (default: 3)
        num_random_chunks: Number of random additional chunks to retrieve (default: 5)
        num_tables: Number of tables to retrieve (default: 2)
        num_diagrams: Number of expanded/diagram entries to retrieve (default: 2)
        
    Returns:
        Dictionary with keys: 'first_chunks', 'targeted_chunks', 'tables', 'expanded'
        Each value is a list of dictionaries containing 'id', 'document', 'metadata', 'section'
    """
    client = get_client(chroma_dir)
    collections = get_collections(client)
    
    result = {
        'first_chunks': [],
        'targeted_chunks': [],
        'tables': [],
        'diagrams': []
    }
    
    # 1. Get chunks (first 3 + 5 random)
    chunks_collection = collections['chunks']
    try:
        # Get all chunks for this PDF
        all_chunks = chunks_collection.get(
            where={"pdf_name": pdf_name},
            include=["documents", "metadatas"]
        )
        
        if all_chunks and all_chunks.get('ids'):
            all_chunk_ids = all_chunks['ids']
            all_chunk_docs = all_chunks['documents']
            all_chunk_metas = all_chunks['metadatas']
            
            # Get first N chunks
            num_available = len(all_chunk_ids)
            first_n = min(num_first_chunks, num_available)
            
            for i in range(first_n):
                result['first_chunks'].append({
                    'id': all_chunk_ids[i],
                    'document': all_chunk_docs[i],
                    'metadata': all_chunk_metas[i],
                    'section': 'chunks'
                })
            
            # Get random chunks (excluding the first ones)
            if num_available > num_first_chunks:
                remaining_indices = list(range(num_first_chunks, num_available))
                num_random_to_get = min(num_random_chunks, len(remaining_indices))
                random_indices = random.sample(remaining_indices, num_random_to_get)
                
                for idx in random_indices:
                    result['targeted_chunks'].append({
                        'id': all_chunk_ids[idx],
                        'document': all_chunk_docs[idx],
                        'metadata': all_chunk_metas[idx],
                        'section': 'chunks'
                    })
            
            print(f"Retrieved {len(result['first_chunks'])} first chunks and {len(result['targeted_chunks'])} random chunks")
    
    except Exception as e:
        print(f"Error retrieving chunks: {e}")
    
    # 2. Get tables
    tables_collection = collections['tables']
    try:
        tables_data = tables_collection.get(
            where={"pdf_name": pdf_name},
            limit=num_tables,
            include=["documents", "metadatas"]
        )
        
        if tables_data and tables_data.get('ids'):
            for i in range(len(tables_data['ids'])):
                result['tables'].append({
                    'id': tables_data['ids'][i],
                    'document': tables_data['documents'][i],
                    'metadata': tables_data['metadatas'][i],
                    'section': 'tables'
                })
            
            print(f"Retrieved {len(result['tables'])} tables")
    
    except Exception as e:
        print(f"Error retrieving tables: {e}")
    
    # 3. Get expanded (diagrams)
    expanded_collection = collections['expanded']
    try:
        expanded_data = expanded_collection.get(
            where={"pdf_name": pdf_name},
            limit=num_diagrams,
            include=["documents", "metadatas"]
        )
        
        if expanded_data and expanded_data.get('ids'):
            for i in range(len(expanded_data['ids'])):
                result['diagrams'].append({
                    'id': expanded_data['ids'][i],
                    'document': expanded_data['documents'][i],
                    'metadata': expanded_data['metadatas'][i],
                    'section': 'diagrams'
                })
            
            print(f"Retrieved {len(result['diagrams'])} expanded/diagram entries")
    
    except Exception as e:
        print(f"Error retrieving expanded entries: {e}")
    
    return result


# ------------------------------------------------------------------------------
# Save Data Functions
# ------------------------------------------------------------------------------

def save_pdf_data(
    pdf_name: str,
    data: Dict[str, List[Dict[str, Any]]],
    output_dir: str = f"{REPO_PATH}/data/clinical_guideline_evaluation/row_text"
) -> str:
    """
    Save the extracted PDF data to a JSON file.
    
    Args:
        pdf_name: Name of the PDF
        data: The data dictionary returned by get_sample_data_from_pdf
        output_dir: Directory to save the file (default: data/clinical_guideline_evaluation/row_text)
        
    Returns:
        Path to the saved file
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Create filename from pdf_name (sanitize it)
    safe_filename = pdf_name.replace('/', '_').replace('\\', '_')
    output_path = os.path.join(output_dir, f"{safe_filename}.json")
    
    # Prepare data with metadata
    output_data = {
        'pdf_name': pdf_name,
        'data': data,
        'summary': {
            'first_chunks': len(data.get('first_chunks', [])),
            'targeted_chunks': len(data.get('targeted_chunks', [])),
            'tables': len(data.get('tables', [])),
            'diagrams': len(data.get('diagrams', []))
        }
    }
    
    # Save to JSON file
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    return output_path


def process_all_pdfs(
    chroma_dir: str = CHROMA_DB_PATH,
    output_dir: str = f"{REPO_PATH}/data/clinical_guideline_evaluation/row_text",
    num_first_chunks: int = 3,
    num_random_chunks: int = 8,
    num_tables: int = 3,
    num_diagrams: int = 2,
) -> Dict[str, str]:
    """
    Process all PDFs in the Chroma database and save their data.
    
    Args:
        chroma_dir: Path to the Chroma database directory
        output_dir: Directory to save the files
        num_first_chunks: Number of first chunks to retrieve
        num_random_chunks: Number of random chunks to retrieve
        num_tables: Number of tables to retrieve
        num_diagrams: Number of diagrams to retrieve
        
    Returns:
        Dictionary mapping PDF names to their saved file paths
    """
    # Get list of all PDFs
    pdf_list = get_pdf_list(chroma_dir)
    
    print(f"Processing {len(pdf_list)} PDFs...")
    print(f"Output directory: {output_dir}")
    print("=" * 80)
    
    saved_files = {}
    
    for i, pdf_name in enumerate(pdf_list, 1):
        print(f"\n[{i}/{len(pdf_list)}] Processing: {pdf_name}")
        
        try:
            # Get sample data
            data = get_sample_data_from_pdf(
                pdf_name=pdf_name,
                chroma_dir=chroma_dir,
                num_first_chunks=num_first_chunks,
                num_random_chunks=num_random_chunks,
                num_tables=num_tables,
                num_diagrams=num_diagrams
            )
            
            # Save to file
            output_path = save_pdf_data(pdf_name, data, output_dir)
            saved_files[pdf_name] = output_path
            
            print(f"  ✓ Saved to: {output_path}")
            
        except Exception as e:
            print(f"  ✗ Error processing {pdf_name}: {e}")
    
    print("\n" + "=" * 80)
    print(f"Completed! Processed {len(saved_files)}/{len(pdf_list)} PDFs")
    print(f"Files saved to: {output_dir}")
    
    return saved_files


