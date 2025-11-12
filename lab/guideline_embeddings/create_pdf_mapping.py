#!/usr/bin/env python3
"""
Create a mapping of PDF names in Chroma database to their actual file paths.
"""
import glob
import os
import sys
from typing import Dict, List

from dotenv import load_dotenv

# Environment setup
load_dotenv()
REPO_PATH = os.getenv("REPO_PATH", "/home/panchojasen/Projects/Watson-Holmes-Lab")
sys.path.append(REPO_PATH)

from lab.guideline_embeddings.query_chroma.query_rerankers import get_client


def get_pdf_names_from_chroma(chroma_dir: str) -> List[str]:
    """Get all unique PDF names from the Chroma database."""
    client = get_client(chroma_dir)
    
    # Get collections
    collections = client.list_collections()
    print(f"Available collections: {[c.name for c in collections]}")
    
    pdf_names = set()
    
    # Check each collection for PDF names
    for collection_info in collections:
        try:
            collection = client.get_collection(collection_info.name)
            # Get a sample of documents to find PDF names
            results = collection.get(limit=1000)  # Get first 1000 entries
            
            if results and results.get('metadatas'):
                for metadata in results['metadatas']:
                    if metadata and 'pdf_name' in metadata:
                        pdf_names.add(metadata['pdf_name'])
                        
            print(f"Collection {collection_info.name}: Found {len([m for m in results.get('metadatas', []) if m and 'pdf_name' in m])} entries")
                        
        except Exception as e:
            print(f"Error accessing collection {collection_info.name}: {e}")
    
    return sorted(list(pdf_names))

def create_pdf_path_mapping(pdf_names: List[str], guidelines_dir: str) -> Dict[str, str]:
    """Create mapping from PDF names to their actual file paths."""
    
    # Find all PDF files in the guidelines directory
    pdf_files = []
    for root, dirs, files in os.walk(guidelines_dir):
        for file in files:
            if file.lower().endswith('.pdf'):
                pdf_files.append(os.path.join(root, file))
    
    print(f"Found {len(pdf_files)} PDF files in {guidelines_dir}")
    
    # Create mapping
    mapping = {}
    
    for pdf_name in pdf_names:
        # Look for matching files
        matches = []
        for pdf_file in pdf_files:
            filename = os.path.basename(pdf_file)
            # Remove .pdf extension for comparison
            base_name = filename.replace('.pdf', '')
            
            if pdf_name == base_name:
                matches.append(pdf_file)
        
        if len(matches) == 1:
            mapping[pdf_name] = matches[0]
            print(f"✅ {pdf_name} -> {matches[0]}")
        elif len(matches) > 1:
            # If multiple matches, take the first one but warn
            mapping[pdf_name] = matches[0]
            print(f"⚠️  {pdf_name} -> {matches[0]} (multiple matches: {len(matches)})")
        else:
            print(f"❌ {pdf_name} -> NOT FOUND")
    
    return mapping

def main():
    chroma_dir = f"{REPO_PATH}/data/clinical_embeddings/nov25/chroma_db/"
    guidelines_dir = f"{REPO_PATH}/data/clinical_guidelines"
    
    print("🔍 Getting PDF names from Chroma database...")
    pdf_names = get_pdf_names_from_chroma(chroma_dir)
    
    print(f"\n📋 Found {len(pdf_names)} unique PDF names in Chroma:")
    for name in pdf_names:
        print(f"  - {name}")
    
    print(f"\n🗂️  Creating mapping to actual file paths...")
    mapping = create_pdf_path_mapping(pdf_names, guidelines_dir)
    
    print(f"\n📊 Final mapping ({len(mapping)} PDFs mapped):")
    print("PDF_NAME_TO_PATH_MAPPING = {")
    for pdf_name, path in mapping.items():
        print(f'    "{pdf_name}": "{path}",')
    print("}")
    
    return mapping

if __name__ == "__main__":
    main()