#!/usr/bin/env python3
"""
Test payload creation with diagrams
"""
import os
import sys

import numpy as np

sys.path.append('/home/panchojasen/Projects/Watson-Holmes-Lab')

from schema_to_text.schema_to_text import process_pdf_diagrams_to_text


def test_payload_structure():
    """Test the payload structure for diagrams"""
    
    # Mock diagram data structure (similar to what we get from process_pdf_diagrams_to_text)
    mock_diagram_results = [
        {
            'page': 6,
            'coordinates': (22.93, 26.49, 666.64, 376.79),
            'width': 752,
            'height': 572,
            'area': 225488.77,
            'diag_ratio': 0.164,
            'type': 'drawing_based',
            'schema_description': 'This is a medical flowchart showing diagnostic procedures for ampullary adenocarcinoma...',
            'diagram_text': 'NCCN Guidelines Version 2.2025\nAmpullary Adenocarcinoma\nClinical suspicion...',
            'success': True
        },
        {
            'page': 7,
            'coordinates': (25.0, 30.0, 700.0, 400.0),
            'width': 752,
            'height': 572,
            'area': 250000.0,
            'diag_ratio': 0.175,
            'type': 'drawing_based',
            'schema_description': 'This diagram illustrates the surgical treatment pathways...',
            'diagram_text': 'Surgical Treatment\nPancreaticoduodenectomy\nAdjuvant therapy...',
            'success': True
        }
    ]
    
    # Mock abbreviation map
    abbr_map = {'NCCN': 'National Comprehensive Cancer Network'}
    
    # Process diagrams following the same pattern as the main function
    diagram_texts = []
    diagram_page_numbers = []
    diagram_metadata = []
    
    for diagram in mock_diagram_results:
        if diagram.get('success', False) and diagram.get('schema_description'):
            # In real implementation, we would expand abbreviations here
            diagram_text = diagram['schema_description']
            diagram_texts.append(diagram_text)
            
            # Store page number
            diagram_page_numbers.append(diagram['page'])
            
            # Store metadata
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
    
    # Mock embeddings (in real implementation, these would be computed)
    diagram_embeddings = np.random.rand(len(diagram_texts), 384).astype(np.float32)
    
    # Create payload structure
    payload_diagrams = {
        "texts": diagram_texts,
        "embeddings": diagram_embeddings,
        "page_numbers": diagram_page_numbers,
        "metadata": diagram_metadata,
    }
    
    print("🧪 Testing payload structure for diagrams...")
    print(f"✅ Diagram texts: {len(payload_diagrams['texts'])} items")
    print(f"✅ Diagram embeddings shape: {payload_diagrams['embeddings'].shape}")
    print(f"✅ Page numbers: {payload_diagrams['page_numbers']}")
    print(f"✅ Metadata entries: {len(payload_diagrams['metadata'])}")
    
    print(f"\n📋 First diagram text preview:")
    print(f"   {payload_diagrams['texts'][0][:100]}...")
    
    print(f"\n📍 First diagram metadata:")
    for key, value in payload_diagrams['metadata'][0].items():
        print(f"   {key}: {value}")
    
    print("\n✅ Payload structure is ready for integration!")
    return payload_diagrams

if __name__ == "__main__":
    test_payload_structure()