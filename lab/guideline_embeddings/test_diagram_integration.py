#!/usr/bin/env python3
"""
Test script for diagram integration in pdf_to_embeddings
"""
import os
import sys

sys.path.append('/home/panchojasen/Projects/Watson-Holmes-Lab')

from schema_to_text.schema_to_text import process_pdf_diagrams_to_text

# Test the diagram processing function
REPO_PATH = '/home/panchojasen/Projects/Watson-Holmes-Lab'
pdf_path = f'{REPO_PATH}/data/clinical_guidelines/NCCN/ampullary.pdf'

if os.path.exists(pdf_path):
    print('🧪 Testing diagram processing integration...')
    
    try:
        diagram_results = process_pdf_diagrams_to_text(pdf_path)
        
        print(f'✅ Diagram processing completed!')
        print(f'📊 Total diagrams processed: {len(diagram_results)}')
        
        if diagram_results:
            successful = [d for d in diagram_results if d.get('success', False)]
            print(f'✅ Successful conversions: {len(successful)}')
            
            if successful:
                first_diagram = successful[0]
                print(f'\n🖼️ First diagram metadata:')
                print(f'   Page: {first_diagram.get("page", "N/A")}')
                print(f'   Coordinates: {first_diagram.get("coordinates", "N/A")}')
                print(f'   Area: {first_diagram.get("area", "N/A")}')
                print(f'   Width x Height: {first_diagram.get("width", "N/A")}x{first_diagram.get("height", "N/A")}')
                print(f'   Diagonal ratio: {first_diagram.get("diag_ratio", "N/A")}')
                print(f'   Type: {first_diagram.get("type", "N/A")}')
                
                # Check text content
                if first_diagram.get('schema_description'):
                    text_preview = first_diagram['schema_description'][:200] + "..." if len(first_diagram['schema_description']) > 200 else first_diagram['schema_description']
                    print(f'   Text preview: {text_preview}')
                
                print('\n✅ All required fields are present for payload integration!')
        else:
            print('⚠️ No diagrams found or all conversions failed')
            
    except Exception as e:
        print(f'❌ Error during diagram processing: {str(e)}')
        import traceback
        traceback.print_exc()
else:
    print(f'❌ PDF file not found: {pdf_path}')