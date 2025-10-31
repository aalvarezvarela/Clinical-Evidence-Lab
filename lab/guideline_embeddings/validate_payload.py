#!/usr/bin/env python3
"""
Validate the diagram integration in the pdf_to_embeddings pipeline
"""
import os
import pickle
import sys

sys.path.append('/home/panchojasen/Projects/Watson-Holmes-Lab')

def validate_payload_structure(payload_file):
    """Validate that the payload contains proper diagram structure"""
    
    if not os.path.exists(payload_file):
        print(f"❌ Payload file not found: {payload_file}")
        return False
    
    try:
        with open(payload_file, 'rb') as f:
            payload = pickle.load(f)
        
        print("🧪 Validating payload structure...")
        
        # Check main structure
        required_keys = ['pdf_name', 'model_id', 'chunks', 'tables', 'diagrams', 'expanded_text']
        for key in required_keys:
            if key not in payload:
                print(f"❌ Missing key: {key}")
                return False
        
        print("✅ All main keys present")
        
        # Check diagrams structure
        diagrams = payload['diagrams']
        diagram_keys = ['texts', 'embeddings', 'page_numbers', 'metadata']
        
        for key in diagram_keys:
            if key not in diagrams:
                print(f"❌ Missing diagram key: {key}")
                return False
        
        print("✅ All diagram keys present")
        
        # Check data consistency
        num_diagrams = len(diagrams['texts'])
        
        if len(diagrams['page_numbers']) != num_diagrams:
            print(f"❌ Page numbers length mismatch: {len(diagrams['page_numbers'])} vs {num_diagrams}")
            return False
            
        if len(diagrams['metadata']) != num_diagrams:
            print(f"❌ Metadata length mismatch: {len(diagrams['metadata'])} vs {num_diagrams}")
            return False
        
        if diagrams['embeddings'].shape[0] != num_diagrams:
            print(f"❌ Embeddings shape mismatch: {diagrams['embeddings'].shape[0]} vs {num_diagrams}")
            return False
        
        print("✅ Data consistency validated")
        
        # Print summary
        print(f"\n📊 Payload Summary:")
        print(f"   PDF: {payload['pdf_name']}")
        print(f"   Model: {payload['model_id']}")
        print(f"   Chunks: {len(payload['chunks']['texts'])}")
        print(f"   Tables: {len(payload['tables']['texts'])}")  
        print(f"   Diagrams: {num_diagrams}")
        
        if num_diagrams > 0:
            print(f"\n🖼️ Diagram Details:")
            for i, (text, page, metadata) in enumerate(zip(
                diagrams['texts'][:3],  # Show first 3
                diagrams['page_numbers'][:3],
                diagrams['metadata'][:3]
            )):
                print(f"   Diagram {i+1}:")
                print(f"     Page: {page}")
                print(f"     Coordinates: {metadata.get('coordinates', 'N/A')}")
                print(f"     Area: {metadata.get('area', 'N/A')}")
                print(f"     Text preview: {text[:100]}...")
            
            if num_diagrams > 3:
                print(f"   ... and {num_diagrams - 3} more diagrams")
        
        print("\n✅ Payload validation successful!")
        return True
        
    except Exception as e:
        print(f"❌ Error loading payload: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    # Test with existing payload if available
    REPO_PATH = '/home/panchojasen/Projects/Watson-Holmes-Lab'
    test_payload = f'{REPO_PATH}/test_output/ampullary.pkl'
    
    validate_payload_structure(test_payload)