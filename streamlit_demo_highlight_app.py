import os
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

import fitz  # PyMuPDF
import streamlit as st
from dotenv import load_dotenv

# Environment setup
load_dotenv()
REPO_PATH = os.getenv("REPO_PATH", "")
if not REPO_PATH:
    st.error("⚠️ REPO_PATH environment variable is not set. Please configure it to point to the Watson-Holmes-Lab repository root.")
    st.stop()

sys.path.append(REPO_PATH)

# Import required modules
try:
    # Import from the correct module name (3_highlight_pdf_text.py)
    import importlib.util

    from lab.guideline_embeddings.guideline_evidence_checker import (
        evaluate_claim_with_guidelines,
    )
    from lab.utils.streamlit_utils import password_gate

    # Load the module dynamically since it starts with a number
    highlight_pdf_path = os.path.join(REPO_PATH, "lab/guideline_embeddings/3_highlight_pdf_text.py")
    spec = importlib.util.spec_from_file_location("highlight_pdf_module", highlight_pdf_path)
    
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {highlight_pdf_path}")
    
    highlight_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(highlight_module)
    
    # Extract the functions we need
    extract_texts_from_evaluation_result = highlight_module.extract_texts_from_evaluation_result
    highlight_text_in_pdf = highlight_module.highlight_text_in_pdf
    
    # Password protection - after imports are successful
    password_gate('Clinical Guideline Evidence Highlighter')
    
except ImportError as e:
    st.error(f"❌ Import error: {e}")
    st.error("Please ensure the repository structure is correct and all dependencies are installed.")
    st.stop()
except Exception as e:
    st.error(f"❌ Module loading error: {e}")
    st.error("Please ensure the repository structure is correct and all dependencies are installed.")
    st.stop()

# Page configuration
st.set_page_config(
    page_title="Clinical Guideline Evidence Highlighter",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.title("🔬 Clinical Guideline Evidence Highlighter")
st.markdown("Enter a clinical question or claim to find supporting evidence in guidelines and see highlighted PDF passages.")

# Available PDF options
PDF_OPTIONS = {
    "Leishmaniasis (IDSA)": f"{REPO_PATH}/data/clinical_guidelines/IDSA/Leishmaniasis.pdf",
    "HER2 Cancer (ASCO)": f"{REPO_PATH}/data/clinical_guidelines/ASCO/her2.pdf",
    "Thyroid Carcinoma": f"{REPO_PATH}/data/clinical_guidelines/Thyroid Carcinoma.pdf"
}

# Session state initialization
if "evaluation_result" not in st.session_state:
    st.session_state.evaluation_result = None
if "highlighted_pdf_path" not in st.session_state:
    st.session_state.highlighted_pdf_path = None
if "selected_pdf_path" not in st.session_state:
    st.session_state.selected_pdf_path = None
if "show_highlighted" not in st.session_state:
    st.session_state.show_highlighted = False

@st.cache_data
def render_pdf_pages(pdf_path: str, max_pages: int = 10) -> list:
    """Render PDF pages as images for display."""
    try:
        doc = fitz.open(pdf_path)
        images = []
        
        for page_num in range(min(len(doc), max_pages)):
            page = doc[page_num]
            # Render at reasonable resolution
            mat = fitz.Matrix(1.5, 1.5)  # 150% zoom
            pix = page.get_pixmap(matrix=mat)
            img_data = pix.tobytes("png")
            images.append({
                'page_number': page_num + 1,
                'image_data': img_data
            })
        
        doc.close()
        return images
    except Exception as e:
        st.error(f"Error rendering PDF: {e}")
        return []

@st.cache_data
def get_pdf_bytes(pdf_path: str) -> bytes:
    """Cache PDF file reading."""
    with open(pdf_path, "rb") as f:
        return f.read()

def display_pdf_viewer(pdf_path: str, col, is_highlighted: bool = False):
    """Display PDF in the given column."""
    with col:
        pdf_type = "🖍️ Highlighted Guideline" if is_highlighted else "📄 Selected Guideline"
        st.subheader(pdf_type)
        
        if not os.path.exists(pdf_path):
            st.error(f"PDF file not found: {pdf_path}")
            return
        
        # Get cached PDF bytes
        try:
            pdf_bytes = get_pdf_bytes(pdf_path)
            
            # Show download link
            download_label = "📥 Download Highlighted PDF" if is_highlighted else "📥 Download Original PDF"
            filename = f"highlighted_{os.path.basename(pdf_path)}" if is_highlighted else os.path.basename(pdf_path)
            
            st.download_button(
                label=download_label,
                data=pdf_bytes,
                file_name=filename,
                mime="application/pdf"
            )
            
            # Display PDF as images
            note_text = "📝 Highlighted PDF may take a few seconds to render..." if is_highlighted else "📝 Large PDFs may take a few seconds to render..."
            st.info(note_text)
            
            with st.spinner("Rendering PDF pages..."):
                max_pages = 15 if not is_highlighted else 10  # Show fewer pages for highlighted to save processing
                images = render_pdf_pages(pdf_path, max_pages=max_pages)
            
            if images:
                for img_info in images:
                    caption = f"Page {img_info['page_number']}"
                    if is_highlighted:
                        caption = f"Highlighted Page {img_info['page_number']}"
                    
                    st.image(
                        img_info['image_data'], 
                        caption=caption,
                        use_container_width=True
                    )
                
                if len(images) >= max_pages and is_highlighted:
                    st.info(f"Preview shows first {max_pages} pages. Download the PDF to see all pages with highlights.")
            else:
                st.error("Failed to render PDF pages")
                    
        except Exception as e:
            st.error(f"Error displaying PDF: {e}")

def format_evaluation_result(result: Dict[str, Any]) -> None:
    """Format and display the evaluation result."""
    st.subheader("📊 Evidence Assessment")
    
    # Main assessment metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        assessment_type = result.get('assessment_type', 'unknown').title()
        st.metric("Input Type", assessment_type)
    
    with col2:
        evidence_support = result.get('evidence_support', 'unknown').replace('_', ' ').title()
        st.metric("Evidence Support", evidence_support)
    
    with col3:
        highlight_count = len(result.get('passage_ids_to_highlight', []))
        st.metric("Highlighted Passages", highlight_count)
    
    # Detailed reasoning
    st.subheader("💭 Reasoning")
    reason = result.get('reason', 'No reasoning provided')
    st.write(reason)
    
    # Supporting passages
    passage_ids = result.get('passage_ids_to_highlight', [])
    ranked_passages = result.get('ranked_passages', {})
    
    if passage_ids and ranked_passages:
        st.subheader("📋 Supporting Evidence Passages")
        
        for passage_id in passage_ids:
            if passage_id in ranked_passages:
                passage = ranked_passages[passage_id]
                
                # Get page number with fallback
                page_num = passage.get('page_number', 'Unknown')
                category = passage.get('category', 'Unknown')
                
                with st.expander(f"Passage {passage_id} (Page {page_num})"):
                    col_info, col_page = st.columns([3, 1])
                    
                    with col_info:
                        st.write(f"**Category:** {category}")
                        if page_num != 'Unknown':
                            st.write(f"**Page:** {page_num}")
                    
                    with col_page:
                        if page_num != 'Unknown':
                            st.info(f"📄 Page {page_num}")
                    
                    # Display text snippet
                    text = passage.get('text', passage.get('original_text', ''))
                    if text:
                        if len(text) > 500:
                            st.write(f"**Text Preview:** {text[:500]}...")
                            with st.expander("Show full text"):
                                st.write(text)
                        else:
                            st.write(f"**Text:** {text}")
                    else:
                        st.warning("No text content available for this passage")
            else:
                st.warning(f"⚠️ Passage ID {passage_id} not found in ranked passages")
    elif passage_ids:
        st.warning("⚠️ Passage IDs found but no ranked passages data available")
    else:
        st.info("ℹ️ No specific passages were highlighted for this query")
    
    # Debug section
    with st.expander("🔧 Debug Information"):
        st.json(result.get('raw_response', 'No raw response available'))

def run_pipeline(user_input: str, pdf_path: str) -> Optional[Dict[str, Any]]:
    """Run the complete pipeline and return results."""
    try:
        # Step 1: Evaluate claim with guidelines
        with st.spinner("🔍 Analyzing claim against clinical guidelines..."):
            evaluation_result = evaluate_claim_with_guidelines(
                user_input=user_input.strip(),
                max_evidence_passages=8,
                print_evaluation=False,  # Don't print to console in streamlit
                service_tier='flex'
            )
        
        if not evaluation_result:
            st.error("Failed to get evaluation result from guidelines")
            return None
        
        # Step 2: Extract texts for highlighting
        with st.spinner("📝 Extracting text passages for highlighting..."):
            texts_to_highlight = extract_texts_from_evaluation_result(evaluation_result)
        
        if not texts_to_highlight:
            st.warning("No texts identified for highlighting")
            return evaluation_result
        
        # Step 3: Generate highlighted PDF
        with st.spinner("🖍️ Creating highlighted PDF..."):
            # Create temporary file for highlighted PDF
            temp_dir = tempfile.gettempdir()
            highlighted_filename = f"highlighted_{os.path.basename(pdf_path)}"
            highlighted_path = os.path.join(temp_dir, highlighted_filename)
            
            # Highlight the PDF
            highlight_count = highlight_text_in_pdf(
                input_pdf_path=pdf_path,
                output_pdf_path=highlighted_path,
                texts_to_highlight=texts_to_highlight,
                case_sensitive=False,
                whole_words=False,
                fuzzy_fallback=True,
                fuzzy_threshold=0.8,
                character_limit=3
            )
            
            if highlight_count > 0:
                st.session_state.highlighted_pdf_path = highlighted_path
                st.session_state.show_highlighted = True  # Switch to highlighted view
                st.success(f"✅ Created {highlight_count} highlight annotations")
            else:
                st.warning("⚠️ No text passages could be highlighted in the PDF")
        
        return evaluation_result
        
    except Exception as e:
        st.error(f"❌ Pipeline error: {str(e)}")
        st.error("Full traceback:")
        st.code(traceback.format_exc())
        return None

# Main layout: two columns
col_pdf, col_input = st.columns([3, 2])

# Left column: PDF selection and viewer
with col_pdf:
    # PDF selection
    selected_pdf_name = st.selectbox(
        "🗂️ Select Clinical Guideline",
        options=list(PDF_OPTIONS.keys()),
        help="Choose a clinical guideline PDF to analyze"
    )
    
    selected_pdf_path = PDF_OPTIONS[selected_pdf_name]
    st.session_state.selected_pdf_path = selected_pdf_path
    
    # Reset highlighted view if PDF selection changes
    if 'last_selected_pdf' not in st.session_state:
        st.session_state.last_selected_pdf = selected_pdf_path
    elif st.session_state.last_selected_pdf != selected_pdf_path:
        st.session_state.show_highlighted = False
        st.session_state.highlighted_pdf_path = None
        st.session_state.evaluation_result = None
        st.session_state.last_selected_pdf = selected_pdf_path
    
    # Display the appropriate PDF
    if st.session_state.show_highlighted and st.session_state.highlighted_pdf_path and os.path.exists(st.session_state.highlighted_pdf_path):
        # Show highlighted PDF
        display_pdf_viewer(st.session_state.highlighted_pdf_path, st.container(), is_highlighted=True)
        
        # Add button to switch back to original
        if st.button("👁️ View Original PDF", help="Switch back to viewing the original (non-highlighted) PDF"):
            st.session_state.show_highlighted = False
            st.rerun()
    else:
        # Show original PDF
        display_pdf_viewer(selected_pdf_path, st.container(), is_highlighted=False)

# Right column: Input and results
with col_input:
    st.subheader("🤔 Enter Your Question or Claim")
    
    # User input
    user_input = st.text_area(
        "Clinical question or claim:",
        height=120,
        placeholder="Example: What is the recommended dosage regimen of liposomal amphotericin B for cutaneous leishmaniasis?",
        help="Enter a clinical question or claim to evaluate against the selected guideline"
    )
    
    # Run button
    run_analysis = st.button("🚀 Run Analysis", type="primary", use_container_width=True)
    
    # Process input
    if run_analysis:
        if not user_input.strip():
            st.error("⚠️ Please enter a question or claim to analyze")
        elif not st.session_state.selected_pdf_path:
            st.error("⚠️ Please select a PDF file")
        else:
            # Run the pipeline
            result = run_pipeline(user_input.strip(), st.session_state.selected_pdf_path)
            if result:
                st.session_state.evaluation_result = result
    
    # Display results
    if st.session_state.evaluation_result:
        st.markdown("---")
        format_evaluation_result(st.session_state.evaluation_result)
        
        # Show switch to highlighted view button if not already showing it
        if not st.session_state.show_highlighted and st.session_state.highlighted_pdf_path and os.path.exists(st.session_state.highlighted_pdf_path):
            st.markdown("---")
            if st.button("🖍️ View Highlighted PDF", type="secondary", use_container_width=True, help="Switch to viewing the highlighted PDF with evidence passages marked"):
                st.session_state.show_highlighted = True
                st.rerun()

# Footer
st.markdown("---")
st.caption("🔬 Clinical Guideline Evidence Highlighter - Watson Holmes Lab")