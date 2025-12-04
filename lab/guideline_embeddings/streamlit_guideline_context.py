import gc
import hashlib
import os
import sys
import traceback
from typing import Any, Dict, Optional

from dotenv import load_dotenv

# Environment setup
load_dotenv()
REPO_PATH = os.getenv("REPO_PATH", "")


sys.path.append(REPO_PATH)

import streamlit as st
import streamlit.components.v1 as components
from streamlit_pdf_viewer import pdf_viewer

CHROMA_NAME = "nov25"
# Updated path for the actual Chroma database used by the new system
CHROMA_DB_PATH = f"{REPO_PATH}/data/clinical_embeddings/{CHROMA_NAME}/chroma_db/"
GUIDELINES_DIR = f"{REPO_PATH}/data/clinical_guidelines"
DEFAULT_PASSAGE_N = 12
TOP_K = 60
BIENCODER = "Qwen/Qwen3-Embedding-0.6B"

from lab.guideline_embeddings.create_pdf_mapping import (
    create_pdf_path_mapping,
    get_pdf_names_from_chroma,
)

# Import required modules
from lab.guideline_embeddings.evidence_checker.guideline_evidence_checker import (
    evaluate_claim_with_context_retrieval,
    evaluate_claim_with_guidelines,
)
from lab.guideline_embeddings.highlight_pdf.highlight_pdf_text import (
    extract_texts_from_evaluation_result,
    highlight_text_in_pdf_to_bytes,
)
from lab.guideline_embeddings.query_chroma.query_rerankers import (
    embed_query,
    get_client,
    load_embedder,
)
from lab.utils.streamlit_utils import password_gate


# Initialize global client (keep cached for efficiency)
@st.cache_resource
def get_global_client():
    """Get a cached Chroma client."""
    return get_client(CHROMA_DB_PATH)

@st.cache_data
def generate_pdf_mapping():
    """Generate PDF name to path mapping dynamically from Chroma database."""
    try:
        # Get PDF names from Chroma database
        pdf_names = get_pdf_names_from_chroma(CHROMA_DB_PATH)
        
        # Create mapping to actual file paths
        mapping = create_pdf_path_mapping(pdf_names, GUIDELINES_DIR)
        
        return mapping
    except Exception as e:
        st.error(f"Error generating PDF mapping: {e}")
        return {}

# Get global client instance
CHROMA_CLIENT = get_global_client()

# Generate PDF mapping dynamically
PDF_NAME_TO_PATH_MAPPING = generate_pdf_mapping()

# Password protection - after imports are successful
password_gate('Clinical Guideline Evidence Highlighter')
    
# Page configuration
st.set_page_config(
    page_title="Clinical Guideline Evidence Highlighter - Text & Diagrams",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.title("🔬 Clinical Guideline Evidence Highlighter")
st.markdown("Enter a clinical question or claim to find supporting evidence in guidelines and see highlighted PDF passages with text highlights and diagram annotations.")

# Available PDF options - dynamically generated from folders
def get_pdf_options():
    """Generate PDF options dynamically using the PDF mapping."""
    pdf_options = {}
    
    # Use the dynamically generated PDF mapping
    for pdf_name, pdf_path in PDF_NAME_TO_PATH_MAPPING.items():
        # Get the immediate parent folder name (last folder containing the PDF)
        folder_name = os.path.basename(os.path.dirname(pdf_path))
        
        # Capitalize each word properly for display
        display_name_parts = []
        for word in pdf_name.replace('_', ' ').replace('-', ' ').split():
            # Capitalize first letter of each word
            capitalized_word = word.capitalize()
            display_name_parts.append(capitalized_word)
        
        display_name = ' '.join(display_name_parts)
        
        # Add folder name in parentheses
        full_display_name = f"{display_name} ({folder_name})"
        
        pdf_options[full_display_name] = pdf_path
    
    return pdf_options

PDF_OPTIONS = get_pdf_options()
# Add "ALL" option at the beginning
PDF_OPTIONS = {"🌟 ALL GUIDELINES (Search across all 86 PDFs in database)": "ALL", **PDF_OPTIONS}

# Session state initialization
if "evaluation_result" not in st.session_state:
    st.session_state.evaluation_result = None
if "highlighted_pdf_bytes" not in st.session_state:
    st.session_state.highlighted_pdf_bytes = None
if "selected_pdf_path" not in st.session_state:
    st.session_state.selected_pdf_path = None
if "prev_pdf_name" not in st.session_state:
    st.session_state.prev_pdf_name = None
if "service_tier" not in st.session_state:
    st.session_state.service_tier = "flex"
if "result_pdfs" not in st.session_state:
    st.session_state.result_pdfs = []
if "current_result_pdf_index" not in st.session_state:
    st.session_state.current_result_pdf_index = 0
if "showing_result_pdf" not in st.session_state:
    st.session_state.showing_result_pdf = False
if "highlighted_result_pdfs" not in st.session_state:
    st.session_state.highlighted_result_pdfs = {}


def extract_pdfs_from_results(evaluation_result: Dict[str, Any]) -> list:
    """Extract unique PDF names from LLM-selected evidence passages only."""
    if not evaluation_result:
        return []
    
    ranked_passages = evaluation_result.get('ranked_passages', {})
    # Only get passages that were actually selected by the LLM as evidence
    passage_ids_to_highlight = evaluation_result.get('passage_ids_to_highlight', [])
    pdf_names = set()
    
    # Only count PDFs that have LLM-selected evidence passages
    for passage_id in passage_ids_to_highlight:
        if passage_id in ranked_passages:
            passage = ranked_passages[passage_id]
            pdf_name = passage.get('pdf_name')
            if pdf_name and pdf_name != 'Unknown':
                pdf_names.add(pdf_name)
    
    # Return as sorted list for consistent ordering
    return sorted(list(pdf_names))

def create_highlighted_pdfs_for_all_mode(evaluation_result: Dict[str, Any]) -> Dict[str, bytes]:
    """Create highlighted PDFs for each PDF with evidence passages in ALL mode."""
    if not evaluation_result or not evaluation_result.get('ranked_passages'):
        return {}
    
    highlighted_pdfs = {}
    ranked_passages = evaluation_result.get('ranked_passages', {})
    # Only get passages that were actually selected by the LLM as evidence
    passage_ids_to_highlight = evaluation_result.get('passage_ids_to_highlight', [])
    
    # Group LLM-selected passages by PDF
    passages_by_pdf = {}
    for passage_id in passage_ids_to_highlight:
        if passage_id in ranked_passages:
            passage = ranked_passages[passage_id]
            pdf_name = passage.get('pdf_name')
            if pdf_name and pdf_name != 'Unknown':
                if pdf_name not in passages_by_pdf:
                    passages_by_pdf[pdf_name] = []
                passages_by_pdf[pdf_name].append((passage_id, passage))
    
    # Create highlighted PDF for each PDF with passages
    for pdf_name, passages in passages_by_pdf.items():
        try:
            # Get PDF path
            if pdf_name not in PDF_NAME_TO_PATH_MAPPING:
                st.warning(f"⚠️ Could not find path for PDF: {pdf_name}")
                continue
                
            pdf_path = PDF_NAME_TO_PATH_MAPPING[pdf_name]
            
            # Create a temporary evaluation result for this specific PDF
            pdf_specific_result = {
                'ranked_passages': {pid: pdata for pid, pdata in passages},
                'passage_ids_to_highlight': [pid for pid, _ in passages]
            }
            
            # Extract texts for highlighting
            texts_to_highlight = extract_texts_from_evaluation_result(pdf_specific_result)
            
            if texts_to_highlight:
                # Create highlighted PDF
                highlighted_pdf_bytes, highlight_count = highlight_text_in_pdf_to_bytes(
                    input_pdf_path=pdf_path,
                    texts_to_highlight=texts_to_highlight,
                    case_sensitive=True,
                    whole_words=False,
                    fuzzy_fallback=True,
                    fuzzy_threshold=0.8,
                    character_limit=3
                )
                
                if highlight_count > 0:
                    highlighted_pdfs[pdf_name] = highlighted_pdf_bytes
                else:
                    st.warning(f"⚠️ No highlights created for {pdf_name}")
            else:
                st.warning(f"⚠️ No texts to highlight found for {pdf_name}")
                
        except Exception as e:
            st.error(f"❌ Error creating highlighted PDF for {pdf_name}: {str(e)}")
            continue
    
    return highlighted_pdfs

@st.cache_data
def get_pdf_bytes(pdf_path: str) -> bytes:
    """Cache PDF file reading."""
    with open(pdf_path, "rb") as f:
        return f.read()

def _pdf_key(pdf_bytes: bytes) -> str:
    """Stable key so the pdf_viewer refreshes when content changes"""
    head = pdf_bytes[:4096] if isinstance(pdf_bytes, (bytes, bytearray)) else bytes(str(pdf_bytes), 'utf-8')
    return "pdf_" + hashlib.md5(head).hexdigest() + f"_{len(pdf_bytes)}"

def render_pdf_in_slot(slot, pdf_bytes: bytes, file_name: str, caption: str, height: int = 1800):
    """Render PDF in a specific slot with stable key"""
    with slot:
        st.caption(caption)
        st.download_button(
            label="📥 Download PDF",
            data=pdf_bytes,
            file_name=file_name,
            mime="application/pdf",
            use_container_width=True,
        )
        pdf_viewer(pdf_bytes, width=1400, height=height, key=_pdf_key(pdf_bytes))

def display_pdf_embed(pdf_path: str, col, height: int = 900):
    """Display PDF using Streamlit's native PDF viewer."""
    with col:
      
        pdf_bytes = get_pdf_bytes(pdf_path)
        
        # Show download link first
        st.download_button(
            label="📥 Download PDF",
            data=pdf_bytes,
            file_name=os.path.basename(pdf_path),
            mime="application/pdf"
        )
        
        # Use Streamlit's PDF viewer - raise error if not available
        
        st.markdown("**PDF Viewer:**")
        pdf_viewer(pdf_bytes, width=1400, height=height)

def display_pdf_embed_bytes(pdf_bytes: bytes, col, height: int = 900):
    """Display PDF from binary data using Streamlit's native PDF viewer."""
    with col:
        # Show download link first
        st.download_button(
            label="📥 Download PDF",
            data=pdf_bytes,
            file_name="guideline.pdf",
            mime="application/pdf"
        )
        
        # Use Streamlit's PDF viewer
        st.markdown("**PDF Viewer:**")
        pdf_viewer(pdf_bytes, width=1400, height=height)
                    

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
        
        # Color code based on support level
        if 'supported' in evidence_support.lower():
            if 'not' in evidence_support.lower():
                # Not Supported - Red
                st.markdown(f'<div style="padding: 10px; border-radius: 5px; background-color: #ffebee; border-left: 4px solid #f44336;"><strong>Evidence Support</strong><br><span style="color: #d32f2f; font-size: 1.2em; font-weight: bold;">{evidence_support}</span></div>', unsafe_allow_html=True)
            elif 'partially' in evidence_support.lower():
                # Partially Supported - Orange
                st.markdown(f'<div style="padding: 10px; border-radius: 5px; background-color: #fff3e0; border-left: 4px solid #ff9800;"><strong>Evidence Support</strong><br><span style="color: #f57c00; font-size: 1.2em; font-weight: bold;">{evidence_support}</span></div>', unsafe_allow_html=True)
            else:
                # Supported - Green
                st.markdown(f'<div style="padding: 10px; border-radius: 5px; background-color: #e8f5e8; border-left: 4px solid #4caf50;"><strong>Evidence Support</strong><br><span style="color: #2e7d32; font-size: 1.2em; font-weight: bold;">{evidence_support}</span></div>', unsafe_allow_html=True)
        else:
            # Unknown/Other - Gray
            st.metric("Evidence Support", evidence_support)
    
    with col3:
        highlight_count = len(result.get('passage_ids_to_highlight', []))
        st.metric("Highlighted Passages", highlight_count)
    
    # Detailed reasoning
    st.subheader("💭 Reasoning")
    reason = result.get('reason', 'No reasoning provided')
    st.markdown(f'<div style="font-size: 2.8em; line-height: 1.7; font-weight: 400;">{reason}</div>', unsafe_allow_html=True)
    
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
                pdf_name = passage.get('pdf_name', 'Unknown')
                
                # Create expander title with PDF name for ALL mode
                if pdf_name != 'Unknown' and pdf_name:
                    expander_title = f"Passage {passage_id} - {pdf_name} (Page {page_num})"
                else:
                    expander_title = f"Passage {passage_id} (Page {page_num})"
                
                with st.expander(expander_title):
                    col_info, col_page = st.columns([3, 1])
                    
                    with col_info:
                        # Show PDF name if available (for ALL mode)
                        if pdf_name != 'Unknown' and pdf_name:
                            st.write(f"**PDF:** {pdf_name}")
                        
                        # Add visual indicator for diagram vs text
                        if category == 'diagram':
                            st.write(f"**Category:** 📊 {category.title()} (Red box)")
                        else:
                            st.write(f"**Category:** 📝 {category.title()}")
                        if page_num != 'Unknown':
                            st.write(f"**Page:** {page_num}")
                    
                    with col_page:
                        if page_num != 'Unknown':
                            if category == 'diagram':
                                st.error(f"📊 Page {page_num}")  # Red for diagrams
                            else:
                                st.info(f"📄 Page {page_num}")   # Blue for text
                    
                    # Display content based on category
                    if category == 'diagram':
                        # Show diagram description and coordinates
                        text = passage.get('text', '')
                        if text:
                            st.write(f"**Diagram Description:** {text[:300]}{'...' if len(text) > 300 else ''}")
                        
                        # Show diagram metadata if available
                        diagram_coords = passage.get('diagram_coordinates')
                        diagram_area = passage.get('diagram_area')
                        if diagram_coords:
                            st.write(f"**Coordinates:** {diagram_coords}")
                        if diagram_area:
                            st.write(f"**Area:** {diagram_area:,.0f} pixels²")
                    else:
                        # Display text snippet for non-diagram content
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

def run_all_guidelines_pipeline(user_input: str, max_evidence_passages: int = 10) -> Optional[Dict[str, Any]]:
    """Run analysis across all guidelines using evaluate_claim_with_context_retrieval."""
    try:
        with st.spinner("🔍 Analyzing across all 86 clinical guidelines..."):
            # Load embedder and calculate query embedding
            embedder = load_embedder(BIENCODER)
            query_embedding = embed_query(embedder, user_input.strip())
            # Delete embedder and force garbage collection to free memory
            del embedder
            gc.collect()
            
            # Get the correct client for the new Chroma database
            chroma_client = get_client(CHROMA_DB_PATH)
            
            # Use the evaluate_claim_with_context_retrieval function
            result = evaluate_claim_with_context_retrieval(
                user_input=user_input.strip(),
                client=chroma_client,
                query_embedding=query_embedding,
                max_evidence_passages=max_evidence_passages,
                top_n_pdfs=5,  # Get top 5 most relevant PDFs
                detail_top_k=max_evidence_passages,
                print_evaluation=False
            )
            
            # Print LLM JSON response for logging
            print(f"\n🤖 LLM JSON Response: {result}")
            
            if result and result.get('ranked_passages'):
                # Extract PDF names that have LLM-selected evidence
                evidence_pdfs = extract_pdfs_from_results(result)
                pdf_names_str = ", ".join(evidence_pdfs) if evidence_pdfs else "None"
                
                st.success(f"✅ Analysis completed - found {len(result.get('pdf_stats', []))} relevant guidelines with {len(result['ranked_passages'])} evidence passages")
                st.info(f"📋 **PDFs with evidence:** {pdf_names_str}")
                
                # Create highlighted PDFs for all PDFs with evidence
                with st.spinner("🖍️ Creating highlighted PDFs for evidence documents..."):
                    highlighted_pdfs = create_highlighted_pdfs_for_all_mode(result)
                    st.session_state.highlighted_result_pdfs = highlighted_pdfs
                
                return result
            else:
                st.error("❌ No results found from all guidelines analysis")
                return None
                
    except Exception as e:
        st.error(f"❌ All guidelines pipeline error: {str(e)}")
        st.error("Full traceback:")
        st.code(traceback.format_exc())
        return None

def run_pipeline(user_input: str, pdf_path: str, max_evidence_passages: int = 10) -> Optional[Dict[str, Any]]:
    """Run the complete pipeline and return results."""
    try:
        # Step 1: Evaluate claim with guidelines
        with st.spinner("🔍 Analyzing claim against clinical guidelines..."):
            # Extract PDF name from the selected PDF path for filtering
            selected_pdf_name = None
            if pdf_path:
                pdf_filename = os.path.basename(pdf_path)
                # Remove .pdf extension and use as filter
                selected_pdf_name = pdf_filename.replace('.pdf', '')
            
            # Load embedder, calculate query embedding, then clean up
            embedder = load_embedder(BIENCODER)
            query_embedding = embed_query(embedder, user_input.strip())
            # Delete embedder and force garbage collection to free memory
            del embedder
            gc.collect()
            
            evaluation_result = evaluate_claim_with_guidelines(
                user_input=user_input.strip(),
                client=CHROMA_CLIENT,
                query_embedding=query_embedding,
                top_k=TOP_K,
                max_evidence_passages=max_evidence_passages,
                print_evaluation=False,  # Don't print to console in streamlit
                service_tier=st.session_state.service_tier,
                pdf_name_filter=selected_pdf_name
            )
        
        if not evaluation_result:
            st.error("Failed to get evaluation result from guidelines")
            return None
        
        # Step 2: Extract texts for highlighting
        with st.spinner("📝 Extracting text passages for highlighting..."):
            texts_to_highlight = extract_texts_from_evaluation_result(evaluation_result)
        
        # Check if evidence is not supported - skip highlighting if so
        evidence_support = evaluation_result.get('evidence_support', '').lower()
        if 'not_supported' in evidence_support or evidence_support == 'not supported':
            st.info("ℹ️ Evidence is not supported - skipping PDF highlighting")
            return evaluation_result
        
        if not texts_to_highlight:
            st.warning("No texts identified for highlighting")
            return evaluation_result
        
        # Step 3: Generate highlighted PDF
        with st.spinner("🖍️ Creating highlighted PDF..."):
            # Highlight the PDF and get binary data
            highlighted_pdf_bytes, highlight_count = highlight_text_in_pdf_to_bytes(
                input_pdf_path=pdf_path,
                texts_to_highlight=texts_to_highlight,
                case_sensitive=True,
                whole_words=False,
                fuzzy_fallback=True,
                fuzzy_threshold=0.8,
                character_limit=3
            )
            
            if highlight_count > 0:
                st.session_state.highlighted_pdf_bytes = highlighted_pdf_bytes
                st.info("💡 Yellow highlights = text evidence, Red boxes = diagram evidence")
            else:
                st.warning("⚠️ No text passages could be highlighted in the PDF")
        
        return evaluation_result
        
    except Exception as e:
        st.error(f"❌ Pipeline error: {str(e)}")
        st.error("Full traceback:")
        st.code(traceback.format_exc())
        return None

test_claim = """
The workup to establish histology and stage before planning ampullary adenocarcinoma management includes pancreatic protocol CT scan of abdomen and pelvis, followed by EGD with side-viewing scope and biopsy.
"""
# test_claim =  """
# Liposomal amphotericin B (AmBisome) is an off-label alternative for cutaneous leishmaniasis, 
# typically given intravenously at 3 mg/kg daily on days 1–5 and 10 or 1–7 (total 18–21 mg/kg).
# """

# Main layout: two columns
col_pdf, col_input = st.columns([2, 3])

# Right column: Input and results (process FIRST so PDF viewer sees updated state)
with col_input:
    st.subheader("🔎 Enter your question or claim")
    
    # User input
    user_input = st.text_area(
        "Clinical question or claim:",
        value=test_claim.strip(),
        height=120,
        placeholder="Example: What is the recommended dosage regimen of liposomal amphotericin B for cutaneous leishmaniasis?",
        help="Enter a clinical question or claim to evaluate against the selected guideline"
    )
    
    # Analysis settings
    st.subheader("⚙️ Analysis Settings")
    
    col_settings1, col_settings2 = st.columns(2)
    
    with col_settings1:
        # Max evidence passages selection
        max_evidence_passages = st.number_input(
            "📋 Max Evidence Passages Send to LLM",
            min_value=1,
            max_value=20,
            value=DEFAULT_PASSAGE_N,
            step=1,
            help="Number of top-ranked evidence passages that OpenAI will receive to evaluate whether your claim is supported or not. More passages = better context but higher cost and processing time."
        )
    
    with col_settings2:
        # Service tier from session state (set in left column)
        st.write("**🔧 Service Tier:**")
        st.write(f"`{st.session_state.service_tier}`")
        st.caption("Change in PDF selection panel ←")
    
    # Run button
    run_analysis = st.button("🚀 Run Analysis", type="primary", use_container_width=True)
    
    # Process input
    if run_analysis:
        if not user_input.strip():
            st.error("⚠️ Please enter a question or claim to analyze")
        elif not st.session_state.selected_pdf_path:
            st.error("⚠️ Please select a PDF file")
        else:
            # Reset result PDF state when running new analysis
            st.session_state.result_pdfs = []
            st.session_state.current_result_pdf_index = 0
            st.session_state.showing_result_pdf = False
            st.session_state.highlighted_result_pdfs = {}
            
            # Check if ALL mode is selected
            if st.session_state.selected_pdf_path == "ALL":
                # Run analysis across all guidelines
                result = run_all_guidelines_pipeline(user_input.strip(), max_evidence_passages)
                if result:
                    st.session_state.evaluation_result = result
                    # Clear highlighted PDF bytes since we can't highlight across multiple PDFs
                    st.session_state.highlighted_pdf_bytes = None
            else:
                # Run single PDF pipeline
                result = run_pipeline(user_input.strip(), st.session_state.selected_pdf_path, max_evidence_passages)
                if result:
                    st.session_state.evaluation_result = result
    
    # Display results
    if st.session_state.evaluation_result:
        st.markdown("---")
        
        # Extract PDFs from results and set up switching
        result_pdfs = extract_pdfs_from_results(st.session_state.evaluation_result)
        if result_pdfs:
            st.session_state.result_pdfs = result_pdfs

            # Only auto-switch to result PDFs when user ran in ALL mode
            if (
                st.session_state.selected_pdf_path == "ALL"
                and (not st.session_state.showing_result_pdf
                     or st.session_state.current_result_pdf_index >= len(result_pdfs))
            ):
                st.session_state.current_result_pdf_index = 0
                st.session_state.showing_result_pdf = True

        format_evaluation_result(st.session_state.evaluation_result)


        
        # Show highlighted PDF download if available (only for single PDF mode)
        if st.session_state.highlighted_pdf_bytes and st.session_state.selected_pdf_path != "ALL":
            st.markdown("---")
            st.subheader("🖍️ Download Highlighted PDF")
            
            try:
                selected_path = st.session_state.get("selected_pdf_path", "guideline.pdf")
                base_name = os.path.basename(selected_path) if selected_path else "guideline.pdf"
                
                st.download_button(
                    label="📥 Download Highlighted PDF",
                    data=st.session_state.highlighted_pdf_bytes,
                    file_name=f"highlighted_{base_name}",
                    mime="application/pdf",
                    use_container_width=True
                )
                
                st.info("📖 Highlighted PDF is already shown in the embedded viewer on the left.")
                
            except Exception as e:
                st.error(f"Error preparing highlighted PDF download: {e}")
        
        elif st.session_state.selected_pdf_path == "ALL" and st.session_state.evaluation_result:
            st.markdown("---")
            highlighted_result_pdfs = st.session_state.get("highlighted_result_pdfs", {})
            if highlighted_result_pdfs:
                st.subheader("🖍️ Download Highlighted Evidence PDFs")
                st.info("💡 **ALL Guidelines Mode**: Highlighted versions created for each PDF with evidence. Use the PDF switching buttons above to view highlighted PDFs in the viewer.")
                
                # Create download buttons for each highlighted PDF
                cols = st.columns(min(len(highlighted_result_pdfs), 3))
                for i, (pdf_name, pdf_bytes) in enumerate(highlighted_result_pdfs.items()):
                    col_index = i % 3
                    with cols[col_index]:
                        st.download_button(
                            label=f"📥 {pdf_name[:15]}{'...' if len(pdf_name) > 15 else ''}",
                            data=pdf_bytes,
                            file_name=f"highlighted_{pdf_name}.pdf",
                            mime="application/pdf",
                            use_container_width=True,
                            key=f"download_highlighted_{pdf_name}"
                        )
                
                # If more than 3 PDFs, show remaining in additional rows
                if len(highlighted_result_pdfs) > 3:
                    remaining_items = list(highlighted_result_pdfs.items())[3:]
                    for i in range(0, len(remaining_items), 3):
                        batch = remaining_items[i:i+3]
                        cols = st.columns(len(batch))
                        for j, (pdf_name, pdf_bytes) in enumerate(batch):
                            with cols[j]:
                                st.download_button(
                                    label=f"📥 {pdf_name[:15]}{'...' if len(pdf_name) > 15 else ''}",
                                    data=pdf_bytes,
                                    file_name=f"highlighted_{pdf_name}.pdf",
                                    mime="application/pdf",
                                    use_container_width=True,
                                    key=f"download_highlighted_{pdf_name}"
                                )
            else:
                st.info("💡 **ALL Guidelines Mode**: Results span multiple PDFs. Click the PDF switching buttons above to view individual evidence documents.")

# LEFT COLUMN — PDF selection, service tier, then PDF viewer
with col_pdf:

    # PDF Selection UI first
    selected_pdf_name = st.selectbox(
        "🗂️ Select Clinical Guideline",
        options=list(PDF_OPTIONS.keys()),
        index=list(PDF_OPTIONS.keys()).index(st.session_state.get("prev_pdf_name", list(PDF_OPTIONS.keys())[0])) if st.session_state.get("prev_pdf_name") in PDF_OPTIONS else 0,
        help="Choose a clinical guideline PDF to analyze",
        key="pdf_selector"
    )

    # Update selection state (reset result/highlight when changing)
    if selected_pdf_name != st.session_state.get("prev_pdf_name"):
        st.session_state.prev_pdf_name = selected_pdf_name
        st.session_state.selected_pdf_path = PDF_OPTIONS[selected_pdf_name]
        st.session_state.highlighted_pdf_bytes = None
        st.session_state.evaluation_result = None
        st.session_state.result_pdfs = []
        st.session_state.current_result_pdf_index = 0
        st.session_state.showing_result_pdf = False
        st.session_state.highlighted_result_pdfs = {}
        st.rerun()

    # Service tier after selector
    st.session_state.service_tier = st.selectbox(
        "⚙️ Service Tier",
        options=["flex", "default"],
        index=0 if st.session_state.service_tier == "flex" else 1,
        help="Choose the service tier for analysis: 'flex' for cost-effective processing, 'default' for standard processing"
    )
    
    # PDF Viewer right after service tier selector
    # Decide which PDF bytes to display
    # Priority: highlighted (single-PDF runs) > result PDF (ALL mode) > selected/original
    highlighted_bytes = st.session_state.get("highlighted_pdf_bytes")

    # Figure out a base path now (needed for fallbacks)
    base_pdf_path = PDF_OPTIONS.get(selected_pdf_name, None)

    pdf_bytes_to_show = None
    caption = "📄 Showing original PDF"
    download_name = "guideline.pdf"

    # PRIORITY 1: Highlighted PDF ALWAYS takes priority (even in ALL mode)
    if highlighted_bytes:
        pdf_bytes_to_show = highlighted_bytes
        caption = "📄 Showing highlighted PDF"
        # Use the currently selected file name if available
        sel_path = st.session_state.get("selected_pdf_path", None)
        download_name = f"highlighted_{os.path.basename(sel_path) if sel_path and sel_path != 'ALL' else 'guideline.pdf'}"

    # PRIORITY 2: If no highlighted PDF, check for result PDF in ALL mode
    elif (
        st.session_state.get("selected_pdf_path") == "ALL"
        and st.session_state.get("evaluation_result")
        and st.session_state.get("result_pdfs")
        and st.session_state.get("showing_result_pdf", False)
        and st.session_state.get("current_result_pdf_index", 0) < len(st.session_state["result_pdfs"])
    ):
        # Show the actively chosen evidence PDF (ALL mode)
        current_result_pdf_name = st.session_state["result_pdfs"][st.session_state["current_result_pdf_index"]]
        
        # PRIORITY 2A: Check if we have a highlighted version of this PDF (ALWAYS prefer highlighted)
        if current_result_pdf_name in st.session_state.get("highlighted_result_pdfs", {}):
            pdf_bytes_to_show = st.session_state["highlighted_result_pdfs"][current_result_pdf_name]
            caption = f"📄 Showing highlighted evidence PDF: {current_result_pdf_name}"
            download_name = f"highlighted_{current_result_pdf_name}.pdf"
        
        # PRIORITY 2B: Fall back to original PDF if no highlighted version
        elif current_result_pdf_name in PDF_NAME_TO_PATH_MAPPING:
            result_path = PDF_NAME_TO_PATH_MAPPING[current_result_pdf_name]
            pdf_bytes_to_show = get_pdf_bytes(result_path)
            caption = f"📄 Showing original result PDF: {current_result_pdf_name}"
            download_name = os.path.basename(result_path)
        else:
            st.warning(f"⚠️ Could not find path for PDF: {current_result_pdf_name}")
    
    # PRIORITY 2.5: Auto-switch to first result PDF in ALL mode if results exist but not yet showing
    elif (
        st.session_state.get("selected_pdf_path") == "ALL"
        and st.session_state.get("evaluation_result")
        and not st.session_state.get("showing_result_pdf", False)
    ):
        result_pdfs = extract_pdfs_from_results(st.session_state.evaluation_result or {})
        if result_pdfs:
            # Auto-switch to first PDF
            st.session_state.result_pdfs = result_pdfs
            st.session_state.current_result_pdf_index = 0
            st.session_state.showing_result_pdf = True
            
            # Now show the first PDF (with highlighted version if available)
            current_result_pdf_name = result_pdfs[0]
            if current_result_pdf_name in st.session_state.get("highlighted_result_pdfs", {}):
                pdf_bytes_to_show = st.session_state["highlighted_result_pdfs"][current_result_pdf_name]
                caption = f"📄 Showing highlighted evidence PDF: {current_result_pdf_name}"
                download_name = f"highlighted_{current_result_pdf_name}.pdf"
            elif current_result_pdf_name in PDF_NAME_TO_PATH_MAPPING:
                result_path = PDF_NAME_TO_PATH_MAPPING[current_result_pdf_name]
                pdf_bytes_to_show = get_pdf_bytes(result_path)
                caption = f"📄 Showing original result PDF: {current_result_pdf_name}"
                download_name = os.path.basename(result_path)
            else:
                st.warning(f"⚠️ Could not find path for PDF: {current_result_pdf_name}")

    # PRIORITY 3: If not in ALL mode, show the selected PDF
    elif st.session_state.get("selected_pdf_path") != "ALL":
        # Show the currently selected PDF (single PDF mode)
        base_pdf_path = st.session_state.get("selected_pdf_path", base_pdf_path)
        if base_pdf_path and base_pdf_path != "ALL":
            pdf_bytes_to_show = get_pdf_bytes(base_pdf_path)
            caption = "📄 Showing original PDF"
            download_name = os.path.basename(base_pdf_path)

    # PRIORITY 4: If in ALL mode but no results yet, don't show any PDF (will show info instead)

    # Add PDF switching UI for ALL mode (moved from right column for better UX)
    if (st.session_state.get("selected_pdf_path") == "ALL" 
        and st.session_state.get("evaluation_result")):
        
        result_pdfs = extract_pdfs_from_results(st.session_state.evaluation_result or {})
        if len(result_pdfs) > 1:
            st.markdown("---")
            st.subheader("📁 Switch Between Evidence PDFs")
            st.write(f"Found evidence in {len(result_pdfs)} different guidelines. Click to view:")

            cols = st.columns(min(len(result_pdfs), 4))
            for i, pdf_name in enumerate(result_pdfs):
                col_index = i % 4
                with cols[col_index]:
                    is_current = (i == st.session_state.current_result_pdf_index)
                    button_type = "primary" if is_current else "secondary"
                    
                    if st.button(
                        f"📄 {pdf_name[:20]}{'...' if len(pdf_name) > 20 else ''}", 
                        key=f"pdf_switch_{i}",
                        type=button_type,
                        use_container_width=True
                    ):
                        st.session_state.current_result_pdf_index = i
                        st.session_state.showing_result_pdf = True
                        st.rerun()

            if len(result_pdfs) > 4:
                remaining_pdfs = result_pdfs[4:]
                for i, pdf_name in enumerate(remaining_pdfs, start=4):
                    row_cols = st.columns(4)
                    col_index = i % 4
                    with row_cols[col_index]:
                        is_current = (i == st.session_state.current_result_pdf_index)
                        button_type = "primary" if is_current else "secondary"
                        
                        if st.button(
                            f"📄 {pdf_name[:20]}{'...' if len(pdf_name) > 20 else ''}", 
                            key=f"pdf_switch_{i}",
                            type=button_type,
                            use_container_width=True
                        ):
                            st.session_state.current_result_pdf_index = i
                            st.session_state.showing_result_pdf = True
                            st.rerun()

            current_pdf = result_pdfs[st.session_state.current_result_pdf_index]
            st.info(f"Currently viewing: **{current_pdf}**")
            st.markdown("---")

    # Finally, RENDER the PDF viewer
    if pdf_bytes_to_show:
        render_pdf_in_slot(st.container(), pdf_bytes_to_show, download_name, caption, height=1800)
    elif st.session_state.get("selected_pdf_path") == "ALL":
        # Show ALL mode information with statistics
        st.info("🌟 **ALL GUIDELINES MODE SELECTED**")
        st.write("You've selected to search across all 86 clinical guidelines in the database.")
        st.write("When you run the analysis, the system will:")
        st.write("- 🔍 Search across all guidelines simultaneously")
        st.write("- 📊 Rank the most relevant guidelines")  
        st.write("- 📋 Extract the best evidence passages from relevant guidelines")
        st.write("- 🎯 Provide comprehensive results from multiple sources")
        
        # Show some stats about available guidelines
        st.markdown("### 📚 Available Guidelines Overview")
        
        # Count guidelines by folder dynamically
        folder_counts = {}
        for path in PDF_NAME_TO_PATH_MAPPING.values():
            folder_name = os.path.basename(os.path.dirname(path))
            folder_counts[folder_name] = folder_counts.get(folder_name, 0) + 1
        
        # Sort by count (descending) for better display
        sorted_folders = sorted(folder_counts.items(), key=lambda x: x[1], reverse=True)
        
        # Display total first
        st.metric("Total PDFs", len(PDF_NAME_TO_PATH_MAPPING))
        
        # Create columns for the top categories
        if len(sorted_folders) > 0:
            min_col_pdf = 8  
            # Show top categories in columns
            cols = st.columns(min(min_col_pdf, len(sorted_folders)))
            for i, (folder_name, count) in enumerate(sorted_folders[:min_col_pdf]):
                with cols[i]:
                    st.metric(f"{folder_name}:", count)
            
            # If there are more than 8 categories, show the rest in a compact format
            if len(sorted_folders) > min_col_pdf:
                st.write("**Other Categories:**")
                other_categories = []
                for folder_name, count in sorted_folders[min_col_pdf:]:
                    other_categories.append(f"{folder_name} ({count})")
                st.write(" • ".join(other_categories))
        
        st.write("💡 **Tip**: This mode is perfect for comprehensive clinical questions that might span multiple specialties or guidelines.")
    else:
        st.error("No PDF available to display.")


# Footer
st.markdown("---")
st.caption("🔬 Clinical Guideline Evidence Highlighter with Diagram Support - Watson Holmes Lab")