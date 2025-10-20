# Clinical Guideline Evidence Highlighter - Streamlit Demo

This Streamlit application provides an interactive interface for analyzing clinical questions and claims against medical guidelines, with automated PDF highlighting of supporting evidence.

## Features

- **PDF Selection**: Choose from three clinical guideline PDFs:
  - Leishmaniasis (IDSA)
  - HER2 Cancer (ASCO) 
  - Thyroid Carcinoma

- **Evidence Analysis**: Enter clinical questions or claims and get:
  - Assessment type (question vs claim)
  - Evidence support level (supported/partially supported/not supported)
  - Detailed reasoning
  - Supporting passage identification

- **PDF Highlighting**: Automatically generates highlighted PDF versions showing:
  - Exact text passages that support the evidence
  - Visual highlights for quick reference
  - Downloadable highlighted PDF files

## Installation & Setup

1. **Environment Setup**:
   ```bash
   # Set the repository path
   export REPO_PATH=/path/to/Watson-Holmes-Lab
   
   # Install dependencies (if not already done)
   pip install -r requirements.txt
   ```

2. **Required Environment Variables**:
   - `REPO_PATH`: Path to the Watson-Holmes-Lab repository
   - `OPENAI_API_KEY`: OpenAI API key for LLM analysis
   - `PASSWORD_APP`: Password for app access (optional)

## Running the Application

### Option 1: Using the Run Script
```bash
./run_highlight_demo.sh
```

### Option 2: Manual Command
```bash
export REPO_PATH=/path/to/Watson-Holmes-Lab
streamlit run streamlit_demo_highlight_app.py
```

The app will open in your default browser at `http://localhost:8501`

## Usage Instructions

1. **Select a PDF**: Choose one of the available clinical guideline PDFs from the dropdown menu
2. **View the PDF**: The selected PDF will render in the left column for reference
3. **Enter Your Query**: In the right column, enter a clinical question or claim in the text area
4. **Run Analysis**: Click the "Run Analysis" button to process your query
5. **Review Results**: The app will display:
   - Evidence assessment metrics
   - Detailed reasoning
   - Supporting passages with page numbers
   - Highlighted PDF download option

## Example Queries

- **Question**: "What is the recommended dosage regimen of liposomal amphotericin B for cutaneous leishmaniasis?"
- **Claim**: "Liposomal amphotericin B is an off-label alternative for cutaneous leishmaniasis, typically given at 3 mg/kg daily"
- **Question**: "What are the criteria for HER2 testing in breast cancer patients?"

## Technical Details

### Architecture
- **Frontend**: Streamlit web interface
- **Backend**: Integration with existing pipeline components:
  - `guideline_evidence_checker.py`: LLM-based evidence analysis
  - `3_highlight_pdf_text.py`: PDF text highlighting with fuzzy matching
  - `query_rerankers.py`: Document retrieval and ranking

### PDF Processing
- Uses PyMuPDF (fitz) for PDF rendering and text extraction
- Implements fuzzy text matching for robust highlighting
- Supports both exact and approximate text matching
- Handles PDF ligatures and formatting issues

### Caching
- PDF rendering is cached to improve performance
- File operations are optimized for repeated access

## File Structure

```
Watson-Holmes-Lab/
├── streamlit_demo_highlight_app.py    # Main Streamlit application
├── run_highlight_demo.sh              # Convenience run script
├── lab/
│   ├── guideline_embeddings/
│   │   ├── guideline_evidence_checker.py
│   │   ├── 3_highlight_pdf_text.py
│   │   └── ...
│   └── utils/
│       └── streamlit_utils.py
└── data/
    └── clinical_guidelines/
        ├── IDSA/Leishmaniasis.pdf
        ├── ASCO/her2.pdf
        └── Thyroid Carcinoma.pdf
```

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure `REPO_PATH` environment variable is set correctly
2. **PDF Not Found**: Verify the PDF files exist in the expected locations
3. **API Errors**: Check that `OPENAI_API_KEY` is configured
4. **Memory Issues**: Large PDFs may require more system memory

### Debug Information
- Use the "Debug Information" expander in results to see raw LLM responses
- Check console output for detailed error messages
- Verify file permissions for PDF access and temporary file creation

## Dependencies

Key Python packages required:
- `streamlit`: Web interface framework
- `PyMuPDF` (fitz): PDF processing
- `openai`: LLM API integration
- `rapidfuzz`: Fuzzy text matching
- `dotenv`: Environment variable management

See `requirements.txt` for complete dependency list.

## API Usage

The application uses OpenAI's API for evidence analysis. Costs will vary based on:
- Query complexity
- PDF content length
- Model selection (configurable in the code)

Default configuration uses cost-effective models while maintaining accuracy.