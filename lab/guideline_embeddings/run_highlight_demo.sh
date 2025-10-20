#!/bin/bash

# Clinical Guideline Evidence Highlighter - Streamlit Demo

# Set environment variables
export REPO_PATH=/home/panchojasen/Projects/Watson-Holmes-Lab

# Change to the project directory
cd /home/panchojasen/Projects/Watson-Holmes-Lab

# Run the Streamlit app
echo "🚀 Starting Clinical Guideline Evidence Highlighter..."
echo "📂 Using repository path: $REPO_PATH"
echo "🌐 The app will open in your default browser"
echo ""

streamlit run streamlit_demo_highlight_app.py --server.port 8501 --server.address localhost