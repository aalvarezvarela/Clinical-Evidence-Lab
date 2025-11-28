#!/bin/bash

# Script to run 1_pdf_to_embeddings.py with automatic restart on failure
# Maximum 5 crashes before stopping

MAX_CRASHES=5
CRASH_COUNT=0
WAIT_TIME=10

echo "Starting PDF to embeddings processing..."
echo "Maximum crashes allowed: $MAX_CRASHES"

while [ $CRASH_COUNT -lt $MAX_CRASHES ]; do
    echo ""
    echo "========================================="
    echo "Attempt $((CRASH_COUNT + 1))"
    echo "========================================="
    
    # Activate virtual environment if it exists
    if [ -f "/home/panchojasen/Projects/Watson-Holmes-Lab/.venv/bin/activate" ]; then
        source /home/panchojasen/Projects/Watson-Holmes-Lab/.venv/bin/activate
    fi
    
    # Run the script
    python /home/panchojasen/Projects/Watson-Holmes-Lab/lab/guideline_embeddings/1_pdf_to_embeddings.py
    
    # Check exit status
    EXIT_CODE=$?
    
    if [ $EXIT_CODE -eq 0 ]; then
        echo ""
        echo "✓ Script completed successfully!"
        exit 0
    else
        CRASH_COUNT=$((CRASH_COUNT + 1))
        echo ""
        echo "✗ Script failed with exit code: $EXIT_CODE"
        
        if [ $CRASH_COUNT -lt $MAX_CRASHES ]; then
            echo "Crash count: $CRASH_COUNT / $MAX_CRASHES"
            echo "Waiting $WAIT_TIME seconds before restarting..."
            sleep $WAIT_TIME
        else
            echo "Maximum crash limit ($MAX_CRASHES) reached. Stopping."
            exit 1
        fi
    fi
done

echo ""
echo "Script stopped after $CRASH_COUNT crashes."
exit 1
