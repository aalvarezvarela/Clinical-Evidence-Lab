# Clinical Guideline Evidence Checker

A module that evaluates whether evidence extracted from clinical guideline PDFs supports user-provided medical claims. The module integrates with the existing `query_rerankers.py` system and uses OpenAI's API to provide structured JSON assessments.

## Overview

This module addresses the need to automatically assess clinical claims against evidence from medical guidelines. It:

1. **Retrieves evidence** using the existing `query_rerankers.py` system
2. **Evaluates claims** using OpenAI's language models with medical expertise
3. **Returns structured JSON** indicating support level, reasoning, and highlighting evidence

## Features

- **Automated Evidence Retrieval**: Integrates seamlessly with `query_rerankers.py`
- **Structured Assessment**: Returns standardized JSON with support status and reasoning
- **Evidence Highlighting**: Identifies specific passages that justify the conclusion
- **Error Handling**: Robust error handling for API failures and invalid responses
- **Flexible Configuration**: Configurable models, parameters, and evidence limits

## Installation & Setup

### Prerequisites

1. **Python Environment**: Ensure you have the existing Watson-Holmes-Lab environment activated
2. **OpenAI API Key**: Set your OpenAI API key in environment variables:
   ```bash
   export OPENAI_API_KEY="your-api-key-here"
   ```
3. **Clinical Guidelines Database**: Ensure the Chroma database is properly configured (see `query_rerankers.py` setup)

### Dependencies

All required dependencies should already be installed in your environment:
- `openai` - For API calls
- `chromadb` - For evidence retrieval
- `sentence-transformers` - For embeddings
- `transformers` - For reranking models

## Usage

### Basic Usage

```python
from guideline_evidence_checker import evaluate_claim_with_guidelines

# Evaluate a clinical claim
result = evaluate_claim_with_guidelines(
    claim="Liposomal amphotericin B is effective for cutaneous leishmaniasis at 3 mg/kg daily",
    print_evaluation=True
)

print(f"Assessment: {result['answer']}")
print(f"Reasoning: {result['reason']}")
print(f"Evidence IDs: {result['highlighted_passages_ids']}")
```

### API Integration

```python
from guideline_evidence_checker import evaluate_claim_with_guidelines
import json

def api_endpoint(claim: str):
    """Example API endpoint using the evidence checker."""
    try:
        result = evaluate_claim_with_guidelines(
            claim=claim,
            max_evidence_passages=10,
            print_evaluation=False
        )
        
        # Return only the required API fields
        return {
            "answer": result["answer"],
            "reason": result["reason"],
            "highlighted_passages_ids": result["highlighted_passages_ids"]
        }
    except Exception as e:
        return {
            "answer": "Not Supported",
            "reason": f"Evaluation error: {str(e)}",
            "highlighted_passages_ids": []
        }
```

### Advanced Configuration

```python
# Custom query parameters for evidence retrieval
query_params = {
    "top_k": 25,
    "pdf_name_filter": "Leishmaniasis",  # Filter to specific guidelines
    "reranker_model": "ncbi/MedCPT-Cross-Encoder",
    "reranker_device": "cuda"
}

result = evaluate_claim_with_guidelines(
    claim="Your clinical claim here",
    query_params=query_params,
    max_evidence_passages=15,
    model="gpt-4o-2024-08-06",
    temperature=0.2
)
```

### Using Pre-retrieved Evidence

If you already have evidence passages from `query_rerankers.py`:

```python
from query_rerankers import rerank_guidelines

# Get evidence first
evidence_passages = rerank_guidelines(
    query="Your claim here",
    top_k=20,
    pdf_name_filter=None
)

# Then evaluate with pre-retrieved evidence
result = evaluate_claim_with_guidelines(
    claim="Your claim here",
    ranked_passages=evidence_passages,
    max_evidence_passages=10
)
```

## Output Format

The module returns a dictionary with the following structure:

```json
{
  "answer": "Supported" | "Not Supported",
  "reason": "Detailed natural language explanation justifying the decision",
  "highlighted_passages_ids": [0, 1, 5, 8],
  "raw_response": "Raw model response for debugging"
}
```

### Fields Explanation

- **`answer`**: Either "Supported" or "Not Supported" based on the evidence
- **`reason`**: Detailed explanation referencing specific evidence and clinical considerations
- **`highlighted_passages_ids`**: List of passage IDs that should be highlighted in the UI
- **`raw_response`**: Raw model response (useful for debugging, not typically needed for API)

## Functions

### Main Functions

#### `evaluate_claim_with_guidelines()`
Main function that performs the complete evaluation pipeline.

**Parameters:**
- `claim` (str): The clinical claim to evaluate
- `ranked_passages` (dict, optional): Pre-retrieved evidence passages
- `query_params` (dict, optional): Parameters for evidence retrieval
- `max_evidence_passages` (int): Maximum evidence passages to send to model (default: 10)
- `model` (str): OpenAI model to use (default: "gpt-4o-2024-08-06")
- `temperature` (float): Model temperature (default: 0.3)
- `print_evaluation` (bool): Whether to print evaluation process (default: False)

#### `print_evaluation_summary()`
Prints a formatted summary of the evaluation result.

**Parameters:**
- `evaluation_result` (dict): Result from `evaluate_claim_with_guidelines()`
- `claim` (str): Original claim that was evaluated

### Utility Functions

#### `format_evidence_passages()`
Formats evidence passages for the language model.

#### `validate_json_response()`
Validates and parses JSON responses from the model.

## Configuration

### Environment Variables

- `OPENAI_API_KEY`: Your OpenAI API key
- `REPO_PATH`: Path to the Watson-Holmes-Lab repository (auto-detected if not set)

### Model Configuration

The module supports various OpenAI models:
- `gpt-4o-2024-08-06` (default, recommended)
- `gpt-4-turbo`
- `gpt-5-preview` (if available)

### Evidence Retrieval Configuration

All parameters from `query_rerankers.py` are supported:
- `top_k`: Number of passages to retrieve
- `pdf_name_filter`: Filter to specific PDF guidelines
- `reranker_model`: Model for reranking retrieved passages
- `reranker_device`: Device for reranking ("cpu" or "cuda")

## Error Handling

The module includes comprehensive error handling:

1. **API Failures**: Returns "Not Supported" with error details
2. **Invalid JSON**: Graceful handling of malformed model responses
3. **Missing Evidence**: Handles cases where no relevant evidence is found
4. **Validation Errors**: Ensures response format compliance

## Testing

Run the demo script to test functionality:

```bash
cd /path/to/lab/guideline_embeddings
python demo_evidence_checker.py
```

This demonstrates:
- Evidence passage formatting
- JSON response validation
- Evaluation summary printing
- API integration examples

## Integration with Existing Systems

### With query_rerankers.py

The module seamlessly integrates with your existing evidence retrieval system:

```python
# The module automatically calls query_rerankers.rerank_guidelines()
# if no pre-retrieved passages are provided
```

### With get_openai_summary.py

The module follows the same patterns as `get_openai_summary.py`:
- Uses the `Prompt` class for message formatting
- Handles OpenAI API configuration consistently
- Follows similar error handling patterns

## Prompt Engineering

The system prompt is designed to:
- Position the model as a medical expert
- Emphasize evidence-based assessment
- Request structured JSON output
- Handle partial evidence scenarios
- Focus on clinical relevance and safety

## Performance Considerations

- **Model Choice**: GPT-4 variants provide better medical reasoning than GPT-3.5
- **Evidence Limit**: Default 10 passages balance thoroughness with token limits
- **Caching**: Consider caching results for repeated claims
- **Batch Processing**: For multiple claims, process sequentially to avoid rate limits

## Troubleshooting

### Common Issues

1. **"No evidence found"**: Check that the clinical guidelines database is properly configured
2. **API key errors**: Ensure `OPENAI_API_KEY` is set correctly
3. **JSON parsing errors**: The model occasionally returns malformed JSON; the module handles this gracefully
4. **CUDA errors**: Set `reranker_device="cpu"` if GPU is unavailable

### Debug Mode

Enable debug output:

```python
result = evaluate_claim_with_guidelines(
    claim="Your claim",
    print_evaluation=True  # Enables detailed logging
)
```

## License

This module is part of the Watson-Holmes-Lab project and follows the same licensing terms.