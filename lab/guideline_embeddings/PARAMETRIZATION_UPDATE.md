# Query Rerankers Configuration Update

## Changes Made

### 1. Embedder Model CPU Enforcement
- **Change**: Modified `load_embedder()` function to always use CPU device
- **Reason**: Ensures consistent behavior and avoids GPU memory conflicts with rerankers
- **Code**: `SentenceTransformer(model_id, device="cpu")`

### 2. Parametrized Reranker Model Names
- **Added Configuration Variables**:
  - `QWEN_RERANKER_MODEL = "Qwen/Qwen3-Reranker-0.6B"`
  - `MEDCPT_RERANKER_MODEL = "ncbi/MedCPT-Cross-Encoder"`

### 3. Updated Functions
- **`get_cross_encoder()`**: Now uses `MEDCPT_RERANKER_MODEL` as default parameter
- **`rerank_with_model()`**: Updated to use both parametrized model names:
  - QwenReranker: `QwenReranker(device=device, model_name=QWEN_RERANKER_MODEL)`
  - MedCPT: `get_cross_encoder(MEDCPT_RERANKER_MODEL, device)`

## Benefits
1. **Easy Model Configuration**: Change model names in one place at the top of the file
2. **Consistent CPU Usage**: Embedding model always uses CPU, preventing resource conflicts
3. **Better Maintainability**: Clear separation between configuration and implementation
4. **Future-Proof**: Easy to switch between different versions of reranker models

## Usage Example
```python
# To change the QwenReranker model, simply modify:
QWEN_RERANKER_MODEL = "Qwen/Qwen3-Reranker-1.0B"  # or any other version

# To change the MedCPT Cross-Encoder model, modify:
MEDCPT_RERANKER_MODEL = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract"
```

All existing functionality remains the same - these are internal improvements that don't change the API.