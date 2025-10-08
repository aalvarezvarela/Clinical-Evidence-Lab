# Reranker Refactoring Summary

## Changes Made

### 1. ✅ Removed Global RERANKER_MODEL Variable
- **Before**: `RERANKER_MODEL = "medcpt"` global variable
- **After**: No more global variable - logic now relies on function parameters
- **Impact**: Cleaner configuration, more flexible usage

### 2. ✅ Added Parameter-Based Reranker Logic  
- **New Function**: `get_reranker_type_from_model(model_name: str) -> str`
- **Logic**: Automatically detects "qwen" vs "medcpt" from model name
- **Detection**: 
  - If model name contains "qwen" (case-insensitive) or matches `QWEN_RERANKER_MODEL` → "qwen"
  - Otherwise → "medcpt"

### 3. ✅ Device Parameter Affects All Rerankers
- **Before**: Device parameter only explicitly mentioned for QwenReranker
- **After**: Device parameter (`reranker_device`) affects both:
  - QwenReranker: `QwenReranker(device=device, model_name=...)`
  - Cross-Encoder: `get_cross_encoder(model_name, device)`
- **Comment Updated**: "Device for all rerankers: 'cpu' or 'cuda'"

### 4. ✅ Enhanced Model Parametrization
- **Updated Functions**:
  - `rerank_with_model()`: Added `model_name: Optional[str] = None` parameter
  - `rerank_guidelines()`: Changed default from `RERANKER_MODEL` to `MEDCPT_RERANKER_MODEL`
- **Logic**: Uses provided model name or falls back to appropriate default

### 5. ✅ Comprehensive Reranker Options Documentation
- **Added Comments**:
```python
# Alternative reranker options:
# QWEN_RERANKER_MODEL = "Qwen/Qwen3-Reranker-0.6B"  # Qwen LLM-based reranker
# MEDCPT_RERANKER_MODEL = "ncbi/MedCPT-Cross-Encoder"  # Original MedCPT Cross-Encoder  
# MEDCPT_RERANKER_MODEL = "WhereIsAI/pubmed-angle-large-en"  # PubMed Angle Large reranker
```

## Function Signature Changes

### Before:
```python
def rerank_with_model(query, results, split_sentences=False, device="cpu", model_type="qwen")
def rerank_guidelines(..., reranker_model: str = RERANKER_MODEL)
```

### After:
```python  
def rerank_with_model(query, results, split_sentences=False, device="cpu", model_type="qwen", model_name: Optional[str] = None)
def rerank_guidelines(..., reranker_model: str = MEDCPT_RERANKER_MODEL)
```

## Usage Examples

### Qwen Reranker:
```python
qr.rerank_guidelines(
    query="Your query",
    reranker_device="cuda", 
    reranker_model=qr.QWEN_RERANKER_MODEL
)
```

### MedCPT Reranker:
```python
qr.rerank_guidelines(
    query="Your query",
    reranker_device="cpu",
    reranker_model=qr.MEDCPT_RERANKER_MODEL  
)
```

### Custom Model:
```python
qr.rerank_guidelines(
    query="Your query",
    reranker_model="ncbi/MedCPT-Cross-Encoder"  # Auto-detects as "medcpt" type
)
```

## Benefits
1. **🔧 More Flexible**: No global state, parameter-driven configuration
2. **🎯 Type Safety**: Automatic reranker type detection prevents configuration errors
3. **⚡ Device Control**: Explicit device control for all reranker types
4. **📚 Better Documentation**: Clear options for all available rerankers
5. **🔄 Backward Compatible**: Existing functionality preserved with better defaults

## Files Modified
- ✅ `query_rerankers.py` - Main refactoring
- ✅ `test_refactored_rerankers.py` - Comprehensive test suite
- ✅ `reranker_usage_examples.py` - Usage documentation

All tests pass! 🎉