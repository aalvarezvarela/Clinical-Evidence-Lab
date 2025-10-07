# Query Rerankers - Implementation Summary

## Changes Made

The `query_rerankers.py` file has been updated with the following new functionality:

### 1. New Configuration Parameters

- `TOP_K = 10` - Changed from 5 to 10 as requested
- `USE_RERANKER = True` - Controls whether to use QwenReranker
- `SPLIT_SENTENCES = False` - Controls sentence splitting for chunks
- `RERANKER_DEVICE = "cpu"` - Device for QwenReranker ("cpu" or "cuda")

### 2. New Functions

#### `split_into_sentences(text: str) -> List[str]`
- Splits text into sentences using period (.) as delimiter
- Used when `SPLIT_SENTENCES=True` for chunk processing

#### `rerank_with_qwen(query, results, split_sentences, device) -> List[Dict]`
- Main reranking function using QwenReranker
- Handles sentence splitting for chunks when enabled
- Returns results sorted by reranker score (descending)

#### Enhanced `pretty_print()` function
- Now supports displaying reranker scores
- Shows sentence index when sentence splitting is used
- Improved formatting for multiple score types

### 3. Updated Main Function

The main function now:
1. Gets top 10 chunks and top 10 tables specifically (when `USE_RERANKER=True`)
2. Combines all retrieved results
3. Reranks using QwenReranker
4. Returns top_k results from the reranked list

### 4. New Workflow

When `USE_RERANKER=True`:
1. Retrieve top 10 chunks using embedding similarity
2. Retrieve top 10 tables using embedding similarity  
3. If `SPLIT_SENTENCES=True`: Split chunk documents into sentences
4. Use QwenReranker to score all documents/sentences
5. Sort by reranker score and return top_k results
6. Display with reranker scores and sentence indices

### 5. Backward Compatibility

The original functionality is preserved when `USE_RERANKER=False`, allowing users to switch between embedding-only and reranked results.

## Usage Examples

```python
# Default usage with reranking
python3 query_rerankers.py

# With sentence splitting enabled
# Modify SPLIT_SENTENCES = True in the file

# Without reranking (original behavior)  
# Modify USE_RERANKER = False in the file
```

## Dependencies

- QwenReranker class from `/src/rerankers/QwenReranker.py`
- All original dependencies (chromadb, sentence_transformers, etc.)
- PyTorch for QwenReranker functionality

## Testing

A test script `test_reranker_logic.py` has been created to validate the reranking logic without requiring all dependencies.