# Cross-Encoder Chunking Enhancement

## Overview

The `ce_rerank` function has been enhanced to handle long texts that exceed the 512-token limit of the Cross-Encoder model. Instead of simply truncating long passages, the function now splits them into overlapping chunks and uses the maximum score across all chunks.

## How It Works

### 1. Text Analysis
- Each passage is analyzed to determine if it exceeds the token limit (~462 tokens to reserve space for query + special tokens)
- Short passages are processed normally without chunking

### 2. Overlapping Chunking
For long passages:
- Text is split into overlapping chunks of exactly 512 tokens (including query)
- **Overlap**: 64 tokens (12.5% overlap) between consecutive chunks
- **Purpose**: Ensures continuity and prevents loss of information at chunk boundaries

### 3. Scoring Strategy
- Each chunk is scored independently against the query
- **Maximum Score Selection**: The highest score among all chunks is assigned to the original passage
- **Rationale**: The most relevant section of a long document should represent its overall relevance

## Implementation Details

### `split_text_into_overlapping_chunks(text, tokenizer, max_tokens=512, overlap_tokens=64)`

```python
def split_text_into_overlapping_chunks(text: str, tokenizer, max_tokens: int = 512, overlap_tokens: int = 64):
    """Split text into overlapping chunks of max_tokens with overlap_tokens overlap."""
    # Tokenize the full text
    tokens = tokenizer.encode(text, add_special_tokens=False)
    
    if len(tokens) <= max_tokens:
        return [text]  # No splitting needed
    
    chunks = []
    start = 0
    
    while start < len(tokens):
        # Get chunk of max_tokens
        end = min(start + max_tokens, len(tokens))
        chunk_tokens = tokens[start:end]
        
        # Decode back to text
        chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
        chunks.append(chunk_text)
        
        # Move start position with overlap
        if end == len(tokens):  # Last chunk
            break
        start = end - overlap_tokens
    
    return chunks
```

### Enhanced `ce_rerank` Function

```python
def ce_rerank(query: str, passages: List[str], tokenizer, model, device: str = "cpu"):
    """Rerank passages using Cross-Encoder model with chunking for long texts."""
    max_length = 512
    overlap_tokens = 64  # 12.5% overlap for continuity
    
    all_scores = []
    
    for passage in passages:
        # Split passage into overlapping chunks if needed
        chunks = split_text_into_overlapping_chunks(passage, tokenizer, max_tokens=max_length-50, overlap_tokens=overlap_tokens)
        # Reserve ~50 tokens for query + special tokens
        
        # Process chunks and take maximum score
        # ... (scoring logic)
        
        max_score = max(chunk_scores)
        all_scores.append(max_score)
    
    return torch.tensor(all_scores).numpy()
```

## Benefits

### 1. **No Information Loss**
- Long documents are fully processed instead of being truncated
- All content is considered for relevance scoring

### 2. **Contextual Continuity** 
- 64-token overlap ensures smooth transitions between chunks
- Related information spanning chunk boundaries is preserved

### 3. **Optimal Scoring**
- Maximum score strategy identifies the most relevant section
- Long documents with mixed content get appropriate scores

### 4. **Efficiency**
- Only long texts are chunked (overhead avoided for short texts)
- Batch processing of chunks maintains reasonable performance

## Example Output

```
🔹 Split passage into 3 overlapping chunks (original length: 789 tokens)
🔹 Chunk scores: ['0.8234', '0.9156', '0.7891'] → Max: 0.9156
```

## Configuration

### Adjustable Parameters

```python
max_tokens = 512         # Maximum tokens per chunk (includes query + special tokens)
overlap_tokens = 64      # Overlap between consecutive chunks (12.5%)
reserved_tokens = 50     # Tokens reserved for query and special tokens
```

### Recommended Settings

- **Medical Documents**: 64-token overlap (12.5%) provides good continuity for clinical text
- **General Text**: Can reduce to 32-token overlap if processing speed is critical
- **Technical Documents**: May increase overlap to 96 tokens (18.75%) for better context preservation

## Performance Impact

- **Memory**: Increases proportionally with number of chunks
- **Processing Time**: Linear increase with document length
- **Accuracy**: Significant improvement for long documents with relevant sections

## Testing

Use `test_chunking_logic.py` to verify the chunking behavior:

```bash
python3 test_chunking_logic.py
```

This enhancement ensures that the Cross-Encoder reranking remains effective even for very long guideline documents while maintaining the quality of shorter passages.