# Query-Aware Chunking Enhancement

## Overview

The Cross-Encoder chunking functionality has been enhanced to dynamically calculate the available space for passage tokens by accounting for the actual query length, rather than using a fixed reserved amount.

## How It Works

### Previous Implementation
```python
# Fixed reservation - not optimal
chunks = split_text_into_overlapping_chunks(passage, tokenizer, max_tokens=max_length-50)
```

### New Implementation
```python
# Dynamic query-aware reservation
query_tokens = len(tokenizer.encode(query, add_special_tokens=True))
reserved_tokens = query_tokens + 3  # +3 for additional special tokens
max_passage_tokens = max_length - reserved_tokens
chunks = split_text_into_overlapping_chunks(passage, tokenizer, max_tokens=max_passage_tokens)
```

## Benefits

### 1. **Precise Token Allocation**
- **Short queries** (e.g., "amphotericin dosage"): Leaves more space for passage content
- **Long queries** (e.g., detailed clinical scenarios): Properly reserves needed space
- **Optimal utilization**: Uses the full 512 tokens available to the model

### 2. **Dynamic Adaptation**
- Automatically adjusts to different query lengths
- No wasted tokens from over-reservation
- No truncation from under-reservation

### 3. **Transparent Operation**
- Debug output shows token allocation: `Query tokens: 15, Reserved: 18, Available for passages: 494`
- Users can see exactly how tokens are distributed

## Token Calculation Details

### Components
1. **Query Tokens**: Actual tokens in the query (with special tokens like `[CLS]`, `[SEP]`)
2. **Buffer Tokens**: Additional 3 tokens for model-specific special tokens
3. **Passage Tokens**: Remaining space available for passage content

### Formula
```
max_passage_tokens = model_max_length - (query_tokens + 3)
```

### Safety Measures
- **Minimum passage length**: Ensures at least 50 tokens for passage even with very long queries
- **Warning system**: Alerts when queries are unusually long

## Examples

### Short Query Example
```
Query: "amphotericin B dosage"
🔹 Query tokens: 6, Reserved: 9, Available for passages: 503
```

### Medium Query Example  
```
Query: "What is the recommended dosage of liposomal amphotericin B for cutaneous leishmaniasis treatment?"
🔹 Query tokens: 18, Reserved: 21, Available for passages: 491
```

### Long Query Example
```
Query: "A 45-year-old patient with cutaneous leishmaniasis and mild renal impairment requires treatment. What are the dosage recommendations and monitoring parameters for liposomal amphotericin B in this clinical scenario?"
🔹 Query tokens: 35, Reserved: 38, Available for passages: 474
```

## Implementation Impact

### Before (Fixed Reservation)
- All queries reserved 50 tokens regardless of actual length
- Short queries: Wasted ~40+ tokens
- Long queries: Potential truncation issues

### After (Dynamic Reservation)
- Each query reserves exactly what it needs + small buffer
- **Efficiency gain**: 5-10% more content can be processed for typical queries
- **Accuracy improvement**: Better context preservation in chunked documents

## Integration

This enhancement is automatically active when using:
```python
reranker_model = "medcpt"  # Cross-Encoder with chunking
```

No configuration changes needed - the system automatically:
1. Calculates query token requirements
2. Adjusts passage chunking accordingly
3. Provides transparent feedback on token allocation

The query-aware chunking ensures optimal utilization of the Cross-Encoder's 512-token limit while maintaining the quality of both query and passage representations.