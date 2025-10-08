# Query Truncation Feature

## Overview

The Cross-Encoder reranking now includes automatic query truncation to handle extremely long queries that could affect performance or exceed reasonable token limits.

## How It Works

### Automatic Truncation
- **Threshold**: Queries longer than 300 tokens are automatically truncated
- **Method**: Keeps the first 300 tokens of the query
- **Warning**: Users are notified when truncation occurs

### Implementation
```python
# Check if query is too long and truncate if necessary
query_tokens_raw = tokenizer.encode(query, add_special_tokens=False)
if len(query_tokens_raw) > 300:
    print(f"⚠️  Warning: Query is very long ({len(query_tokens_raw)} tokens). Truncating to first 300 tokens.")
    truncated_tokens = query_tokens_raw[:300]
    query = tokenizer.decode(truncated_tokens, skip_special_tokens=True)
```

## Benefits

### 1. **Performance Protection**
- Prevents extremely long queries from overwhelming the Cross-Encoder
- Maintains reasonable processing times
- Ensures adequate space for passage content

### 2. **Automatic Handling**
- No manual intervention required
- Transparent operation with clear warnings
- Preserves the most important part of the query (beginning)

### 3. **Resource Optimization**
- Guarantees sufficient tokens for passage content
- Prevents token allocation imbalances
- Maintains model effectiveness

## Example Output

### Long Query Example
```
Input: [Very long query with 450 tokens...]
⚠️  Warning: Query is very long (450 tokens). Truncating to first 300 tokens.
🔹 Query tokens: 302, Reserved: 305, Available for passages: 207
```

### Normal Query Example
```
Input: "What is the recommended dosage of amphotericin B for leishmaniasis?"
🔹 Query tokens: 15, Reserved: 18, Available for passages: 494
```

## Rationale

### Why 300 Tokens?
- **Balance**: Allows for detailed queries while preserving passage space
- **Performance**: Prevents processing bottlenecks from excessive query length
- **Effectiveness**: Most relevant information typically appears at query beginning
- **Flexibility**: Leaves ~200+ tokens for passage content even after truncation

### Why First 300 Tokens?
- **Typical Query Structure**: Most important information appears early
- **User Intent**: Primary question/context usually stated first
- **Practical Usage**: Clinical queries typically front-load key terms

## Integration

This feature is automatically active when using:
```python
RERANKER_MODEL = "medcpt"  # Cross-Encoder with query truncation
```

### Token Flow After Truncation
1. **Input Query**: Any length
2. **Truncation Check**: If >300 tokens → truncate to first 300
3. **Token Calculation**: Truncated query + special tokens
4. **Space Allocation**: Remaining tokens available for passages
5. **Processing**: Normal chunking and scoring proceed

## Use Cases

### Academic Queries
Long research questions with multiple conditions and parameters

### Clinical Scenarios
Detailed patient cases with extensive background information

### Complex Guidelines
Multi-part questions about treatment protocols and contraindications

### Literature Reviews
Comprehensive queries spanning multiple medical domains

The query truncation feature ensures consistent performance and optimal token utilization while maintaining the core intent of even the most complex queries.