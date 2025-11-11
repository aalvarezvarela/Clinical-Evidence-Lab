import ast
import os
import sys
import time
from typing import Any, Dict, List, Optional, Union

import chromadb
import dotenv
import torch
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

dotenv.load_dotenv()

# Add the src directory to the path to import QwenReranker
REPO_PATH = os.getenv("REPO_PATH", "/home/panchojasen/Projects/Watson-Holmes-Lab")
sys.path.append(REPO_PATH)


from src.rerankers.QwenReranker import QwenReranker

SECTIONS = ("chunks", "tables", "expanded", "diagrams")


def get_reranker_type_from_model(model_name: str) -> str:
    """Determine reranker type from model name."""
    if "qwen" in model_name.lower():
        return "qwen"
    else:
        return "crossencoder"


def load_embedder(model_id: str) -> SentenceTransformer:
    """Load the embedding model on CPU."""
    return SentenceTransformer(model_id, device="cpu")


def get_client(chroma_dir: str) -> Any:
    """Connect to Chroma persistent client."""
    return chromadb.PersistentClient(path=chroma_dir, settings=Settings(allow_reset=True))


def get_collections(client: Any) -> Dict[str, Any]:
    """Retrieve or create the Chroma collections."""
    collections = {
        "chunks": client.get_or_create_collection(name="guidelines_chunks", metadata={"hnsw:space": "cosine"}),
        "tables": client.get_or_create_collection(name="guidelines_tables", metadata={"hnsw:space": "cosine"}),
        "expanded": client.get_or_create_collection(name="guidelines_expanded", metadata={"hnsw:space": "cosine"}),
    }
    
    # Try to add diagrams collection, but continue if it doesn't exist or fails
    try:
        collections["diagrams"] = client.get_or_create_collection(name="guidelines_diagrams", metadata={"hnsw:space": "cosine"})
        print("🔹 Diagrams collection loaded successfully")
    except Exception as e:
        print(f"⚠️  Warning: Could not load diagrams collection: {e}")
        collections["diagrams"] = None
    
    return collections

def embed_query(embedder: SentenceTransformer, text: str) -> List[float]:
    """Encode a text query into an embedding."""
    vec = embedder.encode([text], convert_to_numpy=True, normalize_embeddings=True)
    return vec[0].tolist()

def search_one_section(
    collection,
    query_embedding: list[float],
    k: int,
    pdf_name_filter: str | List[str] | None = None,
) -> dict:
    where = None
    if pdf_name_filter:
        if isinstance(pdf_name_filter, list):
            # Use $in operator for multiple values
            where = {"pdf_name": {"$in": pdf_name_filter}}
        else:
            # Single value
            where = {"pdf_name": pdf_name_filter}
    
    return collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        where=where,
        include=["documents", "metadatas", "distances"],  # removed "ids"
    )


def flatten_result(section_name: str, res: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flatten Chroma query result into a list of dictionaries."""
    if not res or not res.get("ids"):
        return []
    out = []
    ids = res["ids"][0]
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]
    for i in range(len(ids)):
        out.append(
            {
                "id": ids[i],
                "section": section_name,
                "document": docs[i],
                "metadata": metas[i],
                "distance": dists[i],
            }
        )
    return out


def merge_and_topk(all_hits: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
    """Merge results from all sections and take top-k by cosine distance."""
    all_hits_sorted = sorted(all_hits, key=lambda x: x["distance"])
    return all_hits_sorted[:k]

def split_into_sentences(text: str) -> List[str]:
    """Split text into sentences using period followed by space or newline as delimiter."""
    import re

    # Split on period followed by whitespace (space, newline, tab, etc.)
    sentences = re.split(r'\.\s+', text)
    # Clean up and filter out empty sentences
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences


def get_cross_encoder(model_name: Optional[str] = None, device: str = "cpu"):
    """Load Cross-Encoder model and tokenizer."""
    if model_name is None:
        model_name = "ncbi/MedCPT-Cross-Encoder"  # Default model
    print(f"🔹 Loading Cross-Encoder: {model_name} on device: {device}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, trust_remote_code=True
    ).to(device).eval()
    return tokenizer, model

def split_text_into_overlapping_chunks(
    text: str,
    tokenizer,
    max_tokens: int = 512,
    overlap_tokens: int = 64,
):
    """
    Split `text` into chunks of exactly `max_tokens` tokens.
    - Uses a sliding window with step = max_tokens - overlap_tokens.
    - Forces the final chunk to be the last `max_tokens` tokens (expanding left if needed),
      so the last chunk is always exactly `max_tokens` tokens.
    - If the text is <= max_tokens, returns [text].

    Examples:
      - 1200 tokens -> starts like [0, 448, 688] for 512/64, last chunk covers tokens [688:1200].
      - 700 tokens  -> chunks at [0:512] and [188:700] (first 512 and last 512).
    """
    if not text or not text.strip():
        return [text]

    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError("`overlap_tokens` must be in [0, max_tokens-1].")

    try:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        n = len(tokens)

        # If short enough, return as-is
        if n <= max_tokens:
            return [text]

        step = max_tokens - overlap_tokens
        starts = []

        # Sliding windows forward
        start = 0
        while start + max_tokens < n:
            starts.append(start)
            start += step

        # Force the last chunk to be the *last* max_tokens tokens
        last_start = max(0, n - max_tokens)

        # Ensure the final start index is exactly `last_start` (even if it
        # overwrites a previously added start that went too far).
        if not starts or starts[-1] != last_start:
            # If the last computed start is beyond last_start, replace it
            while starts and starts[-1] > last_start:
                starts.pop()
            if not starts or starts[-1] != last_start:
                starts.append(last_start)

        # Deduplicate/ensure strictly increasing
        dedup_starts = []
        for s in starts:
            if not dedup_starts or s > dedup_starts[-1]:
                dedup_starts.append(s)
        starts = dedup_starts

        # Build chunks (each exactly max_tokens tokens)
        chunks = []
        for s in starts:
            chunk_tokens = tokens[s:s + max_tokens]
            # Safety: ensure exactly max_tokens tokens (should be by construction)
            if len(chunk_tokens) < max_tokens:
                # pad from the left if ever needed (rare if logic above holds)
                s = max(0, s - (max_tokens - len(chunk_tokens)))
                chunk_tokens = tokens[s:s + max_tokens]

            chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
            chunks.append(chunk_text)

        return chunks

    except Exception as e:
        print(f"Warning: Error in text chunking: {e}. Using original text.")
        return [text]

def ce_rerank(query: str, passages: List[str], tokenizer, model, device: str = "cpu"):
    """Rerank passages using Cross-Encoder model with chunking for long texts."""
    max_length = getattr(tokenizer, "model_max_length", 512)
    max_length = max_length if max_length < 100_000 else 512
    
    # Check if query is too long and truncate if necessary
    query_tokens_raw = tokenizer.encode(query, add_special_tokens=False)
    if len(query_tokens_raw) > 300:
        print(f"⚠️  Warning: Query is very long ({len(query_tokens_raw)} tokens). Truncating to first 300 tokens.")
        truncated_tokens = query_tokens_raw[:300]
        query = tokenizer.decode(truncated_tokens, skip_special_tokens=True)
    
    # Calculate query tokens to reserve space for query + special tokens
    query_tokens = len(tokenizer.encode(query, add_special_tokens=True))
    # Reserve additional tokens for special tokens (CLS, SEP, etc.) - typically 2-3 tokens
    reserved_tokens = query_tokens + 3
    max_passage_tokens = max_length - reserved_tokens
    
    print(f"🔹 Query tokens: {query_tokens}, Reserved: {reserved_tokens}, Available for passages: {max_passage_tokens}")
    
    # Ensure we have at least some tokens for the passage
    if max_passage_tokens < 50:
        print(f"⚠️  Warning: Query is still very long ({query_tokens} tokens). Using minimal passage length.")
        max_passage_tokens = 50
    
    all_scores = []
    
    for passage in passages:
        # Split passage into overlapping chunks if needed
        chunks = split_text_into_overlapping_chunks(passage, tokenizer, max_tokens=max_passage_tokens)
        # Now chunks are sized to fit with the actual query
        
        if len(chunks) == 1:
            # Single chunk - process normally
            pairs = [(query, passage)]
        else:
            # Multiple chunks - create pairs for each chunk
            pairs = [(query, chunk) for chunk in chunks]
            print(f"🔹 Split passage into {len(chunks)} overlapping chunks (original length: {len(tokenizer.encode(passage))} tokens)")
        
        # Encode all pairs for this passage
        encoded = tokenizer.batch_encode_plus(
            pairs, 
            padding=True, 
            truncation=True, 
            max_length=max_length,
            return_tensors="pt"
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        
        with torch.no_grad():
            logits = model(**encoded).logits.squeeze(-1)
            if logits.dim() > 1:
                logits = logits[:, 1]  # Pick "relevant" logit for bi-class models
            
            # Convert to numpy and handle single vs multiple chunks
            chunk_scores = logits.cpu().numpy()
            if chunk_scores.ndim == 0:  # Single score
                chunk_scores = [float(chunk_scores)]
            else:
                chunk_scores = chunk_scores.tolist()
        
        # Take maximum score across all chunks for this passage
        max_score = max(chunk_scores)
        all_scores.append(max_score)
        
        if len(chunks) > 1:
            print(f"🔹 Chunk scores: {[f'{s:.4f}' for s in chunk_scores]} → Max: {max_score:.4f}")
    
    return torch.tensor(all_scores).numpy()


def rerank_with_model(query: str, results: List[Dict[str, Any]], 
                      split_sentences: bool = False, device: str = "cpu", 
                      model_type: str = "qwen", model_name: Optional[str] = None) -> List[Dict[str, Any]]:
    """Rerank results using either QwenReranker or Cross-Encoder."""
    if not results:
        return results
    
    start_time = time.time()
    documents_to_score = []
    result_mapping = []  # To map back to original results
    
    if split_sentences:
        print("🔹 Splitting chunks into sentences for reranking...")
        for i, result in enumerate(results):
            if result["metadata"].get("section") == "chunks":
                sentences = split_into_sentences(result["document"])
                for j, sentence in enumerate(sentences):
                    documents_to_score.append(sentence)
                    result_mapping.append({
                        "original_index": i,
                        "sentence_index": j,
                        "is_sentence": True,
                        "original_result": result
                    })
            else:
                # For non-chunk sections, keep as is
                documents_to_score.append(result["document"])
                result_mapping.append({
                    "original_index": i,
                    "sentence_index": None,
                    "is_sentence": False,
                    "original_result": result
                })
    else:
        # No sentence splitting
        documents_to_score = [result["document"] for result in results]
        result_mapping = [{
            "original_index": i,
            "sentence_index": None,
            "is_sentence": False,
            "original_result": result
        } for i, result in enumerate(results)]
    
    print(f"🔹 Reranking {len(documents_to_score)} documents with {model_type.upper()}...")
    
    # Choose reranking model
    if model_type.lower() == "qwen":
        # Use provided model_name or default to Qwen reranker
        qwen_model = model_name if model_name else "Qwen/Qwen3-Reranker-0.6B"
        reranker = QwenReranker(device=device, model_name=qwen_model)
        scores = reranker.score(query, documents_to_score)
    else:
        # Use provided model_name or default to MedCPT Cross-Encoder
        medcpt_model = model_name if model_name else "ncbi/MedCPT-Cross-Encoder"
        tokenizer, model = get_cross_encoder(medcpt_model, device)
        scores = ce_rerank(query, documents_to_score, tokenizer, model, device)
        # Clean up models from memory
        del tokenizer, model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    # Create new results with reranker scores
    reranked_results = []
    for i, (score, mapping) in enumerate(zip(scores, result_mapping)):
        result_copy = mapping["original_result"].copy()
        result_copy["reranker_score"] = float(score)  # Ensure it's a Python float
        result_copy["reranker_model"] = model_type
        
        if mapping["is_sentence"]:
            result_copy["document"] = documents_to_score[i]  # Use the sentence
            result_copy["sentence_index"] = mapping["sentence_index"]
            result_copy["original_document"] = mapping["original_result"]["document"]
        
        reranked_results.append(result_copy)
    
    # Sort by reranker score (descending)
    reranked_results.sort(key=lambda x: x["reranker_score"], reverse=True)
    print(f"🔹 Reranking completed in {time.time() - start_time:.2f} seconds.")
    return reranked_results

def pretty_print(results: list[dict], query: str, show_reranker_score: bool = False) -> None:
    print("\nQuery:", query)
    if not results:
        print("No results.")
        return
    print(f"Top {len(results)} results")
    if show_reranker_score:
        first_model = results[0].get("reranker_model", "Unknown") if results else "Unknown"
        print(f"Results ranked by {first_model.upper()} reranker score:")
    print("=" * 80)
    for i, r in enumerate(results, 1):
        meta = r.get("metadata", {})
        pdf_name = meta.get("pdf_name", "unknown")
        section = meta.get("section", "unknown")
        position = meta.get("position", "na")
        page_number = meta.get("page_number", None)
        distance = r.get("distance", None)
        sim = r.get("similarity", None)
        reranker_score = r.get("reranker_score", None)
        reranker_model = r.get("reranker_model", None)
        sentence_idx = r.get("sentence_index", None)
        snippet = (r["document"] or "")[:600].replace("\n", " ")
        if len(r["document"] or "") > 600:
            snippet += "..."
        info_parts = [f"pdf_name={pdf_name}", f"section={section}", f"position={position}"]
        if page_number is not None:
            info_parts.append(f"page={page_number + 1}")  # Convert from 0-based to 1-based for display
        if reranker_score is not None:
            model_suffix = f"({reranker_model})" if reranker_model else ""
            info_parts.append(f"reranker_score={reranker_score:.4f}{model_suffix}")
        if sim is not None:
            info_parts.append(f"similarity={sim:.4f}")
        elif distance is not None:
            info_parts.append(f"distance={distance:.4f}")
        if sentence_idx is not None:
            info_parts.append(f"sentence={sentence_idx}")

        print(f"{i}. {' | '.join(info_parts)}")
        print(f"    {snippet}")
        # Add this to print original_table_text if it's a table
        if section == "tables":
            original_table = meta.get("original_table_text", None)
            if original_table:
                print(f"    ORIGINAL TABLE: {original_table}")
        
        # Add diagram-specific information if it's a diagram
        if section == "diagrams":
            bbox = meta.get("bbox", None)
            area = meta.get("area", None)
            coordinates = meta.get("coordinates", None)
            if bbox:
                print(f"    DIAGRAM BBOX: {bbox}")
            if area:
                print(f"    DIAGRAM AREA: {area}")
            if coordinates:
                print(f"    DIAGRAM COORDINATES: {coordinates}")
        print("-" * 80)




def to_pos_text_category(
    data: Union[str, List[dict]],
    key_mode: str = "rank"  # "rank" -> 0..N-1 keys; "pdf_position" -> use metadata.position
) -> Dict[int, Dict[str, str]]:
    """
    Convert the retrieval output into:
      { pos: {"text": <document text>, "category": "table"|"chunk", "page_number": page_num} }

    Args:
        data: Either the Python list of hits (list[dict]) you already have,
              or a string with the printed Python repr of that list
              (we'll parse it safely with ast.literal_eval).
        key_mode:
            - "rank": keys are 0..N-1 in the current order (recommended, unique).
            - "pdf_position": keys are `metadata.position` from each item.
                              If duplicates occur, later items overwrite earlier ones.

    Returns:
        dict[int, dict]
    """
    # Allow passing the printed list as a string (that block at the end of your log)
    if isinstance(data, str):
        data = ast.literal_eval(data)
    if not isinstance(data, list):
        raise TypeError("Expected a list of dicts or a string representation of it.")

    out: Dict[int, Dict[str, str]] = {}
    for idx, item in enumerate(data):
        text = item.get("document", "")
        section = item.get("section") or item.get("metadata", {}).get("section", "")
        if section == "tables":
            category = "table"
        elif section == "diagrams":
            category = "diagram"
        else:
            category = "main text chunk"
        metadata = item.get("metadata", {})
        page_number = metadata.get("page_number", None)
        pdf_name = metadata.get("pdf_name", None)

        pos_key = int(metadata.get("position")) if key_mode == "pdf_position" else idx

        # Add original table text if table and page number
        entry = {
            "text": text, 
            "category": category, 
            "original_text": None,
            "page_number": page_number if page_number is not None else None,  # Convert to 1-based for display
            "pdf_name": pdf_name
        }
        
        if category == "main text chunk":
            entry["original_text"] = metadata.get("original_text", None)
        
        if section == "tables":
            entry["original_table_text"] = metadata.get("original_table_text")
        else:
            entry["original_table_text"] = None
            
        # Add diagram-specific metadata if available
        if section == "diagrams":
            entry["diagram_bbox"] = metadata.get("bbox", None)
            entry["diagram_area"] = metadata.get("area", None)
            entry["diagram_coordinates"] = metadata.get("coordinates", None)
        out[pos_key] = entry

    return out

def rerank_guidelines(query: str, query_embedding: List[float], client: Any, top_k: int, 
         pdf_name_filter: Optional[Union[str, List[str]]] = None,
         split_sentences: bool = False, reranker_device: str = 'cuda',
         reranker_model: str = 'ncbi/MedCPT-Cross-Encoder', print_results: bool = True,
         top_k_tables: Optional[int] = None, top_k_chunks: Optional[int] = None,
         top_k_diagrams: Optional[int] = None, min_representation: int = 2):
    
    # Set default values for top_k parameters if not provided
    if top_k_chunks is None:
        top_k_chunks = top_k
    if top_k_tables is None:
        top_k_tables = top_k
    if top_k_diagrams is None:
        top_k_diagrams = top_k
    
    print(f"🔹 Query: '{query}' ")
    
    if pdf_name_filter:
        if isinstance(pdf_name_filter, list):
            print(f"🔹 PDF Filter: {pdf_name_filter} (filtering for {len(pdf_name_filter)} PDFs)")
        else:
            print(f"🔹 PDF Filter: {pdf_name_filter}")
    
    # Determine reranker type from model name
    reranker_type = get_reranker_type_from_model(reranker_model)
    
    print(f"🔹 Using {reranker_type.upper()} reranker ({reranker_model}) on device: {reranker_device}")
    if split_sentences:
        print(f"🔹 Will split chunks into sentences for reranking")

    cols = get_collections(client)
    q_emb = query_embedding

    # For the new requirements: get top 10 chunks and top 10 tables specifically
   
    print("🔹 Getting chunks, tables, and diagrams...")
    
    # Get chunks
    chunks_res = search_one_section(cols["chunks"], q_emb, k=top_k_chunks, pdf_name_filter=pdf_name_filter)
    chunks_hits = flatten_result("chunks", chunks_res)
    
    # Get tables
    tables_res = search_one_section(cols["tables"], q_emb, k=top_k_tables, pdf_name_filter=pdf_name_filter)
    tables_hits = flatten_result("tables", tables_res)
    
    # Get diagrams with error handling
    diagrams_hits = []
    if cols["diagrams"] is not None:
        try:
            diagrams_res = search_one_section(cols["diagrams"], q_emb, k=top_k_diagrams, pdf_name_filter=pdf_name_filter)
            diagrams_hits = flatten_result("diagrams", diagrams_res)
            print(f"🔹 Successfully retrieved diagrams: {len(diagrams_hits)} found")
        except Exception as e:
            print(f"⚠️  Warning: Error querying diagrams collection: {e}")
            diagrams_hits = []
    else:
        print("⚠️  Diagrams collection not available, skipping diagram search")
    
    # Combine all hits
    all_hits = chunks_hits + tables_hits + diagrams_hits
    
    print(f"🔹 Retrieved {len(chunks_hits)} chunks, {len(tables_hits)} tables, and {len(diagrams_hits)} diagrams")
    
    # Sort all hits by distance (ascending - lower distance is better)
    all_hits_sorted = sorted(all_hits, key=lambda x: x["distance"])
    
    # Take top_k pieces for reranking based on distance
    top_k_for_reranking = all_hits_sorted[:top_k]
    
    # Check if tables and diagrams are represented in the top_k
    has_tables = any(hit["section"] == "tables" for hit in top_k_for_reranking)
    has_diagrams = any(hit["section"] == "diagrams" for hit in top_k_for_reranking)
    
    # Add minimum representation of each missing category if not represented
    additional_items = []
    if not has_tables and tables_hits:
        # Add top N tables by distance (where N = min_representation)
        tables_sorted = sorted(tables_hits, key=lambda x: x["distance"])
        tables_to_add = min(min_representation, len(tables_sorted))
        additional_items.extend(tables_sorted[:tables_to_add])
        print(f"🔹 Added top {tables_to_add} tables to ensure representation")
    
    if not has_diagrams and diagrams_hits:
        # Add top N diagrams by distance (where N = min_representation)
        diagrams_sorted = sorted(diagrams_hits, key=lambda x: x["distance"])
        diagrams_to_add = min(min_representation, len(diagrams_sorted))
        additional_items.extend(diagrams_sorted[:diagrams_to_add])
        print(f"🔹 Added top {diagrams_to_add} diagrams to ensure representation")
    
    # Combine for final reranking set
    final_reranking_set = top_k_for_reranking + additional_items
    
    print(f"🔹 Final reranking set: {len(final_reranking_set)} items (top {top_k} by distance + {len(additional_items)} additional)")
    
    # Rerank using selected model
    reranked_results = rerank_with_model(query, final_reranking_set, split_sentences, reranker_device, reranker_type, reranker_model)
    
    # Take top_k from reranked results for final output
    final_results = reranked_results[:top_k]
    
    if print_results:
        pretty_print(final_results, query, show_reranker_score=True)
    
    formatted_output = to_pos_text_category(final_results, key_mode="rank")
    
    return formatted_output


        


if __name__ == "__main__":

    
    CHROMA_DIR = f"{REPO_PATH}/data/clinical_guidelines/guideline_emb/second_try/chroma_db"
    MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"

    QUERY = """
    Liposomal amphotericin B (AmBisome) is an off-label alternative for cutaneous leishmaniasis, typically given intravenously at 3 mg/kg daily on days 1–5 and 10 or 1–7 (total 18–21 mg/kg).
    """.strip()

    # SECTION = "chunks"        # options: "chunks", "tables", "expanded", "all"
    PDF_NAME_FILTER = None    # e.g. "Leishmaniasis" or ["Leishmaniasis", "HIV"] or None
    TOP_K = 20
    TOP_K_tables = TOP_K      # Same as TOP_K by default  
    TOP_K_chunks = TOP_K
    TOP_K_diagrams = TOP_K    # Same as TOP_K by default
    MIN_REPRESENTATION = 2    # Minimum number of tables/diagrams to ensure representation
    USE_RERANKER = True       # Whether to use reranking
    SPLIT_SENTENCES = False   # Whether to split chunks into sentences for reranking
    RERANKER_DEVICE = "cuda"   # Device for all rerankers: "cpu" or "cuda"# Reranker model names (parametrized for easy configuration)
    QWEN_RERANKER_MODEL = "Qwen/Qwen3-Reranker-0.6B"  # QwenReranker model name


    RERANKER_MODEL = "ncbi/MedCPT-Cross-Encoder"
    
    query = QUERY
    top_k = TOP_K
    pdf_name_filter = PDF_NAME_FILTER  # e.g. "Leishmaniasis" or ["Leishmaniasis", "HIV"] or None
    # pdf_name_filter = None  # e.g. "Leishmaniasis" or None

    split_sentences = SPLIT_SENTENCES
    reranker_device = RERANKER_DEVICE
    reranker_model = RERANKER_MODEL  # Default to RERANKER_MODEL
    
    # Create client and embeddings for the new function signature
    client = get_client(CHROMA_DIR)
    embedder = load_embedder(MODEL_ID)
    query_embedding = embed_query(embedder, query)
    
    results = rerank_guidelines(
        query=query,
        query_embedding=query_embedding,
        client=client,
        top_k=top_k, 
        pdf_name_filter=pdf_name_filter,
        split_sentences=split_sentences, 
        reranker_device=reranker_device, 
        reranker_model=reranker_model,
        min_representation=MIN_REPRESENTATION
    )

    
