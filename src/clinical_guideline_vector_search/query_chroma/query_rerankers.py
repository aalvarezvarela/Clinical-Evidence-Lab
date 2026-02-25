import ast
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import chromadb
import dotenv
import torch
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

dotenv.load_dotenv()

from src.rerankers.QwenReranker import QwenReranker

SECTIONS = ("chunks", "tables", "expanded", "diagrams")


_REF_NUM_RE = re.compile(r"(?<![A-Za-z0-9])(\d{1,4})\.(?!\d)")


def _normalize_verbose(verbose: Optional[int], default: int = 1) -> int:
    if verbose is None:
        return default
    try:
        value = int(verbose)
    except (TypeError, ValueError):
        return default
    return max(0, min(2, value))


def _vprint(verbose: int, level: int, *args, **kwargs) -> None:
    if verbose >= level:
        print(*args, **kwargs)


def _extract_publication_year(metadata: Optional[Dict[str, Any]]) -> Optional[int]:
    """Best-effort extraction of publication year from result metadata."""
    if not isinstance(metadata, dict):
        return None

    candidate_keys = (
        "year",
        "publication_year",
        "pub_year",
        "published_year",
        "publication_date",
        "published_date",
        "date",
    )

    for key in candidate_keys:
        value = metadata.get(key)
        if value is None:
            continue

        if isinstance(value, int):
            if 1900 <= value <= 2100:
                return value
            continue

        text = str(value).strip()
        match = re.search(r"\b(19|20)\d{2}\b", text)
        if match:
            return int(match.group(0))

    return None


def _apply_recency_boost(score: float, publication_year: Optional[int], current_year: int) -> float:
    """
    Apply +20% of absolute score for papers from the last 3 years (including current year).
    """
    if publication_year is None:
        return score
    if publication_year < current_year - 2 or publication_year > current_year:
        return score
    return score + (0.20 * abs(score))

def is_bibliography_passage(passage: str) -> bool:
    """
    Returns True if the passage looks like bibliography.

    Rules:
    - If it contains a reference number like '817.' AND the phrase 'Available at:',
      return True immediately (very common in bibliographies).
    - Otherwise, return True if it contains at least one pair of consecutive
      reference numbers like '148.' and '149.'.
    """
    if not passage:
        return False

    passage = f" {passage} "  # helps boundary detection at start/end

    has_available_at = "available at:" in passage.lower()
    has_ref_number = _REF_NUM_RE.search(passage) is not None
    if has_available_at and has_ref_number:
        return True

    nums = [int(m.group(1)) for m in _REF_NUM_RE.finditer(passage)]
    if len(nums) < 2:
        return False

    nums = sorted(set(nums))
    prev = nums[0]
    for x in nums[1:]:
        if x == prev + 1 and len(passage) < 1000:
            # print(f"Identified bibliography-like passage due to consecutive reference numbers: '{prev}.' followed by '{x}.'")
            # pass
            return True
        prev = x

    return False

def check_min_character_length(text: str, lenght_thr: int = 200) -> bool:
    """Check if the text has at least min_length characters."""
    return len(text.strip()) >= lenght_thr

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


def get_collections(client: Any, verbose: int = 1) -> Dict[str, Any]:
    """Retrieve or create the Chroma collections."""
    collections = {
        "chunks": client.get_or_create_collection(name="guidelines_chunks", metadata={"hnsw:space": "cosine"}),
        "tables": client.get_or_create_collection(name="guidelines_tables", metadata={"hnsw:space": "cosine"}),
        "expanded": client.get_or_create_collection(name="guidelines_expanded", metadata={"hnsw:space": "cosine"}),
    }
    
    # Try to add diagrams collection, but continue if it doesn't exist or fails
    try:
        collections["diagrams"] = client.get_or_create_collection(name="guidelines_diagrams", metadata={"hnsw:space": "cosine"})
    except Exception as e:
        _vprint(_normalize_verbose(verbose), 1, f"⚠️  Warning: Could not load diagrams collection: {e}")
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


def get_cross_encoder(model_name: Optional[str] = None, device: str = "cpu", verbose: int = 1):
    """Load Cross-Encoder model and tokenizer."""
    if model_name is None:
        model_name = "ncbi/MedCPT-Cross-Encoder"  # Default model
    verbose = _normalize_verbose(verbose)
    _vprint(verbose, 1, f"🔹 Loading Cross-Encoder: {model_name} on device: {device}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, trust_remote_code=True
    ).to(device).eval()
    return tokenizer, model


def load_reranker_assets(
    model_type: str,
    model_name: Optional[str] = None,
    device: str = "cpu",
    verbose: int = 1,
) -> Dict[str, Any]:
    """Load reranker assets once for reuse across many reranking calls."""
    model_type_normalized = model_type.lower()

    if model_type_normalized == "qwen":
        qwen_model = model_name if model_name else "Qwen/Qwen3-Reranker-0.6B"
        return {
            "model_type": "qwen",
            "model_name": qwen_model,
            "device": device,
            "reranker": QwenReranker(device=device, model_name=qwen_model),
        }

    medcpt_model = model_name if model_name else "ncbi/MedCPT-Cross-Encoder"
    tokenizer, model = get_cross_encoder(medcpt_model, device, verbose=verbose)
    return {
        "model_type": "crossencoder",
        "model_name": medcpt_model,
        "device": device,
        "tokenizer": tokenizer,
        "model": model,
    }


def release_reranker_assets(reranker_assets: Optional[Dict[str, Any]]) -> None:
    """Best-effort release of reranker assets loaded by load_reranker_assets()."""
    if not reranker_assets:
        return

    for key in ("tokenizer", "model", "reranker"):
        if key in reranker_assets:
            del reranker_assets[key]

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def split_text_into_overlapping_chunks(
    text: str,
    tokenizer,
    max_tokens: int = 512,
    overlap_tokens: int = 64,
    verbose: int = 1,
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
    verbose = _normalize_verbose(verbose)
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
        _vprint(verbose, 1, f"Warning: Error in text chunking: {e}. Using original text.")
        return [text]

def ce_rerank(
    query: str,
    passages: List[str],
    tokenizer,
    model,
    device: str = "cpu",
    verbose: int = 1,
):
    """Rerank passages using Cross-Encoder model with chunking for long texts."""
    max_length = getattr(tokenizer, "model_max_length", 512)
    max_length = max_length if max_length < 100_000 else 512
    
    verbose = _normalize_verbose(verbose)
    # Check if query is too long and truncate if necessary
    query_tokens_raw = tokenizer.encode(query, add_special_tokens=False)
    if len(query_tokens_raw) > 300:
        _vprint(verbose, 1, f"⚠️  Warning: Query is very long ({len(query_tokens_raw)} tokens). Truncating to first 300 tokens.")
        truncated_tokens = query_tokens_raw[:300]
        query = tokenizer.decode(truncated_tokens, skip_special_tokens=True)
    
    # Calculate query tokens to reserve space for query + special tokens
    query_tokens = len(tokenizer.encode(query, add_special_tokens=True))
    # Reserve additional tokens for special tokens (CLS, SEP, etc.) - typically 2-3 tokens
    reserved_tokens = query_tokens + 3
    max_passage_tokens = max_length - reserved_tokens
    
    _vprint(verbose, 2, f"🔹 Query tokens: {query_tokens}, Reserved: {reserved_tokens}, Available for passages: {max_passage_tokens}")
    
    # Ensure we have at least some tokens for the passage
    if max_passage_tokens < 50:
        _vprint(verbose, 1, f"⚠️  Warning: Query is still very long ({query_tokens} tokens). Using minimal passage length.")
        max_passage_tokens = 50
    
    all_scores = []
    
    for passage in passages:
        # Split passage into overlapping chunks if needed
        chunks = split_text_into_overlapping_chunks(
            passage,
            tokenizer,
            max_tokens=max_passage_tokens,
            verbose=verbose,
        )
        # Now chunks are sized to fit with the actual query
        
        if len(chunks) == 1:
            # Single chunk - process normally
            pairs = [(query, passage)]
        else:
            # Multiple chunks - create pairs for each chunk
            pairs = [(query, chunk) for chunk in chunks]
        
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
        
    
    return torch.tensor(all_scores).numpy()


def rerank_with_model(
    query: str,
    results: List[Dict[str, Any]],
    device: str = "cpu",
    model_type: str = "qwen",
    model_name: Optional[str] = None,
    reranker_assets: Optional[Dict[str, Any]] = None,
    verbose: int = 1,
) -> List[Dict[str, Any]]:
    """Rerank results using either QwenReranker or Cross-Encoder."""
    if not results:
        return results
    
    documents_to_score = []
    result_mapping = []  # To map back to original results
    
    
    # No sentence splitting
    documents_to_score = [result["document"] for result in results]
    result_mapping = [{
        "original_index": i,
        "sentence_index": None,
        "is_sentence": False,
        "original_result": result
    } for i, result in enumerate(results)]
    
    verbose = _normalize_verbose(verbose)
    _vprint(verbose, 2, f"🔹 Reranking {len(documents_to_score)} documents with {model_type.upper()}...")
    
    assets_loaded_locally = False
    if reranker_assets is None:
        reranker_assets = load_reranker_assets(
            model_type=model_type,
            model_name=model_name,
            device=device,
            verbose=verbose,
        )
        assets_loaded_locally = True

    try:
        active_model_type = reranker_assets.get("model_type", model_type).lower()

        if active_model_type == "qwen":
            reranker = reranker_assets.get("reranker")
            if reranker is None:
                raise ValueError("Missing 'reranker' in reranker_assets for qwen model_type.")
            scores = reranker.score(query, documents_to_score)
        else:
            tokenizer = reranker_assets.get("tokenizer")
            model = reranker_assets.get("model")
            if tokenizer is None or model is None:
                raise ValueError("Missing tokenizer/model in reranker_assets for crossencoder model_type.")
            scores = ce_rerank(query, documents_to_score, tokenizer, model, device, verbose=verbose)
    finally:
        if assets_loaded_locally:
            release_reranker_assets(reranker_assets)
    
    # Create new results with reranker scores
    reranked_results = []
    current_year = datetime.now().year
    for i, (score, mapping) in enumerate(zip(scores, result_mapping)):
        result_copy = mapping["original_result"].copy()
        raw_score = float(score)  # Ensure it's a Python float
        publication_year = _extract_publication_year(result_copy.get("metadata"))
        boosted_score = _apply_recency_boost(raw_score, publication_year, current_year)

        result_copy["reranker_score_raw"] = raw_score
        result_copy["publication_year"] = publication_year
        result_copy["recency_boost_applied"] = boosted_score != raw_score
        result_copy["reranker_score"] = boosted_score
        result_copy["reranker_model"] = model_type
        
        if mapping["is_sentence"]:
            result_copy["document"] = documents_to_score[i]  # Use the sentence
            result_copy["sentence_index"] = mapping["sentence_index"]
            result_copy["original_document"] = mapping["original_result"]["document"]
        
        reranked_results.append(result_copy)
    
    # Sort by reranker score (descending)
    reranked_results.sort(key=lambda x: x["reranker_score"], reverse=True)
    return reranked_results

def pretty_print(results: list[dict], query: str, show_reranker_score: bool = False, verbose: int = 1) -> None:
    verbose = _normalize_verbose(verbose)
    _vprint(verbose, 1, "\nQuery:", query)
    if not results:
        _vprint(verbose, 1, "No results.")
        return
    _vprint(verbose, 1, f"Top {len(results)} results")
    if show_reranker_score:
        first_model = results[0].get("reranker_model", "Unknown") if results else "Unknown"
        _vprint(verbose, 1, f"Results ranked by {first_model.upper()} reranker score:")
    _vprint(verbose, 1, "=" * 80)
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

        _vprint(verbose, 1, f"{i}. {' | '.join(info_parts)}")
        _vprint(verbose, 1, f"    {snippet}")
        # Add this to print original_table_text if it's a table
        if section == "tables":
            original_table = meta.get("original_table_text", None)
            if original_table:
                _vprint(verbose, 2, f"    ORIGINAL TABLE: {original_table}")
        
        # Add diagram-specific information if it's a diagram
        if section == "diagrams":
            bbox = meta.get("bbox", None)
            area = meta.get("area", None)
            coordinates = meta.get("coordinates", None)
            if bbox:
                _vprint(verbose, 2, f"    DIAGRAM BBOX: {bbox}")
            if area:
                _vprint(verbose, 2, f"    DIAGRAM AREA: {area}")
            if coordinates:
                _vprint(verbose, 2, f"    DIAGRAM COORDINATES: {coordinates}")
        _vprint(verbose, 1, "-" * 80)


def format_ranked_results_with_metadata(
    data: Union[str, List[dict]],
    key_mode: str = "rank"  # "rank" -> 0..N-1 keys; "pdf_position" -> use metadata.position
) -> Dict[int, Dict[str, str]]:
    """
    Convert retrieval/reranking output into a structured format with metadata.
    
    Returns a dictionary mapping position indices to result metadata including:
    text, category, scores, page numbers, PDF names, and content-specific metadata.

    Args:
        data: Either the Python list of hits (list[dict]) you already have,
              or a string with the printed Python repr of that list
              (we'll parse it safely with ast.literal_eval).
        key_mode:
            - "rank": keys are 0..N-1 in the current order (recommended, unique).
            - "pdf_position": keys are `metadata.position` from each item.
                              If duplicates occur, later items overwrite earlier ones.

    Returns:
        dict[int, dict] with keys:
            - text: Document text
            - category: "table", "diagram", or "main text chunk"
            - reranker_score: Reranker score (if available)
            - similarity: Similarity score (1 - distance) (if available)
            - page_number: Page number in PDF
            - pdf_name: Name of source PDF
            - original_text: Original text for chunks
            - original_table_text: Original table text for tables
            - diagram_bbox/area/coordinates: Diagram-specific metadata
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

        # Build entry with all metadata
        entry = {
            "text": text, 
            "category": category, 
            "original_text": None,
            "page_number": page_number if page_number is not None else None,
            "pdf_name": pdf_name,
            "reranker_score": item.get("reranker_score", None),
            "similarity": 1.0 - item["distance"] if "distance" in item else None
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

def rerank_guidelines_chunks(
    query: str,
    query_embedding: List[float],
    client: Any,
    top_k: int,
    pdf_name_filter: Optional[Union[str, List[str]]] = None,
    split_sentences: bool = False,
    reranker_device: str = "cuda",
    reranker_model: str = "ncbi/MedCPT-Cross-Encoder",
    print_results: bool = False,
    top_k_tables: Optional[int] = None,
    top_k_chunks: Optional[int] = None,
    top_k_diagrams: Optional[int] = None,
    min_representation: int = 2,
    collections: Optional[Dict[str, Any]] = None,
    reranker_assets: Optional[Dict[str, Any]] = None,
    verbose: int = 1,
):
    # Kept for backward compatibility in callers; sentence splitting is currently disabled.
    _ = split_sentences
    verbose = _normalize_verbose(verbose)
    
    # Set default values for top_k parameters if not provided
    if top_k_chunks is None:
        top_k_chunks = top_k
    if top_k_tables is None:
        top_k_tables = top_k
    if top_k_diagrams is None:
        top_k_diagrams = top_k
    
    
    if pdf_name_filter:
        if isinstance(pdf_name_filter, list):
            _vprint(verbose, 2, f"🔹 PDF Filter: {pdf_name_filter} (filtering for {len(pdf_name_filter)} PDFs)")
        else:
            _vprint(verbose, 2, f"🔹 PDF Filter: {pdf_name_filter}")
    
    # Determine reranker type from model name
    reranker_type = get_reranker_type_from_model(reranker_model)

    cols = collections if collections is not None else get_collections(client, verbose=verbose)
    q_emb = query_embedding

    # For the new requirements: get top 10 chunks and top 10 tables specifically
   
    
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
            _vprint(verbose, 2, f"🔹 Successfully retrieved diagrams: {len(diagrams_hits)} found")
        except Exception as e:
            _vprint(verbose, 1, f"⚠️  Warning: Error querying diagrams collection: {e}")
            diagrams_hits = []
    else:
        _vprint(verbose, 1, "⚠️  Diagrams collection not available, skipping diagram search")
    
    # Combine all hits
    all_hits = chunks_hits + tables_hits + diagrams_hits
    
    # Filter bibliography-like passages
    all_hits_before_filter = len(all_hits)
    all_hits = [h for h in all_hits if not is_bibliography_passage(h.get("document", ""))]
    all_hits_after_filter = len(all_hits)
    all_hits = [h for h in all_hits if check_min_character_length(h.get("document", ""), lenght_thr = 400)]
    all_hits_after_filter = len(all_hits)
    if all_hits_before_filter > all_hits_after_filter:
        _vprint(verbose, 2, f"🔹 Filtered out {all_hits_before_filter - all_hits_after_filter} after filters.")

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
    
    if not has_diagrams and diagrams_hits:
        # Add top N diagrams by distance (where N = min_representation)
        diagrams_sorted = sorted(diagrams_hits, key=lambda x: x["distance"])
        diagrams_to_add = min(min_representation, len(diagrams_sorted))
        additional_items.extend(diagrams_sorted[:diagrams_to_add])
    
    # Combine for final reranking set
    # Deduplicate by id to avoid scoring duplicate passages.
    final_reranking_set = []
    seen_ids = set()
    for hit in top_k_for_reranking + additional_items:
        hit_id = hit.get("id")
        if hit_id in seen_ids:
            continue
        seen_ids.add(hit_id)
        final_reranking_set.append(hit)
        
    # Rerank using selected model
    reranked_results = rerank_with_model(
        query=query,
        results=final_reranking_set,
        device=reranker_device,
        model_type=reranker_type,
        model_name=reranker_model,
        reranker_assets=reranker_assets,
        verbose=verbose,
    )
    
    # Take top_k from reranked results for final output
    final_results = reranked_results[:top_k]
    
    if print_results:
        pretty_print(final_results, query, show_reranker_score=True, verbose=verbose)
    
    formatted_output = format_ranked_results_with_metadata(final_results, key_mode="rank")
    
    return formatted_output
