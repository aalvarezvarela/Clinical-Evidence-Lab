import configparser
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.ini"
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PAYLOAD_PATH = "data/output_examples/drug-alternatives-2026-02-10T15-28-28.json"
DEFAULT_ABSTRACTS_CHROMA_DIR = "db/db_test_abstracts/last_5_years_chroma"


@dataclass(frozen=True)
class PipelineConfig:
    payload_path: str
    abstracts_chroma_dir: str
    embedder_model_id: str
    reranker_model: str
    reranker_device: str
    retrieval_top_k: int
    max_total_abstracts: int
    per_query_top_n: int
    per_query_positive_score_only: bool
    patient_minimal: bool
    max_evidence_abstracts: int
    inference_model: str
    service_tier: str
    print_messages: bool
    verbose: int


def normalize_verbose(verbose: Optional[int], default: int = 1) -> int:
    if verbose is None:
        return default
    try:
        value = int(verbose)
    except (TypeError, ValueError):
        return default
    return max(0, min(2, value))


def _resolve_repo_path(value: str) -> str:
    cleaned = (value or "").strip()
    if not cleaned:
        return ""
    candidate = Path(cleaned)
    if candidate.is_absolute():
        return str(candidate)
    return str((REPO_ROOT / candidate).resolve())


def _get_nonempty(section: configparser.SectionProxy, key: str, fallback: str) -> str:
    value = section.get(key, fallback=fallback)
    cleaned = (value or "").strip()
    return cleaned if cleaned else fallback


def load_pipeline_config(config_path: Optional[str] = None) -> PipelineConfig:
    """Load pipeline defaults from INI config."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    parser = configparser.ConfigParser()
    parser.read(path)

    if "pipeline" not in parser:
        raise ValueError(f"Missing [pipeline] section in config file: {path}")

    section = parser["pipeline"]

    payload_path = _resolve_repo_path(
        _get_nonempty(section, "payload_path", DEFAULT_PAYLOAD_PATH)
    )
    abstracts_chroma_dir = _resolve_repo_path(
        _get_nonempty(section, "abstracts_chroma_dir", DEFAULT_ABSTRACTS_CHROMA_DIR)
    )

    return PipelineConfig(
        payload_path=payload_path,
        abstracts_chroma_dir=abstracts_chroma_dir,
        embedder_model_id=section.get("embedder_model_id", "Qwen/Qwen3-Embedding-0.6B"),
        reranker_model=section.get("reranker_model", "ncbi/MedCPT-Cross-Encoder"),
        reranker_device=section.get("reranker_device", "cuda"),
        retrieval_top_k=section.getint("retrieval_top_k", fallback=40),
        max_total_abstracts=section.getint("max_total_abstracts", fallback=50),
        per_query_top_n=section.getint("per_query_top_n", fallback=2),
        per_query_positive_score_only=section.getboolean("per_query_positive_score_only", fallback=True),
        patient_minimal=section.getboolean("patient_minimal", fallback=False),
        max_evidence_abstracts=section.getint("max_evidence_abstracts", fallback=60),
        inference_model=section.get("inference_model", "gpt-5.2"),
        service_tier=section.get("service_tier", "default"),
        print_messages=section.getboolean("print_messages", fallback=False),
        verbose=normalize_verbose(section.getint("verbose", fallback=1)),
    )
