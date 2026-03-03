from abstract_vector_search.abstract_ranking_pipeline import run_from_config
from abstract_vector_search.full_pipeline.config import load_pipeline_config


def main() -> None:
    cfg = load_pipeline_config()
    result = run_from_config(cfg)
    print(f"\nPipeline completed. Ranked {len(result['ranked_alternatives'])} alternatives.")


if __name__ == "__main__":
    main()
