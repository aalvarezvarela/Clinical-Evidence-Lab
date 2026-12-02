# Clinical Evidence Lab

**Clinical evidence retrieval and AI-assisted evaluation of drug alternatives.**

Clinical Evidence Lab explores how to connect a drug-substitution request with relevant medical evidence. Given patient context and a set of candidate drugs, it searches clinical guidelines and PubMed abstracts, reranks the retrieved evidence, and uses a language model to produce an explained ranking of the candidates.

The repository brings together the full workflow: document processing, vector databases, retrieval and reranking, structured LLM outputs, interactive demos, and retrieval evaluation experiments.

[What is here](#what-is-here) · [How it works](#how-it-works) · [Explore the code](#explore-the-code) · [Run locally](#run-locally)

## What is here

### Two evidence pipelines

- **Clinical guidelines:** select relevant guideline PDFs, retrieve supporting passages from their text, tables, and diagram descriptions, and evaluate candidate drugs against that evidence and the patient context.
- **PubMed abstracts:** retrieve and rerank abstracts from a local vector database, then evaluate the same candidates using the selected literature. Results retain article metadata and DOI links where available.

The combined Streamlit app can run either pipeline independently or both on the same input. It presents their results separately so the supporting evidence and reasoning can be inspected for each source.

### From source documents to inspectable results

- **PDF ingestion:** Docling-based parsing, text normalization, abbreviation expansion, table processing, and conversion of guideline diagrams into searchable text.
- **Vector search:** persistent Chroma collections for guideline chunks, tables, diagrams, document representations, and article abstracts.
- **Retrieval and reranking:** query generation from the condition, patient record, and candidate drugs; document selection followed by passage retrieval; MedCPT and Qwen reranker implementations.
- **Structured explanations:** ranked alternatives with evidence-support labels, rationales, and references to the passages used. The guideline pipeline also extracts line of therapy and label status, with fields identifying inferred metadata.
- **Interactive inspection:** Streamlit apps for JSON uploads, evidence browsing, downloadable run summaries, and separate PDF-highlighting experiments.
- **Evaluation tooling:** dataset sampling, synthetic claim generation, document and passage retrieval evaluation, and notebooks comparing experiments.

## How it works

The ranking pipelines consume an existing candidate list. The input includes the original drug, target condition, patient information, and candidates already marked as accepted or flagged by an upstream process.

```mermaid
flowchart TD
    A[Request, patient context, and candidate drugs] --> B[Generate retrieval queries]
    B --> C[Clinical guideline vector database]
    B --> D[PubMed abstract vector database]
    C --> E[Select guidelines, retrieve and rerank passages]
    D --> F[Retrieve, rerank, and select abstracts]
    E --> G[LLM evaluation using guideline evidence]
    F --> H[LLM evaluation using abstract evidence]
    G --> I[Inspect separate rankings, explanations, and sources]
    H --> I
```

The two evaluators use different evidence policies. The guideline evaluator prioritizes retrieved guidelines and allows explicitly marked inference for missing metadata. The abstract evaluator is prompted to use only the supplied abstracts. These are instructions to the models, rather than guarantees of factual correctness.

## Explore the code

| Start here | What you will find |
| --- | --- |
| [Combined demo](src/clinical_guideline_vector_search/streamlit_combined_guideline_abstract_upload_app.py) | Upload a case, run either or both pipelines, inspect evidence, and download summaries. |
| [Guideline pipeline](src/clinical_guideline_vector_search/evaluate_reasoning_engine_main.py) | Query generation, guideline selection, passage reranking, and candidate evaluation. |
| [Abstract pipeline](src/abstract_vector_search/abstract_ranking_pipeline.py) | Retrieval of PubMed abstracts followed by candidate evaluation. |
| [PDF ingestion](lab/guideline_embeddings/1_pdf_to_embeddings.py) | Convert guideline PDFs into embeddings and metadata. |
| [Guideline database builder](lab/guideline_embeddings/2_build_update_chroma.py) | Store processed guideline content in Chroma. |
| [Retrieval evaluation](lab/guideline_embeddings/evaluation/) | Claim generation, evaluation scripts, and analysis notebooks. |
| [PDF highlighting demo](lab/guideline_embeddings/streamlit_demo_highlight_app.py) | Explore evidence with highlighted source passages. |

### Repository layout

```text
src/
├── clinical_guideline_vector_search/  # Guideline retrieval, evaluation, and demos
├── abstract_vector_search/            # PubMed retrieval, evaluation, and demo
├── rerankers/                         # Qwen reranker implementation
├── pdf_controller/                    # PDF processing helpers
├── med7_api/                          # Medication and dose extraction API prototype
├── pymed/                             # PubMed API client code
└── utils/                            # Shared app utilities
lab/
├── guideline_embeddings/              # Ingestion, retrieval experiments, evaluation
├── embeddings/                        # Abstract embedding experiments
├── get_abstracts/                      # Literature collection and filtering
├── pdf_parsing/                       # PDF extraction experiments
└── ...                               # Earlier vector-search and NER prototypes
db/
└── db_test_abstracts/                  # Abstract database construction script
```

`src/` contains the main ranking pipelines and application entry points. `lab/` records the experiments and supporting tools developed around them, including earlier approaches and notebooks.

## Run locally

This is a research repository with local data and model dependencies. Browsing the code requires no setup; running the demos requires populated vector databases and an OpenAI API key.

### 1. Prepare an environment

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install openai
```

The requirements files capture different experiment environments. [requirements.txt](requirements.txt) covers the core retrieval stack; [requirements_docling.txt](requirements_docling.txt) provides the PDF-processing environment; [requirements_med7.txt](requirements_med7.txt) captures the Med7 environment. Use separate environments for these workflows, since their pinned versions differ. The core requirements include CUDA packages, and both ranking configurations default to `reranker_device = cuda`; adapt the PyTorch installation and set that option to `cpu` for a CPU setup.

### 2. Configure local settings

Create a `.env` file in the repository root:

```dotenv
REPO_PATH=/absolute/path/to/your/repository
OPENAI_API_KEY=your-api-key
PASSWORD_APP=your-local-demo-password
```

`PASSWORD_APP` supplies the password used by the demo login screen. `.env` is ignored by Git.

Model choices, retrieval limits, database settings, and inference options live in:

- [Guideline configuration](src/clinical_guideline_vector_search/config.ini)
- [Abstract configuration](src/abstract_vector_search/config.ini)

### 3. Prepare the evidence databases

The document corpora, generated embeddings, and populated vector databases are not bundled with the repository. The default locations are:

| Evidence source | Default database location |
| --- | --- |
| Clinical guidelines | `data/clinical_embeddings/nov25/chroma_db/` |
| PubMed abstracts | `db/db_test_abstracts/last_5_years_chroma/` |

For guidelines, begin with the [PDF ingestion script](lab/guideline_embeddings/1_pdf_to_embeddings.py) and then the [Chroma builder](lab/guideline_embeddings/2_build_update_chroma.py). For abstracts, see the [embedding experiments](lab/embeddings/) and [database construction script](db/db_test_abstracts/creation_test_db.py), which ingests records with precomputed embeddings. Review their input/output paths and dataset settings before running them; some experiment scripts retain paths from the original development environment. The retrieval embedder must match the embeddings stored in the database.

### 4. Launch the combined demo

```bash
PYTHONPATH="$PWD:$PWD/src" python -m streamlit run \
  src/clinical_guideline_vector_search/streamlit_combined_guideline_abstract_upload_app.py
```

Sign in with `PASSWORD_APP`, upload a JSON payload, and choose **Run Both Pipelines**, **Run Clinical Only**, or **Run PubMed Only**. Each selected pipeline needs its corresponding database.

The payload structure is read by [RAGQueryBuilder](src/clinical_guideline_vector_search/query_chroma/create_queries.py):

| Field | Contents |
| --- | --- |
| `responseMetadata.params.drugName` | Original drug being substituted. |
| `responseMetadata.params.targetCondition` | List of target conditions. |
| `responseMetadata.params.patient` | Patient context such as age, conditions, medications, allergies, and lab values. |
| `candidates.accepted` | Candidate objects with `candidateName` and optional discovery metadata. |
| `candidates.flagged` | Candidate objects with `candidateName`, `failedAt` reasons, and optional discovery metadata. |

## Evaluation and project status

The [evaluation workspace](lab/guideline_embeddings/evaluation/) measures whether generated claims retrieve the expected source guideline and passages. It includes top-K hit metrics, rank-position analysis, batch experiments, and multi-claim queries with added distractor claims.

Clinical Evidence Lab is a collection of research prototypes and experiments. Its evaluations examine retrieval behavior; they do not establish clinical safety or treatment effectiveness. The rankings and model-generated explanations are intended for research and inspection, not clinical use.
