# Legal Inheritance RAG Architecture

An MLflow-traced legal-inheritance RAG service that validates a hybrid retrieval pipeline and serves grounded answers through FastAPI and the Miras Gradio interface, deployed as one Docker image on Azure Container Apps.

## Architecture

```mermaid
flowchart LR
    A[Legal PDF corpus] --> B[Preprocess and validate]
    B --> C[Fixed and recursive chunks]
    C --> D[BM25 and Pinecone indexes]
    D --> E[Semantic or hybrid RAG]
    E --> F[Held-out evaluation and MLflow]
    E --> G[FastAPI /predict, /explain, /health, /metrics, /stats]
    E --> H[Miras Gradio UI at /ui]
    G --> I[Docker image on Azure Container Apps]
    H --> I
```

This is a training-exempt RAG project: the reproducible modeling stage prepares
and indexes the corpus, evaluates retrieval/generation configurations, and
tracks them in MLflow instead of fitting an unrelated supervised model.

## Project Focus

Our focus is **extensive MLflow experimentation and LLM-as-a-Judge evaluation
for a production RAG system**. This suits the project because its quality is
determined by retrieval, prompting, generation, and grounding rather than by a
single supervised training cycle. A conventional training-loss graph would not
show whether a legal answer retrieved the right evidence or remained faithful
to it.

The focus work compares eight retrieval profiles across fixed and recursive
chunking, semantic and hybrid retrieval, and top-K values of 3 and 5. It also
holds retrieval constant while comparing two prompts, two Groq-hosted
generation models, and low versus high temperature. MLflow records parameters,
latency, failures, artifacts, and nested query/retrieval/generation traces. A
managed three-question dataset and versioned LLM judges measure expected-fact
coverage, correctness, relevance, retrieval relevance, groundedness, and
retrieval sufficiency. This produced two explicit deployment choices:
`fixed-hybrid-top5` as the quality champion and `fixed-semantic-top3` as the
latency challenger.

We demonstrate the focus through the MLflow experiment comparison, dataset,
judge versions, nested traces, tracked JSON artifacts, and the champion versus
challenger latency/quality results documented below. For the final project, the
next step is to connect representative production feedback or a larger held-out
set to repeatable evaluation gates so retrieval or prompt changes can be checked
before deployment.

## Post-M1 problems and improvements

Instructor feedback identified slow inference and misleading correctness
scores after the first Milestone 1 submission. Branch `9-post-m1-fixes`
addressed both without changing the RAG architecture.

| Problem before the fix | Cause identified | Improvement | Verified result |
| --- | --- | --- | --- |
| Some requests took 20-30 seconds, and early prompt/model runs reported 52.7-106.6 second averages. | Retrieval, provider/network delays, retries, and judge work were mixed into small-sample timings. | Added stage-level timing and a controlled 24-call rerun with shared warm retrieval, rotated configuration order, judges disabled, and cooldown excluded. | All calls passed without retries. Generation medians were 0.76-1.59 seconds and total medians were 5.33-6.09 seconds, showing that the earlier extreme values were transient stalls rather than stable configuration cost. |
| The historical hybrid retrieval benchmark recorded a 26,287 ms mean. | Hybrid retrieval processed too many candidates, and cross-encoder reranking dominated the retrieval stage. | Limited processing to 10 BM25, 10 semantic, and 12 reranking candidates; logged BM25, embedding, Pinecone, fusion, reranking, and total time separately. | The quality champion measured 6,975 ms mean retrieval, 73.5% below the historical mean. Reranking remained the main cost at 76.0% of champion retrieval time. |
| Interactive use was still slow with the quality-first hybrid profile. | BM25 fusion and cross-encoder reranking improve coverage but add substantial work. | Benchmarked a semantic-only deployment challenger against the same 15 questions and five repetitions. | `fixed-semantic-top3` measured 528 ms mean and 394 ms median retrieval, 92.4% and 94.2% lower than `fixed-hybrid-top5`, with a 0.1389 reduction in fact coverage. |
| Strict correctness was usually `0.0` even when an answer supported several approved facts. | The binary judge required every expected fact, so one omission collapsed a partially correct answer to zero. | Added `fact_coverage`, which scores every expected fact independently, while retaining strict correctness as a diagnostic. | The quality champion reached 0.7222 fact coverage and could be compared meaningfully with the 0.5833 speed challenger. |
| The original evaluation used seven judge calls per row and encountered quota, timeout, malformed-JSON, and completeness problems. | Independent judge requests multiplied provider calls and failure opportunities. | Replaced the primary evaluation path with one quota-aware, schema-validated core judge request per query. | Judge calls fell from 21 to 3 for the three-record dataset, and the corrected run completed every row with no missing core feedback. |
| Every production request attempted a retired Hugging Face model before reaching Groq. | The original Hub model was unavailable, making the first provider attempt a guaranteed failure. | Removed Hugging Face generation from the runtime path and made Groq the direct provider with bounded transient-error retries. | The unnecessary failed call was removed while retrieval behavior and nested MLflow tracing remained unchanged. |

The project therefore keeps two explicit operating choices. Use
`fixed-hybrid-top5` when expected-fact coverage has priority, or
`fixed-semantic-top3` when interactive retrieval latency has priority. The
detailed artifacts, run IDs, benchmark distributions, and all eight core-v2
profiles remain in the evaluation sections below.

## Milestone 2 at a glance

- **Live service:** <https://legal-aid-rag-api.whitesand-d7432c32.swedencentral.azurecontainerapps.io>
  opens the Miras interface; the JSON API is documented at
  [`/docs`](https://legal-aid-rag-api.whitesand-d7432c32.swedencentral.azurecontainerapps.io/docs),
  and request metrics are at
  [`/metrics`](https://legal-aid-rag-api.whitesand-d7432c32.swedencentral.azurecontainerapps.io/metrics).
  The app scales to zero when idle, so the first request after a pause can
  take up to a minute.
- **Final branch:** `14-m2-submission`. Each Milestone 2 phase has its own
  cumulative branch: `10-m2-containerization`, `11-m2-ci`,
  `12-m2-render-deployment`, and `13-m2-monitoring-runbook`.
- **Revised checklist status:** the Project Focus, Milestone 2 contribution,
  AI-usage disclosure, and timed video plan are documented. The instructor's
  required `GET /stats` route is live
  ([`/stats`](https://legal-aid-rag-api.whitesand-d7432c32.swedencentral.azurecontainerapps.io/stats);
  see [Monitoring](#monitoring)); the final recorded video remains pending.

| Requirement | Implementation | Evidence |
| --- | --- | --- |
| Dockerfile | [`Dockerfile`](Dockerfile), [`.dockerignore`](.dockerignore), [`compose.yaml`](compose.yaml): CPU-only PyTorch, both models baked in, non-root user, one uvicorn worker, `/health` `HEALTHCHECK`, allow-listed build context without `.env` | Local builds, healthy containers, and predictions in `MLOPS_LOG.md` Phases 9a and 12; [`tests/test_container_config.py`](tests/test_container_config.py); CI Docker build job |
| CI: lint | Ruff job in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | Green on every Milestone 2 branch, e.g. [run 45033847322](https://github.com/karnage4/MLOps-for-Legal-Aid-RAG-pipeline/actions/runs/45033847322); [screenshot](report/m2-evidence/04-github-actions-run.png) |
| CI: tests | Pytest job running the full suite | Same runs |
| CI: Docker build on `main` | Docker build job on every push, including `main` | [Run 43652828766](https://github.com/karnage4/MLOps-for-Legal-Aid-RAG-pipeline/actions/runs/43652828766) on `main` (`MLOPS_LOG.md` Phase 10) |
| Deployment | Azure Container Apps (1 vCPU, 2 GiB, 0-1 replicas) via [`deploy/azure/deploy-containerapp.sh`](deploy/azure/deploy-containerapp.sh); image on Docker Hub tagged with its Git SHA; API keys stored as platform secrets | Live URL above; public `/health`, `/docs`, `/predict`, and interface checks in `MLOPS_LOG.md` Phases 11 and 12; [interface screenshot](report/m2-evidence/01-live-interface-answer.jpg) |
| Monitoring | [`src/monitoring.py`](src/monitoring.py): one JSON access-log line per request; `GET /metrics` with request count, successes, failures, and average latency, in total and per route; and `GET /stats` with the same fields plus question aggregates (error rate, rate per minute, status counts, latency p50/p90/p95/p99). Fail-safe and aggregates only ([Monitoring](#monitoring)) | Live counters changing after requests and Azure log-stream lines in `MLOPS_LOG.md` Phase 12; [metrics screenshot](report/m2-evidence/02-live-metrics.png); [`tests/test_monitoring.py`](tests/test_monitoring.py), [`tests/test_stats.py`](tests/test_stats.py); [`scripts/stats_demo.py`](scripts/stats_demo.py) before/after demo |
| Runbook | [`RUNBOOK.md`](RUNBOOK.md): checks, diagnosis, redeploy, key replacement, rollback to a known-good image tag or digest, shutdown and restore | Known-good release table with image digests. The first deployment and two image updates (`996bf7f`, `3062327`) ran through the same script command the rollback uses, and the keys were replaced once by hand with the steps the script now automates (`MLOPS_LOG.md` Phases 11 and 12). A rollback to an older tag has not been rehearsed on the live service. |
| README | Deployment steps, live status, and `curl` examples (sections below) | This file |
| Contribution | [`CONTRIBUTION.md`](CONTRIBUTION.md) | Milestone 2 member-to-task table with names, ERP IDs, responsibilities, and deliverables |
| Project Focus | Extensive MLflow experimentation and LLM-as-a-Judge evaluation for RAG | [`Project Focus`](#project-focus) and the experiment/evaluation sections below |
| AI usage | [`AI_USAGE.md`](AI_USAGE.md) | Development uses, human verification, credential handling, and limitations disclosed |
| Video | [`video-demo/M2_VIDEO_SCRIPT.md`](video-demo/M2_VIDEO_SCRIPT.md) | Timed 4-6 minute real-run plan prepared; `/stats` is now live, so recording can proceed |

Screenshots of the live service and CI are in
[`report/m2-evidence/`](report/m2-evidence/).

## Final milestone: shared MLflow and explainable retrieval

The final milestone connects the deployed RAG application and individual team
clients to one persistent, authenticated MLflow 3.17 server on Azure Container
Apps:

<https://legal-aid-rag-mlflow.lemonglacier-e2aab134.swedencentral.azurecontainerapps.io>

The cumulative final-milestone implementation is on branch
`16-cloud-shared-mlflow`.

The UI requires an individual team account. Credentials remain in ignored
local environment files or Azure secret references and are never committed.
The MLflow app scales to zero when idle, so its first request can take several
seconds while Azure starts a replica.

```mermaid
flowchart LR
    A[Karam client] --> D[Shared MLflow over HTTPS]
    B[Aadesh client] --> D
    C[Rayyan client] --> D
    P[Public Miras API] --> D
    D --> H[Historical legal-aid-rag experiment]
    D --> S[Current legal-aid-rag-shared experiment]
    D --> E[Datasets, judges, traces, and evaluation runs]
    E --> G[Groq through the MLflow AI Gateway]
```

### What the shared server demonstrates

| Capability | Final implementation |
| --- | --- |
| Historical preservation | The original `legal-aid-rag` experiment remains separate and retains 69 runs and 503 historical traces rather than rewriting their lineage. |
| Team attribution | Each member uses an individual MLflow account and records `team.member`, `team.erp`, and `execution.source` on new traces. |
| Nested production traces | A `legal_aid_rag_query` CHAIN contains the retrieval and generation child spans, including configuration, provider/model, and stage latency. |
| Automatic evaluation | Query relevance, retrieval groundedness, and per-document retrieval relevance run asynchronously at sample rate 1.0 on successful traces. These expectation-free judges use `gateway:/legal-aid-rag-groq-judge`. |
| Controlled evaluation | Labelled Evaluation Runs use human-approved expected facts and numeric `eval_*` metrics. Fact coverage remains controlled because arbitrary public questions have no approved ground truth. |
| Persistent operations | Azure Files stores MLflow databases and artifacts. Basic authentication, stable session/crypto secrets, exact-origin CORS, and a single scale-to-zero replica protect and preserve the service. |

The latest one-time public Miras evaluation is run
`c578038de9234bc28f9dcf9efc667e41`. It contains exactly three manually
submitted public queries and no scorer failures:

| Metric | Mean |
| --- | ---: |
| Query relevance | 0.8167 |
| Retrieval groundedness | 0.8333 |
| Retrieval relevance | 0.7167 |
| Retrieval precision | 0.6000 |
| Expected-fact coverage | 0.3889 |
| Retrieval latency | 1,285 ms |
| Generation latency | 1,117.7 ms |
| Total inference latency | 2,403.3 ms |

MLflow's automatic judges use categorical names such as
`relevance_to_query`, while the controlled run uses collision-safe float names:
`eval_query_relevance`, `eval_retrieval_groundedness`,
`eval_retrieval_relevance`, `eval_retrieval_precision`, and
`eval_fact_coverage`. This preserves the live Pass/Fail feedback and makes the
numeric Evaluation Run columns unambiguous. The formulas and acceptance rules
are documented in [`EVAL_CRITERIA.md`](EVAL_CRITERIA.md).

### Retrieval evidence endpoint

`POST /explain` runs the selected retriever without calling the generation
model. It returns the ranked top-K evidence, document names, 300-character
previews, candidate counts and limits, stage timings, and available BM25,
semantic, RRF, and reranker scores. A score is `null` when that stage did not
run, such as BM25 and reranking in semantic-only mode.

```bash
curl -X POST "http://127.0.0.1:8000/explain" \
  -H "Content-Type: application/json" \
  -d '{"query":"What share does a daughter receive?","chunking_strategy":"fixed","retrieval_mode":"hybrid","top_k":5}'
```

The endpoint deliberately uses the untraced retrieval implementation. It does
not create an answerless MLflow trace that the automatic answer judges would
incorrectly attempt to score, and it never returns a full document, prompt, or
credential.

### Shared-server verification commands

With an individual MLflow profile loaded locally:

```powershell
python -m scripts.shared_mlflow_client_smoke
python -m scripts.check_shared_mlflow_readiness
```

The first command writes and reads back an attributable test trace without
calling Pinecone or Groq. The readiness audit verifies server health, both
experiments, the held-out dataset, judge registrations, valid evaluation
metrics, and observed team identities. See
[`AZURE_SHARED_MLFLOW_TEAM_GUIDE.md`](AZURE_SHARED_MLFLOW_TEAM_GUIDE.md) for
individual account setup and [`video-demo/FINAL_SHARED_MLFLOW_DEMO.md`](video-demo/FINAL_SHARED_MLFLOW_DEMO.md)
for the live demonstration sequence.

## Quick start

```bash
git clone https://github.com/karnage4/MLOps-for-Legal-Aid-RAG-pipeline.git
cd MLOps-for-Legal-Aid-RAG-pipeline
python -m venv .venv
```

Activate the environment and install the project requirements:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

```bash
# Linux/macOS
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Fill in `PINECONE_API_KEY` and `GROQ_API_KEY` in `.env`, then
run the credential-free tests or start the recommended local interface:

```bash
pytest -q
python gradio_app.py
```

Open `http://127.0.0.1:7860`. The FastAPI service remains available with
`uvicorn src.app:app --host 127.0.0.1 --port 8000`, with interactive API docs
at `http://127.0.0.1:8000/docs`. To run both together as they are deployed,
use `uvicorn src.web:app --host 127.0.0.1 --port 8000`: `/` opens the Miras
interface at `/ui/`, and the API routes stay where they are. A live
prediction requires the prepared BM25 artifact and the existing
`legal-inheritance-rag` Pinecone index described below.

## Dataset and task

The dataset is a local legal-inheritance PDF corpus organized into five source
folders. Preprocessing accepted 46 of 50 supplied files and produced 3,593
validated recursive chunks plus 883 fixed chunks; four PDFs were skipped
because they contained fewer than 50 extractable characters. The task is to
retrieve relevant passages and generate general inheritance-law information,
then evaluate answer relevance, grounding, sufficiency, correctness, legal
quality, and latency on a shared three-question held-out dataset. Raw source
documents and generated runtime artifacts remain local and are intentionally
excluded from Git.

### Dataset access

The legal-inheritance source corpus is available to instructors, teaching
assistants, and project reviewers through the publicly viewable
[Google Drive corpus folder](https://drive.google.com/drive/folders/103phLHYLT7Pv464nQ47e-lUl_J3DKquT?usp=drive_link).
Anonymous access was verified on 2026-11-05.

Download the folder and preserve its five-subfolder organization before
running `src/preprocess.py`. The preparation pipeline validates extracted
content and may skip PDFs that do not contain enough machine-readable text;
the verified project run accepted 46 of 50 supplied files. Raw PDFs are kept
outside Git to avoid repository bloat and to keep corpus distribution separate
from source code. The files are shared for academic review and reproducibility;
their original publishers or authors retain any applicable rights.

## Project Structure

The codebase is logically split into modular stages corresponding to the data ingestion pipeline and final deployment.

- `src/preprocess.py`: Extracts and recursively chunks raw legal documents from PDF formats.
- `src/prepare_bm25.py`: Builds and validates strategy-specific BM25 artifacts from existing fixed or recursive chunks without contacting Pinecone.
- `src/embed_upsert.py`: Processes continuous text chunks into dense mathematical vectors locally using Sentence Transformers and upserts them to a remote Pinecone Serverless matrix.
- `src/retrieval.py`: Houses the mathematical logic for querying. It executes parallel sparse (BM25) and dense (Pinecone) queries, merging their outputs systematically via Reciprocal Rank Fusion (RRF). 
- `src/generation.py`: Sends retrieved context directly to the configured Groq model with bounded retries for transient provider failures.
- `src/evaluation.py`: Runs reproducible RAG experiments and measures faithfulness and relevancy with a configurable Groq judge.
- `src/genai_dataset.py`, `src/genai_judges.py`, and `src/genai_evaluation.py`: Manage the held-out MLflow dataset, versioned judges, and controlled six-judge evaluations.
- `src/genai_comparison.py`: Resumes and compares the complete eight-profile MLflow GenAI evaluation matrix.
- `src/inference_ablation.py`: Runs the controlled prompt, generation-model, and temperature comparisons.
- `src/app.py`: Serves the traced RAG pipeline through validated `/predict` and retrieval-only `/explain` endpoints, plus `/health`, `/metrics`, `/stats`, and generated `/docs`.
- `src/monitoring.py`: Records request counts, failures, and latency for `/metrics` and writes one privacy-safe JSON access-log line per request.
- `src/web.py`: The deployed entry point; mounts the Miras Gradio interface at `/ui` inside the API and redirects `/` to it.
- `Dockerfile`, `.dockerignore`, `compose.yaml`, and `requirements-api.txt`: Define the minimal, secret-safe production image (API plus interface) and its healthcheck.
- `.github/workflows/ci.yml`: Runs the Ruff, Pytest, and Docker build jobs on every push and pull request.
- `deploy/azure/`: The Azure Container Apps deployment script and its API-key reader.
- `RUNBOOK.md`: Operating guide for the live service: checks, diagnosis, redeploy, rollback, key replacement, and shutdown.
- `AI_USAGE.md`: Development-AI disclosure, verification approach, and limitations.
- `video-demo/M2_VIDEO_SCRIPT.md`: Timed 4-6 minute demonstration plan and recording checklist.
- `video-demo/M2_VIDEO_PRESENTATION.md`: Seven-slide live-demo deck source with speaker notes and backup slides.
- `MLOPS_LOG.md`, `MILESTONE2_PLAN.md`, `SHARED_MLFLOW_PLAN.md`, and
  `SHARED_MLFLOW_TEAM_GUIDE.md`: phase-by-phase verification, the Milestone 2
  plan, the shared MLflow migration plan, and the teammate onboarding/test
  procedure.
- `report/m2-evidence/`: Milestone 2 screenshots of the live service, its monitoring, and CI.
- `scripts/stats_demo.py`: Sends sample questions (one rejected) and prints `/stats` before and after, for monitoring demonstrations.
- `scripts/shared_mlflow_client_smoke.py` and
  `scripts/run_shared_mlflow_evaluation.py`: verify an attributable shared
  client trace and run one bounded shared core evaluation.
- `scripts/run_miras_capture_evaluation.py`: captures exactly three approved
  public Miras traces into one idempotent numeric Evaluation Run and repairs
  legacy metric-name collisions without repeating inference.
- `scripts/reproduce_local.py` and `scripts/check_local_container.py`: Local reproduction evidence and a container check without retrieval or generation.
- `render.yaml`: Record of the failed Render free-plan deployment attempt (not the live host).
- `output/bm25_corpus.json` and `output/bm25_corpus_fixed.json`: Versioned recursive and fixed BM25 runtime artifacts packaged in the API image; raw corpus PDFs remain outside Git.
- `gradio_app.py`: The Miras interface; runs on its own locally and is mounted at `/ui` in the deployed service, calling the same traced RAG boundary.
- `app.py`: The interactive graphical user interface built entirely natively within Streamlit.
- `artifacts/`: Stores compact, reviewable evaluation evidence while full responses and local runtime state remain ignored.
- `report/generate_m1_report.py`: Reproducibly builds the illustrated Milestone 1 report from tracked artifacts and verified screenshots.
- `output/pdf/legal_aid_rag_milestone1_report.pdf`: Final rendered Milestone 1 report with architecture, metrics, run IDs, screenshots, testing evidence, and contributions.
- `output/pdf/legal_aid_rag_post_m1_report.pdf`: Revised 18-page report with fractional fact coverage, the complete core-v2 matrix, and matching 75-request champion-challenger latency benchmarks.
- `MILESTONE1_BRIEF.md`: Concise requirement tally, champion-challenger analysis, controlled inference findings, and final configuration recommendation.
- `output/pptx/legal_aid_rag_milestone1_brief.pptx`: Editable seven-slide presentation summarizing the milestone evidence and configuration analysis.
- `output/pptx/legal_aid_rag_post_m1_brief_core_v2.pptx`: Revised seven-slide presentation with the corrected prompt/model/temperature scores, quality-faithfulness trade-off, and quality-versus-speed retrieval choice.
- `CONTRIBUTION.md`: Records student names, ERP IDs, and the Milestone 2 plus
  final shared-MLflow member-to-task allocations.

## Detailed setup and dependencies

To execute the data injection and compilation stages locally, you must provide explicit environmental variables.

1. Clone the repository and navigate into the root directory.
2. Create a `.env` file containing the following access keys:
   - `PINECONE_API_KEY=your_pinecone_key`
   - `GROQ_API_KEY=your_groq_key`

3. Install the fundamental Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

Note: The `requirements.txt` includes advanced dependencies natively required for both the Streamlit UI and local offline dense embedding (`sentence-transformers`, `pinecone[grpc]`, `rank-bm25`). 

## Execution Sequence

The pipeline must be engaged consecutively to ensure structural integrity across the Vector DB and local sparse matrices before opening the application loop.

1. **Preprocessing Phase**:
   Combines and validates raw input documents, then creates fixed and recursive chunk/BM25 artifacts. The existing `bm25_corpus.json` remains the recursive production default.
   ```bash
   python3 src/preprocess.py
   ```

   If the chunk files already exist, regenerate only the fixed BM25 artifact with:

   ```bash
   python -m src.prepare_bm25 --strategy fixed
   ```

   This produces `output/bm25_corpus_fixed.json` and verifies required fields, strategy labels, chunk-index ranges, unique IDs, non-empty text, and exact BM25 ID/text alignment. It does not access or modify Pinecone.

2. **Embedding and Upsert Phase**:
   Transforms and uploads one validated chunking strategy at a time. The
   no-argument/default profile remains recursive and writes to Pinecone's
   default namespace. Fixed chunks use their own cache and the isolated
   `fixed` namespace, so their overlapping IDs cannot replace recursive
   vectors.

   ```bash
   python -m src.embed_upsert --strategy recursive
   python -m src.embed_upsert --strategy fixed
   ```

   The fixed command reads `output/chunks_fixed.json`, caches embeddings in
   ignored `output/embeddings_fixed.json`, validates the 384-dimensional
   cosine index, requires exactly 883 vectors in `fixed`, self-queries three
   representative vectors, and confirms the recursive namespace count did
   not change. It is safe to rerun because Pinecone upserts are idempotent.

3. **Gradio application interface (recommended)**:
   Runs the Miras interface locally with fixed/recursive chunking,
   hybrid/semantic retrieval, source inspection, provider/model metadata,
   and the MLflow-traced pipeline used by the API. Selecting fixed chunking
   routes to `output/bm25_corpus_fixed.json` and Pinecone namespace `fixed`;
   recursive chunking keeps the production-default corpus and namespace. This
   replaces the deprecated Hugging Face Streamlit SDK path while keeping the
   legacy interface available.

   ```bash
   python gradio_app.py
   ```

   Open `http://127.0.0.1:7860`. The first prediction loads and caches the
   retrieval models, so it takes longer than later requests.

   Run the interface adapter tests without cloud calls:

   ```bash
   pytest tests/test_gradio_app.py -q
   ```

4. **Legacy Streamlit interface**:
   Boots the original interface locally for comparison.

   ```bash
   streamlit run app.py
   ```

5. **Prediction API**:
   Starts the FastAPI service with one cached recursive retriever. The serving
   default remains the existing recursive + hybrid + top-5 architecture.

   ```bash
   uvicorn src.app:app --host 127.0.0.1 --port 8000
   ```

   Open `http://127.0.0.1:8000/docs` for the generated interactive API
   documentation or check readiness at `http://127.0.0.1:8000/health`.

   Example prediction request:

   ```bash
   curl -X POST "http://127.0.0.1:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"query":"Who inherits without a will?","retrieval_mode":"hybrid","top_k":5,"temperature":0.2}'
   ```

   `query` is required and limited to 1,000 characters. `retrieval_mode` must
   be `semantic` or `hybrid`, `top_k` must be between 3 and 10, and
   `temperature` must be between 0 and 1. Unknown request fields are rejected.
   Responses include the answer, provider/model and retry metadata, unique
   source names, retrieved chunk count, and retrieval/generation/total latency;
   full prompts, documents, and credentials are never returned.

   To inspect retrieval without spending generation quota, call `/explain`
   with the same `query`, `retrieval_mode`, `chunking_strategy`, and `top_k`
   fields. It returns ranked evidence previews and retrieval-stage scores but
   does not generate an answer or create an automatically judged MLflow trace:

   ```bash
   curl -X POST "http://127.0.0.1:8000/explain" \
     -H "Content-Type: application/json" \
     -d '{"query":"Who inherits without a will?","retrieval_mode":"hybrid","chunking_strategy":"fixed","top_k":5}'
   ```

   Run the API tests without cloud calls:

   ```bash
   pytest tests/test_api.py -q
   ```

### Configurable retrieval profiles

`RetrievalProfile` keeps the three experiment dimensions together and validates
them before a query runs:

| Chunking strategy | BM25 artifact | Pinecone namespace |
| --- | --- | --- |
| `recursive` | `output/bm25_corpus.json` | default (`__default__`) |
| `fixed` | `output/bm25_corpus_fixed.json` | `fixed` |

Retrieval mode is either `semantic` (Pinecone dense ranking only) or `hybrid`
(BM25 + Pinecone + RRF + cross-encoder reranking), and `top_k` must be at least
one. With no arguments, the application continues to use
`recursive` + `hybrid` + top-5.

```python
from src.pipeline import run_rag_query
from src.retrieval import RetrievalProfile, build_retriever

profile = RetrievalProfile("fixed", "semantic", 3)
components = build_retriever(profile.chunking_strategy)
result = run_rag_query(
    "Who inherits property when there is no will?",
    components,
    temperature=0.2,
    profile=profile,
)
```

The profile verifies that its chunking strategy matches both the loaded BM25
artifact and Pinecone namespace. The selected strategy, mode, namespace, and
top-K are also recorded on the nested MLflow trace.

### Controlled inference ablation

The instructor-required prompt, model, and temperature comparisons use the
same managed three-query dataset and the corrected core-v2 judge lineage:
fractional fact coverage, retrieval groundedness, retrieval relevance, and
relevance to query. The
retrieval configuration is frozen to the selected `fixed-hybrid-top5` profile
so each run changes exactly one generation variable:

| Run | Prompt | Groq model | Temperature | Variable tested |
| --- | --- | --- | ---: | --- |
| `baseline-low-temp` | `strict_grounded_v1` | `qwen/qwen3.8-27b` | 0.1 | Shared control |
| `prompt-structured` | `structured_legal_v2` | `qwen/qwen3.8-27b` | 0.1 | Prompt |
| `model-b` | `strict_grounded_v1` | `openai/gpt-oss-120b` | 0.1 | Model |
| `temperature-high` | `strict_grounded_v1` | `qwen/qwen3.8-27b` | 0.7 | Temperature |

The two prompt variants change only the system instruction. Both receive the
same retrieved context and user question through the shared message template.

#### `strict_grounded_v1` - baseline system prompt

```text
You are a knowledgeable legal assistant specializing in inheritance law.
Your role is to answer questions based strictly on the provided legal context.

Rules you must follow:
- Answer ONLY from the provided context. Do not use outside knowledge.
- If the context does not contain enough information, say:
  "The provided documents do not contain sufficient information to answer this question."
- Cite the source document name when referencing specific rules or sections.
- Be precise and use correct legal terminology.
- Do not give personal legal advice - remind users to consult a qualified lawyer for their specific situation.
```

#### `structured_legal_v2` - structured system prompt

```text
You are an evidence-grounded inheritance-law research assistant.

Use only the supplied legal context. Produce a concise answer with these sections:
1. Direct answer
2. Applicable rule and conditions
3. Sources
4. Important limitation

Requirements:
- Cite the source document for every material legal rule.
- Clearly distinguish general rules from conditional or disputed rules.
- If the context is insufficient, explicitly say what cannot be established.
- Never invent statutes, cases, shares, jurisdictions, or facts.
- Give general legal information only and recommend a qualified lawyer for advice.
```

The common user-message template is:

```text
Using the legal context provided below, answer the following question.

--- LEGAL CONTEXT ---
{retrieved context}
--- END CONTEXT ---

Question: {query}

Answer:
```

Both model IDs were confirmed through the Groq models endpoint and passed a
real short inference preflight on 2026-11-05. Override them without code
changes through `INFERENCE_MODEL_A` and `INFERENCE_MODEL_B` if provider
availability changes. Run or resume the sequential comparison with:

```bash
python -m src.inference_ablation
```

Use `--config <label>` to run one configuration. Completed reports are reused
only when prompt, model, temperature, dataset digest, expectation version,
judge versions, and all three rows match. New reports are isolated under
`artifacts/inference_ablation/core_v2/`; original six-judge artifacts remain
unchanged. MLflow records requested and actual model/provider, prompt variant,
temperature, core quality assessments, provider behavior, and stage latency.

Corrected controlled results verified on 2026-11-13:

| Configuration | Fact coverage | Groundedness | Retrieval relevance | Query relevance | Avg. total latency | MLflow run |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline | 0.639 | 0.833 | 0.833 | 0.900 | 9,541 ms | `fee1a16220074550b85f87e5386fb78c` |
| Structured prompt | 0.639 | 0.867 | 0.867 | 0.933 | 58,889 ms | `be6d915b20814074b7890c207f05ae02` |
| GPT-OSS-120B | 0.639 | 0.850 | 0.833 | 0.817 | 106,638 ms | `a15ad30048484b6fb7c5250bb8e8e455` |
| High temperature | **0.833** | 0.667 | 0.850 | 0.933 | 52,733 ms | `ee28fe2d9aec4fcfbb862d3ddb24a873` |

The quality-first rule selects temperature 0.7 because it has the highest
per-fact coverage. It is not an unconditional production promotion:
groundedness falls by 0.167 versus baseline, exposing a creativity/faithfulness
trade-off. The structured prompt is the balanced faithfulness challenger,
improving groundedness, retrieval relevance, and query relevance by 0.033 each
without improving coverage. GPT-OSS-120B does not improve coverage and lowers
query relevance. Total latency is observational because Pinecone DNS/read
delays and one generation retry varied between runs; use the separate
75-request warm benchmark for retrieval-speed decisions. With three reviewed
examples, these deltas demonstrate behavior rather than generalizability.

To test whether those large ablation times were intrinsic or transient, a
controlled warm rerun was completed on 2026-11-13. It used the same three
questions, two repeats, one shared retrieval result per question/repeat,
rotated configuration order, and a 20-second unmeasured cooldown between Groq
requests. Judges were disabled so their latency could not contaminate the
measurement. All 24 generation requests succeeded with zero retries:

| Configuration | Generation median | Generation p95 | Total median | Total p95 | Retries/failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 759 ms | 2,267 ms | 5,330 ms | 7,427 ms | 0 / 0 |
| Structured prompt | 1,377 ms | 1,548 ms | 5,746 ms | 7,044 ms | 0 / 0 |
| GPT-OSS-120B | 1,590 ms | 1,844 ms | 6,091 ms | 7,350 ms | 0 / 0 |
| High temperature | 937 ms | 1,481 ms | 5,370 ms | 6,937 ms | 0 / 0 |

The shared retrieval median was 4,427 ms. The clean rerun therefore does not
reproduce the earlier 52.7-106.6 second averages: prompt/model/temperature
generation itself took about 0.76-1.59 seconds at the median. The earlier
outliers were dominated by transient Pinecone/Groq network and retry delays,
not a stable cost of the non-baseline configurations. Reproduce the check with:

```bash
python -m src.inference_latency_benchmark --repeats 2 --cooldown-seconds 20
```

The full result is stored in
`artifacts/inference_latency_benchmark_core_v2.json` and MLflow run
`0c4c66a00d1c41b2add2d4ba6791d7b9`.

### Fixed-profile retrieval smoke test

Run all four fixed retrieval combinations without calling a generation model
or evaluation judge:

```bash
python -m src.retrieval_smoke_test
```

The command builds the fixed BM25 index once, queries only Pinecone namespace
`fixed`, requires exact top-3/top-5 result counts and fixed-strategy metadata,
and reads each MLflow trace back to confirm that `hybrid_legal_retrieval` is a
child of `fixed_retrieval_smoke`. Its detailed local report is written to the
ignored file `output/fixed_retrieval_smoke.json`.

Verified on 2026-10-24:

| Profile | BM25 candidates | Semantic candidates | Returned | Latency | MLflow trace |
| --- | ---: | ---: | ---: | ---: | --- |
| Fixed semantic top-3 | 0 | 20 | 3 | 8,917.83 ms | `tr-16bab80442459f2254969c872c1a390c` |
| Fixed semantic top-5 | 0 | 20 | 5 | 590.65 ms | `tr-884b12d2036c6a7cf570125ef276dd6d` |
| Fixed hybrid top-3 | 20 | 20 | 3 | 11,540.70 ms | `tr-94b7ab775813e06c3e57a2a011297335` |
| Fixed hybrid top-5 | 20 | 20 | 5 | 10,989.34 ms | `tr-477c416ffed26dff909042d956c8735a` |

## Evaluation and Validation

`src/evaluation.py` defines the complete eight-configuration Cartesian matrix
over the same held-out query set. It aggregates faithfulness, relevancy,
success rate, and latency, logs every configuration to MLflow, and selects the
best complete run by mean faithfulness, then mean relevancy, then lower total
latency.

| Chunking | Retrieval | Top K | Pinecone namespace |
| --- | --- | ---: | --- |
| Recursive | Semantic | 3 | default (`__default__`) |
| Recursive | Semantic | 5 | default (`__default__`) |
| Recursive | Hybrid + reranking | 3 | default (`__default__`) |
| Recursive | Hybrid + reranking | 5 | default (`__default__`) |
| Fixed | Semantic | 3 | `fixed` |
| Fixed | Semantic | 5 | `fixed` |
| Fixed | Hybrid + reranking | 3 | `fixed` |
| Fixed | Hybrid + reranking | 5 | `fixed` |

The two BM25 indexes remain separate, while the Pinecone client, embedding
model, and reranker are shared in memory. The complete matrix was executed and
verified in Step 6 as described below.

Every evaluation query is executed through the same traced `run_rag_query` boundary as the application. MLflow therefore stores one `legal_aid_rag_query` parent trace containing the `hybrid_legal_retrieval` and `legal_generation` child spans, rather than separate root traces for retrieval and generation.

The Groq judge model is configured through `GROQ_JUDGE_MODEL` and defaults to `openai/gpt-oss-20b`, keeping judge quota separate from the Qwen generation model. Core evaluation uses one schema-controlled judge request per query to return relevance, groundedness, retrieval relevance, and fractional expected-fact coverage together. This reduces judge calls from seven to one per row while retaining the more capable judge; optional strict and qualitative judges remain registered for diagnostics. `EVALUATION_QUERY_LIMIT` controls the common evaluation-set size and defaults to three queries; `EVALUATION_COOLDOWN_SECONDS` defaults to five seconds between queries.

### Final eight-run comparison (verified 2026-10-24)

All eight configurations evaluated the same three held-out questions, for 24
successful queries and no failures. Direct MLflow readback confirmed that all
runs are `FINISHED`, their recorded parameters match the actual retrievers,
and every run has `success_rate=1.0` and `evaluation.status=passed`. The
reviewable result is stored in
[`artifacts/rag_evaluation_summary.json`](artifacts/rag_evaluation_summary.json).

| Configuration | Mean faithfulness | Mean relevancy | Mean total latency | Successful | MLflow run ID |
| --- | ---: | ---: | ---: | ---: | --- |
| `recursive-semantic-top3` | 0.8889 | 0.7717 | 17,208.0 ms | 3/3 | `db8bf52010044b47a262af5e8add6dda` |
| `recursive-semantic-top5` | 0.7556 | 0.4809 | 6,851.3 ms | 3/3 | `de06c99b5b9d41d89333459657065f59` |
| `recursive-hybrid-top3` | 0.9667 | **0.7860** | 11,799.0 ms | 3/3 | `07be884a244d41c99f5f8540611a07f1` |
| `recursive-hybrid-top5` | 0.7778 | 0.7723 | 9,374.7 ms | 3/3 | `6d8ff2c40dce4ba48aa2bc77f98d95b3` |
| `fixed-semantic-top3` | **1.0000** | 0.7228 | 10,589.7 ms | 3/3 | `73841e75f54b4a968339b8b63943d5d4` |
| `fixed-semantic-top5` | 0.7963 | 0.7501 | 16,014.0 ms | 3/3 | `cc8313f367b7424eba49bf45328803f9` |
| **`fixed-hybrid-top3`** | **1.0000** | 0.7700 | 17,530.0 ms | 3/3 | `ba6464e78f014a6db1d21af5c39d508f` |
| `fixed-hybrid-top5` | 0.6667 | 0.7402 | 15,932.7 ms | 3/3 | `84ec54970978451fb33ace36af25c730` |

`fixed-hybrid-top3` is selected because it ties for the highest mean
faithfulness and has higher mean relevancy than the other 1.0000-faithfulness
configuration. The deterministic rule compares mean faithfulness first, then
mean relevancy, then lower mean total latency. MLflow identifies the selected
run with `evaluation.best_run=true`.

These recorded runs predate the direct-Groq migration. Hugging Face was still
configured as primary, but its requests were unavailable, so Groq produced all
successful answers. Current runtime requests skip Hugging Face entirely.
Transient judge rate limits were handled by bounded retry logic.

### MLflow-managed GenAI evaluation dataset

The three held-out questions are also registered as the reusable,
human-reviewed
MLflow dataset `legal-aid-rag-held-out-v1`. Keeping the dataset separate from
the evaluation runner lets every RAG profile consume exactly the same inputs
with the same approved expectations and registered judge lineage.

Create or verify it with:

```bash
python -m src.genai_dataset --creator "Karam Hussain"
```

The command is idempotent: it reuses the named dataset, links it to the
`legal-aid-rag` experiment, updates its metadata, and adds only missing
questions. The verified dataset is `d-fee7335515b9445dbb7feddfd68de247`
(digest `1f570963`) with three records and creator `Karam Hussain`. An immediate
rerun added zero duplicate records. Because MLflow treats `created_by` as
creation metadata, changing it requires an explicit supported recreation:

```bash
python -m src.genai_dataset --creator "Karam Hussain" --recreate
```

Open the `legal-aid-rag` experiment in MLflow and select **GenAI → Datasets**
to inspect it. After reviewing the legal facts, attach or verify the version-1
expectations with:

```bash
python -m src.genai_expectations --reviewer "Karam Hussain"
```

The expectations use structured `expected_facts`, not one rigid model answer.
They cover intestate heirs, a daughter's conditional Islamic shares, and the
religion-dependent inheritance rule plus its legal-status caveat. The command
upserts by the unchanged input, marks `label_status=human-reviewed`, and is
idempotent. The verified first run updated three existing records; the second
updated zero and left the dataset at exactly three records.

### Registered MLflow GenAI judges

Step 2 registers seven judges under the `legal-aid-rag`
experiment without running the RAG pipeline or calling a judge model:

The formulas, numeric scoring rubrics, latency aggregation, and one-time
three-query public Miras evaluation method are documented in
[`EVAL_CRITERIA.md`](EVAL_CRITERIA.md).

The one-time capture uses
`python -m scripts.run_miras_capture_evaluation start` before the three manual
questions and `python -m scripts.run_miras_capture_evaluation finish` after
their automatic precision assessments arrive. A completed capture ID cannot
create a duplicate Evaluation Run.

| Judge | Purpose | Needs expectations? |
| --- | --- | --- |
| `relevance_to_query` | Checks whether the answer addresses the question | No |
| `retrieval_relevance` | Checks whether retrieved chunks are relevant | No |
| `retrieval_groundedness` | Checks whether the answer is supported by retrieval | No |
| `legal_answer_quality` | Checks conditionality, uncertainty, and responsible legal framing | No |
| `fact_coverage` | Scores each expected fact independently and returns the supported fraction | Yes |
| `correctness` | Strict binary check: passes only when every reviewed fact is supported | Yes |
| `retrieval_sufficiency` | Checks whether retrieval can support the reviewed facts | Yes |

Register or verify the definitions with:

```bash
python -m src.genai_judges
```

The command uses `GROQ_JUDGE_MODEL` (default `openai/gpt-oss-20b`) through
MLflow's `groq:/` provider URI. Registration is idempotent: an unchanged
definition reuses its latest version, while a changed definition creates a
new version. Registration itself makes no provider inference call. The versions
pinned by Step 3 are `relevance_to_query:v1`, `retrieval_groundedness:v2`,
`retrieval_relevance:v2`, `fact_coverage:v1`, `correctness:v1`,
`retrieval_sufficiency:v1`, and `legal_answer_quality:v2`; registration reused
the six existing definitions and added `fact_coverage` without inference.
Open **GenAI -> Judges** in the `legal-aid-rag` experiment to inspect them.
The historical/local snapshot keeps **Evaluating traces** off. On the official
shared Linux MLflow server, enable the three expectation-free RAG judges for
every successful new trace with:

```bash
python -m scripts.manage_automatic_judges status
python -m scripts.setup_automatic_judge_gateway
python -m scripts.check_shared_mlflow_readiness --require-automatic-judges
```

This makes `relevance_to_query`, `retrieval_groundedness`, and
`retrieval_relevance` automatic at a `1.0` sample rate. It uses three
asynchronous judge calls per matching trace and does not add latency to the
user-facing request. The Azure server receives its Groq key through an Azure
Container Apps secret; the key is not committed or copied into MLflow data.
The setup command stores a separate encrypted Groq connection in MLflow AI
Gateway, versions only the three online judges to use `gateway:/`, performs one
minimal preflight, and then enables them. Existing direct-Groq judge versions
and historical evaluation runs remain unchanged.

Automatic evaluation has no curated ground truth, so `fact_coverage`, strict
`correctness`, and `retrieval_sufficiency` are not enabled on arbitrary live
queries. They continue to run in the controlled managed-dataset evaluation,
where approved expectations exist. Use
`python -m scripts.manage_automatic_judges disable` to stop the three online
judges if quota must be conserved.

`fact_coverage` prevents one omitted fact from collapsing an otherwise useful
answer to zero. It reports `supported facts / total facts` as a 0–1 score and
lists every fact as supported or unsupported in its rationale. The original
`correctness` judge remains available as the stricter all-facts comparison.

### Retrieval latency instrumentation and benchmark

Hybrid retrieval uses configurable candidate limits of 10 BM25 results, 10
semantic results, and at most 12 RRF candidates for cross-encoder reranking.
The limits can be changed with `BM25_CANDIDATE_K`, `SEMANTIC_CANDIDATE_K`, and
`RERANK_CANDIDATE_K` without changing the retrieval architecture. Every MLflow
retrieval span records BM25, embedding, Pinecone, fusion, reranking, and total
retrieval latency separately.

```bash
python -m src.latency_benchmark --strategy fixed --mode hybrid --top-k 5 --repeats 5
python -m src.latency_benchmark --strategy fixed --mode semantic --top-k 3 --repeats 5
```

The final validation used the same 15-question benchmark set for five repeats,
giving 75 warm requests per profile. It deliberately excludes generation and
judges, so it consumes no Groq quota and isolates retrieval performance.

| Profile | Samples | Mean | Median | P95 | Min | Max | MLflow run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Quality champion: `fixed-hybrid-top5` | 75 | 6,975 ms | 6,754 ms | 12,211 ms | 2,941 ms | 18,672 ms | `ae428d443faa4487a2c01659b2923281` |
| Speed challenger: `fixed-semantic-top3` | 75 | **528 ms** | **394 ms** | **1,341 ms** | **298 ms** | **1,913 ms** | `c672c620f2b242a9a7a3baf6d4614b1a` |

The semantic challenger reduced median retrieval latency by **94.2%** and mean
latency by **92.4%** relative to the hybrid champion. For the champion,
cross-encoder reranking remained the main cost at 5,304 ms mean, or 76.0% of
mean retrieval time. The champion is still 73.5% faster than the original
tracked 26,287 ms retrieval mean, although the wider validation sample exposes
more Pinecone and reranker variance than the earlier 45-request benchmark.
Quality remains evaluated separately through the controlled core-v2 runs below.

The first improved managed run, `518b7c4824cb4a74bc9dcbd676058b3a`,
measured **7,434 ms mean end-to-end inference**: 6,099 ms retrieval and 1,335
ms direct Groq generation. Per-fact coverage succeeded on all three rows at
0.75, 0.75, and 0.333 (mean 0.611), whereas strict all-facts correctness was
0.333. The run remains marked `partial` because the separate legacy
retrieval-sufficiency judge produced malformed JSON on two rows; those errors
do not invalidate the latency or fact-coverage measurements.

The corrected core evaluation run `96c173dc72b8408c8541e49ddff7ae7f`
completed all three rows with no missing feedback. It uses one quota-aware,
schema-validated GPT-OSS judge request per query to emit four MLflow feedback
records, reducing judge calls from 21 to 3. The run completed its evaluation
phase in **1:23** and recorded fact coverage **0.7222**, query relevance
**0.8333**, retrieval relevance **0.8333**, and groundedness **0.6000**. Mean
RAG inference was **7,509 ms** (6,098 ms retrieval + 1,411 ms generation).
Strict all-or-nothing correctness remains an optional diagnostic; fractional
fact coverage is the primary correctness signal for profile selection.

New comparison runs write to `*_core_v2.json` artifacts and
`genai_evaluation_comparison_core_v2.json`, so the original six-judge milestone
artifacts are never overwritten.

### Complete core-v2 profile comparison

All eight fixed/recursive, semantic/hybrid, and top-3/top-5 profiles completed
against the same three-record dataset and four pinned core feedback versions.
The ranking prioritizes fact coverage, groundedness, retrieval relevance, and
query relevance, using lower latency only after quality ties.

| Rank | Configuration | Fact coverage | Groundedness | Retrieval relevance | Query relevance | Mean RAG latency |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | **fixed-hybrid-top5** | **0.7222** | 0.6000 | 0.8333 | 0.8333 | 7,509 ms |
| 2 | fixed-semantic-top3 | 0.5833 | **0.8833** | **0.8667** | 0.6667 | 2,492 ms |
| 3 | fixed-hybrid-top3 | 0.5278 | 0.7833 | 0.7667 | **0.8833** | 8,512 ms |
| 4 | fixed-semantic-top5 | 0.4722 | 0.5000 | 0.6667 | 0.7500 | 2,618 ms |
| 5 | recursive-hybrid-top3 | 0.3056 | 0.8333 | 0.7000 | 0.6000 | 2,931 ms |
| 6 | recursive-hybrid-top5 | 0.3056 | 0.4667 | 0.7333 | 0.7500 | 3,627 ms |
| 7 | recursive-semantic-top5 | 0.1667 | 0.5667 | 0.2667 | 0.3000 | **2,051 ms** |
| 8 | recursive-semantic-top3 | 0.0833 | 0.7000 | 0.5000 | 0.4000 | 3,487 ms |

`fixed-hybrid-top5` remains the quality champion because its 0.7222 fact
coverage is the highest. `fixed-semantic-top3` is the deployment-oriented
challenger: it is about 66.8% faster, with stronger groundedness and retrieval
relevance, but its fact coverage is 0.1389 lower. The compact ranking artifact
is [`artifacts/genai_evaluation_comparison_core_v2.json`](artifacts/genai_evaluation_comparison_core_v2.json).

### Controlled MLflow GenAI evaluation

Run the labeled `fixed-hybrid-top3` evaluation with:

```bash
python -m src.genai_evaluation
```

The runner validates the exact managed dataset and expected facts, loads the
latest registered judge versions, forces single-worker scoring, and reuses the
existing traced RAG chain. The verified run is
`9fcc1af514b046078f04bc2202c5f60a` and is linked to dataset digest `1f570963`.
It produced exactly three traces, each with nested CHAIN, RETRIEVER, and LLM
spans and all six assessments; these were also confirmed in the MLflow UI.

| Metric | Result |
| --- | ---: |
| Query relevance | 1.0000 |
| Retrieval groundedness | 1.0000 |
| Retrieval relevance | 0.7778 |
| Retrieval sufficiency | 0.3333 |
| Correctness against all expected facts | 0.0000 |
| Custom legal-answer quality | 1/3 passed |
| Average retrieval latency | 11,307.0 ms |
| Average generation latency | 2,204.7 ms |
| Average RAG latency | 13,511.7 ms |

This recorded run predates the direct-Groq migration: Groq
`qwen/qwen3.8-27b` produced all three evaluated answers after the former
Hugging Face primary was unavailable. The scores show that answers were relevant and grounded in
retrieved text, while two queries lacked retrieval coverage for every approved
fact and none of the answers satisfied every strict expected fact. Detailed
per-query results are saved in
[`artifacts/genai_evaluation_fixed_hybrid_top3.json`](artifacts/genai_evaluation_fixed_hybrid_top3.json).

### Complete six-judge profile comparison

The resumable managed-dataset comparison subsequently completed all eight
fixed/recursive, semantic/hybrid, and top-3/top-5 profiles with no remaining
configuration. Each valid profile contains three predictions and all six
pinned judge assessments. Run or resume it with:

```bash
python -m src.genai_comparison
```

Under the six-judge ranking rule, `fixed-hybrid-top5` is the selected profile:

| Result | Value |
| --- | ---: |
| MLflow run | `e6034e3cda2f4582ab5fac02132b4687` |
| Correctness | 0.3333 |
| Retrieval sufficiency | 0.3333 |
| Legal-answer quality | 1.0000 |
| Retrieval groundedness | 0.6667 |
| Retrieval relevance | 0.6667 |
| Query relevance | 1.0000 |
| Average total latency | 29,517 ms |

This result does not conflict with the earlier `fixed-hybrid-top3` selection:
the earlier experiment uses the legacy faithfulness/relevancy ranking, whereas
the managed GenAI comparison uses the expanded six-judge rubric and reviewed
expectations. The complete ranking and all eight run IDs are stored in
[`artifacts/genai_evaluation_comparison.json`](artifacts/genai_evaluation_comparison.json).

### Training exemption for this RAG project

This project does not perform task-specific supervised model training. It uses pretrained embedding, reranking, and generation models, so the traditional training requirement is exempted. Its reproducible modeling workflow consists of corpus preparation, embedding/index construction, retrieval configuration, held-out RAG evaluation, experiment tracking, and clearly named evaluation artifacts.

## Deployment Notes

Milestone 2 packages the FastAPI service and the Miras Gradio interface as one
Docker image, deployed to Azure Container Apps. The image runs one uvicorn
worker serving `src.web:app` on `PORT` (default 8000) and reports healthy only
after both retrievers have loaded successfully. This RAG project
has no task-specific trained model file; its equivalent versioned runtime
artifacts are `output/bm25_corpus.json` (recursive, 3,593 chunks) and
`output/bm25_corpus_fixed.json` (fixed, 883 chunks). Dense vectors remain in
the matching Pinecone default and `fixed` namespaces, while the pretrained
embedding/reranking weights are downloaded once at image build time and baked
into the image (`HF_HUB_OFFLINE=1` at runtime). Both retrievers share the same
dense models and Pinecone client. The image installs CPU-only PyTorch, so it
builds the same way on Windows/WSL 2, Intel and Apple Silicon Macs, Linux, and
the GitHub runner.

Build and run locally from this directory. Docker needs at least 2 GB of
memory: on Windows (WSL 2) the default of half the machine's RAM is enough on
an 8 GB laptop and is changed with `memory=` in `%UserProfile%\.wslconfig`; on
macOS use Docker Desktop > Settings > Resources.

```bash
docker compose up --build --detach
docker compose ps
```

`docker compose ps` shows `healthy` once both retrievers have loaded. The
equivalent plain Docker commands are:

```bash
docker build --tag legal-aid-rag-api:local .
docker run --detach --name legal-aid-rag-api \
  --env-file .env --publish 8000:8000 \
  legal-aid-rag-api:local
```

The `.env` file is supplied only at runtime and is excluded from the Docker
build context. Write it as plain `NAME=value` lines without quotes:
`docker run --env-file` keeps quotes as part of the value, and Windows
PowerShell 5.1 `echo ... > .env` writes UTF-16, which Docker cannot parse.
Verify the container with:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/docs
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"query":"Who inherits property when a person dies without a will?","chunking_strategy":"recursive","retrieval_mode":"hybrid","top_k":5,"temperature":0.1}'
docker inspect --format '{{json .State.Health}}' legal-aid-rag-api
```

The request field is `query`; any other field name (for example `question`)
is rejected with HTTP 422. In Windows PowerShell, `curl` is an alias and
single-quoted JSON loses its inner quotes, so use:

```powershell
$body = @{ query = "Who inherits property when a person dies without a will?"; chunking_strategy = "fixed" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body $body
```

Set `"chunking_strategy":"fixed"` in the same request to use the 883-chunk
fixed artifact and Pinecone's `fixed` namespace. Omitting the field preserves
the recursive default.

Stop and remove only this named test container afterward:

```bash
docker compose down
```

or, if it was started with `docker run`:

```bash
docker stop legal-aid-rag-api
docker rm legal-aid-rag-api
```

To build an image for Azure Container Apps (or any amd64 host) on an Apple
Silicon Mac, add `--platform linux/amd64` to `docker build`; an arm64 image
fails there with `exec format error`.

The deny-by-default `.dockerignore` permits only the Dockerfile, production
requirements, `src/`, `gradio_app.py`, and both BM25 artifacts into the build
context.
It excludes credentials, local MLflow state, virtual environments, caches,
tests, reports, generated presentations, and the raw legal corpus.

### Continuous integration

`.github/workflows/ci.yml` runs on every push, pull request, and manual
dispatch with three separately visible jobs:

- **Ruff lint** checks `src/`, `tests/`, and `gradio_app.py` using the pinned
  version in `requirements-dev.txt`;
- **Pytest** installs the project environment and runs the complete test suite;
- **Docker build** builds and inspects the production API image on a clean
  Linux runner.

Because pushes are not branch-restricted, every push to `main` automatically
runs the required Docker build as well as lint and tests. Run the first two
checks locally with:

```bash
python -m pip install -r requirements-dev.txt
ruff check src tests gradio_app.py
python -m pytest -q
```

### Render attempt (failed; superseded by Azure)

The first deployment target was Render's free plan, described by
[`render.yaml`](render.yaml) (a Docker web service in Virginia, deploying from
`main` after CI, with `/health` as its readiness check and both API keys
entered as protected values). That deployment ran out of memory at startup:
the free plan has 512 MB, and local measurements put the container's peak at
756-932 MiB (`MLOPS_LOG.md`, Phase 9a). Render is therefore not the live host.
`render.yaml` and `handoffs/12-m2-render-deployment.md` are kept only as the
record of this capacity experiment; the service runs on Azure Container Apps
(next section).

### Azure Container Apps deployment

The API runs on Azure Container Apps with 1 vCPU and 2 GiB, scaling to zero
replicas when idle (at most one replica, so the models load once). It uses an
Azure for Students subscription, whose monthly Container Apps free grant
(180,000 vCPU-seconds, 360,000 GiB-seconds, and two million requests) covers
about 50 active hours of this size per month.

Azure for Students subscriptions cannot run Azure Container Registry build
tasks (`TasksOperationsNotAllowed`), so the image is built locally and pushed
to Docker Hub with an immutable Git-SHA tag. The allow-listed build context
keeps `.env` and every other secret out of the image.

```powershell
$tag = git rev-parse --short HEAD
docker build --tag docker.io/<dockerhub-user>/legal-aid-rag-api:$tag .
docker push docker.io/<dockerhub-user>/legal-aid-rag-api:$tag
```

Deploy from the Azure Portal's Cloud Shell (Bash), so nothing needs to be
installed locally. The first command lists the regions the student
subscription may use; the second deploys to one of them:

```bash
git clone --branch 14-m2-submission https://github.com/karnage4/MLOps-for-Legal-Aid-RAG-pipeline.git
cd MLOps-for-Legal-Aid-RAG-pipeline
IMAGE=docker.io/<dockerhub-user>/legal-aid-rag-api:<tag> bash deploy/azure/deploy-containerapp.sh
IMAGE=docker.io/<dockerhub-user>/legal-aid-rag-api:<tag> LOCATION=<region> bash deploy/azure/deploy-containerapp.sh
```

[`deploy/azure/deploy-containerapp.sh`](deploy/azure/deploy-containerapp.sh)
registers the resource providers and creates the resource group
`legal-aid-rag-rg`, the environment `legal-aid-rag-env`, and the app
`legal-aid-rag-api`. On the first run it asks for `PINECONE_API_KEY` and
`GROQ_API_KEY` with hidden input and stores them as Container Apps secrets,
and it optionally takes a read-only Docker Hub access token, because anonymous
Docker Hub pulls are rate-limited per IP address and Azure egress addresses
are shared. Non-secret settings match the earlier Render Blueprint. The script waits
for `/health` and prints the public URL.

Re-running the script with a different `IMAGE` tag rolls the app to that
image as a new revision; re-running with an older tag is the rollback. Logs:

```bash
az containerapp logs show --name legal-aid-rag-api --resource-group legal-aid-rag-rg --tail 100
```

Every key the script reads goes through
[`deploy/azure/read-key.sh`](deploy/azure/read-key.sh). It removes common paste
mistakes (surrounding quotes or spaces, a copied `NAME=` prefix, a Windows line
ending), requires the `pcsk_` and `gsk_` prefixes, asks again after a bad paste,
and prints only the key's length. The first deployment crash-looped because a
key was stored with quotes. Set `CHECK_KEY_PREFIXES=0` for an older key format.

A plain re-run does not change the stored API keys. To replace them, add
`UPDATE_KEYS=1` and pass the current image tag. The script stores the new
secrets and starts a new revision so the app reads them. The Express
environment the script creates does not support
`az containerapp revision restart`.

```bash
UPDATE_KEYS=1 IMAGE=docker.io/<dockerhub-user>/legal-aid-rag-api:<tag> LOCATION=<region> bash deploy/azure/deploy-containerapp.sh
```

Because the app scales to zero, the first request after an idle period waits
for a cold start (image pull plus about 20 seconds of model loading). Startup
retries transient Pinecone connection failures (`PINECONE_INIT_MAX_ATTEMPTS`,
default 5) so one DNS error does not stop the container.

Smoke test from PowerShell after the script prints the URL:

```powershell
$url = "https://<app-fqdn>"
Invoke-RestMethod "$url/health"
$body = @{ query = "Who inherits property when a person dies without a will?"; chunking_strategy = "fixed" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "$url/predict" -ContentType "application/json" -Body $body
```

Live service (region `swedencentral`; the running image tag is recorded in
`RUNBOOK.md`):
<https://legal-aid-rag-api.whitesand-d7432c32.swedencentral.azurecontainerapps.io>.
The address opens the Miras Gradio interface (`/ui/`); the image's entry
point, `src/web.py`, mounts `gradio_app.py` inside the API and passes it the
retrievers the API already loaded, so the models load once. The JSON API and
its interactive docs stay at
<https://legal-aid-rag-api.whitesand-d7432c32.swedencentral.azurecontainerapps.io/docs>.
The deployment evidence is recorded in `MLOPS_LOG.md` (Phases 11 and 12).
[`RUNBOOK.md`](RUNBOOK.md) covers routine checks, diagnosis, redeployment,
rollback to a known-good image tag, key replacement, and shutting down.

### Monitoring

The service monitors itself in three ways, all implemented in
[`src/monitoring.py`](src/monitoring.py) as middleware around the API, so the
RAG pipeline code is unchanged:

1. **Structured access logs:** one JSON line per request on stdout (collected
   by the Azure log stream).
2. **`GET /metrics`:** request counts and average latency since the replica
   started, in total and per route.
3. **`GET /stats`:** the `/metrics` fields plus question statistics: error
   rate, questions per minute, counts by status, and latency percentiles.

**Privacy.** This is a legal-aid service, so monitoring records only the
method, the matched route name, the status code, and the duration. It never
reads request bodies, query strings, or headers, so questions, retrieved
text, answers, and personal details cannot reach the logs, `/metrics`, or
`/stats`. Paths that match no route are grouped as `unmatched`, and the same
request ID returned in the `X-Request-ID` header identifies a request's log
line.

```json
{"event": "http_request", "timestamp": "2026-11-22T14:05:01.123+00:00", "request_id": "3f2c...", "method": "POST", "route": "/predict", "status": 200, "duration_ms": 1573.2}
```

**What is counted.** Every request to an API route except reads of `/metrics`
and `/stats` themselves. A status of 400 or higher, or an unhandled exception
(recorded as 500), is a failure. The interface's own page, assets, and event
stream under `/ui` are not counted, because one page load makes dozens of
asset requests and the event stream stays open for minutes; each question
asked in the interface is counted instead as `POST /ui/predict`.

**What `/stats` returns.** The `/metrics` fields (`started_at`,
`uptime_seconds`, `request_count`, `success_count`, `failure_count`,
`average_latency_ms`, `routes`) plus `queries`, aggregated over questions
only (`POST /predict` and `POST /ui/predict`):

| Field | Meaning |
| --- | --- |
| `total`, `succeeded`, `failed` | Questions since the replica started |
| `error_rate` | `failed / total`, rounded to 4 places; `null` with no questions |
| `per_minute` | Questions per minute of uptime |
| `by_status` | Question count per HTTP status, for example `{"200": 3, "422": 1}` |
| `by_endpoint` | Question count for `POST /predict` and `POST /ui/predict` |
| `latency_ms` | `mean`, `min`, `max`, `p50`, `p90`, `p95`, `p99` over the last 1,000 successful answers (`window`); `samples` is how many are held; values are `null` until the first answer |

Percentiles use linear interpolation (NumPy's default). Failed questions
count toward `error_rate` but not toward latency, because a rejected request
returns in about a millisecond and would hide how long real answers take.

**Limits and safety.** Counters live in memory in the single worker, so they
reset on every restart, redeploy, or scale to zero (`started_at` shows when).
Recording is O(1) under a lock; percentiles are computed only when `/stats`
is read. Monitoring is fail-safe: if any collector raises, the question is
still answered and a warning without request data is logged. The Docker
healthcheck reads `/health` and `/stats`, and the deploy script checks
`/stats` after `/health`.

Example: `/stats` from the local container right after the demo below
(2026-11-25; three answered questions and one rejected one; the first answer
includes model warm-up):

```json
{
  "started_at": "2026-11-25T12:40:26+00:00",
  "uptime_seconds": 59.378,
  "request_count": 6,
  "success_count": 5,
  "failure_count": 1,
  "average_latency_ms": 4911.6,
  "routes": {
    "GET /health": {"request_count": 2, "success_count": 2, "failure_count": 0, "average_latency_ms": 21.3},
    "POST /predict": {"request_count": 4, "success_count": 3, "failure_count": 1, "average_latency_ms": 7356.7}
  },
  "queries": {
    "total": 4,
    "succeeded": 3,
    "failed": 1,
    "error_rate": 0.25,
    "per_minute": 4.042,
    "by_status": {"200": 3, "422": 1},
    "by_endpoint": {"POST /predict": 4},
    "latency_ms": {
      "window": 1000, "samples": 3,
      "mean": 9805.0, "min": 3055.6, "max": 16486.8,
      "p50": 9872.7, "p90": 15164.0, "p95": 15825.4, "p99": 16354.5
    }
  }
}
```

On a fresh replica every count is 0, `error_rate` is `null`, and the latency
values are `null`.

**Run the demo.** [`scripts/stats_demo.py`](scripts/stats_demo.py) needs
only Python's standard library. It waits for `/health`, prints `/stats`,
sends three questions plus one that is too short (HTTP 422), prints `/stats`
again, and summarizes the change; it exits with status 1 if anything is
unexpected.

```bash
# local container (docker compose up --build --detach)
python scripts/stats_demo.py
# live service (the first request may take up to a minute while it wakes)
python scripts/stats_demo.py --url https://legal-aid-rag-api.whitesand-d7432c32.swedencentral.azurecontainerapps.io
```

The same demo with `curl` (bash):

```bash
URL=http://127.0.0.1:8000   # or the live URL
curl "$URL/stats"
curl -X POST "$URL/predict" -H "Content-Type: application/json" \
  -d '{"query":"Who inherits property when a person dies without a will?","chunking_strategy":"recursive"}'
curl -X POST "$URL/predict" -H "Content-Type: application/json" \
  -d '{"query":"What share does a daughter receive in Islamic inheritance?","chunking_strategy":"fixed"}'
curl -X POST "$URL/predict" -H "Content-Type: application/json" -d '{"query":"hi"}'   # 422
curl "$URL/stats"
```

and in Windows PowerShell:

```powershell
$url = "http://127.0.0.1:8000"   # or the live URL
Invoke-RestMethod "$url/stats" | ConvertTo-Json -Depth 5
$body = @{ query = "Who inherits property when a person dies without a will?"; chunking_strategy = "fixed" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "$url/predict" -ContentType "application/json" -Body $body
try { Invoke-RestMethod -Method Post -Uri "$url/predict" -ContentType "application/json" -Body '{"query":"hi"}' } catch { "Rejected as expected: HTTP " + [int]$_.Exception.Response.StatusCode }
Invoke-RestMethod "$url/stats" | ConvertTo-Json -Depth 5
```

Read the logs in Azure Cloud Shell:

```bash
az containerapp logs show -n legal-aid-rag-api -g legal-aid-rag-rg --tail 100 | grep http_request
```

## MLflow Integration — Phase 1

This working copy preserves the original retrieval architecture while using Groq as the sole generation provider. The retired Hugging Face model and its guaranteed-failure request were removed from the runtime path. `GROQ_API_KEY` is loaded from `.env`; the optional `GROQ_MODEL` selects the generation model and currently defaults to `qwen/qwen3.8-27b`. Transient Groq failures are retried up to `GROQ_MAX_ATTEMPTS` times (default: 3). If no MLflow environment variables are supplied, runs and traces are stored locally in `mlflow.db` under this project folder.

Testing status, evidence, and the handoff rules for later features are maintained in [`MLOPS_LOG.md`](MLOPS_LOG.md). Update that file immediately after each manual test and before opening the next feature branch.

The integration records:

- a root `legal_aid_rag_query` CHAIN span for each Streamlit question;
- a nested `hybrid_legal_retrieval` RETRIEVER span with the actual retrieved chunks;
- a nested `legal_generation` LLM span recording the Groq model, latency, retry count, success status, and sanitized attempt results without recording the provider token;
- a `real-rag-smoke-test` run recording the Test 3 result, provider/model tags, retrieval and generation latency, and trace ID;
- one conventional MLflow run per offline evaluation configuration, including faithfulness, relevancy, and latency metrics.

### Manual test 1: MLflow only — no cloud keys needed

From this directory, install the unchanged RAG environment plus MLflow and run the smoke test:

```bash
python -m pip install -r requirements.txt
python -m src.mlflow_smoke_test
```

A successful run prints JSON containing `"status": "ok"`, a run ID, a trace ID, and these spans:

```text
smoke_rag_chain
smoke_retriever
smoke_llm
```

This proves both standard experiment tracking and GenAI trace storage before Pinecone or Groq are involved.
The first launch can take longer while MLflow creates and migrates the local SQLite schema; subsequent launches reuse that database.

### Manual test 2: inspect the MLflow UI

In a separate PowerShell terminal, first enter this exact project directory.
Do not launch from its parent directory because that may select a different
`mlflow.db`. Resolve the absolute tracking URI before starting the UI:

```powershell
$trackingUri = & ".\.venv\Scripts\python.exe" -c "from src.mlflow_config import default_tracking_uri; print(default_tracking_uri())"
& ".\.venv\Scripts\python.exe" -m mlflow ui --backend-store-uri $trackingUri --port 5000
```

Open `http://127.0.0.1:5000`, select the `legal-aid-rag` experiment, and inspect both the Runs and Traces tabs.

### Manual test 3: run the original RAG app with tracing

Use the same `.env` values as the original project:

```dotenv
PINECONE_API_KEY=your_pinecone_key
GROQ_API_KEY=your_groq_key
GROQ_MODEL=qwen/qwen3.8-27b
GROQ_MAX_ATTEMPTS=3
GROQ_JUDGE_MODEL=openai/gpt-oss-20b
GROQ_JUDGE_REASONING_EFFORT=low
EVALUATION_QUERY_LIMIT=3
EVALUATION_COOLDOWN_SECONDS=5
```

Keep the original `output/bm25_corpus.json` and Pinecone index available, then start:

```bash
streamlit run app.py
```

Or run the repeatable Test 3 check directly:

```bash
python -m src.mlflow_rag_smoke_test
```

Submit one question and refresh the MLflow Traces tab. The query should appear as one chain containing retrieval and generation spans. Groq is called directly with the configured model and bounded transient-error retries. Retrieval content, provider/model selection, latency, retry metadata, and the generated response are stored for debugging; secret values are not logged.

### Manual test 4: evaluation-run logging

After both BM25 artifacts, both Pinecone namespaces, and provider keys are
available:

```bash
python -m src.evaluation
```

The command logs all eight configurations shown above. A passing suite reports
`3/3` successful queries for each run, writes
`artifacts/rag_evaluation_summary.json`, tags the selected run with
`evaluation.best_run=true`, and creates one nested three-span trace per
evaluated query.

### Optional shared tracking server

No additional variable is required for local testing. To send data to a shared
MLflow server, set `MLFLOW_TRACKING_URI` and select either
`MLFLOW_EXPERIMENT_NAME` or `MLFLOW_EXPERIMENT_ID` before starting the app. For
an attributable team trace, also set `MLFLOW_TEAM_MEMBER`, `MLFLOW_TEAM_ERP`,
and `MLFLOW_EXECUTION_SOURCE`. These values are stored as trace/run metadata;
the original RAG credential names remain unchanged.
