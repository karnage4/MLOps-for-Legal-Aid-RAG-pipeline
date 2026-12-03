# Evaluation Criteria

This document defines the one-time, three-query public Miras evaluation and
the formulas used for its MLflow metrics. It also explains why live automatic
judges remain categorical while the controlled Evaluation Run uses numeric
scores.

## Evaluation scope

The evaluation contains exactly one MLflow Evaluation Run with three rows.
Each row must originate from a question submitted manually through the public
Miras interface:

1. `Who inherits property when a person dies without a will?`
2. `What is the share of a daughter in Islamic inheritance?`
3. `Can a non-Muslim inherit from a Muslim's estate?`

These are the first three held-out queries in `src/evaluation_queries.py` and
already have human-approved expected facts in
`src/evaluation_expectations.py`.

For query `i`, let:

- `q_i` be the question;
- `a_i` be the generated answer;
- `D_i = {d_i1, ..., d_ik}` be the `k` retrieved documents;
- `F_i = {f_i1, ..., f_im}` be the `m` approved expected facts; and
- `t_i` be the recorded inference timings.

Only complete traces are accepted. Each trace must have state `OK`, public API
execution-source attribution, no `mlflow.sourceRun`, and this hierarchy:

```text
legal_aid_rag_query (CHAIN)
|-- hybrid_legal_retrieval (RETRIEVER)
`-- legal_generation (LLM)
```

## Why live and evaluation scores have different types

MLflow's built-in online judges have fixed feedback schemas. For example,
query relevance and groundedness return `yes` or `no`; their type cannot be
changed in the UI without defining a different custom scorer.

Live traces retain those categorical assessments for stable monitoring. The
controlled three-row Evaluation Run uses the project's custom numeric scorer,
which asks for schema-validated values from `0.0` to `1.0`. Its feedback uses
an `eval_` prefix so MLflow cannot confuse it with the built-in Boolean judge
versions:

- `eval_query_relevance`;
- `eval_retrieval_groundedness`;
- `eval_retrieval_relevance`;
- `eval_retrieval_precision`; and
- `eval_fact_coverage`.

## Row-level quality criteria

### 1. Query relevance

`relevance_to_query_i` is a float in `[0, 1]` returned by the controlled core
judge after comparing `q_i` with `a_i`.

Rubric anchors:

- `1.0`: directly and sufficiently answers the question;
- approximately `0.5`: partially answers it or contains material tangents; and
- `0.0`: does not answer the question.

This is an LLM rubric score, not a keyword-overlap formula. The scorer rejects
values outside `[0, 1]` and malformed output.

### 2. Retrieval groundedness

`retrieval_groundedness_i` is a float in `[0, 1]` returned after comparing the
material claims in `a_i` with the retrieved context `D_i`.

Rubric anchors:

- `1.0`: all material claims are supported by retrieved evidence;
- approximately `0.5`: the answer mixes supported and unsupported claims; and
- `0.0`: the answer is unsupported or contradicted by the retrieval.

The scorer uses only the supplied context and does not use external legal
knowledge.

### 3. Retrieval relevance

`retrieval_relevance_i` is a holistic float in `[0, 1]` returned after
comparing `q_i` with the complete retrieved context `D_i`.

Rubric anchors:

- `1.0`: the retrieved context is strongly relevant to the question;
- approximately `0.5`: only part of the context is useful; and
- `0.0`: the context is irrelevant.

This holistic score is distinct from document precision below.

### 4. Retrieval precision

The built-in retrieval judge labels every retrieved document as relevant
(`yes`) or irrelevant (`no`). Precision is calculated deterministically:

```text
retrieval_precision_i = relevant_documents_i / retrieved_documents_i
```

For example, four relevant documents among five retrieved documents gives:

```text
retrieval_precision_i = 4 / 5 = 0.8
```

The evaluation waits for the automatic per-document assessments and records
MLflow's derived `retrieval_relevance/precision` value as the numeric
`eval_retrieval_precision` metric. If the document assessments are absent or
incomplete, the row is not treated as valid.

### 5. Expected-fact coverage

Every approved fact is independently classified as supported or unsupported
by the answer. The fractional score is:

```text
fact_coverage_i = supported_expected_facts_i / total_expected_facts_i
```

For example, three supported facts out of four gives `0.75`. This is the
primary correctness metric because one omitted fact does not force the whole
answer to zero.

### 6. Strict correctness (diagnostic only)

Strict correctness remains available for comparison:

```text
strict_correctness_i = 1, if every expected fact is supported
                       0, otherwise
```

It is not used as the primary ranking metric and is not enabled for arbitrary
live Miras questions because those questions do not have approved expected
facts.

## Latency criteria

All latency values are measured in milliseconds inside the RAG pipeline.
Model-loading and cloud cold-start time are reported separately when relevant
and are not silently mixed into inference timings.

For each row:

```text
retrieval_ms_i = retrieval_finished_i - retrieval_started_i
generation_ms_i = generation_finished_i - generation_started_i
total_ms_i = query_finished_i - query_started_i
provider_latency_ms_i = provider_response_i - provider_request_i
```

`total_ms_i` is measured directly and should be approximately retrieval plus
generation time, with small orchestration overhead:

```text
total_ms_i ~= retrieval_ms_i + generation_ms_i + overhead_i
```

Retrieval also records these stage timings:

- `bm25_ms`;
- `embedding_ms`;
- `pinecone_ms`;
- `semantic_total_ms`;
- `fusion_ms`;
- `rerank_ms`; and
- `retrieval_total_ms`.

## Evaluation Run aggregation

With `N = 3` valid rows, every numeric quality or latency metric `x` is
macro-averaged:

```text
mean(x) = (x_1 + x_2 + x_3) / 3
```

The median is the middle value after sorting the three row values:

```text
median(x) = sorted(x_1, x_2, x_3)[2nd value]
```

The run also records:

```text
success_rate = successful_rows / 3
generation_fallback_rate = rows_using_fallback / 3
```

A valid demonstration run requires:

- exactly three distinct approved queries;
- exactly three complete nested traces;
- non-empty answers and retrieved documents;
- no scorer errors or missing numeric values;
- no secret value recorded in trace content;
- correct public API identity tags; and
- a success rate of `1.0`.

## One-time Miras capture method

Prerequisites:

- the public Azure API/Miras deployment is connected to the shared MLflow
  experiment with execution source `azure-container-app-api`;
- the local `.env` points to the shared server with an individual MLflow
  account and contains a valid `GROQ_API_KEY`; and
- the automatic judges are running at sample rate `1.0`.

Immediately before asking the three questions, run:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_miras_capture_evaluation start
```

Then submit each approved question exactly once through public Miras. Wait for
the automatic assessments (normally the five-minute completion buffer plus a
scheduler cycle), then run:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_miras_capture_evaluation finish
```

If `finish` reports that retrieval precision is missing, wait for automatic
judging and rerun `finish`; no Evaluation Run is created before all three
traces pass validation.

The implemented process is:

1. Record the capture start time and a unique capture label.
2. Submit the three approved questions manually through public Miras.
3. Select only the three new public-API traces created after the start time.
4. Verify trace state, identity, hierarchy, query uniqueness, and automatic
   retrieval-precision assessments.
5. Evaluate the three precomputed traces with `miras_numeric_quality`; this
   produces collision-safe numeric relevance, groundedness, retrieval
   relevance, and fact coverage.
6. Log document precision and the timing aggregates to the same Evaluation Run.
7. Store the capture label and resulting run ID. Reusing a completed label must
   return the existing run or stop, rather than create a duplicate.

Later public Miras requests continue to appear in **Traces** and receive the
three automatic online judges, but they do not create more Evaluation Runs.

The default one-time label is `miras-public-three-query-v1`. A different label
must be supplied explicitly with `--capture-id`; this prevents accidental
reruns while still allowing a deliberately versioned future evaluation.

## Completed public Miras evaluation

The one-time capture completed on 2026-12-03 as MLflow Evaluation Run
`c578038de9234bc28f9dcf9efc667e41`, using public traces
`tr-857e6a761ffab989777bc83bd7b13efa`,
`tr-2aeed155e4559b53abec4241903e4fcc`, and
`tr-b643db8131a1c91eeae3c86ae0f02966`.

| Aggregate metric | Value |
| --- | ---: |
| Query relevance mean | 0.8167 |
| Retrieval groundedness mean | 0.8333 |
| Retrieval relevance mean | 0.7167 |
| Retrieval precision mean | 0.6000 |
| Expected-fact coverage mean | 0.3889 |
| Average retrieval latency | 1,285 ms |
| Average generation latency | 1,117.7 ms |
| Average total inference latency | 2,403.3 ms |
| Success rate | 1.0000 |

All three rows completed without scorer failures. The capture state is marked
completed, so the default capture ID cannot create another Evaluation Run.

The first table view exposed an MLflow display-name collision: automatic
judges had already written Pass/Fail assessments under the unprefixed names,
so those categorical values took precedence over the numeric assessments in
the Evaluation Runs table. The same run was repaired without rerunning any
query or judge by copying the existing numeric values to the five `eval_*`
feedback names and logging matching run aggregates. The automatic Pass/Fail
monitoring assessments remain intact.

