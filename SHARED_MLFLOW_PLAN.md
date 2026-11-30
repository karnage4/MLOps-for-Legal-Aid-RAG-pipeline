# Shared MLflow Final-Milestone Plan

## Objective

Preserve the complete local MLflow GenAI history, expose one secure shared
tracking server, and allow all three team members plus the deployed API to add
attributable runs and traces to the same project.

## Verified historical baseline

The source of record is the MLflow state in `Legal-Aid-RAG-MLflow/`, outside
this clean submission repository.

| Item | Verified value |
| --- | ---: |
| Experiments | 2 |
| Runs | 69 |
| Traces | 502 |
| Spans | 836 |
| Assessments | 946 |
| Evaluation datasets | 1 |
| Dataset records | 3 |
| Registered scorers/judges | 7 |
| Scorer versions | 24 |

The historical experiment is `legal-aid-rag`. Its held-out dataset is
`legal-aid-rag-held-out-v1`, with three records. The registered judges are
`relevance_to_query`, `retrieval_groundedness`, `retrieval_relevance`,
`legal_answer_quality`, `correctness`, `retrieval_sufficiency`, and
`fact_coverage`.

## Backup boundary

Before starting a server or migration, a read-only baseline was created at:

`shared-mlflow-backups/2026-11-29-baseline/`

This path is outside the Git repository. Its manifest records the database
integrity result, row counts, database SHA-256, and a file-by-file artifact
comparison. Never run MLflow directly against the backup; create a disposable
copy for every test or migration rehearsal.

## Target architecture

```text
Karam's app -----\
Aadesh's app -----+--> secure shared MLflow server --> persistent database
Rayyan's app -----+                              \--> persistent artifacts
Azure API --------/
```

Every client will use the same `MLFLOW_TRACKING_URI`. Team identity and
execution source will be recorded on traces so activity can be filtered and
demonstrated during grading.

## Experiment layout

- `legal-aid-rag`: retain the imported historical record, including all 502
  existing traces and the earlier evaluations.
- `legal-aid-rag-shared`: use server-managed/proxied artifact storage for new
  team and deployment activity.

This split is intentional. Historical runs contain absolute Windows artifact
URIs. Rewriting them in place would risk breaking the preserved evidence, and
enabling proxied artifacts does not retroactively change an existing
experiment's artifact location.

## Implementation stages

- [x] Audit the historical MLflow database, artifacts, dataset, and judges.
- [x] Create branch `15-final-shared-mlflow` from the latest M2 submission.
- [x] Create and verify an immutable baseline backup outside Git.
- [x] Start a disposable local MLflow server and verify the historical UI.
- [ ] Expose the local proof privately to teammates through Tailscale.
- [x] Add team member, ERP, and execution-source trace tags.
- [x] Create the shared experiment with server-managed artifacts and register
  the dataset and judge definitions there.
- [ ] Execute and verify one bounded core evaluation in the shared experiment.
- [ ] Have each team member submit at least one query and verify attribution.
- [ ] Provision a persistent, authenticated server and durable storage.
- [ ] Point the Azure API at the shared tracking URI.
- [ ] Capture final screenshots, commands, recovery notes, and grading proof.

## Client configuration target

```env
MLFLOW_TRACKING_URI=https://<shared-mlflow-host>
MLFLOW_EXPERIMENT_NAME=legal-aid-rag-shared
MLFLOW_TEAM_MEMBER=Karam Hussain
MLFLOW_TEAM_ERP=27857
MLFLOW_EXECUTION_SOURCE=local
```

Each teammate will use their own name and ERP. The Azure service will use a
deployment identity and `MLFLOW_EXECUTION_SOURCE=azure-container-app`.
Credentials, API keys, and private network details must remain in `.env` or
the hosting platform's secret store and must never be committed.

## Safety and recovery rules

1. Do not modify or serve the baseline backup directly.
2. Rehearse upgrades and migrations only on disposable copies.
3. Keep the historical experiment intact even when a new shared experiment is
   introduced.
4. Do not expose an unauthenticated MLflow server to the public Internet.
5. Back up both the database and artifact store together before every server
   or schema migration.
6. Validate trace, run, assessment, dataset, and scorer counts after every
   migration step.

## Local proof result

On 2026-11-29, MLflow 3.17.2 was started against a disposable copy at
`shared-mlflow-runtime/local-proof-2026-11-29/`. The server used one worker and
listened only on `127.0.0.1:5001`.

- The UI returned HTTP 200.
- The experiment API returned `Default` and `legal-aid-rag`.
- Trace pagination returned five full 100-record pages and a final two-record
  page: all 502 historical traces were available over HTTP.
- The dataset search endpoint returned HTTP 200.

The local proof is intentionally not a shared deployment. It validates the
copied state before private-network access, authentication, and persistent
storage are introduced.

The attribution smoke trace
`tr-4cafa87ddeb7c1e17bdf9ade3fe8a3f8` was then written only to the disposable
server. HTTP readback confirmed `mlflow.trace.user=27857` and the tags
`team.member=Karam Hussain`, `team.erp=27857`, and
`execution.source=local-proof`. This raised only the disposable experiment to
503 traces; the immutable 502-trace baseline remains unchanged.

## Private Tailnet host proof

The Windows host was connected to the project owner's GitHub-backed Tailnet.
MLflow was rebound from localhost directly to the host's Tailscale IPv4
address, with exact Host-header and CORS allowlists. A Windows firewall rule
permits inbound TCP 5001 only on that local Tailscale address and only from the
Tailscale CGNAT range. Both the private IP and MagicDNS URL returned HTTP 200.

The new `legal-aid-rag-shared` experiment was created through the tracking
server. Its artifact location is `mlflow-artifacts:/2`, confirming that new
artifacts use the server proxy instead of historical absolute Windows paths.

Two independent local processes then emulated clients while connecting through
the Tailscale URI:

| Client | Trace | User | Result |
| --- | --- | --- | --- |
| Simulated Aadesh slot | `tr-7841ffcc6589f62e65e9c54fb337e1c6` | `demo-29303` | `OK` |
| Simulated Rayyan slot | `tr-be12c770da0341195af7f5ed713ea1f8` | `demo-28410` | `OK` |

Both carry `test.simulated=true`; they prove client isolation and attribution
but are not evidence of separate-device connectivity. The Tailscale checklist
remains open until a real teammate accepts a machine share and writes a trace
from their own device.

## Shared evaluation assets

The existing held-out dataset was associated with `legal-aid-rag-shared`
without cloning or relabelling it. Server readback confirmed:

- dataset `legal-aid-rag-held-out-v1`;
- dataset ID `d-fee7335515b9445dbb7feddfd68de247`;
- digest `1f570963`;
- three persisted records and three approved expectation sets;
- expectation version `1`, reviewer `Karam Hussain`, and
  `label_status=human-reviewed`;
- zero new records and zero expectation updates, proving the shared experiment
  references the already reviewed data.

All seven approved judges were registered in experiment 2 using
`groq:/openai/gpt-oss-20b`: relevance to query, retrieval groundedness,
retrieval relevance, fact coverage, correctness, retrieval sufficiency, and
legal answer quality. A second registration pass reused all seven version-1
definitions and made zero inference calls, proving idempotence.

The bounded shared evaluation runner is implemented as
`scripts/run_shared_mlflow_evaluation.py`. It defaults to the champion
fixed/hybrid/top-5 profile and uses the quota-aware core scorer: three RAG
predictions and one four-feedback judge call per dataset row. Evaluation runs
now receive the same member, ERP, and execution-source tags as their traces.

The live shared evaluation is now complete. Run
`0a277d0d613546fc917b24aba63ac7b1` contains three evaluated rows and four
feedback values per row. Its mean scores are relevance `0.8833`, retrieval
groundedness `0.8667`, retrieval relevance `0.8667`, and expected-fact
coverage `0.4722`.

Two diagnostic runs are deliberately retained and marked invalid. Run
`c056e94bca32437bb42cd03df2d852e1` could not resolve the remote evaluation
request IDs, while run `878365ba813043c3958201c20769582d` exposed that the
saved child spans had no root and therefore yielded no standard retrieval
context. The recovery runner reuses the already-generated traces, and the
core scorer now safely reads the named retriever span for this known malformed
remote-trace shape. A read-only pre-demo audit is available at
`scripts/check_shared_mlflow_readiness.py`.
