# Shared MLflow Team Guide

This guide connects one team client to the private MLflow server without
changing retrieval, reranking, or generation behavior. Obtain the private
tracking URI and a single-use Tailscale machine-share link from the host owner;
do not publish either value in Git.

## Team identities

| Member | ERP | Recommended execution source |
| --- | --- | --- |
| Karam Hussain | `27857` | `karam-local` |
| Aadesh Panjwani | `29303` | `aadesh-local` |
| Muhammad Rayyan Khan | `28410` | `rayyan-local` |

## One-time client setup

1. Install Tailscale from its official Windows installer.
2. Sign in with your own account; never share a Tailscale login.
3. Accept the single-use machine-share link sent by the host owner.
4. Clone branch `15-final-shared-mlflow` and complete the normal project setup.
5. Copy `.env.example` to `.env` and retain your existing RAG credentials.
6. Add your own identity values:

```env
MLFLOW_TRACKING_URI=http://<TAILSCALE_MLFLOW_HOST>:5001
MLFLOW_EXPERIMENT_NAME=legal-aid-rag-shared
MLFLOW_EXPERIMENT_ID=
MLFLOW_TEAM_MEMBER=<YOUR_FULL_NAME>
MLFLOW_TEAM_ERP=<YOUR_ERP>
MLFLOW_EXECUTION_SOURCE=<YOUR_NAME>-local
```

Do not set both the experiment ID and name. The shared experiment name is the
portable choice because its numeric ID can change during a server migration.

## Connectivity and attribution test

From the repository root, run:

```powershell
python -m scripts.shared_mlflow_client_smoke
```

This test does not call Pinecone or Groq. It writes one small trace, reads it
back, and verifies the member, ERP, execution source, and test tags. A real
teammate test must report `"test.simulated": "false"`.

For a clearly labelled local rehearsal only, use:

```powershell
python -m scripts.shared_mlflow_client_smoke --simulated
```

Never present a simulated trace as teammate-generated evidence.

## Real application test

After the smoke test passes, start the API or Gradio interface using the normal
README command and submit one legal question. In MLflow, open
`legal-aid-rag-shared`, select the new trace, and verify:

- the root `legal_aid_rag_query` span contains retrieval and generation child
  spans;
- `team.member`, `team.erp`, and `execution.source` match the client;
- the trace user is the member's ERP;
- no API key or other secret appears in inputs, outputs, tags, or metadata.

Record the trace ID in `MLOPS_LOG.md` only after the member confirms they ran
the test on their own device.

## Verified shared evaluation proof

The bounded fixed-chunk, hybrid-retrieval, top-5 evaluation was verified on
the shared server with three held-out queries and four feedback values per
query. The valid run is `0a277d0d613546fc917b24aba63ac7b1`:

- relevance to query: `0.8833`;
- retrieval groundedness: `0.8667`;
- retrieval relevance: `0.8667`;
- expected-fact coverage: `0.4722`.

Two earlier diagnostic runs remain in MLflow for auditability but are tagged
invalid. Run `c056e94bca32437bb42cd03df2d852e1` has
`invalid-trace-linkage`, and run `878365ba813043c3958201c20769582d`
has `invalid-missing-retrieval-context`. Do not use either run for reported
quality metrics.

The remote MLflow 3.17 evaluation harness can fail to resolve its generated
request ID even though the retrieval and generation child spans were saved.
For this known case, `scripts/recover_shared_mlflow_evaluation.py` scores the
already-generated traces without repeating RAG inference. It also preserves
the original and intermediate runs rather than hiding the failure. The core
scorer includes a compatibility fallback that reads the named retriever span
when MLflow cannot find the absent root span.

Run the recovery only with the shared MLflow environment variables configured
and after approval to send the retrieved evaluation context to the configured
external judge provider:

```powershell
python -m scripts.recover_shared_mlflow_evaluation
```

Before a demo, the host can run a read-only readiness audit. It verifies the
health endpoint, both experiments, the three-record dataset, all seven judge
registrations, the valid evaluation run and its four metrics, and the team
identities observed on shared traces:

```powershell
python -m scripts.check_shared_mlflow_readiness `
  --tracking-uri http://<TAILSCALE_MLFLOW_HOST>:5001
```

A `ready` result means the host-side MLflow assets are usable. Missing real
member traces appear as warnings because they are a separate multi-device
proof, not a server failure. Simulated traces are reported separately and do
not satisfy that proof.

## Troubleshooting

- **The private URL does not open:** confirm Tailscale is connected and the
  machine share was accepted. Ask the host to confirm that MLflow and the
  Tailscale-only firewall rule are still active.
- **Trace appears in the wrong experiment:** clear `MLFLOW_EXPERIMENT_ID` and
  set `MLFLOW_EXPERIMENT_NAME=legal-aid-rag-shared`.
- **Identity tag is empty:** restart the terminal/application after editing
  `.env`, then rerun the smoke test.
- **The laptop host is offline:** wait for the host to return. This private
  proof is not yet the final persistent server.
