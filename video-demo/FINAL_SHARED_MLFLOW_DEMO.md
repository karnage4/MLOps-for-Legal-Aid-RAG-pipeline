# Final Shared MLflow Demo and Evidence Checklist

## Before the demo

The Azure MLflow server sleeps when idle. About 15 minutes before presenting,
keep it awake from Cloud Shell so pages load instantly and the automatic
judges score new traces during the demo, then let it sleep again afterwards:

```bash
az containerapp update -n legal-aid-rag-mlflow -g legal-aid-rag-rg --min-replicas 1   # before
az containerapp update -n legal-aid-rag-mlflow -g legal-aid-rag-rg --min-replicas 0   # after
```

## Five-minute live sequence

1. Run the readiness audit and show `status: ready`, with no hard failures.
2. Open experiment `legal-aid-rag` and explain that it preserves the historical
   502-trace Milestone-1 record.
3. Open `legal-aid-rag-shared` and filter traces by `team.member` or `team.erp`.
4. Ask one teammate to run the smoke test, then refresh and show their new trace
   with `test.simulated=false`.
5. Open one real RAG trace and show retrieval and generation spans, inputs,
   answer, latency, generation provider, model, and member attribution.
6. Open dataset `legal-aid-rag-held-out-v1`; show three inputs and their approved
   expected facts.
7. Show the seven registered judges and their version-1 registrations.
8. Open valid evaluation run `0a277d0d613546fc917b24aba63ac7b1` and show its
   three rows, four assessments per row, and aggregate metrics.
9. Briefly show that the two diagnostic runs are tagged invalid rather than
   being hidden or reported as valid results.

## Evidence capture list

Store final images in `report/final-evidence/` using these names:

| File | Required visible proof |
| --- | --- |
| `01-readiness-ready.png` | Health, both experiment IDs, dataset count, seven judges, valid run metrics |
| `02-historical-experiment.png` | `legal-aid-rag` and its historical trace collection |
| `03-shared-team-traces.png` | Real traces from Karam, Aadesh, and Rayyan with identity tags |
| `04-real-rag-nested-trace.png` | Query/RAG root with retrieval and generation child spans |
| `05-dataset-expectations.png` | Three held-out inputs and approved expected facts |
| `06-registered-judges.png` | All seven judge names and versions |
| `07-valid-evaluation-metrics.png` | Valid run ID, completed status, and four aggregate metrics |
| `08-evaluation-row-feedback.png` | One row showing four feedback assessments and rationales |
| `09-invalid-run-audit.png` | Invalid diagnostic status/reason, proving transparent audit history |

## Presenter facts

- Historical and shared activity are intentionally separate experiments on the
  same server; the historical 502 traces were not duplicated or rewritten.
- The valid shared evaluation used fixed chunking, hybrid retrieval, top-5,
  strict grounded prompt, temperature `0.2`, and Groq generation/judging.
- Final means: relevance `0.8833`, groundedness `0.8667`, retrieval relevance
  `0.8667`, and expected-fact coverage `0.4722`.
- The first remote evaluation lost trace linkage. The second exposed missing
  root-span context. Both are tagged invalid; the corrected run scored the
  existing generated traces with their actual retrieved context.
- Simulated Aadesh/Rayyan traces prove configuration isolation only. They do
  not count as multi-device evidence.

## Safety before screenshots

- Never display `.env`, API keys, authorization headers, or the Tailscale admin
  console.
- Crop unrelated desktop notifications and personal account details.
- Keep trace questions and answers limited to the approved legal demo data.
- Verify `test.simulated=false` before describing any trace as teammate proof.

## Honest fallback if a teammate cannot connect

Demonstrate the host, dataset, judges, evaluation, and Karam trace normally.
State that the simulated traces are connectivity fixtures and that independent
device verification remains pending. Do not relabel or present them as real
team activity.
