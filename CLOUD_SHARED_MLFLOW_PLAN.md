# Cloud Shared MLflow Plan

## Objective

Move the verified local MLflow state to an authenticated Azure Container Apps
service so all three members can log traces without depending on the host
laptop or Tailscale. The Tailnet test remains useful as a fallback diagnostic,
but it is no longer on the critical path.

## Architecture

```text
team clients --HTTPS + basic auth--> Azure Container Apps (MLflow 3.17.2)
                                         |
                                         +--> Azure Files /mlflow-data
                                              |- mlflow.db
                                              |- basic_auth.db
                                              `- mlruns/
```

This iteration intentionally uses one replica and SQLite because it must
preserve the current database exactly and serves only three students. Azure
Files supplies persistence across container revisions. PostgreSQL plus Blob
Storage is the appropriate later upgrade for concurrent or production-scale
use; it is not required to prove this milestone workflow.

## Security constraints

- MLflow runs with its built-in `basic-auth` application.
- The admin password and Flask CSRF secret are Azure Container Apps secrets.
- The public endpoint accepts only `*.azurecontainerapps.io` Host headers.
- Clients use `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` from
  their local `.env`; credentials are never committed.
- At most one replica runs because the backend is SQLite. To save Azure for
  Students credit it scales to zero about five minutes after the last request
  and wakes on the next one (`MIN_REPLICAS=1` or `--min-replicas 1` keeps it
  always on for demos and automatic-judging sessions).

## State preservation

`scripts/stage_mlflow_cloud_seed.py` uses SQLite's online backup API, so the
currently running private server does not need to be stopped. It writes only to
`deploy/mlflow/seed/`, which is ignored by Git. The seed can be included in a
local image build or packaged and uploaded directly to Azure Files. The GitHub
Actions image intentionally contains no project data; it refuses to start
against an empty mount, preventing accidental creation of a blank server.

The historical experiment contains Windows file artifact URIs. Its traces,
runs, metrics, datasets, and judges remain visible because they live in the
database, but some old run-artifact links may remain host-specific. New shared
experiment artifacts use the MLflow artifact proxy and are portable.

## Execution phases

- [x] Preserve and verify the private host baseline.
- [x] Add an authenticated, seedable MLflow image definition.
- [x] Stage the latest consistent database/artifact seed.
- [x] Build the generic image in GitHub Actions and publish it to GHCR.
- [x] Verify that Azure can pull the public image without registry credentials.
- [x] Create Azure Files storage and deploy one Container Apps replica.
- [x] Verify health and authentication on the deployed shared server.
- [x] Create and verify separate non-admin accounts for all three members.
- [x] Verify Aadesh's own-device connectivity and real RAG query.
- [x] Verify server-side automatic assessments on Aadesh's live query.
- [ ] Complete Karam and Rayyan's own-device real query checks.
- [ ] Record one smoke trace and one real RAG trace from each member.
- [ ] Connect the public Azure RAG API and verify its shared trace.
- [ ] Capture final evidence and create a post-deployment backup.

## Acceptance criteria

The cloud phase is complete only when the HTTPS URL requires authentication,
the readiness audit passes against it, the historical and shared experiments
are visible, and a trace written from a different device appears with that
member's ERP and `test.simulated=false`.

First-time deployment and per-member client instructions are maintained in
`AZURE_SHARED_MLFLOW_TEAM_GUIDE.md`.

## Published image proof

GitHub Actions run `46509331577` completed successfully for commit
`cbee20e99eb5c0955a42415d68764576dc3d5c95`. An anonymous registry read
resolved the Linux/AMD64 image manifest at digest
`sha256:76e96c77323737de69aedeeb09ae59f95ec0907aa5faa999bf0c463775bea9ce`.
The immutable deployment tag is
`ghcr.io/karnage4/legal-aid-rag-mlflow:sha-cbee20e99eb5c0955a42415d68764576dc3d5c95`.
