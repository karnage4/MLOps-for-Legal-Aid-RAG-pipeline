# Authenticated Cloud MLflow Image

This image serves the existing MLflow database and artifacts from a persistent
`/mlflow-data` mount. It enables MLflow's built-in basic-auth application,
requires a CSRF secret, accepts Azure Container Apps hosts, and runs exactly one
worker. It never contains `.env` or API keys.

## 1. Stage and package the current state

From the repository on the host laptop:

```powershell
python -m scripts.stage_mlflow_cloud_seed
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File scripts\package_mlflow_cloud_seed.ps1
```

The untracked package is `output/mlflow-cloud-seed.zip`. Upload it to Azure
Cloud Shell and extract it so the resulting directory contains `mlflow.db` and
`mlruns/` directly.

## 2. Build the generic image

Docker Desktop and additional registry secrets are not required on the host.
Pushing image-related changes to `16-cloud-shared-mlflow` runs **Build shared
MLflow image** using the repository's built-in `GITHUB_TOKEN`. It publishes to:

```text
ghcr.io/karnage4/legal-aid-rag-mlflow:cloud-v1
ghcr.io/karnage4/legal-aid-rag-mlflow:sha-<full-git-sha>
```

The package is publicly readable, so Azure can pull it without storing a
GitHub personal access token. Verify this with an anonymous manifest read after
each repository or package-visibility change. Use the immutable SHA tag for the
actual deployment and rollback.

## 3. Deploy through Azure Cloud Shell

After extracting the seed package:

```bash
IMAGE=ghcr.io/karnage4/legal-aid-rag-mlflow:sha-<full-git-sha> \
LOCATION=<allowed-region> \
SEED_DIR="$HOME/mlflow-seed" \
bash deploy/azure/deploy-mlflow-containerapp.sh
```

The script reuses the existing resource group and creates or reuses its own
Container Apps environment (`legal-aid-rag-mlflow-env`) explicitly in
`WorkloadProfiles` mode, because the API's Express environment cannot mount
Azure Files and Azure makes new environments Express unless
`properties.environmentMode` is set. It verifies the mode and that the
environment accepts the Azure Files mount before uploading anything,
provisions an Azure Files share, uploads the seed before starting
the app, stores authentication values as Container Apps secrets, mounts the
share, deploys at most one replica, and waits for an authenticated `/health`
response.

The replica gets 1 vCPU and 2 GiB and uses MLflow's `executor` job engine
(`MLFLOW_SERVER_JOB_EXECUTION_ENGINE=executor`). MLflow 3.17's default Huey
engine starts a consumer process for each of its six job types plus a periodic
consumer and a runner (about 225 MB each), which got the replica OOM-killed at
1 GiB; the executor engine runs one scheduler and a short-lived subprocess per
judge job, while the periodic online-scoring scheduler still runs. The share is
mounted with `uid=10001,gid=10001,nobrl`. SQLite on Azure Files needs `nobrl`
to avoid `database is locked`. `uid`/`gid` make the share's files belong to the
image's non-root `mlflow` user. Without them the files appear owned by root, and
MLflow's `chmod` of every uploaded artifact fails, so trace and run artifact
uploads return HTTP 500 while database writes still succeed.

The replica sleeps (scales to zero) about five minutes after the last request
and wakes on the next one, to save Azure for Students credit. Set
`MIN_REPLICAS=1` in the deployment command, or run
`az containerapp update -n legal-aid-rag-mlflow -g legal-aid-rag-rg --min-replicas 1`,
to keep it always on for demos or automatic-judging sessions.

Use the same admin password on later deployments. The Flask session secret and
MLflow encryption passphrase are generated once and reused from Azure Container
Apps on later revisions. The authentication database is stored on the mounted
Azure Files volume, so teammate accounts, roles, and browser sessions survive
container restarts and image updates. AI Gateway provider keys are encrypted in
the MLflow database with the stable passphrase.

## 4. Verify from a client

Set these only in the local `.env`:

```env
MLFLOW_TRACKING_URI=https://<app-fqdn>
MLFLOW_TRACKING_USERNAME=admin
MLFLOW_TRACKING_PASSWORD=<admin-password>
MLFLOW_EXPERIMENT_NAME=legal-aid-rag-shared
MLFLOW_TEAM_MEMBER=Karam Hussain
MLFLOW_TEAM_ERP=27857
MLFLOW_EXECUTION_SOURCE=karam-cloud-client
```

Then run:

```powershell
python -m scripts.check_shared_mlflow_readiness
python -m scripts.shared_mlflow_client_smoke
```

Before teammate smoke tests, create and verify separate non-admin accounts:

```powershell
python -m scripts.setup_shared_mlflow_accounts --apply
```

This grants `EDIT` on the shared experiment and saves each member's new login
under the Git-ignored `output/mlflow-team-credentials/` directory. Give each
member only their own credentials. See the
[team guide](../../AZURE_SHARED_MLFLOW_TEAM_GUIDE.md#before-team-testing-create-personal-accounts)
for local account switching and recovery. Keep the admin password private.

## Known migration limitation

The database preserves all historical traces, runs, datasets, expectations,
and judges. Some old run artifacts have absolute Windows `file:` URIs and may
not download from Linux. New shared-experiment artifacts use the proxied
`mlflow-artifacts:` location and remain portable.
