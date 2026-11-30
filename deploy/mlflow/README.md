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

Docker Desktop is not required on the host. Add these GitHub repository secrets:

- `DOCKERHUB_USERNAME`
- `DOCKERHUB_TOKEN` (a Docker Hub access token, not the account password)

Run the **Build shared MLflow image** workflow and keep the Docker Hub
repository public so Azure can pull it without storing another registry token.
The workflow publishes both the chosen tag and the immutable Git commit SHA.

## 3. Deploy through Azure Cloud Shell

After extracting the seed package:

```bash
IMAGE=docker.io/<dockerhub-user>/legal-aid-rag-mlflow:<git-sha> \
LOCATION=<allowed-region> \
SEED_DIR="$HOME/mlflow-seed" \
bash deploy/azure/deploy-mlflow-containerapp.sh
```

The script creates or reuses the existing resource group and Container Apps
environment, provisions an Azure Files share, uploads the seed before starting
the app, stores authentication values as Container Apps secrets, mounts the
share, deploys one replica, and waits for an authenticated `/health` response.

Use the same admin password on later deployments. The Flask secret is rotated
by the deployment script; active browser sessions may need to log in again.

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

Create separate teammate accounts after the first proof; do not send the admin
password in chat or commit it. The MLflow authentication API supports user and
role creation once the server is healthy.

## Known migration limitation

The database preserves all historical traces, runs, datasets, expectations,
and judges. Some old run artifacts have absolute Windows `file:` URIs and may
not download from Linux. New shared-experiment artifacts use the proxied
`mlflow-artifacts:` location and remain portable.
