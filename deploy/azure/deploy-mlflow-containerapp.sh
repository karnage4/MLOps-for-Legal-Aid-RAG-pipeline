#!/usr/bin/env bash
# Deploy the authenticated shared MLflow server from Azure Cloud Shell.
#
# First deployment requires a seed directory uploaded/extracted in Cloud Shell:
#   IMAGE=ghcr.io/karnage4/legal-aid-rag-mlflow:sha-<full-git-sha> \
#   LOCATION=<allowed-region> SEED_DIR="$HOME/mlflow-seed" \
#   bash deploy/azure/deploy-mlflow-containerapp.sh
#
# Scaling: by default the server sleeps (scales to zero) about five minutes
# after its last request, so an idle server uses no compute from the Azure for
# Students credit; the next request wakes it in roughly a minute and the data
# stays on Azure Files. MIN_REPLICAS=1 keeps it always on (for a demo or a long
# automatic-judging session); it never runs more than one replica (SQLite).
#
# Environment: MLflow gets its own environment in WorkloadProfiles mode. The
# API's environment (legal-aid-rag-env) is an Azure Container Apps "Express"
# environment, and Express cannot mount Azure Files, so SQLite would not
# persist there. The script checks the mode and the storage registration
# before it uploads data or creates the app, and stops cleanly otherwise.
set -euo pipefail

RESOURCE_GROUP="${RESOURCE_GROUP:-legal-aid-rag-rg}"
ENVIRONMENT="${ENVIRONMENT:-legal-aid-rag-mlflow-env}"
APP_NAME="${APP_NAME:-legal-aid-rag-mlflow}"
LOCATION="${LOCATION:-}"
IMAGE="${IMAGE:-}"
SEED_DIR="${SEED_DIR:-}"
SHARE_NAME="${SHARE_NAME:-mlflowdata}"
MOUNT_NAME="${MOUNT_NAME:-mlflowstorage}"
MIN_REPLICAS="${MIN_REPLICAS:-0}"
# SQLite on an Azure Files (SMB) mount fails with "database is locked" unless
# byte-range locks stay local to the container (nobrl). That is safe here
# because at most one replica, with one MLflow server, ever uses the share.
# SMB files otherwise appear owned by root, and MLflow (which runs as the
# image's non-root "mlflow" user, uid 10001) chmods every uploaded artifact,
# so trace and run artifact uploads failed with HTTP 500 (EPERM) while
# database writes still worked. uid/gid make the share's files the server's.
MLFLOW_UID="${MLFLOW_UID:-10001}"
MOUNT_OPTIONS="${MOUNT_OPTIONS:-uid=$MLFLOW_UID,gid=$MLFLOW_UID,nobrl}"
# MLflow 3.17's default (Huey) job engine starts one consumer process per job
# type (six) plus a periodic-task consumer and a runner, each about 225 MB, so
# the replica was OOM-killed (exit 137) at 1 GiB. The "executor" engine runs
# one scheduler and a short-lived subprocess per job; the periodic online-
# scoring scheduler still runs. Resources only cost while the app is awake.
JOB_EXECUTION_ENGINE="${JOB_EXECUTION_ENGINE:-executor}"
CPU="${CPU:-1.0}"
MEMORY="${MEMORY:-2Gi}"

# Cleans pasted keys (quotes, NAME= prefixes) and checks their prefix.
source "$(dirname "${BASH_SOURCE[0]}")/read-key.sh"

if [[ -z "$IMAGE" || -z "$LOCATION" ]]; then
  echo "Set IMAGE and LOCATION before running this script." >&2
  exit 1
fi
if [[ "$MIN_REPLICAS" != 0 && "$MIN_REPLICAS" != 1 ]]; then
  echo "MIN_REPLICAS must be 0 (sleep when idle) or 1 (always on)." >&2
  exit 1
fi
if [[ -n "$SEED_DIR" && ! -f "$SEED_DIR/mlflow.db" ]]; then
  echo "SEED_DIR must contain mlflow.db and mlruns/." >&2
  exit 1
fi

az extension add --name containerapp --upgrade --only-show-errors
az provider register --namespace Microsoft.App --wait
az provider register --namespace Microsoft.Storage --wait
az group create --name "$RESOURCE_GROUP" --location "$LOCATION" --output none

subscription_id="$(az account show --query id --output tsv)"

# Azure creates an "Express" environment unless the request sets
# properties.environmentMode, even with a Consumption workload profile, and
# `az containerapp env create` does not send that property. Express cannot
# mount Azure Files, so the environment is created, or converted while it holds
# no other apps, through the ARM API with environmentMode=WorkloadProfiles.
ENV_API_VERSION="${ENV_API_VERSION:-2025-10-02-preview}"
env_url="https://management.azure.com/subscriptions/$subscription_id/resourceGroups/$RESOURCE_GROUP/providers/Microsoft.App/managedEnvironments/$ENVIRONMENT?api-version=$ENV_API_VERSION"

env_property() {
  az rest --method get --url "$env_url" --query "properties.$1" \
    --output tsv 2>/dev/null || true
}

ENV_WAIT_MINUTES="${ENV_WAIT_MINUTES:-20}"

wait_for_environment() {
  local state="" attempt
  local attempts=$(( ENV_WAIT_MINUTES * 6 ))
  for attempt in $(seq 1 "$attempts"); do
    state="$(env_property provisioningState)"
    case "$state" in
      Succeeded) return 0 ;;
      Failed | Canceled)
        echo "Environment $ENVIRONMENT provisioning ended as $state." >&2
        return 1 ;;
    esac
    if (( attempt % 3 == 1 )); then
      echo "  waiting for Azure: environment state is '${state:-not reported}' ($(( (attempt - 1) * 10 )) s of up to $(( attempts * 10 )) s)..."
    fi
    sleep 10
  done
  echo "Environment $ENVIRONMENT was still '$state' after $ENV_WAIT_MINUTES minutes." >&2
  return 1
}

if ! az containerapp env show --name "$ENVIRONMENT" \
    --resource-group "$RESOURCE_GROUP" --output none 2>/dev/null; then
  echo "Creating the storage-capable environment $ENVIRONMENT (a few minutes)..."
  az rest --method put --url "$env_url" --output none --body "$(printf \
    '{"location":"%s","properties":{"environmentMode":"WorkloadProfiles","workloadProfiles":[{"name":"Consumption","workloadProfileType":"Consumption"}]}}' \
    "$LOCATION")"
  wait_for_environment
fi

if [[ "$(env_property environmentMode)" == "Express" ]]; then
  other_apps="$(az containerapp list --resource-group "$RESOURCE_GROUP" \
    --environment "$ENVIRONMENT" --query "[?name!='$APP_NAME'].name" \
    --output tsv 2>/dev/null || true)"
  if [[ -n "$other_apps" ]]; then
    echo "Environment $ENVIRONMENT is in Express mode and also hosts: $other_apps" >&2
    echo "It will not be converted. Use the default ENVIRONMENT (legal-aid-rag-mlflow-env)." >&2
    exit 1
  fi
  echo "Environment $ENVIRONMENT is in Express mode; switching it to WorkloadProfiles..."
  az rest --method patch --url "$env_url" --output none \
    --body '{"properties":{"environmentMode":"WorkloadProfiles"}}' || true
  wait_for_environment || true
fi
env_mode="$(env_property environmentMode)"
echo "Environment $ENVIRONMENT mode: ${env_mode:-not reported}"
if [[ "$env_mode" == "Express" ]]; then
  echo "Azure kept $ENVIRONMENT in Express mode, which cannot mount Azure Files." >&2
  echo "Stopped before uploading data or creating the app. If the environment holds" >&2
  echo "no apps, delete it and rerun; it is then recreated in WorkloadProfiles mode:" >&2
  echo "  az containerapp env delete -n $ENVIRONMENT -g $RESOURCE_GROUP --yes" >&2
  exit 1
fi
# A conversion can keep the environment "Updating" after the mode has
# changed; storage cannot be registered until it has finished.
if [[ "$(env_property provisioningState)" != "Succeeded" ]]; then
  echo "Waiting for $ENVIRONMENT to finish updating before adding storage..."
  if ! wait_for_environment; then
    echo "Rerun this script once the environment reports Succeeded; nothing was uploaded." >&2
    exit 1
  fi
fi

suffix="$(printf '%s' "$subscription_id" | sha256sum | cut -c1-8)"
storage_account="${STORAGE_ACCOUNT:-legalaidmlf${suffix}}"

if ! az storage account show --name "$storage_account" \
    --resource-group "$RESOURCE_GROUP" --output none 2>/dev/null; then
  az storage account create --name "$storage_account" \
    --resource-group "$RESOURCE_GROUP" --location "$LOCATION" \
    --kind StorageV2 --sku Standard_LRS --output none
fi
storage_key="$(az storage account keys list --account-name "$storage_account" \
  --resource-group "$RESOURCE_GROUP" --query '[0].value' --output tsv)"
az storage share create --name "$SHARE_NAME" --account-name "$storage_account" \
  --account-key "$storage_key" --quota 5 --output none
if ! storage_output="$(az containerapp env storage set --name "$ENVIRONMENT" \
    --resource-group "$RESOURCE_GROUP" --storage-name "$MOUNT_NAME" \
    --storage-type AzureFile --access-mode ReadWrite \
    --azure-file-account-name "$storage_account" \
    --azure-file-account-key "$storage_key" \
    --azure-file-share-name "$SHARE_NAME" --output none 2>&1)"; then
  storage_output="${storage_output//"$storage_key"/<storage-key>}"
  if grep -q "ExpressEnvironmentResourceNotSupported" <<<"$storage_output"; then
    echo "Environment $ENVIRONMENT is an Azure Container Apps Express environment," >&2
    echo "which cannot mount Azure Files, so MLflow's database would not persist." >&2
    echo "Stopped before uploading data or creating the app. Environment details:" >&2
    az containerapp env show --name "$ENVIRONMENT" --resource-group "$RESOURCE_GROUP" \
      --query "{workloadProfiles: properties.workloadProfiles, kind: kind}" \
      --output json >&2 || true
  else
    echo "$storage_output" >&2
  fi
  exit 1
fi
workload_profiles="$(az containerapp env show --name "$ENVIRONMENT" \
  --resource-group "$RESOURCE_GROUP" \
  --query "properties.workloadProfiles[].name" --output tsv 2>/dev/null || true)"
workload_profile_line=""
if grep -qx "Consumption" <<<"$workload_profiles"; then
  workload_profile_line="  workloadProfileName: Consumption"
fi

if [[ -n "$SEED_DIR" ]]; then
  # Seed ZIPs made on Windows can extract with unreadable directory modes.
  chmod -R u+rwX "$SEED_DIR"
  seed_files="$(find "$SEED_DIR" -type f ! -name .gitkeep | wc -l)"
  echo "Uploading the MLflow snapshot ($seed_files files) to Azure Files..."
  az storage file upload-batch --account-name "$storage_account" \
    --account-key "$storage_key" --destination "$SHARE_NAME" \
    --source "$SEED_DIR" --output none
elif ! az containerapp show --name "$APP_NAME" \
    --resource-group "$RESOURCE_GROUP" --output none 2>/dev/null; then
  echo "First deployment requires SEED_DIR; refusing an empty server." >&2
  exit 1
fi

read -r -s -p "MLflow admin password (at least 12 characters): " admin_password; echo
if (( ${#admin_password} < 12 )); then
  echo "Admin password must be at least 12 characters." >&2
  exit 1
fi
echo "Groq API key for the automatic MLflow judges (the GROQ_API_KEY value):" >&2
groq_api_key="$(read_key GROQ_API_KEY gsk_)"
admin_password_json="$(printf '%s' "$admin_password" \
  | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))')"
groq_api_key_json="$(printf '%s' "$groq_api_key" \
  | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))')"
app_exists=false
if az containerapp show --name "$APP_NAME" \
    --resource-group "$RESOURCE_GROUP" --output none 2>/dev/null; then
  app_exists=true
fi

existing_secret() {
  local secret_name="$1"
  if [[ "$app_exists" != true ]]; then
    return 0
  fi
  az containerapp secret list --name "$APP_NAME" \
    --resource-group "$RESOURCE_GROUP" --show-values \
    --query "[?name=='$secret_name'].value | [0]" --output tsv 2>/dev/null || true
}

# Reuse server cryptographic material across revisions. Rotating the Flask key
# invalidates every browser session; rotating the KEK without an MLflow crypto
# migration makes stored AI Gateway provider credentials unreadable.
flask_secret="$(existing_secret mlflow-flask-secret)"
crypto_kek="$(existing_secret mlflow-crypto-kek)"
[[ -n "$flask_secret" ]] || flask_secret="$(openssl rand -hex 32)"
[[ -n "$crypto_kek" ]] || crypto_kek="$(openssl rand -hex 32)"
environment_id="$(az containerapp env show --name "$ENVIRONMENT" \
  --resource-group "$RESOURCE_GROUP" --query id --output tsv)"
environment_domain="$(az containerapp env show --name "$ENVIRONMENT" \
  --resource-group "$RESOURCE_GROUP" --query properties.defaultDomain --output tsv)"
if [[ -z "$environment_domain" ]]; then
  echo "Could not resolve the Container Apps environment default domain." >&2
  exit 1
fi
public_origin="https://$APP_NAME.$environment_domain"
temp_yaml="$(mktemp)"
trap 'rm -f "$temp_yaml"; unset admin_password groq_api_key flask_secret crypto_kek storage_key' EXIT

cat >"$temp_yaml" <<YAML
location: $LOCATION
name: $APP_NAME
properties:
  managedEnvironmentId: $environment_id
$workload_profile_line
  configuration:
    activeRevisionsMode: Single
    ingress:
      external: true
      allowInsecure: false
      targetPort: 5000
      transport: auto
    secrets:
      - name: mlflow-admin-password
        value: $admin_password_json
      - name: mlflow-flask-secret
        value: "$flask_secret"
      - name: groq-api-key
        value: $groq_api_key_json
      - name: mlflow-crypto-kek
        value: "$crypto_kek"
  template:
    containers:
      - name: mlflow
        image: $IMAGE
        env:
          - name: MLFLOW_AUTH_ADMIN_USERNAME
            value: admin
          - name: MLFLOW_AUTH_ADMIN_PASSWORD
            secretRef: mlflow-admin-password
          # Online scorer subprocesses call this server's authenticated AI
          # Gateway. MLflow's Gateway client reads these standard tracking
          # credentials when constructing its internal Authorization header.
          - name: MLFLOW_TRACKING_USERNAME
            value: admin
          - name: MLFLOW_TRACKING_PASSWORD
            secretRef: mlflow-admin-password
          # The server launcher otherwise gives job workers http://0.0.0.0:5000,
          # whose Host header is intentionally rejected by MLflow's DNS-rebinding
          # protection. Route internal judge calls through loopback explicitly.
          - name: MLFLOW_GATEWAY_URI
            value: "http://127.0.0.1:5000"
          - name: MLFLOW_FLASK_SERVER_SECRET_KEY
            secretRef: mlflow-flask-secret
          - name: GROQ_API_KEY
            secretRef: groq-api-key
          - name: MLFLOW_CRYPTO_KEK_PASSPHRASE
            secretRef: mlflow-crypto-kek
          - name: MLFLOW_AUTH_CONFIG_PATH
            value: "/opt/mlflow/basic_auth.ini"
          - name: MLFLOW_SERVER_ENABLE_JOB_EXECUTION
            value: "true"
          - name: MLFLOW_SERVER_JOB_ENABLE_PERIODIC_TASKS
            value: "true"
          - name: MLFLOW_SERVER_JOB_EXECUTION_ENGINE
            value: "$JOB_EXECUTION_ENGINE"
          - name: MLFLOW_SERVER_ALLOWED_HOSTS
            value: "*.azurecontainerapps.io,localhost:*,127.0.0.1:*"
          # Browser fetch sends Origin on the POST requests used by trace search
          # and overview charts. MLflow 3.17 rejects every non-local Origin unless
          # it is explicitly allowed, so use this app's exact Azure origin only.
          - name: MLFLOW_SERVER_CORS_ALLOWED_ORIGINS
            value: "$public_origin"
          - name: PORT
            value: "5000"
        resources:
          cpu: $CPU
          memory: $MEMORY
        volumeMounts:
          - volumeName: mlflowdata
            mountPath: /mlflow-data
    scale:
      minReplicas: $MIN_REPLICAS
      maxReplicas: 1
      rules:
        - name: http-wake
          http:
            metadata:
              concurrentRequests: "10"
    volumes:
      - name: mlflowdata
        storageType: AzureFile
        storageName: $MOUNT_NAME
        mountOptions: "$MOUNT_OPTIONS"
YAML

if [[ "$app_exists" == true ]]; then
  az containerapp update --name "$APP_NAME" --resource-group "$RESOURCE_GROUP" \
    --yaml "$temp_yaml" --output none
else
  az containerapp create --name "$APP_NAME" --resource-group "$RESOURCE_GROUP" \
    --yaml "$temp_yaml" --output none
fi

fqdn="$(az containerapp show --name "$APP_NAME" --resource-group "$RESOURCE_GROUP" \
  --query properties.configuration.ingress.fqdn --output tsv)"
url="https://$fqdn"
echo "Waiting for authenticated MLflow health at $url ..."
for _ in $(seq 1 36); do
  if curl --fail --silent --show-error --max-time 20 \
      --user "admin:$admin_password" "$url/health" >/dev/null; then
    echo "Shared MLflow is healthy: $url"
    echo "Set MLFLOW_TRACKING_URI=$url on each client."
    if [[ "$MIN_REPLICAS" == 0 ]]; then
      echo "It sleeps about 5 minutes after the last request; the next request wakes it."
      echo "Keep it awake (demo):  az containerapp update -n $APP_NAME -g $RESOURCE_GROUP --min-replicas 1"
      echo "Let it sleep again:    az containerapp update -n $APP_NAME -g $RESOURCE_GROUP --min-replicas 0"
    else
      echo "It is always on (MIN_REPLICAS=1) and uses credit continuously."
    fi
    exit 0
  fi
  sleep 10
done

echo "MLflow did not become healthy. Inspect Container Apps logs." >&2
exit 1
