#!/usr/bin/env bash
# Deploy the authenticated shared MLflow server from Azure Cloud Shell.
#
# First deployment requires a seed directory uploaded/extracted in Cloud Shell:
#   IMAGE=ghcr.io/karnage4/legal-aid-rag-mlflow:sha-<full-git-sha> \
#   LOCATION=<allowed-region> SEED_DIR="$HOME/mlflow-seed" \
#   bash deploy/azure/deploy-mlflow-containerapp.sh
set -euo pipefail

RESOURCE_GROUP="${RESOURCE_GROUP:-legal-aid-rag-rg}"
ENVIRONMENT="${ENVIRONMENT:-legal-aid-rag-env}"
APP_NAME="${APP_NAME:-legal-aid-rag-mlflow}"
LOCATION="${LOCATION:-}"
IMAGE="${IMAGE:-}"
SEED_DIR="${SEED_DIR:-}"
SHARE_NAME="${SHARE_NAME:-mlflowdata}"
MOUNT_NAME="${MOUNT_NAME:-mlflowstorage}"

if [[ -z "$IMAGE" || -z "$LOCATION" ]]; then
  echo "Set IMAGE and LOCATION before running this script." >&2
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

if ! az containerapp env show --name "$ENVIRONMENT" \
    --resource-group "$RESOURCE_GROUP" --output none 2>/dev/null; then
  az containerapp env create --name "$ENVIRONMENT" \
    --resource-group "$RESOURCE_GROUP" --location "$LOCATION" --output none
fi

subscription_id="$(az account show --query id --output tsv)"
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
az containerapp env storage set --name "$ENVIRONMENT" \
  --resource-group "$RESOURCE_GROUP" --storage-name "$MOUNT_NAME" \
  --storage-type AzureFile --access-mode ReadWrite \
  --azure-file-account-name "$storage_account" \
  --azure-file-account-key "$storage_key" \
  --azure-file-share-name "$SHARE_NAME" --output none

if [[ -n "$SEED_DIR" ]]; then
  echo "Uploading the MLflow snapshot to Azure Files..."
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
read -r -s -p "Groq API key for automatic MLflow judges: " groq_api_key; echo
if (( ${#groq_api_key} < 20 )); then
  echo "Groq API key is missing or unexpectedly short." >&2
  exit 1
fi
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
temp_yaml="$(mktemp)"
trap 'rm -f "$temp_yaml"; unset admin_password groq_api_key flask_secret crypto_kek storage_key' EXIT

cat >"$temp_yaml" <<YAML
location: $LOCATION
name: $APP_NAME
properties:
  managedEnvironmentId: $environment_id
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
          - name: MLFLOW_SERVER_ALLOWED_HOSTS
            value: "*.azurecontainerapps.io,localhost:*"
          - name: PORT
            value: "5000"
        resources:
          cpu: 0.5
          memory: 1Gi
        volumeMounts:
          - volumeName: mlflowdata
            mountPath: /mlflow-data
    scale:
      minReplicas: 1
      maxReplicas: 1
    volumes:
      - name: mlflowdata
        storageType: AzureFile
        storageName: $MOUNT_NAME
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
    exit 0
  fi
  sleep 10
done

echo "MLflow did not become healthy. Inspect Container Apps logs." >&2
exit 1
