#!/usr/bin/env bash
# Run in Azure Cloud Shell Bash. Takes only the dedicated API credentials file.
# Usage: bash deploy/azure/connect-shared-mlflow.sh "$HOME/azure-rag-api.env"
set +x
set -euo pipefail
umask 077

RESOURCE_GROUP="${RESOURCE_GROUP:-legal-aid-rag-rg}"
API_APP="${API_APP:-legal-aid-rag-api}"
MLFLOW_APP="${MLFLOW_APP:-legal-aid-rag-mlflow}"
credentials_file="${1:?Pass the uploaded azure-rag-api.env file}"
command -v az >/dev/null
az account show --output none

# Parse our generated quoted dotenv format without executing it as shell code.
mapfile -t settings < <(python3 - "$credentials_file" <<'PY'
import ast, sys
from pathlib import Path
from urllib.parse import urlsplit
values = {}
for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    if line.strip() and not line.lstrip().startswith("#"):
        key, value = line.split("=", 1)
        values[key] = ast.literal_eval(value)
uri = values["MLFLOW_TRACKING_URI"]
parsed = urlsplit(uri)
assert parsed.scheme == "https" and parsed.hostname and not parsed.username and not parsed.password
assert not parsed.query and not parsed.fragment and parsed.path in ("", "/")
assert values["MLFLOW_TRACKING_USERNAME"] == "azure-rag-api"
assert len(values["MLFLOW_TRACKING_PASSWORD"]) >= 12
for key in ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD", "MLFLOW_EXPERIMENT_ID", "MLFLOW_EXPERIMENT_NAME"):
    value = values[key]
    assert "\n" not in value and "\r" not in value
    print(value)
PY
)
[[ "${#settings[@]}" == 5 ]] || { echo "Invalid credentials file; no Azure changes made." >&2; exit 1; }
tracking_uri="${settings[0]}"
tracking_username="${settings[1]}"
tracking_password="${settings[2]}"
experiment_id="${settings[3]}"
experiment_name="${settings[4]}"
trap 'unset tracking_password settings' EXIT

mode="$(az containerapp show -n "$API_APP" -g "$RESOURCE_GROUP" --query properties.configuration.activeRevisionsMode -o tsv)"
[[ "$mode" == Single ]] || { echo "Expected Single revision mode; inspect traffic before changing the API." >&2; exit 1; }
count="$(az containerapp show -n "$API_APP" -g "$RESOURCE_GROUP" --query 'length(properties.template.containers)' -o tsv)"
[[ "$count" == 1 ]] || { echo "Expected one API container; no Azure changes made." >&2; exit 1; }

echo "Keeping shared MLflow awake while its automatic judges run..."
az containerapp update -n "$MLFLOW_APP" -g "$RESOURCE_GROUP" --min-replicas 1 --output none
echo "Storing the dedicated MLflow password as an API app secret..."
az containerapp secret set -n "$API_APP" -g "$RESOURCE_GROUP" \
  --secrets "shared-mlflow-password=$tracking_password" --output none

update_args=()
[[ -z "${IMAGE:-}" ]] || update_args+=(--image "$IMAGE")
az containerapp update -n "$API_APP" -g "$RESOURCE_GROUP" \
  "${update_args[@]}" \
  --remove-env-vars MLFLOW_TEAM_ERP \
  --set-env-vars \
    "MLFLOW_TRACKING_URI=$tracking_uri" \
    "MLFLOW_TRACKING_USERNAME=$tracking_username" \
    MLFLOW_TRACKING_PASSWORD=secretref:shared-mlflow-password \
    "MLFLOW_EXPERIMENT_ID=$experiment_id" \
    "MLFLOW_EXPERIMENT_NAME=$experiment_name" \
    "MLFLOW_TEAM_MEMBER=Azure RAG API" \
    MLFLOW_EXECUTION_SOURCE=azure-container-app-api \
    MLFLOW_ENABLE_ASYNC_TRACE_LOGGING=false \
  --output none

fqdn="$(az containerapp show -n "$API_APP" -g "$RESOURCE_GROUP" --query properties.configuration.ingress.fqdn -o tsv)"
echo "Waiting for the updated API at https://$fqdn/health ..."
ready=0
for _ in $(seq 1 30); do
  latest_revision="$(az containerapp show -n "$API_APP" -g "$RESOURCE_GROUP" --query properties.latestRevisionName -o tsv)"
  ready_revision="$(az containerapp show -n "$API_APP" -g "$RESOURCE_GROUP" --query properties.latestReadyRevisionName -o tsv)"
  if [[ -n "$latest_revision" && "$latest_revision" == "$ready_revision" ]] && curl --fail --silent --max-time 15 "https://$fqdn/health" >/dev/null; then
    ready=1
    break
  fi
  sleep 10
done
[[ "$ready" == 1 ]] || { echo "API health has not passed; inspect the new revision's logs." >&2; exit 1; }
az containerapp show -n "$API_APP" -g "$RESOURCE_GROUP" \
  --query '{apiUrl:properties.configuration.ingress.fqdn,image:properties.template.containers[0].image,revision:properties.latestReadyRevisionName,mlflowPassword:properties.template.containers[0].env[?name==`MLFLOW_TRACKING_PASSWORD`].secretRef|[0]}' \
  --output json
echo "API connected. Next verify one public /predict request appears in shared MLflow."
