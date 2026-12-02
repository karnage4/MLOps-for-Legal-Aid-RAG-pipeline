#!/usr/bin/env bash
# Azure Cloud Shell Bash: stop writers, snapshot the entire share, verify both
# SQLite databases, and keep an authenticated encrypted copy of recovery secrets.
# Run AFTER public trace and automatic-assessment evidence has been captured.
set +x
set -euo pipefail
umask 077

RESOURCE_GROUP="${RESOURCE_GROUP:-legal-aid-rag-rg}"
API_APP="${API_APP:-legal-aid-rag-api}"
MLFLOW_APP="${MLFLOW_APP:-legal-aid-rag-mlflow}"
ENVIRONMENT="${ENVIRONMENT:-legal-aid-rag-mlflow-env}"
MOUNT_NAME="${MOUNT_NAME:-mlflowstorage}"
API_VERSION="2025-07-01"
SCALE_TO_ZERO="${SCALE_TO_ZERO:-0}"
[[ "$SCALE_TO_ZERO" == 0 || "$SCALE_TO_ZERO" == 1 ]] || exit 1
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
encrypt_script="$script_dir/../../scripts/encrypt_mlflow_recovery.py"
command -v az >/dev/null
python3 -c 'from cryptography.hazmat.primitives.ciphers.aead import AESGCM' || {
  echo "Install cryptography for python3 before retrying; no app was stopped." >&2
  exit 1
}
subscription_id="$(az account show --query id -o tsv)"
storage_account="$(az containerapp env storage show -n "$ENVIRONMENT" -g "$RESOURCE_GROUP" --storage-name "$MOUNT_NAME" --query properties.azureFile.accountName -o tsv)"
share_name="$(az containerapp env storage show -n "$ENVIRONMENT" -g "$RESOURCE_GROUP" --storage-name "$MOUNT_NAME" --query properties.azureFile.shareName -o tsv)"
[[ -n "$storage_account" && "$storage_account" != None && -n "$share_name" && "$share_name" != None ]] || exit 1
mount_volume="$(az containerapp show -n "$MLFLOW_APP" -g "$RESOURCE_GROUP" --query 'properties.template.containers[0].volumeMounts[?mountPath==`/mlflow-data`].volumeName|[0]' -o tsv)"
[[ "$mount_volume" =~ ^[a-zA-Z0-9-]+$ ]] || { echo "Missing /mlflow-data mount; no app was stopped." >&2; exit 1; }
mounted_storage="$(az containerapp show -n "$MLFLOW_APP" -g "$RESOURCE_GROUP" --query "properties.template.volumes[?name=='$mount_volume' && storageType=='AzureFile'].storageName|[0]" -o tsv)"
[[ "$mounted_storage" == "$MOUNT_NAME" ]] || {
  echo "Persistent MLflow mount differs from the expected deployment; no app was stopped." >&2
  exit 1
}
storage_key="$(az storage account keys list -n "$storage_account" -g "$RESOURCE_GROUP" --query '[0].value' -o tsv)"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
destination="${BACKUP_ROOT:-$HOME/mlflow-postdeployment-backups}/$stamp"
mkdir -p "$destination/shared-data"
private_tmp="$(mktemp -d)"
restart_apps=()

app_operation() {
  az rest --method post --url "https://management.azure.com/subscriptions/$subscription_id/resourceGroups/$RESOURCE_GROUP/providers/Microsoft.App/containerApps/$1/$2?api-version=$API_VERSION" --output none
}
wait_stopped() {
  local app="$1" status
  for _ in $(seq 1 60); do
    status="$(az containerapp show -n "$app" -g "$RESOURCE_GROUP" --query properties.runningStatus -o tsv)"
    [[ "$status" != Stopped ]] || return 0
    sleep 5
  done
  echo "$app did not fully stop; refusing a live snapshot." >&2
  return 1
}
wait_running() {
  local app="$1" status
  for _ in $(seq 1 60); do
    status="$(az containerapp show -n "$app" -g "$RESOURCE_GROUP" --query properties.runningStatus -o tsv)"
    case "$status" in Running|Ready) return 0 ;; esac
    sleep 5
  done
  echo "$app did not resume; inspect it in Azure Portal." >&2
  return 1
}
cleanup() {
  local result=$? app
  trap - EXIT
  set +e
  for app in "${restart_apps[@]}"; do
    echo "Restoring $app to its running state..."
    app_operation "$app" start || result=1
    wait_running "$app" || result=1
  done
  rm -f -- "$private_tmp/api.json" "$private_tmp/mlflow.json" "$private_tmp/api-secrets.json" "$private_tmp/mlflow-secrets.json" "$private_tmp/recovery.json"
  rmdir -- "$private_tmp"
  unset storage_key
  exit "$result"
}
trap cleanup EXIT

# App configuration and secret values stay private and are encrypted before
# downtime. The public manifest below contains only allow-listed metadata.
az containerapp show -n "$API_APP" -g "$RESOURCE_GROUP" -o json >"$private_tmp/api.json"
az containerapp show -n "$MLFLOW_APP" -g "$RESOURCE_GROUP" -o json >"$private_tmp/mlflow.json"
az containerapp secret list -n "$API_APP" -g "$RESOURCE_GROUP" --show-values -o json >"$private_tmp/api-secrets.json"
az containerapp secret list -n "$MLFLOW_APP" -g "$RESOURCE_GROUP" --show-values -o json >"$private_tmp/mlflow-secrets.json"
python3 - "$private_tmp" "$ENVIRONMENT" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
data = {name: json.loads((p / (name + ".json")).read_text()) for name in ("api", "mlflow", "api-secrets", "mlflow-secrets")}
secrets = {s["name"]: s for s in data["mlflow-secrets"]}
assert secrets.get("mlflow-crypto-kek", {}).get("value"), "Stable MLflow encryption passphrase is missing; no app was stopped"
assert secrets.get("mlflow-flask-secret", {}).get("value"), "Stable Flask secret is missing; no app was stopped"
env_id = data["mlflow"]["properties"].get("environmentId") or data["mlflow"]["properties"].get("managedEnvironmentId", "")
assert env_id.lower().endswith("/managedenvironments/" + sys.argv[2].lower()), "MLflow environment differs from the selected storage environment; no app was stopped"
data["environment_id"] = env_id
(p / "recovery.json").write_text(json.dumps(data), encoding="utf-8")
PY
python3 "$encrypt_script" "$private_tmp/recovery.json" "$destination/recovery-secrets.json.enc"

for app in "$API_APP" "$MLFLOW_APP"; do
  state="$(az containerapp show -n "$app" -g "$RESOURCE_GROUP" --query properties.runningStatus -o tsv)"
  if [[ "$state" != Stopped ]]; then
    restart_apps=("$app" "${restart_apps[@]}")
    echo "Stopping $app to prevent writes during the snapshot..."
    app_operation "$app" stop
  fi
  wait_stopped "$app"
done

snapshot="$(az storage share snapshot --name "$share_name" --account-name "$storage_account" --account-key "$storage_key" --query snapshot -o tsv)"
[[ -n "$snapshot" && "$snapshot" != None ]] || { echo "Azure did not return a snapshot ID." >&2; exit 1; }
# The snapshot is immutable: restart MLflow, then the API before downloading.
for app in "${restart_apps[@]}"; do
  echo "Starting $app after the consistent share snapshot..."
  app_operation "$app" start
done
for app in "${restart_apps[@]}"; do wait_running "$app"; done
restart_apps=()
az storage file download-batch --source "$share_name" --destination "$destination/shared-data" \
  --snapshot "$snapshot" --account-name "$storage_account" --account-key "$storage_key" \
  --no-progress --output none
python3 - "$destination" "$private_tmp" "$storage_account" "$share_name" "$snapshot" <<'PY'
import hashlib, json, sqlite3, sys
from datetime import datetime, timezone
from pathlib import Path
dest, private = Path(sys.argv[1]), Path(sys.argv[2])
databases = []
for name in ("mlflow.db", "basic_auth.db"):
    path = dest / "shared-data" / name
    assert path.is_file(), f"Snapshot did not contain {name}"
    with sqlite3.connect(path) as db:
        integrity = db.execute("PRAGMA integrity_check").fetchall()
    assert integrity == [("ok",)], f"{name} integrity check failed: {integrity}"
    databases.append({"name": name, "integrity": "ok", "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size})
apps = []
for name in ("api", "mlflow"):
    app = json.loads((private / (name + ".json")).read_text())
    props = app["properties"]
    apps.append({"name": app["name"], "image": props["template"]["containers"][0]["image"], "revision": props.get("latestReadyRevisionName"), "scale": props["template"].get("scale"), "secret_names": [s["name"] for s in props.get("configuration", {}).get("secrets", [])]})
checksums = {str(p.relative_to(dest / "shared-data")): hashlib.sha256(p.read_bytes()).hexdigest() for p in (dest / "shared-data").rglob("*") if p.is_file()}
(dest / "shared-data-sha256.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")
manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "storage_account": sys.argv[3], "share": sys.argv[4], "snapshot": sys.argv[5], "scope": "entire Azure Files share including both databases and artifacts, also downloaded to shared-data", "downloaded_files": len(checksums), "databases": databases, "apps": apps, "recovery_bundle": "recovery-secrets.json.enc", "recovery_sha256": hashlib.sha256((dest / "recovery-secrets.json.enc").read_bytes()).hexdigest(), "limitation": "The Azure share snapshot remains in its storage account. Download this backup directory and keep its recovery passphrase separately."}
(dest / "backup-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(json.dumps(manifest, indent=2))
PY
if [[ "$SCALE_TO_ZERO" == 1 ]]; then
  az containerapp update -n "$MLFLOW_APP" -g "$RESOURCE_GROUP" --min-replicas 0 --output none
fi
echo "Verified cloud backup: $destination"
echo "Download the backup directory and preserve the Azure Files snapshot. Keep the recovery passphrase separately."
