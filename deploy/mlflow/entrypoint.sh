#!/bin/sh
set -eu

: "${MLFLOW_AUTH_ADMIN_PASSWORD:?MLFLOW_AUTH_ADMIN_PASSWORD must be set}"
: "${MLFLOW_FLASK_SERVER_SECRET_KEY:?MLFLOW_FLASK_SERVER_SECRET_KEY must be set}"

data_dir="${MLFLOW_DATA_DIR:-/mlflow-data}"
port="${PORT:-5000}"
allowed_hosts="${MLFLOW_SERVER_ALLOWED_HOSTS:-*.azurecontainerapps.io,localhost:*}"

mkdir -p "$data_dir/mlruns"

if [ ! -f "$data_dir/mlflow.db" ]; then
    if [ ! -f /seed/mlflow.db ]; then
        echo "No persistent database or staged seed was found; refusing an empty server." >&2
        exit 1
    fi
    echo "Initializing the persistent MLflow volume from the staged snapshot."
    cp /seed/mlflow.db "$data_dir/mlflow.db"
    if [ -d /seed/mlruns ]; then
        cp -a /seed/mlruns/. "$data_dir/mlruns/"
    fi
fi

exec mlflow server \
    --app-name basic-auth \
    --backend-store-uri "sqlite:///$data_dir/mlflow.db" \
    --serve-artifacts \
    --artifacts-destination "$data_dir/mlruns" \
    --host 0.0.0.0 \
    --port "$port" \
    --workers 1 \
    --allowed-hosts "$allowed_hosts"
