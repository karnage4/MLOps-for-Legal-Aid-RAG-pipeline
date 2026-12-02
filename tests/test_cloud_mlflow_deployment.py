"""Tests for the authenticated cloud MLflow deployment assets."""

import re
import sqlite3
from pathlib import Path

from scripts.stage_mlflow_cloud_seed import stage_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_stage_seed_uses_valid_sqlite_backup_and_copies_artifacts(tmp_path):
    runtime = tmp_path / "runtime"
    artifacts = runtime / "mlruns" / "1"
    artifacts.mkdir(parents=True)
    (artifacts / "proof.txt").write_text("proof", encoding="utf-8")
    with sqlite3.connect(runtime / "mlflow.db") as database:
        database.execute("CREATE TABLE proof (value TEXT)")
        database.execute("INSERT INTO proof VALUES ('preserved')")

    destination = tmp_path / "seed"
    report = stage_seed(runtime, destination)

    with sqlite3.connect(destination / "mlflow.db") as database:
        assert database.execute("SELECT value FROM proof").fetchone()[0] == "preserved"
        assert database.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert (destination / "mlruns" / "1" / "proof.txt").read_text() == "proof"
    assert report["artifact_files"] == 1


def test_cloud_image_requires_auth_and_single_worker():
    dockerfile = (PROJECT_ROOT / "deploy" / "mlflow" / "Dockerfile").read_text()
    entrypoint = (PROJECT_ROOT / "deploy" / "mlflow" / "entrypoint.sh").read_text()

    assert "mlflow[auth]==3.17.2" in (
        PROJECT_ROOT / "deploy" / "mlflow" / "requirements.txt"
    ).read_text()
    assert "USER mlflow" in dockerfile
    assert "MLFLOW_AUTH_ADMIN_PASSWORD must be set" in entrypoint
    assert "MLFLOW_FLASK_SERVER_SECRET_KEY must be set" in entrypoint
    assert "--app-name basic-auth" in entrypoint
    assert '"$data_dir/mlflow.db"' in entrypoint
    assert "--workers 1" in entrypoint
    assert "refusing an empty server" in entrypoint
    assert "COPY --chown=mlflow:mlflow basic_auth.ini" in dockerfile
    assert "MLFLOW_AUTH_CONFIG_PATH=/opt/mlflow/basic_auth.ini" in dockerfile
    dockerignore = (PROJECT_ROOT / "deploy" / "mlflow" / ".dockerignore").read_text()
    assert "!basic_auth.ini" in dockerignore
    auth_config = (PROJECT_ROOT / "deploy" / "mlflow" / "basic_auth.ini").read_text()
    assert "database_uri = sqlite:////mlflow-data/basic_auth.db" in auth_config


def test_azure_deployment_is_persistent_and_single_replica():
    script = (
        PROJECT_ROOT / "deploy" / "azure" / "deploy-mlflow-containerapp.sh"
    ).read_text()

    assert "storageType: AzureFile" in script
    assert "mountPath: /mlflow-data" in script
    # SQLite on Azure Files reports "database is locked" without nobrl, and
    # artifact uploads fail (MLflow chmods them) unless the share's files are
    # owned by the image's non-root user.
    assert (
        'MOUNT_OPTIONS="${MOUNT_OPTIONS:-uid=$MLFLOW_UID,gid=$MLFLOW_UID,nobrl}"'
        in script
    )
    assert 'mountOptions: "$MOUNT_OPTIONS"' in script
    dockerfile = (PROJECT_ROOT / "deploy" / "mlflow" / "Dockerfile").read_text()
    uid = re.search(r'MLFLOW_UID="\$\{MLFLOW_UID:-(\d+)\}"', script).group(1)
    assert f"useradd --create-home --uid {uid} mlflow" in dockerfile
    assert "USER mlflow" in dockerfile
    # The default Huey job engine's per-job-type consumers exceeded 1 GiB.
    assert 'JOB_EXECUTION_ENGINE="${JOB_EXECUTION_ENGINE:-executor}"' in script
    assert "MLFLOW_SERVER_JOB_EXECUTION_ENGINE" in script
    assert 'CPU="${CPU:-1.0}"' in script
    assert 'MEMORY="${MEMORY:-2Gi}"' in script
    assert "maxReplicas: 1" in script
    assert "mlflow-admin-password" in script
    assert "MLFLOW_TRACKING_USERNAME" in script
    assert "MLFLOW_TRACKING_PASSWORD" in script
    assert script.count("secretRef: mlflow-admin-password") == 2
    assert "MLFLOW_GATEWAY_URI" in script
    assert 'value: "http://127.0.0.1:5000"' in script
    assert "*.azurecontainerapps.io,localhost:*,127.0.0.1:*" in script
    assert "properties.defaultDomain" in script
    assert 'public_origin="https://$APP_NAME.$environment_domain"' in script
    assert "MLFLOW_SERVER_CORS_ALLOWED_ORIGINS" in script
    assert 'value: "$public_origin"' in script
    assert "MLFLOW_SERVER_CORS_ALLOWED_ORIGINS=*" not in script
    assert "mlflow-flask-secret" in script
    assert "mlflow-crypto-kek" in script
    assert "MLFLOW_CRYPTO_KEK_PASSPHRASE" in script
    assert "existing_secret mlflow-flask-secret" in script
    assert "First deployment requires SEED_DIR" in script


def test_azure_deployment_sleeps_when_idle_by_default():
    script = (
        PROJECT_ROOT / "deploy" / "azure" / "deploy-mlflow-containerapp.sh"
    ).read_text()

    assert 'MIN_REPLICAS="${MIN_REPLICAS:-0}"' in script
    assert "minReplicas: $MIN_REPLICAS" in script
    assert "minReplicas: 1" not in script
    assert "MIN_REPLICAS must be 0 (sleep when idle) or 1 (always on)" in script
    # An HTTP rule lets a request wake the scaled-to-zero server.
    assert "concurrentRequests" in script
    assert "--min-replicas 1" in script


def test_azure_deployment_uses_a_storage_capable_environment():
    script = (
        PROJECT_ROOT / "deploy" / "azure" / "deploy-mlflow-containerapp.sh"
    ).read_text()

    # The API's Express environment cannot mount Azure Files, and Azure makes a
    # new environment Express unless environmentMode is set explicitly.
    assert 'ENVIRONMENT="${ENVIRONMENT:-legal-aid-rag-mlflow-env}"' in script
    assert '"environmentMode":"WorkloadProfiles"' in script
    assert '"workloadProfileType":"Consumption"' in script
    assert "az rest --method put" in script
    assert "az rest --method patch" in script
    assert "will not be converted" in script  # never converts a shared env
    assert "az containerapp env delete -n $ENVIRONMENT" in script
    assert "ExpressEnvironmentResourceNotSupported" in script
    assert "Stopped before uploading data or creating the app" in script
    assert "workloadProfileName: Consumption" in script
    # The mode and storage checks run before any data upload or app creation.
    upload = script.index("az storage file upload-batch")
    assert script.index("Azure kept $ENVIRONMENT in Express mode") < upload
    assert script.index("ExpressEnvironmentResourceNotSupported") < upload


def test_azure_deployment_cleans_the_pasted_groq_key():
    script = (
        PROJECT_ROOT / "deploy" / "azure" / "deploy-mlflow-containerapp.sh"
    ).read_text()

    assert 'source "$(dirname "${BASH_SOURCE[0]}")/read-key.sh"' in script
    assert "read_key GROQ_API_KEY gsk_" in script
