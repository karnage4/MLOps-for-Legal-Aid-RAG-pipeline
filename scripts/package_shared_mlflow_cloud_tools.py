"""Package Cloud Shell helpers and only the dedicated API login, never .env."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

from dotenv import dotenv_values


ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "deploy/azure/connect-shared-mlflow.sh",
    "deploy/azure/backup-shared-mlflow.sh",
    "scripts/encrypt_mlflow_recovery.py",
    "AZURE_SHARED_MLFLOW_TEAM_GUIDE.md",
)
SERVICE_KEYS = (
    "MLFLOW_TRACKING_URI",
    "MLFLOW_TRACKING_USERNAME",
    "MLFLOW_TRACKING_PASSWORD",
    "MLFLOW_EXPERIMENT_ID",
    "MLFLOW_EXPERIMENT_NAME",
    "MLFLOW_TEAM_MEMBER",
    "MLFLOW_EXECUTION_SOURCE",
    "MLFLOW_ENABLE_ASYNC_TRACE_LOGGING",
)


def package_cloud_tools(root: Path = ROOT) -> dict:
    service = dotenv_values(
        root / "output/mlflow-team-credentials/azure-rag-api.env", interpolate=False
    )
    if service.get("MLFLOW_TRACKING_USERNAME") != "azure-rag-api":
        raise ValueError("Provision the dedicated non-admin API login first")
    if not service.get("MLFLOW_TRACKING_PASSWORD"):
        raise ValueError("The API credential file is missing its password")
    credential_lines = []
    for key in SERVICE_KEYS:
        value = service[key].replace("\\", "\\\\").replace("'", "\\'")
        credential_lines.append(f"{key}='{value}'\n")
    destination = root / "output/shared-mlflow-postdeployment/cloud-shell-private.zip"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        items = [(name, (root / name).read_bytes()) for name in FILES]
        items.append(("azure-rag-api.env", "".join(credential_lines).encode()))
        for name, data in items:
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100600 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data.replace(b"\r\n", b"\n"))
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Cloud Shell archive verification failed")
    report = {
        "path": str(destination),
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "files": [*FILES, "azure-rag-api.env"],
        "contains_service_credentials": True,
        "excludes": [".env", "personal accounts", "admin recovery", "provider keys"],
    }
    (destination.parent / "cloud-shell-package-manifest.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    print(json.dumps(package_cloud_tools(), indent=2))
