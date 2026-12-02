"""Provision an experiment-scoped login for the deployed Azure RAG API."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import secrets

from dotenv import dotenv_values

from scripts.setup_shared_mlflow_accounts import (
    AccountClient,
    PERMISSIONS,
    USERS,
    save_credentials,
    verify_login,
)
from src.mlflow_config import PROJECT_ROOT


USERNAME = "azure-rag-api"
DIRECTORY = PROJECT_ROOT / "output" / "mlflow-team-credentials"


def provision(admin_file: Path, *, apply: bool = False) -> dict:
    admin = dotenv_values(admin_file, interpolate=False)
    local = dotenv_values(PROJECT_ROOT / ".env", interpolate=False)
    uri = admin.get("MLFLOW_TRACKING_URI", "").rstrip("/")
    if uri != local.get("MLFLOW_TRACKING_URI", "").rstrip("/"):
        raise ValueError("Admin recovery and local .env must target the same server")
    if not admin.get("MLFLOW_TRACKING_USERNAME") or not admin.get(
        "MLFLOW_TRACKING_PASSWORD"
    ):
        raise ValueError("The admin credentials file is missing its login")
    client = AccountClient(
        uri, admin["MLFLOW_TRACKING_USERNAME"], admin["MLFLOW_TRACKING_PASSWORD"]
    )
    if client.request("GET", USERS + "/current")["user"].get("is_admin") is not True:
        raise RuntimeError("Service account provisioning requires an admin login")
    experiment_name = local.get("MLFLOW_EXPERIMENT_NAME", "legal-aid-rag-shared")
    experiment = client.request(
        "GET",
        "/api/2.0/mlflow/experiments/get-by-name",
        params={"experiment_name": experiment_name},
    )["experiment"]
    experiment_id = str(experiment["experiment_id"])
    users = client.request("GET", USERS + "/list")["users"]
    existing = next((user for user in users if user["username"] == USERNAME), None)
    if existing and existing.get("is_admin") is not False:
        raise RuntimeError(
            "Refusing to reuse an administrator as the API service login"
        )
    if not apply:
        return {"username": USERNAME, "exists": existing is not None, "mode": "status"}

    path = DIRECTORY / f"{USERNAME}.env"
    if existing and not path.is_file():
        raise RuntimeError(
            "Existing API login has no local password; no password was reset"
        )
    if not path.exists():
        save_credentials(
            path,
            {
                "MLFLOW_TRACKING_URI": uri,
                "MLFLOW_TRACKING_USERNAME": USERNAME,
                "MLFLOW_TRACKING_PASSWORD": secrets.token_urlsafe(24),
                "MLFLOW_EXPERIMENT_ID": experiment_id,
                "MLFLOW_EXPERIMENT_NAME": experiment_name,
                "MLFLOW_TEAM_MEMBER": "Azure RAG API",
                "MLFLOW_EXECUTION_SOURCE": "azure-container-app-api",
                "MLFLOW_ENABLE_ASYNC_TRACE_LOGGING": "false",
            },
        )
    credentials = dotenv_values(path, interpolate=False)
    if (
        credentials.get("MLFLOW_TRACKING_URI") != uri
        or credentials.get("MLFLOW_TRACKING_USERNAME") != USERNAME
        or credentials.get("MLFLOW_EXPERIMENT_ID") != experiment_id
        or not credentials.get("MLFLOW_TRACKING_PASSWORD")
    ):
        raise RuntimeError("Saved service credentials do not match this deployment")
    personal = AccountClient(uri, USERNAME, credentials["MLFLOW_TRACKING_PASSWORD"])
    if existing:
        login = personal.request("GET", USERS + "/current")["user"]
        if login.get("username") != USERNAME or login.get("is_admin") is not False:
            raise RuntimeError("Could not verify the existing non-admin API login")
    else:
        created = client.request(
            "POST",
            USERS + "/create",
            json={
                "username": USERNAME,
                "password": credentials["MLFLOW_TRACKING_PASSWORD"],
            },
        )["user"]
        if created.get("is_admin") is not False:
            raise RuntimeError("The API login unexpectedly has admin access")
    client.request(
        "POST",
        PERMISSIONS + "/grant",
        json={
            "username": USERNAME,
            "resource_type": "experiment",
            "resource_id": experiment_id,
            "permission": "EDIT",
        },
    )
    report = verify_login(personal, USERNAME, experiment_id)
    report.update({"experiment_id": experiment_id, "credentials_file": str(path)})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--admin-env-file", type=Path, default=DIRECTORY / "admin-recovery.env"
    )
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    print(json.dumps(provision(args.admin_env_file, apply=args.apply), indent=2))
