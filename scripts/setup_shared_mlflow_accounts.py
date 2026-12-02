"""Create personal MLflow logins without printing or rotating passwords.

The default command only reports access. Use --apply to provision the three
team accounts, then --use-local-user aadesh to switch this laptop's .env.
New passwords are saved before API writes under the Git-ignored output folder.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import sys
from typing import Any
from urllib.parse import urlsplit

import requests
from dotenv import dotenv_values, load_dotenv, set_key

from src.mlflow_config import PROJECT_ROOT, wait_for_tracking_server


TEAM = {
    "karam": ("Karam Hussain", "27857"),
    "rayyan": ("Muhammad Rayyan Khan", "28410"),
    "aadesh": ("Aadesh Panjwani", "29303"),
}
USERS = "/api/2.0/mlflow/users"
PERMISSIONS = "/api/3.0/mlflow/users/permissions"


class AccountClient:
    def __init__(self, uri: str, username: str, password: str):
        parsed = urlsplit(uri)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or parsed.path not in ("", "/")
        ):
            raise ValueError("Set MLFLOW_TRACKING_URI to the server's HTTPS root URL")
        self.uri = uri.rstrip("/")
        self.auth = (username, password)

    def request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            response = requests.request(
                method,
                self.uri + path,
                auth=self.auth,
                timeout=60,
                allow_redirects=False,
                **kwargs,
            )
        except requests.RequestException:
            raise RuntimeError(f"MLflow {method} {path}: connection failed") from None
        if not 200 <= response.status_code < 300:
            # Never echo response bodies: auth errors may contain submitted data.
            raise RuntimeError(f"MLflow {method} {path}: HTTP {response.status_code}")
        try:
            return response.json() if response.content else {}
        except ValueError:
            raise RuntimeError(f"MLflow {method} {path}: invalid JSON") from None

    def permission(self, username: str, experiment_id: str) -> dict[str, Any]:
        return self.request(
            "GET",
            PERMISSIONS + "/get",
            params={
                "username": username,
                "resource_type": "experiment",
                "resource_id": experiment_id,
            },
        )


def save_credentials(path: Path, values: dict[str, str]) -> None:
    """Exclusively create a dotenv file and flush it before any remote write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for key, value in values.items():
            escaped = value.replace("\\", "\\\\").replace("'", "\\'")
            stream.write(f"{key}='{escaped}'\n")
        stream.flush()
        os.fsync(stream.fileno())


def credentials_for(
    directory: Path, username: str, uri: str, experiment_name: str
) -> dict[str, str]:
    path = directory / f"{username}.env"
    if not path.exists():
        member, erp = TEAM[username]
        save_credentials(
            path,
            {
                "MLFLOW_TRACKING_URI": uri,
                "MLFLOW_TRACKING_USERNAME": username,
                "MLFLOW_TRACKING_PASSWORD": secrets.token_urlsafe(24),
                "MLFLOW_EXPERIMENT_NAME": experiment_name,
                "MLFLOW_TEAM_MEMBER": member,
                "MLFLOW_TEAM_ERP": erp,
                "MLFLOW_EXECUTION_SOURCE": f"{username}-azure-client",
            },
        )
    values = dict(dotenv_values(path, interpolate=False))
    if (
        values.get("MLFLOW_TRACKING_URI") != uri
        or values.get("MLFLOW_TRACKING_USERNAME") != username
        or not values.get("MLFLOW_TRACKING_PASSWORD")
    ):
        raise RuntimeError(f"Credential file {path} does not match this account/server")
    return values


def verify_login(
    client: AccountClient, username: str, experiment_id: str
) -> dict[str, Any]:
    user = client.request("GET", USERS + "/current")["user"]
    if user.get("username") != username or user.get("is_admin") is not False:
        raise RuntimeError(f"Expected a non-admin login for {username}")
    permission = client.permission(username, experiment_id)
    if permission.get("permission") != "EDIT" or not permission.get("allowed"):
        raise RuntimeError(f"Expected EDIT access for {username} on {experiment_id}")
    experiment = client.request(
        "GET",
        "/api/2.0/mlflow/experiments/get",
        params={"experiment_id": experiment_id},
    )["experiment"]
    if str(experiment.get("experiment_id")) != experiment_id:
        raise RuntimeError(f"Could not read shared experiment as {username}")
    return {"username": username, "is_admin": False, "permission": "EDIT"}


def setup_accounts(
    client: AccountClient,
    *,
    root: Path,
    experiment_name: str,
    apply: bool = False,
    use_local_user: str | None = None,
) -> dict[str, Any]:
    if use_local_user and (not apply or use_local_user not in TEAM):
        raise ValueError("--use-local-user requires --apply and a team username")
    current = client.request("GET", USERS + "/current")["user"]
    experiment = client.request(
        "GET",
        "/api/2.0/mlflow/experiments/get-by-name",
        params={"experiment_name": experiment_name},
    )["experiment"]
    if experiment.get("lifecycle_stage") != "active":
        raise RuntimeError("The shared experiment is not active")
    experiment_id = str(experiment["experiment_id"])
    report = {
        "mode": "apply" if apply else "status",
        "experiment_id": experiment_id,
        "experiment_name": experiment_name,
        "authenticated_as": current["username"],
        "accounts": [],
    }
    if current.get("is_admin") is not True:
        if apply:
            raise RuntimeError("Account provisioning requires an admin login")
        report["current_permission"] = client.permission(
            current["username"], experiment_id
        )
        return report

    users = {
        user["username"]: user
        for user in client.request("GET", USERS + "/list")["users"]
    }
    # Preflight all names before changing any account or generating passwords.
    for username in TEAM:
        if username in users and users[username].get("is_admin") is not False:
            raise RuntimeError(f"Refusing to modify existing admin account {username}")

    directory = root / "output" / "mlflow-team-credentials"
    for username in TEAM:
        if not apply:
            entry = {"username": username, "exists": username in users}
            if username in users:
                entry["permission"] = client.permission(username, experiment_id)
            report["accounts"].append(entry)
            continue

        path = directory / f"{username}.env"
        if username in users and not path.exists():
            raise RuntimeError(
                f"Existing account {username} has no saved local credentials; "
                "its password was left unchanged"
            )
        credentials = credentials_for(directory, username, client.uri, experiment_name)
        personal = AccountClient(
            client.uri, username, credentials["MLFLOW_TRACKING_PASSWORD"]
        )
        if username not in users:
            created = client.request(
                "POST",
                USERS + "/create",
                json={
                    "username": username,
                    "password": credentials["MLFLOW_TRACKING_PASSWORD"],
                },
            )["user"]
            if created.get("is_admin") is not False:
                raise RuntimeError(
                    f"New account {username} unexpectedly has admin access"
                )
        else:
            # Verify the saved password before altering an existing account's access.
            login = personal.request("GET", USERS + "/current")["user"]
            if login.get("username") != username or login.get("is_admin") is not False:
                raise RuntimeError(f"Could not verify existing non-admin {username}")
        client.request(
            "POST",
            PERMISSIONS + "/grant",
            json={
                "username": username,
                "resource_type": "experiment",
                "resource_id": experiment_id,
                "permission": "EDIT",
            },
        )
        entry = verify_login(personal, username, experiment_id)
        entry["action"] = "reused" if username in users else "created"
        entry["credentials_file"] = str(path)
        report["accounts"].append(entry)

    if use_local_user:
        # Preserve only MLflow admin credentials, never a copy of unrelated API keys.
        recovery = directory / "admin-recovery.env"
        admin_values = {
            "MLFLOW_TRACKING_URI": client.uri,
            "MLFLOW_TRACKING_USERNAME": client.auth[0],
            "MLFLOW_TRACKING_PASSWORD": client.auth[1],
        }
        if recovery.exists():
            if dict(dotenv_values(recovery, interpolate=False)) != admin_values:
                raise RuntimeError(
                    "Existing admin recovery file differs; left .env unchanged"
                )
        else:
            save_credentials(recovery, admin_values)
        credentials = credentials_for(
            directory, use_local_user, client.uri, experiment_name
        )
        for key in ("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"):
            set_key(root / ".env", key, credentials[key])
        report["local_username"] = use_local_user
        report["admin_recovery_file"] = str(recovery)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--use-local-user", choices=TEAM)
    args = parser.parse_args()
    if args.use_local_user and not args.apply:
        parser.error("--use-local-user requires --apply")
    load_dotenv(PROJECT_ROOT / ".env")
    try:
        uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
        username = os.getenv("MLFLOW_TRACKING_USERNAME", "").strip()
        password = os.getenv("MLFLOW_TRACKING_PASSWORD", "")
        if not username or not password:
            raise ValueError("MLflow username and password must be configured")
        client = AccountClient(uri, username, password)
        if not wait_for_tracking_server(uri)["ok"]:
            raise RuntimeError("MLflow health check failed")
        report = setup_accounts(
            client,
            root=PROJECT_ROOT,
            experiment_name=os.getenv("MLFLOW_EXPERIMENT_NAME", "legal-aid-rag-shared"),
            apply=args.apply,
            use_local_user=args.use_local_user,
        )
    except (RuntimeError, ValueError, OSError) as error:
        print(f"Account setup failed: {error}", file=sys.stderr)
        raise SystemExit(1) from None
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
