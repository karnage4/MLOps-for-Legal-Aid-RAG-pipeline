"""Provision the Groq AI Gateway endpoint and version official online judges.

Run this once after deploying the hardened Azure MLflow image. The provider key
is read from local ``GROQ_API_KEY``, sent only to MLflow's encrypted secret API,
and never printed or committed.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import requests
from dotenv import load_dotenv

from scripts.manage_automatic_judges import manage_automatic_judges
from src.genai_judges import (
    DEFAULT_AUTOMATIC_GATEWAY_ENDPOINT,
    DEFAULT_GROQ_JUDGE_MODEL,
    build_automatic_judges,
    ensure_registered_judges,
)
from src.mlflow_config import configure_mlflow, wait_for_tracking_server


SECRET_NAME = "legal-aid-rag-groq-judge"
MODEL_DEFINITION_NAME = "legal-aid-rag-groq-judge-model"


class GatewayClient:
    def __init__(self, tracking_uri: str, username: str, password: str):
        self.base_url = tracking_uri.rstrip("/")
        self.auth = (username, password)

    def request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        response = requests.request(
            method,
            f"{self.base_url}{path}",
            auth=self.auth,
            timeout=60,
            **kwargs,
        )
        if not response.ok:
            raise RuntimeError(
                f"Gateway API {method} {path} failed with HTTP "
                f"{response.status_code}: {response.text[:500]}"
            )
        return response.json() if response.content else {}

    def list_resource(self, resource: str, response_key: str) -> list[dict[str, Any]]:
        payload = self.request("GET", f"/api/3.0/mlflow/gateway/{resource}/list")
        return list(payload.get(response_key) or [])


def _find(items: list[dict[str, Any]], field: str, value: str) -> dict[str, Any] | None:
    return next((item for item in items if item.get(field) == value), None)


def ensure_gateway(
    client: GatewayClient,
    *,
    api_key: str,
    endpoint_name: str = DEFAULT_AUTOMATIC_GATEWAY_ENDPOINT,
    model_name: str = DEFAULT_GROQ_JUDGE_MODEL,
) -> dict[str, Any]:
    """Create or reuse one encrypted secret, model definition, and endpoint."""
    secrets = client.list_resource("secrets", "secrets")
    secret = _find(secrets, "secret_name", SECRET_NAME)
    if secret is None:
        secret = client.request(
            "POST",
            "/api/3.0/mlflow/gateway/secrets/create",
            json={
                "secret_name": SECRET_NAME,
                "secret_value": {"api_key": api_key},
                "provider": "groq",
                "created_by": "admin",
            },
        )["secret"]
        secret_action = "created"
    else:
        # Keep the connection id stable while making reruns repair a partial
        # setup and rotate the provider key safely. MLflow 3.17 models this
        # protobuf field as a string-to-string map, not a list of entries.
        secret = client.request(
            "POST",
            "/api/3.0/mlflow/gateway/secrets/update",
            json={
                "secret_id": secret["secret_id"],
                "secret_value": {"api_key": api_key},
                "updated_by": "admin",
            },
        )["secret"]
        secret_action = "updated"

    definitions = client.list_resource("model-definitions", "model_definitions")
    definition = _find(definitions, "name", MODEL_DEFINITION_NAME)
    if definition is None:
        definition = client.request(
            "POST",
            "/api/3.0/mlflow/gateway/model-definitions/create",
            json={
                "name": MODEL_DEFINITION_NAME,
                "secret_id": secret["secret_id"],
                "provider": "groq",
                "model_name": model_name,
                "created_by": "admin",
            },
        )["model_definition"]
        definition_action = "created"
    else:
        definition_action = "reused"

    endpoints = client.list_resource("endpoints", "endpoints")
    endpoint = _find(endpoints, "name", endpoint_name)
    if endpoint is None:
        endpoint = client.request(
            "POST",
            "/api/3.0/mlflow/gateway/endpoints/create",
            json={
                "name": endpoint_name,
                "model_configs": [
                    {
                        "model_definition_id": definition["model_definition_id"],
                        "linkage_type": "PRIMARY",
                        "weight": 1.0,
                    }
                ],
                "created_by": "admin",
                "usage_tracking": False,
            },
        )["endpoint"]
        endpoint_action = "created"
    else:
        endpoint_action = "reused"

    return {
        "secret": {"name": SECRET_NAME, "action": secret_action},
        "model_definition": {
            "name": MODEL_DEFINITION_NAME,
            "provider": "groq",
            "model": model_name,
            "action": definition_action,
        },
        "endpoint": {"name": endpoint_name, "action": endpoint_action},
    }


def verify_gateway(client: GatewayClient, endpoint_name: str) -> None:
    """Make one minimal provider call before enabling automatic evaluation."""
    client.request(
        "POST",
        "/gateway/mlflow/v1/chat/completions",
        json={
            "model": endpoint_name,
            "messages": [{"role": "user", "content": "Reply with OK only."}],
            "temperature": 0,
            "max_tokens": 8,
        },
    )


def main() -> None:
    load_dotenv()
    required = {
        name: os.getenv(name, "").strip()
        for name in (
            "MLFLOW_TRACKING_URI",
            "MLFLOW_TRACKING_USERNAME",
            "MLFLOW_TRACKING_PASSWORD",
            "GROQ_API_KEY",
        )
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        print(json.dumps({"status": "error", "missing": missing}, indent=2))
        sys.exit(1)
    if not required["MLFLOW_TRACKING_URI"].startswith("https://"):
        raise RuntimeError("Gateway setup requires the HTTPS shared MLflow server")

    client = GatewayClient(
        required["MLFLOW_TRACKING_URI"],
        required["MLFLOW_TRACKING_USERNAME"],
        required["MLFLOW_TRACKING_PASSWORD"],
    )
    health = wait_for_tracking_server()
    if not health["ok"]:
        raise RuntimeError(f"MLflow /health check failed: {health}")
    gateway = ensure_gateway(client, api_key=required["GROQ_API_KEY"])
    verify_gateway(client, DEFAULT_AUTOMATIC_GATEWAY_ENDPOINT)

    experiment = configure_mlflow()
    registration = ensure_registered_judges(
        experiment=experiment,
        judges=build_automatic_judges(),
    )
    activation = manage_automatic_judges("enable", experiment=experiment)
    print(
        json.dumps(
            {
                "status": "ok",
                "gateway": gateway,
                "gateway_preflight": "passed",
                "registration": registration,
                "activation": activation,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
