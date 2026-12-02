"""Tests for idempotent MLflow AI Gateway provisioning."""

from scripts.setup_automatic_judge_gateway import ensure_gateway


class FakeGatewayClient:
    def __init__(self, *, populated=False):
        self.calls = []
        self.resources = {
            "secrets": (
                [{"secret_id": "secret-1", "secret_name": "legal-aid-rag-groq-judge"}]
                if populated
                else []
            ),
            "model-definitions": (
                [
                    {
                        "model_definition_id": "model-1",
                        "name": "legal-aid-rag-groq-judge-model",
                    }
                ]
                if populated
                else []
            ),
            "endpoints": (
                [{"endpoint_id": "endpoint-1", "name": "legal-aid-rag-groq-judge"}]
                if populated
                else []
            ),
        }

    def list_resource(self, resource, response_key):
        return self.resources[resource]

    def request(self, method, path, **kwargs):
        self.calls.append((method, path, kwargs))
        if path.endswith("secrets/create"):
            return {
                "secret": {
                    "secret_id": "secret-1",
                    "secret_name": "legal-aid-rag-groq-judge",
                }
            }
        if path.endswith("secrets/update"):
            return {
                "secret": {
                    "secret_id": "secret-1",
                    "secret_name": "legal-aid-rag-groq-judge",
                }
            }
        if path.endswith("model-definitions/create"):
            return {
                "model_definition": {
                    "model_definition_id": "model-1",
                    "name": "legal-aid-rag-groq-judge-model",
                }
            }
        if path.endswith("endpoints/create"):
            return {
                "endpoint": {
                    "endpoint_id": "endpoint-1",
                    "name": "legal-aid-rag-groq-judge",
                }
            }
        raise AssertionError(path)


def test_gateway_setup_creates_each_resource_without_exposing_key():
    client = FakeGatewayClient()
    report = ensure_gateway(client, api_key="secret-test-key")

    assert [item[0:2] for item in client.calls] == [
        ("POST", "/api/3.0/mlflow/gateway/secrets/create"),
        ("POST", "/api/3.0/mlflow/gateway/model-definitions/create"),
        ("POST", "/api/3.0/mlflow/gateway/endpoints/create"),
    ]
    assert "secret-test-key" not in str(report)
    assert report["endpoint"]["action"] == "created"


def test_gateway_setup_rotates_secret_and_reuses_other_resources():
    client = FakeGatewayClient(populated=True)
    report = ensure_gateway(client, api_key="secret-test-key")

    assert [item[0:2] for item in client.calls] == [
        ("POST", "/api/3.0/mlflow/gateway/secrets/update")
    ]
    assert report["secret"]["action"] == "updated"
    assert report["model_definition"]["action"] == "reused"
    assert report["endpoint"]["action"] == "reused"
