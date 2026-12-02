"""The upload bundle must contain only the service login, never other keys."""

import ast
import zipfile

from scripts.package_shared_mlflow_cloud_tools import FILES, package_cloud_tools


def test_private_cloud_bundle_excludes_unrelated_secrets_and_normalizes_permissions(
    tmp_path,
):
    for name in FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"helper-content\r\n")
    credentials = tmp_path / "output/mlflow-team-credentials/azure-rag-api.env"
    credentials.parent.mkdir(parents=True)
    values = {
        "MLFLOW_TRACKING_URI": "https://tracking.example.test",
        "MLFLOW_TRACKING_USERNAME": "azure-rag-api",
        "MLFLOW_TRACKING_PASSWORD": "synthetic-service-password",
        "MLFLOW_EXPERIMENT_ID": "2",
        "MLFLOW_EXPERIMENT_NAME": "legal-aid-rag-shared",
        "MLFLOW_TEAM_MEMBER": "Azure RAG API",
        "MLFLOW_EXECUTION_SOURCE": "azure-container-app-api",
        "MLFLOW_ENABLE_ASYNC_TRACE_LOGGING": "false",
        "GROQ_API_KEY": "never-package-provider-key",
        "ADMIN_PASSWORD": "never-package-admin-password",
    }
    credentials.write_text(
        "".join(f"{key}={value!r}\n" for key, value in values.items()), encoding="utf-8"
    )
    report = package_cloud_tools(tmp_path)
    with zipfile.ZipFile(report["path"]) as archive:
        assert set(archive.namelist()) == {*FILES, "azure-rag-api.env"}
        contents = b"".join(archive.read(name) for name in archive.namelist())
        assert b"never-package-provider-key" not in contents
        assert b"never-package-admin-password" not in contents
        assert b"\r\n" not in contents
        assert archive.getinfo("azure-rag-api.env").external_attr >> 16 & 0o777 == 0o600
        uploaded = dict(
            (key, ast.literal_eval(value))
            for key, value in (
                line.split("=", 1)
                for line in archive.read("azure-rag-api.env").decode().splitlines()
            )
        )
    assert uploaded["MLFLOW_TRACKING_PASSWORD"] == "synthetic-service-password"
    assert uploaded["MLFLOW_TRACKING_USERNAME"] == "azure-rag-api"
