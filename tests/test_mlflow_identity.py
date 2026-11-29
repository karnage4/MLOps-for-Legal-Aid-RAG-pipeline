"""Tests for shared-MLflow team attribution."""

from unittest.mock import patch

from src import mlflow_config


def test_trace_identity_uses_member_erp_and_source(monkeypatch):
    monkeypatch.setenv("MLFLOW_TEAM_MEMBER", "Karam Hussain")
    monkeypatch.setenv("MLFLOW_TEAM_ERP", "27857")
    monkeypatch.setenv("MLFLOW_EXECUTION_SOURCE", "local-gradio")

    with patch.object(mlflow_config.mlflow, "update_current_trace") as update:
        mlflow_config.apply_current_trace_identity()

    update.assert_called_once_with(
        user="27857",
        tags={
            "team.member": "Karam Hussain",
            "team.erp": "27857",
            "execution.source": "local-gradio",
        },
    )
    assert mlflow_config.current_mlflow_identity() == (
        "27857",
        {
            "team.member": "Karam Hussain",
            "team.erp": "27857",
            "execution.source": "local-gradio",
        },
    )


def test_trace_identity_omits_empty_optional_values(monkeypatch):
    monkeypatch.delenv("MLFLOW_TEAM_MEMBER", raising=False)
    monkeypatch.delenv("MLFLOW_TEAM_ERP", raising=False)
    monkeypatch.setenv("MLFLOW_EXECUTION_SOURCE", "azure-container-app")

    with patch.object(mlflow_config.mlflow, "update_current_trace") as update:
        mlflow_config.apply_current_trace_identity()

    update.assert_called_once_with(
        user=None,
        tags={"execution.source": "azure-container-app"},
    )
