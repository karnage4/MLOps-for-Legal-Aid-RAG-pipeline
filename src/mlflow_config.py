"""Central MLflow setup for the original Legal-Aid RAG application.

No new environment variable is required. By default MLflow uses a SQLite
database in this project folder. Existing MLFLOW_* variables are respected
when the team later points the app at a shared tracking server.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT = "legal-aid-rag"


def default_tracking_uri() -> str:
    database_path = (PROJECT_ROOT / "mlflow.db").resolve().as_posix()
    return f"sqlite:///{database_path}"


def configure_mlflow():
    """Configure the tracking backend and return the active experiment."""
    if not os.getenv("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri(default_tracking_uri())
        # SQLite trace writes are kept synchronous so a completed root span
        # cannot be read before its children/parent relationship is persisted.
        os.environ.setdefault("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")

    experiment_id = os.getenv("MLFLOW_EXPERIMENT_ID")
    if experiment_id:
        mlflow.set_experiment(experiment_id=experiment_id)
        return mlflow.get_experiment(experiment_id)

    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT)
    return mlflow.set_experiment(experiment_name)


def apply_current_trace_identity() -> None:
    """Attach optional team attribution to the active MLflow trace.

    Values come only from environment configuration so teammates and deployed
    services can identify themselves without changing application code.
    """
    member = os.getenv("MLFLOW_TEAM_MEMBER", "").strip()
    erp = os.getenv("MLFLOW_TEAM_ERP", "").strip()
    execution_source = os.getenv("MLFLOW_EXECUTION_SOURCE", "local").strip()
    tags = {
        key: value
        for key, value in {
            "team.member": member,
            "team.erp": erp,
            "execution.source": execution_source,
        }.items()
        if value
    }
    user = erp or member or None
    if user or tags:
        mlflow.update_current_trace(user=user, tags=tags)


def log_evaluation_summary(
    run_name: str,
    params: Mapping[str, Any],
    summary: Mapping[str, Any],
    tags: Mapping[str, Any] | None = None,
) -> str:
    """Log one offline evaluation/ablation configuration as an MLflow run."""
    configure_mlflow()
    metric_names = (
        "faithfulness_mean",
        "faithfulness_std",
        "relevancy_mean",
        "relevancy_std",
        "avg_retrieval_ms",
        "avg_generation_ms",
        "avg_total_ms",
        "successful_queries",
        "failed_queries",
        "success_rate",
    )
    metrics = {
        key: float(summary[key])
        for key in metric_names
        if key in summary and summary[key] is not None
    }
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(dict(params))
        mlflow.log_metrics(metrics)
        member = os.getenv("MLFLOW_TEAM_MEMBER", "").strip()
        erp = os.getenv("MLFLOW_TEAM_ERP", "").strip()
        execution_source = os.getenv("MLFLOW_EXECUTION_SOURCE", "local").strip()
        mlflow.set_tags(
            {
                "pipeline": "legal-aid-rag",
                "stage": "offline-evaluation",
                **({"team.member": member} if member else {}),
                **({"team.erp": erp} if erp else {}),
                **(
                    {"execution.source": execution_source}
                    if execution_source
                    else {}
                ),
                **dict(tags or {}),
            }
        )
        return run.info.run_id


def mark_best_evaluation_run(run_id: str, selection_reason: str) -> None:
    """Mark exactly one completed evaluation run as the selected best run."""
    configure_mlflow()
    client = mlflow.MlflowClient()
    client.set_tag(run_id, "evaluation.best_run", "true")
    client.set_tag(run_id, "evaluation.selection_reason", selection_reason)
