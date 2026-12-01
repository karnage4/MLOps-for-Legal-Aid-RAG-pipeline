"""Central MLflow setup for the original Legal-Aid RAG application.

No new environment variable is required. By default MLflow uses a SQLite
database in this project folder. Existing MLFLOW_* variables are respected
when the team later points the app at a shared tracking server.
"""

from __future__ import annotations

import base64
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping

import mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT = "legal-aid-rag"
# The shared Azure server scales to zero when idle; waking it (image pull,
# Azure Files mount, MLflow start) usually takes well under this.
DEFAULT_WAKE_TIMEOUT_SECONDS = 240.0
_RETRYABLE_HTTP_STATUSES = {408, 429, 500, 502, 503, 504}


def wait_for_tracking_server(
    tracking_uri: str | None = None,
    *,
    timeout: float = DEFAULT_WAKE_TIMEOUT_SECONDS,
    interval: float = 5.0,
    opener: Callable[..., Any] = urllib.request.urlopen,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Wake a scale-to-zero MLflow server and wait until ``/health`` answers.

    Retries connection errors, timeouts, and 408/429/5xx responses (what a
    waking Azure Container App returns) until ``timeout`` seconds pass, then
    raises ``TimeoutError``. Any other HTTP status, such as 401 for wrong
    credentials, is returned at once because waiting cannot fix it. Local
    (non-HTTP) tracking URIs need no wake-up and are reported as skipped.
    """
    uri = (tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "")).strip()
    if not uri.startswith(("http://", "https://")):
        return {"ok": True, "skipped": True, "reason": "not an HTTP tracking server"}

    request = urllib.request.Request(f"{uri.rstrip('/')}/health")
    username = os.getenv("MLFLOW_TRACKING_USERNAME", "").strip()
    password = os.getenv("MLFLOW_TRACKING_PASSWORD", "")
    if username and password:
        token = base64.b64encode(f"{username}:{password}".encode()).decode()
        request.add_header("Authorization", f"Basic {token}")

    started = clock()
    attempts = 0
    last_error = "no attempt made"
    while True:
        attempts += 1
        remaining = timeout - (clock() - started)
        try:
            with opener(request, timeout=max(1.0, min(60.0, remaining))) as response:
                status = response.status
            return {
                "http_status": status,
                "ok": status == 200,
                "attempts": attempts,
                "waited_seconds": round(clock() - started, 1),
            }
        except urllib.error.HTTPError as error:
            if error.code not in _RETRYABLE_HTTP_STATUSES:
                return {
                    "http_status": error.code,
                    "ok": False,
                    "attempts": attempts,
                    "waited_seconds": round(clock() - started, 1),
                }
            last_error = f"HTTP {error.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            last_error = str(getattr(error, "reason", error))
        if clock() - started + interval > timeout:
            raise TimeoutError(
                f"MLflow at {uri} did not wake within {timeout:.0f} s "
                f"({attempts} attempts; last error: {last_error})"
            )
        sleep(interval)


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


def current_mlflow_identity() -> tuple[str | None, dict[str, str]]:
    """Return the configured trace user and reusable attribution tags."""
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
    return erp or member or None, tags


def apply_current_trace_identity() -> None:
    """Attach optional team attribution to the active MLflow trace.

    Values come only from environment configuration so teammates and deployed
    services can identify themselves without changing application code.
    """
    user, tags = current_mlflow_identity()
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
        _, identity_tags = current_mlflow_identity()
        mlflow.set_tags(
            {
                "pipeline": "legal-aid-rag",
                "stage": "offline-evaluation",
                **identity_tags,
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
