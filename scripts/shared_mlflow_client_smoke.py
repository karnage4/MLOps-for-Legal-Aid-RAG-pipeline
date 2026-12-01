"""Write and verify one identity-tagged trace on a shared MLflow server."""

from __future__ import annotations

import argparse
import json
import os

import mlflow
from dotenv import load_dotenv

from src.mlflow_config import (
    apply_current_trace_identity,
    configure_mlflow,
    wait_for_tracking_server,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test shared MLflow connectivity without calling the RAG stack."
    )
    parser.add_argument(
        "--simulated",
        action="store_true",
        help="Mark the trace as a simulated client rather than a real teammate test.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_dotenv()
    health = wait_for_tracking_server()  # wakes a scaled-to-zero server
    if not health["ok"]:
        raise RuntimeError(f"MLflow /health check failed: {health}")
    configure_mlflow()
    with mlflow.start_span(name="shared_mlflow_client_smoke") as span:
        apply_current_trace_identity()
        mlflow.update_current_trace(
            tags={
                "test.kind": "shared-client-smoke",
                "test.simulated": str(args.simulated).lower(),
            }
        )
        span.set_inputs({"purpose": "shared MLflow connectivity verification"})
        span.set_outputs({"status": "ok"})

    mlflow.flush_trace_async_logging()
    trace_id = mlflow.get_last_active_trace_id()
    trace = mlflow.get_trace(trace_id) if trace_id else None
    if trace is None:
        raise RuntimeError("MLflow did not return the shared-client smoke trace")

    expected = {
        "team.member": os.getenv("MLFLOW_TEAM_MEMBER", "").strip(),
        "team.erp": os.getenv("MLFLOW_TEAM_ERP", "").strip(),
        "execution.source": os.getenv(
            "MLFLOW_EXECUTION_SOURCE", "local"
        ).strip(),
        "test.kind": "shared-client-smoke",
        "test.simulated": str(args.simulated).lower(),
    }
    for key, value in expected.items():
        if value and trace.info.tags.get(key) != value:
            raise AssertionError(
                f"Trace tag {key!r} was {trace.info.tags.get(key)!r}, "
                f"expected {value!r}"
            )

    print(
        json.dumps(
            {
                "trace_id": trace.info.trace_id,
                "experiment_id": trace.info.experiment_id,
                "state": trace.info.state,
                "user": trace.info.trace_metadata.get("mlflow.trace.user"),
                "tags": {key: trace.info.tags.get(key) for key in expected},
            },
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
