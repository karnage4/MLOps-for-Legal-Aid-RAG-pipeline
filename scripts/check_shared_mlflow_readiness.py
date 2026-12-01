"""Read-only pre-demo checks for the private shared MLflow server."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import mlflow
from dotenv import load_dotenv
from mlflow.genai.datasets import search_datasets
from mlflow.genai.scorers import get_scorer

from src.genai_dataset import DATASET_NAME
from src.genai_judges import AUTOMATIC_JUDGE_NAMES, JUDGE_NAMES
from src.mlflow_config import DEFAULT_WAKE_TIMEOUT_SECONDS, wait_for_tracking_server


SHARED_EXPERIMENT = "legal-aid-rag-shared"
HISTORICAL_EXPERIMENT = "legal-aid-rag"
VALID_RUN_ID = "0a277d0d613546fc917b24aba63ac7b1"
REQUIRED_METRICS = (
    "relevance_to_query/mean",
    "retrieval_groundedness/mean",
    "retrieval_relevance/mean",
    "fact_coverage/mean",
)
EXPECTED_MEMBERS = {
    "27857": "Karam Hussain",
    "29303": "Aadesh Panjwani",
    "28410": "Muhammad Rayyan Khan",
}


def _health(
    tracking_uri: str, wake_timeout: float = DEFAULT_WAKE_TIMEOUT_SECONDS
) -> dict[str, Any]:
    """Wake the scale-to-zero server if needed, then report its /health."""
    return wait_for_tracking_server(tracking_uri, timeout=wake_timeout)


def _trace_identity_summary(traces: list[Any]) -> dict[str, Any]:
    real: dict[str, set[str]] = {}
    simulated: dict[str, set[str]] = {}
    for trace in traces:
        tags = trace.info.tags or {}
        erp = tags.get("team.erp")
        member = tags.get("team.member")
        if not erp and not member:
            continue
        target = simulated if tags.get("test.simulated") == "true" else real
        key = str(erp or "unknown")
        target.setdefault(key, set()).add(str(member or "unknown"))
    return {
        "real": {key: sorted(value) for key, value in sorted(real.items())},
        "simulated": {
            key: sorted(value) for key, value in sorted(simulated.items())
        },
    }


def run_checks(
    tracking_uri: str,
    valid_run_id: str = VALID_RUN_ID,
    *,
    require_automatic_judges: bool = False,
    wake_timeout: float = DEFAULT_WAKE_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Return required checks and non-blocking team-proof warnings."""
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient()
    checks: dict[str, Any] = {}
    failures: list[str] = []
    warnings: list[str] = []

    try:
        checks["health"] = _health(tracking_uri, wake_timeout)
        if not checks["health"]["ok"]:
            failures.append("MLflow /health did not return HTTP 200")
    except Exception as error:
        checks["health"] = {"ok": False, "error": str(error)}
        failures.append("MLflow /health is unreachable")

    shared = client.get_experiment_by_name(SHARED_EXPERIMENT)
    historical = client.get_experiment_by_name(HISTORICAL_EXPERIMENT)
    checks["experiments"] = {
        "shared_id": shared.experiment_id if shared else None,
        "historical_id": historical.experiment_id if historical else None,
    }
    if shared is None:
        failures.append(f"Missing experiment {SHARED_EXPERIMENT!r}")
    if historical is None:
        failures.append(f"Missing experiment {HISTORICAL_EXPERIMENT!r}")
    if shared is None:
        return {"status": "not-ready", "checks": checks, "failures": failures}

    traces = mlflow.search_traces(
        locations=[shared.experiment_id], max_results=100, return_type="list"
    )
    identities = _trace_identity_summary(traces)
    checks["shared_traces"] = {"count": len(traces), "identities": identities}
    if len(traces) < 5:
        failures.append("Shared experiment has fewer than five proof traces")

    real_erps = set(identities["real"])
    missing_members = {
        erp: name for erp, name in EXPECTED_MEMBERS.items() if erp not in real_erps
    }
    if missing_members:
        warnings.append(
            "Separate-device proof is incomplete for: "
            + ", ".join(f"{name} ({erp})" for erp, name in missing_members.items())
        )

    run = client.get_run(valid_run_id)
    missing_metrics = [name for name in REQUIRED_METRICS if name not in run.data.metrics]
    checks["valid_evaluation"] = {
        "run_id": valid_run_id,
        "run_status": run.info.status,
        "evaluation_status": run.data.tags.get("evaluation.status"),
        "metrics": {name: run.data.metrics.get(name) for name in REQUIRED_METRICS},
    }
    if run.info.status != "FINISHED":
        failures.append("Valid evaluation run is not FINISHED")
    if run.data.tags.get("evaluation.status") != "completed":
        failures.append("Valid evaluation run is not tagged completed")
    if missing_metrics:
        failures.append("Valid evaluation run is missing metrics: " + ", ".join(missing_metrics))

    datasets = search_datasets(filter_string=f'name = "{DATASET_NAME}"', max_results=2)
    record_count = len(datasets[0].to_df()) if len(datasets) == 1 else None
    checks["dataset"] = {
        "name": DATASET_NAME,
        "matches": len(datasets),
        "record_count": record_count,
    }
    if len(datasets) != 1 or record_count != 3:
        failures.append("Expected one managed dataset containing three records")

    judge_versions = {}
    automatic_status = {}
    for name in JUDGE_NAMES:
        scorer = get_scorer(name=name, experiment_id=shared.experiment_id)
        judge_versions[name] = scorer.scorer_version
        if name in AUTOMATIC_JUDGE_NAMES:
            automatic_status[name] = {
                "status": scorer.status.value,
                "sample_rate": scorer.sample_rate,
                "filter_string": scorer.filter_string,
            }
    checks["judges"] = judge_versions
    checks["automatic_judges"] = automatic_status
    if any(version is None for version in judge_versions.values()):
        failures.append("One or more registered judges has no version")
    inactive = [
        name
        for name, state in automatic_status.items()
        if state["status"] != "STARTED" or state["sample_rate"] != 1.0
    ]
    if inactive:
        message = "Official automatic judges are not at 100%: " + ", ".join(inactive)
        (failures if require_automatic_judges else warnings).append(message)

    return {
        "status": "ready" if not failures else "not-ready",
        "tracking_uri": tracking_uri,
        "checks": checks,
        "warnings": warnings,
        "failures": failures,
    }


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "").strip(),
        help="Shared MLflow HTTP(S) URI; defaults to MLFLOW_TRACKING_URI",
    )
    parser.add_argument("--valid-run-id", default=VALID_RUN_ID)
    parser.add_argument(
        "--require-automatic-judges",
        action="store_true",
        help="Fail unless all official online judges are active at sample rate 1.0.",
    )
    parser.add_argument(
        "--wake-timeout",
        type=float,
        default=DEFAULT_WAKE_TIMEOUT_SECONDS,
        help="Seconds to wait for a sleeping (scaled-to-zero) server to wake.",
    )
    args = parser.parse_args()
    if not args.tracking_uri.startswith(("http://", "https://")):
        parser.error("Provide the shared HTTP(S) URI with --tracking-uri or .env")

    report = run_checks(
        args.tracking_uri,
        args.valid_run_id,
        require_automatic_judges=args.require_automatic_judges,
        wake_timeout=args.wake_timeout,
    )
    print(json.dumps(report, indent=2))
    if report["status"] != "ready":
        sys.exit(1)


if __name__ == "__main__":
    main()
