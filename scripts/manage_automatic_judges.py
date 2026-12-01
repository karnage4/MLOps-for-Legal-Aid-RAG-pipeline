"""Inspect, enable, or disable official MLflow automatic RAG judges.

Automatic evaluation intentionally uses only expectation-free LLM judges.
Fractional fact coverage is evaluated by the controlled dataset pipeline,
because live application traces do not contain approved expected facts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Sequence

from dotenv import load_dotenv
from mlflow.genai.scorers import ScorerSamplingConfig, get_scorer

from src.genai_judges import AUTOMATIC_JUDGE_NAMES, _judge_model
from src.mlflow_config import configure_mlflow, wait_for_tracking_server


DEFAULT_FILTER = "trace.status = 'OK'"


def _scorer_report(scorer: Any) -> dict[str, Any]:
    status = getattr(scorer, "status", None)
    return {
        "name": scorer.name,
        "version": scorer.scorer_version,
        "model": _judge_model(scorer),
        "status": getattr(status, "value", str(status)),
        "sample_rate": scorer.sample_rate,
        "filter_string": scorer.filter_string,
    }


def manage_automatic_judges(
    action: str,
    *,
    experiment: Any | None = None,
    judge_names: Sequence[str] = AUTOMATIC_JUDGE_NAMES,
    sample_rate: float = 1.0,
    filter_string: str | None = DEFAULT_FILTER,
) -> dict[str, Any]:
    """Apply an idempotent automatic-evaluation configuration."""
    if action not in {"status", "enable", "disable"}:
        raise ValueError("action must be status, enable, or disable")
    if not 0 < sample_rate <= 1:
        raise ValueError("sample_rate must be greater than 0 and at most 1")

    experiment = experiment or configure_mlflow()
    experiment_id = str(experiment.experiment_id)
    reports: list[dict[str, Any]] = []
    for name in judge_names:
        scorer = get_scorer(name=name, experiment_id=experiment_id)
        if action == "enable":
            model = _judge_model(scorer) or ""
            if not model.startswith("gateway:/"):
                raise RuntimeError(
                    f"Latest scorer {name!r} uses {model or 'no model'}, not an "
                    "MLflow AI Gateway endpoint. Run "
                    "`python -m scripts.setup_automatic_judge_gateway` first."
                )
            scorer = scorer.start(
                experiment_id=experiment_id,
                sampling_config=ScorerSamplingConfig(
                    sample_rate=sample_rate,
                    filter_string=filter_string,
                ),
            )
        elif action == "disable":
            scorer = scorer.stop(experiment_id=experiment_id)
        reports.append(_scorer_report(scorer))

    return {
        "status": "ok",
        "action": action,
        "tracking_uri": os.getenv("MLFLOW_TRACKING_URI") or "project-local SQLite",
        "experiment_name": experiment.name,
        "experiment_id": experiment_id,
        "automatic_judges": reports,
        "policy": {
            "live_trace_scope": "successful traces without ground truth",
            "fractional_fact_coverage": (
                "controlled evaluation only: supported expected facts / total expected facts"
            ),
            "strict_correctness": "optional all-or-nothing diagnostic; not automatic",
            "estimated_llm_calls_per_sampled_trace": len(judge_names),
        },
    }


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "enable", "disable"))
    parser.add_argument(
        "--sample-rate",
        type=float,
        default=1.0,
        help="Fraction of matching traces to score; 1.0 evaluates every trace.",
    )
    parser.add_argument(
        "--filter",
        default=DEFAULT_FILTER,
        help="MLflow trace filter (default: successful traces only).",
    )
    args = parser.parse_args()

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if args.action != "status" and not tracking_uri.startswith(("http://", "https://")):
        parser.error(
            "Enabling/disabling is restricted to an explicit shared HTTP(S) server. "
            "Set MLFLOW_TRACKING_URI first."
        )

    try:
        health = wait_for_tracking_server()  # wakes a scaled-to-zero server
        if not health["ok"]:
            raise RuntimeError(f"MLflow /health check failed: {health}")
        report = manage_automatic_judges(
            args.action,
            sample_rate=args.sample_rate,
            filter_string=args.filter or None,
        )
    except Exception as error:
        print(json.dumps({"status": "error", "error": str(error)}, indent=2))
        sys.exit(1)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
