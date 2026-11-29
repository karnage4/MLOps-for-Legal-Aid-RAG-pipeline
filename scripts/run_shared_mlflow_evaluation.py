"""Run one bounded core evaluation against the shared MLflow experiment."""

from __future__ import annotations

import argparse
import json
import os

from dotenv import load_dotenv

from src.core_genai_scorer import CORE_SCORER_TIMEOUT_SECONDS, core_rag_quality
from src.genai_comparison import SCORER_MAX_ATTEMPTS
from src.genai_evaluation import (
    PROJECT_ROOT,
    EvaluationProfile,
    get_managed_dataset,
    load_registered_judges,
    run_controlled_evaluation,
)
from src.genai_judges import CORE_JUDGE_NAMES
from src.mlflow_config import configure_mlflow


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunking", choices=("recursive", "fixed"), default="fixed")
    parser.add_argument("--retrieval", choices=("semantic", "hybrid"), default="hybrid")
    parser.add_argument("--top-k", choices=(3, 5), type=int, default=5)
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "").strip()
    if not tracking_uri.startswith(("http://", "https://")):
        raise RuntimeError("MLFLOW_TRACKING_URI must identify the shared HTTP server")
    if experiment_name != "legal-aid-rag-shared":
        raise RuntimeError(
            "MLFLOW_EXPERIMENT_NAME must be 'legal-aid-rag-shared' for this proof"
        )

    args = parse_args()
    profile = EvaluationProfile(args.chunking, args.retrieval, args.top_k)
    experiment = configure_mlflow()
    judges = load_registered_judges(
        str(experiment.experiment_id), CORE_JUDGE_NAMES
    )
    label = f"shared-proof-{profile.label}"
    report = run_controlled_evaluation(
        profile=profile,
        dataset=get_managed_dataset(),
        judges=judges,
        evaluation_scorers=[core_rag_quality],
        feedback_names=CORE_JUDGE_NAMES,
        scorer_max_attempts=SCORER_MAX_ATTEMPTS,
        scorer_timeout_seconds=CORE_SCORER_TIMEOUT_SECONDS,
        evaluation_label=label,
        output_path=PROJECT_ROOT / "output" / f"{label}.json",
        artifact_path=PROJECT_ROOT / "output" / f"{label}-artifact.json",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
