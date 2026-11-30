"""Score already-generated shared RAG traces without repeating inference.

MLflow 3.17 can fail to resolve the custom evaluation request ID when a
traced application writes to a remote tracking server.  This recovery path
selects the three complete child-span traces produced by that failed harness
run and passes them back to ``mlflow.genai.evaluate`` as precomputed traces.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import mlflow
from dotenv import load_dotenv

from src.core_genai_scorer import CORE_SCORER_TIMEOUT_SECONDS, core_rag_quality
from src.evaluation_expectations import EXPECTED_FACTS_BY_QUERY, EXPECTATION_VERSION
from src.genai_evaluation import _compact_evaluation_rows, _scorer_failures
from src.genai_judges import CORE_JUDGE_NAMES
from src.mlflow_config import configure_mlflow, current_mlflow_identity


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_RUN_ID = "c056e94bca32437bb42cd03df2d852e1"
INTERMEDIATE_RUN_ID = "878365ba813043c3958201c20769582d"
LABEL = "shared-proof-fixed-hybrid-top5-recovered-v2"


def _span(trace: Any, name: str) -> Any:
    matches = [span for span in trace.data.spans if span.name == name]
    if len(matches) != 1:
        raise ValueError(
            f"Trace {trace.info.trace_id} must contain one {name!r} span; "
            f"found {len(matches)}"
        )
    return matches[0]


def build_precomputed_rows(traces: list[Any]) -> list[dict[str, Any]]:
    """Match one retrieval/generation trace to every approved query."""
    rows_by_query: dict[str, dict[str, Any]] = {}
    for trace in traces:
        try:
            retrieval = _span(trace, "hybrid_legal_retrieval")
            generation = _span(trace, "legal_generation")
        except ValueError:
            continue
        query = str((retrieval.inputs or {}).get("query", "")).strip()
        answer = (generation.outputs or {}).get("answer")
        if query not in EXPECTED_FACTS_BY_QUERY or not answer:
            continue
        if query in rows_by_query:
            raise ValueError(f"More than one candidate trace found for {query!r}")
        rows_by_query[query] = {
            "trace": trace,
            "inputs": {"query": query},
            "outputs": answer,
            "expectations": {
                "expected_facts": list(EXPECTED_FACTS_BY_QUERY[query])
            },
            "tags": {
                "evaluation.recovery": "precomputed-trace",
                "evaluation.expectation_version": str(EXPECTATION_VERSION),
            },
        }

    missing = sorted(set(EXPECTED_FACTS_BY_QUERY).difference(rows_by_query))
    if missing:
        raise RuntimeError(f"Missing usable generated traces for: {missing}")
    return [rows_by_query[query] for query in EXPECTED_FACTS_BY_QUERY]


def main() -> None:
    load_dotenv()
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "").strip()
    if not tracking_uri.startswith(("http://", "https://")):
        raise RuntimeError("MLFLOW_TRACKING_URI must identify the shared HTTP server")
    if experiment_name != "legal-aid-rag-shared":
        raise RuntimeError(
            "MLFLOW_EXPERIMENT_NAME must be 'legal-aid-rag-shared' for recovery"
        )

    experiment = configure_mlflow()
    traces = mlflow.search_traces(
        locations=[str(experiment.experiment_id)],
        max_results=20,
        return_type="list",
    )
    data = build_precomputed_rows(traces)

    os.environ["MLFLOW_GENAI_EVAL_MAX_WORKERS"] = "1"
    os.environ["MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS"] = "1"
    os.environ["MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION"] = "true"
    _, identity_tags = current_mlflow_identity()
    tags = {
        "evaluation.type": "mlflow-genai-precomputed-traces",
        "evaluation.config": LABEL,
        "evaluation.source_run_id": SOURCE_RUN_ID,
        "evaluation.expectation_version": str(EXPECTATION_VERSION),
        "evaluation.status": "running",
        **identity_tags,
    }

    with mlflow.start_run(
        run_name=f"genai-evaluation-{LABEL}", tags=tags
    ) as active_run:
        mlflow.log_params(
            {
                "config_label": LABEL,
                "chunking_strategy": "fixed",
                "retrieval_mode": "hybrid",
                "top_k": 5,
                "generation_temperature": 0.2,
                "prompt_variant": "strict_grounded_v1",
                "source_run_id": SOURCE_RUN_ID,
                "evaluation_mode": "precomputed_traces",
                "record_count": len(data),
                "scorer_timeout_seconds": CORE_SCORER_TIMEOUT_SECONDS,
            }
        )
        result = mlflow.genai.evaluate(
            data=data,
            predict_fn=None,
            scorers=[core_rag_quality],
        )
        if result.run_id != active_run.info.run_id:
            raise RuntimeError("MLflow evaluation did not reuse the named recovery run")

        rows = _compact_evaluation_rows(result.result_df)
        failures = _scorer_failures(rows, CORE_JUDGE_NAMES)
        if len(rows) != len(data):
            failures.append(
                f"evaluation row count mismatch: expected {len(data)}, got {len(rows)}"
            )
        report = {
            "status": "completed" if not failures else "partial",
            "run_id": result.run_id,
            "experiment_id": str(experiment.experiment_id),
            "source_run_id": SOURCE_RUN_ID,
            "source_trace_ids": [row["trace"].info.trace_id for row in data],
            "metrics": dict(result.metrics),
            "rows": rows,
            "scorer_failures": failures,
        }
        mlflow.set_tag("evaluation.status", report["status"])
        mlflow.log_dict(report, "genai_evaluation_summary.json")

    output_path = PROJECT_ROOT / "output" / f"{LABEL}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    client = mlflow.MlflowClient()
    client.set_tag(SOURCE_RUN_ID, "evaluation.status", "invalid-trace-linkage")
    client.set_tag(
        SOURCE_RUN_ID,
        "evaluation.validation_issue",
        "MLflow remote predict_fn request IDs did not resolve; result rows were empty",
    )
    client.set_tag(
        INTERMEDIATE_RUN_ID,
        "evaluation.status",
        "invalid-missing-retrieval-context",
    )
    client.set_tag(
        INTERMEDIATE_RUN_ID,
        "evaluation.validation_issue",
        "Remote trace had no root span, so MLflow standard context extraction returned zero documents",
    )

    print(json.dumps(report, indent=2))
    if failures:
        raise RuntimeError("Recovered evaluation is partial: " + "; ".join(failures))


if __name__ == "__main__":
    main()
