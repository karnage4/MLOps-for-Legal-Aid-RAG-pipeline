"""Create one numeric MLflow Evaluation Run from three manual Miras queries.

Run ``start`` immediately before submitting the three approved questions in
the public Miras interface. After the traces receive automatic assessments,
run ``finish``. A completed capture ID is idempotent and cannot create another
Evaluation Run.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from typing import Any, Mapping, Sequence

from dotenv import load_dotenv
import mlflow
from mlflow.entities import AssessmentSource, Feedback
from mlflow.genai.scorers import scorer

from src.core_genai_scorer import (
    CORE_SCORER_TIMEOUT_SECONDS,
    core_rag_quality_feedback,
)
from src.evaluation_expectations import EXPECTED_FACTS_BY_QUERY, EXPECTATION_VERSION
from src.evaluation_queries import MANAGED_EVALUATION_QUERIES
from src.genai_evaluation import _compact_evaluation_rows, _scorer_failures
from src.mlflow_config import (
    PROJECT_ROOT,
    configure_mlflow,
    current_mlflow_identity,
    wait_for_tracking_server,
)


DEFAULT_CAPTURE_ID = "miras-public-three-query-v1"
EXPECTED_SOURCE = "azure-container-app-api"
OUTPUT_DIR = PROJECT_ROOT / "output" / "shared-mlflow-postdeployment"
STATE_FILE = OUTPUT_DIR / "miras-evaluation-capture.json"
REPORT_FILE = OUTPUT_DIR / "miras-evaluation-report.json"
EXPECTED_SPANS = {
    "legal_aid_rag_query",
    "hybrid_legal_retrieval",
    "legal_generation",
}
STAGE_NAMES = (
    "bm25_ms",
    "embedding_ms",
    "pinecone_ms",
    "semantic_total_ms",
    "fusion_ms",
    "rerank_ms",
    "retrieval_total_ms",
)
NUMERIC_FEEDBACK_NAMES = {
    "relevance_to_query": "eval_query_relevance",
    "retrieval_groundedness": "eval_retrieval_groundedness",
    "retrieval_relevance": "eval_retrieval_relevance",
    "fact_coverage": "eval_fact_coverage",
}
PRECISION_FEEDBACK_NAME = "eval_retrieval_precision"
REPORT_VALUE_NAMES = {
    **{target: source for source, target in NUMERIC_FEEDBACK_NAMES.items()},
    PRECISION_FEEDBACK_NAME: "retrieval_precision",
}


def _mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return decoded if isinstance(decoded, Mapping) else {}
    return {}


def _span(trace: Any, name: str) -> Any:
    matches = [span for span in trace.data.spans if span.name == name]
    if len(matches) != 1:
        raise ValueError(
            f"Trace {trace.info.trace_id} must contain one {name!r}; "
            f"found {len(matches)}"
        )
    return matches[0]


def _trace_query(trace: Any) -> str:
    for name in ("legal_aid_rag_query", "hybrid_legal_retrieval"):
        inputs = _mapping(_span(trace, name).inputs)
        query = str(inputs.get("query", "")).strip()
        if query:
            return query
    return ""


def _trace_answer(trace: Any) -> str:
    root_outputs = _mapping(_span(trace, "legal_aid_rag_query").outputs)
    answer = str(root_outputs.get("answer") or "").strip()
    if answer:
        return answer
    generation_outputs = _mapping(_span(trace, "legal_generation").outputs)
    return str(generation_outputs.get("answer") or "").strip()


def _feedback_value(assessment: Any) -> Any:
    feedback = getattr(assessment, "feedback", None)
    return getattr(feedback, "value", None) if feedback is not None else None


def _trace_precision(trace: Any) -> float:
    values = [
        _feedback_value(assessment)
        for assessment in trace.info.assessments
        if assessment.name == "retrieval_relevance/precision"
        and getattr(assessment, "error", None) is None
    ]
    if len(values) != 1:
        raise ValueError(
            f"Trace {trace.info.trace_id} needs exactly one successful "
            "retrieval_relevance/precision assessment; wait for automatic "
            "judging and rerun finish"
        )
    precision = float(values[0])
    if not 0.0 <= precision <= 1.0:
        raise ValueError("retrieval precision must be between 0 and 1")
    return precision


def _trace_timings(trace: Any) -> dict[str, float]:
    outputs = _mapping(_span(trace, "legal_aid_rag_query").outputs)
    timings = _mapping(outputs.get("timings"))
    stages = _mapping(timings.get("retrieval_stages_ms"))
    required = ("retrieval_ms", "generation_ms", "total_ms")
    missing = [name for name in required if timings.get(name) is None]
    if missing:
        raise ValueError(
            f"Trace {trace.info.trace_id} is missing timing values: {missing}"
        )
    result = {name: float(timings[name]) for name in required}
    for name in STAGE_NAMES:
        if stages.get(name) is not None:
            result[name] = float(stages[name])
    generation_outputs = _mapping(_span(trace, "legal_generation").outputs)
    provider_latency = generation_outputs.get("provider_latency_ms")
    if provider_latency is not None:
        result["provider_latency_ms"] = float(provider_latency)
    return result


def validate_capture_traces(
    traces: Sequence[Any], capture_id: str = DEFAULT_CAPTURE_ID
) -> list[dict[str, Any]]:
    """Validate and order one public trace for every approved query."""
    approved = tuple(MANAGED_EVALUATION_QUERIES)
    by_query: dict[str, Any] = {}
    for trace in traces:
        if str(trace.info.state) != "OK":
            continue
        if trace.info.tags.get("execution.source") != EXPECTED_SOURCE:
            continue
        if trace.info.trace_metadata.get("mlflow.sourceRun"):
            continue
        names = {span.name for span in trace.data.spans}
        if not EXPECTED_SPANS.issubset(names):
            continue
        query = _trace_query(trace)
        if query not in approved:
            continue
        if query in by_query:
            raise ValueError(
                f"More than one captured public trace found for {query!r}; "
                "start a new capture window and submit each question once"
            )
        if not _trace_answer(trace):
            raise ValueError(f"Trace {trace.info.trace_id} has an empty answer")
        by_query[query] = trace

    missing = [query for query in approved if query not in by_query]
    if missing:
        raise ValueError(f"Missing captured Miras traces for: {missing}")

    rows = []
    for query in approved:
        trace = by_query[query]
        precision = _trace_precision(trace)
        timings = _trace_timings(trace)
        rows.append(
            {
                "trace": trace,
                "inputs": {"query": query},
                "outputs": _trace_answer(trace),
                "expectations": {
                    "expected_facts": list(EXPECTED_FACTS_BY_QUERY[query]),
                },
                "tags": {
                    "evaluation.capture": capture_id,
                    "evaluation.expectation_version": str(EXPECTATION_VERSION),
                    "evaluation.public_source": EXPECTED_SOURCE,
                },
                "precision": precision,
                "timings": timings,
            }
        )
    return rows


@scorer(name="miras_numeric_quality", timeout=CORE_SCORER_TIMEOUT_SECONDS)
def miras_numeric_quality(inputs=None, outputs=None, expectations=None, trace=None):
    """Score quality under names that cannot collide with automatic judges."""
    return core_rag_quality_feedback(
        inputs=inputs,
        outputs=outputs,
        expectations=expectations,
        trace=trace,
        feedback_names=NUMERIC_FEEDBACK_NAMES,
    )


@scorer(name=PRECISION_FEEDBACK_NAME)
def captured_retrieval_precision(trace=None):
    """Reuse automatic per-document feedback without another LLM call."""
    precision = _trace_precision(trace)
    return Feedback(
        name=PRECISION_FEEDBACK_NAME,
        value=precision,
        rationale=(
            "Relevant retrieved documents divided by evaluated retrieved documents; "
            "reused from the automatic retrieval judge."
        ),
        metadata={"source": "automatic_retrieval_relevance_precision"},
    )


def aggregate_capture_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Return deterministic timing and precision aggregates for three rows."""
    if len(rows) != 3:
        raise ValueError("The Miras evaluation requires exactly three rows")
    metric_names = sorted(
        {name for row in rows for name in row["timings"].keys()}
    )
    metrics: dict[str, float] = {}
    for name in metric_names:
        values = [float(row["timings"][name]) for row in rows if name in row["timings"]]
        if len(values) == len(rows):
            metrics[f"avg_{name}"] = sum(values) / len(values)
            metrics[f"median_{name}"] = statistics.median(values)
    precisions = [float(row["precision"]) for row in rows]
    metrics[f"{PRECISION_FEEDBACK_NAME}/mean"] = sum(precisions) / len(precisions)
    metrics[f"{PRECISION_FEEDBACK_NAME}/median"] = statistics.median(precisions)
    metrics["successful_queries"] = float(len(rows))
    metrics["success_rate"] = 1.0
    return metrics


def numeric_feedback_from_report(
    report_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Translate legacy colliding result columns into unique numeric names."""
    repaired_rows: list[dict[str, Any]] = []
    values_by_name: dict[str, list[float]] = {
        name: [] for name in REPORT_VALUE_NAMES
    }
    for row in report_rows:
        trace_id = str(row.get("trace_id") or "").strip()
        if not trace_id:
            raise ValueError("Every evaluation row must include a trace_id")
        feedback: dict[str, dict[str, Any]] = {}
        for target_name, source_name in REPORT_VALUE_NAMES.items():
            value_key = f"{source_name}/value"
            if row.get(value_key) is None:
                raise ValueError(f"Trace {trace_id} is missing {value_key}")
            value = float(row[value_key])
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{value_key} must be between 0 and 1")
            feedback[target_name] = {
                "value": value,
                "rationale": str(row.get(f"{source_name}/rationale") or ""),
            }
            values_by_name[target_name].append(value)
        repaired_rows.append({"trace_id": trace_id, "feedback": feedback})

    metrics: dict[str, float] = {}
    for name, values in values_by_name.items():
        if not values:
            raise ValueError("The evaluation report contains no rows")
        metrics[f"{name}/mean"] = sum(values) / len(values)
        metrics[f"{name}/median"] = statistics.median(values)
    return repaired_rows, metrics


def repair_completed_capture(capture_id: str = DEFAULT_CAPTURE_ID) -> dict[str, Any]:
    """Add collision-safe numeric feedback to the existing completed run."""
    if not REPORT_FILE.is_file():
        raise RuntimeError("No completed Miras evaluation report exists")
    report = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
    if report.get("capture_id") != capture_id or report.get("status") != "completed":
        raise RuntimeError("The local report is not the requested completed capture")

    experiment = configure_mlflow()
    if str(experiment.experiment_id) != str(report["experiment_id"]):
        raise RuntimeError("The report belongs to a different MLflow experiment")
    run_id = str(report["run_id"])
    client = mlflow.MlflowClient()
    client.get_run(run_id)
    repaired_rows, metrics = numeric_feedback_from_report(report["rows"])
    source = AssessmentSource(
        source_type="CODE",
        source_id="miras-numeric-column-repair",
    )
    logged = 0
    skipped = 0
    for row in repaired_rows:
        trace = mlflow.get_trace(row["trace_id"])
        existing = {
            assessment.name
            for assessment in trace.info.assessments
            if getattr(assessment, "error", None) is None
        }
        for name, feedback in row["feedback"].items():
            if name in existing:
                skipped += 1
                continue
            mlflow.log_feedback(
                trace_id=row["trace_id"],
                name=name,
                value=feedback["value"],
                source=source,
                rationale=feedback["rationale"],
                metadata={
                    "source_evaluation_run_id": run_id,
                    "repair_reason": "automatic_judge_name_collision",
                },
            )
            logged += 1

    for name, value in metrics.items():
        client.log_metric(run_id, name, value)
    client.set_tag(run_id, "evaluation.numeric_columns", "eval_prefix_v1")
    report["metrics"].update(metrics)
    report["numeric_column_repair"] = {
        "logged_feedback": logged,
        "skipped_existing_feedback": skipped,
        "feedback_names": list(REPORT_VALUE_NAMES),
    }
    REPORT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report["numeric_column_repair"] | {"run_id": run_id, "metrics": metrics}


def _completed_capture_run(experiment_id: str, capture_id: str) -> Any | None:
    escaped = capture_id.replace("'", "\\'")
    runs = mlflow.MlflowClient().search_runs(
        [experiment_id],
        filter_string=(
            f"tags.`evaluation.capture_id` = '{escaped}' AND "
            "tags.`evaluation.status` = 'completed'"
        ),
        max_results=2,
    )
    if len(runs) > 1:
        raise RuntimeError(f"Capture ID {capture_id!r} already has multiple completed runs")
    return runs[0] if runs else None


def start_capture(capture_id: str = DEFAULT_CAPTURE_ID) -> dict[str, Any]:
    """Record the lower timestamp bound for the three manual Miras queries."""
    if not capture_id.strip():
        raise ValueError("capture_id must not be empty")
    experiment = configure_mlflow()
    completed = _completed_capture_run(str(experiment.experiment_id), capture_id)
    if completed is not None:
        raise RuntimeError(
            f"Capture {capture_id!r} already completed as run {completed.info.run_id}"
        )
    state = {
        "capture_id": capture_id,
        "status": "started",
        "experiment_id": str(experiment.experiment_id),
        "started_ms": int(time.time() * 1000),
        "execution_source": EXPECTED_SOURCE,
        "queries": list(MANAGED_EVALUATION_QUERIES),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state


def _load_capture_state(capture_id: str) -> dict[str, Any]:
    if not STATE_FILE.is_file():
        raise RuntimeError("No capture state exists; run the start command first")
    state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    if state.get("capture_id") != capture_id:
        raise RuntimeError(
            f"State belongs to {state.get('capture_id')!r}, not {capture_id!r}"
        )
    if state.get("status") == "completed":
        raise RuntimeError(
            f"Capture already completed as run {state.get('run_id')}"
        )
    return state


def finish_capture(capture_id: str = DEFAULT_CAPTURE_ID) -> dict[str, Any]:
    """Evaluate exactly the three public Miras traces in the capture window."""
    state = _load_capture_state(capture_id)
    experiment = configure_mlflow()
    experiment_id = str(experiment.experiment_id)
    if experiment_id != str(state["experiment_id"]):
        raise RuntimeError("Capture state belongs to a different MLflow experiment")
    completed = _completed_capture_run(experiment_id, capture_id)
    if completed is not None:
        raise RuntimeError(
            f"Capture {capture_id!r} already completed as run {completed.info.run_id}"
        )

    traces = mlflow.search_traces(
        locations=[experiment_id],
        filter_string=(
            f"trace.timestamp_ms >= {int(state['started_ms'])} AND "
            f"tags.`execution.source` = '{EXPECTED_SOURCE}'"
        ),
        max_results=100,
        return_type="list",
    )
    rows = validate_capture_traces(traces, capture_id)
    evaluation_data = [
        {key: row[key] for key in ("trace", "inputs", "outputs", "expectations", "tags")}
        for row in rows
    ]
    _, identity_tags = current_mlflow_identity()
    run_tags = {
        "evaluation.type": "miras-public-precomputed-traces",
        "evaluation.capture_id": capture_id,
        "evaluation.expectation_version": str(EXPECTATION_VERSION),
        "evaluation.status": "running",
        **identity_tags,
    }
    os.environ["MLFLOW_GENAI_EVAL_MAX_WORKERS"] = "1"
    os.environ["MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS"] = "1"
    os.environ["MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION"] = "true"

    with mlflow.start_run(
        run_name=f"genai-evaluation-{capture_id}", tags=run_tags
    ) as active_run:
        mlflow.log_params(
            {
                "capture_id": capture_id,
                "evaluation_mode": "three_manual_miras_traces",
                "record_count": 3,
                "execution_source": EXPECTED_SOURCE,
                "expectation_version": EXPECTATION_VERSION,
                "core_scorer_timeout_seconds": CORE_SCORER_TIMEOUT_SECONDS,
                "quality_feedback_type": "float_0_to_1",
            }
        )
        result = mlflow.genai.evaluate(
            data=evaluation_data,
            predict_fn=None,
            scorers=[miras_numeric_quality, captured_retrieval_precision],
        )
        if result.run_id != active_run.info.run_id:
            raise RuntimeError("MLflow evaluation did not reuse the capture run")
        rows_report = _compact_evaluation_rows(result.result_df)
        scorer_names = (*NUMERIC_FEEDBACK_NAMES.values(), PRECISION_FEEDBACK_NAME)
        failures = _scorer_failures(rows_report, scorer_names)
        if len(rows_report) != 3:
            failures.append(
                f"evaluation row count mismatch: expected 3, got {len(rows_report)}"
            )
        metrics = aggregate_capture_metrics(rows)
        mlflow.log_metrics(metrics)
        status = "completed" if not failures else "partial"
        mlflow.set_tag("evaluation.status", status)
        report = {
            "status": status,
            "capture_id": capture_id,
            "run_id": result.run_id,
            "experiment_id": experiment_id,
            "trace_ids": [row["trace"].info.trace_id for row in rows],
            "metrics": {**dict(result.metrics), **metrics},
            "rows": rows_report,
            "scorer_failures": failures,
        }
        mlflow.log_dict(report, "miras_evaluation_summary.json")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if failures:
        raise RuntimeError("Miras evaluation is partial: " + "; ".join(failures))
    state.update(
        {
            "status": "completed",
            "completed_ms": int(time.time() * 1000),
            "run_id": report["run_id"],
            "trace_ids": report["trace_ids"],
        }
    )
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return report


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "finish", "repair"))
    parser.add_argument("--capture-id", default=DEFAULT_CAPTURE_ID)
    args = parser.parse_args()

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if not tracking_uri.startswith(("http://", "https://")):
        parser.error("MLFLOW_TRACKING_URI must identify the shared HTTP(S) server")
    health = wait_for_tracking_server()
    if not health["ok"]:
        raise RuntimeError(f"Shared MLflow health check failed: {health}")
    if args.action == "start":
        report = start_capture(args.capture_id)
    elif args.action == "finish":
        report = finish_capture(args.capture_id)
    else:
        report = repair_completed_capture(args.capture_id)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
