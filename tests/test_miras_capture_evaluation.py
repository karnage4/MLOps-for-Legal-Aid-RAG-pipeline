"""Offline tests for the one-time public Miras evaluation capture."""

from types import SimpleNamespace

import pytest

from scripts import run_miras_capture_evaluation as capture


def _span(name, *, inputs=None, outputs=None):
    return SimpleNamespace(name=name, inputs=inputs or {}, outputs=outputs or {})


def _trace(query, trace_id, *, precision=0.8, source=capture.EXPECTED_SOURCE):
    timings = {
        "retrieval_ms": 100.0,
        "generation_ms": 20.0,
        "total_ms": 125.0,
        "retrieval_stages_ms": {
            "bm25_ms": 10.0,
            "embedding_ms": 25.0,
            "pinecone_ms": 15.0,
            "semantic_total_ms": 40.0,
            "fusion_ms": 1.0,
            "rerank_ms": 45.0,
            "retrieval_total_ms": 96.0,
        },
    }
    assessment = SimpleNamespace(
        name="retrieval_relevance/precision",
        feedback=SimpleNamespace(value=precision),
        error=None,
    )
    return SimpleNamespace(
        info=SimpleNamespace(
            trace_id=trace_id,
            state="OK",
            tags={"execution.source": source},
            trace_metadata={},
            assessments=[assessment],
        ),
        data=SimpleNamespace(
            spans=[
                _span(
                    "legal_aid_rag_query",
                    inputs={"query": query},
                    outputs={"answer": "Grounded answer", "timings": timings},
                ),
                _span(
                    "hybrid_legal_retrieval",
                    inputs={"query": query},
                    outputs=[{"text": "Relevant legal context"}],
                ),
                _span(
                    "legal_generation",
                    outputs={
                        "answer": "Grounded answer",
                        "provider_latency_ms": 18.0,
                    },
                ),
            ]
        ),
    )


def _three_traces():
    return [
        _trace(query, f"tr-{index}", precision=value)
        for index, (query, value) in enumerate(
            zip(capture.MANAGED_EVALUATION_QUERIES, (1.0, 0.8, 0.6)),
            start=1,
        )
    ]


def test_capture_orders_approved_queries_and_reuses_numeric_precision():
    rows = capture.validate_capture_traces(list(reversed(_three_traces())))
    assert [row["inputs"]["query"] for row in rows] == list(
        capture.MANAGED_EVALUATION_QUERIES
    )
    assert [row["precision"] for row in rows] == [1.0, 0.8, 0.6]
    assert all(len(row["expectations"]["expected_facts"]) >= 1 for row in rows)
    assert all(row["timings"]["total_ms"] == 125.0 for row in rows)


def test_capture_rejects_duplicate_query_and_missing_precision():
    traces = _three_traces()
    with pytest.raises(ValueError, match="More than one"):
        capture.validate_capture_traces([*traces, _trace(traces[0].data.spans[0].inputs["query"], "tr-copy")])

    traces = _three_traces()
    traces[0].info.assessments = []
    with pytest.raises(ValueError, match="wait for automatic judging"):
        capture.validate_capture_traces(traces)


def test_capture_ignores_unapproved_or_nonpublic_traces():
    traces = [
        *_three_traces(),
        _trace("Unapproved question", "tr-unapproved"),
        _trace(
            capture.MANAGED_EVALUATION_QUERIES[0],
            "tr-laptop",
            source="karam-azure-client",
        ),
    ]
    rows = capture.validate_capture_traces(traces)
    assert len(rows) == 3


def test_aggregate_capture_metrics_returns_means_medians_and_success_rate():
    rows = capture.validate_capture_traces(_three_traces())
    rows[0]["timings"]["total_ms"] = 100.0
    rows[1]["timings"]["total_ms"] = 200.0
    rows[2]["timings"]["total_ms"] = 300.0
    metrics = capture.aggregate_capture_metrics(rows)
    assert metrics["avg_total_ms"] == 200.0
    assert metrics["median_total_ms"] == 200.0
    assert metrics["eval_retrieval_precision/mean"] == pytest.approx(0.8)
    assert metrics["eval_retrieval_precision/median"] == 0.8
    assert metrics["successful_queries"] == 3.0
    assert metrics["success_rate"] == 1.0


def test_start_capture_writes_one_time_state(monkeypatch, tmp_path):
    state_file = tmp_path / "capture.json"
    monkeypatch.setattr(capture, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(capture, "STATE_FILE", state_file)
    monkeypatch.setattr(
        capture, "configure_mlflow", lambda: SimpleNamespace(experiment_id="2")
    )
    monkeypatch.setattr(capture, "_completed_capture_run", lambda *_: None)
    monkeypatch.setattr(capture.time, "time", lambda: 123.456)

    state = capture.start_capture("demo-v1")
    assert state["started_ms"] == 123456
    assert state["status"] == "started"
    assert state["queries"] == list(capture.MANAGED_EVALUATION_QUERIES)
    assert state_file.is_file()


def test_start_capture_refuses_completed_id(monkeypatch):
    monkeypatch.setattr(
        capture, "configure_mlflow", lambda: SimpleNamespace(experiment_id="2")
    )
    completed = SimpleNamespace(info=SimpleNamespace(run_id="run-existing"))
    monkeypatch.setattr(capture, "_completed_capture_run", lambda *_: completed)
    with pytest.raises(RuntimeError, match="run-existing"):
        capture.start_capture("demo-v1")


def test_numeric_feedback_from_report_uses_collision_safe_names():
    rows = []
    for index, value in enumerate((0.2, 0.6, 1.0), start=1):
        row = {"trace_id": f"tr-{index}"}
        for source_name in capture.REPORT_VALUE_NAMES.values():
            row[f"{source_name}/value"] = value
            row[f"{source_name}/rationale"] = "Numeric test rationale"
        rows.append(row)

    repaired, metrics = capture.numeric_feedback_from_report(rows)

    assert set(repaired[0]["feedback"]) == set(capture.REPORT_VALUE_NAMES)
    assert repaired[0]["feedback"]["eval_query_relevance"]["value"] == 0.2
    assert metrics["eval_query_relevance/mean"] == pytest.approx(0.6)
    assert metrics["eval_retrieval_precision/median"] == 0.6

