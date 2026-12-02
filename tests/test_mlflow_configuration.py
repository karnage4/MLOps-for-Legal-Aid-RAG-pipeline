"""Repeated application setup must preserve the provider exporting a live trace."""

import importlib
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest

from src import mlflow_config


@pytest.fixture
def configuration(monkeypatch):
    """Exercise configuration decisions without contacting a tracking server."""
    module = importlib.reload(mlflow_config)
    for key in ("MLFLOW_TRACKING_URI", "MLFLOW_EXPERIMENT_ID", "MLFLOW_EXPERIMENT_NAME"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://tracking.example.test")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "first-experiment")
    state = SimpleNamespace(
        uri="file:///previous-tracking-store",
        active_span=None,
        experiments={},
        experiment_calls=[],
        uri_calls=[],
    )

    def set_tracking_uri(uri):
        state.uri_calls.append(uri)
        state.uri = uri

    def set_experiment(experiment_name=None, *, experiment_id=None):
        state.experiment_calls.append((experiment_name, experiment_id))
        if experiment_id is None:
            experiment = next(
                (
                    value
                    for value in state.experiments.values()
                    if value.name == experiment_name
                ),
                None,
            )
            if experiment is None:
                experiment_id = str(len(state.experiments) + 1)
                experiment = SimpleNamespace(
                    experiment_id=experiment_id, name=experiment_name
                )
                state.experiments[experiment_id] = experiment
        else:
            experiment = state.experiments.setdefault(
                experiment_id,
                SimpleNamespace(experiment_id=experiment_id, name=f"id-{experiment_id}"),
            )
        # MLflow itself writes this variable, even when selection was by name.
        monkeypatch.setenv("MLFLOW_EXPERIMENT_ID", experiment.experiment_id)
        return experiment

    monkeypatch.setattr(module.mlflow, "get_tracking_uri", lambda: state.uri)
    monkeypatch.setattr(module.mlflow, "set_tracking_uri", set_tracking_uri)
    monkeypatch.setattr(module.mlflow, "set_experiment", set_experiment)
    monkeypatch.setattr(
        module.mlflow, "get_experiment", lambda experiment_id: state.experiments[experiment_id]
    )
    monkeypatch.setattr(
        module.mlflow, "get_current_active_span", lambda: state.active_span
    )
    yield module, state
    # Cached fake experiments must not escape into other tests in this process.
    importlib.reload(module)


def test_configuration_by_name_is_idempotent_after_mlflow_sets_environment_id(
    configuration,
):
    module, state = configuration

    first = module.configure_mlflow()
    state.active_span = object()
    second = module.configure_mlflow()

    assert second is first
    assert state.experiment_calls == [("first-experiment", None)]
    assert state.uri_calls == ["https://tracking.example.test"]


def test_configuration_by_explicit_id_is_idempotent(configuration, monkeypatch):
    module, state = configuration
    monkeypatch.setenv("MLFLOW_EXPERIMENT_ID", "42")

    first = module.configure_mlflow()
    second = module.configure_mlflow()

    assert second is first
    assert first.experiment_id == "42"
    assert state.experiment_calls == [(None, "42")]


def test_configuration_can_select_another_experiment_between_traces(
    configuration, monkeypatch
):
    module, state = configuration
    first = module.configure_mlflow()
    monkeypatch.delenv("MLFLOW_EXPERIMENT_ID")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "second-experiment")

    second = module.configure_mlflow()

    assert second.experiment_id != first.experiment_id
    assert second.name == "second-experiment"
    assert state.experiment_calls == [
        ("first-experiment", None),
        ("second-experiment", None),
    ]
    assert len(state.uri_calls) == 1


def test_configuration_can_switch_tracking_servers_between_traces(
    configuration, monkeypatch
):
    module, state = configuration
    module.configure_mlflow()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://second.example.test")

    module.configure_mlflow()

    assert state.uri_calls == [
        "https://tracking.example.test",
        "https://second.example.test",
    ]
    assert len(state.experiment_calls) == 2


@pytest.mark.parametrize("change", ["experiment", "tracking_uri", "actual_tracking_uri"])
def test_changed_configuration_during_a_span_fails_before_mutating_mlflow(
    configuration, monkeypatch, change
):
    module, state = configuration
    module.configure_mlflow()
    if change == "experiment":
        monkeypatch.setenv("MLFLOW_EXPERIMENT_ID", "another-experiment")
    elif change == "tracking_uri":
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://second.example.test")
    else:
        state.uri = "https://changed-outside-application.example.test"
    state.active_span = object()
    previous_experiment_calls = list(state.experiment_calls)
    previous_uri_calls = list(state.uri_calls)

    with pytest.raises(RuntimeError):
        module.configure_mlflow()

    assert state.experiment_calls == previous_experiment_calls
    assert state.uri_calls == previous_uri_calls


def test_repeated_configuration_preserves_real_nested_trace_export(tmp_path):
    """Use MLflow's real async processor, exporter and SQLite trace persistence."""
    project_root = Path(__file__).resolve().parents[1]
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("MLFLOW_")
    }
    environment.update(
        {
            "MLFLOW_TRACKING_URI": f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
            "MLFLOW_EXPERIMENT_NAME": "nested-trace-configuration-regression",
            "MLFLOW_ENABLE_ASYNC_TRACE_LOGGING": "true",
            "MLFLOW_DISABLE_AGENT_HINT": "1",
        }
    )
    script = textwrap.dedent(
        """
        import mlflow
        from src.mlflow_config import configure_mlflow

        experiment = configure_mlflow()
        with mlflow.start_span(name="legal_aid_rag_query", span_type="CHAIN") as root:
            trace_id = root.trace_id
            root.set_inputs({"query": "offline regression"})
            configure_mlflow()
            with mlflow.start_span(
                name="hybrid_legal_retrieval", span_type="RETRIEVER"
            ) as retriever:
                configure_mlflow()
                retriever.set_inputs({"query": "offline regression"})
                retriever.set_outputs([{"text": "local document", "source": "fixture"}])
            configure_mlflow()
            with mlflow.start_span(name="legal_generation", span_type="LLM") as llm:
                configure_mlflow()
                llm.set_inputs({"query": "offline regression"})
                llm.set_outputs({"answer": "offline answer"})
            root.set_outputs({"answer": "offline answer"})

        mlflow.flush_trace_async_logging()
        trace = mlflow.get_trace(trace_id)
        assert trace is not None, "completed nested trace was not persisted"
        assert trace.info.experiment_id == experiment.experiment_id
        spans = {span.name: span for span in trace.data.spans}
        assert set(spans) == {
            "legal_aid_rag_query", "hybrid_legal_retrieval", "legal_generation"
        }, spans
        root = spans["legal_aid_rag_query"]
        assert root.parent_id is None
        assert spans["hybrid_legal_retrieval"].parent_id == root.span_id
        assert spans["legal_generation"].parent_id == root.span_id
        assert all(span.status.status_code == "OK" for span in spans.values())
        assert root.outputs == {"answer": "offline answer"}
        assert spans["hybrid_legal_retrieval"].outputs[0]["text"] == "local document"
        print("nested trace persisted with all three spans")
        """
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=project_root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "nested trace persisted with all three spans" in result.stdout
    assert "Processor is already shutdown" not in result.stderr
