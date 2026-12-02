"""A real-query smoke trace must remain eligible for online MLflow scorers."""

import os
from pathlib import Path
import subprocess
import sys
import textwrap


def _run_isolated_smoke(tmp_path, assertions):
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("MLFLOW_")
    }
    environment.update(
        {
            "MLFLOW_TRACKING_URI": f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
            "MLFLOW_EXPERIMENT_NAME": "offline-real-rag-smoke-regression",
            "MLFLOW_ENABLE_ASYNC_TRACE_LOGGING": "true",
            "MLFLOW_DISABLE_AGENT_HINT": "1",
        }
    )
    # Keep the actual smoke entry point and MLflow lifecycle. Only external
    # retrieval/model work is substituted, before those modules are imported.
    setup = textwrap.dedent(
        """
        import sys
        from types import ModuleType

        import mlflow

        calls = []
        query = "offline test question"
        chunks = [
            {"text": f"offline document {index}", "source": f"source-{index}.txt"}
            for index in range(5)
        ]
        generation = {
            "answer": "An offline answer.",
            "error": None,
            "provider": "groq",
            "model_used": "offline-groq-model",
            "fallback_used": False,
            "provider_latency_ms": 7,
            "attempts": [{"provider": "groq", "request_attempts": 1}],
        }

        def build_retriever():
            calls.append("build_retriever")
            return {"offline_fixture": True}

        def run_rag_query(question, components, **options):
            calls.append("run_rag_query")
            assert question == query
            assert components == {"offline_fixture": True}
            assert options == {
                "top_k": 5, "semantic_only": False, "temperature": 0.2
            }
            with mlflow.start_span(name="legal_aid_rag_query", span_type="CHAIN") as root:
                root.set_inputs({"query": question})
                with mlflow.start_span(
                    name="hybrid_legal_retrieval", span_type="RETRIEVER"
                ) as retriever:
                    retriever.set_inputs({"query": question})
                    retriever.set_outputs(chunks)
                with mlflow.start_span(name="legal_generation", span_type="LLM") as llm:
                    llm.set_inputs({"query": question, "chunks": chunks})
                    llm.set_outputs(generation)
                root.set_outputs({"answer": generation["answer"]})
            return {
                "retrieval": {"chunks": chunks, "debug": {"mode": "hybrid"}},
                "generation": generation,
                "timings": {"retrieval_ms": 3, "generation_ms": 9, "total_ms": 12},
            }

        generation_module = ModuleType("src.generation")
        generation_module.GROQ_MODEL = "offline-groq-model"
        retrieval_module = ModuleType("src.retrieval")
        retrieval_module.build_retriever = build_retriever
        pipeline_module = ModuleType("src.pipeline")
        pipeline_module.run_rag_query = run_rag_query
        sys.modules.update({
            "src.generation": generation_module,
            "src.retrieval": retrieval_module,
            "src.pipeline": pipeline_module,
        })

        from src.mlflow_rag_smoke_test import run_real_rag_smoke_test
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", setup + "\n" + textwrap.dedent(assertions)],
        cwd=Path(__file__).resolve().parents[1],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_real_query_trace_is_online_eligible_and_summary_run_is_preserved(tmp_path):
    _run_isolated_smoke(
        tmp_path,
        """
        from mlflow.genai.scorers.online.constants import EXCLUDE_EVAL_RUN_TRACES_FILTER

        summary = run_real_rag_smoke_test(query)
        trace = mlflow.get_trace(summary["trace_id"])
        assert trace is not None
        assert not trace.info.trace_metadata.get("mlflow.sourceRun"), trace.info.trace_metadata
        eligible_traces = mlflow.search_traces(
            locations=[summary["experiment_id"]],
            filter_string=EXCLUDE_EVAL_RUN_TRACES_FILTER,
            return_type="list",
        )
        assert summary["trace_id"] in {item.info.trace_id for item in eligible_traces}
        assert summary["online_scoring_eligible"] is True
        assert summary["status"] == "ok"
        assert summary["retrieved_chunks"] == 5
        assert calls == ["build_retriever", "run_rag_query"]

        run = mlflow.get_run(summary["run_id"])
        assert run.info.experiment_id == summary["experiment_id"]
        assert run.info.status == "FINISHED"
        assert run.data.tags["trace_id"] == summary["trace_id"]
        assert run.data.tags["test.status"] == "passed"
        assert run.data.tags["generation.provider"] == "groq"
        assert run.data.tags["generation.model"] == "offline-groq-model"
        assert run.data.params == {
            "test_type": "real_rag_query",
            "query": query,
            "retrieval_mode": "hybrid",
            "top_k": "5",
            "generation_provider": "groq",
            "groq_model": "offline-groq-model",
        }
        assert run.data.metrics == {
            "test_passed": 1.0,
            "retrieved_chunks": 5.0,
            "retrieval_ms": 3.0,
            "generation_ms": 9.0,
            "total_ms": 12.0,
            "provider_latency_ms": 7.0,
            "fallback_used": 0.0,
        }
        assert mlflow.active_run() is None
        """,
    )


def test_smoke_rejects_an_active_run_before_loading_or_running_models(tmp_path):
    _run_isolated_smoke(
        tmp_path,
        """
        from src.mlflow_config import configure_mlflow

        configure_mlflow()
        with mlflow.start_run(run_name="caller-owned-run") as active:
            try:
                run_real_rag_smoke_test(query)
            except RuntimeError:
                pass
            else:
                raise AssertionError("active run must be rejected before creating a query trace")
            assert mlflow.active_run().info.run_id == active.info.run_id
        assert calls == [], calls
        assert mlflow.search_traces(
            locations=[active.info.experiment_id], return_type="list"
        ) == []
        """,
    )
