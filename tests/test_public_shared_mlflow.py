"""Public proof must identify the cloud trace without resubmitting a query."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import verify_public_shared_mlflow as proof


@pytest.fixture
def public_proof(monkeypatch, tmp_path):
    monkeypatch.setattr(proof, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(proof, "wait_for_tracking_server", lambda: {"ok": True})
    monkeypatch.setattr(
        proof, "configure_mlflow", lambda: SimpleNamespace(experiment_id="2")
    )
    post = Mock(
        return_value=SimpleNamespace(
            status_code=200,
            json=lambda: {
                "answer": "Demo answer",
                "retrieved_chunks": 5,
                "provider": "groq",
                "model": "demo-model",
            },
        )
    )
    monkeypatch.setattr(proof.requests, "post", post)
    info = SimpleNamespace(
        trace_id="tr-public",
        state="OK",
        trace_metadata={},
        tags={"execution.source": proof.EXPECTED_SOURCE},
        assessments=[],
    )
    trace = SimpleNamespace(
        info=info,
        data=SimpleNamespace(
            spans=[
                SimpleNamespace(name=name)
                for name in (
                    "legal_aid_rag_query",
                    "hybrid_legal_retrieval",
                    "legal_generation",
                )
            ]
        ),
    )
    search = Mock(return_value=[trace])
    monkeypatch.setattr(proof.mlflow, "search_traces", search)
    return post, search, info


def test_one_public_request_is_correlated_by_time_and_cloud_source(public_proof):
    post, search, _ = public_proof
    report = proof.verify_public_request("https://api.example.test")
    post.assert_called_once()
    assert post.call_args.args[0] == "https://api.example.test/predict"
    assert "auth" not in post.call_args.kwargs
    assert search.call_args.kwargs["locations"] == ["2"]
    query = search.call_args.kwargs["filter_string"]
    assert "trace.timestamp_ms >= " in query
    assert f"tags.`execution.source` = '{proof.EXPECTED_SOURCE}'" in query
    assert report["shared_trace_verified"] is True
    assert report["trace_id"] == "tr-public"


def test_missing_trace_preserves_request_evidence_without_retry(public_proof, tmp_path):
    post, search, _ = public_proof
    search.return_value = []
    with pytest.raises(RuntimeError, match="do not repeat"):
        proof.verify_public_request("https://api.example.test")
    post.assert_called_once()
    assert (
        tmp_path / "output/shared-mlflow-postdeployment/public-api-proof.json"
    ).is_file()


@pytest.mark.parametrize("invalid", ["run", "teammate", "missing_span"])
def test_cloud_evidence_rejects_ineligible_or_incomplete_trace(public_proof, invalid):
    post, search, info = public_proof
    if invalid == "run":
        info.trace_metadata["mlflow.sourceRun"] = "evaluation-run"
    elif invalid == "teammate":
        info.tags["team.erp"] = "29303"
    else:
        search.return_value[0].data.spans.pop()
    with pytest.raises(RuntimeError):
        proof.verify_public_request("https://api.example.test")
    post.assert_called_once()
