"""Tests for automatic MLflow judge policy and lifecycle management."""

from types import SimpleNamespace

import pytest

from scripts import manage_automatic_judges
from src.genai_judges import AUTOMATIC_JUDGE_NAMES


class FakeScorer:
    def __init__(
        self,
        name,
        *,
        status="STOPPED",
        sample_rate=None,
        filter_string=None,
        model="gateway:/legal-aid-rag-groq-judge",
    ):
        self.name = name
        self.scorer_version = 1
        self.status = SimpleNamespace(value=status)
        self.sample_rate = sample_rate
        self.filter_string = filter_string
        self.model = model

    def model_dump(self):
        return {"builtin_scorer_pydantic_data": {"model": self.model}}

    def start(self, *, experiment_id, sampling_config):
        assert experiment_id == "2"
        return FakeScorer(
            self.name,
            status="STARTED",
            sample_rate=sampling_config.sample_rate,
            filter_string=sampling_config.filter_string,
            model=self.model,
        )

    def stop(self, *, experiment_id):
        assert experiment_id == "2"
        return FakeScorer(
            self.name, status="STOPPED", sample_rate=0.0, model=self.model
        )


def _experiment():
    return SimpleNamespace(experiment_id="2", name="legal-aid-rag-shared")


def test_automatic_policy_excludes_expectation_dependent_judges():
    assert AUTOMATIC_JUDGE_NAMES == (
        "relevance_to_query",
        "retrieval_groundedness",
        "retrieval_relevance",
    )
    assert "fact_coverage" not in AUTOMATIC_JUDGE_NAMES
    assert "correctness" not in AUTOMATIC_JUDGE_NAMES


def test_enable_starts_every_official_judge(monkeypatch):
    monkeypatch.setattr(
        manage_automatic_judges,
        "get_scorer",
        lambda *, name, experiment_id: FakeScorer(name),
    )

    report = manage_automatic_judges.manage_automatic_judges(
        "enable", experiment=_experiment(), sample_rate=1.0
    )

    assert [item["name"] for item in report["automatic_judges"]] == list(
        AUTOMATIC_JUDGE_NAMES
    )
    assert all(item["status"] == "STARTED" for item in report["automatic_judges"])
    assert all(item["sample_rate"] == 1.0 for item in report["automatic_judges"])
    assert report["policy"]["estimated_llm_calls_per_sampled_trace"] == 3
    assert "supported expected facts / total expected facts" in report["policy"][
        "fractional_fact_coverage"
    ]


def test_disable_stops_judges(monkeypatch):
    monkeypatch.setattr(
        manage_automatic_judges,
        "get_scorer",
        lambda *, name, experiment_id: FakeScorer(name, status="STARTED"),
    )

    report = manage_automatic_judges.manage_automatic_judges(
        "disable", experiment=_experiment()
    )

    assert all(item["status"] == "STOPPED" for item in report["automatic_judges"])
    assert all(item["sample_rate"] == 0.0 for item in report["automatic_judges"])


def test_enable_rejects_direct_provider_judge(monkeypatch):
    monkeypatch.setattr(
        manage_automatic_judges,
        "get_scorer",
        lambda *, name, experiment_id: FakeScorer(name, model="groq:/model"),
    )

    with pytest.raises(RuntimeError, match="AI Gateway"):
        manage_automatic_judges.manage_automatic_judges(
            "enable", experiment=_experiment(), judge_names=("relevance_to_query",)
        )


@pytest.mark.parametrize("sample_rate", [0, -0.1, 1.1])
def test_invalid_sample_rate_is_rejected(sample_rate):
    with pytest.raises(ValueError, match="sample_rate"):
        manage_automatic_judges.manage_automatic_judges(
            "enable", experiment=_experiment(), sample_rate=sample_rate
        )
