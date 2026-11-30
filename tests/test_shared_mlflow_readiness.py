"""Tests for the read-only shared MLflow readiness report."""

from types import SimpleNamespace

from scripts.check_shared_mlflow_readiness import _trace_identity_summary


def _trace(tags):
    return SimpleNamespace(info=SimpleNamespace(tags=tags))


def test_trace_identity_summary_separates_real_and_simulated_clients():
    summary = _trace_identity_summary(
        [
            _trace(
                {
                    "team.erp": "27857",
                    "team.member": "Karam Hussain",
                    "test.simulated": "false",
                }
            ),
            _trace(
                {
                    "team.erp": "demo-29303",
                    "team.member": "Aadesh demo",
                    "test.simulated": "true",
                }
            ),
            _trace({}),
        ]
    )

    assert summary["real"] == {"27857": ["Karam Hussain"]}
    assert summary["simulated"] == {"demo-29303": ["Aadesh demo"]}
