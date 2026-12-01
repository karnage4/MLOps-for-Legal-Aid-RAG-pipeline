"""Waking the scale-to-zero shared MLflow server before client scripts run."""

import base64
import io
import urllib.error

import pytest

from src.mlflow_config import wait_for_tracking_server

URI = "https://legal-aid-rag-mlflow.example.test"


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Response:
    def __init__(self, status):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _http_error(code):
    return urllib.error.HTTPError(f"{URI}/health", code, "error", {}, io.BytesIO())


def _opener(outcomes, seen):
    outcomes = iter(outcomes)

    def opener(request, timeout):
        seen.append((request, timeout))
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return Response(outcome)

    return opener


def test_local_tracking_uri_needs_no_wake():
    result = wait_for_tracking_server("sqlite:///mlflow.db")

    assert result["ok"] is True
    assert result["skipped"] is True


def test_retries_until_the_sleeping_server_answers():
    clock, seen = FakeClock(), []
    outcomes = [
        urllib.error.URLError("connection refused"),
        _http_error(503),
        _http_error(502),
        200,
    ]

    result = wait_for_tracking_server(
        URI, opener=_opener(outcomes, seen), clock=clock, sleep=clock.sleep
    )

    assert result == {"http_status": 200, "ok": True, "attempts": 4, "waited_seconds": 15.0}
    assert seen[0][0].full_url == f"{URI}/health"


def test_wrong_credentials_are_reported_at_once():
    clock, seen = FakeClock(), []

    result = wait_for_tracking_server(
        URI, opener=_opener([_http_error(401)], seen), clock=clock, sleep=clock.sleep
    )

    assert result["http_status"] == 401
    assert result["ok"] is False
    assert len(seen) == 1


def test_gives_up_after_the_wake_timeout():
    clock, seen = FakeClock(), []
    outcomes = [urllib.error.URLError("still waking")] * 100

    with pytest.raises(TimeoutError, match="did not wake within 20 s"):
        wait_for_tracking_server(
            URI,
            timeout=20,
            opener=_opener(outcomes, seen),
            clock=clock,
            sleep=clock.sleep,
        )
    assert len(seen) == 5  # attempts at 0, 5, 10, 15, and 20 seconds


def test_sends_basic_auth_from_the_environment(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "rayyan-28410")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "example-password")
    clock, seen = FakeClock(), []

    wait_for_tracking_server(URI, opener=_opener([200], seen), clock=clock, sleep=clock.sleep)

    header = seen[0][0].get_header("Authorization")
    expected = base64.b64encode(b"rayyan-28410:example-password").decode()
    assert header == f"Basic {expected}"


def test_uses_the_tracking_uri_from_the_environment(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", URI + "/")
    clock, seen = FakeClock(), []

    wait_for_tracking_server(opener=_opener([200], seen), clock=clock, sleep=clock.sleep)

    assert seen[0][0].full_url == f"{URI}/health"
