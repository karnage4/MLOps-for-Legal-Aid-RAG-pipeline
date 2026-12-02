"""Send one public API question and verify its Azure-attributed shared trace."""

from __future__ import annotations

import argparse
import json
import os
import time
from urllib.parse import urlsplit

from dotenv import load_dotenv
import mlflow
import requests

from src.mlflow_config import PROJECT_ROOT, configure_mlflow, wait_for_tracking_server


DEFAULT_API = (
    "https://legal-aid-rag-api.whitesand-d7432c32.swedencentral.azurecontainerapps.io"
)
EXPECTED_SOURCE = "azure-container-app-api"
QUERY = "What share does a daughter receive in Islamic inheritance?"


def verify_public_request(api_url: str) -> dict:
    parsed = urlsplit(api_url)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or parsed.path not in ("", "/")
    ):
        raise ValueError("Use the public API's HTTPS root URL")
    if not wait_for_tracking_server()["ok"]:
        raise RuntimeError("Shared MLflow health check failed")
    experiment = configure_mlflow()
    started_ms = int(time.time() * 1000)
    print(f"Public request start timestamp: {started_ms}", flush=True)
    response = requests.post(
        api_url.rstrip("/") + "/predict",
        json={
            "query": QUERY,
            "chunking_strategy": "fixed",
            "retrieval_mode": "hybrid",
            "top_k": 5,
            "temperature": 0.2,
        },
        timeout=120,
        allow_redirects=False,
    )
    if response.status_code != 200:
        raise RuntimeError(f"Public /predict returned HTTP {response.status_code}")
    prediction = response.json()
    if not prediction.get("answer") or prediction.get("retrieved_chunks", 0) < 1:
        raise RuntimeError("The public API returned an incomplete prediction")
    report = {
        "api_url": api_url.rstrip("/"),
        "http_status": response.status_code,
        "started_ms": started_ms,
        "query": QUERY,
        "provider": prediction.get("provider"),
        "model": prediction.get("model"),
        "retrieved_chunks": prediction.get("retrieved_chunks"),
        "experiment_id": experiment.experiment_id,
        "shared_trace_verified": False,
    }
    output = (
        PROJECT_ROOT
        / "output"
        / "shared-mlflow-postdeployment"
        / "public-api-proof.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Public request succeeded. Starting trace readback", flush=True)
    traces = mlflow.search_traces(
        locations=[str(experiment.experiment_id)],
        filter_string=(
            f"trace.timestamp_ms >= {started_ms} AND "
            f"tags.`execution.source` = '{EXPECTED_SOURCE}'"
        ),
        max_results=1,
        return_type="list",
    )
    if not traces:
        raise RuntimeError(
            f"Public request succeeded but no Azure trace was found. "
            f"Keep {output}; do not repeat the provider request just to search again."
        )
    trace = traces[0]
    expected_spans = {
        "legal_aid_rag_query",
        "hybrid_legal_retrieval",
        "legal_generation",
    }
    actual_spans = {span.name for span in trace.data.spans}
    if str(trace.info.state) != "OK" or not expected_spans.issubset(actual_spans):
        raise RuntimeError(f"Public trace {trace.info.trace_id} is incomplete")
    if trace.info.trace_metadata.get("mlflow.sourceRun"):
        raise RuntimeError(
            "Public trace is attached to a run and cannot be automatically scored"
        )
    if trace.info.tags.get("team.erp"):
        raise RuntimeError("Public API trace incorrectly impersonates a teammate ERP")
    report.update(
        {
            "shared_trace_verified": True,
            "trace_id": trace.info.trace_id,
            "state": str(trace.info.state),
            "span_names": sorted(actual_spans),
            "execution_source": trace.info.tags.get("execution.source"),
            "user": trace.info.trace_metadata.get("mlflow.trace.user"),
            "automatic_assessments": [
                a.to_dictionary() for a in trace.info.assessments
            ],
        }
    )
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default=DEFAULT_API)
    args = parser.parse_args()
    load_dotenv(PROJECT_ROOT / ".env")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "15")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    print(json.dumps(verify_public_request(args.api_url), indent=2))
