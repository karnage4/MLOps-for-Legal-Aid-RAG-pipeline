"""Unit tests for FastAPI model loading, validation, and prediction."""

from types import SimpleNamespace

from fastapi.testclient import TestClient

from src import app as api


def _components(strategy="recursive"):
    return {
        "bm25": object(),
        "bm25_ids": ["chunk-1"],
        "bm25_texts": ["Evidence"],
        "pinecone_index": object(),
        "embedder": object(),
        "reranker": object(),
        "chunking_strategy": strategy,
        "pinecone_namespace": "fixed" if strategy == "fixed" else None,
    }


def _retrievers():
    return {strategy: _components(strategy) for strategy in ("recursive", "fixed")}


def _successful_result():
    return {
        "retrieval": {
            "chunks": [
                {"text": "Evidence one", "source": "law-a.pdf"},
                {"text": "Evidence two", "source": "law-a.pdf"},
                {"text": "Evidence three", "source": "law-b.pdf"},
            ]
        },
        "generation": {
            "answer": "A general inheritance-law answer.",
            "provider": "groq",
            "model_used": "qwen/qwen3.8-27b",
            "fallback_used": True,
            "error": None,
        },
        "timings": {"retrieval_ms": 10, "generation_ms": 20, "total_ms": 30},
    }


def test_load_retriever_components_caches_and_validates(monkeypatch):
    api.load_retriever_components.cache_clear()
    calls = []

    def fake_build(strategy):
        calls.append(strategy)
        return _components()

    monkeypatch.setattr(api, "build_retriever", fake_build)
    try:
        first = api.load_retriever_components()
        second = api.load_retriever_components()
    finally:
        api.load_retriever_components.cache_clear()

    assert first is second
    assert calls == ["recursive"]


def test_load_retriever_components_rejects_incomplete_loader(monkeypatch):
    api.load_retriever_components.cache_clear()
    monkeypatch.setattr(
        api,
        "build_retriever",
        lambda strategy: {"chunking_strategy": strategy},
    )
    try:
        try:
            api.load_retriever_components()
        except RuntimeError as exc:
            assert "incomplete components" in str(exc)
            assert "pinecone_index" in str(exc)
        else:
            raise AssertionError("Incomplete retriever components were accepted")
    finally:
        api.load_retriever_components.cache_clear()


def test_load_all_retrievers_shares_builder_and_validates_both(monkeypatch):
    api.load_all_retriever_components.cache_clear()
    calls = []

    def fake_build(strategies):
        calls.append(strategies)
        return _retrievers()

    monkeypatch.setattr(api, "build_retrievers", fake_build)
    try:
        first = api.load_all_retriever_components()
        second = api.load_all_retriever_components()
    finally:
        api.load_all_retriever_components.cache_clear()

    assert first is second
    assert calls == [("recursive", "fixed")]


def test_predict_returns_validated_compact_response(monkeypatch):
    observed = {}

    def fake_profile(**kwargs):
        return SimpleNamespace(**kwargs)

    def fake_run(query, components, *, temperature, profile):
        observed.update(
            query=query,
            components=components,
            temperature=temperature,
            profile=profile,
        )
        return _successful_result()

    monkeypatch.setattr(api, "build_profile", fake_profile)
    monkeypatch.setattr(api, "run_rag_query", fake_run)
    application = api.create_app(retriever_loader=_retrievers)

    with TestClient(application) as client:
        response = client.post(
            "/predict",
            json={
                "query": "  Who inherits without a will?  ",
                "retrieval_mode": "semantic",
                "top_k": 3,
                "temperature": 0.1,
            },
        )
        docs_response = client.get("/docs")
        health_response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "answer": "A general inheritance-law answer.",
        "provider": "groq",
        "model": "qwen/qwen3.8-27b",
        "fallback_used": True,
        "retrieved_chunks": 3,
        "sources": ["law-a.pdf", "law-b.pdf"],
        "chunking_strategy": "recursive",
        "retrieval_mode": "semantic",
        "top_k": 3,
        "timings": {"retrieval_ms": 10, "generation_ms": 20, "total_ms": 30},
    }
    assert observed["query"] == "Who inherits without a will?"
    assert observed["components"]["chunking_strategy"] == "recursive"
    assert observed["temperature"] == 0.1
    assert observed["profile"].retrieval_mode == "semantic"
    assert observed["profile"].top_k == 3
    assert docs_response.status_code == 200
    assert health_response.json()["retriever_loaded"] is True
    assert health_response.json()["chunking_strategies"] == ["recursive", "fixed"]


def test_predict_selects_fixed_retriever(monkeypatch):
    observed = {}

    def fake_profile(**kwargs):
        return SimpleNamespace(**kwargs)

    def fake_run(query, components, *, temperature, profile):
        observed.update(components=components, profile=profile)
        return _successful_result()

    monkeypatch.setattr(api, "build_profile", fake_profile)
    monkeypatch.setattr(api, "run_rag_query", fake_run)
    application = api.create_app(retriever_loader=_retrievers)

    with TestClient(application) as client:
        response = client.post(
            "/predict",
            json={"query": "Valid question", "chunking_strategy": "fixed"},
        )

    assert response.status_code == 200
    assert response.json()["chunking_strategy"] == "fixed"
    assert observed["components"]["chunking_strategy"] == "fixed"
    assert observed["components"]["pinecone_namespace"] == "fixed"
    assert observed["profile"].chunking_strategy == "fixed"


def test_predict_rejects_invalid_requests_before_pipeline(monkeypatch):
    calls = []
    monkeypatch.setattr(api, "run_rag_query", lambda *args, **kwargs: calls.append(1))
    application = api.create_app(retriever_loader=_retrievers)

    with TestClient(application) as client:
        blank = client.post("/predict", json={"query": "   "})
        invalid_top_k = client.post(
            "/predict", json={"query": "Valid question", "top_k": 11}
        )
        extra_field = client.post(
            "/predict", json={"query": "Valid question", "secret": "not allowed"}
        )
        invalid_strategy = client.post(
            "/predict",
            json={"query": "Valid question", "chunking_strategy": "sliding"},
        )

    assert blank.status_code == 422
    assert invalid_top_k.status_code == 422
    assert extra_field.status_code == 422
    assert invalid_strategy.status_code == 422
    assert calls == []


def _retrieval_result():
    return {
        "chunks": [
            {
                "id": "chunk-7",
                "text": "A daughter   receives\nhalf " + "x" * 400,
                "source": "law-a.pdf",
                "bm25_score": 4.25,
                "semantic_score": 0.81,
                "rrf_score": 0.0325,
                "rerank_score": 7.5,
            },
            {
                "id": "Hanafi Law_0042_ab12cd34",
                "text": "Sons and daughters share the residue.",
                "semantic_score": 0.74,
                "rrf_score": 0.0161,
                "rerank_score": 3.1,
            },
        ],
        "debug": {
            "bm25_count": 20,
            "semantic_count": 20,
            "fused_count": 31,
            "rerank_candidate_count": 12,
            "final_count": 2,
            "candidate_limits": {"bm25": 20, "semantic": 20, "rerank": 12},
            "timings_ms": {"bm25_ms": 1.5, "rerank_ms": 900.0},
        },
    }


def test_explain_returns_ranked_evidence_without_generation(monkeypatch):
    observed = {}

    def fake_retrieval(query, components, *, top_k, semantic_only):
        observed.update(
            query=query,
            components=components,
            top_k=top_k,
            semantic_only=semantic_only,
        )
        return _retrieval_result()

    def no_generation(*args, **kwargs):
        raise AssertionError("/explain must not call the answer pipeline")

    monkeypatch.setattr(api, "run_retrieval_only", fake_retrieval)
    monkeypatch.setattr(api, "run_rag_query", no_generation)
    application = api.create_app(retriever_loader=_retrievers)

    with TestClient(application) as client:
        response = client.post(
            "/explain",
            json={
                "query": "  What does a daughter inherit?  ",
                "chunking_strategy": "fixed",
                "top_k": 4,
            },
        )
        openapi = client.get("/openapi.json").json()

    assert response.status_code == 200
    body = response.json()
    assert observed["query"] == "What does a daughter inherit?"
    assert observed["components"]["chunking_strategy"] == "fixed"
    assert observed["top_k"] == 4
    assert observed["semantic_only"] is False
    assert body["retrieval_mode"] == "hybrid"
    assert body["chunking_strategy"] == "fixed"
    assert "reciprocal rank fusion" in body["ranking_method"]
    assert body["candidates"] == {
        "bm25": 20,
        "semantic": 20,
        "fused": 31,
        "reranked": 12,
        "returned": 2,
    }
    assert body["candidate_limits"]["rerank"] == 12
    first, second = body["evidence"]
    assert first["rank"] == 1
    assert first["chunk_id"] == "chunk-7"
    assert first["preview"].startswith("A daughter receives half ")
    assert len(first["preview"]) == api.EXPLAIN_PREVIEW_CHARS
    assert first["bm25_score"] == 4.25
    assert first["rerank_score"] == 7.5
    assert first["source"] == "law-a.pdf"
    assert second["rank"] == 2
    assert second["source"] == "Hanafi Law"
    assert second["bm25_score"] is None
    assert "/explain" in openapi["paths"]
    assert openapi["paths"]["/explain"]["post"]["tags"] == ["predictions"]


def test_explain_semantic_mode_and_validation(monkeypatch):
    calls = []

    def fake_retrieval(query, components, *, top_k, semantic_only):
        calls.append(semantic_only)
        return _retrieval_result()

    monkeypatch.setattr(api, "run_retrieval_only", fake_retrieval)
    application = api.create_app(retriever_loader=_retrievers)

    with TestClient(application) as client:
        semantic = client.post(
            "/explain",
            json={"query": "Valid question", "retrieval_mode": "semantic"},
        )
        blank = client.post("/explain", json={"query": "   "})
        bad_top_k = client.post(
            "/explain", json={"query": "Valid question", "top_k": 2}
        )
        temperature = client.post(
            "/explain", json={"query": "Valid question", "temperature": 0.2}
        )

    assert semantic.status_code == 200
    assert semantic.json()["ranking_method"].startswith("Dense Pinecone")
    assert blank.status_code == 422
    assert bad_top_k.status_code == 422
    assert temperature.status_code == 422
    assert calls == [True]


def test_explain_maps_empty_retrieval_and_failures(monkeypatch):
    application = api.create_app(retriever_loader=_retrievers)

    monkeypatch.setattr(
        api,
        "run_retrieval_only",
        lambda *args, **kwargs: {"chunks": [], "debug": {}},
    )
    with TestClient(application) as client:
        empty = client.post("/explain", json={"query": "Valid question"})

    def broken(*args, **kwargs):
        raise RuntimeError("pinecone down: secret-detail")

    monkeypatch.setattr(api, "run_retrieval_only", broken)
    with TestClient(application) as client:
        failed = client.post("/explain", json={"query": "Valid question"})

    assert empty.status_code == 404
    assert failed.status_code == 500
    assert "secret-detail" not in failed.text


def test_explain_reports_missing_retrievers():
    application = api.create_app(retriever_loader=lambda: {"recursive": _components()})

    with TestClient(application) as client:
        response = client.post(
            "/explain",
            json={"query": "Valid question", "chunking_strategy": "fixed"},
        )

    assert response.status_code == 503


def test_run_retrieval_only_calls_untraced_implementation(monkeypatch):
    from src import retrieval

    observed = {}

    def fake_impl(query, **kwargs):
        observed.update(query=query, **kwargs)
        return {"chunks": [], "debug": {}}

    def traced(*args, **kwargs):
        raise AssertionError("/explain must not open an MLflow retrieval span")

    monkeypatch.setattr(retrieval, "_retrieve_impl", fake_impl)
    monkeypatch.setattr(retrieval, "retrieve", traced)

    api.run_retrieval_only(
        "Valid question", _components("fixed"), top_k=3, semantic_only=True
    )

    assert observed["query"] == "Valid question"
    assert observed["top_k"] == 3
    assert observed["semantic_only"] is True
    assert observed["pinecone_namespace"] == "fixed"
    assert observed["chunking_strategy"] == "fixed"


def test_predict_maps_generation_failure_to_bad_gateway(monkeypatch):
    result = _successful_result()
    result["generation"] = {
        "answer": None,
        "provider": None,
        "model_used": None,
        "fallback_used": True,
        "error": "all providers unavailable",
    }
    monkeypatch.setattr(
        api,
        "build_profile",
        lambda **kwargs: SimpleNamespace(**kwargs),
    )
    monkeypatch.setattr(api, "run_rag_query", lambda *args, **kwargs: result)
    application = api.create_app(retriever_loader=_retrievers)

    with TestClient(application) as client:
        response = client.post("/predict", json={"query": "Valid question"})

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "Answer generation failed: all providers unavailable"
    )
