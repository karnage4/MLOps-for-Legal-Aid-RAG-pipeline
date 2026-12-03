"""FastAPI service for the existing traced Legal-Aid RAG pipeline."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.monitoring import (
    METRICS_PATH,
    STATS_PATH,
    QueryStats,
    RequestMetrics,
    RequestMonitor,
    RequestMonitoringMiddleware,
    default_access_log,
)


DEFAULT_CHUNKING_STRATEGY = "recursive"
DEFAULT_RETRIEVAL_MODE = "hybrid"
DEFAULT_TOP_K = 5
DEFAULT_TEMPERATURE = 0.2
SUPPORTED_CHUNKING_STRATEGIES = ("recursive", "fixed")
ChunkingStrategy = Literal["recursive", "fixed"]


def build_retriever(chunking_strategy: str) -> dict[str, Any]:
    """Lazy adapter that keeps heavy NLP imports out of API module import."""
    from src.retrieval import build_retriever as implementation

    return implementation(chunking_strategy)


def build_retrievers(
    chunking_strategies: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    """Build multiple retrievers while sharing dense models and Pinecone."""
    from src.retrieval import build_retrievers as implementation

    return implementation(chunking_strategies)


def build_profile(
    *,
    retrieval_mode: str,
    top_k: int,
    chunking_strategy: str = DEFAULT_CHUNKING_STRATEGY,
) -> Any:
    """Build the canonical profile only when an actual prediction is made."""
    from src.retrieval import RetrievalProfile

    return RetrievalProfile(
        chunking_strategy=chunking_strategy,
        retrieval_mode=retrieval_mode,
        top_k=top_k,
    )


def run_rag_query(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Lazy adapter around the unchanged, MLflow-traced RAG boundary."""
    from src.pipeline import run_rag_query as implementation

    return implementation(*args, **kwargs)


def run_retrieval_only(
    query: str,
    components: dict[str, Any],
    *,
    top_k: int,
    semantic_only: bool,
) -> dict[str, Any]:
    """Run retrieval without generation and without an MLflow trace.

    /explain only shows evidence; tracing it would make the shared server's
    automatic judges score a trace that has no answer.
    """
    from src.retrieval import _retrieve_impl

    return _retrieve_impl(
        query,
        bm25=components["bm25"],
        bm25_ids=components["bm25_ids"],
        bm25_texts=components["bm25_texts"],
        embedder=components["embedder"],
        reranker=components["reranker"],
        pinecone_index=components["pinecone_index"],
        top_k=top_k,
        semantic_only=semantic_only,
        pinecone_namespace=components["pinecone_namespace"],
        chunking_strategy=components["chunking_strategy"],
    )


@lru_cache(maxsize=2)
def load_retriever_components(
    chunking_strategy: str = DEFAULT_CHUNKING_STRATEGY,
) -> dict[str, Any]:
    """Load and cache one retriever per chunking strategy."""
    components = build_retriever(chunking_strategy)
    required = {
        "bm25",
        "bm25_ids",
        "bm25_texts",
        "pinecone_index",
        "embedder",
        "reranker",
        "chunking_strategy",
        "pinecone_namespace",
    }
    missing = sorted(required.difference(components))
    if missing:
        raise RuntimeError(
            "Retriever initialization returned incomplete components: "
            + ", ".join(missing)
        )
    if components["chunking_strategy"] != chunking_strategy:
        raise RuntimeError("Retriever strategy does not match the requested strategy")
    return components


@lru_cache(maxsize=1)
def load_all_retriever_components() -> dict[str, dict[str, Any]]:
    """Load both deployment strategies with shared dense resources."""
    retrievers = build_retrievers(SUPPORTED_CHUNKING_STRATEGIES)
    missing_strategies = sorted(
        set(SUPPORTED_CHUNKING_STRATEGIES) - retrievers.keys()
    )
    if missing_strategies:
        raise RuntimeError(
            "Retriever initialization omitted strategies: "
            + ", ".join(missing_strategies)
        )

    required = {
        "bm25",
        "bm25_ids",
        "bm25_texts",
        "pinecone_index",
        "embedder",
        "reranker",
        "chunking_strategy",
        "pinecone_namespace",
    }
    for strategy in SUPPORTED_CHUNKING_STRATEGIES:
        components = retrievers[strategy]
        missing = sorted(required.difference(components))
        if missing:
            raise RuntimeError(
                f"Retriever {strategy!r} returned incomplete components: "
                + ", ".join(missing)
            )
        if components["chunking_strategy"] != strategy:
            raise RuntimeError(
                f"Retriever key {strategy!r} does not match its component strategy"
            )
    return retrievers


class PredictionRequest(BaseModel):
    """Validated public prediction input."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(
        min_length=3,
        max_length=1000,
        description="Inheritance-law question to answer.",
        examples=["What share does a daughter receive in Islamic inheritance?"],
    )
    retrieval_mode: Literal["semantic", "hybrid"] = DEFAULT_RETRIEVAL_MODE
    chunking_strategy: ChunkingStrategy = DEFAULT_CHUNKING_STRATEGY
    top_k: int = Field(default=DEFAULT_TOP_K, ge=3, le=10)
    temperature: float = Field(default=DEFAULT_TEMPERATURE, ge=0.0, le=1.0)

    @field_validator("query")
    @classmethod
    def query_must_contain_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must contain non-whitespace text")
        return value


class TimingResponse(BaseModel):
    retrieval_ms: int = Field(ge=0)
    generation_ms: int = Field(ge=0)
    total_ms: int = Field(ge=0)


class PredictionResponse(BaseModel):
    """Stable response that excludes prompts, credentials, and full documents."""

    answer: str
    provider: str
    model: str
    fallback_used: bool
    retrieved_chunks: int = Field(ge=1)
    sources: list[str]
    chunking_strategy: ChunkingStrategy
    retrieval_mode: Literal["semantic", "hybrid"]
    top_k: int
    timings: TimingResponse


EXPLAIN_PREVIEW_CHARS = 300


class ExplainRequest(BaseModel):
    """Same retrieval settings as /predict; no answer is generated."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(
        min_length=3,
        max_length=1000,
        description="Inheritance-law question whose evidence should be shown.",
        examples=["What share does a daughter receive in Islamic inheritance?"],
    )
    retrieval_mode: Literal["semantic", "hybrid"] = DEFAULT_RETRIEVAL_MODE
    chunking_strategy: ChunkingStrategy = DEFAULT_CHUNKING_STRATEGY
    top_k: int = Field(default=DEFAULT_TOP_K, ge=3, le=10)

    @field_validator("query")
    @classmethod
    def query_must_contain_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must contain non-whitespace text")
        return value


class EvidenceChunk(BaseModel):
    """One retrieved passage and the score each retrieval stage gave it.

    A score is null when that stage did not run for this chunk (for example
    BM25 and rerank scores in semantic mode)."""

    rank: int = Field(ge=1)
    source: str
    chunk_id: str | None
    preview: str
    bm25_score: float | None
    semantic_score: float | None
    rrf_score: float | None
    rerank_score: float | None


class CandidateCounts(BaseModel):
    bm25: int = Field(ge=0)
    semantic: int = Field(ge=0)
    fused: int = Field(ge=0)
    reranked: int = Field(ge=0)
    returned: int = Field(ge=0)


class ExplainResponse(BaseModel):
    """Why the answer would cite these sources: ranked evidence and how the
    retriever reached it. No answer, prompt, or full document is returned."""

    query: str
    chunking_strategy: ChunkingStrategy
    retrieval_mode: Literal["semantic", "hybrid"]
    top_k: int
    ranking_method: str
    candidates: CandidateCounts
    candidate_limits: dict[str, int]
    stage_timings_ms: dict[str, float]
    evidence: list[EvidenceChunk]


def _chunk_source(chunk: dict[str, Any]) -> str:
    """Document name for a chunk.

    BM25-only chunks carry no source metadata, but every chunk ID is built as
    ``<document stem>_<4-digit index>_<hash>``, so the stem names the document.
    """
    if chunk.get("source"):
        return str(chunk["source"])
    parts = str(chunk.get("id") or "").rsplit("_", 2)
    if len(parts) == 3 and parts[0] and parts[1].isdigit():
        return parts[0]
    return "unknown"


def _optional_score(value: Any) -> float | None:
    if value is None:
        return None
    return round(float(value), 6)


def _ranking_method(retrieval_mode: str) -> str:
    if retrieval_mode == "semantic":
        return "Dense Pinecone similarity only (no BM25, fusion, or rerank)"
    return (
        "BM25 + dense Pinecone candidates fused with reciprocal rank fusion, "
        "then the top candidates reranked by a cross-encoder"
    )


class HealthResponse(BaseModel):
    status: Literal["ok"]
    retriever_loaded: bool
    chunking_strategies: list[ChunkingStrategy]


class RouteMetrics(BaseModel):
    """Counts and mean latency for requests since this replica started."""

    request_count: int = Field(ge=0)
    success_count: int = Field(ge=0)
    failure_count: int = Field(ge=0)
    average_latency_ms: float = Field(ge=0)


class MetricsResponse(BaseModel):
    """In-memory request metrics; they reset when the replica restarts."""

    started_at: str
    uptime_seconds: float = Field(ge=0)
    request_count: int = Field(ge=0)
    success_count: int = Field(ge=0)
    failure_count: int = Field(ge=0)
    average_latency_ms: float = Field(ge=0)
    routes: dict[str, RouteMetrics]


class QueryLatency(BaseModel):
    """Latency of recent successful answers; values are null with no samples."""

    window: int = Field(ge=1, description="Most recent successful answers kept.")
    samples: int = Field(ge=0)
    mean: float | None = Field(default=None, ge=0)
    min: float | None = Field(default=None, ge=0)
    max: float | None = Field(default=None, ge=0)
    p50: float | None = Field(default=None, ge=0)
    p90: float | None = Field(default=None, ge=0)
    p95: float | None = Field(default=None, ge=0)
    p99: float | None = Field(default=None, ge=0)


class QueryStatsResponse(BaseModel):
    """Aggregates over questions (POST /predict and interface questions)."""

    total: int = Field(ge=0)
    succeeded: int = Field(ge=0)
    failed: int = Field(ge=0)
    error_rate: float | None = Field(default=None, ge=0, le=1)
    per_minute: float | None = Field(default=None, ge=0)
    by_status: dict[str, int]
    by_endpoint: dict[str, int]
    latency_ms: QueryLatency


class StatsResponse(MetricsResponse):
    """The /metrics fields plus question aggregates. Aggregates only: no
    question text, retrieved text, answers, or client details."""

    queries: QueryStatsResponse


def _safe_provider_error(value: Any) -> str:
    return " ".join(str(value or "Unknown generation error").split())[:300]


def get_retrievers(request: Request) -> dict[str, dict[str, Any]]:
    retrievers = getattr(request.app.state, "retrievers", None)
    if retrievers is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG retrievers are not initialized",
        )
    return retrievers


def create_app(
    *,
    retriever_loader: Callable[
        [], dict[str, dict[str, Any]]
    ] = load_all_retriever_components,
    access_log: Callable[[str], None] | None = None,
) -> FastAPI:
    """Create an independently testable API with one startup model load.

    ``access_log`` receives one JSON line per counted request; by default the
    lines go to stdout, where the hosting platform collects them.
    """

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.retrievers = retriever_loader()
        yield
        application.state.retrievers = None

    application = FastAPI(
        title="Legal-Aid RAG API",
        description=(
            "Retrieval-augmented inheritance-law answers using the existing "
            "MLflow-traced pipeline. Responses are general legal information."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    metrics = RequestMetrics()
    query_stats = QueryStats()
    monitor = RequestMonitor(
        metrics, access_log or default_access_log(), query_stats=query_stats
    )
    application.state.metrics = metrics
    application.state.query_stats = query_stats
    application.state.monitor = monitor
    application.add_middleware(
        RequestMonitoringMiddleware,
        monitor=monitor,
        routes=lambda: application.routes,
    )

    @application.get(
        METRICS_PATH,
        response_model=MetricsResponse,
        tags=["operations"],
        summary="Request counts and latency since this replica started",
    )
    def get_metrics() -> MetricsResponse:
        return MetricsResponse(**metrics.snapshot())

    @application.get(
        STATS_PATH,
        response_model=StatsResponse,
        tags=["operations"],
        summary="Request and question statistics since this replica started",
    )
    def get_stats() -> StatsResponse:
        return StatsResponse(**metrics.snapshot(), queries=query_stats.snapshot())

    @application.get("/health", response_model=HealthResponse, tags=["operations"])
    def health(
        retrievers: dict[str, dict[str, Any]] = Depends(get_retrievers),
    ) -> HealthResponse:
        loaded = [
            strategy
            for strategy in SUPPORTED_CHUNKING_STRATEGIES
            if strategy in retrievers
        ]
        return HealthResponse(
            status="ok",
            retriever_loaded=len(loaded) == len(SUPPORTED_CHUNKING_STRATEGIES),
            chunking_strategies=loaded,
        )

    @application.post(
        "/predict",
        response_model=PredictionResponse,
        tags=["predictions"],
        summary="Answer an inheritance-law question",
    )
    def predict(
        payload: PredictionRequest,
        retrievers: dict[str, dict[str, Any]] = Depends(get_retrievers),
    ) -> PredictionResponse:
        components = retrievers.get(payload.chunking_strategy)
        if components is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    f"Retriever {payload.chunking_strategy!r} is not initialized"
                ),
            )
        profile = build_profile(
            retrieval_mode=payload.retrieval_mode,
            top_k=payload.top_k,
            chunking_strategy=payload.chunking_strategy,
        )
        try:
            result = run_rag_query(
                payload.query,
                components,
                temperature=payload.temperature,
                profile=profile,
            )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="RAG prediction failed before a response was produced",
            ) from exc

        chunks = result.get("retrieval", {}).get("chunks", [])
        if not chunks:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No relevant legal context was retrieved",
            )

        generation = result.get("generation") or {}
        if generation.get("error") or not generation.get("answer"):
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=(
                    "Answer generation failed: "
                    + _safe_provider_error(generation.get("error"))
                ),
            )

        sources = sorted(
            {
                str(chunk["source"])
                for chunk in chunks
                if chunk.get("source") is not None
            }
        )
        timings = result.get("timings", {})
        return PredictionResponse(
            answer=generation["answer"],
            provider=str(generation.get("provider") or "unknown"),
            model=str(generation.get("model_used") or "unknown"),
            fallback_used=bool(generation.get("fallback_used")),
            retrieved_chunks=len(chunks),
            sources=sources,
            chunking_strategy=payload.chunking_strategy,
            retrieval_mode=payload.retrieval_mode,
            top_k=payload.top_k,
            timings=TimingResponse(**timings),
        )

    @application.post(
        "/explain",
        response_model=ExplainResponse,
        tags=["predictions"],
        summary="Show the ranked evidence the retriever would use for a question",
    )
    def explain(
        payload: ExplainRequest,
        retrievers: dict[str, dict[str, Any]] = Depends(get_retrievers),
    ) -> ExplainResponse:
        components = retrievers.get(payload.chunking_strategy)
        if components is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    f"Retriever {payload.chunking_strategy!r} is not initialized"
                ),
            )
        try:
            result = run_retrieval_only(
                payload.query,
                components,
                top_k=payload.top_k,
                semantic_only=payload.retrieval_mode == "semantic",
            )
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Retrieval failed before an explanation was produced",
            ) from exc

        chunks = result.get("chunks") or []
        if not chunks:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No relevant legal context was retrieved",
            )
        debug = result.get("debug") or {}
        evidence = [
            EvidenceChunk(
                rank=rank,
                source=_chunk_source(chunk),
                chunk_id=(
                    str(chunk["id"]) if chunk.get("id") is not None else None
                ),
                preview=" ".join(str(chunk.get("text") or "").split())[
                    :EXPLAIN_PREVIEW_CHARS
                ],
                bm25_score=_optional_score(chunk.get("bm25_score")),
                semantic_score=_optional_score(chunk.get("semantic_score")),
                rrf_score=_optional_score(chunk.get("rrf_score")),
                rerank_score=_optional_score(chunk.get("rerank_score")),
            )
            for rank, chunk in enumerate(chunks, start=1)
        ]
        return ExplainResponse(
            query=payload.query,
            chunking_strategy=payload.chunking_strategy,
            retrieval_mode=payload.retrieval_mode,
            top_k=payload.top_k,
            ranking_method=_ranking_method(payload.retrieval_mode),
            candidates=CandidateCounts(
                bm25=int(debug.get("bm25_count", 0)),
                semantic=int(debug.get("semantic_count", 0)),
                fused=int(debug.get("fused_count", 0)),
                reranked=int(debug.get("rerank_candidate_count", 0)),
                returned=len(evidence),
            ),
            candidate_limits={
                str(key): int(value)
                for key, value in (debug.get("candidate_limits") or {}).items()
            },
            stage_timings_ms={
                str(key): float(value)
                for key, value in (debug.get("timings_ms") or {}).items()
            },
            evidence=evidence,
        )

    return application


app = create_app()
