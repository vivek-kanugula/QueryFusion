"""Streaming RAG query endpoint with SSE stage milestones."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import defaultdict

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from hybrid_rag.core.trace_store import trace_store
from hybrid_rag.schemas.pipeline import PipelineConfig, QueryTrace
from hybrid_rag.settings import settings

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/query",
    tags=["query"],
)

_request_counts: dict[str, list[float]] = defaultdict(list)
_RATE_WINDOW = 60.0
_DAILY_WINDOW = 86400.0
_LAST_CLEANUP = 0.0


def _format_error_message(exc: Exception) -> str:
    if settings.is_production:
        return "An internal error occurred during query processing."
    import re

    msg = str(exc)
    return re.sub(r"://([^:]+):([^@]+)@", r"://\1:***@", msg)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    retrieval_strategy: str = "hybrid_rerank"
    chunking_strategy: str = "auto"
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    rerank_enabled: bool = True
    verify: bool = True
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    document_ids: list[str] | None = None
    chat_history: list[dict[str, str]] | None = None
    model: str | None = None
    provider: str | None = None
    query_expansion: bool = False
    enable_crag: bool = True
    adaptive_alpha: bool = False
    adaptive_rerank: bool = True


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _check_rate_limit(client_ip: str) -> None:
    global _LAST_CLEANUP
    now = time.monotonic()

    # Periodic cleanup of timestamps older than 24 hours
    if now - _LAST_CLEANUP > _RATE_WINDOW:
        stale = []
        for ip, ts in _request_counts.items():
            valid_ts = [t for t in ts if now - t < _DAILY_WINDOW]
            if not valid_ts:
                stale.append(ip)
            else:
                _request_counts[ip] = valid_ts
        for ip in stale:
            del _request_counts[ip]
        _LAST_CLEANUP = now

    timestamps = [t for t in _request_counts[client_ip] if now - t < _DAILY_WINDOW]

    # Daily quota check
    daily_limit = settings.rate_limit_per_day
    if len(timestamps) >= daily_limit:
        _request_counts[client_ip] = timestamps
        raise HTTPException(
            429,
            f"Daily query quota exceeded ({daily_limit} queries/day). Please try again tomorrow.",
        )

    # Minute burst limit check
    burst_limit = settings.rate_limit_per_minute
    recent = [t for t in timestamps if now - t < _RATE_WINDOW]
    if len(recent) >= burst_limit:
        _request_counts[client_ip] = timestamps
        raise HTTPException(429, "Rate limit exceeded. Try again shortly.")

    timestamps.append(now)
    _request_counts[client_ip] = timestamps


@router.post("/classify")
async def classify_query_endpoint(request: QueryRequest):
    """Classify query difficulty and return recommended alpha."""
    from hybrid_rag.retrieval.query_classifier import classify_query

    result = classify_query(request.question)
    return {
        "category": result.category.value,
        "confidence": result.confidence,
        "recommended_alpha": result.alpha,
        "reason": result.reason,
    }


@router.post("/stream")
async def stream_query(request: QueryRequest, raw_request: Request):
    forwarded = raw_request.headers.get("x-forwarded-for")
    client_ip = (
        forwarded.split(",")[0].strip()
        if forwarded
        else (raw_request.client.host if raw_request.client else "unknown")
    )
    _check_rate_limit(client_ip)

    custom_api_key = (
        raw_request.headers.get("x-gemini-api-key")
        or raw_request.headers.get("x-api-key")
        or raw_request.headers.get("x-groq-api-key")
    )

    async def event_stream():
        doc_ids = tuple(request.document_ids) if request.document_ids else None

        effective_alpha = request.alpha
        classification_info = None
        if request.adaptive_alpha:
            from hybrid_rag.retrieval.query_classifier import classify_query

            classification = classify_query(request.question)
            effective_alpha = classification.alpha
            classification_info = {
                "category": classification.category.value,
                "confidence": classification.confidence,
                "alpha": classification.alpha,
                "reason": classification.reason,
            }

        config = PipelineConfig(
            retrieval_strategy=request.retrieval_strategy,
            chunking_strategy=request.chunking_strategy,
            alpha=effective_alpha,
            rerank_enabled=request.rerank_enabled,
            adaptive_rerank=request.adaptive_rerank,
            temperature=request.temperature,
            document_ids=doc_ids,
            expand_queries=request.query_expansion,
        )

        trace = QueryTrace(config=config, query=request.question)

        started_data: dict = {"name": "started", "trace_id": trace.trace_id}
        if classification_info:
            started_data["classification"] = classification_info
        yield _sse_event("stage", started_data)

        search_query = request.question
        has_history = bool(
            request.chat_history and any(m.get("content", "").strip() for m in request.chat_history)
        )
        if has_history:
            from hybrid_rag.generation.contextualizer import contextualize_query

            yield _sse_event("stage", {"name": "contextualize"})
            search_query = await asyncio.to_thread(
                contextualize_query,
                request.question,
                request.chat_history,
                model=request.model,
                provider=request.provider,
                api_key=custom_api_key,
            )

        expanded_queries = [search_query]
        if request.query_expansion and len(search_query.strip()) > 2:
            from hybrid_rag.retrieval.expansion import expand_query

            yield _sse_event("stage", {"name": "expansion"})
            expanded_queries = await asyncio.to_thread(
                expand_query,
                search_query,
                model=request.model,
                provider=request.provider,
                api_key=custom_api_key,
            )

        try:
            from hybrid_rag.retrieval.bm25_store import get_bm25_store
            from hybrid_rag.retrieval.retriever import full_retrieve, multi_query_retrieve

            strat = (request.retrieval_strategy or "hybrid_rerank").lower()
            if strat in ("dense", "dense_only"):
                yield _sse_event("stage", {"name": "dense"})
            elif strat in ("bm25", "bm25_only", "sparse"):
                yield _sse_event("stage", {"name": "sparse"})
            else:
                yield _sse_event("stage", {"name": "dense"})
                yield _sse_event("stage", {"name": "sparse"})
                yield _sse_event("stage", {"name": "rrf"})

            start = time.perf_counter()
            bm25 = get_bm25_store()
            if len(expanded_queries) > 1:
                retrieval_trace = await asyncio.to_thread(
                    multi_query_retrieve,
                    expanded_queries,
                    config,
                    bm25,
                    db=None,
                )
            else:
                retrieval_trace = await asyncio.to_thread(
                    full_retrieve,
                    search_query,
                    config,
                    bm25,
                    db=None,
                )
            retrieval_ms = (time.perf_counter() - start) * 1000

            if config.rerank_enabled:
                yield _sse_event("stage", {"name": "rerank"})

            yield _sse_event(
                "stage",
                {
                    "name": "retrieval_complete",
                    "duration_ms": round(retrieval_ms, 1),
                    "candidates": len(retrieval_trace.stages[-1].candidates)
                    if retrieval_trace.stages
                    else 0,
                },
            )

            from hybrid_rag.generation.pipeline import (
                generate_grounded_answer,
            )

            yield _sse_event("stage", {"name": "generation"})

            start = time.perf_counter()
            gen_response = await asyncio.to_thread(
                generate_grounded_answer,
                request.question,
                retrieval_trace,
                chat_history=request.chat_history,
                model=request.model,
                provider=request.provider,
                verify=request.verify,
                temperature=request.temperature,
                api_key=custom_api_key,
            )

            if request.verify:
                yield _sse_event("stage", {"name": "verification"})

            if request.enable_crag:
                from hybrid_rag.generation.crag import (
                    execute_corrective_fallback,
                    should_trigger_crag,
                )

                needs_crag, crag_reason = should_trigger_crag(gen_response, min_confidence=0.5)
                if needs_crag:
                    yield _sse_event(
                        "stage",
                        {"name": "corrective_fallback", "reason": crag_reason},
                    )
                    gen_response = await asyncio.to_thread(
                        execute_corrective_fallback,
                        search_query,
                        retrieval_trace,
                        gen_response,
                        crag_reason,
                        config,
                        bm25_store=bm25,
                        db=None,
                        chat_history=request.chat_history,
                        model=request.model,
                        provider=request.provider,
                        temperature=request.temperature,
                    )

            gen_ms = (time.perf_counter() - start) * 1000

            trace_store.save(retrieval_trace)

            yield _sse_event(
                "answer",
                {
                    "answer": gen_response.answer.answer,
                    "citations": [c.model_dump() for c in gen_response.answer.citations],
                    "has_sufficient_context": (gen_response.answer.has_sufficient_context),
                    "fallback_reason": gen_response.answer.fallback_reason,
                },
            )

            if gen_response.verification:
                yield _sse_event(
                    "verification",
                    {
                        "citation_coverage": (gen_response.verification.citation_coverage),
                        "all_supported": (gen_response.verification.all_supported),
                        "claims": [c.model_dump() for c in gen_response.verification.claims],
                    },
                )

            if gen_response.confidence:
                yield _sse_event("confidence", (gen_response.confidence.model_dump()))

            stage_durations = {s.stage: round(s.duration_ms, 1) for s in retrieval_trace.stages}
            total_elapsed = round(retrieval_ms + gen_ms, 1)

            yield _sse_event(
                "completed",
                {
                    "trace_id": retrieval_trace.trace_id,
                    "model": gen_response.model,
                    "cached": gen_response.cached,
                    "retrieval_ms": round(retrieval_ms, 1),
                    "generation_ms": round(gen_ms, 1),
                    "total_ms": total_elapsed,
                    "stages": stage_durations,
                    "contextualized_query": (
                        search_query if search_query != request.question else None
                    ),
                    "expanded_queries": (expanded_queries if len(expanded_queries) > 1 else None),
                    "was_corrected": gen_response.was_corrected,
                    "correction_reason": gen_response.correction_reason,
                },
            )

        except Exception as exc:
            logger.error("Query pipeline error: %s", exc, exc_info=True)
            yield _sse_event("error", {"message": _format_error_message(exc)})

    async def timed_stream():
        try:
            async with asyncio.timeout(settings.request_timeout_seconds):
                async for chunk in event_stream():
                    if await raw_request.is_disconnected():
                        logger.info("Client disconnected from query stream; aborting pipeline.")
                        break
                    yield chunk
        except TimeoutError:
            yield _sse_event("error", {"message": "Request timed out"})

    return StreamingResponse(
        timed_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-store, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Content-Type-Options": "nosniff",
        },
    )
