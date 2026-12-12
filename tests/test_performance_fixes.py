"""Regression tests for performance, RRF adaptive bypass, N+1 elimination, and ONNX scaling fixes."""

from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from hybrid_rag.api.query import QueryRequest
from hybrid_rag.app import app
from hybrid_rag.db.engine import get_db
from hybrid_rag.models.document import Document
from hybrid_rag.retrieval.reranker import rerank_candidates
from hybrid_rag.retrieval.retriever import rrf_fuse, should_skip_reranker
from hybrid_rag.schemas.pipeline import CandidateResult
from hybrid_rag.settings import _default_onnx_threads, settings


def test_should_skip_reranker_rrf_unanimous_rank1():
    dense = [
        CandidateResult(chunk_id="c1", score=0.82, rank=1, content="A"),
        CandidateResult(chunk_id="c2", score=0.80, rank=2, content="B"),
    ]
    sparse = [
        CandidateResult(chunk_id="c1", score=6.0, rank=1, content="A"),
        CandidateResult(chunk_id="c2", score=5.8, rank=2, content="B"),
    ]
    fused = rrf_fuse(dense, sparse, alpha=0.5, k=60, fusion_top_k=10)
    # RRF ratio is tiny (~1.016 < 1.35), yet unanimous rank-1 consensus must bypass reranker.
    assert fused.candidates[0].score / fused.candidates[1].score < 1.05
    skip, reason = should_skip_reranker(fused.candidates, ratio_threshold=1.35)
    assert skip is True
    assert reason == "rrf_unanimous_rank1"


def test_should_skip_reranker_rrf_sparse_dominant_confirmed():
    dense = [
        CandidateResult(chunk_id="c2", score=0.81, rank=1, content="B"),
        CandidateResult(chunk_id="c1", score=0.79, rank=2, content="A"),
    ]
    sparse = [
        CandidateResult(chunk_id="c1", score=12.0, rank=1, content="A"),
        CandidateResult(chunk_id="c3", score=4.0, rank=2, content="C"),
        CandidateResult(chunk_id="c2", score=3.0, rank=3, content="B"),
    ]
    fused = rrf_fuse(dense, sparse, alpha=0.5, k=60, fusion_top_k=10)
    assert fused.candidates[0].chunk_id == "c1"
    skip, reason = should_skip_reranker(fused.candidates, ratio_threshold=1.35)
    assert skip is True
    assert reason.startswith("rrf_sparse_dominant_")


def test_should_skip_reranker_rrf_conflicting_arms_does_not_skip():
    dense = [
        CandidateResult(chunk_id="d1", score=0.72, rank=1, content="D1"),
        CandidateResult(chunk_id="s1", score=0.71, rank=2, content="S1"),
        CandidateResult(chunk_id="s2", score=0.70, rank=3, content="S2"),
        CandidateResult(chunk_id="c4", score=0.69, rank=4, content="C4"),
    ]
    sparse = [
        CandidateResult(chunk_id="s1", score=5.2, rank=1, content="S1"),
        CandidateResult(chunk_id="d1", score=5.0, rank=2, content="D1"),
    ]
    fused = rrf_fuse(dense, sparse, alpha=0.5, k=60, fusion_top_k=10)
    skip, reason = should_skip_reranker(fused.candidates, ratio_threshold=1.35)
    assert skip is False
    assert reason.startswith("ambiguous_ratio_")


def test_query_request_adaptive_rerank_defaults_and_override():
    default_req = QueryRequest(question="What is hybrid search?")
    assert default_req.adaptive_rerank is True

    explicit_false = QueryRequest(question="What is hybrid search?", adaptive_rerank=False)
    assert explicit_false.adaptive_rerank is False


def test_list_documents_uses_batch_chunk_count_without_lazy_loading_relationship():
    doc1_id = uuid.uuid4()
    doc2_id = uuid.uuid4()

    class _NoChunksAccessDoc:
        def __init__(self, doc_id: uuid.UUID, filename: str):
            self.id = doc_id
            self.filename = filename
            self.file_type = "txt"
            self.size_bytes = 123
            self.chunking_strategy = "fixed"
            self.status = "ready"
            self.error_message = None
            self.is_evictable = True
            self.created_at = datetime(2026, 12, 11, tzinfo=UTC)

        @property
        def chunks(self):
            raise AssertionError("list_documents must not lazy-load Document.chunks")

    doc1 = _NoChunksAccessDoc(doc1_id, "one.txt")
    doc2 = _NoChunksAccessDoc(doc2_id, "two.txt")

    mock_session = MagicMock()
    docs_query = MagicMock()
    docs_query.order_by.return_value.all.return_value = [doc1, doc2]
    counts_query = MagicMock()
    counts_query.filter.return_value.group_by.return_value.all.return_value = [(doc1_id, 17)]

    def _query_side_effect(*entities):
        if len(entities) == 1 and entities[0] is Document:
            return docs_query
        return counts_query

    mock_session.query.side_effect = _query_side_effect
    app.dependency_overrides[get_db] = lambda: mock_session
    try:
        client = TestClient(app)
        resp = client.get("/api/v1/documents")
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 200
    payload = resp.json()
    assert [item["chunk_count"] for item in payload] == [17, 0]


def test_onnx_threads_respects_container_limit_and_explicit_override():
    with patch.dict(os.environ, {"CONTAINER_CPU_LIMIT": "1.0"}, clear=False):
        os.environ.pop("OMP_NUM_THREADS", None)
        os.environ.pop("ONNXRUNTIME_INTRA_OP_THREAD_NUM", None)
        assert _default_onnx_threads() == 1

    with patch.dict(os.environ, {"OMP_NUM_THREADS": "3"}, clear=False):
        assert _default_onnx_threads() == 3


def test_rerank_candidates_truncates_text_passed_to_cross_encoder_only():
    long_text = "x" * 2000
    candidates = [CandidateResult(chunk_id="c1", score=0.5, rank=1, content=long_text)]
    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = [2.5]

    with (
        patch.object(settings, "reranker_max_chars", 1200),
        patch("hybrid_rag.retrieval.reranker.get_reranker", return_value=mock_reranker),
    ):
        stage = rerank_candidates("test query", candidates, top_k=1, apply_lost_in_middle=False)

    _, passed_docs = mock_reranker.rerank.call_args[0]
    assert len(passed_docs[0]) == 1200
    assert len(stage.candidates[0].content) == len(long_text)

    with patch("hybrid_rag.retrieval.reranker.get_reranker", return_value=mock_reranker):
        stage_full = rerank_candidates("test query", candidates, top_k=1, apply_lost_in_middle=False)
    _, full_docs = mock_reranker.rerank.call_args[0]
    assert len(full_docs[0]) == len(long_text)
    assert len(stage_full.candidates[0].content) == len(long_text)
