"""
Unit tests for hybrid retrieval and reranking.

Uses stub/mock objects so no Pinecone connection or GPU is required.
"""

from typing import Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest

from src.retrieval.dense_retriever import DenseResult, DenseRetriever
from src.retrieval.hybrid import HybridRetriever, RetrievedDocument
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.sparse_retriever import SparseRetriever


# ---------------------------------------------------------------------------
# Helpers / stubs
# ---------------------------------------------------------------------------

def _make_dense_result(chunk_id: str, score: float, text: str = "text") -> DenseResult:
    return DenseResult(chunk_id=chunk_id, text=text, score=score, metadata={"filename": "a.pdf"})


def _make_retrieved(chunk_id: str, score: float, text: str = "text",
                    source: str = "dense") -> RetrievedDocument:
    return RetrievedDocument(chunk_id=chunk_id, text=text, score=score,
                             metadata={}, source=source)


def make_sparse_retriever_with_corpus() -> SparseRetriever:
    sr = SparseRetriever()
    texts = [
        "fuel injection timing adjustment procedure",
        "main engine cooling water system maintenance",
        "fire safety emergency procedures muster",
        "ballast tank inspection and cleaning",
        "electrical switchboard maintenance schedule",
    ]
    ids = [f"chunk_{i}" for i in range(len(texts))]
    sr.build_index(texts=texts, ids=ids)
    return sr


# ---------------------------------------------------------------------------
# SparseRetriever tests
# ---------------------------------------------------------------------------

class TestSparseRetriever:

    def test_build_index_sets_corpus_size(self):
        sr = make_sparse_retriever_with_corpus()
        assert sr.corpus_size == 5

    def test_retrieve_without_index_raises(self):
        sr = SparseRetriever()
        with pytest.raises(RuntimeError, match="not built"):
            sr.retrieve("any query")

    def test_retrieve_returns_results(self):
        sr = make_sparse_retriever_with_corpus()
        results = sr.retrieve("fuel injection", top_k=3)
        assert len(results) >= 1
        assert all(r.score > 0 for r in results)

    def test_retrieve_scores_are_descending(self):
        sr = make_sparse_retriever_with_corpus()
        results = sr.retrieve("maintenance engine cooling", top_k=5)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_retrieve_top_k_respected(self):
        sr = make_sparse_retriever_with_corpus()
        results = sr.retrieve("maintenance", top_k=2)
        assert len(results) <= 2

    def test_exact_match_scores_high(self):
        sr = make_sparse_retriever_with_corpus()
        results = sr.retrieve("fire safety emergency", top_k=5)
        top_id = results[0].chunk_id if results else None
        assert top_id == "chunk_2"

    def test_empty_query_returns_empty(self):
        sr = make_sparse_retriever_with_corpus()
        results = sr.retrieve("", top_k=5)
        assert results == []

    def test_update_index_extends_corpus(self):
        sr = make_sparse_retriever_with_corpus()
        sr.update_index(["new document about radar"], ["chunk_new"])
        assert sr.corpus_size == 6


# ---------------------------------------------------------------------------
# HybridRetriever (RRF) tests
# ---------------------------------------------------------------------------

class TestHybridRetriever:

    def _make_hybrid(self) -> HybridRetriever:
        dense_mock = MagicMock(spec=DenseRetriever)
        sparse = make_sparse_retriever_with_corpus()
        hybrid = HybridRetriever(
            dense_retriever=dense_mock,
            sparse_retriever=sparse,
            dense_weight=0.7,
            sparse_weight=0.3,
        )
        return hybrid, dense_mock

    def test_invalid_weights_raise(self):
        dense_mock = MagicMock(spec=DenseRetriever)
        sparse = SparseRetriever()
        with pytest.raises(ValueError, match="must equal 1.0"):
            HybridRetriever(dense_retriever=dense_mock, sparse_retriever=sparse,
                            dense_weight=0.5, sparse_weight=0.3)

    def test_dense_mode_delegates(self):
        hybrid, dense_mock = self._make_hybrid()
        dense_mock.retrieve.return_value = [_make_dense_result("c1", 0.9)]
        results = hybrid.retrieve("query", top_k=5, mode="dense")
        dense_mock.retrieve.assert_called_once()
        assert len(results) == 1
        assert results[0].source == "dense"

    def test_sparse_mode_returns_bm25(self):
        hybrid, _ = self._make_hybrid()
        results = hybrid.retrieve("fuel injection", top_k=3, mode="sparse")
        assert all(r.source == "sparse" for r in results)

    def test_hybrid_mode_deduplicates_by_chunk_id(self):
        hybrid, dense_mock = self._make_hybrid()
        # dense returns same chunk as sparse
        dense_mock.retrieve.return_value = [
            _make_dense_result("chunk_0", 0.95, "fuel injection timing adjustment procedure"),
            _make_dense_result("chunk_1", 0.80, "main engine cooling"),
        ]
        results = hybrid.retrieve("fuel injection", top_k=5, mode="hybrid")
        chunk_ids = [r.chunk_id for r in results]
        assert len(chunk_ids) == len(set(chunk_ids)), "Duplicate chunk_ids in hybrid results"

    def test_hybrid_results_capped_at_top_k(self):
        hybrid, dense_mock = self._make_hybrid()
        dense_mock.retrieve.return_value = [
            _make_dense_result(f"dense_{i}", 1.0 - i * 0.1) for i in range(10)
        ]
        results = hybrid.retrieve("maintenance", top_k=4, mode="hybrid")
        assert len(results) <= 4

    def test_hybrid_result_type(self):
        hybrid, dense_mock = self._make_hybrid()
        dense_mock.retrieve.return_value = [_make_dense_result("c1", 0.9)]
        results = hybrid.retrieve("query", top_k=5, mode="hybrid")
        for r in results:
            assert isinstance(r, RetrievedDocument)


# ---------------------------------------------------------------------------
# CrossEncoderReranker tests (patched to avoid loading model)
# ---------------------------------------------------------------------------

class TestReranker:

    def test_rerank_empty_returns_empty(self):
        with patch("src.retrieval.reranker.CrossEncoder") as mock_ce:
            reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
            reranker.model = MagicMock()
            reranker.model_name = "test"
            reranker.max_length = 512
            result = reranker.rerank("query", [])
            assert result == []

    def test_rerank_sorts_by_score_descending(self):
        with patch("src.retrieval.reranker.CrossEncoder"):
            reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
            reranker.model = MagicMock()
            reranker.model.predict.return_value = [0.3, 0.9, 0.6]
            reranker.model_name = "test"
            reranker.max_length = 512

            docs = [
                _make_retrieved("c1", 0.5, "text one"),
                _make_retrieved("c2", 0.5, "text two"),
                _make_retrieved("c3", 0.5, "text three"),
            ]
            results = reranker.rerank("query", docs, top_k=3)
            scores = [r.score for r in results]
            assert scores == sorted(scores, reverse=True)

    def test_rerank_top_k_respected(self):
        with patch("src.retrieval.reranker.CrossEncoder"):
            reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
            reranker.model = MagicMock()
            reranker.model.predict.return_value = [0.1, 0.5, 0.9, 0.2]
            reranker.model_name = "test"
            reranker.max_length = 512

            docs = [_make_retrieved(f"c{i}", 0.5) for i in range(4)]
            results = reranker.rerank("query", docs, top_k=2)
            assert len(results) == 2
