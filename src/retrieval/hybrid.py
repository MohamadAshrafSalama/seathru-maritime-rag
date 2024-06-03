"""
Hybrid retrieval via Reciprocal Rank Fusion (RRF).

RRF combines ranked lists from dense and sparse retrieval without requiring
score normalisation. Each document's fused score is:

    RRF(d) = sum_i [ weight_i / (k + rank_i(d)) ]

where k=60 is a smoothing constant that reduces sensitivity to top-ranked
documents and weight_i allows the caller to favour dense or sparse results.
"""

import logging
from typing import Dict, List, Optional
from dataclasses import dataclass, field

from src.retrieval.dense_retriever import DenseRetriever, DenseResult
from src.retrieval.sparse_retriever import SparseRetriever, SparseResult

logger = logging.getLogger(__name__)


@dataclass
class RetrievedDocument:
    """A document returned by the hybrid retriever."""
    chunk_id: str
    text: str
    score: float
    metadata: Dict
    source: str  # "dense", "sparse", or "hybrid"


class HybridRetriever:
    """
    Combine dense and sparse retrieval with RRF score fusion.

    Both retrievers are called with candidate_multiplier * top_k candidates.
    Their ranked lists are merged by RRF, deduplicated by chunk_id, and the
    top-k results are returned.
    """

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        sparse_retriever: SparseRetriever,
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3,
        rrf_k: int = 60,
        candidate_multiplier: int = 2,
    ) -> None:
        if abs(dense_weight + sparse_weight - 1.0) > 1e-6:
            raise ValueError("dense_weight + sparse_weight must equal 1.0")

        self.dense = dense_retriever
        self.sparse = sparse_retriever
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.rrf_k = rrf_k
        self.candidate_multiplier = candidate_multiplier

    # ------------------------------------------------------------------
    # Primary interface
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filter_dict: Optional[Dict] = None,
        mode: str = "hybrid",
    ) -> List[RetrievedDocument]:
        """
        Retrieve relevant documents.

        Args:
            query: Natural language query.
            top_k: Number of final results.
            filter_dict: Metadata filter forwarded to the dense retriever only.
            mode: "dense", "sparse", or "hybrid".

        Returns:
            Ranked list of RetrievedDocument.
        """
        if mode == "dense":
            return self._wrap_dense(self.dense.retrieve(query, top_k, filter_dict))
        if mode == "sparse":
            return self._wrap_sparse(self.sparse.retrieve(query, top_k))
        return self._hybrid(query, top_k, filter_dict)

    # ------------------------------------------------------------------
    # RRF fusion
    # ------------------------------------------------------------------

    def _hybrid(
        self,
        query: str,
        top_k: int,
        filter_dict: Optional[Dict],
    ) -> List[RetrievedDocument]:
        candidates = top_k * self.candidate_multiplier

        dense_results: List[DenseResult] = self.dense.retrieve(query, candidates, filter_dict)
        sparse_results: List[SparseResult] = self.sparse.retrieve(query, candidates)

        rrf_scores: Dict[str, float] = {}
        doc_map: Dict[str, RetrievedDocument] = {}

        for rank, doc in enumerate(dense_results):
            rrf = self.dense_weight / (self.rrf_k + rank + 1)
            rrf_scores[doc.chunk_id] = rrf_scores.get(doc.chunk_id, 0.0) + rrf
            doc_map[doc.chunk_id] = RetrievedDocument(
                chunk_id=doc.chunk_id,
                text=doc.text,
                score=0.0,
                metadata=doc.metadata,
                source="dense",
            )

        for rank, doc in enumerate(sparse_results):
            rrf = self.sparse_weight / (self.rrf_k + rank + 1)
            rrf_scores[doc.chunk_id] = rrf_scores.get(doc.chunk_id, 0.0) + rrf
            if doc.chunk_id not in doc_map:
                doc_map[doc.chunk_id] = RetrievedDocument(
                    chunk_id=doc.chunk_id,
                    text=doc.text,
                    score=0.0,
                    metadata=doc.metadata,
                    source="sparse",
                )

        ranked_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)

        results: List[RetrievedDocument] = []
        for cid in ranked_ids[:top_k]:
            doc = doc_map[cid]
            source = "hybrid" if (
                any(d.chunk_id == cid for d in dense_results) and
                any(d.chunk_id == cid for d in sparse_results)
            ) else doc.source
            results.append(RetrievedDocument(
                chunk_id=cid,
                text=doc.text,
                score=rrf_scores[cid],
                metadata=doc.metadata,
                source=source,
            ))

        logger.debug(
            "RRF fusion: %d dense + %d sparse -> %d fused (top_k=%d)",
            len(dense_results),
            len(sparse_results),
            len(results),
            top_k,
        )
        return results

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _wrap_dense(results: List[DenseResult]) -> List[RetrievedDocument]:
        return [
            RetrievedDocument(
                chunk_id=r.chunk_id,
                text=r.text,
                score=r.score,
                metadata=r.metadata,
                source="dense",
            )
            for r in results
        ]

    @staticmethod
    def _wrap_sparse(results: List[SparseResult]) -> List[RetrievedDocument]:
        return [
            RetrievedDocument(
                chunk_id=r.chunk_id,
                text=r.text,
                score=r.score,
                metadata=r.metadata,
                source="sparse",
            )
            for r in results
        ]
