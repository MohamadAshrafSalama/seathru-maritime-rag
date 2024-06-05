"""
Cross-encoder reranker for retrieved documents.

A cross-encoder reads the full (query, passage) pair jointly and produces a
calibrated relevance score, which is more accurate than the cosine similarity
from bi-encoder retrieval. Because cross-encoders are slow, we only apply them
to the top-K candidates from the hybrid retriever.
"""

import logging
from typing import List, Optional

from sentence_transformers import CrossEncoder

from src.retrieval.hybrid import RetrievedDocument

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    """
    Rerank a list of RetrievedDocument objects using a cross-encoder model.

    The model scores each (query, document_text) pair and the list is
    re-sorted in descending score order. The rerank_score is stored in
    metadata for debugging and evaluation.

    Model options:
        cross-encoder/ms-marco-MiniLM-L-6-v2   (fast, good quality)
        cross-encoder/ms-marco-MiniLM-L-12-v2  (slower, better quality)
        cross-encoder/ms-marco-electra-base     (best quality, GPU recommended)
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: Optional[str] = None,
        max_length: int = 512,
    ) -> None:
        logger.info("Loading cross-encoder: %s", model_name)
        self.model = CrossEncoder(
            model_name,
            max_length=max_length,
            device=device,
        )
        self.model_name = model_name
        self.max_length = max_length

    def rerank(
        self,
        query: str,
        documents: List[RetrievedDocument],
        top_k: Optional[int] = None,
    ) -> List[RetrievedDocument]:
        """
        Score and re-sort documents by cross-encoder relevance.

        Args:
            query: The user query string.
            documents: Candidate documents from hybrid retrieval.
            top_k: If set, return only the top-k after reranking.

        Returns:
            Documents sorted by cross-encoder score (highest first).
        """
        if not documents:
            return []

        k = top_k if top_k is not None else len(documents)
        pairs = [(query, doc.text) for doc in documents]
        scores = self.model.predict(pairs)

        scored = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)

        reranked: List[RetrievedDocument] = []
        for doc, score in scored[:k]:
            reranked.append(RetrievedDocument(
                chunk_id=doc.chunk_id,
                text=doc.text,
                score=float(score),
                metadata={**doc.metadata, "rerank_score": float(score),
                          "retrieval_score": doc.score},
                source=doc.source,
            ))

        if reranked:
            logger.debug(
                "Reranked %d -> %d docs. Best score: %.4f, Worst: %.4f",
                len(documents),
                len(reranked),
                reranked[0].score,
                reranked[-1].score,
            )
        return reranked

    def score_pair(self, query: str, text: str) -> float:
        """Score a single (query, text) pair. Useful for unit tests."""
        return float(self.model.predict([(query, text)])[0])
