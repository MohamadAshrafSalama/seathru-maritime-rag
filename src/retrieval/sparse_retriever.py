"""
Sparse BM25 retriever using rank_bm25.

BM25 excels at exact-term matching — part numbers, regulation identifiers,
chemical names, and other domain-specific strings that semantic search
may not capture reliably.

The corpus index is built in memory from all ingested chunks and must be
rebuilt whenever new documents are added. For production use, persist the
corpus texts alongside the Pinecone index so the BM25 index can be
reconstructed on startup without re-reading from disk.
"""

import logging
import re
import string
from typing import Dict, List, Optional
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

_STOP_WORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "not", "no", "this", "that",
    "it", "its", "as", "by", "from", "up", "about", "into", "than",
})


@dataclass
class SparseResult:
    """A ranked result from BM25 retrieval."""
    chunk_id: str
    text: str
    score: float
    metadata: Dict


class SparseRetriever:
    """
    BM25Okapi retriever over the full document corpus.

    Building the index:
        retriever = SparseRetriever()
        retriever.build_index(texts=chunk_texts, ids=chunk_ids, metadatas=chunk_metas)

    Querying:
        results = retriever.retrieve("fuel injection timing", top_k=10)
    """

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
        remove_stopwords: bool = True,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        self.remove_stopwords = remove_stopwords

        self._bm25: Optional[BM25Okapi] = None
        self._corpus_texts: List[str] = []
        self._corpus_ids: List[str] = []
        self._corpus_meta: List[Dict] = []

    # ------------------------------------------------------------------
    # Index management
    # ------------------------------------------------------------------

    def build_index(
        self,
        texts: List[str],
        ids: List[str],
        metadatas: Optional[List[Dict]] = None,
    ) -> None:
        """
        Build the BM25 index from a list of document texts.

        Args:
            texts: Raw text of each chunk.
            ids: Corresponding chunk IDs (must align with texts).
            metadatas: Optional per-chunk metadata dicts.
        """
        if len(texts) != len(ids):
            raise ValueError("texts and ids must have equal length")

        self._corpus_texts = texts
        self._corpus_ids = ids
        self._corpus_meta = metadatas or [{} for _ in texts]

        tokenised = [self._tokenise(t) for t in texts]
        self._bm25 = BM25Okapi(tokenised, k1=self.k1, b=self.b, epsilon=self.epsilon)
        logger.info("Built BM25 index with %d documents", len(texts))

    def update_index(
        self,
        new_texts: List[str],
        new_ids: List[str],
        new_metadatas: Optional[List[Dict]] = None,
    ) -> None:
        """Append new documents to the corpus and rebuild the index."""
        self._corpus_texts.extend(new_texts)
        self._corpus_ids.extend(new_ids)
        self._corpus_meta.extend(new_metadatas or [{} for _ in new_texts])
        self.build_index(self._corpus_texts, self._corpus_ids, self._corpus_meta)

    @property
    def corpus_size(self) -> int:
        return len(self._corpus_texts)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(self, query: str, top_k: int = 10) -> List[SparseResult]:
        """
        Return the top-k BM25-scored chunks for a query.

        Chunks with score == 0 (no term overlap) are excluded.
        """
        if self._bm25 is None:
            raise RuntimeError("BM25 index not built. Call build_index() first.")
        if not query.strip():
            return []

        tokenised_query = self._tokenise(query)
        scores = self._bm25.get_scores(tokenised_query)

        indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results: List[SparseResult] = []
        for idx in indices:
            if scores[idx] <= 0:
                break
            results.append(SparseResult(
                chunk_id=self._corpus_ids[idx],
                text=self._corpus_texts[idx],
                score=float(scores[idx]),
                metadata=self._corpus_meta[idx],
            ))

        logger.debug(
            "BM25 retrieval: '%s...', top_k=%d, returned=%d (non-zero)",
            query[:50],
            top_k,
            len(results),
        )
        return results

    def get_all_scores(self, query: str) -> Dict[str, float]:
        """Return BM25 scores for every document in the corpus."""
        if self._bm25 is None:
            raise RuntimeError("BM25 index not built.")
        tokenised_query = self._tokenise(query)
        scores = self._bm25.get_scores(tokenised_query)
        return {self._corpus_ids[i]: float(scores[i]) for i in range(len(scores))}

    # ------------------------------------------------------------------
    # Tokenisation
    # ------------------------------------------------------------------

    def _tokenise(self, text: str) -> List[str]:
        """Lowercase, strip punctuation, remove stop words."""
        text = text.lower()
        text = re.sub(r"[" + re.escape(string.punctuation) + r"]", " ", text)
        tokens = text.split()
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in _STOP_WORDS and len(t) > 1]
        return tokens
