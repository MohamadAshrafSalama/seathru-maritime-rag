"""
Dense retriever: embed query -> search Pinecone -> return scored chunks.

Supports metadata filtering so queries can be scoped to a particular
document category, source file, or section.
"""

import logging
from typing import Dict, List, Optional
from dataclasses import dataclass

from src.vectorstore.embedder import Embedder
from src.vectorstore.pinecone_store import PineconeStore, SearchResult

logger = logging.getLogger(__name__)


@dataclass
class DenseResult:
    """A ranked result from dense retrieval."""
    chunk_id: str
    text: str
    score: float
    metadata: Dict


class DenseRetriever:
    """
    Perform vector similarity search against Pinecone.

    The query string is embedded with the same model used during ingestion,
    then the top-k nearest neighbours are fetched with optional metadata
    pre-filtering.

    Filtering examples (Pinecone filter syntax):
        {"category": {"$eq": "engine_systems"}}
        {"source": {"$in": ["main_engine.pdf", "aux_engine.pdf"]}}
        {"page_number": {"$gte": 10, "$lte": 50}}
    """

    def __init__(
        self,
        store: PineconeStore,
        embedder: Embedder,
    ) -> None:
        self.store = store
        self.embedder = embedder

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filter_dict: Optional[Dict] = None,
    ) -> List[DenseResult]:
        """
        Embed query and return the top-k most similar chunks.

        Args:
            query: Natural language question or keyword phrase.
            top_k: Number of results to return.
            filter_dict: Pinecone metadata filter applied server-side.

        Returns:
            Ranked list of DenseResult (highest score first).
        """
        if not query.strip():
            return []

        query_vec = self.embedder.embed_single(query)
        raw: List[SearchResult] = self.store.query(
            query_embedding=query_vec,
            top_k=top_k,
            filter_dict=filter_dict,
        )

        results = [
            DenseResult(
                chunk_id=r.chunk_id,
                text=r.text,
                score=r.score,
                metadata=r.metadata,
            )
            for r in raw
        ]

        logger.debug(
            "Dense retrieval: query='%s...', top_k=%d, returned=%d",
            query[:50],
            top_k,
            len(results),
        )
        return results

    def retrieve_batch(
        self,
        queries: List[str],
        top_k: int = 10,
        filter_dict: Optional[Dict] = None,
    ) -> List[List[DenseResult]]:
        """Retrieve for multiple queries. Returns a list of result lists."""
        return [self.retrieve(q, top_k, filter_dict) for q in queries]

    def get_scores(
        self,
        query: str,
        chunk_ids: List[str],
    ) -> Dict[str, float]:
        """
        Return similarity scores for specific chunk IDs against a query.
        Useful for evaluation and debugging.
        """
        results = self.retrieve(query, top_k=len(chunk_ids) + 10)
        return {r.chunk_id: r.score for r in results if r.chunk_id in chunk_ids}
