"""
Pinecone vector store for maritime document embeddings.

Supports upsert, query with metadata filtering, delete by ID or filter,
namespace management for versioning, and index statistics.
"""

import logging
from typing import Dict, List, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

_PINECONE_AVAILABLE = True
try:
    from pinecone import Pinecone, ServerlessSpec
except ImportError:
    _PINECONE_AVAILABLE = False


@dataclass
class SearchResult:
    """A single ranked result from Pinecone."""
    chunk_id: str
    score: float
    text: str
    metadata: Dict


class PineconeStore:
    """
    Interface to a Pinecone index for maritime RAG.

    Namespaces are used to version document collections — e.g. "v1", "v2" —
    so old and new indices can coexist during re-ingestion.

    Metadata stored per vector:
        text          : raw chunk text (retrieved on query)
        source        : original file path
        filename      : basename of the source file
        page_number   : page where the chunk originates
        section       : inferred section heading
        category      : document category (engine_systems, safety, etc.)
        chunk_index   : position of this chunk within the document
    """

    def __init__(
        self,
        api_key: str,
        index_name: str,
        namespace: str = "v1",
        dimension: int = 1536,
        metric: str = "cosine",
    ) -> None:
        if not _PINECONE_AVAILABLE:
            raise ImportError("pinecone-client is not installed. Run: pip install pinecone-client")

        self.pc = Pinecone(api_key=api_key)
        self.index_name = index_name
        self.namespace = namespace
        self.dimension = dimension
        self.metric = metric

        existing = [idx.name for idx in self.pc.list_indexes()]
        if index_name not in existing:
            logger.info("Creating Pinecone index '%s' (dim=%d, metric=%s)",
                        index_name, dimension, metric)
            self.pc.create_index(
                name=index_name,
                dimension=dimension,
                metric=metric,
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )

        self.index = self.pc.Index(index_name)
        logger.info("Connected to Pinecone index '%s' / namespace '%s'", index_name, namespace)

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def upsert(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict],
        batch_size: int = 100,
    ) -> int:
        """
        Upsert vectors with metadata into the configured namespace.

        Returns total number of vectors upserted.
        """
        if not (len(ids) == len(embeddings) == len(metadatas)):
            raise ValueError("ids, embeddings, and metadatas must have the same length")

        total = 0
        for i in range(0, len(ids), batch_size):
            batch_ids = ids[i: i + batch_size]
            batch_embs = embeddings[i: i + batch_size]
            batch_meta = metadatas[i: i + batch_size]

            vectors = [
                {"id": vid, "values": emb, "metadata": meta}
                for vid, emb, meta in zip(batch_ids, batch_embs, batch_meta)
            ]
            self.index.upsert(vectors=vectors, namespace=self.namespace)
            total += len(vectors)
            logger.info("Upserted %d / %d vectors", total, len(ids))

        return total

    def delete_by_ids(self, ids: List[str]) -> None:
        """Delete specific vectors by ID."""
        self.index.delete(ids=ids, namespace=self.namespace)
        logger.info("Deleted %d vectors by ID", len(ids))

    def delete_by_filter(self, filter_dict: Dict) -> None:
        """Delete all vectors matching a metadata filter."""
        self.index.delete(filter=filter_dict, namespace=self.namespace)
        logger.info("Deleted vectors matching filter: %s", filter_dict)

    def delete_namespace(self) -> None:
        """Delete all vectors in the current namespace."""
        self.index.delete(delete_all=True, namespace=self.namespace)
        logger.warning("Deleted all vectors in namespace '%s'", self.namespace)

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def query(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        filter_dict: Optional[Dict] = None,
        include_metadata: bool = True,
    ) -> List[SearchResult]:
        """
        Query for the nearest neighbours of query_embedding.

        Args:
            query_embedding: The query vector (must match index dimension).
            top_k: Number of results to return.
            filter_dict: Pinecone metadata filter, e.g. {"category": {"$eq": "safety"}}.
            include_metadata: Whether to fetch metadata (always True for RAG).

        Returns:
            List of SearchResult sorted by descending score.
        """
        kwargs: Dict = {
            "vector": query_embedding,
            "top_k": top_k,
            "namespace": self.namespace,
            "include_metadata": include_metadata,
        }
        if filter_dict:
            kwargs["filter"] = filter_dict

        response = self.index.query(**kwargs)
        results: List[SearchResult] = []

        for match in response.matches:
            meta = dict(match.metadata or {})
            text = meta.pop("text", "")
            results.append(SearchResult(
                chunk_id=match.id,
                score=float(match.score),
                text=text,
                metadata=meta,
            ))

        return results

    def fetch_by_ids(self, ids: List[str]) -> Dict[str, SearchResult]:
        """Fetch specific vectors by ID."""
        response = self.index.fetch(ids=ids, namespace=self.namespace)
        out: Dict[str, SearchResult] = {}
        for vid, vec in response.vectors.items():
            meta = dict(vec.metadata or {})
            text = meta.pop("text", "")
            out[vid] = SearchResult(chunk_id=vid, score=1.0, text=text, metadata=meta)
        return out

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def get_stats(self) -> Dict:
        """Return index statistics including per-namespace vector counts."""
        stats = self.index.describe_index_stats()
        return {
            "total_vectors": stats.total_vector_count,
            "dimension": stats.dimension,
            "namespaces": {
                ns: info.vector_count
                for ns, info in (stats.namespaces or {}).items()
            },
        }

    def switch_namespace(self, namespace: str) -> None:
        """Point this store at a different namespace without reconnecting."""
        logger.info("Switching namespace: '%s' -> '%s'", self.namespace, namespace)
        self.namespace = namespace
