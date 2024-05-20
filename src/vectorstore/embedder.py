"""
Embedding engine supporting OpenAI ada-002 and local sentence-transformers.

Handles batch embedding with a tqdm progress bar, exponential-backoff retry
for API failures, and L2 normalisation so cosine similarity equals dot product.
"""

import logging
import time
from typing import List, Optional, Union
from dataclasses import dataclass

import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)


@dataclass
class EmbeddedChunk:
    """A text chunk paired with its normalised embedding vector."""
    chunk_id: str
    text: str
    embedding: List[float]
    metadata: dict


class Embedder:
    """
    Unified embedding interface for OpenAI and sentence-transformers backends.

    Usage:
        # OpenAI backend
        emb = Embedder(backend="openai", model="text-embedding-ada-002")

        # Local backend
        emb = Embedder(backend="local", model="all-MiniLM-L6-v2")

        vectors = emb.embed_texts(["text one", "text two"])
    """

    OPENAI_DIMS = {
        "text-embedding-ada-002": 1536,
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
    }

    def __init__(
        self,
        backend: str = "openai",
        model: str = "text-embedding-ada-002",
        batch_size: int = 256,
        max_retries: int = 3,
        api_key: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        if backend not in ("openai", "local"):
            raise ValueError(f"backend must be 'openai' or 'local', got {backend!r}")

        self.backend = backend
        self.model = model
        self.batch_size = batch_size
        self.max_retries = max_retries
        self._total_tokens: int = 0
        self._client = None
        self._st_model = None

        if backend == "openai":
            from openai import OpenAI
            self._client = OpenAI(api_key=api_key) if api_key else OpenAI()
        else:
            from sentence_transformers import SentenceTransformer
            self._st_model = SentenceTransformer(model, device=device)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed_texts(self, texts: List[str], show_progress: bool = True) -> List[List[float]]:
        """Embed a list of texts, returning L2-normalised vectors."""
        all_embeddings: List[List[float]] = []
        batches = [texts[i: i + self.batch_size] for i in range(0, len(texts), self.batch_size)]

        iterator = tqdm(batches, desc="Embedding", unit="batch") if show_progress else batches
        for batch in iterator:
            vecs = self._embed_batch(batch)
            all_embeddings.extend(vecs)

        return all_embeddings

    def embed_single(self, text: str) -> List[float]:
        """Embed one text string."""
        return self.embed_texts([text], show_progress=False)[0]

    def embed_chunks(
        self,
        chunks: List[dict],
        text_key: str = "text",
        id_key: str = "chunk_id",
    ) -> List[EmbeddedChunk]:
        """Embed a list of chunk dicts and return EmbeddedChunk objects."""
        texts = [c[text_key] for c in chunks]
        embeddings = self.embed_texts(texts)
        return [
            EmbeddedChunk(
                chunk_id=c.get(id_key, str(i)),
                text=c[text_key],
                embedding=emb,
                metadata=c.get("metadata", {}),
            )
            for i, (c, emb) in enumerate(zip(chunks, embeddings))
        ]

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    @staticmethod
    def cosine_similarity(a: List[float], b: List[float]) -> float:
        va = np.array(a, dtype=np.float32)
        vb = np.array(b, dtype=np.float32)
        denom = np.linalg.norm(va) * np.linalg.norm(vb)
        if denom == 0:
            return 0.0
        return float(np.dot(va, vb) / denom)

    # ------------------------------------------------------------------
    # Backend dispatch
    # ------------------------------------------------------------------

    def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        if self.backend == "openai":
            return self._embed_openai(texts)
        return self._embed_local(texts)

    def _embed_openai(self, texts: List[str]) -> List[List[float]]:
        for attempt in range(self.max_retries):
            try:
                response = self._client.embeddings.create(model=self.model, input=texts)
                self._total_tokens += response.usage.total_tokens
                raw = [item.embedding for item in response.data]
                return [self._normalise(v) for v in raw]
            except Exception as exc:
                delay = 2 ** attempt
                logger.warning("OpenAI embedding attempt %d failed: %s. Retrying in %ds",
                               attempt + 1, exc, delay)
                if attempt < self.max_retries - 1:
                    time.sleep(delay)
                else:
                    raise RuntimeError(
                        f"Embedding failed after {self.max_retries} attempts"
                    ) from exc

    def _embed_local(self, texts: List[str]) -> List[List[float]]:
        raw = self._st_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in raw]

    @staticmethod
    def _normalise(vec: List[float]) -> List[float]:
        arr = np.array(vec, dtype=np.float32)
        norm = np.linalg.norm(arr)
        if norm == 0:
            return vec
        return (arr / norm).tolist()
