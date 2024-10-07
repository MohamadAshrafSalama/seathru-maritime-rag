"""
Recursive character splitter with configurable overlap.

Splits by paragraphs first, then sentences, then words — preserving as much
semantic coherence as possible at each level. Attaches source, page, and
section metadata to every chunk for citation in the generation step.
"""

import re
import hashlib
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

import tiktoken

logger = logging.getLogger(__name__)

DEFAULT_SEPARATORS = [
    "\n\n\n",   # major section breaks (e.g., between procedure groups)
    "\n\n",     # paragraph boundaries
    "\n",       # line breaks
    ". ",       # sentence boundaries
    "! ",
    "? ",
    " ",        # word boundaries (last resort before hard split)
]


@dataclass
class Chunk:
    """A text chunk with full positional and source metadata."""
    chunk_id: str
    text: str
    metadata: Dict
    chunk_index: int
    token_count: int

    @classmethod
    def build(
        cls,
        text: str,
        index: int,
        base_metadata: Dict,
        encoder: tiktoken.Encoding,
    ) -> "Chunk":
        token_count = len(encoder.encode(text))
        meta = {**base_metadata, "chunk_index": index, "token_count": token_count}
        chunk_id = hashlib.md5(f"{meta.get('source','')}-{index}-{text[:60]}".encode()).hexdigest()
        return cls(
            chunk_id=chunk_id,
            text=text,
            metadata=meta,
            chunk_index=index,
            token_count=token_count,
        )


class RecursiveChunker:
    """
    Split documents into overlapping chunks using a hierarchy of separators.

    Algorithm:
      1. Try to split by the coarsest separator (paragraph groups).
      2. If a resulting piece is still larger than chunk_size, recurse with
         the next finer separator.
      3. Merge adjacent small pieces up to chunk_size.
      4. Prepend the trailing overlap_tokens of the previous chunk to each
         new chunk so context is not lost at boundaries.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        separators: Optional[List[str]] = None,
        tokenizer_model: str = "cl100k_base",
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or DEFAULT_SEPARATORS
        self._enc = tiktoken.get_encoding(tokenizer_model)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk_document(
        self,
        text: str,
        metadata: Optional[Dict] = None,
    ) -> List[Chunk]:
        """
        Split a full document string into Chunk objects.

        Args:
            text: Raw document text (may include Markdown headings from docx_parser).
            metadata: Base metadata applied to every chunk (source, filename, etc.).

        Returns:
            Ordered list of Chunk objects.
        """
        metadata = metadata or {}
        if not text.strip():
            return []

        raw_pieces = self._recursive_split(text, self.separators)
        merged_texts = self._merge_with_overlap(raw_pieces)

        chunks: List[Chunk] = []
        for i, chunk_text in enumerate(merged_texts):
            if not chunk_text.strip():
                continue
            section = self._infer_section(chunk_text)
            meta = {**metadata, "section": section}
            chunks.append(Chunk.build(chunk_text, i, meta, self._enc))

        logger.debug("Chunked document into %d chunks (size=%d, overlap=%d)",
                     len(chunks), self.chunk_size, self.chunk_overlap)
        return chunks

    # ------------------------------------------------------------------
    # Splitting logic
    # ------------------------------------------------------------------

    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split text honouring the separator hierarchy."""
        if not text.strip():
            return []
        if self._token_len(text) <= self.chunk_size:
            return [text]
        if not separators:
            return self._hard_split(text)

        sep = separators[0]
        rest = separators[1:]
        parts = text.split(sep)

        if len(parts) <= 1:
            return self._recursive_split(text, rest)

        result: List[str] = []
        current = ""
        for part in parts:
            candidate = (current + sep + part) if current else part
            if self._token_len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current.strip():
                    result.append(current.strip())
                if self._token_len(part) > self.chunk_size:
                    result.extend(self._recursive_split(part, rest))
                    current = ""
                else:
                    current = part

        if current.strip():
            result.append(current.strip())

        return result

    def _hard_split(self, text: str) -> List[str]:
        """Token-level hard split when no separator works."""
        tokens = self._enc.encode(text)
        chunks: List[str] = []
        start = 0
        while start < len(tokens):
            end = min(start + self.chunk_size, len(tokens))
            piece = self._enc.decode(tokens[start:end]).strip()
            if piece:
                chunks.append(piece)
            start = end
        return chunks

    def _merge_with_overlap(self, pieces: List[str]) -> List[str]:
        """
        Merge small consecutive pieces, then add trailing overlap from the
        previous chunk to the start of the next.
        """
        if not pieces:
            return []

        merged: List[str] = []
        current = pieces[0]

        for piece in pieces[1:]:
            candidate = current + "\n\n" + piece
            if self._token_len(candidate) <= self.chunk_size:
                current = candidate
            else:
                merged.append(current)
                overlap = self._trailing_overlap(current)
                current = (overlap + "\n\n" + piece) if overlap else piece

        if current.strip():
            merged.append(current)

        return merged

    def _trailing_overlap(self, text: str) -> str:
        """Return the last chunk_overlap tokens of text as a string."""
        if self.chunk_overlap <= 0:
            return ""
        tokens = self._enc.encode(text)
        if len(tokens) <= self.chunk_overlap:
            return text
        return self._enc.decode(tokens[-self.chunk_overlap:]).strip()

    def _token_len(self, text: str) -> int:
        return len(self._enc.encode(text))

    @staticmethod
    def _infer_section(text: str) -> str:
        """Extract the first Markdown heading found in the chunk, if any."""
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                return re.sub(r"^#+\s*", "", stripped)
        return ""

