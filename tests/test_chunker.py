"""
Unit tests for RecursiveChunker.

Covers: basic splitting, overlap injection, section inference,
chunk_size validation, empty input, and hard-split fallback.
"""

import pytest

from src.ingestion.chunker import Chunk, RecursiveChunker


def make_chunker(chunk_size: int = 100, overlap: int = 10) -> RecursiveChunker:
    return RecursiveChunker(chunk_size=chunk_size, chunk_overlap=overlap)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

def test_construction_defaults():
    c = RecursiveChunker()
    assert c.chunk_size == 512
    assert c.chunk_overlap == 50


def test_construction_invalid_overlap():
    with pytest.raises(ValueError, match="chunk_overlap must be smaller"):
        RecursiveChunker(chunk_size=50, chunk_overlap=50)


# ---------------------------------------------------------------------------
# Empty and trivial input
# ---------------------------------------------------------------------------

def test_empty_string_returns_no_chunks():
    chunker = make_chunker()
    assert chunker.chunk_document("") == []


def test_whitespace_only_returns_no_chunks():
    chunker = make_chunker()
    assert chunker.chunk_document("   \n\n  ") == []


def test_short_text_single_chunk():
    chunker = make_chunker(chunk_size=512, overlap=50)
    text = "The engine fuel system must be bled before starting."
    chunks = chunker.chunk_document(text)
    assert len(chunks) == 1
    assert chunks[0].text == text


# ---------------------------------------------------------------------------
# Chunk structure and metadata
# ---------------------------------------------------------------------------

def test_chunks_are_chunk_objects():
    chunker = make_chunker()
    text = "Paragraph one.\n\nParagraph two.\n\nParagraph three."
    chunks = chunker.chunk_document(text, metadata={"source": "manual.pdf"})
    for c in chunks:
        assert isinstance(c, Chunk)
        assert c.chunk_id
        assert c.metadata["source"] == "manual.pdf"
        assert c.token_count > 0


def test_chunk_indices_are_sequential():
    chunker = make_chunker()
    text = " ".join(["word"] * 200)
    chunks = chunker.chunk_document(text)
    for expected_i, chunk in enumerate(chunks):
        assert chunk.chunk_index == expected_i


def test_metadata_propagates_to_all_chunks():
    chunker = make_chunker()
    meta = {"filename": "engine_manual.pdf", "page_number": 12, "category": "engine_systems"}
    text = "A" * 50 + "\n\n" + "B" * 50 + "\n\n" + "C" * 50
    chunks = chunker.chunk_document(text, metadata=meta)
    for chunk in chunks:
        assert chunk.metadata["filename"] == "engine_manual.pdf"
        assert chunk.metadata["page_number"] == 12


# ---------------------------------------------------------------------------
# Chunk size constraints
# ---------------------------------------------------------------------------

def test_no_chunk_exceeds_chunk_size_by_many_tokens():
    chunker = RecursiveChunker(chunk_size=80, chunk_overlap=10)
    # 500 words should produce multiple chunks
    text = " ".join([f"word{i}" for i in range(500)])
    chunks = chunker.chunk_document(text)
    assert len(chunks) > 1
    for chunk in chunks:
        # allow modest overshoot from overlap prepending
        assert chunk.token_count <= chunker.chunk_size + chunker.chunk_overlap + 5


# ---------------------------------------------------------------------------
# Overlap
# ---------------------------------------------------------------------------

def test_overlap_text_appears_in_consecutive_chunks():
    """The tail of chunk N should appear at the start of chunk N+1."""
    chunker = RecursiveChunker(chunk_size=60, chunk_overlap=15)
    # build text where chunks definitely split
    text = " ".join([f"token{i}" for i in range(120)])
    chunks = chunker.chunk_document(text)
    if len(chunks) < 2:
        pytest.skip("Not enough chunks to test overlap")

    for i in range(len(chunks) - 1):
        prev_words = set(chunks[i].text.split())
        next_words = set(chunks[i + 1].text.split())
        shared = prev_words & next_words
        # there should be some shared tokens due to overlap
        assert len(shared) > 0, f"No overlap between chunk {i} and {i+1}"


# ---------------------------------------------------------------------------
# Section inference
# ---------------------------------------------------------------------------

def test_section_inferred_from_heading():
    chunker = make_chunker(chunk_size=200)
    text = "# Fuel System\n\nThe fuel system consists of supply and return lines."
    chunks = chunker.chunk_document(text)
    assert any(c.metadata.get("section") == "Fuel System" for c in chunks)


def test_no_section_when_no_heading():
    chunker = make_chunker(chunk_size=200)
    text = "Plain text without any markdown heading."
    chunks = chunker.chunk_document(text)
    for c in chunks:
        assert c.metadata.get("section", "") == ""


# ---------------------------------------------------------------------------
# Long document
# ---------------------------------------------------------------------------

def test_long_document_produces_multiple_chunks():
    chunker = RecursiveChunker(chunk_size=100, chunk_overlap=20)
    # ~1000 tokens of text
    text = " ".join([f"maritime_term_{i}" for i in range(800)])
    chunks = chunker.chunk_document(text)
    assert len(chunks) >= 5
