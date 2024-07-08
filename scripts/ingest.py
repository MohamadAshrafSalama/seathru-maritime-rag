"""
CLI ingestion pipeline: parse -> chunk -> embed -> upsert to Pinecone.

Also builds the BM25 sparse index and saves corpus texts for later retrieval.

Usage:
    python scripts/ingest.py --source-dir /path/to/manuals --namespace v1
    python scripts/ingest.py --source-dir /path/to/manuals --namespace v2 --dry-run
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import yaml

from src.ingestion.pdf_parser import PDFParser
from src.ingestion.docx_parser import DOCXParser
from src.ingestion.chunker import RecursiveChunker
from src.vectorstore.embedder import Embedder
from src.vectorstore.pinecone_store import PineconeStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _infer_category(filename: str) -> str:
    lower = filename.lower()
    if any(k in lower for k in ["emergency", "safety", "drill"]):
        return "emergency_procedures"
    if any(k in lower for k in ["engine", "propulsion", "diesel"]):
        return "engine_systems"
    if any(k in lower for k in ["electrical", "schematic", "switchboard"]):
        return "electrical"
    if any(k in lower for k in ["navigation", "bridge", "radar"]):
        return "navigation"
    if any(k in lower for k in ["cargo", "loading", "ballast"]):
        return "cargo_operations"
    if any(k in lower for k in ["maintenance", "repair", "inspection"]):
        return "maintenance"
    if any(k in lower for k in ["regulation", "solas", "marpol"]):
        return "regulations"
    return "general"


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest maritime documents into Pinecone")
    parser.add_argument("--source-dir", required=True, help="Directory containing PDFs and DOCXs")
    parser.add_argument("--namespace", default="v1", help="Pinecone namespace (default: v1)")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=100, help="Pinecone upsert batch size")
    parser.add_argument("--corpus-out", default="data/corpus.jsonl",
                        help="Save chunk corpus for BM25 rebuilding")
    parser.add_argument("--dry-run", action="store_true",
                        help="Parse and chunk but do not upsert to Pinecone")
    args = parser.parse_args()

    source_dir = Path(args.source_dir)
    if not source_dir.exists():
        logger.error("Source directory does not exist: %s", source_dir)
        sys.exit(1)

    files = sorted(
        p for p in source_dir.rglob("*")
        if p.suffix.lower() in (".pdf", ".docx")
    )
    if not files:
        logger.error("No PDF or DOCX files found in %s", source_dir)
        sys.exit(1)

    logger.info("Found %d documents in %s", len(files), source_dir)

    chunker = RecursiveChunker(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    embedder = Embedder(backend="openai", model="text-embedding-ada-002")

    if not args.dry_run:
        store = PineconeStore(
            api_key=os.environ["PINECONE_API_KEY"],
            index_name=os.environ["PINECONE_INDEX_NAME"],
            namespace=args.namespace,
        )

    pdf_parser = PDFParser()
    docx_parser = DOCXParser()
    all_corpus: list = []
    total_chunks = 0

    for file_path in files:
        logger.info("Processing: %s", file_path.name)
        try:
            if file_path.suffix.lower() == ".pdf":
                parsed = pdf_parser.parse_file(file_path)
            else:
                parsed = docx_parser.parse_file(file_path)
        except Exception as exc:
            logger.warning("Failed to parse %s: %s", file_path.name, exc)
            continue

        base_meta = parsed.metadata if hasattr(parsed, "metadata") else {}
        base_meta["category"] = _infer_category(file_path.name)
        base_meta["filename"] = file_path.name

        chunks = chunker.chunk_document(parsed.content, metadata=base_meta)
        if not chunks:
            logger.warning("No chunks extracted from %s", file_path.name)
            continue

        for chunk in chunks:
            all_corpus.append({
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "metadata": chunk.metadata,
            })

        if not args.dry_run:
            embedded = embedder.embed_chunks(
                [{"chunk_id": c.chunk_id, "text": c.text, "metadata": c.metadata} for c in chunks]
            )
            ids = [e.chunk_id for e in embedded]
            vecs = [e.embedding for e in embedded]
            metas = [{**e.metadata, "text": e.text} for e in embedded]
            store.upsert(ids=ids, embeddings=vecs, metadatas=metas, batch_size=args.batch_size)

        total_chunks += len(chunks)
        logger.info("  -> %d chunks", len(chunks))

    # save corpus for BM25 rebuild
    corpus_path = Path(args.corpus_out)
    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    with open(corpus_path, "w") as f:
        for record in all_corpus:
            f.write(json.dumps(record) + "\n")

    logger.info(
        "Ingestion complete: %d documents, %d chunks total. Corpus saved to %s",
        len(files), total_chunks, corpus_path,
    )


if __name__ == "__main__":
    main()
