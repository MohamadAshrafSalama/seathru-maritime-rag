"""
FastAPI server for the SeaThru maritime RAG system.

Endpoints:
    POST /chat    - Query the RAG pipeline; returns answer + citations.
    GET  /health  - Liveness check; indicates whether pipeline is ready.
    POST /ingest  - Upload a PDF or DOCX document and ingest it in-place.
"""

import logging
import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional

import yaml
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.ingestion.pdf_parser import PDFParser
from src.ingestion.docx_parser import DOCXParser
from src.ingestion.chunker import RecursiveChunker
from src.vectorstore.embedder import Embedder
from src.vectorstore.pinecone_store import PineconeStore
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.sparse_retriever import SparseRetriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.generation.llm_client import LLMClient
from src.generation.rag_chain import MaritimeRAGChain

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------

def _load_config() -> Dict:
    configs = {}
    for name in ("ingestion", "retrieval", "generation"):
        path = Path(f"configs/{name}.yaml")
        if path.exists():
            with open(path) as f:
                configs[name] = yaml.safe_load(f)
    return configs


# ---------------------------------------------------------------------------
# Global state (initialised on startup)
# ---------------------------------------------------------------------------

_rag_chain: Optional[MaritimeRAGChain] = None
_chunker: Optional[RecursiveChunker] = None
_embedder: Optional[Embedder] = None
_store: Optional[PineconeStore] = None
_sparse: Optional[SparseRetriever] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _rag_chain, _chunker, _embedder, _store, _sparse

    cfg = _load_config()
    ing_cfg = cfg.get("ingestion", {}).get("ingestion", {})
    ret_cfg = cfg.get("retrieval", {}).get("retrieval", {})
    gen_cfg = cfg.get("generation", {}).get("generation", {})

    _chunker = RecursiveChunker(
        chunk_size=ing_cfg.get("chunk_size", 512),
        chunk_overlap=ing_cfg.get("chunk_overlap", 50),
    )

    _embedder = Embedder(
        backend="openai",
        model="text-embedding-ada-002",
    )

    _store = PineconeStore(
        api_key=os.environ["PINECONE_API_KEY"],
        index_name=os.environ["PINECONE_INDEX_NAME"],
        namespace=os.environ.get("PINECONE_NAMESPACE", "v1"),
    )

    dense_retriever = DenseRetriever(store=_store, embedder=_embedder)
    _sparse = SparseRetriever(
        k1=ret_cfg.get("sparse", {}).get("k1", 1.5),
        b=ret_cfg.get("sparse", {}).get("b", 0.75),
    )

    hybrid = HybridRetriever(
        dense_retriever=dense_retriever,
        sparse_retriever=_sparse,
        dense_weight=ret_cfg.get("dense", {}).get("weight", 0.7),
        sparse_weight=ret_cfg.get("sparse", {}).get("weight", 0.3),
        rrf_k=ret_cfg.get("hybrid", {}).get("rrf_k", 60),
    )

    reranker = CrossEncoderReranker(
        model_name=ret_cfg.get("reranker", {}).get("model",
                              "cross-encoder/ms-marco-MiniLM-L-6-v2"),
    )

    llm = LLMClient(
        model=gen_cfg.get("model", "gpt-4-turbo-preview"),
        temperature=gen_cfg.get("temperature", 0.1),
        max_tokens=gen_cfg.get("max_tokens", 1024),
    )

    _rag_chain = MaritimeRAGChain(
        retriever=hybrid,
        llm_client=llm,
        reranker=reranker,
        top_k_retrieve=ret_cfg.get("top_k", 10),
        top_k_rerank=ret_cfg.get("rerank_top_k", 5),
    )

    logger.info("RAG pipeline ready")
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="SeaThru Maritime RAG",
    description="Q&A over ship technical manuals with source citations",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    question: str = Field(..., min_length=3)
    chat_history: Optional[List[Dict[str, str]]] = None
    filter_category: Optional[str] = None
    retrieval_mode: str = "hybrid"


class SourceInfo(BaseModel):
    index: int
    filename: str
    page: object
    section: str
    category: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceInfo]
    retrieved_docs: int
    question: str


class IngestResponse(BaseModel):
    filename: str
    chunks_ingested: int
    namespace: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Query the maritime RAG system."""
    if _rag_chain is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialised")

    filter_dict = None
    if request.filter_category:
        filter_dict = {"category": {"$eq": request.filter_category}}

    try:
        if request.chat_history:
            result = _rag_chain.query_with_history(
                question=request.question,
                chat_history=request.chat_history,
                filter_dict=filter_dict,
            )
        else:
            result = _rag_chain.query(
                question=request.question,
                filter_dict=filter_dict,
                retrieval_mode=request.retrieval_mode,
            )
    except Exception as exc:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=str(exc))

    sources = [SourceInfo(**s) for s in result["sources"]]
    return ChatResponse(
        answer=result["answer"],
        sources=sources,
        retrieved_docs=result["retrieved_docs"],
        question=result["question"],
    )


@app.get("/health")
async def health():
    return {"status": "ok", "pipeline_ready": _rag_chain is not None}


@app.post("/ingest", response_model=IngestResponse)
async def ingest(
    file: UploadFile = File(...),
    namespace: str = Query(default="v1"),
    category: Optional[str] = Query(default=None),
):
    """
    Upload a PDF or DOCX document and ingest it into Pinecone.

    The document is parsed, chunked, embedded, and upserted into the
    specified namespace. The sparse (BM25) index is NOT automatically
    updated here — rebuild it with scripts/ingest.py for production use.
    """
    if _store is None or _embedder is None or _chunker is None:
        raise HTTPException(status_code=503, detail="Ingestion pipeline not ready")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in (".pdf", ".docx"):
        raise HTTPException(status_code=400, detail="Only PDF and DOCX files are supported")

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        if suffix == ".pdf":
            parser = PDFParser()
            parsed = parser.parse_file(tmp_path)
            content = parsed.content
            base_meta = parsed.metadata
        else:
            parser = DOCXParser()
            parsed = parser.parse_file(tmp_path)
            content = parsed.content
            base_meta = parsed.metadata

        base_meta["filename"] = file.filename
        if category:
            base_meta["category"] = category

        chunks = _chunker.chunk_document(content, metadata=base_meta)
        if not chunks:
            raise HTTPException(status_code=422, detail="No text could be extracted")

        chunk_dicts = [
            {"chunk_id": c.chunk_id, "text": c.text, "metadata": c.metadata}
            for c in chunks
        ]
        embedded = _embedder.embed_chunks(chunk_dicts)

        prev_ns = _store.namespace
        _store.switch_namespace(namespace)
        ids = [e.chunk_id for e in embedded]
        vecs = [e.embedding for e in embedded]
        metas = [{**e.metadata, "text": e.text} for e in embedded]
        _store.upsert(ids=ids, embeddings=vecs, metadatas=metas)
        _store.switch_namespace(prev_ns)

    finally:
        tmp_path.unlink(missing_ok=True)

    logger.info("Ingested %s: %d chunks into namespace '%s'", file.filename, len(chunks), namespace)
    return IngestResponse(
        filename=file.filename,
        chunks_ingested=len(chunks),
        namespace=namespace,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
