"""
RAG chain: retrieve -> rerank -> build prompt -> call LLM -> parse response.

The system prompt is loaded from configs/generation.yaml and instructs the
model to answer strictly from provided context and cite sources by index.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from src.retrieval.hybrid import HybridRetriever, RetrievedDocument
from src.retrieval.reranker import CrossEncoderReranker
from src.generation.llm_client import LLMClient

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).parents[3] / "configs" / "generation.yaml"


def _load_generation_config(config_path: Path = DEFAULT_CONFIG_PATH) -> Dict:
    if not config_path.exists():
        return {}
    with open(config_path) as f:
        return yaml.safe_load(f).get("generation", {})


class MaritimeRAGChain:
    """
    End-to-end RAG pipeline for maritime technical Q&A.

    Flow:
        1. Retrieve top-K candidates via HybridRetriever (dense + sparse + RRF).
        2. Rerank with CrossEncoderReranker to keep top-N most relevant chunks.
        3. Format chunks as a numbered context block with source labels.
        4. Call LLMClient with system prompt + context + question.
        5. Return answer string and structured source list.
    """

    CONTEXT_TEMPLATE = "[{idx}] (Source: {filename}, page {page})\n{text}"

    def __init__(
        self,
        retriever: HybridRetriever,
        llm_client: LLMClient,
        reranker: Optional[CrossEncoderReranker] = None,
        top_k_retrieve: int = 10,
        top_k_rerank: int = 5,
        config_path: Path = DEFAULT_CONFIG_PATH,
    ) -> None:
        self.retriever = retriever
        self.llm = llm_client
        self.reranker = reranker
        self.top_k_retrieve = top_k_retrieve
        self.top_k_rerank = top_k_rerank

        cfg = _load_generation_config(config_path)
        self.system_prompt: str = cfg.get("system_prompt", self._default_system_prompt())

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def query(
        self,
        question: str,
        filter_dict: Optional[Dict] = None,
        retrieval_mode: str = "hybrid",
    ) -> Dict[str, Any]:
        """
        Run the full RAG pipeline for a single question.

        Args:
            question: The user's natural language question.
            filter_dict: Pinecone metadata filter, e.g. {"category": "safety"}.
            retrieval_mode: "dense", "sparse", or "hybrid".

        Returns:
            Dict with keys:
                answer       : str — generated answer with inline citations
                sources      : list of dicts with filename, page, score, category
                retrieved_docs: int — number of chunks used as context
                question     : str — echoed input
        """
        docs = self.retriever.retrieve(
            query=question,
            top_k=self.top_k_retrieve,
            filter_dict=filter_dict,
            mode=retrieval_mode,
        )

        if self.reranker and docs:
            docs = self.reranker.rerank(
                query=question,
                documents=docs,
                top_k=self.top_k_rerank,
            )

        context_block, sources = self._build_context(docs)

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self._build_user_prompt(question, context_block)},
        ]

        response = self.llm.chat(messages)
        answer = response.content.strip()

        return {
            "answer": answer,
            "sources": sources,
            "retrieved_docs": len(docs),
            "question": question,
            "token_usage": {
                "prompt": response.prompt_tokens,
                "completion": response.completion_tokens,
            },
        }

    def query_with_history(
        self,
        question: str,
        chat_history: List[Dict[str, str]],
        filter_dict: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        RAG query that condenses a follow-up question using prior conversation.

        Uses the last 4 turns to avoid exceeding context limits.
        """
        if chat_history:
            history_text = "\n".join(
                f"{m['role'].capitalize()}: {m['content']}"
                for m in chat_history[-4:]
            )
            condensed_prompt = (
                f"Conversation so far:\n{history_text}\n\n"
                f"Follow-up question: {question}\n\n"
                "Rewrite the follow-up as a fully self-contained standalone question."
            )
            condensed = self.llm.complete(condensed_prompt)
            question = condensed.strip()
            logger.debug("Condensed question: %s", question[:120])

        return self.query(question, filter_dict=filter_dict)

    # ------------------------------------------------------------------
    # Context formatting
    # ------------------------------------------------------------------

    def _build_context(
        self, docs: List[RetrievedDocument]
    ) -> tuple[str, List[Dict]]:
        parts: List[str] = []
        sources: List[Dict] = []

        for i, doc in enumerate(docs, start=1):
            filename = doc.metadata.get("filename", doc.chunk_id)
            page = doc.metadata.get("page_number", "?")
            section = doc.metadata.get("section", "")
            category = doc.metadata.get("category", "general")

            parts.append(self.CONTEXT_TEMPLATE.format(
                idx=i,
                filename=filename,
                page=page,
                text=doc.text,
            ))
            sources.append({
                "index": i,
                "chunk_id": doc.chunk_id,
                "filename": filename,
                "page": page,
                "section": section,
                "category": category,
                "score": round(doc.score, 4),
            })

        return "\n\n---\n\n".join(parts), sources

    @staticmethod
    def _build_user_prompt(question: str, context: str) -> str:
        return (
            f"Context passages:\n\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer (cite sources using [1], [2], etc.):"
        )

    @staticmethod
    def _default_system_prompt() -> str:
        return (
            "You are a maritime technical expert. Answer questions using only "
            "the provided context passages. Cite sources as [1], [2], etc. "
            "If the context does not contain sufficient information, say so explicitly."
        )
