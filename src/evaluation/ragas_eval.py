"""
RAGAS-based evaluation for the maritime RAG system.

Computes three core RAGAS metrics:
  - Faithfulness      : fraction of answer claims supported by the retrieved context
  - Context Relevancy : how relevant the retrieved passages are to the question
  - Answer Correctness: similarity between the generated answer and the reference

RAGAS requires the ragas library (pip install ragas) and an OpenAI key for its
LLM-based metrics. If ragas is unavailable, the module falls back to
lightweight heuristic approximations so the rest of the system still functions.
"""

import logging
import re
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

_RAGAS_AVAILABLE = True
try:
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        context_relevancy,
        answer_correctness,
    )
    from datasets import Dataset as HFDataset
except ImportError:
    _RAGAS_AVAILABLE = False
    logger.warning(
        "ragas library not installed. Falling back to heuristic metrics. "
        "Install with: pip install ragas"
    )


class RagasEvaluator:
    """
    Evaluate a RAG pipeline using RAGAS metrics.

    If the ragas library is installed, each metric is computed by an LLM judge.
    Otherwise heuristic approximations are used (useful for CI / offline testing).

    Args:
        use_ragas: Force ragas on/off regardless of installation status.
    """

    def __init__(self, use_ragas: Optional[bool] = None) -> None:
        if use_ragas is None:
            self.use_ragas = _RAGAS_AVAILABLE
        else:
            self.use_ragas = use_ragas and _RAGAS_AVAILABLE

        if self.use_ragas:
            self.metrics = [faithfulness, context_relevancy, answer_correctness]
            logger.info("RagasEvaluator initialised with RAGAS library")
        else:
            logger.info("RagasEvaluator initialised with heuristic fallbacks")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        questions: List[str],
        answers: List[str],
        contexts: List[List[str]],
        references: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        """
        Compute RAGAS metrics over a batch.

        Args:
            questions: User questions.
            answers: Generated answers from the RAG pipeline.
            contexts: List of retrieved passage lists (one per question).
            references: Optional ground-truth answers (required for answer_correctness).

        Returns:
            Dict with keys: faithfulness, context_relevancy, answer_correctness.
        """
        if self.use_ragas:
            return self._ragas_evaluate(questions, answers, contexts, references)
        return self._heuristic_evaluate(questions, answers, contexts, references)

    def evaluate_single(
        self,
        question: str,
        answer: str,
        retrieved_chunks: List[str],
        reference: Optional[str] = None,
    ) -> Dict[str, float]:
        """Evaluate a single example."""
        refs = [reference] if reference else None
        return self.evaluate([question], [answer], [retrieved_chunks], refs)

    # ------------------------------------------------------------------
    # RAGAS backend
    # ------------------------------------------------------------------

    def _ragas_evaluate(
        self,
        questions: List[str],
        answers: List[str],
        contexts: List[List[str]],
        references: Optional[List[str]],
    ) -> Dict[str, float]:
        data: Dict[str, Any] = {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
        }
        if references:
            data["ground_truth"] = references

        dataset = HFDataset.from_dict(data)
        result = evaluate(dataset, metrics=self.metrics)
        return {k: round(float(v), 4) for k, v in result.items()}

    # ------------------------------------------------------------------
    # Heuristic fallbacks
    # ------------------------------------------------------------------

    def _heuristic_evaluate(
        self,
        questions: List[str],
        answers: List[str],
        contexts: List[List[str]],
        references: Optional[List[str]],
    ) -> Dict[str, float]:
        faith_scores: List[float] = []
        ctx_rel_scores: List[float] = []
        corr_scores: List[float] = []

        for i, (q, a, ctx) in enumerate(zip(questions, answers, contexts)):
            faith_scores.append(self._faithfulness(a, ctx))
            ctx_rel_scores.append(self._context_relevancy(q, ctx))
            if references:
                corr_scores.append(self._answer_correctness(a, references[i]))

        metrics: Dict[str, float] = {
            "faithfulness": round(float(np.mean(faith_scores)), 4) if faith_scores else 0.0,
            "context_relevancy": round(float(np.mean(ctx_rel_scores)), 4) if ctx_rel_scores else 0.0,
        }
        if corr_scores:
            metrics["answer_correctness"] = round(float(np.mean(corr_scores)), 4)

        return metrics

    def _faithfulness(self, answer: str, contexts: List[str]) -> float:
        """Check what fraction of answer sentences have grounding in context."""
        sentences = [s.strip() for s in re.split(r"[.!?]+", answer) if s.strip()]
        if not sentences:
            return 1.0
        combined_ctx = " ".join(contexts).lower()
        supported = 0
        for sent in sentences:
            words = [w for w in self._normalise(sent).split() if len(w) > 3]
            if not words:
                supported += 1
                continue
            hits = sum(1 for w in words if w in combined_ctx)
            if hits / len(words) >= 0.5:
                supported += 1
        return supported / len(sentences)

    @staticmethod
    def _context_relevancy(question: str, contexts: List[str]) -> float:
        """Term overlap between question and retrieved passages."""
        q_terms = set(question.lower().split())
        q_terms.discard("")
        if not q_terms or not contexts:
            return 0.0
        scores = []
        for ctx in contexts:
            ctx_terms = set(ctx.lower().split())
            overlap = len(q_terms & ctx_terms) / len(q_terms)
            scores.append(min(overlap * 2, 1.0))
        return float(np.mean(scores)) if scores else 0.0

    @staticmethod
    def _answer_correctness(predicted: str, reference: str) -> float:
        """Token-level F1 between predicted and reference answer."""
        pred = set(predicted.lower().split())
        ref = set(reference.lower().split())
        if not ref:
            return 1.0 if not pred else 0.0
        common = pred & ref
        if not common:
            return 0.0
        prec = len(common) / len(pred) if pred else 0.0
        rec = len(common) / len(ref)
        return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    @staticmethod
    def _normalise(text: str) -> str:
        return re.sub(r"[^\w\s]", "", text.lower()).strip()
