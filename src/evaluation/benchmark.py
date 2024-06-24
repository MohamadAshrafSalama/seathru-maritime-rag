"""
End-to-end benchmark runner for the maritime RAG system.

Loads a test set of annotated QA pairs, runs the full pipeline for each
question, and computes exact match, token F1, and BLEU. Results are saved
as a JSON report with per-example detail and aggregate metrics.
"""

import json
import logging
import math
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# String normalisation
# ------------------------------------------------------------------

def _normalise(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())


# ------------------------------------------------------------------
# Metric functions
# ------------------------------------------------------------------

def exact_match(predicted: str, reference: str) -> float:
    return 1.0 if _normalise(predicted) == _normalise(reference) else 0.0


def token_f1(predicted: str, reference: str) -> float:
    pred_tokens = _normalise(predicted).split()
    ref_tokens = _normalise(reference).split()
    if not ref_tokens:
        return 1.0 if not pred_tokens else 0.0
    pred_counts = Counter(pred_tokens)
    ref_counts = Counter(ref_tokens)
    common = sum((pred_counts & ref_counts).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens) if pred_tokens else 0.0
    recall = common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def bleu_1(predicted: str, reference: str) -> float:
    """Unigram BLEU with brevity penalty."""
    pred_tokens = _normalise(predicted).split()
    ref_tokens = _normalise(reference).split()
    if not pred_tokens:
        return 0.0
    ref_counts = Counter(ref_tokens)
    matches = sum(min(count, ref_counts[tok]) for tok, count in Counter(pred_tokens).items())
    precision = matches / len(pred_tokens)
    bp = 1.0 if len(pred_tokens) >= len(ref_tokens) else math.exp(
        1 - len(ref_tokens) / len(pred_tokens)
    )
    return bp * precision


# ------------------------------------------------------------------
# Benchmark runner
# ------------------------------------------------------------------

class BenchmarkRunner:
    """
    Run the RAG pipeline against a labelled test set and report metrics.

    Test set format (JSON list):
        [{"question": "...", "answer": "...", "category": "..."}]
    """

    def __init__(self, rag_chain: Any) -> None:
        self.rag_chain = rag_chain

    def load_test_data(self, path: str) -> List[Dict]:
        with open(path) as f:
            data = json.load(f)
        logger.info("Loaded %d test examples from %s", len(data), path)
        return data

    def run(
        self,
        test_data: List[Dict],
        output_path: Optional[str] = None,
        filter_dict: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Run the benchmark.

        Args:
            test_data: List of QA dicts (question, answer, optional category).
            output_path: If set, save full results JSON here.
            filter_dict: Metadata filter forwarded to the retriever.

        Returns:
            Aggregate metrics dict.
        """
        em_scores: List[float] = []
        f1_scores: List[float] = []
        bleu_scores: List[float] = []
        latencies: List[float] = []
        by_category: Dict[str, List[float]] = {}
        detailed: List[Dict] = []

        for i, example in enumerate(test_data):
            question = example["question"]
            reference = example["answer"]
            category = example.get("category", "general")

            t0 = time.time()
            try:
                result = self.rag_chain.query(question, filter_dict=filter_dict)
                predicted = result["answer"]
            except Exception as exc:
                logger.error("Error on example %d: %s", i, exc)
                predicted = ""
            elapsed = time.time() - t0

            em = exact_match(predicted, reference)
            f1 = token_f1(predicted, reference)
            bl = bleu_1(predicted, reference)

            em_scores.append(em)
            f1_scores.append(f1)
            bleu_scores.append(bl)
            latencies.append(elapsed)

            by_category.setdefault(category, []).append(f1)

            detailed.append({
                "index": i,
                "question": question,
                "predicted": predicted,
                "reference": reference,
                "category": category,
                "exact_match": em,
                "token_f1": round(f1, 4),
                "bleu_1": round(bl, 4),
                "latency_s": round(elapsed, 3),
                "sources": result.get("sources", []) if predicted else [],
            })

            if (i + 1) % 10 == 0:
                logger.info("Evaluated %d / %d examples", i + 1, len(test_data))

        n = len(test_data)
        metrics: Dict[str, Any] = {
            "num_examples": n,
            "exact_match": round(sum(em_scores) / n, 4) if n else 0.0,
            "token_f1": round(sum(f1_scores) / n, 4) if n else 0.0,
            "bleu_1": round(sum(bleu_scores) / n, 4) if n else 0.0,
            "mean_latency_s": round(sum(latencies) / n, 3) if n else 0.0,
            "total_time_s": round(sum(latencies), 1),
            "per_category_f1": {
                cat: round(sum(scores) / len(scores), 4)
                for cat, scores in by_category.items()
            },
            "timestamp": datetime.now().isoformat(),
        }

        if output_path:
            out = {"metrics": metrics, "results": detailed}
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(out, f, indent=2)
            logger.info("Saved benchmark report to %s", output_path)

        logger.info(
            "Benchmark complete: EM=%.3f F1=%.3f BLEU=%.3f latency=%.2fs",
            metrics["exact_match"],
            metrics["token_f1"],
            metrics["bleu_1"],
            metrics["mean_latency_s"],
        )
        return metrics
