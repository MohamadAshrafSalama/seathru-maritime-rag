"""
CLI evaluation runner for the maritime RAG system.

Runs the full pipeline against a test set and optionally runs RAGAS metrics.

Usage:
    python scripts/evaluate.py --test-path data/test_qa.json
    python scripts/evaluate.py --test-path data/test_qa.json \\
        --output-path results/benchmark.json --ragas
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def build_pipeline():
    """Assemble and return a MaritimeRAGChain from environment config."""
    from src.vectorstore.embedder import Embedder
    from src.vectorstore.pinecone_store import PineconeStore
    from src.retrieval.dense_retriever import DenseRetriever
    from src.retrieval.sparse_retriever import SparseRetriever
    from src.retrieval.hybrid import HybridRetriever
    from src.retrieval.reranker import CrossEncoderReranker
    from src.generation.llm_client import LLMClient
    from src.generation.rag_chain import MaritimeRAGChain

    embedder = Embedder(backend="openai", model="text-embedding-ada-002")
    store = PineconeStore(
        api_key=os.environ["PINECONE_API_KEY"],
        index_name=os.environ["PINECONE_INDEX_NAME"],
        namespace=os.environ.get("PINECONE_NAMESPACE", "v1"),
    )
    dense = DenseRetriever(store=store, embedder=embedder)
    sparse = SparseRetriever()
    hybrid = HybridRetriever(dense_retriever=dense, sparse_retriever=sparse)
    reranker = CrossEncoderReranker()
    llm = LLMClient(model="gpt-4-turbo-preview", temperature=0.1)
    return MaritimeRAGChain(retriever=hybrid, llm_client=llm, reranker=reranker)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the maritime RAG pipeline")
    parser.add_argument("--test-path", required=True, help="JSON test set path")
    parser.add_argument("--output-path", default=None, help="Save benchmark JSON report here")
    parser.add_argument("--ragas", action="store_true", help="Also run RAGAS metrics")
    parser.add_argument("--filter-category", default=None)
    args = parser.parse_args()

    from src.evaluation.benchmark import BenchmarkRunner

    rag_chain = build_pipeline()
    runner = BenchmarkRunner(rag_chain)
    test_data = runner.load_test_data(args.test_path)

    filter_dict = None
    if args.filter_category:
        filter_dict = {"category": {"$eq": args.filter_category}}

    metrics = runner.run(test_data, output_path=args.output_path, filter_dict=filter_dict)

    if args.ragas:
        from src.evaluation.ragas_eval import RagasEvaluator
        questions = [e["question"] for e in test_data]
        references = [e["answer"] for e in test_data]
        # re-run pipeline to collect contexts (simplified: use answer as proxy)
        answers = []
        contexts_list = []
        for example in test_data:
            result = rag_chain.query(example["question"], filter_dict=filter_dict)
            answers.append(result["answer"])
            contexts_list.append([s.get("text", "") for s in result.get("sources", [])])

        ragas_eval = RagasEvaluator()
        ragas_metrics = ragas_eval.evaluate(questions, answers, contexts_list, references)
        metrics["ragas"] = ragas_metrics
        logger.info("RAGAS: %s", ragas_metrics)

        if args.output_path:
            out = json.load(open(args.output_path))
            out["metrics"]["ragas"] = ragas_metrics
            with open(args.output_path, "w") as f:
                json.dump(out, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
