"""
CLI launcher for QLoRA fine-tuning on maritime QA data.

Usage:
    python scripts/fine_tune.py --data-path data/qa_pairs.jsonl
    python scripts/fine_tune.py --data-path data/qa_pairs.jsonl \\
        --model meta-llama/Llama-2-13b-chat-hf \\
        --output-dir checkpoints/maritime-qlora \\
        --epochs 3 --batch-size 4
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for maritime RAG")
    parser.add_argument("--data-path", required=True, help="JSONL file of QA pairs")
    parser.add_argument("--model", default="meta-llama/Llama-2-13b-chat-hf")
    parser.add_argument("--output-dir", default="checkpoints/maritime-qlora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_path = Path(args.data_path)
    if not data_path.exists():
        logger.error("Data file not found: %s", data_path)
        sys.exit(1)

    from src.fine_tuning.qlora_trainer import train_qlora

    logger.info("Starting QLoRA fine-tuning with model: %s", args.model)
    adapter_path = train_qlora(
        data_path=str(data_path),
        model_name=args.model,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        max_seq_length=args.max_seq_length,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        seed=args.seed,
    )
    logger.info("Training complete. Adapter saved to: %s", adapter_path)


if __name__ == "__main__":
    main()
