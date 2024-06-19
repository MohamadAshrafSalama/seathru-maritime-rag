"""
QLoRA fine-tuning for Llama 2 13B on maritime Q&A data.

Uses PEFT + bitsandbytes 4-bit quantization for memory-efficient training on
a single A100-40GB or equivalent. LoRA rank r=16 with alpha=32 applied to all
attention projection layers. Training uses the SFTTrainer from TRL.

Input format (JSONL):
    {"question": "...", "answer": "...", "context": "...", "source": "..."}

The formatter wraps each record in the Llama 2 chat template before training.
"""

import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer

logger = logging.getLogger(__name__)

LLAMA2_TEMPLATE = (
    "<s>[INST] <<SYS>>\n"
    "You are a maritime technical expert. Answer accurately using the provided context.\n"
    "<</SYS>>\n\n"
    "Context: {context}\n\n"
    "{question} [/INST] {answer} </s>"
)


# ------------------------------------------------------------------
# Config helpers
# ------------------------------------------------------------------

def build_bnb_config() -> BitsAndBytesConfig:
    """4-bit NF4 quantization config for QLoRA."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )


def build_lora_config(
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
    target_modules: Optional[List[str]] = None,
) -> LoraConfig:
    """LoRA configuration targeting all attention projections."""
    modules = target_modules or ["q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"]
    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=modules,
        bias="none",
        task_type="CAUSAL_LM",
    )


# ------------------------------------------------------------------
# Data preparation
# ------------------------------------------------------------------

def load_jsonl(path: str) -> List[Dict]:
    records: List[Dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def format_records(records: List[Dict]) -> List[str]:
    """Apply Llama 2 chat template to each QA record."""
    return [
        LLAMA2_TEMPLATE.format(
            context=r.get("context", ""),
            question=r["question"],
            answer=r["answer"],
        )
        for r in records
        if r.get("question") and r.get("answer")
    ]


def split_dataset(
    texts: List[str],
    train_ratio: float = 0.85,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> Tuple[Dataset, Dataset, Dataset]:
    """Split formatted texts into HuggingFace Dataset objects."""
    random.seed(seed)
    shuffled = texts.copy()
    random.shuffle(shuffled)

    n = len(shuffled)
    t_end = int(n * train_ratio)
    v_end = int(n * (train_ratio + val_ratio))

    def make_ds(items: List[str]) -> Dataset:
        return Dataset.from_dict({"text": items})

    return (
        make_ds(shuffled[:t_end]),
        make_ds(shuffled[t_end:v_end]),
        make_ds(shuffled[v_end:]),
    )


# ------------------------------------------------------------------
# Training entry point
# ------------------------------------------------------------------

def train_qlora(
    data_path: str,
    model_name: str = "meta-llama/Llama-2-13b-chat-hf",
    output_dir: str = "checkpoints/maritime-qlora",
    num_epochs: int = 3,
    batch_size: int = 4,
    gradient_accumulation_steps: int = 4,
    learning_rate: float = 2e-4,
    max_seq_length: int = 2048,
    lora_r: int = 16,
    lora_alpha: int = 32,
    logging_steps: int = 10,
    save_steps: int = 100,
    warmup_ratio: float = 0.03,
    seed: int = 42,
) -> str:
    """
    Fine-tune Llama 2 13B with QLoRA on maritime Q&A data.

    Args:
        data_path: Path to JSONL file of QA pairs.
        model_name: HuggingFace model identifier.
        output_dir: Directory to save adapter weights.
        ...

    Returns:
        Path to the saved adapter directory.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    records = load_jsonl(data_path)
    texts = format_records(records)
    logger.info("Loaded %d records -> %d formatted examples", len(records), len(texts))

    train_ds, val_ds, test_ds = split_dataset(texts, seed=seed)
    logger.info("Split: train=%d, val=%d, test=%d", len(train_ds), len(val_ds), len(test_ds))

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = build_bnb_config()
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = build_lora_config(r=lora_r, alpha=lora_alpha)
    model = get_peft_model(model, lora_config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info("Trainable params: %s / %s (%.2f%%)", f"{trainable:,}", f"{total:,}",
                100 * trainable / total)

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        weight_decay=0.01,
        warmup_ratio=warmup_ratio,
        lr_scheduler_type="cosine",
        logging_steps=logging_steps,
        save_steps=save_steps,
        eval_strategy="steps",
        eval_steps=save_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        report_to="none",
        fp16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        seed=seed,
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        args=training_args,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
    )

    logger.info("Starting QLoRA training...")
    trainer.train()

    adapter_path = str(output_path / "final_adapter")
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    logger.info("Adapter weights saved to: %s", adapter_path)

    # save test split for later evaluation
    test_path = str(output_path / "test_split.jsonl")
    with open(test_path, "w") as f:
        for item in test_ds["text"]:
            f.write(json.dumps({"text": item}) + "\n")
    logger.info("Test split saved to: %s", test_path)

    return adapter_path
