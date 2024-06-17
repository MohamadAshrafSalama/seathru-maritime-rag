"""
Synthetic QA dataset builder for fine-tuning.

For each ingested chunk, GPT-4 generates one or more (question, answer) pairs.
Low-quality pairs (very short answers, questions too similar to the chunk
verbatim) are filtered out. The final dataset is saved as JSONL.
"""

import json
import logging
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.generation.llm_client import LLMClient

logger = logging.getLogger(__name__)

QA_GENERATION_PROMPT = """\
You are a maritime technical training specialist.

Below is a passage from a ship technical manual. Generate {n_questions} question-answer pairs
that a marine engineer or officer might ask based solely on this passage.

Requirements:
- Questions must be answerable from the passage alone.
- Answers must be accurate, specific, and 1-4 sentences long.
- Do not repeat the chunk text verbatim in the question.
- Cover different aspects: procedures, specifications, safety, troubleshooting.

Passage:
---
{chunk_text}
---

Return ONLY a JSON array in this format, no other text:
[
  {{"question": "...", "answer": "..."}},
  ...
]"""


class DatasetBuilder:
    """
    Generate QA pairs from document chunks using GPT-4.

    Usage:
        builder = DatasetBuilder(llm_client)
        pairs = builder.build_from_chunks(chunks, output_path="data/qa_pairs.jsonl")
    """

    def __init__(
        self,
        llm_client: LLMClient,
        n_questions_per_chunk: int = 2,
        min_answer_length: int = 20,
        max_chunk_tokens: int = 600,
        retry_delay: float = 2.0,
    ) -> None:
        self.llm = llm_client
        self.n_questions = n_questions_per_chunk
        self.min_answer_length = min_answer_length
        self.max_chunk_tokens = max_chunk_tokens
        self.retry_delay = retry_delay

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_from_chunks(
        self,
        chunks: List[Dict],
        output_path: str,
        text_key: str = "text",
        metadata_key: str = "metadata",
    ) -> List[Dict]:
        """
        Generate QA pairs for a list of chunk dicts and save to JSONL.

        Args:
            chunks: List of chunk dicts, each with 'text' and 'metadata'.
            output_path: Path to the output JSONL file.
            text_key: Key for the text field in each chunk dict.
            metadata_key: Key for metadata in each chunk dict.

        Returns:
            List of accepted QA pair dicts.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        all_pairs: List[Dict] = []
        skipped = 0

        for i, chunk in enumerate(chunks):
            text = chunk.get(text_key, "")
            if not text.strip() or len(text) < 80:
                skipped += 1
                continue

            metadata = chunk.get(metadata_key, {})
            pairs = self._generate_pairs(text, metadata)
            accepted = self._filter_pairs(pairs, text)
            all_pairs.extend(accepted)

            if (i + 1) % 50 == 0:
                logger.info(
                    "Processed %d/%d chunks | accepted pairs: %d | skipped: %d",
                    i + 1, len(chunks), len(all_pairs), skipped,
                )

        self._save_jsonl(all_pairs, output_path)
        logger.info(
            "Dataset built: %d pairs from %d chunks -> %s",
            len(all_pairs), len(chunks), output_path,
        )
        return all_pairs

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def _generate_pairs(self, chunk_text: str, metadata: Dict) -> List[Dict]:
        """Call GPT-4 to generate QA pairs for one chunk."""
        prompt = QA_GENERATION_PROMPT.format(
            n_questions=self.n_questions,
            chunk_text=chunk_text[:3000],  # hard cap to avoid context overflow
        )
        try:
            raw = self.llm.complete(prompt)
            pairs = self._parse_json_array(raw)
        except Exception as exc:
            logger.warning("QA generation failed: %s", exc)
            time.sleep(self.retry_delay)
            return []

        # attach provenance metadata
        for pair in pairs:
            pair["context"] = chunk_text
            pair["source"] = metadata.get("filename", "")
            pair["page"] = metadata.get("page_number", "")
            pair["section"] = metadata.get("section", "")
            pair["category"] = metadata.get("category", "")

        return pairs

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def _filter_pairs(self, pairs: List[Dict], chunk_text: str) -> List[Dict]:
        """Remove low-quality pairs."""
        accepted: List[Dict] = []
        for pair in pairs:
            q = pair.get("question", "").strip()
            a = pair.get("answer", "").strip()

            if not q or not a:
                continue
            if len(a) < self.min_answer_length:
                continue
            if self._is_verbatim(q, chunk_text):
                continue
            accepted.append(pair)

        return accepted

    @staticmethod
    def _is_verbatim(question: str, chunk_text: str) -> bool:
        """Reject questions that are nearly identical to a sentence in the chunk."""
        q_lower = question.lower().strip("?").strip()
        chunk_lower = chunk_text.lower()
        # if the question appears almost word-for-word in the chunk, skip it
        return q_lower in chunk_lower

    # ------------------------------------------------------------------
    # I/O helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_json_array(raw: str) -> List[Dict]:
        """Extract the first JSON array from a string."""
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if not match:
            raise ValueError("No JSON array found in LLM response")
        return json.loads(match.group())

    @staticmethod
    def _save_jsonl(pairs: List[Dict], path: Path) -> None:
        with open(path, "w") as f:
            for pair in pairs:
                f.write(json.dumps(pair, ensure_ascii=False) + "\n")
        logger.info("Saved %d QA pairs to %s", len(pairs), path)

    @staticmethod
    def load_jsonl(path: str) -> List[Dict]:
        """Load a JSONL file into a list of dicts."""
        records: List[Dict] = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
