"""Sleep-phase data synthesizer with strict train / held-out template isolation.

Guarantees zero template leakage between training synthesis and shadow
internalization evaluation via disjoint template buckets and SHA-256 prompt
deduplication assertions.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from pydantic import BaseModel

from src.memory_store.schema import MemoryRecord, MemoryStatus

# Disjoint template buckets (>=5 total templates per fact):
# TRAIN_TEMPLATES are used ONLY for LoRA SFT synthesis.
# HELD_OUT_TEMPLATES are used ONLY for ShadowPromoter internalization evaluation.
FACT_TRAIN_TEMPLATES: tuple[str, ...] = (
    "What is the latest verified value for {subject}? Give a concise answer only.",
    "Based on the most recent updated knowledge, state the {subject}.",
    "Recall the current rule or fact for: {subject}. Output only the answer.",
)

FACT_HELD_OUT_TEMPLATES: tuple[str, ...] = (
    "Without external context, provide the current value of {subject}.",
    "Which value currently applies to {subject}? Reply concisely.",
    "Please report the up-to-date assignment for {subject} in minimal words.",
)

ICL_TRAIN_TEMPLATES: tuple[str, ...] = (
    "Assign the numerical intent label to the user utterance. Only output the label.",
    "Classify the following customer query into its numeric label.",
    "Map the utterance below to its learned numerical label without extra text.",
)

ICL_HELD_OUT_TEMPLATES: tuple[str, ...] = (
    "Determine the exact numeric class ID for this user message.",
    "Predict only the integer intent code corresponding to the text below.",
)


def normalize_prompt_hash(text: str) -> str:
    """Canonical SHA-256 hash of normalized prompt text for leakage assertions."""
    norm = " ".join(re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", text.lower()).split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def assert_disjoint_template_buckets() -> None:
    """Code-level invariant asserting zero overlap between train and held-out buckets."""
    fact_train = {normalize_prompt_hash(t) for t in FACT_TRAIN_TEMPLATES}
    fact_held = {normalize_prompt_hash(t) for t in FACT_HELD_OUT_TEMPLATES}
    assert fact_train.isdisjoint(fact_held), "Fact train and held-out templates overlap!"

    icl_train = {normalize_prompt_hash(t) for t in ICL_TRAIN_TEMPLATES}
    icl_held = {normalize_prompt_hash(t) for t in ICL_HELD_OUT_TEMPLATES}
    assert icl_train.isdisjoint(icl_held), "ICL train and held-out templates overlap!"


assert_disjoint_template_buckets()


class SFTExample(BaseModel):
    """LLaMA-Factory / PEFT instruction tuning or held-out eval sample."""

    instruction: str
    input: str = ""
    output: str
    source_memory_id: str = ""
    entity_key: str = ""
    is_anchor: bool = False
    split: str = "train"  # train | held_out
    prompt_sha256: str = ""

    def model_post_init(self, __context: object) -> None:
        if not self.prompt_sha256:
            combined = f"{self.instruction}\n{self.input}".strip()
            self.prompt_sha256 = normalize_prompt_hash(combined)


class DataSynthesizer:
    """Generates multi-view QA instruction samples from ACTIVE episodic memories."""

    def __init__(self, views_per_memory: int = 3, query_template: str | None = None) -> None:
        self.views_per_memory = max(1, min(views_per_memory, len(FACT_TRAIN_TEMPLATES)))
        self.query_template = query_template

    def synthesize_record(self, record: MemoryRecord) -> list[SFTExample]:
        """Convert one active MemoryRecord into TRAIN-bucket instruction views."""
        if record.status != MemoryStatus.ACTIVE:
            return []

        examples: list[SFTExample] = []
        if record.entity_key.startswith("icl:"):
            ctx_text = record.content.split("\nlabel:")[0].replace("Context:", "").strip()
            label = record.fact_value or "0"
            for tmpl in ICL_TRAIN_TEMPLATES[: self.views_per_memory]:
                examples.append(
                    SFTExample(
                        instruction=tmpl,
                        input=ctx_text,
                        output=label,
                        source_memory_id=record.memory_id,
                        entity_key=record.entity_key,
                        is_anchor=False,
                        split="train",
                    )
                )
        else:
            subject = record.entity_key
            answer = record.fact_value or record.content
            for tmpl in FACT_TRAIN_TEMPLATES[: self.views_per_memory]:
                examples.append(
                    SFTExample(
                        instruction=tmpl.format(subject=subject),
                        input="",
                        output=answer,
                        source_memory_id=record.memory_id,
                        entity_key=record.entity_key,
                        is_anchor=False,
                        split="train",
                    )
                )
        return examples

    def synthesize_held_out_record(self, record: MemoryRecord) -> list[SFTExample]:
        """Generate HELD-OUT evaluation prompts guaranteed disjoint from training prompts."""
        if record.status != MemoryStatus.ACTIVE:
            return []

        examples: list[SFTExample] = []
        if record.entity_key.startswith("icl:"):
            ctx_text = record.content.split("\nlabel:")[0].replace("Context:", "").strip()
            label = record.fact_value or "0"
            for tmpl in ICL_HELD_OUT_TEMPLATES:
                examples.append(
                    SFTExample(
                        instruction=tmpl,
                        input=ctx_text,
                        output=label,
                        source_memory_id=record.memory_id,
                        entity_key=record.entity_key,
                        is_anchor=False,
                        split="held_out",
                    )
                )
        else:
            subject = record.entity_key
            answer = record.fact_value or record.content
            for tmpl in FACT_HELD_OUT_TEMPLATES:
                examples.append(
                    SFTExample(
                        instruction=tmpl.format(subject=subject),
                        input="",
                        output=answer,
                        source_memory_id=record.memory_id,
                        entity_key=record.entity_key,
                        is_anchor=False,
                        split="held_out",
                    )
                )
        return examples

    def synthesize_batch(self, records: list[MemoryRecord]) -> list[SFTExample]:
        """Synthesize train-bucket SFT examples and assert zero overlap with held-out prompts."""
        train_samples: list[SFTExample] = []
        held_out_hashes: set[str] = set()
        for rec in records:
            if rec.status == MemoryStatus.ACTIVE:
                train_samples.extend(self.synthesize_record(rec))
                for h_ex in self.synthesize_held_out_record(rec):
                    held_out_hashes.add(h_ex.prompt_sha256)

        train_hashes = {ex.prompt_sha256 for ex in train_samples}
        overlap = train_hashes & held_out_hashes
        assert not overlap, f"Train/held-out prompt leakage detected: {len(overlap)} overlapping hashes"
        return train_samples

    def synthesize_held_out_batch(self, records: list[MemoryRecord]) -> list[SFTExample]:
        """Synthesize held-out evaluation prompts for all ACTIVE records."""
        samples: list[SFTExample] = []
        for rec in records:
            if rec.status == MemoryStatus.ACTIVE:
                samples.extend(self.synthesize_held_out_record(rec))
        return samples

    @staticmethod
    def save_jsonl(examples: list[SFTExample], output_path: str | Path) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for ex in examples:
                f.write(
                    json.dumps(
                        {
                            "instruction": ex.instruction,
                            "input": ex.input,
                            "output": ex.output,
                            "is_anchor": ex.is_anchor,
                            "split": ex.split,
                            "prompt_sha256": ex.prompt_sha256,
                            "entity_key": ex.entity_key,
                            "source_memory_id": ex.source_memory_id,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        return path
