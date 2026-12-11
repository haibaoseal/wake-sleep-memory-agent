"""Anti-leakage and statistical gate tests (Phase 1 invariants)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from src.eval_gate.stats import mcnemar_exact_p, paired_bootstrap_ci
from src.memory_store.schema import MemoryRecord, MemoryStatus
from src.sleep_worker.data_synthesizer import (
    FACT_HELD_OUT_TEMPLATES,
    FACT_TRAIN_TEMPLATES,
    ICL_HELD_OUT_TEMPLATES,
    ICL_TRAIN_TEMPLATES,
    DataSynthesizer,
    assert_disjoint_template_buckets,
)
from src.sleep_worker.replay_mixer import BUILTIN_ANCHOR_POOL


def _norm_hash(text: str) -> str:
    norm = " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def test_template_buckets_have_five_plus_views_and_zero_overlap() -> None:
    assert_disjoint_template_buckets()
    assert len(FACT_TRAIN_TEMPLATES) + len(FACT_HELD_OUT_TEMPLATES) >= 5
    assert len(ICL_TRAIN_TEMPLATES) + len(ICL_HELD_OUT_TEMPLATES) >= 5


def test_synthesized_train_and_held_out_prompts_are_strictly_disjoint() -> None:
    records = [
        MemoryRecord(
            entity_key="head of orion research lab",
            content="17. The head of Orion Research Lab is Sofia Alvarez.",
            fact_value="Sofia Alvarez",
            status=MemoryStatus.ACTIVE,
        ),
        MemoryRecord(
            entity_key="icl:activate my new debit card",
            content="Context: activate my new debit card\nlabel: 0",
            fact_value="0",
            status=MemoryStatus.ACTIVE,
        ),
    ]
    synth = DataSynthesizer(views_per_memory=3)
    train_examples = synth.synthesize_batch(records)
    held_out_examples = synth.synthesize_held_out_batch(records)

    assert len(train_examples) == 6
    assert len(held_out_examples) == 5

    train_hashes = {ex.prompt_sha256 for ex in train_examples}
    held_hashes = {ex.prompt_sha256 for ex in held_out_examples}
    assert train_hashes.isdisjoint(held_hashes)
    assert all(ex.split == "train" for ex in train_examples)
    assert all(ex.split == "held_out" for ex in held_out_examples)


def test_regression_v1_size_hash_and_zero_anchor_overlap() -> None:
    jsonl_path = Path("evals/regression_v1.jsonl")
    meta_path = Path("evals/regression_v1.meta.json")
    assert jsonl_path.exists(), "evals/regression_v1.jsonl must exist"
    assert meta_path.exists(), "evals/regression_v1.meta.json must exist"

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    actual_sha = hashlib.sha256(jsonl_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert actual_sha == meta["sha256"]

    rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) >= 500
    gsm_cnt = sum(1 for r in rows if r["domain"] == "gsm8k")
    mmlu_cnt = sum(1 for r in rows if r["domain"] == "mmlu")
    assert gsm_cnt >= 250
    assert mmlu_cnt >= 250

    anchor_hashes = {_norm_hash(q) for q, _ in BUILTIN_ANCHOR_POOL}
    reg_hashes = {str(r["text_sha256"]) for r in rows}
    assert len(anchor_hashes & reg_hashes) == 0

    for sd_name in (
        "evals/self_distill_anchors_qwen05b.jsonl",
        "evals/self_distill_anchors_qwen15b.jsonl",
    ):
        sd_path = Path(sd_name)
        if sd_path.exists():
            sd_rows = [
                json.loads(ln)
                for ln in sd_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            assert len(sd_rows) >= 100
            sd_hashes = {str(r["text_sha256"]) for r in sd_rows}
            assert len(sd_hashes & reg_hashes) == 0


def test_paired_bootstrap_and_mcnemar_gate_boundaries() -> None:
    # Strong internalization gain: 0/20 -> 18/20
    pre_int = [0] * 20
    post_int = [1] * 18 + [0] * 2
    res_int = paired_bootstrap_ci(pre_int, post_int, n_resamples=1000, seed=42)
    assert res_int.one_sided_lower_95 > 0.70
    assert res_int.mcnemar_p < 0.001

    # Zero regression on 500 items -> drop upper bound == 0.0 < 0.015
    pre_reg = [1] * 400 + [0] * 100
    post_reg = [1] * 400 + [0] * 100
    res_ok = paired_bootstrap_ci(pre_reg, post_reg, n_resamples=1000, seed=42)
    assert res_ok.drop_upper_95 == 0.0
    assert mcnemar_exact_p(pre_reg, post_reg) == 1.0

    # Real 3% regression on 500 items (15 regressed) -> drop upper bound > 0.015
    post_bad = [1] * 385 + [0] * 115
    res_bad = paired_bootstrap_ci(pre_reg, post_bad, n_resamples=1000, seed=42)
    assert res_bad.drop_upper_95 > 0.015
    assert res_bad.mcnemar_p < 0.001
