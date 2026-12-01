"""Build deterministic 500-item real regression benchmark (250 GSM8K + 250 MMLU).

Outputs:
  - evals/regression_v1.jsonl
  - evals/regression_v1.meta.json (SHA-256, counts, seed, zero-overlap verification)
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset

from src.sleep_worker.replay_mixer import BUILTIN_ANCHOR_POOL

LETTERS = ("A", "B", "C", "D")


def _norm_hash(text: str) -> str:
    norm = " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _extract_gsm8k_final_answer(raw_answer: str) -> str:
    match = re.search(r"####\s*(.+?)\s*$", raw_answer, flags=re.MULTILINE)
    if match:
        return match.group(1).strip().replace(",", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", raw_answer.replace(",", ""))
    return nums[-1] if nums else raw_answer.strip()


def build_regression_set(
    out_jsonl: Path = Path("evals/regression_v1.jsonl"),
    out_meta: Path = Path("evals/regression_v1.meta.json"),
    n_gsm8k: int = 250,
    n_mmlu: int = 250,
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)
    anchor_hashes = {_norm_hash(q) for q, _ in BUILTIN_ANCHOR_POOL}

    # 1. Real GSM8K test split
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm_indices = list(range(len(gsm)))
    rng.shuffle(gsm_indices)

    records: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    gsm_taken = 0
    for idx in gsm_indices:
        if gsm_taken >= n_gsm8k:
            break
        row = gsm[idx]
        q_text = str(row["question"]).strip()
        h = _norm_hash(q_text)
        if h in anchor_hashes or h in seen_hashes:
            continue
        seen_hashes.add(h)
        ans = _extract_gsm8k_final_answer(str(row["answer"]))
        records.append(
            {
                "id": f"gsm8k_test_{idx}",
                "domain": "gsm8k",
                "subject": "grade_school_math",
                "question": q_text,
                "answer": ans,
                "choices": [],
                "source_dataset": "openai/gsm8k:main:test",
                "source_index": idx,
                "text_sha256": h,
            }
        )
        gsm_taken += 1

    # 2. Real MMLU test split
    mmlu = load_dataset("cais/mmlu", "all", split="test")
    mmlu_indices = list(range(len(mmlu)))
    rng.shuffle(mmlu_indices)

    mmlu_taken = 0
    for idx in mmlu_indices:
        if mmlu_taken >= n_mmlu:
            break
        row = mmlu[idx]
        q_raw = str(row["question"]).strip()
        choices = [str(c).strip() for c in row["choices"]]
        ans_idx = int(row["answer"])
        if not (0 <= ans_idx < len(LETTERS)):
            continue
        formatted_q = q_raw + "\n" + "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices[:4]))
        h = _norm_hash(q_raw)
        if h in anchor_hashes or h in seen_hashes:
            continue
        seen_hashes.add(h)
        records.append(
            {
                "id": f"mmlu_test_{idx}",
                "domain": "mmlu",
                "subject": str(row.get("subject", "general")),
                "question": formatted_q,
                "answer": LETTERS[ans_idx],
                "answer_text": choices[ans_idx],
                "choices": choices[:4],
                "source_dataset": "cais/mmlu:all:test",
                "source_index": idx,
                "text_sha256": h,
            }
        )
        mmlu_taken += 1

    assert gsm_taken == n_gsm8k, f"Expected {n_gsm8k} GSM8K items, got {gsm_taken}"
    assert mmlu_taken == n_mmlu, f"Expected {n_mmlu} MMLU items, got {mmlu_taken}"
    assert len(seen_hashes & anchor_hashes) == 0, "Regression set overlaps anchor pool!"

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    file_sha256 = hashlib.sha256(out_jsonl.read_bytes()).hexdigest()
    meta = {
        "file": str(out_jsonl).replace("\\", "/"),
        "sha256": file_sha256,
        "seed": seed,
        "total_items": len(records),
        "gsm8k_count": gsm_taken,
        "mmlu_count": mmlu_taken,
        "anchor_overlap_count": len(seen_hashes & anchor_hashes),
        "sources": ["openai/gsm8k:main:test", "cais/mmlu:all:test"],
    }
    out_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    build_regression_set()
