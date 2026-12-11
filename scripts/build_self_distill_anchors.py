"""Build on-policy Self-Distillation Anchor Pool from frozen base model (0 overlap with regression_v1).

Two-stage pipeline (so prompt extraction and GPU generation can share the same script):
  1. `--extract-prompts`: Sample 64 `openai/gsm8k:main:train` + 64 `cais/mmlu:all:validation`
     prompts (strictly disjoint from `evals/regression_v1.jsonl`, asserted via normalized SHA-256).
  2. `--distill`: Run the frozen base model (e.g. `Qwen2.5-0.5B-Instruct`) on those prompts
     to produce on-policy self-distilled CoT & multiple-choice anchor responses.

Outputs:
  - evals/self_distill_prompts_v1.jsonl
  - evals/self_distill_anchors_qwen05b.jsonl
  - evals/self_distill_anchors_qwen05b.meta.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

LETTERS = ("A", "B", "C", "D")


def _norm_hash(text: str) -> str:
    norm = " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _load_regression_hashes(reg_path: Path) -> set[str]:
    hashes: set[str] = set()
    for line in reg_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        hashes.add(str(row.get("text_sha256", "")))
        hashes.add(_norm_hash(str(row.get("question", ""))))
    return hashes


def extract_prompts(
    out_prompts: Path = Path("evals/self_distill_prompts_v1.jsonl"),
    reg_path: Path = Path("evals/regression_v1.jsonl"),
    n_gsm8k: int = 64,
    n_mmlu: int = 64,
    seed: int = 101,
) -> dict[str, Any]:
    from datasets import load_dataset

    rng = random.Random(seed)
    reg_hashes = _load_regression_hashes(reg_path)
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []

    gsm = load_dataset("openai/gsm8k", "main", split="train")
    gsm_indices = list(range(len(gsm)))
    rng.shuffle(gsm_indices)
    gsm_cnt = 0
    for idx in gsm_indices:
        if gsm_cnt >= n_gsm8k:
            break
        q_raw = str(gsm[idx]["question"]).strip()
        h = _norm_hash(q_raw)
        if h in reg_hashes or h in seen:
            continue
        seen.add(h)
        prompt = (
            "Solve the following math problem step by step. "
            "At the end, write the final numeric answer on a new line as: #### <number>\n\n"
            f"Question: {q_raw}\nSolution:"
        )
        rows.append(
            {
                "id": f"sd_gsm8k_train_{idx}",
                "domain": "gsm8k",
                "source_dataset": "openai/gsm8k:main:train",
                "source_index": idx,
                "raw_question": q_raw,
                "prompt": prompt,
                "text_sha256": h,
            }
        )
        gsm_cnt += 1

    mmlu = load_dataset("cais/mmlu", "all", split="validation")
    mmlu_indices = list(range(len(mmlu)))
    rng.shuffle(mmlu_indices)
    mmlu_cnt = 0
    for idx in mmlu_indices:
        if mmlu_cnt >= n_mmlu:
            break
        row = mmlu[idx]
        q_raw = str(row["question"]).strip()
        choices = [str(c).strip() for c in row["choices"]]
        if len(choices) != 4:
            continue
        formatted_q = q_raw + "\n" + "\n".join(f"{LETTERS[i]}. {choices[i]}" for i in range(4))
        h = _norm_hash(formatted_q)
        h_raw = _norm_hash(q_raw)
        if h in reg_hashes or h_raw in reg_hashes or h in seen:
            continue
        seen.add(h)
        prompt = f"The following is a multiple choice question.\n\n{formatted_q}\nAnswer:"
        rows.append(
            {
                "id": f"sd_mmlu_val_{idx}",
                "domain": "mmlu",
                "source_dataset": "cais/mmlu:all:validation",
                "source_index": idx,
                "raw_question": formatted_q,
                "prompt": prompt,
                "text_sha256": h,
            }
        )
        mmlu_cnt += 1

    out_prompts.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    out_prompts.write_text(text, encoding="utf-8", newline="\n")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    print(f"Extracted {len(rows)} prompts ({gsm_cnt} GSM8K train + {mmlu_cnt} MMLU val) -> {out_prompts} (sha256={sha[:12]})")
    return {"count": len(rows), "gsm8k": gsm_cnt, "mmlu": mmlu_cnt, "sha256": sha}


def distill_with_base_model(
    prompts_path: Path = Path("evals/self_distill_prompts_v1.jsonl"),
    out_anchors: Path = Path("evals/self_distill_anchors_qwen05b.jsonl"),
    reg_path: Path = Path("evals/regression_v1.jsonl"),
    model_path: str = "F:/WakeSleep/models/Qwen2.5-0.5B-Instruct",
) -> dict[str, Any]:
    from src.wake_engine.agent import HuggingFaceLoRABackend

    reg_hashes = _load_regression_hashes(reg_path)
    prompt_rows = [
        json.loads(ln)
        for ln in prompts_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    for r in prompt_rows:
        assert r["text_sha256"] not in reg_hashes, f"Leakage detected for {r['id']}!"

    backend = HuggingFaceLoRABackend(
        base_model_name_or_path=model_path,
        load_in_4bit=False,
        temperature=0.0,
    )
    try:
        gsm_rows = [r for r in prompt_rows if r["domain"] == "gsm8k"]
        mmlu_rows = [r for r in prompt_rows if r["domain"] == "mmlu"]

        gsm_outputs = backend.generate_batch(
            [str(r["prompt"]) for r in gsm_rows],
            max_new_tokens=320,
            batch_size=32,
        )
        # For MMLU, use the base model's own top-1 option letter (exact on-policy target!)
        mmlu_outputs = backend.score_multiple_choice_batch(
            [str(r["prompt"]) for r in mmlu_rows],
            batch_size=32,
        )

        anchors: list[dict[str, Any]] = []
        for r, out in zip(gsm_rows, gsm_outputs):
            if not out.strip():
                continue
            anchors.append(
                {
                    "id": r["id"],
                    "domain": "gsm8k",
                    "source_dataset": r["source_dataset"],
                    "source_index": r["source_index"],
                    "text_sha256": r["text_sha256"],
                    "instruction": r["prompt"],
                    "output": out.strip(),
                    "distilled_by": model_path,
                }
            )
        for r, out in zip(mmlu_rows, mmlu_outputs):
            anchors.append(
                {
                    "id": r["id"],
                    "domain": "mmlu",
                    "source_dataset": r["source_dataset"],
                    "source_index": r["source_index"],
                    "text_sha256": r["text_sha256"],
                    "instruction": r["prompt"],
                    "output": out.strip(),
                    "distilled_by": model_path,
                }
            )
    finally:
        backend.cleanup()

    out_anchors.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(a, ensure_ascii=False) for a in anchors) + "\n"
    out_anchors.write_text(text, encoding="utf-8", newline="\n")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    meta = {
        "dataset": str(out_anchors),
        "distilled_by_model": model_path,
        "num_items": len(anchors),
        "gsm8k_train_items": sum(1 for a in anchors if a["domain"] == "gsm8k"),
        "mmlu_val_items": sum(1 for a in anchors if a["domain"] == "mmlu"),
        "sha256": sha,
        "zero_overlap_with_regression_v1": True,
        "regression_reference": str(reg_path),
    }
    meta_path = out_anchors.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Distilled {len(anchors)} on-policy anchors -> {out_anchors} (sha256={sha[:12]})")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract-prompts", action="store_true")
    parser.add_argument("--distill", action="store_true")
    parser.add_argument("--model", default="F:/WakeSleep/models/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output", type=Path, default=Path("evals/self_distill_anchors_qwen05b.jsonl"))
    parser.add_argument("--n-gsm8k", type=int, default=64)
    parser.add_argument("--n-mmlu", type=int, default=64)
    args = parser.parse_args()

    if args.extract_prompts:
        extract_prompts(n_gsm8k=args.n_gsm8k, n_mmlu=args.n_mmlu)
    if args.distill:
        distill_with_base_model(model_path=args.model, out_anchors=args.output)


if __name__ == "__main__":
    main()
