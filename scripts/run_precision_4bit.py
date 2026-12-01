"""Verify real 4-bit NF4 QLoRA vs BF16 LoRA training precision, VRAM, and held-out recall."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

from src.config import load_config
from src.eval_gate.mab_adapter import MABAdapter
from src.eval_gate.promoter import ShadowPromoter
from src.eval_gate.regression_eval import RegressionEvaluator
from src.memory_store.schema import MemoryStatus
from src.sleep_worker.data_synthesizer import DataSynthesizer
from src.sleep_worker.lora_consolidator import LoRAConsolidator, get_git_commit
from src.sleep_worker.replay_mixer import ReplayMixer
from src.wake_engine.agent import HuggingFaceLoRABackend, WakeSleepMemoryAgent


def run_precision_comparison(
    config_path: str = "configs/local-qwen.yaml",
    output_path: Path = Path("reports/ablation/precision_4bit_vs_bf16.json"),
) -> dict[str, Any]:
    facts = [
        "1. The head of Orion Research Lab is Sofia Alvarez.",
        "2. The default timeout for Gateway Alpha is 120 seconds.",
        "3. The backup storage engine for VaultDB is PebbleDB.",
    ]
    rows: list[dict[str, Any]] = []
    adapter = MABAdapter()
    reg_eval = RegressionEvaluator.from_jsonl("evals/regression_v1.jsonl", max_items=200)

    for load_4bit in (False, True):
        cfg = load_config(config_path)
        cfg.memory_store.sqlite_path = ":memory:"
        cfg.memory_store.qdrant_mode = "memory"
        cfg.model.load_in_4bit = load_4bit
        cfg.sleep_worker.lora.num_train_epochs = 8

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        backend = HuggingFaceLoRABackend(
            base_model_name_or_path=cfg.model.base_model_name_or_path,
            load_in_4bit=load_4bit,
            temperature=0.0,
        )
        ws = WakeSleepMemoryAgent(config=cfg, backend=backend)
        try:
            ws.memorize("\n".join(facts), 0)
            active_mems = ws.db.list_memories(status=MemoryStatus.ACTIVE)
            synth = DataSynthesizer(views_per_memory=3)
            mixed = ReplayMixer(replay_ratio=3.0, seed=42).mix(
                synth.synthesize_batch(active_mems), cycle=1
            )
            with tempfile.TemporaryDirectory() as tmpd:
                cfg.sleep_worker.lora.output_dir = tmpd
                consolidator = LoRAConsolidator(cfg.sleep_worker.lora, cfg.model)
                res = consolidator.consolidate(active_mems, mixed, cycle=1, mode="peft")
                promoter = ShadowPromoter(cfg.eval_gate, adapter, reg_eval)
                dec = promoter.evaluate_and_promote(ws, res, active_mems)
                peak_mb = (
                    round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
                    if torch.cuda.is_available()
                    else 0.0
                )
                rows.append(
                    {
                        "load_in_4bit": load_4bit,
                        "precision": res.precision,
                        "train_loss": round(res.train_loss, 4),
                        "train_elapsed_sec": res.elapsed_sec,
                        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
                        "peak_allocated_vram_mb": peak_mb,
                        "held_out_pre_acc_pct": round(dec.pre_no_context_acc * 100.0, 2),
                        "held_out_post_acc_pct": round(dec.post_no_context_acc * 100.0, 2),
                        "general_pre_acc_pct": round(dec.pre_general_acc * 100.0, 2),
                        "general_post_acc_pct": round(dec.post_general_acc * 100.0, 2),
                        "promoted": dec.promoted,
                        "data_sha256": res.data_sha256,
                    }
                )
        finally:
            ws.db.close()
            del backend
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    report = {
        "experiment": "precision_4bit_vs_bf16",
        "git_commit": get_git_commit(),
        "seed": 42,
        "simulated": False,
        "model": load_config(config_path).model.base_model_name_or_path,
        "regression_eval_items": 200,
        "results": rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_precision_comparison()
