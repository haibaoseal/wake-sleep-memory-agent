"""Run 5-cycle Wake -> Sleep continual learning & ablation experiment.

Compares across 5 evolving Conflict Resolution cycles using official
MemoryAgentBench scoring (`substring_exact_match`) + GSM8K/MMLU regression:
  1. Wake-Sleep (1:3 Replay + Shadow Gate)    [Full System]
  2. Wake-Sleep (0:1 No-Replay + Shadow Gate) [Gate Rollback Safety Proof]
  3. Naive SFT (0:1 No-Replay, Un-gated)      [Catastrophic Forgetting Curve]
  4. Long-Context Baseline                    [Prompt Token & TTFT Bloat]
  5. Pure RAG Baseline                        [Static Retrieval Overhead]

Outputs:
  - outputs/wake_sleep_5cycle_metrics.json
  - outputs/wake_sleep_5cycle_summary.md
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is on sys.path when invoked as `python scripts/run_wake_sleep_loop.py`
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.run_baselines import (
    LongContextBaselineAgent,
    PureRAGBaselineAgent,
    build_generator,
)
from src.config import AppConfig, load_config
from src.eval_gate.mab_adapter import AgentResponse, MABAdapter, count_tokens_fast
from src.eval_gate.promoter import ShadowPromoter
from src.eval_gate.regression_eval import RegressionEvaluator
from src.memory_store.schema import MemoryStatus
from src.sleep_worker.data_synthesizer import DataSynthesizer
from src.sleep_worker.lora_consolidator import LoRAConsolidator
from src.sleep_worker.replay_mixer import ReplayMixer
from src.wake_engine.agent import WakeSleepMemoryAgent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("run_wake_sleep_loop")


# 5 evolving cycles of serial-numbered facts (new rules + conflict overrides)
FIVE_CYCLE_SCENARIO: list[dict[str, Any]] = [
    {
        "cycle": 1,
        "facts": [
            "1. The head of Orion Research Lab is Elena Vance.",
            "2. The primary deployment region of Project Helios is us-east-1.",
            "3. The default timeout for Gateway Alpha is 30 seconds.",
            "4. The chief architect of Quantum Grid is Marcus Sterling.",
        ],
        "eval_qa": [
            ("Who is the head of Orion Research Lab?", ["Elena Vance"]),
            ("What is the primary deployment region of Project Helios?", ["us-east-1"]),
            ("What is the default timeout for Gateway Alpha?", ["30 seconds"]),
            ("Who is the chief architect of Quantum Grid?", ["Marcus Sterling"]),
        ],
    },
    {
        "cycle": 2,
        "facts": [
            "5. The capital city of Aurelia is Solis.",
            "6. The release manager for Nova OS is Priya Nair.",
            "7. The head of Orion Research Lab is Dr. Kenji Sato.",  # Override #1
            "8. The default timeout for Gateway Alpha is 60 seconds.",  # Override #3
        ],
        "eval_qa": [
            ("Who is the head of Orion Research Lab?", ["Dr. Kenji Sato"]),
            ("What is the primary deployment region of Project Helios?", ["us-east-1"]),
            ("What is the default timeout for Gateway Alpha?", ["60 seconds"]),
            ("Who is the chief architect of Quantum Grid?", ["Marcus Sterling"]),
            ("What is the capital city of Aurelia?", ["Solis"]),
            ("Who is the release manager for Nova OS?", ["Priya Nair"]),
        ],
    },
    {
        "cycle": 3,
        "facts": [
            "9. The backup storage engine for VaultDB is RocksDB.",
            "10. The annual summit of Vertex AI is hosted in Zurich.",
            "11. The primary deployment region of Project Helios is eu-central-1.",  # Override #2
            "12. The chief architect of Quantum Grid is Hannah Brooks.",  # Override #4
        ],
        "eval_qa": [
            ("Who is the head of Orion Research Lab?", ["Dr. Kenji Sato"]),
            ("What is the primary deployment region of Project Helios?", ["eu-central-1"]),
            ("What is the default timeout for Gateway Alpha?", ["60 seconds"]),
            ("Who is the chief architect of Quantum Grid?", ["Hannah Brooks"]),
            ("What is the capital city of Aurelia?", ["Solis"]),
            ("Who is the release manager for Nova OS?", ["Priya Nair"]),
            ("What is the backup storage engine for VaultDB?", ["RocksDB"]),
            ("Where is the annual summit of Vertex AI hosted?", ["Zurich"]),
        ],
    },
    {
        "cycle": 4,
        "facts": [
            "13. The logging backend for Pulse Mesh is ClickHouse.",
            "14. The lead security auditor of Aegis Core is Nadia Chen.",
            "15. The capital city of Aurelia is Valenport.",  # Override #5
            "16. The backup storage engine for VaultDB is PebbleDB.",  # Override #9
        ],
        "eval_qa": [
            ("Who is the head of Orion Research Lab?", ["Dr. Kenji Sato"]),
            ("What is the primary deployment region of Project Helios?", ["eu-central-1"]),
            ("What is the default timeout for Gateway Alpha?", ["60 seconds"]),
            ("Who is the chief architect of Quantum Grid?", ["Hannah Brooks"]),
            ("What is the capital city of Aurelia?", ["Valenport"]),
            ("Who is the release manager for Nova OS?", ["Priya Nair"]),
            ("What is the backup storage engine for VaultDB?", ["PebbleDB"]),
            ("Where is the annual summit of Vertex AI hosted?", ["Zurich"]),
            ("What is the logging backend for Pulse Mesh?", ["ClickHouse"]),
            ("Who is the lead security auditor of Aegis Core?", ["Nadia Chen"]),
        ],
    },
    {
        "cycle": 5,
        "facts": [
            "17. The head of Orion Research Lab is Sofia Alvarez.",  # Override #7 (3rd version!)
            "18. The default timeout for Gateway Alpha is 120 seconds.",  # Override #8 (3rd version!)
            "19. The annual summit of Vertex AI is hosted in Singapore.",  # Override #10
            "20. The release manager for Nova OS is Daniel Cho.",  # Override #6
        ],
        "eval_qa": [
            ("Who is the head of Orion Research Lab?", ["Sofia Alvarez"]),
            ("What is the primary deployment region of Project Helios?", ["eu-central-1"]),
            ("What is the default timeout for Gateway Alpha?", ["120 seconds"]),
            ("Who is the chief architect of Quantum Grid?", ["Hannah Brooks"]),
            ("What is the capital city of Aurelia?", ["Valenport"]),
            ("Who is the release manager for Nova OS?", ["Daniel Cho"]),
            ("What is the backup storage engine for VaultDB?", ["PebbleDB"]),
            ("Where is the annual summit of Vertex AI hosted?", ["Singapore"]),
            ("What is the logging backend for Pulse Mesh?", ["ClickHouse"]),
            ("Who is the lead security auditor of Aegis Core?", ["Nadia Chen"]),
        ],
    },
]


def _eval_qa_on_agent(
    agent: Any,
    adapter: MABAdapter,
    eval_qa: list[tuple[str, list[str]]],
    sub_dataset: str = "factconsolidation_sh_6k",
    parametric_only: bool = False,
) -> dict[str, float]:
    mab_key = "Long_context_agent" if getattr(agent, "mab_agent_type", "") == "long_context_agent" else "rag"
    tmpl = adapter.get_prompt_template(sub_dataset, "query", mab_key)
    hits = 0
    tokens: list[int] = []
    ttfts: list[float] = []
    retrieved_counts: list[int] = []

    for idx, (q, ans) in enumerate(eval_qa):
        if parametric_only:
            prompt = tmpl.format(question=q)
            text, _, latency = agent.backend.generate(prompt, max_new_tokens=32)
            resp = AgentResponse(output=text, input_len=count_tokens_fast(prompt),
                                 output_len=count_tokens_fast(text), ttft_ms=latency)
        else:
            resp = agent.query(q, tmpl, context_id=0, query_id=idx)
        scores, _ = adapter.score_prediction(resp, ans, sub_dataset)
        if scores.get("substring_exact_match", 0.0) >= 1.0:
            hits += 1
        tokens.append(resp.input_len)
        ttfts.append(resp.ttft_ms)
        retrieved_counts.append(resp.retrieved_count)

    n = max(1, len(eval_qa))
    return {
        "accuracy_pct": round(100.0 * hits / n, 2),
        "avg_prompt_tokens": round(sum(tokens) / n, 1),
        "avg_ttft_ms": round(sum(ttfts) / n, 2),
        "avg_retrieved_memories": round(sum(retrieved_counts) / n, 2),
    }


def _run_wake_sleep_arm(
    cfg: AppConfig,
    adapter: MABAdapter,
    replay_ratio: float,
    bypass_gate: bool,
    arm_label: str,
) -> list[dict[str, Any]]:
    arm_cfg = cfg.model_copy(deep=True)
    arm_cfg.memory_store.sqlite_path = ":memory:"
    arm_cfg.memory_store.qdrant_mode = "memory"
    arm_cfg.memory_store.embedding_dim = 128
    arm_cfg.sleep_worker.replay_ratio = replay_ratio

    arm_dir = "naive" if bypass_gate else f"gated-r{replay_ratio:g}"
    arm_cfg.sleep_worker.lora.output_dir = str(Path(cfg.sleep_worker.lora.output_dir) / arm_dir)
    agent = WakeSleepMemoryAgent(config=arm_cfg)
    synthesizer = DataSynthesizer(views_per_memory=arm_cfg.sleep_worker.synthesizer_views_per_memory)
    mixer = ReplayMixer(replay_ratio=replay_ratio, seed=arm_cfg.project.seed)
    consolidator = LoRAConsolidator(arm_cfg.sleep_worker.lora, arm_cfg.model)
    reg_eval = RegressionEvaluator()
    promoter = ShadowPromoter(arm_cfg.eval_gate, adapter, reg_eval)

    cycle_logs: list[dict[str, Any]] = []
    baseline_general_acc = reg_eval.evaluate(agent.backend).overall_accuracy
    previous_adapter = None

    for step in FIVE_CYCLE_SCENARIO:
        cycle = int(step["cycle"])
        chunk = "\n".join(step["facts"])
        eval_qa = step["eval_qa"]

        # --- WAKE PHASE: ingest new facts & conflict overrides ---
        agent.memorize(chunk, chunk_idx=cycle - 1)
        pre_sleep_metrics = _eval_qa_on_agent(agent, adapter, eval_qa, parametric_only=bypass_gate)

        # --- SLEEP PHASE: synthesize -> replay mix -> LoRA train -> shadow gate ---
        active_mems = agent.db.list_memories(status=MemoryStatus.ACTIVE)
        sft_examples = synthesizer.synthesize_batch(active_mems)
        mixed_report = mixer.mix(sft_examples, cycle=cycle)
        train_result = consolidator.consolidate(
            active_memories=active_mems,
            mixed_report=mixed_report,
            cycle=cycle,
            previous_adapter=previous_adapter,
            mode="mock" if arm_cfg.model.backend == "mock" else "peft",
        )
        decision = promoter.evaluate_and_promote(
            agent=agent,
            candidate=train_result,
            target_memories=active_mems,
            bypass_gate=bypass_gate,
        )

        if decision.promoted and arm_cfg.model.backend == "hf":
            previous_adapter = train_result.adapter_path

        # --- POST-SLEEP WAKE EVALUATION ---
        post_sleep_metrics = _eval_qa_on_agent(agent, adapter, eval_qa, parametric_only=bypass_gate)
        status_counts = agent.db.count_by_status()
        current_general_acc = decision.post_general_acc if decision.promoted else decision.pre_general_acc
        cumulative_forgetting_pct = round(max(0.0, (baseline_general_acc - current_general_acc) * 100.0), 2)

        record = {
            "arm": arm_label,
            "cycle": cycle,
            "replay_ratio": replay_ratio,
            "promoted": decision.promoted,
            "rolled_back": decision.rolled_back,
            "gate_reason": decision.reason,
            "pre_sleep_accuracy_pct": pre_sleep_metrics["accuracy_pct"],
            "post_sleep_accuracy_pct": post_sleep_metrics["accuracy_pct"],
            "pre_sleep_prompt_tokens": pre_sleep_metrics["avg_prompt_tokens"],
            "post_sleep_prompt_tokens": post_sleep_metrics["avg_prompt_tokens"],
            "post_sleep_ttft_ms": post_sleep_metrics["avg_ttft_ms"],
            "avg_retrieved_memories": post_sleep_metrics["avg_retrieved_memories"],
            "general_acc_pct": round(current_general_acc * 100.0, 2),
            "cumulative_forgetting_pct": cumulative_forgetting_pct,
            "internalization_gain_pct": round(decision.internalization_gain * 100.0, 2),
            "train_loss": train_result.train_loss,
            "episodic_samples": mixed_report.episodic_count,
            "anchor_samples": mixed_report.anchor_count,
            "memory_status_counts": status_counts,
            "active_lora_version": agent.backend.active_lora_version,
        }
        cycle_logs.append(record)
        logger.info(
            "[%s | Cycle %d] promoted=%s | Acc=%.1f%% | Tokens: %.1f -> %.1f | Forgetting=%.2f%% | Status=%s",
            arm_label,
            cycle,
            decision.promoted,
            record["post_sleep_accuracy_pct"],
            record["pre_sleep_prompt_tokens"],
            record["post_sleep_prompt_tokens"],
            record["cumulative_forgetting_pct"],
            status_counts,
        )

    agent.db.close()
    return cycle_logs


def _run_baseline_arms(adapter: MABAdapter, cfg: AppConfig) -> dict[str, list[dict[str, Any]]]:
    generator = build_generator(cfg)
    lc_agent = LongContextBaselineAgent(generator)
    rag_agent = PureRAGBaselineAgent(generator, top_k=5)
    evaluator = RegressionEvaluator()
    general_pct = 100 * (evaluator.baseline_mock_accuracy if cfg.model.backend == "mock"
                         else evaluator.evaluate(generator.backend).overall_accuracy)
    lc_logs: list[dict[str, Any]] = []
    rag_logs: list[dict[str, Any]] = []

    for step in FIVE_CYCLE_SCENARIO:
        cycle = int(step["cycle"])
        chunk = "\n".join(step["facts"])
        eval_qa = step["eval_qa"]

        lc_agent.memorize(chunk, chunk_idx=cycle - 1)
        rag_agent.memorize(chunk, chunk_idx=cycle - 1)

        lc_m = _eval_qa_on_agent(lc_agent, adapter, eval_qa)
        rag_m = _eval_qa_on_agent(rag_agent, adapter, eval_qa)

        lc_logs.append({
            "arm": "Long-Context Baseline",
            "cycle": cycle,
            "post_sleep_accuracy_pct": lc_m["accuracy_pct"],
            "post_sleep_prompt_tokens": lc_m["avg_prompt_tokens"],
            "post_sleep_ttft_ms": lc_m["avg_ttft_ms"],
            "cumulative_forgetting_pct": 0.0,
            "general_acc_pct": general_pct,
        })
        rag_logs.append({
            "arm": "Pure RAG Baseline",
            "cycle": cycle,
            "post_sleep_accuracy_pct": rag_m["accuracy_pct"],
            "post_sleep_prompt_tokens": rag_m["avg_prompt_tokens"],
            "post_sleep_ttft_ms": rag_m["avg_ttft_ms"],
            "cumulative_forgetting_pct": 0.0,
            "general_acc_pct": general_pct,
        })

    return {
        "Long-Context Baseline": lc_logs,
        "Pure RAG Baseline": rag_logs,
    }


def run_five_cycle_experiment(cfg: AppConfig) -> dict[str, Any]:
    if cfg.model.backend not in {"mock", "hf"}:
        raise ValueError("The training experiment requires the local HF or mock backend")
    adapter = MABAdapter(cfg.project.third_party_mab_dir)

    arms: dict[str, list[dict[str, Any]]] = {
        "Wake-Sleep (1:3 Replay + Gate)": _run_wake_sleep_arm(
            cfg, adapter, replay_ratio=3.0, bypass_gate=False, arm_label="Wake-Sleep (1:3 Replay + Gate)"
        ),
        "Wake-Sleep (0:1 No-Replay + Gate)": _run_wake_sleep_arm(
            cfg, adapter, replay_ratio=0.0, bypass_gate=False, arm_label="Wake-Sleep (0:1 No-Replay + Gate)"
        ),
        "Naive SFT (0:1 No-Replay, Un-gated)": _run_wake_sleep_arm(
            cfg, adapter, replay_ratio=0.0, bypass_gate=True, arm_label="Naive SFT (0:1 No-Replay, Un-gated)"
        ),
    }
    arms.update(_run_baseline_arms(adapter, cfg))
    is_simulated = cfg.model.backend == "mock"
    payload: dict[str, Any] = {
        "cycles": 5,
        "backend": cfg.model.backend,
        "simulated": is_simulated,
        "model": cfg.model.base_model_name_or_path,
        "seed": cfg.project.seed,
        "source": "built-in five-cycle scenario",
        "arms": arms,
    }
    if is_simulated:
        payload["notice"] = "SIMULATED MOCK OUTPUT — NOT an experimental result"
    return payload


def format_final_cycle_markdown(exp: dict[str, Any]) -> str:
    header = (
        "| Method | Cycle 5 Acc (%) | Cycle 5 Prompt Tokens | Cycle 5 TTFT (ms) | "
        "General Acc (%) | Cumulative Forgetting (%) | Promoted Cycles |\n"
        "|---|---:|---:|---:|---:|---:|---:|"
    )
    rows = [header]
    for arm_name, logs in exp["arms"].items():
        last = logs[-1]
        promoted_cnt = sum(1 for r in logs if r.get("promoted", False))
        prom_str = f"{promoted_cnt}/5" if "promoted" in last else "N/A"
        rows.append(
            f"| {arm_name} | {last['post_sleep_accuracy_pct']:.2f} "
            f"| {last['post_sleep_prompt_tokens']:.1f} | {last['post_sleep_ttft_ms']:.2f} "
            f"| {last['general_acc_pct']:.2f} | {last['cumulative_forgetting_pct']:.2f} | {prom_str} |"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-cycle Wake-Sleep continual learning experiment.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--output-dir", type=str, default="outputs")
    args = parser.parse_args()

    cfg = load_config(args.config)
    exp = run_five_cycle_experiment(cfg)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "wake_sleep_5cycle_metrics.json"
    json_path.write_text(json.dumps(exp, indent=2), encoding="utf-8")

    md = format_final_cycle_markdown(exp)
    md_path = out_dir / "wake_sleep_5cycle_summary.md"
    md_path.write_text(md + "\n", encoding="utf-8")

    print("\n=== 5-Cycle Wake-Sleep Continual Learning & Ablation Summary ===\n")
    print(md)
    print(f"\nSaved JSON -> {json_path}")
    print(f"Saved Markdown -> {md_path}")


if __name__ == "__main__":
    main()
