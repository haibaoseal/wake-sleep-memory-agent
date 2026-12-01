"""Unit tests for Milestone 3: Sleep Worker, Replay Mixer, Shadow Promoter, and 5-cycle loop."""

from __future__ import annotations

from pathlib import Path

from scripts.run_wake_sleep_loop import run_five_cycle_experiment
from src.config import AppConfig
from src.eval_gate.mab_adapter import MABAdapter
from src.eval_gate.promoter import ShadowPromoter
from src.eval_gate.regression_eval import RegressionEvaluator
from src.memory_store.schema import MemoryRecord, MemoryStatus
from src.sleep_worker.data_synthesizer import DataSynthesizer
from src.sleep_worker.lora_consolidator import LoRAConsolidator
from src.sleep_worker.replay_mixer import ReplayMixer
from src.wake_engine.agent import WakeSleepMemoryAgent


def test_data_synthesizer_and_replay_mixer_ratios() -> None:
    records = [
        MemoryRecord(
            entity_key="head of orion research lab",
            content="17. The head of Orion Research Lab is Sofia Alvarez.",
            fact_value="Sofia Alvarez",
            status=MemoryStatus.ACTIVE,
        ),
        MemoryRecord(
            entity_key="default timeout for gateway alpha",
            content="18. The default timeout for Gateway Alpha is 120 seconds.",
            fact_value="120 seconds",
            status=MemoryStatus.ACTIVE,
        ),
        MemoryRecord(
            entity_key="stale rule",
            content="1. Old rule.",
            fact_value="Old",
            status=MemoryStatus.DEPRECATED,
        ),
    ]

    synth = DataSynthesizer(views_per_memory=3)
    ep_samples = synth.synthesize_batch(records)
    # 2 ACTIVE records x 3 views = 6; DEPRECATED record excluded
    assert len(ep_samples) == 6
    assert all(not ex.is_anchor for ex in ep_samples)

    # 1:3 anchor replay ratio
    mixer_1_3 = ReplayMixer(replay_ratio=3.0, seed=42)
    mixed = mixer_1_3.mix(ep_samples, cycle=1)
    assert mixed.episodic_count == 6
    assert mixed.anchor_count == 18
    assert mixed.total_count == 24
    assert mixed.actual_replay_ratio == 3.0

    # 0:1 no-replay ablation
    mixer_0_1 = ReplayMixer(replay_ratio=0.0, seed=42)
    mixed_no_replay = mixer_0_1.mix(ep_samples, cycle=1)
    assert mixed_no_replay.episodic_count == 6
    assert mixed_no_replay.anchor_count == 0
    assert mixed_no_replay.total_count == 6
    assert mixed_no_replay.actual_replay_ratio == 0.0


def test_shadow_promoter_approves_replay_and_rolls_back_forgetting(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.memory_store.sqlite_path = ":memory:"
    cfg.memory_store.qdrant_mode = "memory"
    cfg.memory_store.embedding_dim = 128
    cfg.sleep_worker.lora.output_dir = str(tmp_path / "adapters")

    agent = WakeSleepMemoryAgent(config=cfg)
    agent.memorize(
        "1. The head of Orion Research Lab is Elena Vance.\n"
        "2. The primary deployment region of Project Helios is us-east-1.",
        chunk_idx=0,
    )
    active_mems = agent.db.list_memories(status=MemoryStatus.ACTIVE)
    synth = DataSynthesizer(views_per_memory=3)
    ep_samples = synth.synthesize_batch(active_mems)
    consolidator = LoRAConsolidator(cfg.sleep_worker.lora, cfg.model)
    promoter = ShadowPromoter(cfg.eval_gate, MABAdapter(), RegressionEvaluator())

    # Case A: 0:1 no-replay causes >1.5% forgetting drop -> MUST ROLL BACK!
    no_replay_mix = ReplayMixer(replay_ratio=0.0).mix(ep_samples, cycle=1)
    cand_bad = consolidator.consolidate(active_mems, no_replay_mix, cycle=1, mode="mock")
    decision_bad = promoter.evaluate_and_promote(agent, cand_bad, active_mems)

    assert decision_bad.promoted is False
    assert decision_bad.rolled_back is True
    assert decision_bad.general_regression_drop >= cfg.eval_gate.max_general_regression_drop
    assert agent.backend.active_lora_version == "base"
    assert agent.db.count_by_status()["active"] == 2
    assert agent.db.count_by_status()["consolidated"] == 0

    # Case B: 1:3 anchor replay keeps drop <1.5% and internalization gain >5% -> PROMOTED!
    good_mix = ReplayMixer(replay_ratio=3.0).mix(ep_samples, cycle=1)
    cand_good = consolidator.consolidate(active_mems, good_mix, cycle=1, mode="mock")
    decision_good = promoter.evaluate_and_promote(agent, cand_good, active_mems)

    assert decision_good.promoted is True
    assert decision_good.rolled_back is False
    assert decision_good.internalization_gain > cfg.eval_gate.min_internalization_gain
    assert decision_good.general_regression_drop < cfg.eval_gate.max_general_regression_drop
    assert agent.backend.active_lora_version == cand_good.version
    assert agent.db.count_by_status()["active"] == 0
    assert agent.db.count_by_status()["consolidated"] == 2
    agent.db.close()


def test_five_cycle_wake_sleep_end_to_end(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.sleep_worker.lora.output_dir = str(tmp_path / "adapters")

    exp = run_five_cycle_experiment(cfg)
    assert exp["cycles"] == 5

    ws_replay = exp["arms"]["Wake-Sleep (1:3 Replay + Gate)"]
    ws_no_replay_gated = exp["arms"]["Wake-Sleep (0:1 No-Replay + Gate)"]
    naive_ungated = exp["arms"]["Naive SFT (0:1 No-Replay, Un-gated)"]
    long_ctx = exp["arms"]["Long-Context Baseline"]

    # 1:3 Replay promotes all 5 cycles, achieves 100% accuracy, low forgetting (<1.5% cumulative)
    assert all(r["promoted"] for r in ws_replay)
    assert ws_replay[-1]["post_sleep_accuracy_pct"] == 100.0
    assert ws_replay[-1]["cumulative_forgetting_pct"] < 1.5
    # Prompt tokens after consolidation are much lower than Long-Context
    assert ws_replay[-1]["post_sleep_prompt_tokens"] < long_ctx[-1]["post_sleep_prompt_tokens"]

    # 0:1 No-Replay + Gate rolls back every cycle -> 0% forgetting (safety gate worked!)
    assert all(r["rolled_back"] for r in ws_no_replay_gated)
    assert ws_no_replay_gated[-1]["cumulative_forgetting_pct"] == 0.0

    # Un-gated 0:1 Naive SFT suffers severe cumulative catastrophic forgetting
    assert naive_ungated[-1]["cumulative_forgetting_pct"] > 10.0
