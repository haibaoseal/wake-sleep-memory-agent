"""Additional edge-case tests: config env expansion, MAB scoring, statistical gate, and metrics."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.api.server import MetricsCollector
from src.config import AppConfig, EvalGateConfig, load_config
from src.eval_gate.mab_adapter import (
    AgentResponse,
    MABAdapter,
    chunk_text_by_lines_or_tokens,
    resolve_primary_metric,
)
from src.eval_gate.promoter import ShadowPromoter
from src.eval_gate.regression_eval import RegressionEvaluator
from src.memory_store.schema import MemoryStatus
from src.sleep_worker.data_synthesizer import DataSynthesizer
from src.sleep_worker.lora_consolidator import LoRAConsolidator
from src.sleep_worker.replay_mixer import ReplayMixer
from src.wake_engine.agent import WakeSleepMemoryAgent


@pytest.mark.parametrize(
    "raw_yaml,env_vars,expected_path",
    [
        ("memory_store:\n  sqlite_path: ${WS_HOME:-data}/db.sqlite\n", {}, "data/db.sqlite"),
        ("memory_store:\n  sqlite_path: ${WS_HOME:-data}/db.sqlite\n", {"WS_HOME": "/srv/ws"}, "/srv/ws/db.sqlite"),
        ("model:\n  base_model_name_or_path: ${WS_MODELS:-models}/qwen\n", {"WS_MODELS": "/opt/m"}, "/opt/m/qwen"),
        ("project:\n  third_party_mab_dir: ${WS_MAB_DIR:-third_party/MemoryAgentBench}\n", {}, "third_party/MemoryAgentBench"),
    ],
)
def test_config_env_expansion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_yaml: str,
    env_vars: dict[str, str],
    expected_path: str,
) -> None:
    monkeypatch.delenv("WS_HOME", raising=False)
    monkeypatch.delenv("WS_MODELS", raising=False)
    monkeypatch.delenv("WS_MAB_DIR", raising=False)
    for k, v in env_vars.items():
        monkeypatch.setenv(k, v)
    cfg_file = tmp_path / "test.yaml"
    cfg_file.write_text(raw_yaml, encoding="utf-8")
    cfg = load_config(cfg_file)
    vals = {
        cfg.memory_store.sqlite_path,
        cfg.model.base_model_name_or_path,
        cfg.project.third_party_mab_dir,
    }
    assert expected_path in vals


@pytest.mark.parametrize(
    "sub_dataset,expected_metric",
    [
        ("factconsolidation_sh_6k", "substring_exact_match"),
        ("factconsolidation_mh_32k", "substring_exact_match"),
        ("eventqa_full", "substring_exact_match"),
        ("ruler_qa1_197k", "substring_exact_match"),
        ("icl_banking77_5900shot_balance", "exact_match"),
        ("icl_clinic150_7050shot_balance", "exact_match"),
        ("detective_qa", "exact_match"),
        ("recsys_redial_full", "recsys_recall@5"),
    ],
)
def test_resolve_primary_metric_mapping(sub_dataset: str, expected_metric: str) -> None:
    assert resolve_primary_metric(sub_dataset) == expected_metric


@pytest.mark.parametrize("chunk_limit", [16, 32, 64, 256, 512])
def test_chunking_preserves_all_nonempty_lines(chunk_limit: int) -> None:
    lines = [f"{i}. Entity {i} has value {i*7}." for i in range(1, 21)]
    chunks = chunk_text_by_lines_or_tokens("\n".join(lines), chunk_size_tokens=chunk_limit)
    assert len(chunks) >= 1
    rejoined = [ln for c in chunks for ln in c.splitlines() if ln.strip()]
    assert rejoined == lines


@pytest.mark.parametrize(
    "prediction,expected,want_sub",
    [
        ("Sofia Alvarez", ["Sofia Alvarez"], 1.0),
        ("Answer: Sofia Alvarez", ["Sofia Alvarez"], 1.0),
        ("The head is Sofia Alvarez.", ["Sofia Alvarez"], 1.0),
        ("Elena Vance", ["Sofia Alvarez"], 0.0),
        ("eu-central-1", ["eu-central-1"], 1.0),
        ("us-east-1", ["eu-central-1"], 0.0),
        ("120 seconds", ["120 seconds"], 1.0),
        ("30 seconds", ["120 seconds"], 0.0),
    ],
)
def test_mab_scoring_variants(prediction: str, expected: list[str], want_sub: float) -> None:
    adapter = MABAdapter("third_party/MemoryAgentBench")
    resp = AgentResponse(output=prediction, input_len=50, output_len=3)
    scores, _ = adapter.score_prediction(resp, expected, "factconsolidation_sh_6k")
    assert scores["substring_exact_match"] == want_sub


@pytest.mark.parametrize("gate_mode", ["statistical", "legacy"])
@pytest.mark.parametrize("replay_ratio,expect_promoted", [(3.0, True), (0.0, False)])
def test_shadow_promoter_both_modes_with_mock_backend(
    tmp_path: Path,
    gate_mode: str,
    replay_ratio: float,
    expect_promoted: bool,
) -> None:
    cfg = AppConfig()
    cfg.memory_store.sqlite_path = ":memory:"
    cfg.memory_store.qdrant_mode = "memory"
    cfg.memory_store.embedding_dim = 128
    cfg.sleep_worker.lora.output_dir = str(tmp_path / "adapters")
    cfg.eval_gate = EvalGateConfig(
        gate_mode=gate_mode,  # type: ignore[arg-type]
        bootstrap_resamples=1000,
        min_internalization_gain=0.05,
        max_general_regression_drop=0.015,
    )

    agent = WakeSleepMemoryAgent(cfg)
    try:
        agent.memorize(
            "1. The head of Orion Research Lab is Elena Vance.\n"
            "2. The default timeout for Gateway Alpha is 30 seconds.\n"
            "3. The backup storage engine for VaultDB is RocksDB.",
            chunk_idx=0,
        )
        mems = agent.db.list_memories(status=MemoryStatus.ACTIVE)
        synth = DataSynthesizer(views_per_memory=3)
        mixed = ReplayMixer(replay_ratio=replay_ratio, seed=42).mix(synth.synthesize_batch(mems), cycle=1)
        cand = LoRAConsolidator(cfg.sleep_worker.lora, cfg.model).consolidate(mems, mixed, cycle=1, mode="mock")

        # Use 200-item mock regression set so 0.23% vs 3.0% drift is cleanly resolved by bootstrap
        dummy_items = [("gsm8k", f"q{i}", "1") for i in range(200)]
        promoter = ShadowPromoter(cfg.eval_gate, MABAdapter(), RegressionEvaluator(dummy_items))
        decision = promoter.evaluate_and_promote(agent, cand, mems)
        assert decision.promoted is expect_promoted
        assert decision.gate_mode == gate_mode
        assert f"mode={gate_mode}" in decision.reason
        if expect_promoted:
            assert agent.db.count_by_status()["consolidated"] == 3
        else:
            assert agent.db.count_by_status()["active"] == 3
    finally:
        agent.db.close()


@pytest.mark.parametrize(
    "latencies,expected_le_50",
    [
        ([5.0, 20.0, 49.9], 3),
        ([50.0, 50.1, 200.0], 1),
        ([1200.0], 0),
    ],
)
def test_prometheus_metrics_histogram_buckets(
    latencies: list[float], expected_le_50: int
) -> None:
    mc = MetricsCollector()
    for lat in latencies:
        mc.observe_query(retrieved_count=2, ttft_ms=lat)
    mc.record_gate(True)
    mc.record_gate(False)
    mc.record_oom()
    rendered = mc.render_prometheus(active_memories=4, consolidated_memories=10)
    assert f'ws_ttft_ms_bucket{{le="50"}} {expected_le_50}' in rendered
    assert f"ws_queries_total {len(latencies)}" in rendered
    assert "ws_gate_promotions_total 1" in rendered
    assert "ws_gate_rejections_total 1" in rendered
    assert "ws_oom_rollbacks_total 1" in rendered


@pytest.mark.parametrize("n_items", [10, 25, 50, 100, 200, 500])
def test_regression_evaluator_from_jsonl_stratified_slicing(n_items: int) -> None:
    ev = RegressionEvaluator.from_jsonl("evals/regression_v1.jsonl", max_items=n_items)
    assert len(ev.items) == n_items
    gsm = sum(1 for d, _, _ in ev.items if d == "gsm8k")
    mmlu = sum(1 for d, _, _ in ev.items if d == "mmlu")
    assert gsm == n_items // 2
    assert mmlu == n_items - gsm


@pytest.mark.parametrize("lang,min_count", [("en", 30), ("zh", 30), ("bilingual", 30)])
def test_free_text_conflicts_dataset_language_coverage(lang: str, min_count: int) -> None:
    import json

    path = Path("evals/free_text_conflicts_v1.jsonl")
    assert path.exists()
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) >= 100
    subset = [r for r in rows if r["language"] == lang]
    assert len(subset) >= min_count
    assert all(len(r["turns"]) >= 2 and r["answer"] and r["stale_answers"] for r in subset)


@pytest.mark.parametrize("bad_ratio", [-0.1, -1.0, -10.0])
def test_replay_mixer_rejects_negative_ratio(bad_ratio: float) -> None:
    with pytest.raises(ValueError, match=">= 0.0"):
        ReplayMixer(replay_ratio=bad_ratio)


@pytest.mark.parametrize("bad_mode", ["invalid", "", "none"])
def test_eval_gate_config_rejects_unknown_gate_mode(bad_mode: str) -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        EvalGateConfig(gate_mode=bad_mode)  # type: ignore[arg-type]


@pytest.mark.parametrize("views", [1, 2, 3, 5])
def test_data_synthesizer_caps_views_at_train_bucket_size(views: int) -> None:
    from src.memory_store.schema import MemoryRecord

    synth = DataSynthesizer(views_per_memory=views)
    rec = MemoryRecord(entity_key="alpha", content="1. alpha is beta", fact_value="beta")
    out = synth.synthesize_record(rec)
    assert 1 <= len(out) <= 3
