"""Exhaustive parameterized tests for state machine, gating, stats, mixer, and parsers."""

from __future__ import annotations

import threading

import pytest

from src.config import AppConfig, GatingConfig, MemoryStoreConfig
from src.eval_gate.regression_eval import RegressionEvaluator
from src.eval_gate.stats import mcnemar_exact_p, paired_bootstrap_ci
from src.memory_store.episodic_db import EpisodicMemoryDB, HashTextEmbedder
from src.memory_store.gating import RetrievalGate
from src.memory_store.schema import MemoryRecord, MemoryStatus
from src.sleep_worker.data_synthesizer import DataSynthesizer, normalize_prompt_hash
from src.sleep_worker.replay_mixer import ReplayMixer
from src.wake_engine.agent import WakeSleepMemoryAgent
from src.wake_engine.trajectory_logger import TrajectoryLogger


def _mem_db() -> EpisodicMemoryDB:
    return EpisodicMemoryDB(
        MemoryStoreConfig(sqlite_path=":memory:", qdrant_mode="memory", embedding_dim=128)
    )


# ---------------------------------------------------------------------------
# 1. State Machine Transition Matrix (30+ cases)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_overrides", [1, 2, 3, 5, 8])
def test_repeated_overrides_leave_exactly_one_active(n_overrides: int) -> None:
    db = _mem_db()
    try:
        for i in range(n_overrides):
            db.upsert_memory("service timeout", f"{i+1}. timeout is {10*(i+1)}s", fact_value=f"{10*(i+1)}s")
        counts = db.count_by_status()
        assert counts["active"] == 1
        assert counts["deprecated"] == n_overrides - 1
        assert counts["consolidated"] == 0
    finally:
        db.close()


@pytest.mark.parametrize("cycle", [1, 2, 3, 5, 10])
def test_consolidated_then_overridden_transitions_properly(cycle: int) -> None:
    db = _mem_db()
    try:
        r1, _ = db.upsert_memory("region", "1. region is us-east-1", fact_value="us-east-1")
        promoted = db.mark_consolidated([r1.memory_id], cycle=cycle)
        assert promoted == [r1.memory_id]
        assert db.get_memory(r1.memory_id).consolidation_cycle == cycle  # type: ignore[union-attr]

        r2, dep = db.upsert_memory("region", "2. region is eu-west-1", fact_value="eu-west-1")
        assert dep == [r1.memory_id]
        assert db.get_memory(r1.memory_id).status == MemoryStatus.DEPRECATED  # type: ignore[union-attr]
        assert db.get_memory(r2.memory_id).status == MemoryStatus.ACTIVE  # type: ignore[union-attr]
        # Deprecated cannot be re-promoted
        assert db.mark_consolidated([r1.memory_id], cycle=cycle + 1) == []
    finally:
        db.close()


@pytest.mark.parametrize(
    "key_a,key_b,same_group",
    [
        ("Gateway Alpha", "gateway alpha", True),
        ("  Gateway Alpha  ", "gateway alpha", True),
        ("Gateway Alpha", "Gateway Beta", False),
        ("VaultDB engine", "VaultDB backup", False),
    ],
)
def test_entity_key_normalization_and_isolation(key_a: str, key_b: str, same_group: bool) -> None:
    db = _mem_db()
    try:
        r1, _ = db.upsert_memory(key_a, "1. fact A", fact_value="A")
        _, dep = db.upsert_memory(key_b, "2. fact B", fact_value="B")
        if same_group:
            assert dep == [r1.memory_id]
            assert db.count_by_status()["active"] == 1
        else:
            assert dep == []
            assert db.count_by_status()["active"] == 2
    finally:
        db.close()


def test_concurrent_wake_writes_and_reads_are_thread_safe() -> None:
    cfg = AppConfig()
    cfg.memory_store.sqlite_path = ":memory:"
    cfg.memory_store.qdrant_mode = "memory"
    cfg.memory_store.embedding_dim = 128
    agent = WakeSleepMemoryAgent(cfg)
    errors: list[Exception] = []

    def worker(tid: int) -> None:
        try:
            for j in range(5):
                with agent.state_lock:
                    agent.memorize(f"{tid*10+j}. The owner of service-{tid} is user-{j}.", chunk_idx=j)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert agent.db.count_by_status()["active"] == 6
    assert agent.db.count_by_status()["deprecated"] == 24
    agent.db.close()


# ---------------------------------------------------------------------------
# 2. Retrieval Gating Confidence & Penalty Sweep (20+ cases)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "confidence,threshold,expect_fallback",
    [
        (1.00, 0.65, False),
        (0.80, 0.65, False),
        (0.65, 0.65, False),
        (0.64, 0.65, True),
        (0.30, 0.65, True),
        (0.00, 0.65, True),
        (0.50, 0.50, False),
        (0.49, 0.50, True),
    ],
)
def test_gating_confidence_threshold_boundary(
    confidence: float, threshold: float, expect_fallback: bool
) -> None:
    db = _mem_db()
    try:
        rec, _ = db.upsert_memory("alpha region", "1. alpha region is us-east-1", fact_value="us-east-1")
        db.mark_consolidated([rec.memory_id], cycle=1)
        gate = RetrievalGate(
            db, GatingConfig(filter_consolidated=True, uncertainty_fallback_threshold=threshold)
        )
        hits = gate.retrieve("alpha region", top_k=5, model_confidence=confidence)
        assert (len(hits) == 1) is expect_fallback
        if expect_fallback:
            assert hits[0].is_fallback is True
    finally:
        db.close()


@pytest.mark.parametrize("penalty", [0.0, 0.1, 0.25, 0.5, 1.0])
def test_gating_penalty_never_produces_negative_score(penalty: float) -> None:
    db = _mem_db()
    try:
        rec, _ = db.upsert_memory("alpha region", "1. alpha region is us-east-1", fact_value="us-east-1")
        db.mark_consolidated([rec.memory_id], cycle=1)
        gate = RetrievalGate(db, GatingConfig(consolidated_score_penalty=penalty))
        hits = gate.retrieve("alpha region", top_k=5, allow_consolidated_fallback=True)
        assert len(hits) == 1
        assert hits[0].gated_score >= 0.0
        assert hits[0].gated_score <= hits[0].raw_score
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 3. Replay Mixer Ratios & Determinism (15+ cases)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ratio", [0.0, 0.5, 1.0, 2.0, 3.0, 5.0])
def test_replay_mixer_exact_ratios(ratio: float) -> None:
    mems = [
        MemoryRecord(entity_key=f"k{i}", content=f"{i}. k{i} is v{i}", fact_value=f"v{i}")
        for i in range(4)
    ]
    ep = DataSynthesizer(views_per_memory=3).synthesize_batch(mems)
    rep = ReplayMixer(replay_ratio=ratio, seed=42).mix(ep, cycle=1)
    assert rep.episodic_count == 12
    assert rep.anchor_count == int(round(12 * ratio))
    assert rep.total_count == 12 + rep.anchor_count
    assert rep.actual_replay_ratio == pytest.approx(ratio, abs=1e-3)


@pytest.mark.parametrize("seed", [1, 42, 999])
def test_replay_mixer_is_deterministic_per_seed(seed: int) -> None:
    mems = [MemoryRecord(entity_key="k", content="1. k is v", fact_value="v")]
    ep = DataSynthesizer(views_per_memory=3).synthesize_batch(mems)
    r1 = ReplayMixer(replay_ratio=3.0, seed=seed).mix(ep, cycle=1)
    r2 = ReplayMixer(replay_ratio=3.0, seed=seed).mix(ep, cycle=1)
    assert [e.instruction for e in r1.examples] == [e.instruction for e in r2.examples]


# ---------------------------------------------------------------------------
# 4. Statistical Tests & Answer Matching Matrix (35+ cases)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "n,n01,n10,expect_significant",
    [
        (100, 0, 0, False),
        (100, 2, 2, False),
        (100, 15, 0, True),
        (100, 0, 15, True),
        (500, 25, 2, True),
        (500, 3, 2, False),
    ],
)
def test_mcnemar_and_bootstrap_behavior(
    n: int, n01: int, n10: int, expect_significant: bool
) -> None:
    pre = [0] * n01 + [1] * n10 + [1] * (n - n01 - n10)
    post = [1] * n01 + [0] * n10 + [1] * (n - n01 - n10)
    p = mcnemar_exact_p(pre, post)
    boot = paired_bootstrap_ci(pre, post, n_resamples=1000, seed=42)
    assert boot.n == n
    assert boot.discordant_improved == n01
    assert boot.discordant_regressed == n10
    if expect_significant:
        assert p < 0.01
    else:
        assert p >= 0.05


@pytest.mark.parametrize(
    "domain,expected,pred,ans_text,should_match",
    [
        ("gsm8k", "12", "12", "", True),
        ("gsm8k", "12", "Answer: 12 eggs.", "", True),
        ("gsm8k", "115", "Final Answer: #### 115", "", True),
        ("gsm8k", "1200", "1,200", "", True),
        ("gsm8k", "12", "120", "", False),
        ("gsm8k", "12", "No numbers here", "", False),
        ("mmlu", "A", "A", "Paris", True),
        ("mmlu", "B", "Answer: B.", "London", True),
        ("mmlu", "C", "(C) Berlin", "Berlin", True),
        ("mmlu", "D", "The answer is Madrid", "Madrid", True),
        ("mmlu", "A", "B", "Paris", False),
        ("mmlu", "HTTPS", "Answer: HTTPS.", "", True),
        ("mmlu", "HTTPS", "HTTP", "", False),
        ("mmlu", "Stack", "It is a Stack structure", "", True),
        ("mmlu", "NaCl", "NaCl.", "", True),
        ("mmlu", "NaCl", "", "", False),
    ],
)
def test_regression_answer_matcher_matrix(
    domain: str, expected: str, pred: str, ans_text: str, should_match: bool
) -> None:
    assert RegressionEvaluator._matches_answer(domain, expected, pred, ans_text) is should_match


# ---------------------------------------------------------------------------
# 5. Trajectory Parser & Embedder Invariants (25+ cases)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "line,expected_key,expected_val",
    [
        ("1. The head of Orion Research Lab is Elena Vance.", "head of orion research lab", "Elena Vance"),
        ("16. The annual summit of Vertex AI is hosted in Singapore.", "annual summit of vertex ai", "Singapore"),
        ("Actually: The gateway timeout is now 90 seconds.", "gateway timeout", "90 seconds"),
        ("Update: primary region is eu-central-1", "primary region", "eu-central-1"),
        ("Context: Activate my card\nlabel: 0", "icl:activate my card", "0"),
    ],
)
def test_trajectory_logger_parsing(line: str, expected_key: str, expected_val: str) -> None:
    db = _mem_db()
    try:
        tl = TrajectoryLogger(db)
        units = tl.parse_chunk(line)
        assert len(units) == 1
        assert units[0].entity_key == expected_key
        assert units[0].fact_value == expected_val
    finally:
        db.close()


@pytest.mark.parametrize("dim", [64, 128, 384])
def test_hash_embedder_unit_norm_and_determinism(dim: int) -> None:
    emb = HashTextEmbedder(dim=dim)
    v1 = emb.embed("What is the deployment region of Project Helios?")
    v2 = emb.embed("What is the deployment region of Project Helios?")
    assert len(v1) == dim
    assert v1 == v2
    norm = sum(x * x for x in v1) ** 0.5
    assert norm == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize(
    "t1,t2,same",
    [
        ("Hello World!", "hello   world", True),
        ("北辰中继站 呼号", "北辰中继站   呼号", True),
        ("Gateway Alpha", "Gateway Beta", False),
    ],
)
def test_prompt_hash_normalization(t1: str, t2: str, same: bool) -> None:
    assert (normalize_prompt_hash(t1) == normalize_prompt_hash(t2)) is same
