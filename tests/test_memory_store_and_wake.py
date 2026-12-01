"""Unit tests for Milestone 2: Episodic DB conflict state machine, gating, and Wake Engine."""

from __future__ import annotations

from src.config import AppConfig, GatingConfig, MemoryStoreConfig
from src.eval_gate.mab_adapter import MABAdapter
from src.memory_store.episodic_db import EpisodicMemoryDB
from src.memory_store.gating import RetrievalGate
from src.memory_store.schema import MemoryStatus
from src.wake_engine.agent import WakeSleepMemoryAgent


def _make_inmemory_db() -> EpisodicMemoryDB:
    cfg = MemoryStoreConfig(
        sqlite_path=":memory:",
        qdrant_mode="memory",
        embedding_backend="hash",
        embedding_dim=128,
    )
    return EpisodicMemoryDB(cfg)


def test_conflict_override_active_and_consolidated() -> None:
    db = _make_inmemory_db()

    # 1. Insert v1 (ACTIVE)
    r1, dep1 = db.upsert_memory(
        entity_key="head of orion research lab",
        content="1. The head of Orion Research Lab is Elena Vance.",
        fact_value="Elena Vance",
    )
    assert dep1 == []
    assert r1.status == MemoryStatus.ACTIVE

    # 2. Insert v2 with same entity_key -> v1 becomes DEPRECATED
    r2, dep2 = db.upsert_memory(
        entity_key="head of orion research lab",
        content="9. The head of Orion Research Lab is Dr. Kenji Sato.",
        fact_value="Dr. Kenji Sato",
    )
    assert dep2 == [r1.memory_id]
    assert db.get_memory(r1.memory_id).status == MemoryStatus.DEPRECATED  # type: ignore[union-attr]
    assert db.get_memory(r2.memory_id).status == MemoryStatus.ACTIVE  # type: ignore[union-attr]

    # 3. Promote v2 to CONSOLIDATED (Sleep Cycle 1)
    promoted = db.mark_consolidated([r1.memory_id, r2.memory_id], cycle=1)
    # Race-condition guard: r1 (DEPRECATED) must NOT be promoted!
    assert promoted == [r2.memory_id]
    assert db.get_memory(r1.memory_id).status == MemoryStatus.DEPRECATED  # type: ignore[union-attr]
    assert db.get_memory(r2.memory_id).status == MemoryStatus.CONSOLIDATED  # type: ignore[union-attr]
    assert db.get_memory(r2.memory_id).consolidation_cycle == 1  # type: ignore[union-attr]

    # 4. Insert v3 with same entity_key -> previously CONSOLIDATED v2 must become DEPRECATED!
    r3, dep3 = db.upsert_memory(
        entity_key="head of orion research lab",
        content="17. The head of Orion Research Lab is Sofia Alvarez.",
        fact_value="Sofia Alvarez",
    )
    assert dep3 == [r2.memory_id]
    assert db.get_memory(r2.memory_id).status == MemoryStatus.DEPRECATED  # type: ignore[union-attr]
    assert db.get_memory(r3.memory_id).status == MemoryStatus.ACTIVE  # type: ignore[union-attr]

    counts = db.count_by_status()
    assert counts == {"active": 1, "consolidated": 0, "deprecated": 2}

    logs = db.get_transition_logs()
    assert any(
        log.memory_id == r2.memory_id
        and log.old_status == "consolidated"
        and log.new_status == "deprecated"
        for log in logs
    )
    db.close()


def test_retrieval_gating_and_uncertainty_fallback() -> None:
    db = _make_inmemory_db()
    gate = RetrievalGate(
        db,
        GatingConfig(
            filter_consolidated=True,
            consolidated_score_penalty=0.15,
            uncertainty_fallback_threshold=0.65,
        ),
    )

    old_rec, _ = db.upsert_memory(
        entity_key="primary deployment region of project helios",
        content="2. The primary deployment region of Project Helios is us-east-1.",
        fact_value="us-east-1",
    )
    new_rec, _ = db.upsert_memory(
        entity_key="primary deployment region of project helios",
        content="10. The primary deployment region of Project Helios is eu-central-1.",
        fact_value="eu-central-1",
    )
    db.mark_consolidated([new_rec.memory_id], cycle=1)

    # Default online retrieval (high confidence) -> consolidated record filtered out!
    default_hits = gate.retrieve(
        "What is the primary deployment region of Project Helios?",
        top_k=5,
        model_confidence=0.95,
    )
    assert default_hits == []

    # Uncertainty fallback (low confidence) -> consolidated record recalled with penalty;
    # deprecated old_rec is STILL strictly excluded!
    fallback_hits = gate.retrieve(
        "What is the primary deployment region of Project Helios?",
        top_k=5,
        model_confidence=0.30,
    )
    assert len(fallback_hits) == 1
    assert fallback_hits[0].record.memory_id == new_rec.memory_id
    assert fallback_hits[0].is_fallback is True
    assert fallback_hits[0].gated_score <= fallback_hits[0].raw_score
    assert all(h.record.memory_id != old_rec.memory_id for h in fallback_hits)
    db.close()


def test_multi_round_rule_override_and_prompt_slimming() -> None:
    cfg = AppConfig()
    cfg.memory_store.sqlite_path = ":memory:"
    cfg.memory_store.qdrant_mode = "memory"
    cfg.memory_store.embedding_dim = 128

    agent = WakeSleepMemoryAgent(config=cfg)
    adapter = MABAdapter("third_party/MemoryAgentBench")
    tmpl = adapter.get_prompt_template("factconsolidation_sh_6k", "query", "rag")
    question = "What is the default timeout for Gateway Alpha?"

    # Round 1 (Wake): ingest active rule v1
    agent.memorize("3. The default timeout for Gateway Alpha is 30 seconds.", chunk_idx=0)
    resp_r1 = agent.query(question, tmpl)
    assert "30 seconds" in resp_r1.output
    assert resp_r1.retrieved_count == 1
    tokens_with_active = resp_r1.input_len

    # Sleep Cycle 1: promote to consolidated + hot-swap LoRA
    active_recs = agent.db.list_memories(status=MemoryStatus.ACTIVE)
    agent.db.mark_consolidated([r.memory_id for r in active_recs], cycle=1)
    agent.hot_swap_lora(
        version="lora_cycle_1",
        learned_knowledge={r.entity_key: r.fact_value for r in active_recs},
    )

    # Round 2 (Post-Sleep Wake): consolidated memory is gated out -> 0 retrieved, fewer tokens!
    resp_r2 = agent.query(question, tmpl)
    assert "30 seconds" in resp_r2.output
    assert resp_r2.retrieved_count == 0
    assert resp_r2.active_lora_version == "lora_cycle_1"
    assert resp_r2.input_len < tokens_with_active

    # Round 3 (Online Conflict Override BEFORE next sleep): rule changes to 120 seconds
    agent.record_correction(
        entity_key="default timeout for gateway alpha",
        new_content="18. The default timeout for Gateway Alpha is 120 seconds.",
        fact_value="120 seconds",
    )
    resp_r3 = agent.query(question, tmpl)
    # Active episodic context MUST override stale lora_cycle_1 parametric weights!
    assert "120 seconds" in resp_r3.output
    assert resp_r3.retrieved_count == 1
    agent.db.close()


def test_wake_agent_mab_adapter_compatibility() -> None:
    cfg = AppConfig()
    cfg.memory_store.sqlite_path = ":memory:"
    cfg.memory_store.qdrant_mode = "memory"
    cfg.memory_store.embedding_dim = 128

    adapter = MABAdapter("third_party/MemoryAgentBench")
    samples = adapter.load_samples(
        dataset="Conflict_Resolution",
        sub_dataset="factconsolidation_sh_6k",
        source="builtin_sample",
        max_queries_per_context=8,
    )
    agent = WakeSleepMemoryAgent(config=cfg)
    summary = adapter.evaluate_agent(agent, samples)

    assert summary.primary_metric_name == "substring_exact_match"
    assert summary.primary_metric_score == 100.0
    assert summary.num_queries == 8
    # Verify deprecated conflicts were tracked cleanly
    counts = agent.db.count_by_status()
    assert counts["active"] == 8
    assert counts["deprecated"] == 10  # 18 facts total - 8 latest active = 10 overridden
    agent.db.close()
