"""Tests for self-distillation anchor loading, selective per-memory consolidation, and KL batching."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import AppConfig
from src.eval_gate.mab_adapter import MABAdapter
from src.eval_gate.promoter import ShadowPromoter
from src.eval_gate.regression_eval import RegressionEvaluator
from src.memory_store.schema import MemoryStatus
from src.sleep_worker.data_synthesizer import DataSynthesizer, SFTExample
from src.sleep_worker.lora_consolidator import LoRAConsolidator, build_response_only_sft_record
from src.sleep_worker.replay_mixer import ReplayMixer, load_anchor_pool_jsonl
from src.wake_engine.agent import MockLoRABackend, WakeSleepMemoryAgent


def test_self_distill_anchor_jsonl_loads_and_mixes(tmp_path: Path) -> None:
    anchor_file = tmp_path / "anchors.jsonl"
    rows = [
        {"instruction": "Solve: 2+2", "output": "2+2=4.\n#### 4"},
        {"instruction": "Capital of France?\nA. Berlin\nB. Paris\nAnswer:", "output": "B"},
    ]
    anchor_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    pairs = load_anchor_pool_jsonl(anchor_file)
    assert len(pairs) == 2

    mixer = ReplayMixer.from_jsonl(anchor_file, replay_ratio=2.0, seed=42)
    ep = [
        SFTExample(
            instruction="Who leads Orion Lab?",
            output="Sofia Alvarez",
            source_memory_id="m1",
            entity_key="head of orion lab",
            is_anchor=False,
        )
    ]
    mixed = mixer.mix(ep, cycle=1)
    assert mixed.episodic_count == 1
    assert mixed.anchor_count == 2
    assert sum(1 for e in mixed.examples if e.is_anchor) == 2
    assert sum(1 for e in mixed.examples if not e.is_anchor) == 1


def test_selective_consolidation_keeps_unmemorized_memories_active(tmp_path: Path) -> None:
    """Only memories verified at >= min_per_memory_consolidation_acc become CONSOLIDATED."""
    cfg = AppConfig()
    cfg.memory_store.sqlite_path = ":memory:"
    cfg.memory_store.qdrant_mode = "memory"
    cfg.sleep_worker.lora.output_dir = str(tmp_path / "adapters")
    cfg.eval_gate.gate_mode = "legacy"
    cfg.eval_gate.selective_consolidation = True
    cfg.eval_gate.min_per_memory_consolidation_acc = 1.0
    cfg.gating.min_retrieval_score = 0.25

    agent = WakeSleepMemoryAgent(config=cfg, backend=MockLoRABackend())
    try:
        agent.memorize(
            "1. The head of Orion Research Lab is Sofia Alvarez.\n"
            "2. The default timeout for Gateway Alpha is 120 seconds.",
            chunk_idx=0,
        )
        mems = agent.db.list_memories(status=MemoryStatus.ACTIVE)
        assert len(mems) == 2
        orion_mem = next(m for m in mems if "orion" in m.entity_key)
        gw_mem = next(m for m in mems if "gateway" in m.entity_key)

        synth = DataSynthesizer(views_per_memory=3)
        mixed = ReplayMixer(replay_ratio=3.0, seed=42).mix(synth.synthesize_batch(mems), cycle=1)
        cand = LoRAConsolidator(cfg.sleep_worker.lora, cfg.model).consolidate(
            mems, mixed, cycle=1, mode="mock"
        )
        # Simulate LoRA learning ONLY Orion Lab and failing to memorize Gateway Alpha
        cand.learned_knowledge = {orion_mem.entity_key: "Sofia Alvarez"}

        promoter = ShadowPromoter(
            cfg.eval_gate,
            MABAdapter(cfg.project.third_party_mab_dir),
            RegressionEvaluator(),
        )
        dec = promoter.evaluate_and_promote(agent, cand, mems)
        assert dec.promoted is True
        assert orion_mem.memory_id in dec.promoted_memory_ids
        assert gw_mem.memory_id in dec.unconsolidated_memory_ids

        # Verified Orion fact is CONSOLIDATED; unverified Gateway fact STAYS ACTIVE for retrieval!
        assert agent.db.get_memory(orion_mem.memory_id).status == MemoryStatus.CONSOLIDATED  # type: ignore[union-attr]
        assert agent.db.get_memory(gw_mem.memory_id).status == MemoryStatus.ACTIVE  # type: ignore[union-attr]

        # Online query still answers BOTH accurately (no 94% -> 34% drop!)
        tmpl = MABAdapter(cfg.project.third_party_mab_dir).get_prompt_template(
            "factconsolidation_sh_6k", "query", "rag"
        )
        r_orion = agent.query("Who is the head of Orion Research Lab?", tmpl)
        r_gw = agent.query("What is the default timeout for Gateway Alpha?", tmpl)
        assert "sofia alvarez" in r_orion.output.lower()
        assert "120 seconds" in r_gw.output.lower()
        assert r_orion.retrieved_count == 0  # slimmed!
        assert r_gw.retrieved_count >= 1  # still retrieved!
    finally:
        agent.db.close()


def test_build_response_only_sft_record_preserves_is_anchor_flag() -> None:
    class _DummyTok:
        chat_template = None
        eos_token_id = 2

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return [10 + i for i in range(max(1, len(text.split())))]

    ep = SFTExample(instruction="Q", output="A", source_memory_id="m1", entity_key="k", is_anchor=False)
    anc = SFTExample(instruction="Q", output="A", source_memory_id="a1", entity_key="general_anchor", is_anchor=True)
    rec_ep = build_response_only_sft_record(_DummyTok(), ep)
    rec_anc = build_response_only_sft_record(_DummyTok(), anc)
    assert rec_ep["is_anchor"] is False
    assert rec_anc["is_anchor"] is True


def test_top1_consolidated_suppression_without_score_cutoff(tmp_path: Path) -> None:
    """Top-1 consolidated match slims prompt to 0 tokens even with default min_retrieval_score=0.0."""
    cfg = AppConfig()
    cfg.memory_store.sqlite_path = ":memory:"
    cfg.memory_store.qdrant_mode = "memory"
    cfg.gating.min_retrieval_score = 0.0
    agent = WakeSleepMemoryAgent(config=cfg, backend=MockLoRABackend())
    try:
        agent.memorize(
            "1. The deployment region of Orion Lab is us-east-1.\n"
            "2. The deployment region of Helios Grid is eu-central-1.",
            chunk_idx=0,
        )
        mems = agent.db.list_memories(status=MemoryStatus.ACTIVE)
        orion = next(m for m in mems if "orion" in m.entity_key)
        agent.db.mark_consolidated([orion.memory_id], cycle=1)

        # Querying consolidated Orion Lab should NOT inject unrelated active Helios Grid
        hits_orion = agent.gate.retrieve("What is the deployment region of Orion Lab?", top_k=3)
        assert hits_orion == []

        # Querying active Helios Grid MUST still return Helios Grid
        hits_helios = agent.gate.retrieve("What is the deployment region of Helios Grid?", top_k=3)
        assert len(hits_helios) >= 1
        assert "helios" in hits_helios[0].record.entity_key

        # Online correction of Orion Lab deprecates consolidated v1 and makes v2 retrievable immediately
        agent.memorize("3. The deployment region of Orion Lab is ap-southeast-1.", chunk_idx=1)
        hits_orion_v2 = agent.gate.retrieve("What is the deployment region of Orion Lab?", top_k=3)
        assert len(hits_orion_v2) >= 1
        assert "ap-southeast-1" in hits_orion_v2[0].record.content
    finally:
        agent.db.close()


def test_fractional_replay_ratio_version_has_no_dot(tmp_path: Path) -> None:
    """PEFT nn.ModuleDict forbids '.' in adapter names; fractional ratios must sanitize cleanly."""
    cfg = AppConfig()
    cfg.sleep_worker.lora.output_dir = str(tmp_path / "adapters")
    ep = [
        SFTExample(
            instruction="Q", output="A", source_memory_id="m1", entity_key="k", is_anchor=False
        )
    ]
    mixed = ReplayMixer(replay_ratio=0.5, seed=42).mix(ep, cycle=1)
    res = LoRAConsolidator(cfg.sleep_worker.lora, cfg.model).consolidate(
        [], mixed, cycle=1, mode="mock"
    )
    assert "." not in res.version
    assert res.version == "lora_cycle_1_r0p5"


def test_merge_adapter_for_inference_guard_and_state() -> None:
    """merge_adapter_for_inference() fuses BF16 unshared PEFT models and safely skips 4-bit/shared."""
    from threading import RLock

    from src.wake_engine.agent import HuggingFaceLoRABackend

    class _FakeMergedModel:
        pass

    class _FakePeftModel:
        active_adapter = "lora_v1"
        peft_config = {"lora_v1": object()}

        def merge_and_unload(self) -> _FakeMergedModel:
            return _FakeMergedModel()

    backend = HuggingFaceLoRABackend.__new__(HuggingFaceLoRABackend)
    backend.base_model_name_or_path = "fake/base"
    backend.load_in_4bit = False
    backend.active_lora_version = "lora_v1"
    backend.active_adapter_path = "/tmp/lora_v1"
    backend._model_lock = RLock()
    backend._shared_holder = None
    backend._owned_adapter_name = None
    backend.model = _FakePeftModel()
    backend._peft_loaded = True
    backend._merged = False

    assert backend.merge_adapter_for_inference() is True
    assert isinstance(backend.model, _FakeMergedModel)
    info = backend.get_loaded_adapter_info()
    assert info["peft_merged"] is True
    assert info["peft_loaded"] is False
    assert info["active_lora_version"] == "lora_v1"

    # Shared 4-bit backend must refuse in-place merge
    backend_4bit = HuggingFaceLoRABackend.__new__(HuggingFaceLoRABackend)
    backend_4bit.base_model_name_or_path = "fake/base"
    backend_4bit.load_in_4bit = True
    backend_4bit.active_lora_version = "lora_v1"
    backend_4bit.active_adapter_path = "/tmp/lora_v1"
    backend_4bit._model_lock = RLock()
    backend_4bit._shared_holder = [_FakePeftModel(), True]
    backend_4bit._owned_adapter_name = "lora_v1"
    backend_4bit.model = backend_4bit._shared_holder[0]
    backend_4bit._peft_loaded = True
    backend_4bit._merged = False
    assert backend_4bit.merge_adapter_for_inference() is False
