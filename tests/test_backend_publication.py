"""Serving-route isolation and timing checks without downloading model weights."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from src.config import AppConfig
from src.eval_gate.promoter import ShadowPromoter
from src.eval_gate.regression_eval import RegressionEvaluator
from src.inference_timing import FirstGeneratedToken, stream_completion
from src.memory_store.schema import MemoryStatus
from src.sleep_worker.lora_consolidator import LoRATrainingResult
from src.wake_engine.agent import OpenAIVLLMBackend, WakeSleepMemoryAgent


@pytest.mark.parametrize("outcome", ["reject", "error", "stale", "accept"])
def test_remote_candidate_never_routes_live_queries_before_publication(outcome):
    cfg = AppConfig()
    cfg.memory_store.sqlite_path = ":memory:"
    remote = OpenAIVLLMBackend.__new__(OpenAIVLLMBackend)
    remote.base_model = remote.current_model_name = "served-base"
    remote.active_lora_version = "base"
    remote.temperature = 0.0
    agent = WakeSleepMemoryAgent(cfg, backend=remote)
    agent.memorize("1. The release manager is Alice.", chunk_idx=0)
    memories = agent.db.list_memories(status=MemoryStatus.ACTIVE)
    candidate = LoRATrainingResult(
        version="candidate", cycle=1, adapter_path="registered", backend_mode="peft",
        trained_memory_ids=[m.memory_id for m in memories], episodic_samples=1,
        anchor_samples=0, total_samples=1, replay_ratio=0, train_loss=0, elapsed_sec=0,
    )
    seen = []

    def completion(model, messages, stream, **kwargs):
        assert stream
        seen.append(model)
        text = "Unknown"
        if model == "candidate":
            assert agent.backend is remote
            assert remote.current_model_name == "served-base"
            live_answer = agent.query("Who?", "{question}")
            assert live_answer.active_lora_version == "base"
            assert live_answer.output == "Unknown"
            if outcome == "error":
                raise RuntimeError("candidate stream interrupted")
            if outcome == "stale" and len(agent.db.list_memories()) == 1:
                agent.record_correction(memories[0].entity_key, "The release manager is Bob.", "Bob")
            if outcome != "reject":
                text = "Alice"
        return nullcontext([SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])])

    remote.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=completion)))
    promoter = ShadowPromoter(regression_evaluator=RegressionEvaluator([("gsm8k", "Example?", "12")]))
    try:
        if outcome == "error":
            with pytest.raises(RuntimeError, match="interrupted"):
                promoter.evaluate_and_promote(agent, candidate, memories)
        else:
            result = promoter.evaluate_and_promote(agent, candidate, memories)
            assert result.promoted == (outcome == "accept")
        assert "candidate" in seen
        assert agent.backend.current_model_name == ("candidate" if outcome == "accept" else "served-base")
        counts = agent.db.count_by_status()
        assert counts["consolidated"] == int(outcome == "accept")
        assert counts["deprecated"] == int(outcome == "stale")
    finally:
        agent.db.close()


def test_ttft_excludes_prompt_events_and_trailing_generation(monkeypatch):
    clock = [10.0]
    monkeypatch.setattr("src.inference_timing.time.perf_counter", lambda: clock[0])
    local = FirstGeneratedToken(clock[0])
    local.put("prompt")
    clock[0] += 1
    local.put("token")
    clock[0] += 5
    local.put("token")
    assert local.elapsed_ms() == 1000

    def chunks():
        for delay, text in [(1, None), (2, "A"), (7, "B")]:
            clock[0] += delay
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kwargs: nullcontext(chunks())
    )))
    assert stream_completion(client, "served", "hello", 8, 0) == ("AB", 3000)


def test_vector_update_failure_preserves_active_memory(monkeypatch):
    cfg = AppConfig()
    cfg.memory_store.sqlite_path = ":memory:"
    agent = WakeSleepMemoryAgent(cfg)
    try:
        agent.memorize("1. The release manager is Alice.", chunk_idx=0)
        record = agent.db.list_memories()[0]
        transitions = agent.db.get_transition_logs()

        def fail_update(**kwargs):
            raise RuntimeError("index unavailable")

        with monkeypatch.context() as patch:
            patch.setattr(agent.db._qdrant, "set_payload", fail_update)
            with pytest.raises(RuntimeError, match="index unavailable"):
                agent.db.mark_consolidated([record.memory_id], cycle=1)
        assert agent.db.get_memory(record.memory_id).status == MemoryStatus.ACTIVE
        assert agent.db.get_transition_logs() == transitions
        assert agent.db.mark_consolidated([record.memory_id], cycle=1) == [record.memory_id]
    finally:
        agent.db.close()


def test_upsert_memory_qdrant_failure_rolls_back_sqlite_and_prior_payload(monkeypatch):
    cfg = AppConfig()
    cfg.memory_store.sqlite_path = ":memory:"
    agent = WakeSleepMemoryAgent(cfg)
    try:
        r1, _ = agent.db.upsert_memory(
            entity_key="release manager",
            content="1. The release manager is Alice.",
            fact_value="Alice",
        )
        transitions_before = agent.db.get_transition_logs()

        def fail_upsert(**kwargs):
            raise RuntimeError("qdrant upsert failed")

        with monkeypatch.context() as patch:
            patch.setattr(agent.db._qdrant, "upsert", fail_upsert)
            with pytest.raises(RuntimeError, match="qdrant upsert failed"):
                agent.db.upsert_memory(
                    entity_key="release manager",
                    content="2. The release manager is Bob.",
                    fact_value="Bob",
                )

        # SQLite rolled back: only r1 exists and remains ACTIVE
        assert agent.db.count_by_status() == {"active": 1, "consolidated": 0, "deprecated": 0}
        assert agent.db.get_memory(r1.memory_id).status == MemoryStatus.ACTIVE
        assert agent.db.get_transition_logs() == transitions_before
        # Qdrant payload also restored to ACTIVE so vector search still finds r1
        hits = agent.db.search("release manager", top_k=5, allowed_statuses=[MemoryStatus.ACTIVE])
        assert [rec.memory_id for rec, _ in hits] == [r1.memory_id]
    finally:
        agent.db.close()


def test_regression_evaluator_handles_real_llm_answer_formatting():
    assert RegressionEvaluator._matches_answer("gsm8k", "12", "Answer: 12 eggs.") is True
    assert RegressionEvaluator._matches_answer("gsm8k", "115", "Total pages = #### 115") is True
    assert RegressionEvaluator._matches_answer("gsm8k", "12", "Answer: 120") is False
    assert RegressionEvaluator._matches_answer("mmlu", "HTTPS", "Answer: HTTPS.") is True
    assert RegressionEvaluator._matches_answer("mmlu", "HTTPS", "HTTP") is False
    assert RegressionEvaluator._matches_answer("mmlu", "O negative", "The universal donor is O negative.") is True


def test_local_peft_candidate_is_isolated(tmp_path, monkeypatch):
    """Exercise real HF/PEFT mounting with a tiny, locally generated checkpoint."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    from src.wake_engine.agent import HuggingFaceLoRABackend

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    base_dir = tmp_path / "base"
    adapter_dir = tmp_path / "candidate"
    vocab = {"[UNK]": 0, "[EOS]": 1, "hello": 2, "world": 3}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")),
        unk_token="[UNK]", eos_token="[EOS]", pad_token="[EOS]",
    )
    tokenizer.save_pretrained(base_dir)
    model = GPT2LMHeadModel(GPT2Config(
        vocab_size=len(vocab), n_layer=1, n_head=1, n_embd=8, n_positions=128,
        eos_token_id=1, bos_token_id=1, pad_token_id=1,
    ))
    model.save_pretrained(base_dir)
    peft_model = get_peft_model(model, LoraConfig(
        r=2, lora_alpha=4, target_modules=["c_attn"], fan_in_fan_out=True,
        task_type="CAUSAL_LM",
    ))
    optimizer = torch.optim.SGD(peft_model.parameters(), lr=0.1)
    ids = torch.tensor([[2, 3, 2]])
    peft_model(input_ids=ids, labels=ids).loss.backward()
    optimizer.step()
    peft_model.save_pretrained(adapter_dir, save_embedding_layers=False)

    live = HuggingFaceLoRABackend(str(base_dir), load_in_4bit=False)
    before, _, _ = live.generate("hello", max_new_tokens=2)
    shadow = live.for_evaluation()
    shadow.hot_swap_lora("candidate", adapter_dir)
    _, _, latency = shadow.generate("hello", max_new_tokens=2)
    assert latency > 0
    assert shadow.model is not live.model
    assert shadow.active_lora_version == "candidate"
    assert live.active_lora_version == "base"
    assert live.generate("hello", max_new_tokens=2)[0] == before
    with pytest.raises(FileNotFoundError):
        live.hot_swap_lora("missing", tmp_path / "missing")
    assert live.active_lora_version == "base"

    cfg = AppConfig()
    cfg.memory_store.sqlite_path = ":memory:"
    cfg.eval_gate.min_internalization_gain = 1.0  # Strictly greater is impossible.
    agent = WakeSleepMemoryAgent(cfg, backend=live)
    try:
        agent.memorize("1. The release manager is Alice.", chunk_idx=0)
        memories = agent.db.list_memories(status=MemoryStatus.ACTIVE)
        candidate = LoRATrainingResult(
            version="candidate", cycle=1, adapter_path=str(adapter_dir), backend_mode="peft",
            trained_memory_ids=[m.memory_id for m in memories], episodic_samples=1,
            anchor_samples=0, total_samples=1, replay_ratio=0, train_loss=0, elapsed_sec=0,
        )
        promoter = ShadowPromoter(
            cfg.eval_gate, regression_evaluator=RegressionEvaluator([("gsm8k", "hello", "12")])
        )
        decision = promoter.evaluate_and_promote(agent, candidate, memories)
        assert decision.rolled_back and not decision.promoted
        assert agent.backend is live
        assert agent.backend.generate("hello", max_new_tokens=2)[0] == before
        assert agent.db.count_by_status()["active"] == 1
    finally:
        agent.db.close()
