"""Real, locally initialized Qwen2 decoder checks, with no network access."""

import pytest

from src.api.inference import InferenceScheduler
from src.config import APIConfig
from src.wake_engine.agent import HuggingFaceLoRABackend
from src.wake_engine.continuous import ContinuousDecoder
from src.wake_engine.paged_kv import BlockTable, PagedStep, PagePool


@pytest.fixture
def qwen(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not transformers.__version__.startswith("4.49."):
        pytest.skip("Continuous Qwen2 backend targets transformers 4.49.x")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    vocab = {"[EOS]": 0, "[UNK]": 1, "red": 2, "blue": 3, "green": 4, "yellow": 5}
    tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="[UNK]",
        eos_token="[EOS]",
        pad_token="[EOS]",
        model_input_names=["input_ids", "attention_mask"],
    )
    tokenizer.save_pretrained(tmp_path)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        model = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=len(vocab),
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                tie_word_embeddings=True,
                eos_token_id=0,
                pad_token_id=0,
                bos_token_id=1,
            )
        )
        model.generation_config.repetition_penalty = 1.1
        model.save_pretrained(tmp_path)
    return HuggingFaceLoRABackend(str(tmp_path), load_in_4bit=False)


def test_kv_compaction_and_late_prefill_match_independent_generation(qwen):
    decoder = ContinuousDecoder(qwen)
    assert decoder.supported(qwen)
    # The longest prompt exits early. Grow the padded width again on refill.
    specs = [("red red green", 2), ("blue", 6), ("green yellow red blue green", 2)]
    expected = [qwen.generate(text, limit) for text, limit in specs]
    requests = [(qwen.tokenizer.encode(text), limit) for text, limit in specs]
    assert not decoder.step(requests[:2])
    first = decoder.step([])
    assert list(first) == [0]
    assert decoder.cache.get_seq_length() == 2
    assert not decoder.step(requests[2:])
    assert decoder.cache.get_seq_length() == 5
    third = decoder.step([])
    assert list(third) == [1]
    assert not decoder.step([])
    last = decoder.step([])
    assert not decoder.rows and decoder.cache is None
    for actual, reference in zip([first[0], last[0], third[1]], expected, strict=True):
        assert actual[0] == reference[0]
        assert actual[1] == pytest.approx(reference[1], abs=0.001)
        assert actual[2] > 0


def test_eos_releases_slot_before_longer_row_finishes(qwen):
    # A tied embedding makes each prompt repeat its final token. Choose one
    # of those tokens as an extra EOS to exercise a multi-EOS checkpoint.
    qwen.model.generation_config.eos_token_id = [0, 2]
    scheduler = InferenceScheduler(
        qwen,
        APIConfig(
            continuous_batching=True,
            batch_size=2,
            batch_wait_ms=0,
            batch_token_budget=16,
        ),
    )
    with scheduler._condition:
        requests = [scheduler.submit(qwen, text, 4) for text in ("red", "blue", "green")]
    answers = [scheduler.wait(item) for item in requests]
    assert answers[0][0] == ""
    assert answers[1][0] == "blue blue blue blue"
    assert answers[2][0] == "green green green green"
    assert "ws_inference_refilled_sequences_total 1\n" in scheduler.metrics()
    assert "ws_inference_decode_iterations_total 5\n" in scheduler.metrics()


@pytest.mark.parametrize("enabled,eligible", [(True, True), (False, True), (True, False)])
def test_paged_mixed_limits_and_static_fallback(qwen, enabled, eligible):
    qwen.model.generation_config.eos_token_id = []
    if not eligible:
        qwen.temperature = 0.1
        qwen.generate_online = lambda prompts, limit: [("fallback", 0.9, float(limit)) for _ in prompts]
    scheduler = InferenceScheduler(
        qwen,
        APIConfig(
            continuous_batching=True,
            kv_page_size=2,
            batch_size=3,
            batch_wait_ms=0,
            batch_token_budget=12,
            mixed_output_limits=enabled,
        ),
    )
    with scheduler._condition:
        a, b, c = [scheduler.submit_tokens(qwen, [token], limit) for token, limit in ((2, 1), (3, 5), (4, 4))]
    for item in (a, b, c):
        scheduler.wait(item)
    if eligible:
        assert [a.output_ids, b.output_ids, c.output_ids] == [(2,), (3,) * 5, (4,) * 4]
    else:
        assert [item.result.result()[-1] for item in (a, b, c)] == [1.0, 5.0, 4.0]
    # Rounded reservations cost 2+6+6. The third must wait for the first.
    assert [item.batch_size for item in (a, b, c)] == ([2, 2, 2] if eligible and enabled else [1, 1, 1])


def test_refill_respects_live_padded_budget(qwen):
    qwen.model.generation_config.eos_token_id = [0, 2]
    scheduler = InferenceScheduler(
        qwen,
        APIConfig(
            continuous_batching=True,
            batch_size=2,
            batch_wait_ms=0,
            batch_token_budget=10,
        ),
    )
    with scheduler._condition:
        # Two five-token reservations fit. A seven-token reservation must
        # wait for the surviving blue row even after red emits EOS.
        requests = [scheduler.submit(qwen, text, 4) for text in ("red", "blue", "green green green")]
    for item in requests:
        scheduler.wait(item)
    assert [item.batch_size for item in requests] == [2, 2, 1]
    assert "ws_inference_refilled_sequences_total 0\n" in scheduler.metrics()


def test_sampling_does_not_silently_switch_to_greedy(qwen):
    qwen.temperature = 0.7
    assert not ContinuousDecoder.supported(qwen)
    scheduler = InferenceScheduler(qwen, APIConfig(continuous_batching=True, batch_size=2))
    scheduler.wait(scheduler.submit(qwen, "blue", 2))
    assert "ws_inference_static_fallbacks_total 1\n" in scheduler.metrics()
    assert "ws_inference_decode_iterations_total 0\n" in scheduler.metrics()


def test_free_list_is_atomic_and_reuses_fragmented_blocks():
    pool = PagePool(8, 2)
    a, b = BlockTable(), BlockTable()
    pool.extend(a, 2)
    pool.extend(b, 1)
    pool.extend(a, 3)
    assert a.pages == [0, 2, 3] and b.pages == [1]
    with pytest.raises(MemoryError):
        pool.extend(b, 2)
    assert b.length == 1 and b.pages == [1]
    with pytest.raises(RuntimeError):
        PagePool(8, 2).extend(a, 1)
    pool.release(a)
    pool.extend(b, 4)
    assert b.pages == [1, 3, 2] and pool.reuses == 2
    pool.release(b)
    assert pool.used == 0 and len(set(pool.free)) == 4


def test_local_paging_profiles_and_dense_override(monkeypatch):
    from src.config import load_config

    monkeypatch.delenv("WS_KV_PAGE_SIZE", raising=False)
    monkeypatch.delenv("WS_PREFILL_CHUNK_TOKENS", raising=False)
    for name, chunk in [("local-qwen", 512), ("local-qwen15b", 1024)]:
        cfg = load_config(f"configs/{name}.yaml").api
        assert cfg.kv_page_size == 16 and cfg.prefill_chunk_tokens == chunk
    monkeypatch.setenv("WS_KV_PAGE_SIZE", "0")
    monkeypatch.setenv("WS_PREFILL_CHUNK_TOKENS", "0")
    assert not load_config("configs/local-qwen.yaml").api.kv_page_size


def test_page_config_rejects_impossible_budgets():
    with pytest.raises(ValueError):
        APIConfig(continuous_batching=True, batch_size=2, kv_page_size=8, batch_token_budget=17)
    with pytest.raises(ValueError):
        APIConfig(prefill_chunk_tokens=128)
    with pytest.raises(ValueError):
        APIConfig(kv_page_size=16)


def test_paged_logits_match_full_history_across_reused_pages(qwen):
    import torch

    pool = PagePool(32, 2)
    a, b, c = BlockTable(), BlockTable(), BlockTable()
    histories = {a: [], b: [], c: []}
    with torch.inference_mode():
        pool.allocate(qwen.model)
        for tables, chunks in [
            ([a, b], [[2, 3, 4], [5]]),
            ([a, b], [[4], [3, 5, 2]]),
            ([b, c], [[4, 2], [4, 3, 2]]),
            ([c, b], [[5], [3]]),
        ]:
            if c in tables and a.pages:
                pool.release(a)
            view = PagedStep(pool, tables, chunks, 0)
            result = qwen.model(
                input_ids=view.input_ids,
                attention_mask=view.mask,
                position_ids=view.position_ids,
                past_key_values=view,
                use_cache=True,
            )
            for i, (t, chunk) in enumerate(zip(tables, chunks, strict=True)):
                histories[t].extend(chunk)
                expected = qwen.model(input_ids=torch.tensor([histories[t]]), use_cache=False).logits
                torch.testing.assert_close(
                    result.logits[i, -len(chunk) :], expected[0, -len(chunk) :], atol=1e-5, rtol=1e-5
                )
    assert pool.reuses >= 2
    assert set(b.pages).isdisjoint(c.pages)


@pytest.mark.parametrize("budget", [0, 1, 4, 7])
def test_chunked_generation_matches_dense_and_frees_pages(qwen, budget):
    pool = PagePool(32, 2)
    decoder = ContinuousDecoder(qwen, pool, budget)
    prompts = [("blue", 2), ("green red blue yellow blue red green red blue green yellow blue", 4)]
    expected = [qwen.generate(text, limit) for text, limit in prompts]
    live = [0, 1]
    arrivals = [(qwen.tokenizer.encode(text), limit) for text, limit in prompts]
    for _ in range(20):
        done = decoder.step(arrivals)
        arrivals = []
        for index in sorted(done, reverse=True):
            orig = live.pop(index)
            assert done[index][0] == expected[orig][0]
            assert done[index][1] == pytest.approx(expected[orig][1], abs=0.001)
            if budget and orig == 0:
                assert decoder.rows[0].table.length < 12
        if not live:
            break
    assert not live and pool.used == 0
    assert decoder.prefill_tokens == 13
    if budget:
        assert decoder.max_prefill_width <= budget
        assert decoder.partial_chunks and decoder.interleaved
    decoder.close()
    assert pool.storage is None


def test_scheduler_admits_by_reserved_pages_and_reclaims_on_error(qwen):
    scheduler = InferenceScheduler(
        qwen,
        APIConfig(
            continuous_batching=True,
            batch_size=3,
            batch_wait_ms=0,
            batch_token_budget=12,
            kv_page_size=2,
            prefill_chunk_tokens=3,
        ),
    )
    with scheduler._condition:
        requests = [scheduler.submit(qwen, text, 2) for text in ("red", "blue blue blue blue blue", "yellow")]
    for item in requests:
        scheduler.wait(item)
    assert [item.batch_size for item in requests[:2]] == [2, 2]
    assert "ws_inference_kv_pages_used 0\n" in scheduler.metrics()
    pool = PagePool(4, 2)
    decoder = ContinuousDecoder(qwen, pool)
    try:
        with pytest.raises(MemoryError):
            decoder.step([([2, 3], 3), ([4, 5, 3], 3)])
    finally:
        decoder.close()
    assert pool.used == 0 and pool.storage is None
