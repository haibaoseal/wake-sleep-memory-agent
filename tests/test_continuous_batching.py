"""Real, locally initialized Qwen2 decoder checks, with no network access."""

import pytest

from src.api.inference import InferenceScheduler
from src.config import APIConfig
from src.wake_engine.agent import HuggingFaceLoRABackend
from src.wake_engine.continuous import ContinuousDecoder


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
