"""Unit and GPU tests for Automatic Prefix Caching and fused Triton PagedAttention."""

from __future__ import annotations

import math

import pytest

from src.api.inference import InferenceScheduler
from src.config import APIConfig
from src.wake_engine.agent import HuggingFaceLoRABackend
from src.wake_engine.continuous import ContinuousDecoder
from src.wake_engine.paged_kv import BlockTable, PagePool
from src.wake_engine.triton_paged_attn import (
    paged_attention_decode,
    paged_attention_prefill,
    store_kv_to_pages,
    triton_available,
)


def _build_tiny_qwen(tmp_path, device: str = "cpu", dtype_str: str = "float32"):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not transformers.__version__.startswith("4.49."):
        pytest.skip("Continuous Qwen2 backend targets transformers 4.49.x")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    vocab = {"[EOS]": 0, "[UNK]": 1, "red": 2, "blue": 3, "green": 4, "yellow": 5, "sys": 6, "ctx": 7}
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
        torch.manual_seed(17)
        model = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=len(vocab),
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                tie_word_embeddings=True,
                eos_token_id=0,
                pad_token_id=0,
                bos_token_id=1,
            )
        )
        model.generation_config.repetition_penalty = 1.0
        model.save_pretrained(tmp_path)
    backend = HuggingFaceLoRABackend(str(tmp_path), load_in_4bit=False)
    target_dtype = getattr(torch, dtype_str)
    backend.model.to(device=device, dtype=target_dtype)
    return backend


def test_graph_shape_and_config_limits():
    from src.wake_engine.paged_graph import graph_key

    assert [graph_key(1, 1, p) for p in (31, 32, 63, 64, 129)] == [
        (1, 1, 31),
        (1, 1, 63),
        (1, 1, 63),
        (1, 1, 128),
        None,
    ]
    assert graph_key(9, 1, 2) is None and graph_key(2, 65, 1) is None
    with pytest.raises(ValueError, match="CUDA graphs require"):
        APIConfig(decode_cuda_graphs=True)
    with pytest.raises(ValueError, match="CUDA graphs require"):
        APIConfig(
            continuous_batching=True,
            batch_size=4,
            kv_page_size=16,
            prefix_caching=True,
            decode_cuda_graphs=True,
            paged_attention_backend="gather",
        )


@pytest.mark.skipif(not triton_available(), reason="Requires CUDA GPU and OpenAI Triton")
def test_graph_replay_refreshes_positions_pages_suffix_and_row_order(tmp_path):
    qwen = _build_tiny_qwen(tmp_path, device="cuda", dtype_str="bfloat16")
    qwen.model.generation_config.eos_token_id = []

    def execute(graph):
        pool = PagePool(4096, 16, prefix_caching=True)
        decoder = ContinuousDecoder(qwen, pool, 256, "triton", decode_cuda_graphs=graph)
        results = []
        for n in (32, 32, 496, 496, 1008, 1008, 32):
            prefix = [6, 7] * (n // 2)
            for tokens in ((2, 3), (4, 5), (3, 2)):
                arrivals = [(prefix + [tokens[0]], 4), (prefix + [tokens[1], 4, 3], 2)]
                for _ in range(30):
                    done = decoder.step(arrivals)
                    arrivals = []
                    for i in sorted(done):
                        results.append((i, decoder.completed_ids[i], done[i][1]))
                    if not decoder.rows:
                        break
                assert not decoder.rows and pool.used == 0
            pool.clear_cache()
        if graph:
            assert decoder.graph_replays > decoder.graph_captures > 0
            assert len(pool.graphs.entries) <= 32
        decoder.close()
        assert pool.graphs.owner is None and not pool.graphs.entries
        return results

    assert execute(False) == execute(True)


@pytest.mark.skipif(not triton_available(), reason="Requires CUDA GPU and OpenAI Triton")
@pytest.mark.parametrize("penalty", [1.0, 1.1])
def test_packed_joint_feedback_and_purge(tmp_path, penalty):
    qwen = _build_tiny_qwen(tmp_path, device="cuda", dtype_str="bfloat16")
    qwen.model.generation_config.eos_token_id = []
    qwen.model.generation_config.repetition_penalty = penalty
    pool = PagePool(4096, 16, prefix_caching=True)
    d = ContinuousDecoder(qwen, pool, 256, "triton", True, "adaptive", batch_size=3)
    p = [6, 7] * 69
    assert not d.step([(p + [2], 7), (p + [3], 7)])
    assert d.waiting_prefixes == 1
    assert not d.step([([5] * 33, 4)])
    assert d.joint_forwards == 1
    assert d.rows[0].output == [2, 2] and d.rows[1].output == [3] and d.rows[2].output == [5]
    assert d.step([])[2][0] == "yellow yellow yellow yellow"
    assert d.extra_steps == 2
    assert pool.prefix_hits >= 1
    finished = []
    while d.rows:
        finished.extend(v[0] for v in d.step([]).values())
    assert finished == [" ".join(["red"] * 7), " ".join(["blue"] * 7)]
    assert pool.used == 0 and pool.packed_model is not None
    # Stop inside a window. Its unused slots must never become prefix hits.
    assert not d.step([([3] * 15, 5)])
    d.eos = {3}
    assert d.step([])[0][0] == "blue"
    assert d.discarded == 1 and pool.used == 0
    d.close()
    assert pool.packed_model is None and pool.storage is None


@pytest.mark.skipif(not triton_available(), reason="Requires CUDA GPU and OpenAI Triton")
def test_verified_correction_reuses_no_rejected_pages(tmp_path):
    from src.wake_engine.draft import DraftIndex

    qwen = _build_tiny_qwen(tmp_path, device="cuda", dtype_str="bfloat16")
    qwen.model.generation_config.eos_token_id = []
    qwen.model.generation_config.repetition_penalty = 1.0
    pool = PagePool(256, 16, prefix_caching=True)
    drafts = DraftIndex()
    d = ContinuousDecoder(qwen, pool, 128, "triton", True, "adaptive", batch_size=4, drafts=drafts)
    assert not d.step([([2] * 13, 10), ([3] * 13, 11)])
    for _ in range(2):
        assert not d.step([])
    drafts.observe([2, 2, 2, 3])  # deliberately wrong at the page boundary
    drafts.observe([3, 3, 3, 3])
    assert not d.step([])
    assert [r.output for r in d.rows] == [[2] * 4, [3] * 7]
    assert [r.table.length for r in d.rows] == [16, 19]
    assert pool.used == 3 and drafts.accepted == 3
    outputs = []
    while d.rows:
        d.step([])
        outputs.extend(d.completed_ids.values())
    assert sorted(outputs) == [(2,) * 10, (3,) * 11]
    assert pool.used == 0
    d.close()


def test_prefix_cache_config_requires_kv_page_size() -> None:
    with pytest.raises(ValueError, match="Prefix caching requires kv_page_size"):
        APIConfig(continuous_batching=True, batch_size=2, prefix_caching=True)


def test_prefix_cache_chained_hash_prevents_false_collision() -> None:
    pool = PagePool(budget=16, page_size=2, prefix_caching=True)
    # Prompt A and Prompt B share the second block [4, 5], but have different first blocks.
    prompt_a = [2, 3, 4, 5, 6]
    prompt_b = [7, 3, 4, 5, 6]

    ta = BlockTable()
    assert pool.match_prefix(ta, prompt_a) == 0
    pool.extend(ta, len(prompt_a))
    assert pool.commit_prefix_pages(ta, prompt_a) == 2
    pool.release(ta)
    assert pool.used == 0 and pool.cached_pages == 2

    tb = BlockTable()
    # First block differs, so chained hash must miss even though second block has identical tokens.
    assert pool.match_prefix(tb, prompt_b) == 0
    pool.extend(tb, len(prompt_b))
    pool.commit_prefix_pages(tb, prompt_b)
    pool.release(tb)
    assert pool.cached_pages == 4


def test_prefix_cache_hit_refcount_and_lru_eviction() -> None:
    # Capacity = 4 pages of 2 tokens each.
    pool = PagePool(budget=8, page_size=2, prefix_caching=True)
    prompt_a = [2, 3, 4, 5, 6]  # 2 full prefix pages + 1 tail token
    prompt_a2 = [2, 3, 4, 5, 7]  # shares both full prefix pages with prompt_a
    prompt_b = [7, 6, 5, 4, 3]  # 2 distinct full prefix pages + 1 tail token

    t1 = BlockTable()
    assert pool.match_prefix(t1, prompt_a) == 0
    pool.extend(t1, len(prompt_a))  # uses 3 pages
    assert pool.commit_prefix_pages(t1, prompt_a) == 2
    pool.release(t1)
    assert pool.used == 0 and pool.cached_pages == 2

    # Concurrent readers share the same 2 cached prefix pages via ref-counting.
    t2, t3 = BlockTable(), BlockTable()
    assert pool.match_prefix(t2, prompt_a2) == 4
    assert pool.match_prefix(t3, prompt_a) == 4
    assert t2.pages == t3.pages
    assert all(pool.ref_counts[p] == 2 for p in t2.pages)
    assert pool.used == 2 and pool.cached_pages == 0
    pool.extend(t2, 1)  # private tail page
    pool.extend(t3, 1)  # private tail page
    assert pool.used == 4

    pool.release(t2)
    # Shared prefix pages stay pinned while t3 is active.
    assert pool.used == 3 and pool.cached_pages == 0
    pool.release(t3)
    assert pool.used == 0 and pool.cached_pages == 2

    # Allocating prompt_b needs 3 pages; 2 free + 1 LRU eviction from cached pages.
    t4 = BlockTable()
    assert pool.match_prefix(t4, prompt_b) == 0
    pool.extend(t4, len(prompt_b))
    assert pool.prefix_evictions == 1
    assert pool.cached_pages == 1
    pool.release(t4)
    assert pool.used == 0


def test_prefix_cache_always_leaves_at_least_one_uncached_token() -> None:
    pool = PagePool(budget=16, page_size=2, prefix_caching=True)
    exact_prompt = [2, 3, 4, 5]  # Exact multiple of page_size (4 tokens = 2 pages)
    t1 = BlockTable()
    pool.extend(t1, len(exact_prompt))
    pool.commit_prefix_pages(t1, exact_prompt)
    pool.release(t1)

    t2 = BlockTable()
    # Must match at most 2 tokens (1 page), leaving 2 tokens uncached to produce logits.
    matched = pool.match_prefix(t2, exact_prompt)
    assert matched == 2
    pool.release(t2)


def test_prefix_cache_end_to_end_qwen2_cpu_matches_uncached_and_skips_prefill(tmp_path, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    qwen = _build_tiny_qwen(tmp_path, device="cpu", dtype_str="float32")
    sys_prefix = "sys ctx sys ctx sys ctx sys ctx"

    cfg_base = APIConfig(
        continuous_batching=True,
        batch_size=2,
        batch_wait_ms=0,
        batch_token_budget=64,
        kv_page_size=2,
        prefill_chunk_tokens=16,
        paged_attention_backend="gather",
        prefix_caching=False,
        system_prompt=sys_prefix,
    )
    cfg_apc = cfg_base.model_copy(update={"prefix_caching": True})

    sched_base = InferenceScheduler(qwen, cfg_base)
    sched_apc = InferenceScheduler(qwen, cfg_apc)

    # Wave 1 warms the prefix cache; Wave 2 reuses cached system-prompt KV pages across waves.
    queries = [("red blue", 3), ("green yellow", 3), ("blue green", 3), ("yellow red", 3)]
    base_outs = [sched_base.wait(sched_base.submit(qwen, q, lim)) for q, lim in queries]
    apc_outs = [sched_apc.wait(sched_apc.submit(qwen, q, lim)) for q, lim in queries]

    for b_out, a_out in zip(base_outs, apc_outs, strict=True):
        assert a_out[0] == b_out[0]
        assert a_out[1] == pytest.approx(b_out[1], abs=1e-3)

    metrics = dict(
        line.split() for line in sched_apc.metrics().splitlines() if line.startswith("ws_inference_")
    )
    base_metrics = dict(
        line.split() for line in sched_base.metrics().splitlines() if line.startswith("ws_inference_")
    )
    assert int(metrics["ws_inference_kv_pages_used"]) == 0
    assert int(metrics["ws_inference_kv_pages_cached"]) > 0
    assert int(metrics["ws_inference_prefix_hits_total"]) >= 3
    assert int(metrics["ws_inference_prefix_cached_tokens_total"]) > 0
    assert int(metrics["ws_inference_prefill_tokens_total"]) < int(
        base_metrics["ws_inference_prefill_tokens_total"]
    )


def _ref_attention(q, k_seq, v_seq, prior: int, scale: float):
    import torch

    h_q, q_len, _ = q.shape
    h_kv, total_len, _ = k_seq.shape
    gqa = h_q // h_kv
    k = k_seq.repeat_interleave(gqa, dim=0).float()
    v = v_seq.repeat_interleave(gqa, dim=0).float()
    scores = torch.matmul(q.float(), k.transpose(-1, -2)) * scale
    q_pos = torch.arange(prior, prior + q_len, device=q.device)[:, None]
    kv_pos = torch.arange(total_len, device=q.device)[None, :]
    scores = scores.masked_fill(~(kv_pos <= q_pos)[None, :, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v).transpose(0, 1)


@pytest.mark.skipif(not triton_available(), reason="Requires CUDA GPU and OpenAI Triton")
@pytest.mark.parametrize(
    "h_q,h_kv,head_dim,page_size,dtype_name",
    [
        (14, 2, 64, 16, "bfloat16"),
        (12, 2, 128, 16, "bfloat16"),
        (12, 2, 128, 16, "float32"),
        (4, 2, 32, 2, "float32"),
    ],
)
def test_triton_paged_decode_and_prefill_match_reference(
    h_q: int, h_kv: int, head_dim: int, page_size: int, dtype_name: str
) -> None:
    import torch

    torch.manual_seed(42)
    dtype = getattr(torch, dtype_name)
    batch = 4
    priors = [0, page_size, page_size * 3, page_size * 8]
    chunks = [1, 3, page_size + 2, page_size * 2 + 5]
    max_q = max(chunks)
    max_pages = max((p + c + page_size - 1) // page_size for p, c in zip(priors, chunks, strict=True))
    total_pages = sum((p + c + page_size - 1) // page_size for p, c in zip(priors, chunks, strict=True)) + 8

    k_cache = torch.zeros((total_pages, h_kv, page_size, head_dim), device="cuda", dtype=dtype)
    v_cache = torch.zeros_like(k_cache)
    perm = torch.randperm(total_pages).tolist()
    bt = torch.zeros((batch, max_pages), device="cuda", dtype=torch.int32)
    slots = torch.full((batch, max_q), -1, device="cuda", dtype=torch.int32)

    q_in = torch.randn((batch, h_q, max_q, head_dim), device="cuda", dtype=dtype)
    k_in = torch.randn((batch, h_kv, max_q, head_dim), device="cuda", dtype=dtype)
    v_in = torch.randn((batch, h_kv, max_q, head_dim), device="cuda", dtype=dtype)

    full_k, full_v = [], []
    cursor = 0
    for b, (pr, ch) in enumerate(zip(priors, chunks, strict=True)):
        tot = pr + ch
        npages = (tot + page_size - 1) // page_size
        pages = perm[cursor : cursor + npages]
        cursor += npages
        bt[b, :npages] = torch.tensor(pages, device="cuda", dtype=torch.int32)
        pk = torch.randn((h_kv, pr, head_dim), device="cuda", dtype=dtype)
        pv = torch.randn((h_kv, pr, head_dim), device="cuda", dtype=dtype)
        for pos in range(pr):
            k_cache[pages[pos // page_size], :, pos % page_size, :] = pk[:, pos, :]
            v_cache[pages[pos // page_size], :, pos % page_size, :] = pv[:, pos, :]
        pad_left = max_q - ch
        for j in range(ch):
            pos = pr + j
            slots[b, pad_left + j] = pages[pos // page_size] * page_size + (pos % page_size)
        full_k.append(torch.cat([pk, k_in[b, :, pad_left:, :]], dim=1))
        full_v.append(torch.cat([pv, v_in[b, :, pad_left:, :]], dim=1))

    store_kv_to_pages(k_in, v_in, k_cache, v_cache, slots, page_size)
    scale = 1.0 / math.sqrt(head_dim)

    out_prefill = paged_attention_prefill(
        q_in,
        k_cache,
        v_cache,
        bt,
        torch.tensor(priors, device="cuda", dtype=torch.int32),
        torch.tensor(chunks, device="cuda", dtype=torch.int32),
        scale,
        page_size,
    )
    tol = 3e-2 if dtype == torch.bfloat16 else 1e-4
    for b, (pr, ch) in enumerate(zip(priors, chunks, strict=True)):
        pad_left = max_q - ch
        ref = _ref_attention(q_in[b, :, pad_left:, :], full_k[b], full_v[b], pr, scale)
        assert (out_prefill[b, pad_left:].float() - ref).abs().max().item() < tol
        assert (out_prefill[b, :pad_left] == 0).all()

    q_dec = torch.randn((batch, h_q, 1, head_dim), device="cuda", dtype=dtype)
    seq_lens = torch.tensor(
        [p + c for p, c in zip(priors, chunks, strict=True)], device="cuda", dtype=torch.int32
    )
    for splits in (None, 1, 4):
        out_dec = paged_attention_decode(
            q_dec, k_cache, v_cache, bt, seq_lens, scale, page_size, num_splits=splits
        )
        for b, (pr, ch) in enumerate(zip(priors, chunks, strict=True)):
            ref = _ref_attention(q_dec[b], full_k[b], full_v[b], pr + ch - 1, scale)
            assert (out_dec[b].float() - ref).abs().max().item() < tol


@pytest.mark.skipif(not triton_available(), reason="Requires CUDA GPU and OpenAI Triton")
def test_triton_qwen2_end_to_end_chunked_and_prefix_cache_on_cuda(tmp_path) -> None:
    qwen = _build_tiny_qwen(tmp_path, device="cuda", dtype_str="float32")
    pool = PagePool(budget=64, page_size=4, prefix_caching=True)
    decoder = ContinuousDecoder(qwen, pool, prefill_budget=8, paged_attention_backend="triton")

    prompts = [
        ("sys ctx sys ctx sys ctx sys ctx red blue", 4),
        ("sys ctx sys ctx sys ctx sys ctx green yellow blue", 4),
    ]
    expected = [qwen.generate(text, limit) for text, limit in prompts]

    # Run first prompt to populate prefix cache, then second prompt to hit it via Triton kernels.
    for idx, (text, limit) in enumerate(prompts):
        tokens = qwen.tokenizer.encode(text)
        arrivals = [(tokens, limit)]
        result = None
        for _ in range(20):
            done = decoder.step(arrivals)
            arrivals = []
            if done:
                result = done[0]
                break
        assert result is not None
        assert result[0] == expected[idx][0]
        assert result[1] == pytest.approx(expected[idx][1], abs=1e-3)

    assert decoder.triton_prefill_calls > 0
    assert decoder.triton_decode_calls > 0
    assert pool.prefix_hits == 1
    assert pool.prefix_cached_tokens == 8
    assert pool.used == 0
    decoder.close(drop_pool=True)
    assert pool.storage is None
