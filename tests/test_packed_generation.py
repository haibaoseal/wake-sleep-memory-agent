"""CPU packet checks and GPU differential checks. No checkpoint download."""

from types import SimpleNamespace

import pytest

from src.config import APIConfig
from src.wake_engine.draft import DraftIndex
from src.wake_engine.packed_generation import plan
from src.wake_engine.packed_ops import greedy, kernels
from src.wake_engine.paged_kv import BlockTable, PagePool
from src.wake_engine.triton_paged_attn import triton_available


def test_ragged_positions_and_ownership():
    pool = PagePool(256, 16)
    a, b = SimpleNamespace(table=BlockTable()), SimpleNamespace(table=BlockTable())
    pool.extend(a.table, 15)
    pool.extend(b.table, 6)
    shape, packet = plan(pool, [a, b], [[5], [7] * 18], False)
    assert shape.size == 32 and shape.rows == 8
    assert packet[32:51] == [15, *range(6, 24)]
    assert packet[64:83] == [15, *range(22, 32), *range(32, 40)]
    assert packet[83:96] == [-1] * 13
    assert packet[96 + 128 : 96 + 130] == [1, 2]
    tiles = packet[-shape.tiles * 4 :]
    assert tiles[:12] == [0, 0, 15, 1, 1, 1, 6, 16, 1, 17, 22, 2]
    assert all(i == -1 for i in tiles[12:])
    pool.release(a.table)
    pool.release(b.table)
    assert pool.used == 0


def test_packed_requires_explicit_supported_budget():
    with pytest.raises(ValueError, match="Packed generation"):
        APIConfig(generation_path="adaptive")
    kw = dict(
        generation_path="joint",
        continuous_batching=True,
        kv_page_size=16,
        prefix_caching=True,
        decode_cuda_graphs=True,
        paged_attention_backend="triton",
    )
    with pytest.raises(ValueError, match="Packed generation"):
        APIConfig(**kw, batch_size=9, prefill_chunk_tokens=1024)
    with pytest.raises(ValueError, match="Packed generation"):
        APIConfig(**kw, batch_size=8, prefill_chunk_tokens=4)
    assert APIConfig(**kw, batch_size=8, prefill_chunk_tokens=256).mixed_output_limits


cuda = pytest.mark.skipif(not triton_available(), reason="requires CUDA and Triton")


@cuda
@pytest.mark.parametrize("vocab", [1307, 151936])
def test_greedy_ties_masked_tiles_and_confidence(vocab):
    import torch

    rng = torch.Generator(device="cuda").manual_seed(73)
    logits = torch.randn((8, vocab), device="cuda", generator=rng).bfloat16()
    logits[0, 8] = logits[0, -1] = 120
    logits[1, :1024] = -float("inf")
    logits[2].fill_(-42.0)
    chosen = greedy(logits)
    top = logits.float().argmax(dim=1, keepdim=True)
    expected = logits.float().log_softmax(dim=1).gather(1, top)
    assert torch.equal(chosen[:, :1].long(), top)
    torch.testing.assert_close(chosen[:, 1:], expected, rtol=3e-6, atol=3e-5)


@cuda
def test_mixed_packed_attention_matches_individual_fp32_causal_rows():
    import torch

    rng = torch.Generator(device="cuda").manual_seed(48)

    def rand(*shape):
        return torch.randn(shape, generator=rng, device="cuda", dtype=torch.bfloat16)

    pool = PagePool(4096, 16)
    rows = [SimpleNamespace(table=BlockTable()) for _ in range(5)]
    lengths = [1, 35, 12, 1, 49]
    priors = [78, 96, 0, 612, 32]
    for row, prior in zip(rows, priors, strict=True):
        if prior:
            pool.extend(row.table, prior)
    shape, packet = plan(pool, rows, [[1] * n for n in lengths], False)
    data = torch.tensor(packet, device="cuda", dtype=torch.int32)
    q = rand(shape.size, 12, 128)
    k, v = rand(256, 2, 16, 128), rand(256, 2, 16, 128)
    out = torch.zeros_like(q)
    tables = data[shape.size * 3 : shape.size * 3 + 8 * 128]
    tiles = data[-shape.tiles * 4 :]
    kernels()["attend"][(shape.tiles, 12)](
        q, k, v, tables, tiles, out, 128**-0.5, 12, 2, 128, 16, 128, 16, 64, num_warps=2, num_stages=2
    )
    base = 0
    for seq, length, prior in zip(rows, lengths, priors, strict=True):

        def gather(bank):
            x = bank[seq.table.pages].permute(1, 0, 2, 3).reshape(2, -1, 128)[:, : prior + length]
            return x.repeat_interleave(6, dim=0).float()

        query = q[base : base + length].transpose(0, 1).float()
        dot = query @ gather(k).transpose(-1, -2) * 128**-0.5
        mask = torch.ones_like(dot, dtype=torch.bool).triu(prior + 1)
        ref = (dot.masked_fill(mask, -torch.inf).softmax(-1) @ gather(v)).transpose(0, 1)
        torch.testing.assert_close(out[base : base + length].float(), ref, rtol=0.015, atol=0.012)
        base += length
    assert out[base:].count_nonzero() == 0


def test_target_correction_and_private_suffix_reclamation():
    idx = DraftIndex(2)
    idx.observe([1, 2, 3, 4])
    idx.observe([2, 3, 4, 5])
    assert idx.propose([1, 2, 3], 2) == [4]
    assert idx.propose([1, 2, 3], 3) == [4, 5]
    assert idx.confirmed([4, 5], [[4, 0], [7, 0], [9, 0]]) == 2
    assert (idx.proposed, idx.accepted) == (2, 1)
    assert idx.confirmed([4], [[4, 0], [9, 0]]) == 2
    idx.observe([3, 4, 5, 6])
    assert not idx.propose([1, 2, 3], 4)
    pool = PagePool(64, 16, prefix_caching=True)
    a, b = BlockTable(), BlockTable()
    pool.extend(a, 16)
    pool.commit_prefix_pages(a, [7] * 17)
    assert pool.match_prefix(b, [7] * 17) == 16
    pool.extend(b, 18)
    assert pool.used == 3
    with pytest.raises(ValueError):
        pool.trim_uncommitted(b, 15)
    pool.trim_uncommitted(b, 31)
    assert pool.used == 2 and len(b.pages) == 2 and b.length == 31
    pool.trim_uncommitted(b, 16)
    assert pool.used == 1 and a.pages == b.pages
    pool.release(a)
    pool.release(b)
    pool.clear_cache()
    assert len(set(pool.free)) == pool.capacity
