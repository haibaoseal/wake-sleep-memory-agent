from types import SimpleNamespace

import pytest

from src.config import APIConfig
from src.wake_engine.horizon import Horizon
from src.wake_engine.neural_draft import NeuralDraft, _accept_kernel
from src.wake_engine.packed_generation import plan
from src.wake_engine.paged_kv import BlockTable, PagePool
from src.wake_engine.triton_paged_attn import triton_available


def test_cost_gate_censoring_and_probes():
    p = Horizon()
    p.learn(3, [0, 1, 2, 3], [3, 3, 3, 3])
    c = p.stats()
    assert [c[f"tried_{i}"] for i in (1, 2, 3)] == [4, 3, 2]
    assert [c[f"hit_{i}"] for i in (1, 2, 3)] == [3, 2, 1]
    assert c["accepted"] == 6 and c["proposed"] == 12
    p.clock(1, 200000, 1, True)
    assert p.cost[1] == 12.1
    p.cost[1:] = [30.0, 40.0, 50.0]
    assert [p.choose(3) for _ in range(4)] == [0, 0, 0, 1]
    p.reset()
    assert p.choose(0) == 0
    assert p.choose(3) in (1, 2, 3)
    assert p.stats()["probes"] == 1


def test_load_change_hysteresis_and_recovery():
    p = Horizon()
    p.prob[:] = [0.99] * 3
    assert p.choose(3) == 3
    p.backlog(8, 0)
    assert p.counts["pressure_changes"] == 1
    assert all(p.choose(3) <= 1 for _ in range(5))
    p.backlog(8, 500)
    assert p.counts["changes"] == 1
    p.prob[:] = [0.99] * 3
    p.learn(3, [0] * 8, [3] * 8)
    assert p.counts["acceptance_changes"] == 1
    p.backlog(0, 0)
    p.backlog(1, 140)
    assert p.counts["pressure_changes"] == 2
    steady = Horizon(detect=False)
    steady.backlog(8, 0)
    assert not steady.counts["changes"]
    assert Horizon(fixed=True).choose(3) == 2


def test_reserved_draft_packet_does_not_allocate_or_mutate_target():
    pool = PagePool(64, 16)
    table = BlockTable()
    pool.extend(table, 17)
    row = SimpleNamespace(table=BlockTable(table.pages, 15))
    plan(pool, [row], [[1, 2]], False, reserved=True)
    assert pool.used == 2 and row.table.length == table.length == 17
    with pytest.raises(ValueError, match="exceeded reserved"):
        plan(pool, [row], [[3] * 16], False, reserved=True)
    with pytest.raises(ValueError, match="Isolated graphs"):
        APIConfig(isolated_graphs=True)


def test_isolated_scheduler_rejects_cross_request_proposals():
    from src.api.inference import InferenceScheduler

    cfg = dict(
        continuous_batching=True,
        kv_page_size=16,
        batch_size=8,
        prefill_chunk_tokens=1024,
        isolated_graphs=True,
        decode_cuda_graphs=True,
        generation_path="adaptive",
        paged_attention_backend="triton",
        prefix_caching=False,
    )
    assistant = NeuralDraft.__new__(NeuralDraft)
    with pytest.raises(ValueError, match="Isolated graphs"):
        APIConfig(**(cfg | {"prefix_caching": True}))
    with pytest.raises(ValueError, match="other proposers"):
        InferenceScheduler(None, APIConfig(**cfg, request_speculation=True), assistant=assistant)
    with pytest.raises(ValueError, match="other proposers"):
        InferenceScheduler(None, APIConfig(**cfg), benchmark_drafts=object(), assistant=assistant)


@pytest.mark.skipif(not triton_available(), reason="CUDA + Triton")
@pytest.mark.parametrize("k", [1, 2, 3])
def test_all_device_rejections_and_remaining_budgets(k):
    import torch

    ids = torch.tensor([[3, 4, 5]] * 8, device="cuda", dtype=torch.int32)
    out = torch.empty((8, 10), dtype=torch.float32, device="cuda")
    for length in range(1, k + 2):
        expected = []
        rows = []
        for i in range(8):
            row = [3, 4, 5, 6][: k + 1]
            if i < k:
                row[i] = 7
            take = min(i + 1, k + 1, length)
            expected.append(row[:take])
            rows.extend([[float(t), -0.3] for t in row])
        scores = torch.tensor(rows, device="cuda")
        limits = torch.full((8,), length, device="cuda", dtype=torch.int32)
        _accept_kernel()[(8,)](ids, scores, limits, out, k, num_warps=1)
        for row, answer in zip(out.tolist(), expected, strict=True):
            assert row[:2] == [len(answer), length - 1]
            assert row[2::2] == answer + [-1] * (4 - len(answer))


@pytest.mark.skipif(not triton_available(), reason="CUDA + Triton")
@pytest.mark.parametrize("wrong", [False, True])
def test_assisted_replay_and_recycling(tmp_path, wrong):
    import torch
    from test_triton_and_prefix_cache import _build_tiny_qwen

    from src.wake_engine.continuous import ContinuousDecoder

    target = _build_tiny_qwen(tmp_path / "target", device="cuda", dtype_str="bfloat16")
    other = _build_tiny_qwen(tmp_path / "draft", device="cuda", dtype_str="bfloat16")
    target.model.generation_config.eos_token_id = []
    if wrong:
        with torch.no_grad():
            # Force the draft to prefer token zero. The target must still emit the correct ID.
            other.model.lm_head.weight.zero_()
    p = Horizon(fixed=True)
    assistant = NeuralDraft(other.model, p)
    pool = PagePool(512, 16)
    decoder = ContinuousDecoder(target, pool, 256, "triton", True, "adaptive", assistant=assistant)
    for token in (2, 3):
        assert decoder.step([([token] * 15, 21), ([token + 1] * 14, 18)]) == {}
        outputs = []
        while decoder.rows:
            decoder.step([])
            outputs.extend(decoder.completed_ids.values())
            for r in decoder.rows:
                assert r.draft_upto <= r.table.length == r.length - 1
        assert sorted(outputs) == [(token,) * 21, (token + 1,) * 18]
        assert pool.used == pool.cached_pages == 0 and pool.prefix_queries == 0
    assert p.counts["calls"] > 0
    assert p.counts["accepted"] == (0 if wrong else p.counts["proposed"])
    decoder.close()
    assistant.purge()
    assert assistant.pool is None
