import time
from types import SimpleNamespace

import pytest

from src.config import APIConfig
from src.wake_engine.adaptive_draft import PRIOR, AdaptiveDraft
from src.wake_engine.triton_paged_attn import triton_available


def row(history, extra=8):
    return SimpleNamespace(output=history, limit=len(history) + extra, indexed=0, transitions=None)


def test_request_scope_never_reuses_another_rows_output():
    p = AdaptiveDraft(private=True)
    rows = [row([2] * 9), row([2])]
    assert p.select(rows, 64) == [[2] * 7, []]
    assert not p.edges and rows[0].transitions and not rows[1].transitions
    assert p.select([row([2])], 64) == [[]]
    with pytest.raises(ValueError, match="request-local"):
        p.candidate([2], 2)
    with pytest.raises(ValueError, match="adaptive"):
        APIConfig(request_speculation=True)


def test_online_cost_acceptance_pressure_and_censoring():
    d = AdaptiveDraft()
    rows = [row([2] * 7) for _ in range(8)]
    d.observe([2] * 8)
    assert all(len(g) == 7 for g in d.select(rows, 64))
    d.learn(0, [2] * 7, 1)
    assert d.prob[7] < PRIOR[7] and d.counts["evaluated"] == 1
    d.update_clock(64, 1, 100000, True)
    assert d.cost[-1] == 1.34
    for _ in range(5):
        d.update_clock(64, 1, 30000, False)
    assert sum(map(len, d.select(rows, 64))) <= 40
    assert sum(map(len, d.select(rows, 12))) <= 4
    d.reset()
    assert not d.edges and d.prob == list(PRIOR) and d.pressure == 0
    d.observe([2, 3])
    d.prob[1] = 0.11
    rows = [row([2], 2) for _ in range(8)]
    assert d.select(rows, 64) == [[3]] * 8
    d.backlog(10, 0)
    assert d.select(rows, 64) == [[]] * 8
    d.backlog(0, 0)
    d.prob[1] = 0.01
    assert d.select(rows, 64) == [[]] * 8
    assert d.counts["choices"] == d.counts["bypass"] + d.counts["empty"] + 4


def test_recover_from_slow_verification_and_respect_limits():
    d = AdaptiveDraft(capacity=5)
    for n in range(19):
        d.observe([n, n + 1])
    assert len(d.edges) == 5
    d.observe([7, 7, 7, 7])
    d.cost = [4.0] * 4
    rows = [row([7, 7, 7], extra=2) for _ in range(4)]
    for _ in range(11):
        assert d.select(rows, 32) == [[]] * 4
    assert d.select(rows, 32) == [[7]] * 4
    assert d.counts["probes"] == 1
    assert d.select([row([7, 7, 7], extra=1)], 32) == [[]]


@pytest.mark.skipif(not triton_available(), reason="CUDA and Triton required")
@pytest.mark.parametrize("penalty", [1.0, 1.1])
def test_private_graph_64_positions_and_eos(tmp_path, penalty):
    from test_triton_and_prefix_cache import _build_tiny_qwen

    from src.wake_engine.continuous import ContinuousDecoder
    from src.wake_engine.paged_kv import PagePool

    backend = _build_tiny_qwen(tmp_path, device="cuda", dtype_str="bfloat16")
    backend.model.generation_config.eos_token_id = [0]
    backend.model.generation_config.repetition_penalty = penalty
    pool = PagePool(512, 16, prefix_caching=True)
    policy = AdaptiveDraft(private=True)
    d = ContinuousDecoder(backend, pool, 512, "triton", True, "adaptive", batch_size=8, drafts=policy)
    assert not d.step([([2 + i % 2] * 14, 25) for i in range(8)])
    assert not d.step([])
    # Output is constant for this model. Seed enough history to force the full
    # 64-position verification bucket including page crossings.
    for r in d.rows:
        r.transitions = {(r.output[-1],) * n: r.output[-1] for n in (1, 2, 3, 5, 7)}
    policy.prob = [0.99] * 8
    assert not d.step([])
    assert policy.calls == 1 and policy.proposed == policy.accepted == 56
    assert all(len(r.output) == 13 for r in d.rows)
    assert any(s.verify and s.size == 64 for s in pool.packed_model.graphs)
    results = []
    while d.rows:
        d.step([])
        results.extend(d.completed_ids.values())
    assert sorted(results) == [(2,) * 25] * 4 + [(3,) * 25] * 4 and pool.used == 0
    assert not policy.edges
    d.close()


@pytest.mark.skipif(not triton_available(), reason="CUDA and Triton required")
def test_spare_slots_commit_prompt_only_and_rewind_wrong_guesses(tmp_path):
    from test_triton_and_prefix_cache import _build_tiny_qwen

    from src.wake_engine.adaptive_draft import SpareDraft
    from src.wake_engine.continuous import ContinuousDecoder
    from src.wake_engine.paged_kv import PagePool

    backend = _build_tiny_qwen(tmp_path, device="cuda", dtype_str="bfloat16")
    backend.model.generation_config.eos_token_id = []
    backend.model.generation_config.repetition_penalty = 1.0
    pool = PagePool(512, 16, prefix_caching=True)
    policy = SpareDraft()
    d = ContinuousDecoder(backend, pool, 128, "triton", True, "adaptive", batch_size=8, drafts=policy)
    assert not d.step([([2] * 15, 10), ([3] * 15, 12)])
    policy.observe([2, 3])
    policy.observe([3, 3])
    policy.prob = [0.99] * 8
    # 2 decode positions plus 18 prompt tokens leave 12 slots in a 32 bucket.
    done = d.step([([5] * 18, 1)])
    assert set(done) == {2} and d.completed_ids[2] == (5,)
    assert [r.output for r in d.rows] == [[2, 2], [3] * 8]
    assert [r.table.length for r in d.rows] == [16, 22]
    assert policy.counts["spare_slots"] == policy.counts["spare_proposed"] == 12
    assert policy.counts["spare_accepted"] == 6 and d.joint_forwards == 1
    assert pool.cached_pages == 1
    while d.rows:
        d.step([])
    assert pool.used == 0
    d.close()


@pytest.mark.skipif(not triton_available(), reason="CUDA and Triton required")
def test_opt_in_scheduler_reports_private_drafts_and_purges(tmp_path):
    from test_triton_and_prefix_cache import _build_tiny_qwen

    from src.api.inference import InferenceScheduler

    backend = _build_tiny_qwen(tmp_path, device="cuda", dtype_str="bfloat16")
    config = APIConfig(
        continuous_batching=True,
        batch_size=8,
        batch_token_budget=4096,
        prefill_chunk_tokens=1024,
        kv_page_size=16,
        prefix_caching=True,
        paged_attention_backend="triton",
        decode_cuda_graphs=True,
        generation_path="adaptive",
        request_speculation=True,
    )
    with pytest.raises(ValueError, match="cannot share"):
        InferenceScheduler(backend, config, benchmark_drafts=AdaptiveDraft())
    scheduler = InferenceScheduler(backend, config)
    scheduler.admit()
    try:
        item = scheduler.submit_tokens(backend, [2] * 18, 48)
        item.result.result(timeout=90)
        assert item.output_ids == (2,) * 48
    finally:
        scheduler.release()
    scheduler.maintenance("drain")
    for _ in range(500):
        if scheduler.maintenance()["idle"]:
            break
        time.sleep(0.01)
    counts = {
        name: int(value)
        for name, value in (line.split() for line in scheduler.metrics().splitlines() if "private_" in line)
    }
    assert 0 < counts["ws_inference_private_accepted_total"] <= counts["ws_inference_private_proposed_total"]
    assert scheduler.maintenance("purge")["cached_pages"] == 0
    assert not scheduler.maintenance("resume")["draining"]
