"""Production clocks, private prefixes, verification costs and bounded sampling."""

import json
from collections import Counter, deque
from types import SimpleNamespace

import pytest

from scripts.open_loop import digest
from scripts.report_stable import ARMS, DEFAULT, ROOT, SLICES, analyze, classification, verdict, verify
from scripts.stable_logits import TARGET
from scripts.stable_logits import verify as numeric_verify
from scripts.stable_sample import compare
from src.api.inference import _Pending
from src.api.remaining import QualityScheduler
from src.wake_engine.reliable import OutputGuard, repeated, risk_top2
from src.wake_engine.triton_paged_attn import triton_available


def test_nonoverlap_and_bounded_guard():
    assert repeated([1] * 36) and not repeated([1] * 35)
    assert not repeated(list(range(12)) * 2)
    assert repeated(list(range(12)) * 3)
    guard = OutputGuard()
    counts = Counter()
    history = []
    for i in range(200):
        chosen, changed = guard.decide(history, [5, -0.1, 7, -0.4, 1], {8}, counts)
        if i < 23:
            assert not changed
        if i == 23:
            assert changed and chosen == [7, -0.4]
        history.append(int(chosen[0]))
    assert guard.edits == 4 == counts["cycle_breaks"]
    assert counts["close_positions"] == 200
    assert guard.decide(history, [8, -0.3, 7, -0.4, 2], {8}, counts) == ([8, -0.3], False)
    assert counts["reranked"] == 1


def test_never_inject_stop_token_or_cross_requests():
    a, b = OutputGuard(), OutputGuard()
    counts = Counter()
    for i in range(31):
        assert not a.decide([1] * i, [1, -0.1, 2, -0.4, 0], {2}, counts)[1]
    assert a.decide([1] * 31, [1, -0.1, 3, -0.4, 0], {2}, counts)[1]
    assert not b.decide([1] * 31, [1, -0.1, 3, -0.4, 0], {2}, counts)[1]


def test_health_cost_bounded_and_forgotten():
    sched = QualityScheduler.__new__(QualityScheduler)
    sched.reset_forecast()
    q = _Pending(None, list(range(130)), 512)
    assert sched.estimate(q) == 96
    nominal = 96 + 130 // 16 + 12
    sched.health[1] = deque([0] * 32, maxlen=32)
    assert sched.cost(q) == round(1.5 * nominal)
    sched.initial[q] = sched.estimate(q)
    sched.baseline[q] = sched.forecast.remaining(q.limit)
    sched.cohort[q] = 1
    q.output_ids = tuple(range(120))
    sched._progress([], SimpleNamespace(rows=[]), [q])
    assert sum(sched.health[1]) == 1 and len(sched.health[1]) == 32
    assert not sched.cohort
    sched.reset_forecast()
    assert not sched.health and not sched.observations


def point(ms=980):
    return [ms, 950, 1, 9, 20, 42, 1, 1, 0, 0.9, 0.8, 0.5, 0.499, digest([0])]


@pytest.mark.parametrize(
    "idx,val,expected",
    [
        (5, 31, "short"),
        (7, 0, "short"),
        (8, 1, "repeat"),
        (9, 0.8, "topic"),
        (11, 0.49, "claim"),
        (12, 0.5, "foil"),
    ],
)
def test_thresholds(idx, val, expected):
    row = point()
    assert classification(row) == "ok"
    row[idx] = val
    assert classification(row) == expected


def test_verification_deadline_and_drain():
    x = analyze([point(1010), point(), point(2500)], [(0, 0, 0, 1), (1, 1000, 1, 2), (2, 59500, 2, 3)])
    assert x["all"]["eligible_before_judge"] == 3
    assert x["all"]["delivered"] == 2 and x["all"]["goodput"] == 2 / 62
    assert x["all"]["p95"] == 2500 and x["short"]["goodput"] == 0
    with pytest.raises(ValueError, match="timing"):
        classification(point(972))
    with pytest.raises(ValueError, match="non-finite"):
        classification(point(float("nan")))


def test_same_window_and_strict_quality():
    def view(n):
        return {k: dict(p95=n, goodput=1 / n, passing=0.8) for k in SLICES}

    total = {a: view(10 if a == "guarded" else 20) for a in ARMS}
    counts = {"guarded": {"all": 24}}
    win = [{**total} for _ in range(6)]
    assert verdict(win, total, counts)["stable"]
    win[0]["base"] = view(9)
    win[1]["v1"] = view(8)
    d = verdict(win, total, counts)
    assert set(d["by_ref"].values()) == {5} and not d["stable"]
    win[1]["v1"] = view(21)
    counts["guarded"]["all"] = 23
    assert not verdict(win, total, counts)["stable"]
    counts["guarded"]["all"] = 24
    win[2]["v1"] = view(15)
    win[2]["v1"]["all"]["passing"] = 0.851
    assert not verdict(win, total, counts)["stable"]


@pytest.mark.skipif(not triton_available(), reason="CUDA + Triton")
def test_margin_kernel_ties_cross_tiles_and_rerank():
    import torch

    h = torch.zeros((4, 128), device="cuda", dtype=torch.bfloat16)
    w = torch.zeros((1033, 128), device="cuda", dtype=torch.bfloat16)
    s = torch.full((4, len(w)), -50.0, device="cuda")
    s[:, 1025] = 1.0
    s[:, 3] = torch.tensor([1.0, 0.875, 0.874, 1.0], device="cuda")
    h[:3, 0] = 1.0
    w[3, 0] = 2.0
    h[3, 1] = 1.0
    w[1025, 1] = 2.0
    r = risk_top2(s, h, w)
    assert r[:, [0, 2, 4]].tolist() == [[3, 1025, 1], [3, 1025, 2], [1025, 3, 0], [1025, 3, 2]]
    ref = s.log_softmax(-1).gather(1, r[:, [0, 2]].long())
    torch.testing.assert_close(r[:, [1, 3]], ref, rtol=2e-5, atol=2e-6)


@pytest.mark.skipif(not triton_available(), reason="CUDA + Triton")
def test_guarded_draft_rewrites_midspan_and_recycles(tmp_path):
    from test_triton_and_prefix_cache import _build_tiny_qwen

    from src.wake_engine.continuous import ContinuousDecoder
    from src.wake_engine.horizon import Horizon
    from src.wake_engine.neural_draft import NeuralDraft
    from src.wake_engine.paged_kv import PagePool

    tg, dr = [_build_tiny_qwen(tmp_path / name, device="cuda", dtype_str="bfloat16") for name in ("tg", "dr")]
    from src.wake_engine.packed_generation import pack_frozen_worker

    saved = pack_frozen_worker(tg.model)
    assert saved > 0
    with pytest.raises(ValueError, match="fresh"):
        pack_frozen_worker(tg.model)
    pack_frozen_worker(dr.model)
    tg.model.generation_config.eos_token_id = []
    aux = NeuralDraft(dr.model, Horizon(fixed=True), staged=True, precise_head=True, stable=True, guard=True)
    pool = PagePool(512, 16)
    dec = ContinuousDecoder(tg, pool, 256, "triton", True, "adaptive", assistant=aux)
    try:
        for _ in range(2):
            assert dec.step([([2] * 15, 39), ([3] * 15, 31)]) == {}
            outputs = []
            while dec.rows:
                dec.step([])
                outputs.extend(dec.completed_ids.values())
                for r in dec.rows:
                    assert r.draft_upto <= r.table.length == r.length - 1
            assert len(outputs) == 2
            for out in outputs:
                assert out[:23] == (out[0],) * 23 and out[23] != out[0]
            assert pool.used == 0
        assert aux.risks["cycle_breaks"] >= 4 and aux.risks["discarded_suffix"] > 0
    finally:
        dec.close()
        aux.purge()


def test_verified_public_evidence():
    data = json.loads(DEFAULT.read_bytes())
    report = verify(data)
    assert report["totals"]["guarded"]["all"]["n"] == 1987
    assert set(numeric_verify(json.loads(TARGET.read_bytes()), data)) == {"ordinary", "pinned"}
    assert compare(data, json.loads((ROOT / "reports/perf/stable_labels.json").read_bytes()))["n"] == 48
    data["windows"][0]["arms"]["guarded"]["records"][0][0] = 0
    with pytest.raises(ValueError, match="timing"):
        verify(data)
