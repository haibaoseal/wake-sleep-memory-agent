"""Guard invariants, paired deltas, source bindings and semantic scoring."""

import json
import random
from collections import Counter
from types import SimpleNamespace

import pytest

from scripts.factor_challenge import check, identity
from scripts.factor_micro import DEFAULT, verify
from scripts.factor_quality import confusion, evidence, legacy, prediction
from scripts.factor_sample import sample
from scripts.packed_stress import DEFAULT as STRESS
from scripts.packed_stress import verify as verify_stress
from scripts.report_factor import audit, check_fit, effects, read, reason, validate_drafts, verdict
from src.api.inference import _Pending
from src.api.remaining import NeighborhoodScheduler
from src.wake_engine.packed_generation import MAX_PAGES, plan
from src.wake_engine.paged_kv import BlockTable, PagePool
from src.wake_engine.reliable import OutputGuard
from src.wake_engine.triton_paged_attn import triton_available


@pytest.mark.parametrize("length,expected", [(1, 8), (8, 8), (9, 16), (16, 16), (17, 24), (24, 24), (25, 32)])
def test_packet_boundaries(length, expected):
    group = [SimpleNamespace(table=BlockTable())]
    shape, buf = plan(PagePool(2048, 16), group, [list(range(length))], False, compact=True)
    assert shape.size == expected and shape.stride == 48
    assert len(buf) == 3 * expected + 8 * (shape.stride + 2) + 4 * shape.tiles
    assert buf[2 * expected + length : 3 * expected] == [-1] * (expected - length)
    assert buf[:length] == list(range(length))


def test_stride_expands_before_stage_spills():
    pool = PagePool(2048, 16)
    row = SimpleNamespace(table=BlockTable())
    for n, expected in [(768, 48), (1, MAX_PAGES), (17, MAX_PAGES)]:
        shape, buf = plan(pool, [row], [[3] * n], False, compact=True)
        assert shape.stride == expected
        assert buf[3 * shape.size : 3 * shape.size + len(row.table.pages)] == row.table.pages
    pool.release(row.table)
    assert pool.used == 0


def test_guard_can_skip_top2_until_two_copies():
    rng = random.Random(65)
    for _ in range(25):
        a, b = OutputGuard(), OutputGuard()
        history = []
        counts = Counter()
        tokens = [rng.randint(0, 3) for _ in range(8)] * 9
        while tokens:
            skip = not a.armed or a.edits >= 4
            for _ in range(min(len(tokens), rng.randrange(1, 5))):
                t = tokens.pop()
                pair = [t, -0.1, 11, -0.4, 0]
                greedy = a.decide(history, pair[:2] if skip else pair, {99}, counts)
                full = b.decide(history, pair, {99}, Counter())
                assert greedy == full
                history.append(int(full[0][0]))
                if full[1]:
                    break
        assert a.edits == b.edits >= 1 and counts["fast_positions"] >= 16


def test_calibration_and_label_threshold():
    assert check_fit()["cutoff"] == 300
    values = [0.9, 0.8, 0.9, 0.5, 0.3, 0.1]
    assert evidence(values) == 300 and prediction(values, 300) and not legacy(values)
    assert not prediction([0.8, 0.8, *values[2:]], 300)
    assert confusion([(True, False), (False, True)])["balanced"] == 0
    assert confusion([(True, True)])["balanced"] is None
    row = [110.0, 80.0, 0.0, 10.0, 20.0, 45, 1, 1, 0, *values, "f" * 64]
    assert reason(row) == "ok" and reason(row, True) == "foil"
    row[8] = 1
    assert reason(row) == "repeat"
    row[-2] = float("nan")
    with pytest.raises(ValueError):
        reason(row)


def test_factor_effects_do_not_compare_unpaired_medians():
    inputs = {"pinned": 80, "compact": 100, "order": 90, "risk": 140, "both": 120}
    trial = {k: {"all": dict.fromkeys(("p95", "passing", "wire", "goodput"), x)} for k, x in inputs.items()}
    assert effects(trial)["p95"] == dict(kernel=20, order=-15, risk=35, interaction=-10)


def test_recent_neighbor_memory_is_bounded():
    q = NeighborhoodScheduler.__new__(NeighborhoodScheduler)
    q.reset_forecast()
    left = list(range(55))
    right = list(range(1000, 1055))
    for i in range(110):
        item = _Pending(None, left if i % 2 else right, 512)
        q.initial[item] = q.estimate(item)
        q.baseline[item] = q.forecast.remaining(item.limit)
        q.cohort[item] = q.estimate(item) // 64
        item.output_ids = tuple(range(42 if i % 2 else 144))
        q._progress([], SimpleNamespace(rows=[]), [item])
    assert len(q.recent) == 96
    assert q.estimate(_Pending(None, left, 512)) < q.estimate(_Pending(None, right, 512))
    q.reset_forecast()
    assert not q.health and not q.recent


@pytest.mark.skipif(not triton_available(), reason="CUDA + Triton")
def test_id_kernel_and_sparse_transfer():
    import torch

    from src.wake_engine.neural_draft import _accept_kernel
    from src.wake_engine.proposals import draft_ids

    x = torch.full((8, 151936), -1.0, device="cuda", dtype=torch.bfloat16)
    x[:, 151935] = 3
    x[1:, 1023] = 3
    x[2:, 1024] = 3
    x[3:, 0] = 3
    assert torch.equal(draft_ids(x)[:, 0], x.argmax(-1))
    ids = torch.tensor([[5, 7, 9]], dtype=torch.int32, device="cuda")
    scores = torch.tensor([[5.0, -1.0], [8.0, -1.0], [9.0, -1.0]], device="cuda")
    limits = torch.tensor([5], device="cuda", dtype=torch.int32)
    result = torch.zeros((1, 22), device="cuda")
    _accept_kernel()[(1,)](ids, scores, limits, result, 2, -1, -1, 5, True, num_warps=1)
    assert result[0, [0, 2, 7]].tolist() == [2.0, 5.0, 8.0]


def test_factor_evidence_and_hard_gates():
    d = read()
    r = audit()
    assert sum(len(w["source"]) for w in d["windows"]) == 2139
    assert len(sample(d["windows"])) == 72
    r["vectors"]["serial"] = 95
    assert not verdict(r)["gates"]["vectors"]
    r["review"]["calibrated"]["balanced"] = 0.6
    assert not verdict(r)["gates"]["review"]
    r["paired"]["compact/pinned"]["same"] = 2138
    assert not verdict(r)["gates"]["isolation"]


def test_checks_cover_blind_controls_and_microtiming():
    d = dict(**identity(), scores=[[[1, 0, 1, 0, 1, 0], [1, 0, 0, 1, 0, 1]]] * 24)
    assert check(d)["all"]["calibrated"]["both_right"] == 24
    d["scores"][0][0][0] = float("nan")
    with pytest.raises(ValueError, match="range"):
        check(d)
    data = json.loads(DEFAULT.read_bytes())
    assert [r["n"] for r in verify(data)["draft"]] == [1, 2, 4, 8]
    data["draft"]["rows"][0]["times_us"][2][0] = -2
    with pytest.raises(ValueError, match="duration"):
        verify(data)


def test_censored_draft_guesses_are_not_counted_as_hits():
    d = dict(
        readbacks=1,
        calls=1,
        depth_1=0,
        depth_2=1,
        depth_3=0,
        draft_forwards=2,
        device_rows=5,
        proposed=8,
        surplus=2,
        accepted=4,
        evaluated=6,
        hit_1=3,
        hit_2=1,
        tried_1=4,
        tried_2=2,
    )
    validate_drafts(d)
    for key in ("accepted", "readbacks", "surplus", "evaluated", "depth_1"):
        with pytest.raises(ValueError):
            validate_drafts(dict(d, **{key: d[key] + 1}))


def test_boundary_evidence_counts_every_valid_position():
    data = json.loads(STRESS.read_bytes())
    out = verify_stress(data)
    assert out["serial"]["vectors"] == 216
    assert out["causal"]["vectors"] == 72
    data["blocks"][-1]["stride"] = 48
    with pytest.raises(ValueError, match="boundary layout"):
        verify_stress(data)
