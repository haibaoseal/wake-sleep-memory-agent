"""Operational contracts for replay, predictive scheduling and precision."""

import json
from types import SimpleNamespace

import pytest

from scripts.audit_minutes import availability, fields
from scripts.ledger_control import read_table
from scripts.minute_traces import layout, task
from scripts.probe_precision import fork, summarize
from scripts.prompt_ablation import remove_example
from scripts.prompt_ablation import summarize as prompt_summary
from scripts.report_minutes import DEFAULT, passes, stats, verify
from scripts.review_minutes import make_view
from scripts.stock_probe import totals
from src.api.inference import _Pending
from src.api.remaining import ForecastScheduler, LengthForecast
from src.evidence import integer_record
from src.wake_engine.triton_paged_attn import triton_available


def queue():
    q = ForecastScheduler.__new__(ForecastScheduler)
    q.reset_forecast()
    return q


def pending(n, at=0.0):
    return _Pending(None, [22], n, arrival=at)


@pytest.mark.parametrize(
    "bad",
    [
        '{"stock":true,"reserved":0}',
        '{"stock":5,"stock":6,"reserved":1}',
        '{"stock":1,"reserved":2}',
        "[10,5]",
        '{"stock":4.0,"reserved":2}',
        '{"stock":20,"reserved":5} units',
    ],
)
def test_never_repair_malformed_fields(bad):
    assert fields(bad) is None
    with pytest.raises(ValueError):
        availability(bad)


def test_grounded_pair_is_required():
    assert availability(' {"reserved":12,"stock":37} ') == 25
    for i in range(24):
        q, values = task(705 + i, i, 128, 150)
        assert q.count(" | %s | %s" % tuple(values)) >= 1
        ids = [s.split(" | ")[0] for s in q.splitlines()[1:-1]]
        assert len(ids) == len(set(ids))


def test_length_estimator_conditioning_and_bounded_memory():
    p = LengthForecast()
    assert p.remaining(128) == 64
    p.append(128, 5)
    p.append(128, 90)
    assert p.remaining(128, 60) == round((30 + 68) / 3)
    assert p.remaining(256) == 128
    assert p.remaining(128, 128) == 0
    for _ in range(90):
        p.append(128, 10)
    assert len(p.history[128]) == 64
    with pytest.raises(ValueError):
        p.append(128, 129)
    with pytest.raises(ValueError):
        p.remaining(512, -1)


def test_progress_is_measured_only_after_commit():
    scheduler = queue()
    active = pending(256)
    scheduler.initial[active] = 128
    decoder = SimpleNamespace(rows=[SimpleNamespace(output=[0] * 34)])
    scheduler._progress([active], decoder, [])
    assert not scheduler.forecast.history
    active.output_ids = tuple(range(64))
    scheduler._progress([], SimpleNamespace(rows=[]), [active])
    assert scheduler.observations["live_abs"] == 81
    assert not scheduler.initial and not scheduler.progress and not scheduler.snapshot32
    assert scheduler.forecast.remaining(256) == 107
    scheduler.reset_forecast()
    assert scheduler.forecast.remaining(256) == 128


def test_age_cancel_barrier_and_displacement():
    scheduler = queue()
    long = pending(512)
    shorts = [pending(128, 0.1) for _ in range(9)]
    assert scheduler.prioritize([long, *shorts], [], 7)[5] is long
    assert scheduler.passed[long] == 5
    scheduler.reset_forecast()
    assert scheduler.prioritize([long, pending(128, 2)], [], 1)[0] is long
    shorts[0].result.cancel()
    assert scheduler.prioritize([long, *shorts], [], 1)[0] is long
    assert scheduler.prioritize([long, shorts[-1]], [], 2)[0] is long


def test_remaining_active_work_changes_refill():
    q = queue()
    live = pending(128)
    q.progress[live] = 125
    # Gap of 32 estimated tokens is enough only when a slot isn't imminent.
    items = [pending(192), pending(128)]
    assert q.prioritize(items, [live], 1) == items
    q.progress[live] = 0
    assert q.prioritize(items, [live], 1) == list(reversed(items))


def test_quality_latency_deadlines_and_denominator():
    plan = list(layout([[0, 0, 100, 12], [1, 0, 100, 21], [2, 550000000, 100, 88]], 0))
    short = [1000, 0, 9, 1, 1, 1, None, None, None, None]
    medium = [4000, 0, 55, 1, None, None, 0.89, 0.82, 0.5, 0.1]
    long = [8000, 0, 318, 1, None, None, 0.89, 0.82, 0.7, 0.49]
    s, _ = stats([short, medium, long], plan)
    assert s["seconds"] == 63 and s["good"] == 3
    medium[0] += 1
    long[9] = 0.5
    s, _ = stats([short, medium, long], plan)
    assert s["ok"] == 2 and s["good"] == 1
    for index, replacement in ((1, 9001), (2, 257), (3, 0)):
        point = medium.copy()
        point[index] = replacement
        with pytest.raises(ValueError):
            passes(point, 256)
    assert not passes([500, 0, 512, 0, None, None, 0.9, 0.4, 0.9, 0], 512)
    assert not passes([200, 0, 9, 1, 1, 0, None, None, None, None], 128)
    assert not passes([500, 0, 99, 1, None, None, 0.5, 0.5, 0.8, 0.1], 256)


def test_fork_respects_early_eos():
    assert fork([1, 2], [1, 2]) is None
    assert fork([1], [1, 2]) == 1
    assert fork([10], [1, 2]) == 0


@pytest.mark.skipif(not triton_available(), reason="CUDA + Triton")
def test_accumulator_preserves_a_real_bf16_rounding_tie():
    import torch

    from src.wake_engine.packed_generation import project_logits
    from src.wake_engine.packed_ops import greedy

    h = torch.ones((1, 32), dtype=torch.bfloat16, device="cuda")
    head = torch.nn.Linear(32, 16, device="cuda", dtype=torch.bfloat16, bias=False)
    with torch.inference_mode():
        head.weight.zero_()
        head.weight[:2, 0] = 1
        head.weight[1, 1] = 0.001
        old = project_logits(h, head, False)
        accurate = project_logits(h, head, True)
        assert old[0, 0] == old[0, 1]
        assert greedy(old)[0, 0].item() == 0
        assert greedy(accurate)[0, 0].item() == 1
        assert head.weight.dtype == h.dtype
        torch.testing.assert_close(accurate, h.float() @ head.weight.float().T, atol=1e-6, rtol=1e-6)


def test_published_minutes_and_precision():
    data = json.loads(DEFAULT.read_bytes())
    assert verify(data) == data["summary"]
    assert data["summary"]["arms"]["predict"]["n"] == 2123
    assert make_view(data)["preset"][1]["wins"] == data["summary"]["joint"]
    paired = json.loads(DEFAULT.with_name("prompt_ablation.json").read_bytes())
    assert prompt_summary(paired["rows"]) == paired["summary"]
    assert paired["source"] == data["trace"]
    assert (
        paired["summary"]["gained"] - paired["summary"]["lost"]
        == paired["summary"]["names"]["correct"] - paired["summary"]["example"]["correct"]
    )
    stock = json.loads(DEFAULT.with_name("stock_probe.json").read_bytes())
    assert totals(stock) == stock["summary"]
    ledger = json.loads(DEFAULT.with_name("ledger_control.json").read_bytes())
    assert ledger["trace"] == data["trace"] and ledger["distinct"] == 709
    for name, rec in ledger["arms"].items():
        short = data["summary"]["arms"][name]["classes"]["128"]
        assert rec["faithful"] == short["ok"]
        assert sum(rec.get(k, 0) for k in ["faithful", "invalid", "capped", "wrong_pair"]) == short["n"]
        assert rec["another_row"] <= rec["wrong_pair"]
    probe = json.loads(DEFAULT.with_name("precision.json").read_bytes())
    assert probe["summary"] == summarize(probe["rows"])
    assert probe["trace"] == data["trace"]
    for t in data["trials"]:
        for name, arm in t["arms"].items():
            assert probe["outputs"][f"{name}-minute-{t['seed']}"] == arm["output_hash"]
    for key in ("first", "identical", "total"):
        assert all(0 <= v[key] <= 2123 for v in probe["comparisons"].values())
    arm = data["trials"][0]["arms"]["predict"]
    arm["records"][0][0] += 500000
    with pytest.raises(ValueError, match="HTTP accounting"):
        verify(data)


def test_keyed_lookup_refuses_partial_match_and_ambiguous_identifiers():
    rows = ["1 | 200 | 7", "01 | 88 | 12"]
    assert integer_record(rows, "01", 2) == (88, 12)
    assert read_table("工单 | 库存 | 预留\n1 | 23 | 2\n仅提取工单 1 的库存和预留。") == (23, 2)
    for bad in ["1 | 88 | 10", "2 | -1 | 7", "3 | 22", "4 | 8 | 6.0", "5 | 2 | 1 | 0"]:
        with pytest.raises(ValueError):
            integer_record([*rows, bad], "1", 2)
    with pytest.raises(ValueError):
        integer_record(rows, "2", 2)
    with pytest.raises(ValueError):
        integer_record(rows, "1", 2, max_rows=1)


def test_template_variant_never_edits_ledger():
    for topic in range(24):
        q, expected = task(topic, topic, 128, 240)
        out = remove_example(q)
        assert q.splitlines()[:-1] == out.splitlines()[:-1]
        assert list(read_table(out)) == expected
        with pytest.raises(ValueError):
            remove_example(out)


def test_markdown_probe_has_no_effect_on_strict_parser():
    from scripts.prompt_ablation import strict_fence

    block = '```json\n{"stock":7,"reserved":2}\n```'
    assert strict_fence(block) == [7, 2] and fields(block) is None
    assert strict_fence("here\n" + block) is None
    assert strict_fence(block + "\nprose") is None
    assert strict_fence(block + "\n" + block) is None
