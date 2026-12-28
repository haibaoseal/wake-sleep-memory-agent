"""The published timing checks must run on CPU without a model or a web server."""

import json
import subprocess
import sys

import pytest

from scripts.open_loop import arrivals, percentile, summarize
from scripts.report_open_loop import DEFAULT, compare, verify


def test_importing_benchmark_scheduler_does_not_construct_the_app():
    subprocess.run(
        [sys.executable, "-c", "import sys, src.api.inference; assert 'src.api.server' not in sys.modules"],
        check=True,
        timeout=60,
    )


def test_arrivals_are_absolute_and_burst_counts_are_bounded():
    assert arrivals("burst", 32, 10, 1) == [0] * 8 + [250] * 2
    assert arrivals("even", 2, 3, 1) == [0, 500, 1000]
    slow = arrivals("poisson", 40, 128, 21)
    fast = arrivals("poisson", 80, 128, 21)
    assert slow == sorted(slow) and slow == arrivals("poisson", 40, 128, 21)
    assert max(abs(a - 2 * b) for a, b in zip(slow, fast, strict=True)) < 0.001
    assert percentile(range(1, 49), 95) == 46


def test_http_completion_rate_counts_tail_and_failures():
    rows = [
        {"limit": 4, "at": 0, "e2e_ms": 900, "lag_ms": 1},
        {"limit": 4, "at": 200, "e2e_ms": 800, "lag_ms": 2, "error": "Timeout"},
    ]
    summary = summarize(rows)
    assert summary["errors"] == 1
    assert summary["rps"] == 1 and summary["output_tps"] == 4
    assert summary["within_500_ms"] == 0
    assert compare([[1, 2], [3]], [[1, 4], [3]]) == {"exact": 1, "first": 2, "positions": 2}


@pytest.mark.parametrize("name", ["open_loop", "route_sweep"])
def test_public_timings_recompute_and_fail_closed(name):
    report = json.loads(DEFAULT.with_name(name + ".json").read_bytes())
    assert verify(report) == report["results"]
    report["trials"][0]["arms"]["graph"]["summary"]["p95_ms"] += 1
    with pytest.raises(ValueError, match="timing"):
        verify(report)


def test_verifier_rejects_missing_pairs_and_duplicate_seeds():
    data = json.loads(DEFAULT.read_bytes())
    trial = data["trials"][0]
    trial["arms"].pop("vllm")
    with pytest.raises(ValueError, match="Arm mismatch"):
        verify(data)
    data["trials"].append(trial)
    with pytest.raises(ValueError, match="independent trials"):
        verify(data)


def test_queue_time_rounding_is_stable_on_supported_python_versions():
    report = json.loads(DEFAULT.read_bytes())
    assert verify(report)["saturation"]["arms"]["graph"]["mean_queue_ms"] == 766.734


def test_fixed_schedule_replay_is_paired_to_the_public_traces():
    report = json.loads(DEFAULT.read_bytes())
    controls = json.loads(DEFAULT.with_name("paged_replay.json").read_bytes())
    trials = {(t["case"], t["seed"]): t for t in report["trials"]}
    rows = controls["parity"]
    assert len(rows) == len({t["case"] for t in trials.values()}) == 6
    assert len({row["case"] for row in rows}) == 6
    for row in rows:
        trial = trials[row["case"], row["seed"]]
        assert trial["trace_hash"] == row["trace_hash"]
        assert row["sequences"] == row["exact"] == trial["count"]
        assert row["tokens"] == row["matching_tokens"] > 0
        assert row["replays"] >= row["captures"] > 0
    for arm in ("stock", "packed"):
        assert len(controls[arm]) == 4
        assert all(row["steps"] == 32 and row["step_ms"] > 0 for row in controls[arm])
