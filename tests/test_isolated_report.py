import json

import pytest

from scripts.audit_isolated import answer_ok
from scripts.report_isolated import DEFAULT, FIELDS, verify
from scripts.shift_diagnostics import DEFAULT as ABLATION
from scripts.shift_diagnostics import AcceptanceWindow, compute
from src.wake_engine.horizon import FIELDS as MEASURED


def read():
    return json.loads(DEFAULT.read_bytes())


def test_paired_timings_and_full_scoring():
    report = read()
    result = verify(report)
    assert result == report["summary"]
    assert result["paired"] == 1008
    assert all(q["tokens"] == 57600 and q["probes"] == 144 for q in result["quality"].values())
    assert FIELDS == MEASURED
    assert result["quality"]["device"]["matches_base_exact"] == result["exact"]
    report["trials"][0]["base_exact"]["base"] = 0
    with pytest.raises(ValueError, match="base agreement"):
        verify(report)
    assert not (result["stable"] and not result["quality_pass"])


def test_reject_invalid_control_and_response_tampering():
    report = read()
    e = report["trials"][0]["arms"]["v2"]
    e["counters"]["cached_tokens"] += 16
    with pytest.raises(ValueError, match="prefix reuse"):
        verify(report)
    e["counters"]["cached_tokens"] = 0
    e["scores"]["output_hash"] = "a" * 64
    with pytest.raises(ValueError, match="score pairing"):
        verify(report)
    report = read()
    report["trials"][2]["arms"]["base"]["latency"][0] += 60000
    with pytest.raises(ValueError, match="timing mismatch"):
        verify(report)


def test_reject_impossible_neural_counters():
    report = read()
    row = report["trials"][0]["arms"]["device"]
    row["counters"]["readbacks"] += 1
    with pytest.raises(ValueError, match="horizon"):
        verify(report)
    row["counters"]["readbacks"] -= 1
    row["counters"]["tried_2"] = row["counters"]["proposed"] + 1
    with pytest.raises(ValueError, match="censored"):
        verify(report)
    report = read()
    report["trials"][0]["base_first"]["device"] -= 1
    with pytest.raises(ValueError, match="base agreement"):
        verify(report)


def test_short_answer_scoring_does_not_search_explanations():
    assert answer_ok("42. Here is why", 0)
    assert not answer_ok("142", 0)
    assert not answer_ok("I considered 42 later", 0)
    assert answer_ok("巴黎。", 12)
    assert not answer_ok("巴黎之外", 12)


def test_published_tables_match_experiment():
    report = read()
    meta = report["summary"]
    docs = (DEFAULT.parents[2] / "docs/ISOLATED.md").read_text(encoding="utf-8")
    for name, quality in meta["quality"].items():
        expected = []
        for case in ("open", "flood", "switch"):
            entry = meta["results"][case][name]
            expected.append(f"{entry['p95_ms']:,.1f} / {entry['output_tps']:,.1f}")
        key = f"| `{name}` | "
        assert key + " | ".join(expected) + " |" in docs
        assert key + str(quality["argmax"]) + " | " + str(quality["ties"]) + " |" in docs
    assert ("Overall stability gate — " + ("pass" if meta["stable"] else "miss")) in docs


def test_window_and_paired_ablation():
    win = AcceptanceWindow()
    assert not any(win.observe(8, 8) for _ in range(15))
    alerts = [win.observe(2, 8) for _ in range(6)]
    assert -1 in alerts and 1 not in alerts
    with pytest.raises(ValueError, match="Invalid"):
        win.observe(3, 2)
    data = json.loads(ABLATION.read_bytes())
    report = read()
    assert data["trace_hash"] == next(t["trace_hash"] for t in report["trials"] if t["seed"] == 8202)
    assert compute(data) == data["summary"]
    data["pairs"][0]["device"]["accepted"] += 1
    with pytest.raises(ValueError, match="unmatched work"):
        compute(data)


def test_matched_rate_replication():
    primary = read()
    report = json.loads(DEFAULT.with_name("replication.json").read_bytes())
    result = verify(report, replication=True)
    assert result == report["summary"] and result["paired"] == 720
    assert all(q["tokens"] == 39168 and q["probes"] == 144 for q in result["quality"].values())
    held = {x for t in report["trials"] if t["case"] != "check" for x in t["inputs"]}
    assert len(held) == 48
    assert held.isdisjoint(x for t in primary["trials"] for x in t["inputs"])
    docs = (DEFAULT.parents[2] / "docs/ISOLATED.md").read_text(encoding="utf-8")
    for arm in ("steady", "base", "v1"):
        values = [result["results"][k][arm] for k in ("open", "flood")]
        expected = [f"{e['p95_ms']:,.1f} / {e['output_tps']:,.1f}" for e in values]
        assert f"| `{arm}` | " + " | ".join(expected) + " |" in docs
    assert ("Replication gate — " + ("pass" if result["stable"] else "miss")) in docs
    t = report["trials"][0]
    t["inputs"].reverse()
    with pytest.raises(ValueError, match="changed paired prompts"):
        verify(report, replication=True)
    t["inputs"].reverse()
    t["arms"].pop("v1")
    with pytest.raises(ValueError, match="arm coverage"):
        verify(report, replication=True)
