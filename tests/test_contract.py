"""Replay invariants, typed lookup rejection and prediction isolation."""

import hashlib
import json
from collections import Counter
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from scripts.audit_contract import PLAN, check_row, output_hash
from scripts.contract_drift import PATH as DRIFT
from scripts.contract_drift import check
from scripts.contract_references import REFERENCES
from scripts.contract_sample import compare, sample
from scripts.contract_tasks import NOTES, question
from scripts.contract_traces import ARMS, schedule, table
from scripts.open_loop import summarize
from scripts.report_contract import DEFAULT, ROOT, VIEWS, classification, decision, flow, verify, window_stats
from scripts.review_contract import OUTPUT, render
from src.api.inference import _Pending
from src.api.lookup import router
from src.api.remaining import OnlineLength, ProfileScheduler

PATH = "/v1/lookup/inventory"


@pytest.fixture
def lookup():
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def test_table_read_validates_full_request(lookup):
    rows = ["007 | 5 | 2", "7 | 10 | 0"]
    r = lookup.post(PATH, json=dict(rows=rows, key="007"))
    assert r.status_code == 200
    assert r.json() == {"stock": 5, "reserved": 2}
    assert lookup.post(PATH, json=dict(rows=rows, key="7")).json() == {"stock": 10, "reserved": 0}
    for key in (" 7", "７", "7\n", "", "999", 7, True):
        assert lookup.post(PATH, json=dict(rows=rows, key=key)).status_code == 422
    assert lookup.post(PATH, json=dict(rows=rows, key="7", expected=10)).status_code == 422
    assert lookup.post(PATH, json=dict(rows=[f"{i}|4|2" for i in range(129)], key="7")).status_code == 422


@pytest.mark.parametrize(
    "bad",
    [
        "7 | 5 | 2",
        "8 | 1 | 2",
        "8 | 1 | -1",
        "8 | 5 | 2.0",
        "8 | 3",
        "8 | 1 | 0 | 2",
        "8 | 3 | 1\n",
        "A|5|0",
        "8|9007199254740992|0",
        "8|４|0",
    ],
)
def test_bad_unrelated_row_is_not_ignored(lookup, bad):
    assert lookup.post(PATH, json=dict(rows=["7|4|1", bad], key="7")).status_code == 422


def test_application_auth_applies_to_table(monkeypatch):
    from src.api.server import create_app
    from src.config import AppConfig

    cfg = AppConfig()
    cfg.memory_store.sqlite_path = ":memory:"
    cfg.memory_store.qdrant_mode = "memory"
    key = hashlib.sha256(b"temporary test fixture").hexdigest()
    monkeypatch.setenv("WS_API_KEY", key)
    with TestClient(create_app(cfg)) as c:
        body = dict(key="91", rows=["91|5|0"])
        assert c.post(PATH, json=body).status_code == 401
        assert c.post(PATH, json=body, headers={"Authorization": f"Bearer {key}"}).status_code == 200


def test_profile_prequential_reset():
    m = OnlineLength()
    assert m.predict([1], 12) == 12
    short = list(range(80))
    long = list(range(100, 180))
    for _ in range(8):
        m.fit(long, 205)
        m.fit(short, 46)
    assert m.predict(short, 512) < 60 and m.predict(long, 512) > 190
    assert len(m.weights) == 4096
    scheduler = ProfileScheduler.__new__(ProfileScheduler)
    scheduler.reset_forecast()
    q = _Pending(None, long, 512)
    scheduler.initial[q] = scheduler.estimate(q)
    scheduler.baseline[q] = scheduler.forecast.remaining(512)
    q.output_ids = tuple(range(160))
    scheduler._progress([], SimpleNamespace(rows=[]), [q])
    assert scheduler.observations["rolling_abs"] == 96
    assert scheduler.observations["est_abs"] == 64
    assert scheduler.estimate(q) > 96
    assert not scheduler.baseline
    scheduler.reset_forecast()
    assert not scheduler.observations and scheduler.estimate(q) == 96


def test_contract_binding():
    plan = (ROOT / "docs/CONTRACT_PLAN.txt").read_text(encoding="utf-8")
    assert hashlib.sha256(plan.encode()).hexdigest() == PLAN
    assert len(NOTES) == len(REFERENCES) == 24
    for i, (note, prompt) in enumerate(NOTES):
        for tier in (128, 256, 512):
            text = question(290, i, tier)
            assert note in text and prompt in text
            assert not any(ref in text for ref in REFERENCES[i])
    block = [[i, 10 * i, 10, i + 1] for i in range(60)]
    tags = [r[2] for r in schedule(block, 0)]
    assert [tags.count(i) for i in range(4)] == [10, 10, 20, 20]


def test_http_and_route_guard():
    body, expected = table(8, 15)
    p = dict(rid=8, at=25, limit=0, ids=[], group=0, lookup=body, fields=expected)
    row = dict(rid=8, at=25, limit=0, generated=0, tokens=0, out=[], finish="lookup", record="{}")
    check_row(p, row, 15)
    with pytest.raises(ValueError):
        check_row(p, dict(row, finish="stop"), 15)
    assert output_hash([row]) != output_hash([dict(row, record="[]")])
    with pytest.raises(ValueError):
        check_row(dict(p, fields=[0, 0]), row, 15)


def test_strict_semantics_and_common_clock():
    gen = [1000, 0, 32, 1, None, None, 0.61, 0.60, 0.5, 0.49]
    lookup = [1, 0, 0, 0, 1, 1, None, None, None, None]
    assert classification(gen, 1) == "ok"
    assert classification(gen[:-1] + [0.5], 1) == "foil"
    assert classification(gen[:6] + [0.6, 0.6, 1, 0], 1) == "topic"
    assert classification(gen[:2] + [31] + gen[3:], 1) == "too_short"
    assert classification(gen[:2] + [512, 0] + gen[4:], 1) == "limit"
    with pytest.raises(ValueError):
        classification(gen, 0)
    with pytest.raises(ValueError):
        classification(gen[:2] + [512] + gen[3:], 1)
    with pytest.raises(ValueError):
        classification([float("nan")] + gen[1:], 1)
    plan = [(i, at, i, i, 55) for i, at in enumerate([59999, 59999, 59999, 59999])]
    records = [lookup, gen, gen, [9000] + gen[1:]]
    summary = summarize(
        [
            dict(at=59999, e2e_ms=r[0], lag_ms=0, generated=r[2], limit=512 if i else 0)
            for i, r in enumerate(records)
        ]
    )
    w, rows = window_stats(records, plan, summary)
    assert w["all"]["good"] == 3 and w["generation"]["good"] == 2
    assert w["long"]["ok"] == 1 and w["long"]["good"] == 0
    assert w["all"]["tok_s"] == w["generation"]["tok_s"]
    assert w["short"]["goodput"] == 1 / 68.999
    assert flow([dict(a=rows, b=rows)], "a", "b") == dict(both=2, gained=0, lost=0)
    with pytest.raises(ValueError):
        window_stats(records, plan, dict(summary, errors=1))


def test_fast_table_cannot_rescue_generation_failure():
    results = {a: {v: dict(n=100, ok=90, empty=0, p95=100, goodput=10) for v in VIEWS} for a in ARMS}
    primary = results["precise"]
    primary["all"].update(p95=80, goodput=11)
    d = decision([results] * 6, results, "precise")
    assert not d["passed"] and d["wins"]["all"] == list(range(6))
    assert "joint.generation" in d["unmet"]
    primary["generation"].update(p95=80, goodput=11)
    assert decision([results] * 6, results, "precise")["passed"]
    primary["short"]["ok"] = 49
    assert "floor.short" in decision([results] * 6, results, "precise")["unmet"]


def test_published_contract_evidence_and_review_sheet():
    data = json.loads(DEFAULT.read_bytes())
    result = verify(data)
    # Keep both the clock and the pooled rate independent of Python float sum.
    gen = result["arms"]["precise"]["generation"]
    assert gen["total_seconds"] == 367.122689
    assert gen["pooled_goodput"] == gen["good"] / 367.122689
    assert sum(w["base"]["all"]["n"] for w in result["windows"]) == 7984 // 4
    jobs = sample(data["windows"])
    assert Counter(t[4] for t in jobs) == {k: 12 for k in ARMS}
    assert Counter(t[6] for t in jobs) == {1: 16, 2: 16, 3: 16}
    assert Counter(t[5] for t in jobs) == {k: 2 for k in range(24)}
    assert render(data) == OUTPUT.read_text(encoding="utf-8")
    labels = json.loads(DEFAULT.with_name("contract_labels.json").read_bytes())
    assert len(compare(data, labels)) == 48
    with pytest.raises(ValueError, match="different outputs"):
        compare(data, dict(labels, binding="0" * 64))
    drift = json.loads(DRIFT.read_bytes())
    totals = check(drift, data)
    assert totals["identical"] + totals["forks"] == result["arms"]["profile"]["generation"]["n"]
    measured = data["windows"][0]["arms"]["profile"]
    measured["counters"]["est_n"] += 1
    with pytest.raises(ValueError, match="forecast coverage"):
        verify(data)


def test_corrupt_timing_rejected():
    data = json.loads(DEFAULT.read_bytes())
    row = data["windows"][0]["arms"]["base"]["records"][0]
    row[0] = row[1] - 1
    with pytest.raises(ValueError, match="time or type"):
        verify(data)
