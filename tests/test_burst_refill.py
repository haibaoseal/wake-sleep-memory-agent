"""The admission override sees current requests only, with bounded overtakes."""

import json
from collections import Counter

import pytest

from scripts.natural_traces import ticket
from scripts.report_burst_refill import DEFAULT, DUPLICATES, verify
from scripts.report_natural import DEFAULT as PRIMARY
from src.api.bounded_refill import BoundedRefill
from src.api.inference import _Pending


def scheduler():
    q = BoundedRefill.__new__(BoundedRefill)
    q.skips = Counter()
    q.counts = Counter()
    return q


def test_skip_ceiling_and_queue_bound():
    q = scheduler()
    short = _Pending(None, [1], 128, arrival=0)
    jobs = [short] + [_Pending(None, [1], 512, arrival=i / 100) for i in range(16)]
    original = list(jobs)
    for _ in range(3):
        take, *jobs = q.prioritize(jobs, 1)
        assert take is not short
    take, *jobs = q.prioritize(jobs, 1)
    assert take is short and q.skips[short] == 3 and q.counts["protected"] == 1
    assert q.counts["moves"] == 3 and jobs == original[4:]
    result = q.prioritize([short] + jobs, 3)
    assert result[0] is short
    newcomers = [_Pending(None, [1], 128, arrival=0.1) for _ in range(6)]
    assert q.prioritize(newcomers + jobs, 1)[0] is newcomers[0]


def test_limit_priority_preserves_age_and_backend_boundaries():
    q = scheduler()
    a = _Pending(None, [1], 128, arrival=0)
    b = _Pending(None, [2], 512, arrival=2)
    assert q.prioritize([a, b], 1) == [a, b]
    b.arrival = 0.3
    b.backend = object()
    assert q.prioritize([a, b], 1) == [a, b]
    b.backend = None
    assert q.prioritize([a, b], 2) == [a, b]
    assert q.prioritize([a, b], 1) == [b, a]
    b.result.cancel()
    assert q.prioritize([a, b], 1) == [a, b]


def test_distinct_windows():
    data = json.loads(DEFAULT.read_bytes())
    primary = json.loads(PRIMARY.read_bytes())
    used = {x[0] for t in primary["trials"] for x in t["source"]}
    assert len(used) == 144 and used.isdisjoint(x[0] for t in data["trials"] for x in t["source"])
    assert verify(data) == data["summary"]
    assert data["summary"]["requests"] == 576
    assert all(a["n"] == 130 for a in data["summary"]["unique_jobs"].values())
    assert data["versions"]["base"] == primary["versions"]["base"]
    assert data["versions"]["early"] == primary["versions"]["staged"]
    docs = (DEFAULT.parents[2] / "docs/NATURAL.md").read_text(encoding="utf-8")
    for name, s in data["summary"]["results"]["stats"].items():
        assert f"| `{name}` | {s['p95_ms']:,.1f} | {s['output_tps']:,.1f} |" in docs
    data["trials"][0]["arms"]["early"]["counters"]["crossings"] = 500
    with pytest.raises(ValueError, match="overtake"):
        verify(data)


def test_new_ledgers_use_unique_job_ids():
    # The stand-in tokenizer keeps every generated record to cover even the
    # longest ledgers, independently of prompt truncation in the replay.
    for r in range(16):
        for topic in range(24):

            def ledger(legacy):
                lines = ticket(str.splitlines, r, topic, 512, 1024, legacy_ids=legacy)
                return [int(s.split(" / ")[0]) for s in lines if " / " in s and s[0].isdigit()]

            ids = ledger(False)
            assert len(ids) == len(set(ids)) == 97 and 101 + 24 * r + topic in ids
            if r < 6:
                assert ids == ledger(True)
    assert sum(map(len, DUPLICATES)) == 14
