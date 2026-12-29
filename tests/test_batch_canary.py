"""CPU tests of the batch canary and same-request latency accounting."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from scripts.batch_canary import cases, check, first_fork, requests
from scripts.factor_tail import timeline


def test_canary_accepts_only_bounded_inputs(tmp_path):
    f = tmp_path / "private.jsonl"
    assert len(cases(None)) == 12
    valid = '{"prompt":"test","max_tokens":10}'
    for bad in (
        "null",
        "{",
        "{}",
        '{"prompt":" ","max_tokens":1}',
        valid.replace("10", "true"),
        valid.replace("10", "513"),
        valid.replace("10", "-1"),
        valid.replace("10", "0"),
    ):
        f.write_text(valid + "\n" + bad, encoding="utf-8")
        with pytest.raises(ValueError, match="line 2"):
            cases(f)
    for length in (0, 1, 129):
        f.write_text((valid + "\n") * length, encoding="utf-8")
        with pytest.raises(ValueError, match="JSONL"):
            cases(f)
    f.write_text((valid + "\n") * 2, encoding="utf-8")
    assert cases(f) == [("test", 10)] * 2
    tok = SimpleNamespace(apply_chat_template=lambda *a, **kw: [1] * 2039)
    with pytest.raises(ValueError, match="Context budget"):
        requests(tok, cases(f))
    assert first_fork([1], [1, 2]) == 1
    assert first_fork([1, 2], [1, 5]) == 1
    assert first_fork([3], [3]) is None


def test_drift_is_per_request_and_can_end_at_stop():
    class Worker:
        trial = 0

        async def reset(self):
            self.trial += 1

        async def generate(self, req):
            if req.rid == 1:
                return [[1, 3], [1], [1, 5]][self.trial - 1]
            return [2]

    output = asyncio.run(check(Worker(), [SimpleNamespace(rid=i, limit=2) for i in range(9)]))
    assert output["exact_by_layout"] == {"reverse8": 8, "strided5": 8}
    assert output["exact_all"] == 8 and not output["passed"]
    assert output["differences"][0] == dict(
        layout="reverse8", line=2, first_token=1, serial_stopped=False, other_stopped=True
    )
    assert '"prompt"' not in json.dumps(output)


def test_canary_rejects_empty_or_invalid_generations():
    class Bad:
        async def reset(self):
            pass

        async def generate(self, req):
            return req.ids

    jobs = [SimpleNamespace(ids=[], limit=2), SimpleNamespace(ids=[2], limit=1)]
    assert not asyncio.run(check(Bad(), jobs))["passed"]
    for ids in ([151645], [151643], [-1], [151936], [2] * 3):
        jobs[0].ids = ids
        with pytest.raises(ValueError, match="line 1"):
            asyncio.run(check(Bad(), jobs))
    jobs[0].ids = [4]
    assert asyncio.run(check(Bad(), jobs))["passed"]


def test_latency_components_use_same_tail_cohort():
    # An HTTP reply ends exactly at 1s. The second job is sent at 1.01s.
    source = [[10, 0], [11, 10000000], [12, 15000000]]
    arm = {
        "worker_ms": [900, 1550, 490],
        "records": [[1005, 1000, 2, 1, 3, 50], [1700, 1600, 10, 60, 38, 89], [510, 500, 1, 1, 2, 40]],
    }
    r = timeline(source, arm)
    assert r["http_peak"] == 2 and r["http"][:3] == [0, 1, 0]
    assert r["tail_n"] == 1 and r["p95"] == 1700
    assert r["tail_mean_ms"] == dict(worker=1550, send_lag=10, http_overhead=40, audit=100, total=1700)
    arm["worker_ms"][1] = 1591
    with pytest.raises(ValueError, match="durations"):
        timeline(source, arm)
