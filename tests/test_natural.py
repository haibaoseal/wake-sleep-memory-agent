"""Boundary checks for real arrival timing, EOS commit and delayed assistant KV."""

import json
from collections import Counter
from types import SimpleNamespace

import pytest

from scripts.audit_natural import chunks, exact_number
from scripts.inventory_diagnostic import REPORT, classify
from scripts.inventory_diagnostic import summarize as inventory_summary
from scripts.natural_traces import cap_list, peak, schedule, ticks
from scripts.open_loop import summarize
from scripts.report_natural import ARMS, CASES, DEFAULT, contrast, verify
from src.wake_engine.horizon import Horizon
from src.wake_engine.neural_draft import NeuralDraft, _accept_kernel
from src.wake_engine.paged_kv import BlockTable, PagePool
from src.wake_engine.triton_paged_attn import triton_available


def test_timing_counts_visible_tokens_and_pressures():
    rows = [
        dict(at=0, limit=512, generated=5, lag_ms=3, e2e_ms=100),
        dict(at=50, limit=128, generated=9, lag_ms=2, e2e_ms=150),
    ]
    s = summarize(rows)
    assert s["output_tps"] == 70 and s["rps"] == 10
    assert ticks("2023-11-17 00:00:00.0000000") - ticks("2023-11-16 23:59:59.9999999") == 1
    assert peak([0, 1, 3999999, 4000000]) == 3
    window = [[i, i * i * 10, 100, 1] for i in range(24)]
    assert cap_list(window) == [128] * 8 + [256] * 8 + [512] * 8
    direct, smoothed = [schedule(name, window) for name in ("azure", "paced")]
    assert direct[-1] == smoothed[-1] and direct[1] != smoothed[1]


def test_exact_field_and_untruncated_chunks():
    assert exact_number(" 38\nUse three separate shifts", 38)
    for result in ("", "  ", "The answer is 38", "4\n38", "38.0", "38 more"):
        assert not exact_number(result, 38)
    assert list(chunks(list(range(8)), 4, 1)) == [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7]]
    assert list(chunks([1, 2, 3, 4], 4)) == [[1, 2, 3, 4]]
    with pytest.raises(ValueError):
        list(chunks([0], 1, 1))


@pytest.mark.parametrize("compact", [False, True])
def test_staging_uses_only_committed_pages_and_one_packet(compact):
    assistant = NeuralDraft.__new__(NeuralDraft)
    assistant.staged = True
    assistant.compact = compact
    assistant.policy = Horizon(fixed=True)
    pool = PagePool(2048, 16)
    assistant.pool = pool
    jobs = []

    def replay(packet, j):
        jobs.append((packet[0].size, j))
        return None, 0

    assistant.runner = SimpleNamespace(replay_packet=replay)
    rows = [SimpleNamespace(table=BlockTable(), prompt=[i] * 700, output=[], draft_upto=0) for i in (2, 3)]
    for row in rows:
        pool.extend(row.table, 700)
    before = pool.used
    assistant.stage_backlog(rows, pool, 1024)
    assert [r.draft_upto for r in rows] == [700, 324]
    assert [r.table.length for r in rows] == [700, 700] and before == pool.used
    assistant.stage_backlog(rows, pool, 1024)
    assert jobs == [(1024, 3)] and assistant.policy.counts["staged_tokens"] == 1024
    assistant.configure_stops({151645, 151643})
    assert assistant.stops == (151643, 151645)
    with pytest.raises(ValueError):
        assistant.configure_stops({1, 2, 3})


@pytest.mark.skipif(not triton_available(), reason="CUDA + Triton")
def test_target_stop_only_before_first_mismatch():
    import torch

    proposal = [[1, 2], [1, 20], [1, 2], [20, 2], [1, 2], [1, 2]]
    target = [[20, 2, 3], [1, 20, 3], [1, 2, 21], [4, 20, 3], [1, 5, 20], [1, 2, 3]]
    ids = torch.tensor([r + [0] for r in proposal], device="cuda", dtype=torch.int32)
    scores = torch.tensor([[t, -0.1] for r in target for t in r], device="cuda")
    limits = torch.tensor([5, 5, 5, 5, 5, 1], device="cuda", dtype=torch.int32)
    out = torch.empty((6, 10), device="cuda", dtype=torch.float32)
    _accept_kernel()[(6,)](ids, scores, limits, out, 2, 20, 21, num_warps=1)
    for rec, tokens in zip(out.tolist(), [[20], [1, 20], [1, 2, 21], [4], [1, 5], [1]], strict=True):
        assert rec[0] == len(tokens) and rec[2::2] == tokens + [-1] * (4 - len(tokens))


@pytest.mark.skipif(not triton_available(), reason="CUDA + Triton")
def test_gpu_resume_after_oversized_prefill_and_eos_slot_reuse(tmp_path):
    from test_triton_and_prefix_cache import _build_tiny_qwen

    from src.wake_engine.continuous import ContinuousDecoder

    target, draft = [
        _build_tiny_qwen(tmp_path / key, device="cuda", dtype_str="bfloat16") for key in ("main", "draft")
    ]
    target.model.generation_config.eos_token_id = [0, 4]
    policy = Horizon(fixed=True)
    assistant = NeuralDraft(draft.model, policy, staged=True)
    pool = PagePool(2048, 16)
    decoder = ContinuousDecoder(target, pool, 256, "triton", True, "adaptive", assistant=assistant)
    for token in (2, 3):
        answers = []
        decoder.step([([token] * 360, 30), ([4] * 320, 42)])
        answers.extend(decoder.completed_ids.values())
        while decoder.rows:
            decoder.step([])
            answers.extend(decoder.completed_ids.values())
        assert sorted(answers) == [(), (token,) * 30]
        assert not pool.used and not pool.cached_pages
    assert policy.counts["staged_calls"] >= 2 and policy.counts["accepted"] > 0
    decoder.close()
    assistant.purge()


def test_metrics_reject_gaming_by_truncation():
    ref = dict(
        requests=100,
        p95_ms=100,
        output_tps=500,
        rps=10,
        tokens=2000,
        capped=10,
        similarity=0.90,
        topics=95,
        numbers=90,
    )
    fast = dict(ref, p95_ms=80, output_tps=600, tokens=1550, capped=25, numbers=75)
    c = contrast(fast, ref, "azure")["checks"]
    assert c["p95"] and c["throughput"] and not c["volume"] and not c["caps"] and not c["number"]


def test_natural_bundle_and_doc():
    data = json.loads(DEFAULT.read_bytes())
    meta = verify(data)
    assert meta == data["summary"] and meta["requests"] == 2160
    text = (DEFAULT.parents[2] / "docs/NATURAL.md").read_text(encoding="utf-8")
    for arm in ARMS:
        cells = [meta["results"][case]["stats"][arm] for case in CASES]
        numbers = [f"{e['p95_ms']:,.1f} / {e['output_tps']:,.1f}" for e in cells]
        assert f"| `{arm}` | " + " | ".join(numbers) + " |" in text
    assert "Overall gate — " + ("pass" if meta["quality_and_timing"] else "miss") in text


@pytest.mark.parametrize(
    "change,error",
    [
        ("length", "termination"),
        ("timing", "timing statistics"),
        ("arrival", "arrival schedule"),
        ("pair", "score pairing"),
        ("input", "changed paired inputs"),
        ("cache", "prefix reuse"),
        ("empty", "termination"),
        ("judge", "similarity"),
        ("stage", "staging"),
    ],
)
def test_natural_report_rejects_tampering(change, error):
    data = json.loads(DEFAULT.read_bytes())
    t = data["trials"][2]
    e = t["arms"]["staged"]
    if change == "length":
        e["records"][0]["generated"] = 513
    if change == "empty":
        e["records"][0]["generated"] = 0
    if change == "timing":
        e["records"][0]["e2e_ms"] += 90000
    if change == "arrival":
        t["at"][3] += 10
    if change == "input":
        t["inputs"].reverse()
    if change == "pair":
        e["scores"]["output_hash"] = "0" * 64
    if change == "cache":
        t["arms"]["base"]["counters"]["cached_tokens"] = 1
    if change == "judge":
        e["scores"]["values"][0]["sim"][0] = 2
    if change == "stage":
        e["counters"]["staged_tokens"] = 1000000000
    with pytest.raises(ValueError, match=error):
        verify(data)


def test_secondary_numbers_preserve_ambiguity():
    assert classify("For job 106, there are 15 units still available", 105, 15) == "reserved"
    assert classify("可用数量为：100 - 30 = 70", 100, 30) == "correct"
    assert classify("91 - 50 = 82", 100, 30) == "unknown"
    assert classify("Available: 88. Available: 41.", 100, 30) == "unknown"
    assert classify("A" * 384 + " 100 - 30 = 70", 100, 30) == "unknown"
    primary = json.loads(DEFAULT.read_bytes())
    data = json.loads(REPORT.read_bytes())
    assert inventory_summary(primary, data["trials"]) == data["summary"]
    next(iter(data["trials"].values()))["output_hash"] = "a" * 64
    with pytest.raises((ValueError, AssertionError), match="mismatched inventory"):
        inventory_summary(primary, data["trials"])


def test_essay_support_pairing():
    pairs = Counter()
    trials = json.loads(DEFAULT.read_bytes())["trials"]
    for t in trials:
        if t["case"] != "essay":
            continue

        def decisions(arm):
            return [a >= 0.5 and b < 0.5 for q in t["arms"][arm]["scores"]["values"] for a, b in [q["nli"]]]

        pairs.update(zip(decisions("staged"), decisions("base"), strict=True))
    assert pairs == {(True, True): 60, (False, True): 31, (True, False): 15, (False, False): 38}
