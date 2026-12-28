"""Recompute serving claims from portable measurements. Python standard library only."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / "reports" / "perf"
METHODS = ["repeat", "gather_gqa", "dense_gqa", "per_head", "grouped", "gather_fold", "dense_fold"]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def audit(decode, prefix):
    require(decode["schema"] == "decode-audit-v1" and prefix["schema"] == "prefix-audit-v1", "schema")
    require(
        [decode[k] for k in ("heads", "kv_heads", "head_dim", "page", "warmup", "iterations", "sweep_mib")]
        == [12, 2, 128, 16, 20, 80, 96]
        and decode["dtype"] == "bf16",
        "decode configuration",
    )
    cases = decode["cases"]
    require([(c["batch"], c["length"]) for c in cases] == [(1, 128), (8, 2048), (16, 2048)], "shape coverage")
    for case in cases:
        runs = case["rounds"]
        require(len(runs) == 7 and len({r["seed"] for r in runs}) == 7, "seven inputs")
        for j, r in enumerate(runs):
            require(r["order"] == METHODS[j:] + METHODS[:j] and set(r["results"]) == set(METHODS), "balance")
            for v in r["results"].values():
                require(
                    0 < v["p50_us"] <= v["p95_us"] < math.inf and 0 <= v["extra_mib"] < math.inf, "timing"
                )
                require(0 <= v["max_abs_err"] <= 0.01, "oracle")
        require(
            case["median_us"] == {m: median(r["results"][m]["p50_us"] for r in runs) for m in METHODS},
            "medians",
        )
    times = cases[-1]["median_us"]
    pairs = prefix["pairs"]
    require(prefix["model"] == "Qwen2.5-1.5B-Instruct", "checkpoint")
    require([p["order"] for p in pairs] == ["AB", "BA", "BA", "AB"], "arm order")
    for pair in pairs:
        a, b = pair["A"], pair["B"]
        require(
            pair["changed_answers"]
            == a["prefix_queries"]
            == a["prefix_hits"]
            == a["prefix_cached_tokens"]
            == 0,
            "control or output mismatch",
        )
        require(
            b["prefix_queries"] == 64 and 0 < b["prefix_hits"] < 64 and b["cleared_idle_pages"] > 0,
            "empty start",
        )
        require(
            b["prefill_tokens"] + b["prefix_cached_tokens"] == a["prefill_tokens"]
            and b["prefill_tokens"] > 0,
            "token conservation",
        )
        for lv in (a, b):
            require(lv["concurrency"] == 16 and lv["exact_answers"] == lv["requests"] == 64, "requests")
            require(lv["static_fallbacks"] == 0 and lv["triton_decode_calls"] > 0, "backend")
            require(lv["elapsed_s"] > 0 and abs(lv["qps"] - 64 / lv["elapsed_s"]) < 0.007, "throughput")
            t = lv["http_ms"]
            require(0 < t["p50"] <= t["p95"] <= t["p99"] < math.inf, "latencies")
    qps = [median(p[k]["qps"] for p in pairs) for k in "AB"]
    p95 = [median(p[k]["http_ms"]["p95"] for p in pairs) for k in "AB"]
    return dict(
        p50_us=times,
        speedup_over_folded_gather=round(times["gather_fold"] / times["grouped"], 2),
        speedup_over_folded_dense=round(times["dense_fold"] / times["grouped"], 2),
        qps=qps,
        median_of_http_p95_ms=p95,
        paired_answers=sum(p["B"]["requests"] for p in pairs),
        throughput_gain_pct=round(100 * (qps[1] / qps[0] - 1), 1),
        p95_reduction_pct=round(100 * (1 - p95[1] / p95[0]), 1),
    )


def read(name):
    return json.loads((ROOT / f"{name}_audit.json").read_bytes())


if __name__ == "__main__":
    print(json.dumps(audit(read("decode"), read("prefix")), indent=2))
