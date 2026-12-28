"""Pair the six synthetic workloads and verify a shareable timing report offline.

Run via python -m scripts.report_open_loop. Private runs keep token IDs locally.
The public report holds only timing vectors, counts and digests. Per-token
agreement is calculated during export, not inferred from elapsed time.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from scripts.open_loop import CASES, SWEEP, WORKLOADS, arrivals, digest, percentile, summarize

DEFAULT = Path(__file__).resolve().parents[1] / "reports/perf/open_loop.json"
ARMS = ("stock", "graph", "vllm")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def compare(left, right):
    pairs = list(zip(left, right, strict=True))
    return {
        "exact": sum(a == b for a, b in pairs),
        "first": sum(a[0] == b[0] for a, b in pairs),
        "positions": sum(u == v for a, b in pairs for u, v in zip(a, b, strict=True)),
    }


def arm_names(case):
    if case in SWEEP:
        return ("graph", "vllm")
    return (*ARMS, "mixed") if case == "mixed" else ARMS


def export(trace_file, raw):
    traces = json.loads(trace_file.read_bytes())["traces"]
    data = {"versions": {}, "trials": [], "suite": "sweep" if traces[0]["case"] in SWEEP else "primary"}
    for trace in traces:
        case, seed = trace["case"], trace["seed"]
        rows = trace["prompts"]
        signature = digest(trace)
        n = len(rows)
        require(len({digest(r["ids"]) for r in rows}) == n, "Duplicate input")
        trial = {"case": case, "seed": seed, "count": n, "trace_hash": signature, "arms": {}}
        outputs = {}
        for name in arm_names(case):
            res = json.loads((raw / f"{name}-{case}-{seed}.json").read_bytes())
            require(
                (name, case, seed, signature) == (res["engine"], res["case"], res["seed"], res["trace_hash"]),
                "Unpaired run",
            )
            require(res["versions"] == data["versions"].setdefault(name, res["versions"]), "Version drift")
            actual = res["rows"]
            for prompt, row in zip(rows, actual, strict=True):
                require("error" not in row, "Worker error. Report failures separately, never drop them")
                require(
                    all(prompt.get(k) == row.get(k) for k in ("rid", "at", "limit", "expected")),
                    "Arrival mismatch",
                )
                require(
                    len(prompt["ids"]) == row["tokens"] and len(row["out"]) == row["limit"], "Length mismatch"
                )
            require(res["summary"] == summarize(actual), "Stale run summary")
            c = res["counters"]
            outputs[name] = [r["out"] for r in actual]
            arm = {
                "latency_ms": [r["e2e_ms"] for r in actual],
                "dispatch_lag_ms": [r["lag_ms"] for r in actual],
                "worker_ms": [r["worker_ms"] for r in actual],
                "summary": res["summary"],
                "outputs_hash": digest(outputs[name]),
            }
            if name == "vllm":
                arm["cached_tokens"] = c["cached_tokens"]
            else:
                counters = (
                    "prefix_cached_tokens",
                    "decode_iterations",
                    "refilled_sequences",
                    "graph_captures",
                    "graph_replays",
                    "queue_ms",
                    "static_fallbacks",
                    "sequences",
                )
                for k in counters:
                    arm[k] = c["ws_inference_" + k + "_total"]
            trial["arms"][name] = arm
        trial["inputs"] = sorted({len(r["ids"]) for r in rows})
        trial["agreement"] = {
            f"{a}_vs_{b}": compare(outputs[a], outputs[b])
            for a, b in [("graph", "vllm"), ("graph", "stock"), ("stock", "vllm")]
            if a in outputs and b in outputs
        }
        data["trials"].append(trial)
    return data


def verify_arm(name, a, case, seed, n):
    kind, rate, limit, _ = WORKLOADS[case]
    schedule = arrivals(kind, rate, n, seed)
    lat, lag, worker = a["latency_ms"], a["dispatch_lag_ms"], a["worker_ms"]
    require(all(len(values) == n for values in (lat, lag, worker)), "Incomplete trace")
    require(all(math.isfinite(t) and t >= 0 for v in (lat, lag, worker) for t in v), "Bad timing")
    require(
        all(t + 0.01 >= delay + w for t, delay, w in zip(lat, lag, worker, strict=True)), "Impossible timing"
    )
    seconds = max(at + t for at, t in zip(schedule, lat, strict=True)) / 1000
    tokens = sum(limit or (4, 28)[i % 2] for i in range(n))
    expected = {
        "requests": n,
        "errors": 0,
        "duration_s": round(seconds, 5),
        "p50_ms": percentile(lat, 50),
        "p95_ms": percentile(lat, 95),
        "max_ms": max(lat),
        "lag_p95_ms": percentile(lag, 95),
        "rps": round(n / seconds, 4),
        "output_tps": round(tokens / seconds, 3),
        "within_500_ms": sum(t <= 500 for t in lat),
    }
    if case.startswith("route"):
        expected["correct"] = a["summary"]["correct"]
        require(0 <= expected["correct"] <= n, "Invalid classification count")
    require(a["summary"] == expected, "Trial metrics disagree with timing vectors")
    if name != "vllm":
        require(a["sequences"] == n and a["static_fallbacks"] == 0, "Wrong inference path")
        require((a["graph_replays"] > 0) == (name == "graph"), "Graph path mismatch")
        require(a["graph_replays"] >= a["graph_captures"] >= 0, "Invalid replay count")
    return tokens


def verify(data):
    versions = data["versions"]
    require(data["suite"] in {"primary", "sweep"}, "Unknown suite")
    sweep = data["suite"] == "sweep"
    cases = SWEEP if sweep else CASES
    if sweep:
        require(versions["graph"]["fastapi"] == versions["vllm"]["fastapi"], "Web stack mismatch")
    require(
        all(len({v[k] for v in versions.values()}) == 1 for k in ("torch", "uvicorn", "triton")),
        "Stack mismatch",
    )
    result = {}
    for case in cases:
        trials = [t for t in data["trials"] if t["case"] == case]
        require(len({t["seed"] for t in trials}) == len(trials) >= 3, "Need three independent trials")
        require(len({t["trace_hash"] for t in trials}) == len(trials), "Repeated trace")
        counts = [t["count"] for t in trials]
        require(len(set(counts)) == 1 and counts[0] > 0, "Counts differ")
        result[case] = {"n": sum(counts), "arms": {}}
        for t in trials:
            n = t["count"]
            require(set(t["arms"]) == set(arm_names(case)), "Arm mismatch")
            expected_pairs = (
                {"graph_vs_vllm"} if sweep else {"graph_vs_vllm", "graph_vs_stock", "stock_vs_vllm"}
            )
            require(set(t["agreement"]) == expected_pairs, "Missing output comparison")
            for name, a in t["arms"].items():
                total = verify_arm(name, a, case, t["seed"], n)
            for pair, match in t["agreement"].items():
                left, right = pair.split("_vs_")
                equal = t["arms"][left]["outputs_hash"] == t["arms"][right]["outputs_hash"]
                require(0 <= match["exact"] <= match["first"] <= n, "Agreement out of range")
                require(match["first"] <= match["positions"] <= total, "Token counts out of range")
                require((match["exact"] == n) == equal == (match["positions"] == total), "Digest mismatch")
        for name in arm_names(case):
            entries = [t["arms"][name] for t in trials]
            stats = [e["summary"] for e in entries]
            agg = {
                k: statistics.median(s[k] for s in stats)
                for k in ("p50_ms", "p95_ms", "rps", "output_tps", "lag_p95_ms")
            }
            agg["worker_p95_ms"] = statistics.median(percentile(e["worker_ms"], 95) for e in entries)
            agg["within_500_ms"] = sum(s["within_500_ms"] for s in stats)
            if case.startswith("route"):
                agg["correct"] = sum(s["correct"] for s in stats)
            if name != "vllm":
                agg["mean_queue_ms"] = round(sum(a["queue_ms"] for a in entries) / sum(counts), 3)
                agg["graph_captures"] = sum(a["graph_captures"] for a in entries)
            result[case]["arms"][name] = agg
        result[case]["agreement"] = {
            pair: {k: sum(t["agreement"][pair][k] for t in trials) for k in ("exact", "first", "positions")}
            for pair in trials[0]["agreement"]
        }
        for metric in ("p50", "p95"):
            field = metric + "_ms"
            wins = sum(
                t["arms"]["graph"]["summary"][field] < t["arms"]["vllm"]["summary"][field] for t in trials
            )
            result[case][metric + "_wins_vs_vllm"] = wins
            if sweep:
                arms = result[case]["arms"]
                clean = all(a["correct"] == sum(counts) for a in arms.values())
                result[case][metric + "_gate"] = (
                    clean
                    and len(trials) == 6
                    and wins >= 5
                    and arms["graph"][field] < 0.95 * arms["vllm"][field]
                )
    require(all(t["case"] in cases for t in data["trials"]), "Unexpected workload")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--report", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if args.raw or args.trace:
        if not (args.raw and args.trace):
            parser.error("Specify both --raw and --trace")
        data = export(args.trace, args.raw)
        data["results"] = verify(data)
        with args.report.open("x", encoding="utf-8") as f:
            json.dump(data, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
            f.write("\n")
    else:
        data = json.loads(args.report.read_bytes())
        require(verify(data) == data["results"], "Aggregate mismatch")
    for case, s in data["results"].items():
        for name, a in s["arms"].items():
            print(case, name, a["p50_ms"], a["p95_ms"], a["rps"], a["output_tps"], a["within_500_ms"])
        print(case, "exact", s["agreement"]["graph_vs_vllm"]["exact"], "p95 wins", s["p95_wins_vs_vllm"])


if __name__ == "__main__":
    main()
