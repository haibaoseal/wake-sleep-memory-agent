"""Verify open-arrival generation results, export timings without token IDs.

Trusted local logs contain input hashes and actual output IDs. The public
report verifies time arithmetic from vectors, not the provenance of responses.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median

from scripts.open_loop import GENERATION, WORKLOADS, arrivals, digest, percentile, summarize
from scripts.report_open_loop import compare, require

DEFAULT = Path(__file__).resolve().parents[1] / "reports/perf/generation.json"
ARMS = ("graph", "adaptive", "vllm")
STAGES = ("packed", "window", "joint")
BREAKDOWN = ("mixed", "saturation", "long", "ragged")
COUNTERS = (
    "forwards",
    "host_reads",
    "joint_forwards",
    "extra_steps",
    "waiting_prefixes",
    "discarded",
    "prefix_cached_tokens",
    "queue_ms",
    "graph_captures",
    "graph_replays",
    "sequences",
    "static_fallbacks",
    "refilled_sequences",
    "prefill_tokens",
    "partial_chunks",
)


def arms(case, breakdown):
    if case == "varied":
        return ("adaptive", "vllm", "verified", "suffix")
    if case not in BREAKDOWN:
        return ARMS
    return ARMS + ("verified", "suffix") + (STAGES if breakdown else ())


def export(trace_file, varied, folder):
    traces = json.loads(trace_file.read_bytes())["traces"] + json.loads(varied.read_bytes())["traces"]
    report = {"versions": {}, "trials": []}
    for t in traces:
        name, seed = t["case"], t["seed"]
        prompts = t["prompts"]
        require(len({digest(p["ids"]) for p in prompts}) == len(prompts), "Duplicate request")
        record = {
            "case": name,
            "seed": seed,
            "trace_hash": digest(t),
            "input_range": [min(len(p["ids"]) for p in prompts), max(len(p["ids"]) for p in prompts)],
            "limits": [p["limit"] for p in prompts],
            "arms": {},
        }
        outputs = {}
        variants = arms(name, seed < 4400)
        for variant in variants:
            data = json.loads((folder / f"{variant}-{name}-{seed}.json").read_bytes())
            require(
                (data["engine"], data["case"], data["seed"], data["trace_hash"])
                == (variant, name, seed, record["trace_hash"]),
                "Unpaired trace",
            )
            require(
                report["versions"].setdefault(variant, data["versions"]) == data["versions"], "Version drift"
            )
            rows = data["rows"]
            for r, p in zip(rows, prompts, strict=True):
                require("error" not in r, "Run failed. Report the abort and retain its logs.")
                require(
                    (r["at"], r["rid"], r["limit"], r["tokens"], len(r["out"]))
                    == (p["at"], p["rid"], p["limit"], len(p["ids"]), p["limit"]),
                    "Work mismatch",
                )
            require(summarize(rows) == data["summary"], "Stale trial summary")
            outputs[variant] = [r["out"] for r in rows]
            stats = {
                "latency_ms": [r["e2e_ms"] for r in rows],
                "lag_ms": [r["lag_ms"] for r in rows],
                "worker_ms": [r["worker_ms"] for r in rows],
                "summary": data["summary"],
                "output_hash": digest(outputs[variant]),
            }
            c = data["counters"]
            if variant in ("vllm", "suffix"):
                if variant == "suffix":
                    stats["histories"] = c["suffix_histories"]
                stats["cached"] = c["cached_tokens"]
            else:
                stats["counters"] = {k: c[f"ws_inference_{k}_total"] for k in COUNTERS}
                if variant == "verified":
                    stats["counters"].update({k: c[k] for k in ("draft_calls", "proposed", "accepted")})
            record["arms"][variant] = stats
        if "verified" in variants:
            record["verified_vs_suffix"] = compare(outputs["verified"], outputs["suffix"])
            record["verified_vs_vllm"] = compare(outputs["verified"], outputs["vllm"])
        record["agreement"] = {
            key: compare(outputs[key], outputs["adaptive"]) for key in variants if key != "adaptive"
        }
        report["trials"].append(record)
    return report


def check_arm(arm, entry, row):
    limits = row["limits"]
    n = len(limits)
    kind, rate, limit, shared = WORKLOADS[row["case"]]
    lower, upper = row["input_range"]
    if row["case"] == "ragged":
        require(71 <= lower <= upper <= 246, "Invalid ragged prompt lengths")
    elif row["case"] == "varied":
        require((lower, upper) == (38, 49), "Changed varied prompts")
    else:
        require(lower == upper == (598 if shared else 64), "Changed prompt lengths")
    if row["case"] != "ragged":
        require(limits == [limit or (4, 28)[i % 2] for i in range(n)], "Wrong output caps")
    else:
        require(set(limits) <= {8, 16, 24, 32, 48}, "Unexpected ragged output caps")
    starts = arrivals(kind, rate, n, row["seed"])
    lat = entry["latency_ms"]
    lag = entry["lag_ms"]
    worker = entry["worker_ms"]
    require(
        all(len(v) == n and all(math.isfinite(x) and x >= 0 for x in v) for v in (lat, lag, worker)),
        "Bad timing",
    )
    require(
        all(d + w <= lapse + 0.01 for d, w, lapse in zip(lag, worker, lat, strict=True)),
        "Worker exceeds elapsed",
    )
    elapsed = max(a + b for a, b in zip(starts, lat, strict=True)) / 1000
    expected = dict(
        requests=n,
        errors=0,
        p50_ms=percentile(lat, 50),
        p95_ms=percentile(lat, 95),
        max_ms=max(lat),
        duration_s=round(elapsed, 5),
        lag_p95_ms=percentile(lag, 95),
        rps=round(n / elapsed, 4),
        output_tps=round(sum(limits) / elapsed, 3),
        within_500_ms=sum(x <= 500 for x in lat),
    )
    require(entry["summary"] == expected, "Timing and summary disagree")
    if arm in ("vllm", "suffix"):
        if arm == "suffix":
            require(entry["histories"] == n, "Wrong number of suffix histories")
        require(0 <= entry["cached"] <= upper * n, "Invalid reference prefix reuse")
    else:
        c = entry["counters"]
        require(c["sequences"] == n and not c["discarded"] and not c["static_fallbacks"], "Wrong worker path")
        require(
            set(c)
            == set(COUNTERS) | ({"draft_calls", "accepted", "proposed"} if arm == "verified" else set()),
            "Missing counters",
        )
        require(all(math.isfinite(x) and x >= 0 for x in c.values()), "Invalid counter")
        require(
            c["joint_forwards"] <= c["forwards"] and c["graph_captures"] <= c["graph_replays"],
            "Bad launch counts",
        )
        if arm == "verified":
            require(
                c["draft_calls"] <= c["forwards"]
                and 0 <= c["accepted"] <= c["proposed"] <= 24 * c["draft_calls"],
                "Invalid speculation",
            )
        if arm != "graph":
            require(
                c["graph_replays"] == c["forwards"] == c["host_reads"] + c["extra_steps"],
                "Unaccounted replay",
            )
            require(
                c["forwards"] > 0 and c["host_reads"] > 0 and c["forwards"] <= 4 * c["host_reads"],
                "Invalid launch count",
            )
            if arm == "packed":
                require(not c["extra_steps"], "Window enabled in control")
            if arm in ("packed", "window"):
                require(not c["joint_forwards"], "Joint steps in split control")


def summarize_arm(entries):
    out = {
        k: round(median(e["summary"][k] for e in entries), 6)
        for k in ("p50_ms", "p95_ms", "output_tps", "rps", "duration_s")
    }
    out["worker_p95_ms"] = median(percentile(e["worker_ms"], 95) for e in entries)
    out["max_dispatch_p95_ms"] = max(e["summary"]["lag_p95_ms"] for e in entries)
    out["within_500_ms"] = sum(e["summary"]["within_500_ms"] for e in entries)
    if "counters" in entries[0]:
        counters = [e["counters"] for e in entries]
        for k in (
            "forwards",
            "host_reads",
            "joint_forwards",
            "extra_steps",
            "graph_captures",
            "waiting_prefixes",
            "refilled_sequences",
            "prefix_cached_tokens",
            "prefill_tokens",
        ):
            out[k] = int(sum(c[k] for c in counters))
        if "proposed" in counters[0]:
            for key in ("draft_calls", "proposed", "accepted"):
                out[key] = int(sum(c[key] for c in counters))
        out["mean_queue_ms"] = round(
            math.fsum(c["queue_ms"] for c in counters) / sum(c["sequences"] for c in counters), 3
        )
    return out


def matchup(trials, summary, candidate, metric, sign, reference="vllm"):
    wins = sum(
        sign * (t["arms"][candidate]["summary"][metric] - t["arms"][reference]["summary"][metric]) > 0
        for t in trials
    )
    change = sign * (summary[candidate][metric] / summary[reference][metric] - 1)
    return {
        "wins": wins,
        "improvement_pct": round(100 * change, 3),
        "gate": wins >= 5 and change > 0.05,
    }


def verify_agreement(t, match, a, b):
    total = sum(t["limits"])
    require(
        0 <= match["exact"] <= match["first"] <= 48
        and match["first"] <= match["positions"] <= total - (48 - match["first"]),
        "Bad match counts",
    )
    require(
        (match["exact"] == 48)
        == (t["arms"][a]["output_hash"] == t["arms"][b]["output_hash"])
        == (match["positions"] == total),
        "Output digest mismatch",
    )


def verify(data):
    versions = data["versions"]
    require(set(versions) == set(ARMS + STAGES + ("verified", "suffix")), "Missing variant")
    for pkg in ("torch", "triton", "fastapi", "uvicorn"):
        require(len({v[pkg] for v in versions.values()}) == 1, "Unmatched stack")
    require(versions["vllm"]["vllm"] == "0.23.0", "Unexpected reference")
    require(versions["suffix"] == versions["vllm"], "Mismatched vLLM builds")
    results = {}
    rows = data["trials"]
    require(len(rows) == 6 * (len(GENERATION) + 1), "Missing or duplicated trial")
    require(len({t["trace_hash"] for t in rows}) == len(rows), "Duplicate trace")
    for index, case in enumerate((*GENERATION, "varied")):
        trials = sorted((t for t in rows if t["case"] == case), key=lambda t: t["seed"])
        first = 5101 if case == "varied" else 4101 + index
        require([t["seed"] for t in trials] == [first + 100 * i for i in range(6)], "Seed coverage")
        for i, t in enumerate(trials):
            names = arms(case, i < 3)
            require(len(t["limits"]) == 48 and set(t["arms"]) == set(names), "Incomplete trial")
            require(set(t["agreement"]) == set(names) - {"adaptive"}, "Missing agreement")
            for arm in names:
                check_arm(arm, t["arms"][arm], t)
                if arm != "adaptive":
                    verify_agreement(t, t["agreement"][arm], arm, "adaptive")
            if "verified" in names:
                verify_agreement(t, t["verified_vs_suffix"], "verified", "suffix")
                verify_agreement(t, t["verified_vs_vllm"], "verified", "vllm")
        main = arms(case, False)
        summary = {arm: summarize_arm([t["arms"][arm] for t in trials]) for arm in main}
        for metric, sign in (("p95_ms", -1), ("output_tps", 1)):
            summary[metric + "_vs_vllm"] = matchup(trials, summary, "adaptive", metric, sign)
            if "verified" in main:
                summary["verified_" + metric + "_vs_suffix"] = matchup(
                    trials, summary, "verified", metric, sign, "suffix"
                )
                summary["verified_" + metric + "_vs_vllm"] = matchup(
                    trials, summary, "verified", metric, sign
                )
        summary["agreement"] = {
            a: {k: sum(t["agreement"][a][k] for t in trials) for k in ("exact", "first", "positions")}
            for a in main
            if a != "adaptive"
        }
        if "verified" in main:
            summary["verified_vs_suffix"] = {
                k: sum(t["verified_vs_suffix"][k] for t in trials) for k in ("exact", "first", "positions")
            }
            summary["verified_vs_vllm"] = {
                k: sum(t["verified_vs_vllm"][k] for t in trials) for k in ("exact", "first", "positions")
            }
        summary["output_tokens"] = sum(sum(t["limits"]) for t in trials)
        if case in BREAKDOWN:
            summary["first_three"] = {
                a: summarize_arm([t["arms"][a] for t in trials[:3]]) for a in ("graph", *STAGES, "adaptive")
            }
        results[case] = summary
    return results


def verify_checks(data, checks):
    """Tie the independent teacher-forcing probes to the actual worker outputs."""
    samples = checks["sampling"]
    require([s["batch"] for s in samples] == [1, 4, 8], "Missing batch")
    for sample in samples:
        require(0 <= sample["max_logprob_error"] < 3e-5, "Confidence drift")
        for k in ("torch", "triton"):
            times = sample["us"][k]
            require(len(times) == 8 and all(math.isfinite(x) and x > 0 for x in times), "Missing timings")
            require(median(times) == sample["median_us"][k], "Sampler median drift")
    index = {t["case"]: t for t in data["trials"] if t["seed"] < 4200 or t["seed"] == 5101}
    expected = {
        (case, arm)
        for case, t in index.items()
        for arm in t["arms"]
        if arm in ("adaptive", "verified", "vllm")
    }
    scores = checks["scores"]
    require(
        len(scores) == len(expected) and {(t["case"], t["engine"]) for t in scores} == expected,
        "Missing teacher probes",
    )
    for probe in scores:
        trial = index[probe["case"]]
        require(
            (probe["seed"], probe["trace_hash"], probe["output_hash"])
            == (trial["seed"], trial["trace_hash"], trial["arms"][probe["engine"]]["output_hash"]),
            "Mismatched teacher probe",
        )
        require(probe["rows"] == 8 and sum(trial["limits"][:8]) == probe["tokens"], "Sampling count drift")
        require(
            0 <= probe["argmax"] <= probe["including_ties"] <= probe["within_half_logit"] <= probe["tokens"]
            and 0 <= probe["max_logit_gap"] < math.inf,
            "Invalid teacher counts",
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace", type=Path)
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--varied", type=Path)
    ap.add_argument("--report", type=Path, default=DEFAULT)
    args = ap.parse_args()
    if args.trace or args.raw or args.varied:
        if not (args.trace and args.raw and args.varied):
            ap.error("Provide --trace, --varied and --raw")
        data = export(args.trace, args.varied, args.raw)
        data["results"] = verify(data)
        with args.report.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
            f.write("\n")
    else:
        data = json.loads(args.report.read_bytes())
        require(verify(data) == data["results"], "Aggregate drift")
        verify_checks(data, json.loads(args.report.with_name("generation_checks.json").read_bytes()))
    for case, r in data["results"].items():
        print(
            case,
            [(k, r[k]["p95_ms"], r[k]["output_tps"]) for k in arms(case, False)],
            "wins",
            r["p95_ms_vs_vllm"]["wins"],
            r["output_tps_vs_vllm"]["wins"],
        )


if __name__ == "__main__":
    main()
