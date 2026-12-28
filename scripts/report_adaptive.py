"""Recompute adaptive drafting experiments, preserving every paired trial."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from scripts.adaptive_traces import CASES, schedule
from scripts.open_loop import digest, percentile, summarize
from scripts.report_generation import COUNTERS, matchup, summarize_arm
from scripts.report_open_loop import compare, require

DEFAULT = Path(__file__).resolve().parents[1] / "reports/perf/adaptive.json"
CONTROLLERS = ("dynamic", "private", "always7", "spare")
SPARE = ("spare_calls", "spare_proposed", "spare_accepted", "spare_slots", "spare_us", "spare_rows")
WAKE = ("adaptive", "verified", *CONTROLLERS)
REFERENCES = ("vllm", "suffix", "suffix7")
ENGINES = (*WAKE, *REFERENCES)
CTRL = tuple(
    "ctrl_" + k
    for k in (
        "choices",
        "busy",
        "busy_verify",
        "empty",
        "bypass",
        "probes",
        "decode_steps",
        "decode_us",
        "verify_us",
        "decode_samples",
        "verify_samples",
        "cold_calls",
        "evaluated",
        "selected_rows",
        "active_rows",
        "queue_peak_events",
        *(f"depth_{i}" for i in range(8)),
    )
)


def export(path, raw):
    traces = json.loads(path.read_bytes())["traces"]
    data = {"versions": {}, "trials": []}
    for t in traces:
        case, seed = t["case"], t["seed"]
        prompts = t["prompts"]
        keys = [digest(p["ids"]) for p in prompts]
        require(len(keys) == len(set(keys)), "duplicate input in a trace")
        row = {
            "case": case,
            "seed": seed,
            "trace_hash": digest(t),
            "input_hashes": keys,
            "input_lens": [len(p["ids"]) for p in prompts],
            "limits": [p["limit"] for p in prompts],
            "arms": {},
        }
        outputs = {}
        for arm in ENGINES:
            result = json.loads((raw / f"{arm}-{case}-{seed}.json").read_bytes())
            require(
                (arm, case, seed, digest(t))
                == tuple(result[k] for k in ("engine", "case", "seed", "trace_hash")),
                "unpaired logs",
            )
            require(
                data["versions"].setdefault(arm, result["versions"]) == result["versions"], "version drift"
            )
            requests = result["rows"]
            for p, r in zip(prompts, requests, strict=True):
                require(
                    "error" not in r and r["rid"] == p["rid"] and r["at"] == p["at"],
                    "failed or unmatched request",
                )
                require(
                    r["tokens"] == len(p["ids"]) and r["limit"] == p["limit"] == len(r["out"]),
                    "work mismatch",
                )
                require(all(type(tid) is int and 0 <= tid < 151936 for tid in r["out"]), "invalid token")
            require(result["summary"] == summarize(requests), "summary drift")
            outputs[arm] = [r["out"] for r in requests]
            entry = {
                "summary": result["summary"],
                "output_hash": digest(outputs[arm]),
                "latency_ms": [r["e2e_ms"] for r in requests],
                "worker_ms": [r["worker_ms"] for r in requests],
                "lag_ms": [r["lag_ms"] for r in requests],
            }
            c = result["counters"]
            if arm in WAKE:
                counters = {k: c[f"ws_inference_{k}_total"] for k in COUNTERS}
                if arm != "adaptive":
                    counters.update({k: c[k] for k in ("draft_calls", "accepted", "proposed")})
                if arm in CONTROLLERS:
                    counters.update({k: c[k] for k in CTRL})
                if arm == "spare":
                    counters.update({k: c[k] for k in SPARE})
                entry["counters"] = counters
            else:
                entry["cached"] = c["cached_tokens"]
                if arm != "vllm":
                    entry["histories"] = c["suffix_histories"]
            row["arms"][arm] = entry
        row["agreement"] = {a: compare(outputs["dynamic"], outputs[a]) for a in ENGINES if a != "dynamic"}
        data["trials"].append(row)
    return data


def validate_entry(t, arm):
    e = t["arms"][arm]
    starts = schedule(t["case"], t["seed"])
    n = len(starts)
    values = e["latency_ms"]
    lag = e["lag_ms"]
    worker = e["worker_ms"]
    require(
        all(len(v) == n and all(math.isfinite(x) and x >= 0 for x in v) for v in (values, lag, worker)),
        "bad timing",
    )
    require(
        all(w + delay <= dt + 0.01 for w, delay, dt in zip(worker, lag, values, strict=True)),
        "impossible timing",
    )
    rows = [
        {"at": at, "e2e_ms": v, "lag_ms": d, "limit": limit}
        for at, v, d, limit in zip(starts, values, lag, t["limits"], strict=True)
    ]
    require(summarize(rows) == e["summary"], "timing drift")
    if arm in REFERENCES:
        require(0 <= e["cached"] <= sum(t["input_lens"]), "cache count")
        if arm != "vllm":
            require(e["histories"] == n, "suffix histories")
        return
    c = e["counters"]
    require(all(math.isfinite(x) and x >= 0 for x in c.values()), "bad counter")
    require(all(int(x) == x for k, x in c.items() if k != "queue_ms"), "fractional event")
    require(c["sequences"] == n and not c["static_fallbacks"] and not c["discarded"], "path drift")
    require(
        0 < c["forwards"] == c["graph_replays"] == c["extra_steps"] + c["host_reads"] <= 4 * c["host_reads"],
        "launch mismatch",
    )
    if arm == "adaptive":
        require(set(c) == set(COUNTERS), "unexpected drafts")
        return
    cap = 3 if arm == "verified" else 7
    calls = c["draft_calls"]
    require(
        calls <= c["forwards"]
        and calls <= c["proposed"] <= calls * 8 * cap
        and c["accepted"] <= min(c["proposed"], sum(t["limits"]) - n),
        "impossible draft counts",
    )
    if arm not in CONTROLLERS:
        return
    if arm == "spare":
        require(c["spare_calls"] <= min(calls, c["joint_forwards"]), "joint count")
        require(
            c["spare_calls"]
            <= c["spare_rows"]
            <= c["spare_proposed"]
            <= c["spare_slots"]
            <= 15 * c["spare_calls"],
            "spare slot overflow",
        )
        require(c["spare_accepted"] <= min(c["spare_proposed"], c["accepted"]), "bad spare acceptance")
        calls -= c["spare_calls"]
    choices = c["ctrl_choices"]
    depth = [c[f"ctrl_depth_{i}"] for i in range(8)]
    require(
        choices
        == calls + c["ctrl_empty"] + c["ctrl_bypass"]
        == c["ctrl_cold_calls"] + c["ctrl_verify_samples"] + c["ctrl_decode_samples"],
        "decision accounting",
    )
    require(
        c["ctrl_verify_samples"] <= calls
        and c["ctrl_queue_peak_events"] <= c["ctrl_busy"] <= choices
        and c["ctrl_busy_verify"] <= min(c["ctrl_busy"], calls),
        "pressure accounting",
    )
    require(
        sum(depth) == c["ctrl_active_rows"]
        and choices <= sum(depth) <= 8 * choices
        and sum(depth[1:]) == c["ctrl_selected_rows"],
        "row accounting",
    )
    require(
        sum(i * v for i, v in enumerate(depth)) + c.get("spare_proposed", 0) == c["proposed"],
        "depth accounting",
    )
    require(
        c["accepted"]
        <= c["ctrl_evaluated"]
        <= min(c["proposed"], c["accepted"] + sum(depth[1:]) + c.get("spare_rows", 0)),
        "censoring error",
    )
    if arm == "always7":
        require(not c["ctrl_bypass"] and not c["ctrl_probes"], "unexpected gating")


def aggregate(trials, arm):
    entries = [t["arms"][arm] for t in trials]
    result = summarize_arm(entries)
    result["worst_trial_p95_ms"] = max(e["summary"]["p95_ms"] for e in entries)
    if trials[0]["case"] == "shift":
        result["phase_p95_ms"] = [
            median(percentile(e["latency_ms"][i : i + 32], 95) for e in entries) for i in (0, 32)
        ]
    if arm in CONTROLLERS:
        sums = {k: int(sum(e["counters"][k] for e in entries)) for k in CTRL}
        result.update(sums)
        if arm == "spare":
            result.update({k: int(sum(e["counters"][k] for e in entries)) for k in SPARE})
        for key, den in (("decode", "decode_steps"), ("verify", "verify_samples")):
            n = sums["ctrl_" + den]
            result["mean_" + key + "_ms"] = round(sums["ctrl_" + key + "_us"] / 1000 / n, 4) if n else None
    return result


def joint_wins(trials, candidate, references):
    """Count simultaneous improvements on the same trace, including across controls."""
    wins = 0
    for trial in trials:
        arms = trial["arms"]
        s = arms[candidate]["summary"]
        if all(
            s["p95_ms"] < arms[r]["summary"]["p95_ms"] and s["output_tps"] > arms[r]["summary"]["output_tps"]
            for r in references
        ):
            wins += 1
    return wins


def verify(data):
    rows = data["trials"]
    versions = data["versions"]
    require(set(versions) == set(ENGINES) and len(rows) == 24, "incomplete experiment")
    require(len({t["trace_hash"] for t in rows}) == 24, "duplicate record")
    for pkg in ("torch", "triton", "uvicorn", "fastapi"):
        require(len({v[pkg] for v in versions.values()}) == 1, "stack mismatch")
    require(
        all(versions[a] == versions["vllm"] for a in REFERENCES) and versions["vllm"]["vllm"] == "0.23.0",
        "reference drift",
    )
    require(all(versions[a] == versions["dynamic"] for a in WAKE), "wake drift")
    results = {}
    for idx, case in enumerate(CASES):
        trials = sorted((t for t in rows if t["case"] == case), key=lambda t: t["seed"])
        require([t["seed"] for t in trials] == [7101 + 100 * i + idx for i in range(6)], "seed coverage")
        distinct = set()
        for t in trials:
            n = 64 if case == "shift" else 48
            limits = [32] * 32 + [64] * 32 if case == "shift" else [32 if case == "saturation" else 64] * 48
            require(t["limits"] == limits and len(t["input_lens"]) == n, "changed limits")
            require(len(t["input_hashes"]) == len(set(t["input_hashes"])) == n, "unmatched prompts")
            distinct.update(t["input_hashes"])
            require(
                all(
                    1 <= length <= 2048 - limit for length, limit in zip(t["input_lens"], limits, strict=True)
                ),
                "invalid lengths",
            )
            require(
                set(t["arms"]) == set(ENGINES) and set(t["agreement"]) == set(ENGINES) - {"dynamic"},
                "missing engine",
            )
            for arm in ENGINES:
                validate_entry(t, arm)
                if arm == "dynamic":
                    continue
                m = t["agreement"][arm]
                require(
                    0 <= m["exact"] <= m["first"] <= n
                    and m["first"] <= m["positions"] <= sum(limits) - (n - m["first"]),
                    "agreement counts",
                )
                require(
                    (m["exact"] == n)
                    == (t["arms"][arm]["output_hash"] == t["arms"]["dynamic"]["output_hash"])
                    == (m["positions"] == sum(limits)),
                    "output drift",
                )
        require(len(distinct) == dict(varied=48, fresh=288, saturation=288, shift=240)[case], "cohort drift")
        summary = {a: aggregate(trials, a) for a in ENGINES}
        summary["distinct_prompts"] = len(distinct)
        summary["agreement"] = {
            a: {k: sum(t["agreement"][a][k] for t in trials) for k in ("exact", "positions", "first")}
            for a in ENGINES
            if a != "dynamic"
        }
        summary["output_tokens"] = sum(sum(t["limits"]) for t in trials)
        summary["comparisons"] = {}
        summary["same_trace_wins"] = {}
        for a in ("dynamic", "private", "spare"):
            summary["same_trace_wins"][a] = {
                **{r: joint_wins(trials, a, (r,)) for r in REFERENCES},
                "all_three": joint_wins(trials, a, REFERENCES),
            }
            comparisons = summary["comparisons"][a] = {}
            for ref in (*REFERENCES, "adaptive", "always7", "verified", "dynamic"):
                if ref == a:
                    continue
                comparisons[ref] = {
                    k: matchup(trials, summary, a, k, sign, ref)
                    for k, sign in (("p95_ms", -1), ("output_tps", 1))
                }
        results[case] = summary
    return results


def check_scores(data):
    probes = data["scores"]
    index = {t["seed"]: t for t in data["trials"] if t["seed"] < 7200}
    expected = {(seed, a) for seed in index for a in ENGINES}
    require(
        len(probes) == len(expected) and {(p["seed"], p["engine"]) for p in probes} == expected,
        "missing score probe",
    )
    for p in probes:
        t = index[p["seed"]]
        require(
            p["case"] == t["case"]
            and p["trace_hash"] == t["trace_hash"]
            and p["output_hash"] == t["arms"][p["engine"]]["output_hash"],
            "mispaired score probe",
        )
        require(p["rows"] == 8 and p["tokens"] == sum(t["limits"][:8]), "incorrect subset")
        require(
            0 <= p["argmax"] <= p["including_ties"] <= p["within_half_logit"] <= p["tokens"]
            and 0 <= p["max_logit_gap"] < math.inf,
            "invalid reference scores",
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace", type=Path)
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--scores", type=Path)
    ap.add_argument("--report", type=Path, default=DEFAULT)
    args = ap.parse_args()
    if args.raw or args.trace or args.scores:
        if not (args.raw and args.trace and args.scores):
            ap.error("Pass --raw, --trace and --scores")
        data = export(args.trace, args.raw)
        data["scores"] = json.loads(args.scores.read_bytes())
        check_scores(data)
        data["results"] = verify(data)
        with args.report.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
            f.write("\n")
    else:
        data = json.loads(args.report.read_bytes())
        check_scores(data)
        require(verify(data) == data["results"], "aggregate drift")
    for name, summary in data["results"].items():
        wins = [
            ref
            for ref in REFERENCES
            if all(x["gate"] for x in summary["comparisons"]["dynamic"][ref].values())
        ]
        print(
            name,
            "P95 ms",
            summary["dynamic"]["p95_ms"],
            "output t/s",
            summary["dynamic"]["output_tps"],
            "passed per-metric gates vs",
            wins,
            "same-trace double wins vs all three",
            summary["same_trace_wins"]["dynamic"]["all_three"],
            "/6",
        )


if __name__ == "__main__":
    main()
