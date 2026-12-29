"""Post-timing numerical replay of same-code Wake variants under different batching.

Only recompute non-stop forks. Compare predictions on the same token prefix,
without treating FP32 as a semantic reference or as proof of causal mediation.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from scripts.audit_contract import BUNDLE, load, output_hash
from scripts.contract_traces import FIRST, schedule
from scripts.open_loop import digest
from scripts.probe_precision import calculate, fork
from scripts.report_contract import DEFAULT, classification, verify
from scripts.report_open_loop import require

PATH = DEFAULT.with_name("contract_drift.json")
LIMIT = 8


def cases(trace, raw, data):
    arms = {}
    for _, x, t in load(trace, raw):
        k = x["engine"]
        w = data["windows"][t["seed"] - FIRST]
        require(output_hash(x["rows"]) == w["arms"][k]["output_hash"], "unbound output")
        arms[t["seed"], k] = x["rows"]
    sample = []
    positions = []
    for t in json.loads(trace.read_bytes())["traces"]:
        seed = t["seed"]
        eligible = {1: [], 2: [], 3: []}
        offsets = []
        for i, p in enumerate(t["prompts"]):
            if not p["group"]:
                continue
            left, right = (arms[seed, k][i]["out"] for k in ("profile", "precise"))
            pos = fork(left, right)
            offsets.append(pos)
            if pos is None or pos >= min(len(left), len(right)):
                continue
            meta = dict(seed=seed, index=i, common=pos)
            eligible[p["group"]].append(
                (digest(p["rid"]), p["ids"] + left[:pos], left[pos], right[pos], meta)
            )
        positions.append(offsets)
        for group in (1, 2, 3):
            sample.extend(row[1:] for row in sorted(eligible[group])[:LIMIT])
    return sample, positions


def collect(args, data):
    sample, positions = cases(args.trace, args.raw, data)
    print("Non-stop disagreements to probe", len(sample), flush=True)
    rows = calculate(args.model, sample) if sample else []
    for r in rows:
        r["profile"] = r.pop("predict")
        r["fifo"] = r.pop("base")
    return dict(trace=BUNDLE, bindings=bindings(data), forks=positions, rows=rows)


def bindings(data):
    return [[w["arms"][a]["output_hash"] for a in ("profile", "precise")] for w in data["windows"]]


def check(report, data):
    verify(data)
    require(report["trace"] == BUNDLE and report["bindings"] == bindings(data), "different output")
    totals = Counter()
    expected = []
    for w, offsets in zip(data["windows"], report["forks"], strict=True):
        seed = w["seed"]
        groups = {1: [], 2: [], 3: []}
        jobs = [(i, p) for i, p in enumerate(schedule(w["source"], seed - FIRST)) if p[2]]
        for (i, (rid, _, g, _, _)), pos in zip(jobs, offsets, strict=True):
            a, b = (w["arms"][k]["records"][i] for k in ("profile", "precise"))
            aok, bok = (classification(r, g) == "ok" for r in (a, b))
            totals["n"] += 1
            if pos is None:
                require(a[2:] == b[2:], "inconsistent identical response")
                totals["identical"] += 1
                continue
            require(type(pos) is int and 0 <= pos <= min(a[2], b[2]), "invalid prefix")
            totals["forks"] += 1
            totals["first_token"] += int(pos == 0)
            totals["quality_gain"] += int(aok and not bok)
            totals["quality_loss"] += int(bok and not aok)
            if pos < min(a[2], b[2]):
                groups[g].append((digest(rid), seed, i, pos))
            else:
                require(a[2] != b[2], "invalid stop fork")
        for g in groups.values():
            expected.extend(row[1:] for row in sorted(g)[:LIMIT])
    keys = ("rounded_tie", "changed", "old_local", "new_local", "old_fp32", "new_fp32", "profile", "fifo")
    for meta, r in zip(expected, report["rows"], strict=True):
        require(
            meta == (r["seed"], r["index"], r["common"])
            and all(type(r[k]) is bool for k in keys)
            and not (r["profile"] and r["fifo"])
            and 0 <= r["gap"]
            and math.isfinite(r["gap"]),
            "point",
        )
        totals["sample"] += 1
        totals["gap_lt_025"] += int(r["gap"] < 0.25)
        for k in keys:
            totals[k] += int(r[k])
    return dict(totals)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("trace", "raw", "model"):
        ap.add_argument("--" + k, type=Path)
    ap.add_argument("--data", type=Path, default=DEFAULT)
    ap.add_argument("--report", type=Path, default=PATH)
    a = ap.parse_args()
    data = json.loads(a.data.read_bytes())
    fresh = any((a.trace, a.raw, a.model))
    if fresh:
        if not all((a.trace, a.raw, a.model)):
            ap.error("supply trace, raw and model together")
        verify(data)
        report = collect(a, data)
    else:
        report = json.loads(a.report.read_bytes())
    print(check(report, data))
    if fresh:
        with a.report.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, allow_nan=False, sort_keys=True, separators=(",", ":"))
            f.write("\n")


if __name__ == "__main__":
    main()
