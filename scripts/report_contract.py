"""Verify and compare explicit table reads and generated explanations without a GPU."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median

from scripts.audit_contract import BUNDLE, PLAN, load, output_hash
from scripts.audit_minutes import fields
from scripts.audit_natural import E5, NLI
from scripts.contract_references import REFERENCES
from scripts.contract_traces import ARMS, BUDGETS, FIRST, GROUPS, schedule
from scripts.minute_traces import TRACE_SHA, select
from scripts.natural_traces import peak
from scripts.open_loop import digest, encode, percentile, summarize
from scripts.report_minutes import encode_quality, passes
from scripts.report_open_loop import require

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "reports/perf/contract.json"
ARM_LABELS = ("vLLM default", "vLLM draft 1", "Wake FIFO", "Wake profile")
STARTS = (8, 11, 19, 34, 40, 50)
COUNTS = (322, 302, 351, 423, 333, 265)
COLS = ("ms", "lag", "visible", "eos", "valid", "exact", "topic", "other", "support", "foil")
VIEWS = ("all", "generation", *GROUPS)
COUNTERS = (
    "est_n",
    "est_abs",
    "rolling_abs",
    "cap_abs",
    "moves",
    "crossings",
    "live_n",
    "live_abs",
    "live_cap_abs",
)


def export(trace, raw, scores):
    judged = json.loads(scores.read_bytes())
    versions = {}
    windows = {}
    for name, x, t in load(trace, raw):
        arm = x["engine"]
        require(versions.setdefault(arm, x["versions"]) == x["versions"], "version drift")
        label = judged["trials"].pop(name)
        require(
            label["trace"] == x["trace_hash"] and label["out"] == output_hash(x["rows"]), "different output"
        )
        window = windows.setdefault(
            t["seed"],
            dict(
                minute=t["minute"],
                seed=t["seed"],
                source=t["source"],
                trace_hash=digest(t),
                lengths=[len(p["ids"]) for p in t["prompts"]],
                arms={},
            ),
        )
        points = []
        for p, row, q in zip(t["prompts"], x["rows"], label["values"], strict=True):
            if p["group"]:
                quality = encode_quality(p, q)
            else:
                pair = fields(row["record"])
                require(q == dict(valid=pair is not None, exact=pair == p["fields"]), "record label")
                quality = [int(q["valid"]), int(q["exact"]), None, None, None, None]
            points.append(
                [row["e2e_ms"], row["lag_ms"], row["generated"], int(row["finish"] == "stop"), *quality]
            )
        window["arms"][arm] = dict(
            records=points, output_hash=label["out"], http=x["summary"], counters=x["counters"]
        )
    require(not judged["trials"], "extra judgments")
    return dict(
        schema=1,
        trace=BUNDLE,
        source=TRACE_SHA,
        plan=PLAN,
        calibration=judged["calibration"],
        versions=versions,
        columns=list(COLS),
        windows=[windows[k] for k in sorted(windows)],
    )


def classification(row, group):
    """Exclusive failure order. A failed entailment test may be a judge error."""
    ms, lag, n, eos, valid, exact, topic, other, support, foil = row
    require(
        all(type(x) in (int, float) and math.isfinite(x) for x in (ms, lag))
        and 0 <= lag <= ms
        and type(n) is int
        and type(eos) is int,
        "time or type",
    )
    if not group:
        require(
            n == 0
            and eos == 0
            and type(valid) is int
            and type(exact) is int
            and 0 <= exact <= valid <= 1
            and row[6:] == [None] * 4,
            "table accounting",
        )
        return "ok" if exact else "wrong_fields" if valid else "invalid_json"
    require(all(type(v) in (int, float) for v in row[6:]), "scores")
    if passes(row, 512):
        return "ok"
    if not eos:
        return "limit"
    if n < 32:
        return "too_short"
    if topic <= other:
        return "topic"
    return "support" if support < 0.5 else "foil"


def window_stats(records, plan, expected):
    http = []
    details = []
    for row, (_, at, group, topic, _) in zip(records, plan, strict=True):
        reason = classification(row, group)
        ms, lag, n = row[:3]
        http.append(dict(at=at, lag_ms=lag, e2e_ms=ms, generated=n, limit=512 if group else 0))
        details.append((group, ms, reason, ms <= BUDGETS[group], n, topic))
    require(summarize(http) == expected and not expected["errors"], "HTTP summary")
    wall = max(60.0, max(job["at"] + job["e2e_ms"] for job in http) / 1000)
    views = {}
    for view in VIEWS:
        subset = [
            d for d in details if view == "all" or (view == "generation" and d[0]) or GROUPS[d[0]] == view
        ]
        require(subset, "empty view")
        lat = [d[1] for d in subset]
        good = sum(d[2] == "ok" and d[3] for d in subset)
        views[view] = dict(
            n=len(subset),
            ok=sum(d[2] == "ok" for d in subset),
            good=good,
            empty=sum(bool(d[0] and not d[4]) for d in subset),
            p95=percentile(lat, 95),
            p99=percentile(lat, 99),
            goodput=good / wall,
            seconds=wall,
            tok_s=sum(d[4] for d in subset) / wall,
            reasons=dict(Counter(d[2] for d in subset)),
        )
    return views, details


def pooled(windows, arm, view):
    items = [w[arm][view] for w in windows]
    r = {k: median(item[k] for item in items) for k in ("p95", "p99", "goodput", "tok_s")}
    r.update({k: sum(item[k] for item in items) for k in ("n", "ok", "good", "empty")})
    # Arrival offsets have 100 ns resolution. Integer ticks keep the serialized
    # dashboard reproducible across Python's different float summation algorithms.
    r["total_seconds"] = sum(round(item["seconds"] * 10_000_000) for item in items) / 10_000_000
    r["pooled_goodput"] = r["good"] / r["total_seconds"]
    r["reasons"] = dict(sum((Counter(item["reasons"]) for item in items), Counter()))
    return r


def decision(windows, results, arm):
    checks = {}
    own = results[arm]
    checks["complete"] = not any(a["all"]["empty"] for a in results.values())
    for view, minimum in zip(("all", *GROUPS), (70, 90, 50, 50, 50), strict=True):
        row = own[view]
        checks["floor." + view] = row["ok"] * 100 >= row["n"] * minimum
    wins = {}
    for view in ("all", "generation"):
        wins[view] = [
            i
            for i, w in enumerate(windows)
            if all(
                w[arm][view]["p95"] < w[ref][view]["p95"]
                and w[arm][view]["goodput"] > w[ref][view]["goodput"]
                for ref in ARMS[:2]
            )
        ]
        checks["joint." + view] = len(wins[view]) >= 5
    for ref in ARMS[:2]:
        base = results[ref]
        for view in VIEWS:
            row = own[view]
            checks[f"{ref}.quality.{view}"] = (base[view]["ok"] - row["ok"]) * 100 <= row["n"] * (
                3 if view == "all" else 5
            )
            if view in ("all", "generation"):
                checks[f"{ref}.p95.{view}"] = row["p95"] < 0.95 * base[view]["p95"]
                checks[f"{ref}.goodput.{view}"] = row["goodput"] > 1.05 * base[view]["goodput"]
        checks[ref + ".short"] = own["short"]["p95"] <= 1.05 * base["short"]["p95"]
        checks[ref + ".windows"] = all(
            (w[ref]["all"]["ok"] - w[arm]["all"]["ok"]) * 100 <= 5 * w[arm]["all"]["n"] for w in windows
        )
    return dict(passed=all(checks.values()), unmet=[k for k, v in checks.items() if not v], wins=wins)


def flow(rows, arm, ref):
    """Decompose the *count* difference. Never add these pooled counts to median rates."""
    both = gains = losses = 0
    for w in rows:
        for a, b in zip(w[arm], w[ref], strict=True):
            if not a[0]:
                continue
            left = a[2] == "ok" and a[3]
            right = b[2] == "ok" and b[3]
            both += int(left and right)
            gains += int(left and not right)
            losses += int(right and not left)
    return dict(both=both, gained=gains, lost=losses)


def verify(data, source=None):
    require(
        data["schema"] == 1
        and data["columns"] == list(COLS)
        and data["trace"] == BUNDLE
        and data["source"] == TRACE_SHA
        and data["plan"] == PLAN,
        "contract identity",
    )
    plan = (ROOT / "docs/CONTRACT_PLAN.txt").read_text(encoding="utf-8")
    require(hashlib.sha256(plan.encode()).hexdigest() == PLAN, "decision plan changed")
    cal = data["calibration"]
    require(
        cal["e5"] == E5
        and cal["nli"] == NLI
        and cal["references"] == digest(REFERENCES)
        and len(cal["control"]) == 48
        and all(len(c) == 2 and 0 <= min(c) <= max(c) <= 1 for c in cal["control"]),
        "evaluators",
    )
    v = data["versions"]
    require(
        set(v) == set(ARMS)
        and v["base"] == v["v1"]
        and v["profile"] == v["precise"]
        and v["base"]["vllm"] == "0.23.0"
        and all(v["base"][k] == v["profile"][k] for k in ("fastapi", "uvicorn", "torch", "triton")),
        "runtime parity",
    )
    original = list(select(source, rank=1)) if source else None
    require(len(data["windows"]) == 6, "window count")
    windows = []
    labels = []
    forecast = Counter()
    previous = -1
    peaks = []
    for i, t in enumerate(data["windows"]):
        g = t["source"]
        require(
            t["seed"] == FIRST + i
            and t["minute"] == STARTS[i]
            and len(g) == COUNTS[i]
            and set(t["arms"]) == set(ARMS),
            "schedule coverage",
        )
        require(
            [x[0] for x in g] == list(range(g[0][0], g[0][0] + len(g)))
            and g[0][0] > previous
            and all(0 <= x[1] < 600000000 and x[2] > 0 and x[3] > 0 for x in g)
            and all(a[1] <= b[1] for a, b in zip(g, g[1:])),
            "source order",
        )
        previous = g[-1][0]
        require(original is None or original[i] == (t["minute"], g), "source mismatch")
        require(re.fullmatch("[a-f0-9]{64}", t["trace_hash"]), "input hash")
        planned = list(schedule(g, i))
        require(
            len(t["lengths"]) == len(g)
            and all((0 < n <= 1536 if p[2] else n == 0) for p, n in zip(planned, t["lengths"], strict=True)),
            "input lengths or route",
        )
        peaks.append(peak([x[1] for x in g]))
        study = {}
        rows = {}
        for arm in ARMS:
            entry = t["arms"][arm]
            require(re.fullmatch("[a-f0-9]{64}", entry["output_hash"]), "output hash")
            study[arm], rows[arm] = window_stats(entry["records"], planned, entry["http"])
            n = study[arm]["generation"]["n"]
            c = entry["counters"]
            if arm in ARMS[:2]:
                require(c["cached_tokens"] == 0, "cache reuse")
            else:
                require(
                    c["ws_inference_prefix_cached_tokens_total"] == 0
                    and c["ws_inference_sequences_total"] == n
                    and c["ws_inference_prefill_tokens_total"] == sum(t["lengths"]),
                    "GPU route mismatch",
                )
            if arm == "profile":
                require(
                    c["est_n"] == n
                    and 0 <= c["live_n"] <= n
                    and c["moves"] <= c["crossings"] <= 5 * n
                    and c["cap_abs"] == sum(512 - d[4] for d in rows[arm] if d[0]),
                    "forecast coverage",
                )
                for key in COUNTERS:
                    require(0 <= c[key] <= 512 * n and int(c[key]) == c[key], "invalid counter")
                    forecast[key] += int(c[key])
        windows.append(study)
        labels.append(rows)
    results = {arm: {view: pooled(windows, arm, view) for view in VIEWS} for arm in ARMS}
    return dict(
        arms=results,
        peaks=peaks,
        forecast=dict(forecast),
        windows=windows,
        decisions={a: decision(windows, results, a) for a in ARMS[2:]},
        pairs={a: {b: flow(labels, a, b) for b in ARMS if a != b} for a in ARMS[2:]},
    )


def print_result(report):
    for view in ("all", "generation", "short", "lookup"):
        print(view, " " * (12 - len(view)), "P95 ms   OK / all   on time   good/s")
        for arm, name in zip(ARMS, ARM_LABELS, strict=True):
            a = report["arms"][arm][view]
            print(f"{name:14s} {a['p95']:7.2f} {a['ok']:4}/{a['n']:<5} {a['good']:6} {a['goodput']:9.4f}")
    for arm, d in report["decisions"].items():
        print(
            arm,
            "joint wins",
            {k: len(v) for k, v in d["wins"].items()},
            "pass",
            d["passed"],
            "unmet",
            d["unmet"],
        )
    f = report["forecast"]
    print(
        "Admission MAE (cap / rolling / online)",
        [round(f[k] / f["est_n"], 2) for k in ("cap_abs", "rolling_abs", "est_abs")],
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, default=DEFAULT)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--require-pass", action="store_true", help="Fail if primary FIFO missed any gate")
    for k in ("trace", "raw", "scores", "source"):
        ap.add_argument("--" + k, type=Path)
    a = ap.parse_args()
    fresh = any((a.trace, a.raw, a.scores))
    if fresh:
        if not all((a.trace, a.raw, a.scores)):
            ap.error("supply trace, raw and scores together")
        data = export(a.trace, a.raw, a.scores)
    else:
        data = json.loads(a.report.read_bytes())
    result = verify(data, a.source)
    if fresh:
        with a.report.open("xb") as f:
            f.write(encode(data) + b"\n")
    if a.json:
        print(json.dumps(result, allow_nan=False))
    else:
        print_result(result)
    if a.require_pass and not result["decisions"]["precise"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
