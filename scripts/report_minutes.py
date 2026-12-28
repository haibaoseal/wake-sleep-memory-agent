"""Recompute scheduled P95, deadline-qualified completions and quality gates offline."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

from scripts.audit_minutes import load_raw
from scripts.audit_natural import E5, NLI
from scripts.minute_traces import CAPS, FIRST, ROUNDS, TRACE_SHA, layout, select, task
from scripts.natural_traces import EOS, peak
from scripts.open_loop import digest, percentile, summarize
from scripts.report_open_loop import require

BUNDLE = "d640814ae74cef24094d0f3bb0bd14db6f09d9bb4e50a4301a71941bdd18597c"
DEFAULT = Path(__file__).resolve().parents[1] / "reports/perf/minutes.json"
REFS = ("base", "v1")
ARMS = (*REFS, "precise", "predict")
DEADLINES = {128: 1000, 256: 4000, 512: 8000}
COLUMNS = [
    "latency_ms",
    "launch_lag_ms",
    "visible",
    "natural_stop",
    "valid_json",
    "exact_fields",
    "topic",
    "runner_up",
    "support",
    "foil",
]


def encode_quality(p, q):
    if p["limit"] == 128:
        return [int(q["valid"]), int(q["exact"]), None, None, None, None]
    if q.get("empty"):
        return [None, None, -1, 1, 0, 0]
    scores = q["sim"]
    i = p["topic"] % 12
    require(len(scores) == 12, "anchor coverage")
    return [None, None, scores[i], max(v for j, v in enumerate(scores) if j != i), *q["nli"]]


def export(trace, raw, scores):
    bundle = json.loads(trace.read_bytes())
    require(digest(bundle) == BUNDLE, "Unexpected trace")
    judged = json.loads(scores.read_bytes())
    data = dict(
        schema=1,
        trace=BUNDLE,
        source=TRACE_SHA,
        columns=COLUMNS,
        calibration=judged["calibration"],
        versions={},
        trials=[],
    )
    windows = {}
    for t in bundle["traces"]:
        windows[t["seed"]] = dict(
            minute=t["minute"],
            seed=t["seed"],
            source=t["source"],
            lengths=[len(p["ids"]) for p in t["prompts"]],
            trace_hash=digest(t),
            arms={},
        )
        data["trials"].append(windows[t["seed"]])
    for name, x, t in load_raw(trace, raw):
        arm = x["engine"]
        trial = windows[t["seed"]]
        judge = judged["trials"].pop(name)
        require(arm in ARMS and arm not in trial["arms"] and x["case"] == "minute", "invalid arm")
        require(data["versions"].setdefault(arm, x["versions"]) == x["versions"], "version drift")
        require(
            judge["trace"] == trial["trace_hash"] and judge["out"] == digest([r["out"] for r in x["rows"]]),
            "scores not for this output",
        )
        require(summarize(x["rows"]) == x["summary"], "raw accounting")
        points = []
        for p, row, q in zip(t["prompts"], x["rows"], judge["values"], strict=True):
            if p["limit"] == 128:
                require(
                    p["fields"] == task(p["rid"], p["topic"], 128, t["source"][len(points)][2])[1],
                    "stock reference",
                )
            require(row["finish"] in ("length", "stop") and not EOS.intersection(row["out"]), "EOS")
            points.append(
                [
                    row["e2e_ms"],
                    row["lag_ms"],
                    row["generated"],
                    int(row["finish"] == "stop"),
                    *encode_quality(p, q),
                ]
            )
        trial["arms"][arm] = dict(
            records=points, output_hash=judge["out"], counters=x["counters"], http=x["summary"]
        )
    require(not judged["trials"], "extra scores")
    return data


def passes(row, cap):
    ms, lag, n, stop, valid, exact, topic, other, a, b = row
    require(
        0 <= lag <= ms and math.isfinite(ms) and type(n) is int and 0 <= n <= cap and stop == int(n < cap),
        "timing or length",
    )
    if cap == 128:
        require(valid in (0, 1) and exact in (0, 1) and exact <= valid and row[6:] == [None] * 4, "fields")
        return bool(stop and n and exact)
    require(
        valid is None
        and exact is None
        and -1 <= topic <= 1
        and -1 <= other <= 1
        and 0 <= a <= 1
        and 0 <= b <= 1,
        "semantic scores",
    )
    return bool(stop and n >= 32 and topic > other and a >= 0.5 and b < 0.5)


def stats(records, plan, deadlines=DEADLINES):
    timed = []
    bins = {str(c): dict(n=0, ok=0, on_time=0, good=0, stops=0) for c in CAPS}
    for point, (_, at, cap, _) in zip(records, plan, strict=True):
        ok = passes(point, cap)
        on_time = point[0] <= deadlines[cap]
        cell = bins[str(cap)]
        cell["ok"] += int(ok)
        cell["on_time"] += int(on_time)
        cell["n"] += 1
        cell["stops"] += point[3]
        cell["good"] += int(on_time and ok)
        timed.append(dict(at=at, limit=cap, e2e_ms=point[0], lag_ms=point[1], generated=point[2]))
    h = summarize(timed)
    duration = max(60.0, max(r["at"] + r["e2e_ms"] for r in timed) / 1000)
    for cap in CAPS:
        lats = [r["e2e_ms"] for r in timed if r["limit"] == cap]
        bins[str(cap)]["p95"] = percentile(lats, 95)
    count = sum(e["good"] for e in bins.values())
    return dict(
        n=len(records),
        classes=bins,
        seconds=round(duration, 6),
        short=bins["128"]["p95"],
        p95=h["p95_ms"],
        p99=percentile([r["e2e_ms"] for r in timed], 99),
        ok=sum(e["ok"] for e in bins.values()),
        good=count,
        goodput=round(count / duration, 7),
        tok_s=round(sum(r["generated"] for r in timed) / duration, 5),
        empty=sum(not r["generated"] for r in timed),
        lag=h["lag_p95_ms"],
    ), h


def aggregate(samples):
    merged = {k: median(row[k] for row in samples) for k in ("p95", "short", "p99", "goodput", "tok_s")}
    merged.update({k: sum(row[k] for row in samples) for k in ("n", "ok", "good", "empty")})
    merged["classes"] = {
        str(c): {
            k: sum(row["classes"][str(c)][k] for row in samples)
            for k in ("n", "ok", "good", "stops", "on_time")
        }
        for c in CAPS
    }
    return merged


def resolution(trials):
    agg = {arm: aggregate([t[arm] for t in trials]) for arm in ARMS}
    own = agg["predict"]
    checks = {
        "complete": not any(r["empty"] for r in agg.values()),
        "quality": own["ok"] * 100 >= 70 * own["n"],
    }
    for c in CAPS:
        row = own["classes"][str(c)]
        checks[f"quality_{c}"] = 100 * row["ok"] >= (90 if c == 128 else 50) * row["n"]
    wins = {}

    def beats(t, r):
        return t["predict"]["p95"] < t[r]["p95"] and t["predict"]["goodput"] > t[r]["goodput"]

    for ref in (*REFS, "precise"):
        base = agg[ref]
        wins[ref] = sum(beats(t, ref) for t in trials)
        if ref == "precise":
            continue
        checks[ref + ".p95"] = own["p95"] < 0.95 * base["p95"]
        checks[ref + ".goodput"] = own["goodput"] > 1.05 * base["goodput"]
        checks[ref + ".short"] = own["short"] <= 1.05 * base["short"]
        checks[ref + ".pooled"] = 100 * (base["ok"] - own["ok"]) <= 3 * own["n"]
        checks[ref + ".windows"] = all(
            100 * (t[ref]["ok"] - t["predict"]["ok"]) <= 5 * t[ref]["n"] for t in trials
        )
        for cap, c in own["classes"].items():
            checks[ref + "." + cap] = 100 * (base["classes"][cap]["ok"] - c["ok"]) <= 5 * c["n"]
    joint = sum(all(beats(t, r) for r in REFS) for t in trials)
    checks["joint"] = joint >= 5
    return dict(arms=agg, wins=wins, joint=joint, checks=checks, passed=all(checks.values()), windows=trials)


def verify(d, source=None):
    require(
        d["schema"] == 1 and d["columns"] == COLUMNS and d["trace"] == BUNDLE and d["source"] == TRACE_SHA,
        "bundle",
    )
    cal = d["calibration"]
    require(
        cal["e5"] == E5
        and cal["nli"] == NLI
        and len(cal["control"]) == 48
        and all(len(x) == 2 and 0 <= min(x) <= max(x) <= 1 for x in cal["control"]),
        "evaluators",
    )
    versions = d["versions"]
    require(
        set(versions) == set(ARMS)
        and versions["v1"] == versions["base"]
        and versions["precise"] == versions["predict"]
        and versions["v1"]["vllm"] == "0.23.0",
        "versions",
    )
    require(
        all(versions["v1"][k] == versions["predict"][k] for k in ("torch", "fastapi", "uvicorn", "triton")),
        "runtime parity",
    )
    original = list(select(source)) if source else None
    require(len(d["trials"]) == ROUNDS, "window count")
    studies = []
    metrics = {}
    previous = -1
    for i, t in enumerate(d["trials"]):
        g = t["source"]
        require(
            [x[0] for x in g] == list(range(g[0][0], g[0][0] + len(g))) and g[0][0] > previous,
            "source overlap",
        )
        previous = g[-1][0]
        require(
            all(0 <= x[1] < 600000000 and x[2] > 0 and x[3] > 0 for x in g)
            and all(a[1] <= b[1] for a, b in zip(g, g[1:])),
            "source timing",
        )
        require(
            t["seed"] == FIRST + i
            and t["minute"] == [2, 9, 22, 29, 45, 55][i]
            and len(g) == [329, 298, 408, 453, 375, 260][i],
            "minute identity",
        )
        require(original is None or original[i] == (t["minute"], g), "source mismatch")
        require(
            len(t["lengths"]) == len(g)
            and all(0 < x <= 1536 for x in t["lengths"])
            and set(t["arms"]) == set(ARMS),
            "coverage",
        )
        require(re.fullmatch("[0-9a-f]{64}", t["trace_hash"]), "trace fingerprint")
        plan = list(layout(g, i))
        study = {}
        for arm in ARMS:
            e = t["arms"][arm]
            require(re.fullmatch("[0-9a-f]{64}", e["output_hash"]), "outputs")
            s, h = stats(e["records"], plan)
            require(h == e["http"] and h["errors"] == 0, "HTTP accounting")
            study[arm] = s
            c = e["counters"]
            if arm in REFS:
                require(c["cached_tokens"] == 0, "cache reuse")
            if arm == "predict":
                require(
                    c["est_n"] == len(g)
                    and 0 <= c["live_n"] <= len(g)
                    and 0 <= c["moves"] <= c["crossings"] <= 5 * len(g),
                    "forecast coverage",
                )
                require(
                    c["cap_abs"]
                    == sum(cap - row[2] for row, (_, _, cap, _) in zip(e["records"], plan, strict=True)),
                    "cap baseline",
                )
                for k in (
                    "moves",
                    "crossings",
                    "est_n",
                    "est_abs",
                    "cap_abs",
                    "live_n",
                    "live_abs",
                    "live_cap_abs",
                ):
                    require(c[k] >= 0 and int(c[k]) == c[k], "counter")
                    metrics[k] = metrics.get(k, 0) + int(c[k])
        studies.append(study)
    result = resolution(studies)
    result["forecast"] = metrics
    result["peaks"] = [peak([x[1] for x in t["source"]]) for t in d["trials"]]
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, default=DEFAULT)
    for name in ("source", "trace", "scores", "raw"):
        ap.add_argument("--" + name, type=Path)
    ap.add_argument(
        "--json", action="store_true", help="Emit the recomputed summary, including all failed gates"
    )
    ap.add_argument(
        "--require-pass",
        action="store_true",
        help="Fail the process if the performance or quality gate misses",
    )
    a = ap.parse_args()
    if a.trace or a.raw or a.scores:
        if not all((a.source, a.trace, a.raw, a.scores)):
            ap.error("export requires source, trace, raw and scores")
        data = export(a.trace, a.raw, a.scores)
        result = data["summary"] = verify(data, a.source)
        with a.report.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, separators=(",", ":"), sort_keys=True, allow_nan=False)
            f.write("\n")
    else:
        data = json.loads(a.report.read_bytes())
        result = verify(data, a.source)
        require(data["summary"] == result, "decision drift")
    if a.json:
        print(json.dumps(result, allow_nan=False))
    else:
        print("engine     p95(ms)   short(ms)  ok/n      good req/s")
        for arm, v in result["arms"].items():
            print(f"{arm:9s} {v['p95']:9.1f} {v['short']:9.1f}  {v['ok']}/{v['n']} {v['goodput']:9.3f}")
        print(
            "joint",
            result["joint"],
            "/6, pass",
            result["passed"],
            "unmet",
            [k for k, v in result["checks"].items() if not v],
        )
    return int(a.require_pass and not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
