"""Verify the paired online-audit study and recompute every outcome on CPU with stdlib."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median

from scripts.audit_natural import E5, NLI
from scripts.contract_references import REFERENCES
from scripts.minute_traces import TRACE_SHA, select
from scripts.natural_traces import EOS, peak
from scripts.open_loop import digest, encode, percentile, summarize
from scripts.report_open_loop import require
from scripts.stable_traces import ARMS, DEADLINES, FIRST, MINUTES, probes, schedule

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "reports/perf/stable.json"
BUNDLE = "4c85be95e95f42160a8e36c00fb3f065a67079e1283ae640dcd86abca660907b"
PLAN = "4f885aebb74fc36e671e199b8e2602c2549ad7938824a3c63ea230c20637cef4"
COUNTS = (191, 345, 351, 465, 355, 280)
META = {
    "e5": E5,
    "nli": NLI,
    "references": digest(REFERENCES),
    "precision": "bf16",
    "device": "cuda:0",
    "threads": 1,
}
COLS = (
    "release_ms",
    "wire_ms",
    "lag_ms",
    "wait_ms",
    "work_ms",
    "tokens",
    "stopped",
    "nonempty",
    "repeated",
    "target",
    "other",
    "support",
    "foil",
    "output_sha256",
)
ARMLABELS = ("vLLM default", "vLLM draft 1", "Wake pinned", "Wake guarded")
LAYOUTS = ("1", "8", "5")
SLICES = ("all", "short", "medium", "long")


def idcheck(out):
    require(
        type(out) is list
        and len(out) <= 512
        and all(type(i) is int and 0 <= i < 151936 and i not in EOS for i in out),
        "output IDs",
    )
    return digest(out)


def export(trace, raw, repeat):
    from src.wake_engine.reliable import repeated

    d = json.loads(trace.read_bytes())
    require(digest(d) == BUNDLE, "bundle changed")
    windows = []
    versions = {}
    files = set(raw.glob("*.json"))
    for t in d["traces"]:
        rows = t["prompts"]
        w = dict(
            seed=t["seed"],
            minute=t["minute"],
            source=t["source"],
            trace_hash=digest(t),
            lengths=[len(p["ids"]) for p in rows],
            arms={},
        )
        for arm in ARMS:
            f = raw / f"{arm}-stable-{t['seed']}.json"
            files.remove(f)
            x = json.loads(f.read_bytes())
            require(
                x["engine"] == arm
                and x["trace_hash"] == w["trace_hash"]
                and x["case"] == "stable"
                and x["seed"] == t["seed"],
                "trial identity",
            )
            require(versions.setdefault(arm, x["versions"]) == x["versions"], "version changed")
            require(
                x["judge"] == META and x["summary"] == summarize(x["rows"]) and not x["summary"]["errors"],
                "invalid trial",
            )
            records = []
            for p, r in zip(rows, x["rows"], strict=True):
                a = r["audit"]
                out = r["out"]
                require(
                    (r["rid"], r["at"], r["tokens"], r["limit"]) == (p["rid"], p["at"], len(p["ids"]), 512),
                    "row identity",
                )
                require(
                    r["generated"] == len(out) and r["finish"] == ("stop" if len(out) < 512 else "length"),
                    "stop",
                )
                require(repeated(out) == a["repetition"], "repetition")
                records.append(
                    [
                        r["e2e_ms"],
                        r["http_ms"],
                        r["lag_ms"],
                        a["wait_ms"],
                        a["work_ms"],
                        len(out),
                        int(len(out) < 512),
                        int(a["nonempty"]),
                        int(a["repetition"]),
                        *a["scores"],
                        idcheck(out),
                    ]
                )
            w["arms"][arm] = dict(records=records, counters=x["counters"], summary=x["summary"])
        windows.append(w)
    require(not files, "extra trial")
    chosen = [list(p) for p in probes(d["traces"])]
    results = {}
    for arm in ARMS:
        trial = json.loads((repeat / (arm + ".json")).read_bytes())
        require(
            trial["engine"] == arm
            and trial["trace_hash"] == BUNDLE
            and trial["chosen"] == chosen
            and set(trial["runs"]) == set(LAYOUTS),
            "probe identity",
        )
        results[arm] = {layout: [idcheck(out) for out in outs] for layout, outs in trial["runs"].items()}
    return dict(
        schema=1,
        source=TRACE_SHA,
        trace=BUNDLE,
        plan=PLAN,
        versions=versions,
        columns=list(COLS),
        judge=META,
        windows=windows,
        chosen=chosen,
        probes=results,
    )


def sha(x):
    return type(x) is str and re.fullmatch("[0-9a-f]{64}", x) is not None


def classification(record):
    release, http, lag, wait, work, n, stopped, valid, repeated, target, other, support, foil, output = record
    require(
        all(
            type(x) in (float, int) and math.isfinite(x)
            for x in (release, http, lag, wait, work, target, other, support, foil)
        ),
        "non-finite metric",
    )
    require(
        0 <= lag <= http <= release and wait >= 0 and work > 0 and release - http + 0.003 >= wait + work,
        "impossible audit timing",
    )
    require(
        type(n) is int
        and 0 <= n <= 512
        and stopped == int(n < 512)
        and all(type(x) is int and x in (0, 1) for x in (stopped, valid, repeated)),
        "termination",
    )
    require(
        sha(output)
        and -1.00001 <= target <= 1.00001
        and -1.00001 <= other <= 1.00001
        and 0 <= support <= 1
        and 0 <= foil <= 1,
        "score",
    )
    if not stopped:
        return "cap"
    if not valid or n < 32:
        return "short"
    if repeated:
        return "repeat"
    if target <= other:
        return "topic"
    if support < 0.5:
        return "claim"
    if foil >= 0.5:
        return "foil"
    return "ok"


def series(records, plan):
    xs = []
    for row, (_, at, tier, _) in zip(records, plan, strict=True):
        tag = classification(row)
        xs.append((row, at, tier, tag))
    return xs


def stats(xs, duration):
    n = len(xs)

    def p95(v):
        return percentile(v, 95)

    fail = Counter(tag for r, at, t, tag in xs)
    usable = fail["ok"]
    delivered = sum(tag == "ok" and r[0] <= DEADLINES[t] for r, at, t, tag in xs)
    return dict(
        n=n,
        seconds=duration,
        valid=usable,
        passing=usable / n,
        delivered=delivered,
        goodput=delivered / duration,
        eligible_before_judge=sum(tag == "ok" and r[1] <= DEADLINES[t] for r, at, t, tag in xs),
        p95=p95([r[0] for r, *_ in xs]),
        wire=p95([r[1] for r, *_ in xs]),
        extra=p95([r[0] - r[1] for r, *_ in xs]),
        wait=p95([r[3] for r, *_ in xs]),
        work=p95([r[4] for r, *_ in xs]),
        lag=p95([r[2] for r, *_ in xs]),
        tokens=sum(r[5] for r, *_ in xs),
        fail=dict(fail),
    )


def analyze(records, plan):
    xs = series(records, plan)
    duration = max(60, max(at + r[0] for r, at, _, _ in xs) / 1000)
    return {
        name: stats([x for x in xs if i == 0 or x[2] == i - 1], duration) for i, name in enumerate(SLICES)
    }


def aggregate(windows, arm):
    out = {}
    for key in SLICES:
        views = [w[arm][key] for w in windows]
        med = {
            k: median([v[k] for v in views])
            for k in ("p95", "wire", "goodput", "extra", "wait", "work", "lag")
        }
        counts = {
            k: sum(v[k] for v in views)
            for k in ("n", "valid", "tokens", "delivered", "eligible_before_judge")
        }
        tags = Counter()
        for v in views:
            tags.update(v["fail"])
        out[key] = dict(**med, **counts, passing=counts["valid"] / counts["n"], fail=dict(tags))
    return out


def verdict(windows, totals, probe_counts):
    g = totals["guarded"]
    refs = ARMS[:2]
    diffs = {}
    for other in refs:
        baseline = totals[other]
        diffs[other] = dict(
            p95=1 - g["all"]["p95"] / baseline["all"]["p95"],
            goodput=g["all"]["goodput"] / baseline["all"]["goodput"] - 1
            if baseline["all"]["goodput"]
            else None,
            short=1 - g["short"]["p95"] / baseline["short"]["p95"],
            quality=g["all"]["passing"] - baseline["all"]["passing"],
        )

    def wins(w, ref):
        a, b = w["guarded"]["all"], w[ref]["all"]
        return a["p95"] < b["p95"] and a["goodput"] > b["goodput"]

    both = [all(wins(w, r) for r in refs) for w in windows]
    gates = dict(
        quality_floor=g["all"]["passing"] >= 0.70 and all(g[k]["passing"] >= 0.50 for k in SLICES[1:]),
        quality_vs_refs=all(
            g[k]["passing"] + (0.03 if k == "all" else 0.05) >= totals[r][k]["passing"]
            for k in SLICES
            for r in refs
        )
        and all(
            w["guarded"]["all"]["passing"] + 0.05 >= w[r]["all"]["passing"] for r in refs for w in windows
        ),
        exact=probe_counts["guarded"]["all"] == 24,
        short=all(g["short"]["p95"] <= 1.05 * totals[r]["short"]["p95"] for r in refs),
        joint=sum(both) >= 5,
        medians=all(
            g["all"]["p95"] < 0.95 * totals[r]["all"]["p95"]
            and g["all"]["goodput"] > 1.05 * totals[r]["all"]["goodput"]
            for r in refs
        ),
    )
    return dict(
        gates=gates,
        stable=all(gates.values()),
        changes=diffs,
        same_windows=both,
        by_ref={r: sum(wins(w, r) for w in windows) for r in refs},
    )


def probe_summary(data, arm):
    r = data["probes"][arm]
    require(
        set(r) == set(LAYOUTS) and all(len(v) == 24 and all(map(sha, v)) for v in r.values()),
        "probe integrity",
    )
    timed = [data["windows"][s - FIRST]["arms"][arm]["records"][i][-1] for s, i in data["chosen"]]
    sets = [*r.values(), timed]
    return dict(
        all=sum(len(set(t)) == 1 for t in zip(*sets, strict=True)),
        serial8=sum(a == b for a, b in zip(r["1"], r["8"], strict=True)),
        serial5=sum(a == b for a, b in zip(r["1"], r["5"], strict=True)),
        timed=sum(a == b for a, b in zip(r["1"], timed, strict=True)),
    )


def checks(arm, c, rows):
    require(all(type(v) in (float, int) and math.isfinite(v) for v in c.values()), "counter")
    if arm in ARMS[:2]:
        require(c["cached_tokens"] == 0, "prefix sharing")
    else:
        require(
            c["ws_inference_failed_batches_total"] == c["ws_inference_static_fallbacks_total"] == 0,
            "failed or fallback batch",
        )
    if arm != "base":
        require(0 <= c["accepted"] <= c["proposed"] and c["proposed"] > 0, "draft inactive")
    if arm == "guarded":
        require(
            c["est_n"] == len(rows) and c["checked_positions"] == sum(r[5] + r[6] for r in rows), "accounting"
        )
        require(
            0 <= c["reranked"] <= c["close_positions"] <= c["checked_positions"]
            and 0 <= c["cycle_breaks"] <= 4 * len(rows),
            "risk accounting",
        )
        require(c["proxy_misses"] == sum(not r[6] or r[8] or r[5] < 32 for r in rows), "proxy")


def paired(data, arm, reference):
    """Diagnostic only. Conditioning on output identity changes the sample."""
    flips = Counter()
    equal_scores = []
    for i, w in enumerate(data["windows"]):
        left, right = [w["arms"][a]["records"] for a in (arm, reference)]
        u, v = [], []
        for a, b, (_, _, tier, _) in zip(left, right, schedule(w["source"], i), strict=True):
            qual = [classification(x) == "ok" for x in (a, b)]
            served = [ok and x[0] <= DEADLINES[tier] for x, ok in zip((a, b), qual, strict=True)]
            for group, (t, r) in (("quality", qual), ("delivered", served)):
                flips[group + ("_both" if t and r else "_gain" if t else "_loss" if r else "_neither")] += 1
            if a[-1] == b[-1]:
                flips["same"] += 1
                flips["same_label_disagreement"] += qual[0] != qual[1]
                flips["same_score_disagreement"] += a[9:13] != b[9:13]
                u.append(a[0])
                v.append(b[0])
        if u:
            equal_scores.append((len(u), percentile(u, 95), percentile(v, 95)))
    return dict(counts=dict(flips), identical_p95=equal_scores)


def verify(data, source=None):
    require(
        data["schema"] == 1
        and data["columns"] == list(COLS)
        and data["judge"] == META
        and data["source"] == TRACE_SHA
        and data["trace"] == BUNDLE,
        "evidence identity",
    )
    require(
        hashlib.sha256((ROOT / "docs/STABLE_PLAN.txt").read_bytes()).hexdigest() == data["plan"] == PLAN,
        "protocol changed",
    )
    require(set(data["versions"]) == set(data["probes"]) == set(ARMS), "arms")
    for arm in ARMS:
        versions = dict(
            torch="2.11.0", triton="3.6.0", fastapi="0.136.3", uvicorn="0.49.0", transformers="4.49.0"
        )
        if arm in ARMS[:2]:
            versions.update(vllm="0.23.0", transformers="4.57.6")
        require(versions == data["versions"][arm], "version")
    original = dict(select(source, rank=2)) if source else {}
    windows = []
    inputs = []
    overlap = Counter()
    counters = {arm: Counter() for arm in ARMS}
    ids = set()
    for i, (w, count, minute) in enumerate(zip(data["windows"], COUNTS, MINUTES, strict=True)):
        block = w["source"]
        require(
            w["seed"] == FIRST + i
            and w["minute"] == minute
            and len(block) == count
            and set(w["arms"]) == set(ARMS),
            "window",
        )
        require(
            sha(w["trace_hash"]) and len(w["lengths"]) == count and all(0 < n <= 1536 for n in w["lengths"]),
            "inputs",
        )
        if source:
            require(original[minute] == block, "wrong source")
        times = [x[1] for x in block]
        require(
            0 <= min(times) <= max(times) < 600000000
            and sorted(times) == times
            and all(y[0] == x[0] + 1 for x, y in zip(block, block[1:], strict=False)),
            "arrival clock",
        )
        ids.update(x[0] for x in block)
        plan = list(schedule(block, i))
        inputs.append(
            dict(
                seed=FIRST + i,
                prompts=[dict(rid=rid, tier=tier, topic=topic) for rid, _, tier, topic in plan],
            )
        )
        row = {"minute": minute, "peak400": peak(times)}
        for arm in ARMS:
            trial = w["arms"][arm]
            records = trial["records"]
            row[arm] = analyze(records, plan)
            reconstructed = [
                dict(e2e_ms=r[0], lag_ms=r[2], generated=r[5], limit=512, at=p[1])
                for r, p in zip(records, plan, strict=True)
            ]
            require(trial["summary"] == summarize(reconstructed), "summary mismatch")
            checks(arm, trial["counters"], records)
            counters[arm].update(trial["counters"])
            for other in ARMS[: ARMS.index(arm)]:
                overlap[f"{arm}/{other}"] += sum(
                    a[-1] == b[-1] for a, b in zip(records, w["arms"][other]["records"], strict=True)
                )
        windows.append(row)
    require(
        len(ids) == sum(COUNTS) and data["chosen"] == [list(p) for p in probes(inputs)],
        "duplicate or wrong probes",
    )
    total = {k: aggregate(windows, k) for k in ARMS}
    layout = {k: probe_summary(data, k) for k in ARMS}
    return dict(
        windows=windows,
        totals=total,
        probes=layout,
        counters=counters,
        overlap=overlap,
        paired={k: paired(data, "guarded", k) for k in ARMS[:-1]},
        decision=verdict(windows, total, layout),
    )


def print_report(r):
    print(
        "arm median_http_ms median_verified_ms short_ms audit_delta_p95_ms pass_pct ontime good_per_s exact_of_24"
    )
    for a in ARMS:
        t = r["totals"][a]
        v = t["all"]
        print(
            a,
            round(v["wire"], 2),
            round(v["p95"], 2),
            round(t["short"]["p95"], 2),
            round(v["extra"], 2),
            round(100 * v["passing"], 2),
            v["delivered"],
            round(v["goodput"], 4),
            r["probes"][a]["all"],
        )
    print(json.dumps(r["decision"], indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, default=DEFAULT)
    ap.add_argument("--source", type=Path)
    ap.add_argument("--export", type=Path, help="Private folder containing stable.json, raw/ and probes/")
    ap.add_argument("--summary", type=Path)
    ap.add_argument(
        "--require-pass", action="store_true", help="Exit 1 if the registered delivery gates fail"
    )
    a = ap.parse_args()
    if a.export:
        require(a.source and a.report != DEFAULT, "export to a new path and supply source")
        data = export(a.export / "stable.json", a.export / "raw", a.export / "probes")
    else:
        data = json.loads(a.report.read_bytes())
    result = verify(data, a.source)
    if a.export:
        with a.report.open("xb") as f:
            f.write(encode(data) + b"\n")
    if a.summary:
        with a.summary.open("xb") as f:
            f.write(encode(result) + b"\n")
    print_report(result)
    if a.require_pass and not result["decision"]["stable"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
