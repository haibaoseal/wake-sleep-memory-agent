"""Paired 2x2 replay, predeclared gates and independent calibration audit. CPU only."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median

from scripts import factor_quality as quality
from scripts import report_stable as previous
from scripts.factor_logits import TRACE
from scripts.factor_logits import verify as validate_logits
from scripts.factor_traces import ARMS, DEADLINES, FIRST, MINUTES, probes, schedule
from scripts.minute_traces import TRACE_SHA, select
from scripts.natural_traces import peak
from scripts.open_loop import digest, encode, summarize
from scripts.report_open_loop import require

ROOT = previous.ROOT
FOLDER = ROOT / "reports/perf/factor"
COUNTS = (265, 326, 480, 507, 319, 242)
PLAN = "6d8499ede2c3d6d6a42f75caac3d0da4a8f0a17516448a87e8a992bc9d3df252"
FIT = "0da5fdc17b51b6519b3a1a1d1d2fa632dce61a5e6cb3d9d36e76724286de9ae9"
LABELS = ("vLLM default", "vLLM draft 1", "Pinned FIFO", "Compact FIFO", "Order only", "Risk only", "Both")
COLUMNS = (*previous.COLS[:-1], "cause", "inverse", previous.COLS[-1])
META = dict(**previous.META, cutoff=300, hypotheses=digest(quality.PAIRS))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_fit():
    require(
        sha(ROOT / "docs/FACTOR_PLAN.txt") == PLAN and sha(quality.DEFAULT) == FIT,
        "protocol or calibration changed",
    )
    return quality.validate(json.loads(quality.DEFAULT.read_bytes()))


def reason(row, old=False):
    tag = previous.classification([*row[:13], row[-1]])
    require(
        len(row) == len(COLUMNS) and all(type(n) in (int, float) and 0 <= n <= 1 for n in row[13:15]),
        "contrast scores",
    )
    if old or tag in ("cap", "short", "repeat", "topic"):
        return tag
    return "ok" if quality.prediction(row[9:15], META["cutoff"]) else "margin"


def pack(trial, t, arm):
    from src.wake_engine.reliable import repeated

    x = trial
    require(
        (x["engine"], x["seed"], x["case"], x["trace_hash"]) == (arm, t["seed"], "factor", digest(t)),
        "trial identity",
    )
    require(x["summary"] == summarize(x["rows"]) and not x["summary"]["errors"], "incomplete")
    require(x["judge"] == META, "judge identity")
    rows = []
    for p, r in zip(t["prompts"], x["rows"], strict=True):
        require(
            (p["rid"], p["at"], len(p["ids"]), p["limit"]) == (r["rid"], r["at"], r["tokens"], r["limit"]),
            "trace drift",
        )
        a = r["audit"]
        n = len(r["out"])
        require(
            r["generated"] == n and r["finish"] == ("stop" if n < 512 else "length") and r["limit"] == 512,
            "EOS",
        )
        require(a["repetition"] == repeated(r["out"]), "repetition")
        row = [
            r["e2e_ms"],
            r["http_ms"],
            r["lag_ms"],
            a["wait_ms"],
            a["work_ms"],
            n,
            int(n < 512),
            int(a["nonempty"]),
            int(a["repetition"]),
            *a["scores"],
            previous.idcheck(r["out"]),
        ]
        require(
            a["qualified"] == (reason(row) == "ok") and a["old"] == (reason(row, True) == "ok"),
            "live verdict",
        )
        rows.append(row)
    return dict(
        records=rows,
        worker_ms=[r["worker_ms"] for r in x["rows"]],
        counters=x["counters"],
        summary=x["summary"],
    )


def export(folder):
    data = json.loads((folder / "factor.json").read_bytes())
    require(digest(data) == TRACE, "trace")
    windows = []
    versions = {}
    files = set((folder / "raw").glob("*.json"))
    for t in data["traces"]:
        w = dict(
            seed=t["seed"],
            minute=t["minute"],
            source=t["source"],
            trace_hash=digest(t),
            lengths=[len(p["ids"]) for p in t["prompts"]],
            arms={},
        )
        for arm in ARMS:
            f = folder / "raw" / f"{arm}-factor-{t['seed']}.json"
            files.remove(f)
            x = json.loads(f.read_bytes())
            require(versions.setdefault(arm, x["versions"]) == x["versions"], "version drift")
            w["arms"][arm] = pack(x, t, arm)
        windows.append(w)
    require(not files, "unexpected trials")
    chosen = [list(p) for p in probes(data["traces"])]
    outputs = {}
    for arm in ARMS:
        q = json.loads((folder / "probes" / (arm + ".json")).read_bytes())
        require((q["engine"], q["trace_hash"], q["chosen"]) == (arm, TRACE, chosen), "probe source")
        outputs[arm] = {k: list(map(previous.idcheck, v)) for k, v in q["runs"].items()}
    return dict(
        schema=1,
        trace=TRACE,
        source=TRACE_SHA,
        plan=PLAN,
        fit=FIT,
        judge=META,
        versions=versions,
        columns=list(COLUMNS),
        windows=windows,
        probes=outputs,
        chosen=chosen,
    )


def save(data, folder):
    folder.mkdir(parents=True, exist_ok=False)
    files = {}
    for w in data["windows"]:
        dest = folder / f"minute-{w['minute']:02}.json"
        dest.write_bytes(encode(w) + b"\n")
        files[dest.name] = digest(w)
    stub = dict(data, windows=files)
    (folder / "manifest.json").write_bytes(encode(stub) + b"\n")


def read(folder=FOLDER):
    doc = json.loads((folder / "manifest.json").read_bytes())
    hashes = doc["windows"]
    require(sorted(hashes) == [f"minute-{m:02}.json" for m in MINUTES], "window names")
    windows = []
    for name in sorted(hashes):
        w = json.loads((folder / name).read_bytes())
        require(digest(w) == hashes[name], "window hash")
        windows.append(w)
    return dict(doc, windows=windows)


def analyze(records, plan, old=False):
    xs = [(r, at, k, reason(r, old)) for r, (_, at, k, _) in zip(records, plan, strict=True)]
    duration = max(60, max(at + r[0] for r, at, _, _ in xs) / 1000)
    return {
        name: previous.stats([z for z in xs if not i or z[2] == i - 1], duration)
        for i, name in enumerate(previous.SLICES)
    }


def validate_drafts(c):
    """A terminal position can censor later offered guesses, including every guess."""
    require(
        c["readbacks"] == c["calls"] == c["depth_1"] + c["depth_2"]
        and c["depth_3"] == 0
        and c["draft_forwards"] == c["depth_1"] + 2 * c["depth_2"]
        and c["calls"] <= c["device_rows"] <= 8 * c["calls"],
        "draft launches",
    )
    require(
        0 <= c["hit_2"] <= c["tried_2"] <= c["hit_1"] <= c["tried_1"] <= c["device_rows"]
        and c["hit_1"] + c["hit_2"] == c["accepted"]
        and c["tried_1"] + c["tried_2"] == c["evaluated"] <= c["proposed"]
        and c["device_rows"] <= c["proposed"] + c["surplus"] <= 2 * c["device_rows"]
        and (c["depth_1"] or c["proposed"] + c["surplus"] == 2 * c["device_rows"]),
        "acceptance accounting",
    )


def validate_arm(t, plan, key):
    r = t["records"]
    summary = summarize(
        [
            dict(e2e_ms=x[0], lag_ms=x[2], generated=x[5], at=row[1], limit=512)
            for x, row in zip(r, plan, strict=True)
        ]
    )
    require(summary == t["summary"], "timing mismatch")
    require(
        all(
            type(v) in (int, float) and 0 <= v <= x[1] - x[2] + 0.003
            for v, x in zip(t["worker_ms"], r, strict=True)
        ),
        "worker interval",
    )
    c = t["counters"]
    previous.checks(key, c, r)
    if key not in ARMS[:2]:
        validate_drafts(c)
    if key in ("order", "both"):
        require(
            c["est_n"] == len(r) and c["proxy_misses"] == sum(not x[6] or x[8] or x[5] < 32 for x in r),
            "scheduler coverage",
        )
    if key in ("risk", "both"):
        require(
            c["checked_positions"] == sum(x[5] + x[6] for x in r)
            and 0 <= c["fast_positions"] <= c["checked_positions"],
            "position accounting",
        )
        require(
            0 <= c["reranked"] <= c["close_positions"] <= c["checked_positions"] - c["fast_positions"]
            and 0 <= c["cycle_breaks"] <= 4 * len(r),
            "risk accounting",
        )


def layout_scores(data, arm):
    seqs = data["probes"][arm]
    require(
        set(seqs) == set(previous.LAYOUTS)
        and all(len(v) == 24 and all(map(previous.sha, v)) for v in seqs.values()),
        "layouts",
    )
    live = [data["windows"][s - FIRST]["arms"][arm]["records"][i][-1] for s, i in data["chosen"]]

    def equal(xs):
        return sum(x == y for x, y in zip(seqs["1"], xs, strict=True))

    return dict(
        serial5=equal(seqs["5"]),
        serial8=equal(seqs["8"]),
        timed=equal(live),
        all=sum(len(set(v)) == 1 for v in zip(*seqs.values(), live, strict=True)),
    )


def effects(w):
    def contrast(metric):
        a, b, c, d = [w[arm]["all"][metric] for arm in ARMS[3:]]
        return dict(
            kernel=a - w["pinned"]["all"][metric],
            order=(b - a + d - c) / 2,
            risk=(c - a + d - b) / 2,
            interaction=d - b - c + a,
        )

    return {k: contrast(k) for k in ("p95", "goodput", "passing", "wire")}


def paired(data, left, right):
    c = Counter()
    for idx, w in enumerate(data["windows"]):
        plan = schedule(w["source"], idx)
        a, b = [w["arms"][k]["records"] for k in (left, right)]
        for x, y, (_, _, tier, _) in zip(a, b, plan, strict=True):
            c["same"] += int(x[-1] == y[-1])
            c["score_drift"] += int(x[-1] == y[-1] and x[9:15] != y[9:15])
            p = reason(x) == "ok"
            q = reason(y) == "ok"
            for tag, v, z in (
                ("pass", p, q),
                ("good", p and x[0] <= DEADLINES[tier], q and y[0] <= DEADLINES[tier]),
            ):
                c[tag + "_gain"] += int(v and not z)
                c[tag + "_loss"] += int(z and not v)
    return dict(c)


def verify(data, source=None):
    calibration = check_fit()
    require(
        calibration["cutoff"] == META["cutoff"]
        and data["judge"] == META
        and data["columns"] == list(COLUMNS),
        "calibration mismatch",
    )
    require(
        (data["schema"], data["trace"], data["fit"], data["source"], data["plan"])
        == (1, TRACE, FIT, TRACE_SHA, PLAN),
        "record identity",
    )
    require(set(data["versions"]) == set(data["probes"]) == set(ARMS), "variants")
    for arm in ARMS:
        v = dict(torch="2.11.0", triton="3.6.0", fastapi="0.136.3", uvicorn="0.49.0", transformers="4.49.0")
        if arm in ARMS[:2]:
            v.update(vllm="0.23.0", transformers="4.57.6")
        require(data["versions"][arm] == v, "worker versions")
    original = dict(select(source, rank=3)) if source else {}
    inputs = []
    out = []
    base = []
    counters = {k: Counter() for k in ARMS}
    rows = set()
    for i, (minute, n, w) in enumerate(zip(MINUTES, COUNTS, data["windows"], strict=True)):
        require(
            (w["minute"], w["seed"], len(w["source"])) == (minute, FIRST + i, n)
            and set(w["arms"]) == set(ARMS),
            "block mismatch",
        )
        require(
            previous.sha(w["trace_hash"])
            and len(w["lengths"]) == n
            and all(0 < x <= 1536 for x in w["lengths"]),
            "prompt counts",
        )
        if source:
            require(original[minute] == w["source"], "CSV")
        block = w["source"]
        times = [b[1] for b in block]
        require(
            0 <= min(times) <= max(times) < 600_000_000
            and sorted(times) == times
            and all(y[0] == x[0] + 1 for x, y in zip(block, block[1:], strict=False)),
            "clock",
        )
        rows.update(b[0] for b in block)
        plan = list(schedule(block, i))
        inputs.append(dict(seed=FIRST + i, prompts=[dict(rid=rid, topic=t, tier=k) for rid, _, k, t in plan]))
        a = dict(minute=minute, peak400=peak(times))
        b = {}
        for key in ARMS:
            x = w["arms"][key]
            validate_arm(x, plan, key)
            counters[key].update(x["counters"])
            a[key] = analyze(x["records"], plan)
            b[key] = analyze(x["records"], plan, True)
        a["effects"] = effects(a)
        out.append(a)
        base.append(b)
    require(
        len(rows) == sum(COUNTS) and data["chosen"] == [list(x) for x in probes(inputs)],
        "overlap or biased selection",
    )
    agg = {k: previous.aggregate(out, k) for k in ARMS}
    legacy = {k: previous.aggregate(base, k) for k in ARMS}
    pairs = [
        ("compact", "pinned"),
        ("order", "compact"),
        ("both", "risk"),
        ("risk", "compact"),
        ("both", "order"),
        ("both", "compact"),
        ("both", "base"),
        ("both", "v1"),
    ]
    med = {
        metric: {k: median([w["effects"][metric][k] for w in out]) for k in val}
        for metric, val in out[0]["effects"].items()
    }
    return dict(
        windows=out,
        totals=agg,
        legacy=legacy,
        probes={k: layout_scores(data, k) for k in ARMS},
        counters=counters,
        fit=calibration,
        effects=med,
        paired={a + "/" + b: paired(data, a, b) for a, b in pairs},
    )


def verdict(report):
    agg = report["totals"]
    g = agg["both"]
    refs = ARMS[:2]
    v = report["review"]

    def wins(w, ref):
        a, b = w["both"]["all"], w[ref]["all"]
        return a["p95"] < b["p95"] and a["goodput"] > b["goodput"]

    joint = [all(wins(w, r) for r in refs) for w in report["windows"]]
    metrics = v["calibrated"]["balanced"], v["legacy"]["balanced"]
    gates = dict(
        vectors=sum(report["vectors"].values()) == 480,
        exact=report["probes"]["both"]["all"] == 24,
        isolation=all(
            report["paired"][p]["same"] == sum(COUNTS)
            for p in ("compact/pinned", "order/compact", "both/risk")
        ),
        review=all(x is not None for x in metrics) and metrics[0] >= 0.65 and metrics[0] >= metrics[1],
        absolute=g["all"]["passing"] >= 0.70 and all(g[k]["passing"] >= 0.50 for k in previous.SLICES[1:]),
        relative=all(
            g[k]["passing"] + (0.03 if k == "all" else 0.05) >= agg[r][k]["passing"]
            for k in previous.SLICES
            for r in refs
        )
        and all(
            w["both"]["all"]["passing"] + 0.05 >= w[r]["all"]["passing"]
            for w in report["windows"]
            for r in refs
        )
        and all(
            report["legacy"]["both"]["all"]["passing"] + 0.03 >= report["legacy"][r]["all"]["passing"]
            for r in refs
        ),
        short=all(g["short"]["p95"] <= 1.05 * agg[r]["short"]["p95"] for r in refs),
        joint=sum(joint) >= 5,
        medians=all(
            g["all"]["p95"] < 0.95 * agg[r]["all"]["p95"]
            and g["all"]["goodput"] > 1.05 * agg[r]["all"]["goodput"]
            for r in refs
        ),
    )
    return dict(
        gates=gates,
        same_windows=joint,
        by_ref={r: sum(wins(w, r) for w in report["windows"]) for r in refs},
        stable=all(gates.values()),
    )


def audit(folder=FOLDER, source=None):
    from scripts.factor_sample import compare

    d = read(folder)
    r = verify(d, source)
    r["review"] = compare(d, json.loads((folder / "labels.json").read_bytes()))
    r["vectors"] = validate_logits(json.loads((folder / "numbers.json").read_bytes()), d)
    r["decision"] = verdict(r)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path)
    ap.add_argument("--folder", type=Path, default=FOLDER)
    ap.add_argument("--export", type=Path)
    ap.add_argument("--summary", type=Path)
    ap.add_argument("--require-pass", action="store_true")
    a = ap.parse_args()
    if a.export:
        require(
            a.folder.resolve() != FOLDER.resolve() and a.source and not a.require_pass,
            "export to a new private folder",
        )
        d = export(a.export)
        r = verify(d, a.source)
        save(d, a.folder)
    else:
        r = audit(a.folder, a.source)
        print(json.dumps(r["decision"]))
    print("arm delivery_p95 short_p95 accept_pct good/s old_accept_pct exact/24")
    for k in ARMS:
        x = r["totals"][k]
        print(
            k,
            round(x["all"]["p95"], 2),
            round(x["short"]["p95"], 2),
            round(100 * x["all"]["passing"], 2),
            round(x["all"]["goodput"], 4),
            round(100 * r["legacy"][k]["all"]["passing"], 2),
            r["probes"][k]["all"],
        )
    if a.summary:
        with a.summary.open("xb") as f:
            f.write(encode(r) + b"\n")
    if a.require_pass and not r["decision"]["stable"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
