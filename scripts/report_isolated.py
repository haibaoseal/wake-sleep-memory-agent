"""Derive latency, quality and same-trial gates from matched, isolated runs."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from scripts.isolated_traces import CASES, PROBES, schedule
from scripts.open_loop import digest, percentile, summarize
from scripts.report_adaptive import joint_wins
from scripts.report_generation import COUNTERS, matchup
from scripts.report_open_loop import compare, require

FIELDS = (
    "calls",
    "proposed",
    "accepted",
    "evaluated",
    "bypasses",
    "observations",
    "probes",
    "changes",
    "pressure_changes",
    "acceptance_changes",
    "busy",
    "cold",
    "draft_forwards",
    "draft_captures",
    "device_rows",
    "backfill",
    "surplus",
    "readbacks",
    "ordinary_us",
    "ordinary_steps",
    "verify_us",
    "shortened",
    *(f"depth_{i}" for i in range(4)),
    *(f"tried_{i}" for i in range(1, 4)),
    *(f"hit_{i}" for i in range(1, 4)),
)

DEFAULT = Path(__file__).resolve().parents[1] / "reports/perf/isolated.json"
REFS = ("base", "v1", "v2", "v3")
NEURAL = ("fixed2", "steady", "device")
ENGINES = (*REFS, "direct", *NEURAL)


def experiment(replication):
    if replication:
        return ("open", "flood", "check"), ("base", "v1", "steady"), ("base", "v1"), "steady"
    return CASES, ENGINES, REFS, "device"


def export(folder, trace, scores, replication=False):
    _, engines, _, candidate = experiment(replication)
    data = {"versions": {}, "trials": []}
    for t in json.loads(trace.read_bytes())["traces"]:
        case, seed = t["case"], t["seed"]
        row = dict(
            case=case,
            seed=seed,
            trace_hash=digest(t),
            arms={},
            inputs=[digest(p["ids"]) for p in t["prompts"]],
            lengths=[len(p["ids"]) for p in t["prompts"]],
        )
        outputs = {}
        for engine in engines:
            name = f"{engine}-{case}-{seed}.json"
            r = json.loads((folder / name).read_bytes())
            require(
                (engine, seed, case, row["trace_hash"])
                == tuple(r[k] for k in ("engine", "seed", "case", "trace_hash")),
                "unpaired",
            )
            require(data["versions"].setdefault(engine, r["versions"]) == r["versions"], "versions")
            rows = r["rows"]
            for p, item in zip(t["prompts"], rows, strict=True):
                require(
                    "error" not in item and item["rid"] == p["rid"] and item["at"] == p["at"],
                    "input failed or did not match",
                )
                require(
                    item["tokens"] == len(p["ids"]) and item["limit"] == p["limit"] == len(item["out"]),
                    "changed lengths",
                )
                require(all(type(v) is int and 0 <= v < 151936 for v in item["out"]), "invalid token")
            require(summarize(rows) == r["summary"], "mismatched raw summary")
            outputs[engine] = [i["out"] for i in rows]
            c = r["counters"]
            if engine in REFS:
                counters = c
            else:
                counters = {
                    k: c[f"ws_inference_{k}_total"] for k in (*COUNTERS, "prefix_queries", "prefix_hits")
                }
                if engine in NEURAL:
                    counters.update({k: c[k] for k in FIELDS})
            row["arms"][engine] = dict(
                latency=[i["e2e_ms"] for i in rows],
                lag=[i["lag_ms"] for i in rows],
                worker=[i["worker_ms"] for i in rows],
                output_hash=digest(outputs[engine]),
                summary=r["summary"],
                counters=counters,
                scores=json.loads((scores / name).read_bytes()),
            )
        row["agreement"] = {a: compare(outputs[candidate], v) for a, v in outputs.items() if a != candidate}
        against_base = {a: compare(outputs["base"], v) for a, v in outputs.items()}
        for level in ("first", "exact"):
            row["base_" + level] = {a: scores[level] for a, scores in against_base.items()}
        data["trials"].append(row)
    return data


def validate_counters(arm, c, n, inputs, output_tokens):
    require(
        all(math.isfinite(x) and x >= 0 and (k == "queue_ms" or int(x) == x) for k, x in c.items()),
        "bad counter",
    )
    if arm in REFS:
        require(c["cached_tokens"] == 0, "vLLM prefix reuse")
        if arm != "base":
            require(
                0 < c["calls"]
                and c["proposed"] == c["calls"] * int(arm[1])
                and c["accepted"] <= c["proposed"],
                "vLLM draft telemetry",
            )
        return
    require(
        c["sequences"] == n
        and c["prefill_tokens"] == inputs
        and not any(
            c[k]
            for k in (
                "prefix_queries",
                "prefix_hits",
                "prefix_cached_tokens",
                "waiting_prefixes",
                "discarded",
                "static_fallbacks",
            )
        ),
        "isolation or routing failure",
    )
    require(
        0 < c["graph_replays"] == c["forwards"] == c["host_reads"] + c["extra_steps"] <= 4 * c["host_reads"],
        "readback accounting",
    )
    if arm == "direct":
        require(not set(c).intersection(FIELDS), "unexpected drafter")
        return
    depth = [c[f"depth_{j}"] for j in range(4)]
    require(
        c["observations"] == sum(depth) == c["bypasses"] + c["calls"]
        and 0 < c["calls"] == sum(depth[1:]) == c["readbacks"] <= c["host_reads"]
        and c["draft_forwards"] == sum(j * x for j, x in enumerate(depth)),
        "horizon accounting",
    )
    require(
        c["changes"] == c["pressure_changes"] + c["acceptance_changes"]
        and c["probes"] <= depth[1]
        and c["busy"] <= sum(depth)
        and c["shortened"] <= sum(depth),
        "detector accounting",
    )
    if arm != "device":
        require(not c["changes"] and not c["shortened"], "unexpected detection")
    if arm == "fixed2":
        require(not depth[3] and not c["probes"], "invalid fixed depth")
    attempts = [c[f"tried_{i}"] for i in (1, 2, 3)]
    hits = [c[f"hit_{i}"] for i in (1, 2, 3)]
    require(
        c["calls"] <= c["device_rows"] <= 8 * c["calls"]
        and c["device_rows"] <= c["proposed"] + c["surplus"] <= 3 * c["device_rows"]
        and 0 <= c["accepted"] == sum(hits) <= c["evaluated"] == sum(attempts) <= c["proposed"]
        and c["accepted"] <= output_tokens - n
        and all(h <= a <= b for h, a, b in zip(hits, attempts, [c["device_rows"], *hits[:2]], strict=True)),
        "censored draft accounting",
    )


def validate(t, arm, candidate):
    e = t["arms"][arm]
    starts = schedule(t["case"], t["seed"])
    n = len(starts)
    check = t["case"] == "check"
    limit = 16 if check else 64
    require(
        len(t["lengths"]) == n == len(t["inputs"]) == len(set(t["inputs"]))
        and all(0 < length <= 2048 - limit for length in t["lengths"]),
        "bad inputs",
    )
    rows = []
    for at, dt, lag, w in zip(starts, e["latency"], e["lag"], e["worker"], strict=True):
        require(
            all(math.isfinite(x) and x >= 0 for x in (dt, lag, w)) and dt + 0.01 >= lag + w,
            "impossible timing",
        )
        rows.append(dict(at=at, e2e_ms=dt, lag_ms=lag, limit=limit))
    require(summarize(rows) == e["summary"], "timing mismatch")
    validate_counters(arm, e["counters"], n, sum(t["lengths"]), n * limit)
    q = e["scores"]
    require(q["trace_hash"] == t["trace_hash"] and q["output_hash"] == e["output_hash"], "score pairing")
    require(
        0 <= q["argmax"] <= q["ties"] <= q["within_half"] <= q["tokens"] == n * limit
        and 0 <= q["eos"] <= n
        and n <= q["natural"] <= n * limit
        and 0 <= q["natural_ties"] <= min(q["natural"], q["ties"])
        and q["natural"] - q["natural_ties"] <= q["tokens"] - q["ties"]
        and 0 <= q["max_gap"] < math.inf,
        "bad scores",
    )
    require(
        [x[0] for x in q["answers"]] == (list(range(len(PROBES))) if check else [])
        and all(ans in (0, 1) for _, ans in q["answers"]),
        "answer coverage",
    )
    if arm != candidate:
        a = t["agreement"][arm]
        if arm == "base":
            initial = q["initial"]
            require(
                initial["other_hash"] == t["arms"][candidate]["output_hash"]
                and set(initial["counts"]) == {"base", candidate, "both", "neither"}
                and all(type(v) is int and v >= 0 for v in initial["counts"].values())
                and sum(initial["counts"].values()) == n - a["first"]
                and 0 <= initial["max_gap"] < math.inf,
                "disputed initial tokens",
            )
        require(
            0 <= a["exact"] <= a["first"] <= n
            and a["exact"] * limit <= a["positions"] <= n * limit - (n - a["first"])
            and (a["exact"] == n)
            == (a["positions"] == n * limit)
            == (e["output_hash"] == t["arms"][candidate]["output_hash"]),
            "agreement accounting",
        )


def quality(rows, arm, candidate):
    scores = [t["arms"][arm]["scores"] for t in rows]
    q = {
        k: sum(s[k] for s in scores)
        for k in ("tokens", "argmax", "ties", "within_half", "natural", "natural_ties", "eos")
    }
    q["max_gap"] = max(s["max_gap"] for s in scores)
    q["hits"] = sum(hit for s in scores for _, hit in s["answers"])
    q["matches_base_first"] = sum(t["base_first"][arm] for t in rows)
    q["matches_base_exact"] = sum(t["base_exact"][arm] for t in rows)
    q["probes"] = sum(len(s["answers"]) for s in scores)
    q["logit_gate"] = q["ties"] >= 0.98 * q["tokens"] and q["max_gap"] <= 0.75
    if arm == "base":
        q["initial"] = {
            k: sum(s["initial"]["counts"][k] for s in scores) for k in ("base", candidate, "both", "neither")
        }
        q["initial_max_gap"] = max(s["initial"]["max_gap"] for s in scores)
    return q


def summary(trials, arm, candidate):
    entries = [t["arms"][arm] for t in trials]
    out = {k: median(e["summary"][k] for e in entries) for k in ("p50_ms", "p95_ms", "output_tps")}
    out["worst_p95_ms"] = max(e["summary"]["p95_ms"] for e in entries)
    out["max_dispatch_p95_ms"] = max(e["summary"]["lag_p95_ms"] for e in entries)
    if trials[0]["case"] == "switch":
        out["phase_p95_ms"] = [
            median(percentile(e["latency"][i:j], 95) for e in entries) for i, j in ((0, 16), (16, 48))
        ]
    out["counters"] = {
        k: round(math.fsum(e["counters"][k] for e in entries), 4) for k in entries[0]["counters"]
    }
    if arm != candidate:
        out["agreement"] = {
            k: sum(t["agreement"][arm][k] for t in trials) for k in ("exact", "first", "positions")
        }
    return out


def verify(data, replication=False):
    cases, engines, refs, candidate = experiment(replication)
    first_seed = 9101 if replication else 8101
    rows = data["trials"]
    versions = data["versions"]
    require(
        len(rows) == 6 * len(cases) == len({t["trace_hash"] for t in rows}) and set(versions) == set(engines),
        "missing trials",
    )
    require(
        all(versions[k] == versions["base"] for k in refs)
        and versions["base"]["vllm"] == "0.23.0"
        and all(versions[k] == versions[candidate] for k in engines if k not in refs),
        "version mismatch",
    )
    require(
        all(len({v[p] for v in versions.values()}) == 1 for p in ("torch", "triton", "fastapi", "uvicorn")),
        "stack mismatch",
    )
    metrics = {}
    for idx, name in enumerate(cases):
        trials = sorted((t for t in rows if t["case"] == name), key=lambda t: t["seed"])
        require(
            [t["seed"] for t in trials] == [first_seed + 100 * j + idx for j in range(6)], "seed coverage"
        )
        for t in trials:
            require(
                set(t["arms"]) == set(engines) and set(t["agreement"]) == set(engines) - {candidate},
                "arm coverage",
            )
            for a in engines:
                validate(t, a, candidate)
            n = len(t["inputs"])
            for level in ("first", "exact"):
                counts = t["base_" + level]
                require(
                    set(counts) == set(engines)
                    and counts["base"] == n
                    and counts[candidate] == t["agreement"]["base"][level],
                    "base agreement",
                )
                for a, match in t["agreement"].items():
                    # Hamming counts on the same ordered prompts must obey the triangle inequality.
                    x, y, z = n - counts[a], n - match[level], n - counts[candidate]
                    require(0 <= x <= n and abs(y - z) <= x <= y + z, "inconsistent agreement distances")
            for a in engines:
                same = t["arms"][a]["output_hash"] == t["arms"]["base"]["output_hash"]
                require(
                    0 <= t["base_exact"][a] <= t["base_first"][a] <= n and same == (t["base_exact"][a] == n),
                    "base sequence agreement",
                )
        s = {a: summary(trials, a, candidate) for a in engines}
        for a in (k for k in engines if k not in refs):
            s[a]["joint_wins"] = joint_wins(trials, a, refs)
        s["comparisons"] = {
            r: dict(
                p95_ms=matchup(trials, s, candidate, "p95_ms", -1, r),
                output_tps=matchup(trials, s, candidate, "output_tps", 1, r),
                same_trial_wins=joint_wins(trials, candidate, (r,)),
            )
            for r in engines
            if r != candidate
        }
        s["stable"] = (
            None
            if name == "check"
            else (
                s[candidate]["joint_wins"] >= 5
                and all(s["comparisons"][r][k]["gate"] for k in ("p95_ms", "output_tps") for r in refs)
            )
        )
        metrics[name] = s
    sets = [
        {k for t in rows if t["case"] == name for k in t["inputs"]} for name in ("open", "flood", "check")
    ]
    require(
        list(map(len, sets)) == [48, 48, 24] and len(set().union(*sets)) == (72 if replication else 120),
        "prompt cohort",
    )
    if replication:
        indexed = {t["seed"]: t for t in rows}
        for i in range(first_seed, first_seed + 600, 100):
            require(
                indexed[i]["inputs"] == indexed[i + 1]["inputs"]
                and indexed[i]["lengths"] == indexed[i + 1]["lengths"],
                "changed paired prompts",
            )
    q = {a: quality(rows, a, candidate) for a in engines}
    first = sum(t["agreement"]["base"]["first"] for t in rows)
    n = sum(len(t["inputs"]) for t in rows)
    ok = (
        first >= 0.975 * n
        and q[candidate]["hits"] + 6 >= q["base"]["hits"]
        and all(q[a]["logit_gate"] for a in (*refs, candidate))
    )
    return dict(
        results=metrics,
        quality=q,
        quality_pass=ok,
        paired=n,
        first=first,
        exact=sum(t["agreement"]["base"]["exact"] for t in rows),
        stable=ok and all(metrics[k]["stable"] for k in cases if k != "check"),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, default=DEFAULT)
    ap.add_argument("--trace", type=Path)
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--scores", type=Path)
    ap.add_argument("--replication", action="store_true")
    args = ap.parse_args()
    candidate = experiment(args.replication)[3]
    if args.raw or args.scores or args.trace:
        if not (args.raw and args.scores and args.trace):
            ap.error("Need --raw, --trace and --scores")
        data = export(args.raw, args.trace, args.scores, args.replication)
        data["summary"] = verify(data, args.replication)
        with args.report.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
            f.write("\n")
    else:
        data = json.loads(args.report.read_bytes())
        require(verify(data, args.replication) == data["summary"], "summary drift")
    overall = data["summary"]
    print("quality", overall["quality_pass"], "stable across workloads", overall["stable"])
    for case, s in overall["results"].items():
        a = s[candidate]
        print(
            case,
            "p95",
            round(a["p95_ms"], 2),
            "tok/s",
            round(a["output_tps"], 2),
            "joint wins",
            a["joint_wins"],
            "timing gate",
            s["stable"],
        )


if __name__ == "__main__":
    main()
