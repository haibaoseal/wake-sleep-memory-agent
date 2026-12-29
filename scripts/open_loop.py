"""Produce one public synthetic arrival trace and replay it outside the engine process."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import time
from pathlib import Path

# name, schedule, mean starts/s, max output (0 means alternating 4/28), system prefix
CASES = {
    "solo": ("even", 2, 16, False),
    "shared": ("poisson", 12, 16, True),
    "mixed": ("poisson", 24, 0, True),
    "burst": ("burst", 32, 16, False),
    "route": ("poisson", 40, 1, True),
    "saturation": ("even", 80, 32, True),
}
SWEEP = {f"route{q}": ("poisson", q, 1, True) for q in (10, 40, 80, 160)}
GENERATION = {name: spec for name, spec in CASES.items() if name != "route"}
GENERATION.update(long=("even", 32, 64, False), ragged=("poisson", 32, 24, False))
WORKLOADS = {**CASES, **SWEEP, **GENERATION, "varied": ("even", 32, 64, False)}


def encode(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def percentile(values, p):
    return sorted(values)[max(0, math.ceil(len(values) * p / 100) - 1)]


def arrivals(kind, rate, count, seed):
    """Absolute times. No model feedback, rate adaptation or semaphore."""
    rng = random.Random(seed)
    if kind == "poisson":
        t = 0.0
        result = []
        for _ in range(count):
            result.append(round(t * 1000, 4))
            t += rng.expovariate(rate)
        return result
    if kind == "burst":
        return [1000 * ((i // 8) * 8) / rate for i in range(count)]
    if kind == "even":
        return [1000 * i / rate for i in range(count)]
    raise ValueError(kind)


def prepare(tokenizer, case, seed, count):
    kind, rate, limit, shared = WORKLOADS[case]
    rng = random.Random(seed + 123)
    start = arrivals(kind, rate, count, seed)
    prompts = []
    labels = ["urgent", "routine"]
    machines = ["gpu", "network", "storage", "database"]
    manual = " ".join(f"Rack {i}: triage the affected cluster before failover." for i in range(40))
    for i in range(count):
        code = f"{seed:04d}-{i:03d}-{rng.randrange(10000):04d}"
        label = rng.randrange(2)
        system = f"Run {seed}. " + (manual if shared else f"Ticket {code}.")
        if case.startswith("route"):
            text = "Return the single letter U for urgent or R for routine. "
            text += f"Ticket {code}, status: {labels[label]}. Letter:"
        else:
            text = (
                f"Ticket {code}. The {rng.choice(machines)} queue is {labels[label]}. Give one check to run."
            )
        if case == "ragged":
            rng2 = random.Random(seed * 1000 + i)
            text += " " + " ".join(
                f"Host {j} reported {rng2.choice(machines)} delay." for j in range(rng2.randrange(1, 25))
            )
            limit = rng2.choice((8, 16, 24, 32, 48))
        chat = [{"role": "system", "content": system}, {"role": "user", "content": text}]
        ids = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)
        prompts.append({"ids": ids, "limit": limit or (4, 28)[i % 2], "rid": seed * 1000 + i, "at": start[i]})
        if case.startswith("route"):
            expected = tokenizer.encode(("U", "R")[label], add_special_tokens=False)
            assert len(expected) == 1
            prompts[-1]["expected"] = expected[0]
    return {"case": case, "seed": seed, "rate": rate, "kind": kind, "prompts": prompts}


def make_traces(model, path, count, rounds, seed, sweep=False, generation=False, varied=False):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    cases = SWEEP if sweep else GENERATION if generation else CASES
    # In a sweep, rescale the same Poisson intervals for the same questions.
    entries = [
        prepare(tok, case, seed + 100 * r + (0 if sweep else i), count)
        for r in range(rounds)
        for i, case in enumerate(cases)
    ]
    warm = [prepare(tok, case, seed + 7000 + i, 8) for i, case in enumerate(cases)]
    bundle = {"traces": entries, "warm": warm}
    if generation:
        bundle["prime"] = [
            prepare(tok, case, seed + 4000 + i, 24)
            for i, case in enumerate(("shared", "mixed", "burst", "ragged", "saturation"))
        ]
    if varied:
        from scripts.varied_prompts import prepare_varied

        if count != 48:
            raise ValueError("The varied control uses all 48 prompts")
        entries = [prepare_varied(tok, seed + 100 * i) for i in range(rounds)]
        bundle["traces"] = entries
    if sweep:
        bundle["prime"] = [
            prepare(tok, case, seed + 6000 + i, 128)
            for i, case in enumerate(("route40", "route80", "route160", "route40"))
        ]
    with path.open("xb") as output:
        output.write(encode(bundle))
    for entry in entries[: 1 if varied else len(cases)]:
        lengths = [len(row["ids"]) for row in entry["prompts"]]
        print(entry["case"], min(lengths), max(lengths), entry["prompts"][-1]["at"])


def summarize(rows):
    ok = [r for r in rows if "error" not in r]
    if not ok:
        raise ValueError("No successful requests")
    seconds = max(r["at"] + r["e2e_ms"] for r in rows) / 1000
    lat = [r["e2e_ms"] for r in ok]
    stats = {
        "requests": len(rows),
        "errors": len(rows) - len(ok),
        "duration_s": round(seconds, 5),
        "p50_ms": percentile(lat, 50),
        "p95_ms": percentile(lat, 95),
        "max_ms": max(lat),
        "lag_p95_ms": percentile([r["lag_ms"] for r in rows], 95),
        "rps": round(len(ok) / seconds, 4),
        "output_tps": round(sum(r.get("generated", r["limit"]) for r in ok) / seconds, 3),
        "within_500_ms": sum(t <= 500 for t in lat),
    }
    if rows and "expected" in rows[0]:
        stats["correct"] = sum(r["expected"] == r["out"][0] for r in ok)
    return stats


async def trial(client, trace, warm=False, verifier=None):
    import aiohttp

    async with client.post("/reset") as r:
        r.raise_for_status()
        before = await r.json()
    rows = trace["prompts"]
    bodies = [
        encode(row["lookup"] if "lookup" in row else {k: row[k] for k in ("ids", "limit", "rid")})
        for row in rows
    ]

    async def one(i, row):
        at = 0 if warm else row["at"]
        planned = base + at / 1000
        await asyncio.sleep(max(0, planned - time.monotonic()))
        actual = time.monotonic()
        result = {k: v for k, v in row.items() if k in {"rid", "limit", "expected"}}
        result.update(at=at, lag_ms=round((actual - planned) * 1000, 3), tokens=len(row["ids"]))
        lookup = "lookup" in row
        try:
            async with client.post(
                "/v1/lookup/inventory" if lookup else "/generate",
                data=bodies[i],
                headers={"Content-Type": "application/json"},
            ) as r:
                raw = await r.read()
                finish = time.monotonic()
                r.raise_for_status()
                payload = json.loads(raw)
                if lookup:
                    result.update(generated=0, finish="lookup", out=[], record=raw.decode("utf-8"))
                elif trace.get("natural"):
                    length = len(payload["ids"])
                    reason = "length" if length == row["limit"] else "stop"
                    if length > row["limit"] or payload.get("finish") != reason:
                        raise ValueError("Invalid termination")
                    result.update(generated=length, finish=reason)
                elif len(payload["ids"]) != row["limit"]:
                    raise ValueError("Output length changed")
                if not lookup:
                    result.update(out=payload["ids"], worker_ms=payload["worker_ms"])
                    if verifier is not None:
                        result["http_ms"] = round((finish - planned) * 1000, 3)
                        result["audit"] = await verifier.check(row["topic"], payload["ids"])
                        finish = time.monotonic()
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            finish = time.monotonic()
            result["error"] = type(exc).__name__
        result["e2e_ms"] = round((finish - planned) * 1000, 3)
        return result

    base = time.monotonic() + 0.05
    results = await asyncio.gather(*(one(i, row) for i, row in enumerate(rows)))
    async with client.get("/stats") as r:
        r.raise_for_status()
        after = await r.json()
    delta = {k: round(v - before["counters"][k], 4) for k, v in after["counters"].items()}
    return dict(
        engine=before["variant"],
        versions=before["versions"],
        case=trace["case"],
        seed=trace["seed"],
        trace_hash=digest(trace),
        counters=delta,
        summary=summarize(results),
        rows=results,
    )


async def run(args):
    import aiohttp

    data = json.loads(args.trace.read_bytes())
    args.output.mkdir(exist_ok=True, parents=True)
    url = f"http://127.0.0.1:{args.port}"
    async with aiohttp.ClientSession(
        base_url=url,
        connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=10),
        timeout=aiohttp.ClientTimeout(total=150),
        trust_env=False,
    ) as client:
        if not args.no_warm:
            # Prime kernels and allocator; do not carry prompt KV into a timed trace.
            for trace in data["warm"]:
                # Include single arrivals and cached suffixes as well as a concurrent wave.
                head = trace["prompts"][:1]
                result = await trial(client, dict(trace, prompts=head), True)
                if result["summary"]["errors"]:
                    raise RuntimeError("Single warmup failed")
                wave = [dict(row, at=0 if i == 0 else 350) for i, row in enumerate(trace["prompts"])]
                result = await trial(client, dict(trace, prompts=wave))
                print("warm", trace["case"], result["summary"]["errors"], flush=True)
                if result["summary"]["errors"]:
                    raise RuntimeError("Warmup failed")
            for trace in data.get("prime", []):
                result = await trial(client, trace)
                print("prime", trace["case"], result["summary"]["duration_s"], flush=True)
                if result["summary"]["errors"]:
                    raise RuntimeError("Priming failed")
        items = [
            t
            for t in data["traces"]
            if t["case"] in args.cases and (args.seeds is None or t["seed"] in args.seeds)
        ]
        if not items:
            raise ValueError("No matching trace")
        if args.reverse:
            items.reverse()
        for trace in items:
            verifier = getattr(args, "verifier", None)
            res = await trial(client, trace, verifier=verifier)
            if verifier is not None:
                res["judge"] = verifier.meta
            key = f"{res['engine']}-{res['case']}-{res['seed']}"
            with (args.output / (key + ".json")).open("xb") as f:
                f.write(encode(res))
            print(key, res["summary"], flush=True)
            if res["summary"]["errors"]:
                raise RuntimeError("Transport or worker error")
            await asyncio.sleep(0.3)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, help="Make traces instead of driving a worker")
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--count", type=int, default=40)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=301)
    ap.add_argument("--seeds", nargs="+", type=int)
    known = [
        *WORKLOADS,
        "contract",
        "minute",
        "essay",
        "paced",
        "azure",
        "shift",
        "fresh",
        "open",
        "flood",
        "switch",
        "check",
    ]
    ap.add_argument("--cases", nargs="+", choices=known, default=known)
    ap.add_argument("--route-sweep", action="store_true", help="Generate matched single-token load levels")
    ap.add_argument("--port", type=int, default=19085)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--no-warm", action="store_true")
    ap.add_argument("--generation", action="store_true", help="Generate the seven multi-token workloads")
    ap.add_argument("--varied", action="store_true", help="Use the 48-question control and generation warmup")
    args = ap.parse_args()
    if args.varied:
        args.generation = True
    if args.generation and args.route_sweep:
        ap.error("Select one suite")
    if args.model:
        if args.trace.exists() or not 1 <= args.count <= 128 or args.rounds < 1:
            ap.error("Use a new trace file, positive rounds and 1–128 requests per trace")
        make_traces(
            args.model,
            args.trace,
            args.count,
            args.rounds,
            args.seed,
            args.route_sweep,
            args.generation,
            args.varied,
        )
    elif args.output:
        asyncio.run(run(args))
    else:
        ap.error("Set --model or --output")


if __name__ == "__main__":
    main()
