"""Closed-loop HTTP load test for one offline HF checkpoint, with isolated state."""

from __future__ import annotations

import argparse
import json
import math
import os
import secrets
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import yaml
from tokenizers import Tokenizer

from scripts.test_local_model import gpu_memory, ingest, sample_memory, serving

FACTS = [
    ("Juniper Relay", "Cobalt"),
    ("Orion Cloud", "Blue River"),
    ("Gateway Alpha", "North Wind"),
    ("Nimbus", "Violet"),
    ("Copper Ridge", "Amber Star"),
    ("Lighthouse", "Silver Maple"),
    ("Aspen", "Crimson Lake"),
    ("Cedar Station", "Winter Sky"),
]


SHARED_HANDBOOK_SENTENCES = [
    "Section 1: Verify every relay station call sign against the active episodic memory register before answering.",
    "Section 2: Deprecated call signs must never be reported when a newer authoritative override exists in memory.",
    "Section 3: Respond concisely with the exact call sign string without adding speculative commentary or notes.",
    "Section 4: Regional dispatch centers synchronize active state tables every cycle under monotonic generation locks.",
    "Section 5: Audit trails record each state mutation using deterministic SHA-256 hash chaining ordered by sequence id.",
    "Section 6: Read-only telemetry queries operate under bounded concurrency with explicit backpressure and queue deadlines.",
    "Section 7: Shared prompt prefixes remain immutable once indexed into the physical KV page pool across requests.",
    "Section 8: Operators monitor TTFT, end-to-end tail latency, KV page occupancy, and prefix hit rates on Prometheus.",
]


def build_shared_system_prompt(target_words: int) -> str:
    """Build a realistic varied multi-sentence system prompt of approximately ``target_words`` words."""
    if target_words <= 0:
        return ""
    parts = ["Operations Handbook (Shared System Context):"]
    words = len(parts[0].split())
    idx = 0
    while words < target_words:
        clause = f"[Clause {idx + 1}] {SHARED_HANDBOOK_SENTENCES[idx % len(SHARED_HANDBOOK_SENTENCES)]}"
        parts.append(clause)
        words += len(clause.split())
        idx += 1
    return " ".join(parts)


def percentile(values, p):
    if not values:
        return None
    return round(sorted(values)[math.ceil(len(values) * p / 100) - 1], 2)


def request_one(client, index, facts, context_words=0, unique=False):
    name, expected = facts[index % len(facts)]
    question = f"What is the call sign for {name}?"
    if unique:
        question = f"Request {index:05d}. " + question
    if context_words and index % 4 == 3:
        question = "Background notes:" + " context" * context_words + "\n" + question
    started = time.perf_counter()
    try:
        response = client.post("/v1/wake/query", json={"question": question})
        elapsed = (time.perf_counter() - started) * 1000
        if not response.is_success:
            return {"error": str(response.status_code), "ms": elapsed}
        data = response.json()
        return {
            "ms": round(elapsed, 2),
            "answer": data["answer"],
            "expected": expected,
            "version": data["active_lora_version"],
            "ttft_ms": data["ttft_ms"],
            "retrieved": data["retrieved_count"],
            "queue_ms": data.get("queue_ms"),
            "batch_size": data.get("batch_size", 1),
        }
    except httpx.TransportError as exc:
        return {"error": type(exc).__name__, "ms": (time.perf_counter() - started) * 1000}


def measure(client, tokenizer, count, concurrency, facts, context_words=0, unique=False):
    samples = []
    stop = threading.Event()
    sampler = threading.Thread(target=sample_memory, args=(["load"], samples, stop), daemon=True)
    sampler.start()
    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            start = time.perf_counter()
            rows = list(pool.map(lambda i: request_one(client, i, facts, context_words, unique), range(count)))
            seconds = time.perf_counter() - start
    finally:
        stop.set()
        sampler.join()
    good = [r for r in rows if "error" not in r]
    if not samples:
        raise RuntimeError("No GPU samples collected during the load test")
    tokens = sum(len(tokenizer.encode(r["answer"], add_special_tokens=False).ids) for r in good)
    return {
        "concurrency": concurrency,
        "requests": count,
        "elapsed_s": round(seconds, 3),
        "errors": dict(Counter(r["error"] for r in rows if "error" in r)),
        "exact_answers": sum(r["answer"].casefold() == r["expected"].casefold() for r in good),
        "qps": round(len(good) / seconds, 2),
        "visible_tokens_s": round(tokens / seconds, 2),
        "http_ms": {f"p{p}": percentile([r["ms"] for r in good], p) for p in (50, 95, 99)},
        "model_ttft_p50_ms": percentile([r["ttft_ms"] for r in good], 50),
        "queue_p95_ms": percentile([r["queue_ms"] for r in good if r["queue_ms"] is not None], 95),
        "batch_counts_by_request": dict(Counter(r["batch_size"] for r in good)),
        "gpu_peak_mib": max(s["mib_used"] for s in samples),
        "gpu_samples": len(samples),
        "rows": rows,
    }


def compare_answers(baseline, run):
    """Pair by submission order, even when responses finish out of order."""
    for key in ("model", "max_new_tokens", "long", "mixed", "context_words", "shared_prefix_words",
                "empty_prefix_cache", "unique_requests"):
        if baseline.get(key, False) != run.get(key, False):
            raise ValueError(f"Unmatched load profiles for {key}")
    by_level = {level["concurrency"]: level for level in baseline["levels"]}
    for level in run["levels"]:
        original = by_level[level["concurrency"]]
        pairs = list(zip(original["rows"], level["rows"], strict=True))
        if original["errors"] or level["errors"]:
            raise ValueError("Comparison requires all requests to succeed")
        if any(a["expected"] != b["expected"] or a["version"] != b["version"] for a, b in pairs):
            raise ValueError("Input order or adapter changed")
        level["changed_indices"] = [i for i, (a, b) in enumerate(pairs) if a["answer"] != b["answer"]]
        level["changed_answers"] = len(level["changed_indices"])
        level["qps_ratio"] = round(level["qps"] / original["qps"], 3)


def empty_cache(client):
    """Empty KV only after all admitted work, including decoder teardown, has finished."""
    headers = {"Authorization": "Bearer " + os.environ["WS_MAINTENANCE_KEY"]}

    def post(action):
        response = client.post(f"/v1/admin/inference/{action}", headers=headers)
        response.raise_for_status()
        return response.json()

    state = post("drain")
    try:
        deadline = time.monotonic() + 10
        while not state["idle"]:
            if time.monotonic() > deadline:
                raise RuntimeError("Drain timed out")
            time.sleep(0.01)
            state = post("status")
        if client.get("/readyz").status_code != 503:
            raise RuntimeError("Draining worker still ready")
        if post("purge")["cached_pages"]:
            raise RuntimeError("Prefix cache still populated")
    finally:
        post("resume")
    client.get("/readyz").raise_for_status()
    return state["cached_pages"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="Compare to a matching successful run with rows")
    parser.add_argument("--port", type=int, default=18773)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8, help="0 uses the original serial path")
    parser.add_argument("--continuous", action="store_true", help="Use token-level continuous batching")
    parser.add_argument("--context-words", type=int, default=0, help="Extend every fourth prompt")
    parser.add_argument(
        "--shared-prefix-words",
        type=int,
        default=0,
        help="Prepend a shared prefix to every prompt to measure Automatic Prefix Caching",
    )
    parser.add_argument("--page-size", type=int, default=0)
    parser.add_argument("--prefill-chunk", type=int, default=0)
    parser.add_argument(
        "--paged-backend",
        choices=("auto", "triton", "gather"),
        default="auto",
        help="Paged attention backend (Triton fused kernels vs PyTorch gather baseline)",
    )
    parser.add_argument("--prefix-caching", action="store_true", help="Enable block-level prefix caching")
    parser.add_argument("--empty-prefix-cache", action="store_true", help="Purge KV after warmup and before each level")
    parser.add_argument("--unique-requests", action="store_true", help="Add a distinct ticket number to each query")
    parser.add_argument("--capacity", type=int, default=32)
    parser.add_argument("--mixed", action="store_true", help="Alternate short and extended call signs")
    parser.add_argument(
        "--long", action="store_true", help="Use long call signs with variable decode lengths"
    )
    parser.add_argument(
        "--overload", action="store_true", help="Exercise admission, prompt rejection and recovery"
    )
    args = parser.parse_args()
    if args.empty_prefix_cache:
        if not args.continuous or not args.page_size or not args.batch_size:
            parser.error("--empty-prefix-cache requires continuous paged serving")
        os.environ["WS_MAINTENANCE_KEY"] = secrets.token_urlsafe(32)
    if args.context_words < 0 or args.shared_prefix_words < 0 or args.prefill_chunk < 0:
        parser.error("Context, shared prefix, and prefill sizes must be nonnegative")
    if args.page_size and (not args.continuous or not 1 <= args.page_size <= 256 or 4096 % args.page_size):
        parser.error("--page-size requires --continuous and a divisor of 4096 from 1 to 256")
    if args.prefill_chunk and not args.page_size:
        parser.error("--prefill-chunk requires --page-size")
    if args.prefix_caching and not args.page_size:
        parser.error("--prefix-caching requires --page-size")
    if args.continuous and not args.batch_size:
        parser.error("--continuous requires a positive --batch-size")
    if args.baseline and (args.overload or args.output.resolve() == args.baseline.resolve()):
        parser.error("Use a separate output and a successful profile with --baseline")
    baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
    facts = FACTS
    if args.long and args.mixed:
        parser.error("--long and --mixed are mutually exclusive")
    if args.long or args.mixed:
        facts = [
            (name, value)
            if args.mixed and i % 2 == 0
            else (name, f"{value} {i:03} North Division Sector {100 + i} Delta")
            for i, (name, value) in enumerate(FACTS)
        ]
    if min(args.concurrency) < 1 or args.requests < max(args.concurrency):
        parser.error("requests must cover the largest concurrency")
    model = args.model.resolve(strict=True)
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    used, total = gpu_memory()
    if total - used < 6144:
        raise RuntimeError("Less than 6 GiB free before loading the model")
    api = {
        "batch_size": args.batch_size,
        "continuous_batching": args.continuous,
        "kv_page_size": args.page_size,
        "prefill_chunk_tokens": args.prefill_chunk,
        "paged_attention_backend": args.paged_backend,
        "prefix_caching": args.prefix_caching,
        "system_prompt": build_shared_system_prompt(args.shared_prefix_words),
        "max_inflight": args.capacity,
        "batch_token_budget": 4096,
        "batch_wait_ms": 3,
        "queue_timeout_ms": 10000,
    }
    cfg = {
        "model": {
            "backend": "hf",
            "base_model_name_or_path": model.as_posix(),
            "load_in_4bit": False,
            "temperature": 0,
            "max_new_tokens": 24,
        },
        "memory_store": {"sqlite_path": ":memory:", "qdrant_mode": "memory", "top_k": 3},
        "api": api,
    }
    result = {
        "model": model.name,
        "api": api,
        "long": args.long,
        "mixed": args.mixed,
        "context_words": args.context_words,
        "shared_prefix_words": args.shared_prefix_words,
        "empty_prefix_cache": args.empty_prefix_cache,
        "unique_requests": args.unique_requests,
        "gpu_total_mib": total,
        "before_load_mib": used,
        "max_new_tokens": 24,
        "warmup": len(FACTS),
        "levels": [],
    }
    headers = {}
    if os.getenv("WS_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["WS_API_KEY"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory() as tmp,
        httpx.Client(
            base_url=f"http://127.0.0.1:{args.port}",
            timeout=60,
            trust_env=False,
            headers=headers,
        ) as client,
    ):
        path = Path(tmp) / "config.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        with serving(path, args.port, path.with_suffix(".log"), client) as health:
            if health["backend"] != "hf" or health["model"] != model.as_posix():
                raise RuntimeError("Unexpected inference backend")
            for name, value in facts:
                ingest(client, f"call sign for {name}", f"The call sign for {name} is {value}.", value)
            for i in range(len(FACTS)):
                if "error" in request_one(client, i, facts, args.context_words):
                    raise RuntimeError("Warmup failed")
            metrics = client.get("/metrics").text
            if not any(
                line.startswith("ws_gpu_vram_allocated_mb ") and float(line.split()[1]) > 0
                for line in metrics.splitlines()
            ):
                raise RuntimeError("No CUDA allocation detected")
            if args.batch_size and "ws_inference_batches_total " not in metrics:
                raise RuntimeError("Scheduler metrics missing")
            if args.continuous:
                counters = dict(
                    line.split() for line in metrics.splitlines() if line.startswith("ws_inference_")
                )
                if not int(counters.get("ws_inference_decode_iterations_total", 0)) or int(
                    counters.get("ws_inference_static_fallbacks_total", 0)
                ):
                    raise RuntimeError("Continuous decoder did not run on this checkpoint")
            for c in args.concurrency:
                cleared = empty_cache(client) if args.empty_prefix_cache else None
                level = measure(client, tokenizer, args.requests, c, facts, args.context_words, args.unique_requests)
                if cleared is not None:
                    level["cleared_idle_pages"] = cleared
                if args.context_words:
                    for large, label in ((False, "normal"), (True, "long")):
                        rows = [
                            r
                            for i, r in enumerate(level["rows"])
                            if (i % 4 == 3) == large and "error" not in r
                        ]
                        level[label + "_prompt_p95_ms"] = percentile([r["ms"] for r in rows], 95)
                        level[label + "_prompt_ttft_p95_ms"] = percentile([r["ttft_ms"] for r in rows], 95)
                if args.mixed:
                    for parity, label in enumerate(("short", "extended")):
                        rows = [r for r in level["rows"][parity::2] if "error" not in r]
                        level[label + "_p95_ms"] = percentile([r["ms"] for r in rows], 95)
                result["levels"].append(level)
                print(model.name, {k: v for k, v in level.items() if k != "rows"}, flush=True)
                result["metrics"] = [
                    line
                    for line in client.get("/metrics").text.splitlines()
                    if line.startswith(("ws_inference_", "ws_gpu_"))
                ]
                if args.continuous:
                    current = dict(
                        line.split() for line in result["metrics"] if line.startswith("ws_inference_")
                    )
                    for key in ("refilled_sequences", "decode_iterations", "static_fallbacks"):
                        metric = "ws_inference_" + key + "_total"
                        level[key] = int(current[metric]) - int(counters[metric])
                    if args.page_size:
                        for key in (
                            "kv_allocations",
                            "kv_reuses",
                            "prefix_queries",
                            "prefix_hits",
                            "prefix_cached_tokens",
                            "prefix_evictions",
                            "triton_decode_calls",
                            "triton_prefill_calls",
                            "prefill_steps",
                            "partial_chunks",
                            "interleaved_steps",
                            "prefill_tokens",
                        ):
                            metric = "ws_inference_" + key + "_total"
                            level[key] = int(current[metric]) - int(counters[metric])
                        if int(current["ws_inference_kv_pages_used"]):
                            raise RuntimeError("KV paging leaked active pages")
                        if not args.prefix_caching and not level["kv_allocations"]:
                            raise RuntimeError("KV paging inactive")
                        if (
                            args.paged_backend == "triton"
                            and not (level["triton_decode_calls"] + level["triton_prefill_calls"])
                        ):
                            raise RuntimeError("Triton paged attention backend did not execute")
                        if (
                            args.prefill_chunk
                            and int(current["ws_inference_prefill_padded_peak"]) > args.prefill_chunk
                        ):
                            raise RuntimeError("Prefill budget exceeded")
                    counters = current
                    if not level["decode_iterations"] or level["static_fallbacks"]:
                        raise RuntimeError("Unsupported or inactive continuous decoding during measurement")
                args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
                if level["gpu_peak_mib"] > total - 1536:
                    raise RuntimeError("GPU headroom below 1.5 GiB, stopping load")
            if baseline is not None:
                compare_answers(baseline, result)
                args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
            if args.overload:
                oversized = client.post("/v1/wake/query", json={"question": " word" * 5000})
                recovery = request_one(client, 0, facts)
                if oversized.status_code != 413 or "error" in recovery:
                    raise RuntimeError("Token limit or service recovery check failed")
                if not any("429" in level["errors"] for level in result["levels"]):
                    raise RuntimeError("Overload did not reach the configured admission limit")
                result["overload"] = {"oversized": oversized.status_code, "recovery": recovery}
                args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
