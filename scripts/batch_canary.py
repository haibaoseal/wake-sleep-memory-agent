"""Replay local prompts through an isolated CUDA worker. Exit 1 on token or stop drift."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

MAX_CASES = 128
MAX_BYTES = 4 * 1024 * 1024
EXAMPLES = (
    ("Give one reason a request queue grows while GPU utilization is low.", 80),
    ("用中文给出 HTTP 请求幂等的一个反例。", 96),
    ("Sort numerically and output only the list: 7, -2, 12, 4, 0.", 32),
    ("How might a warehouse measure waiting time? State two limitations.", 192),
    ("Explain in one sentence how to separate compute latency and queue latency.", 64),
    ("对比顺序读和随机读，在什么条件下两者的差距会减小？", 128),
    ("Answer as a JSON array of the first five even positive integers.", 48),
    ("Describe a safe migration of a local weather archive without downtime.", 256),
    ("Answer with just the digit: what is nine minus four?", 1),
    ("State two reasons to measure P95 alongside the mean.", 80),
    ("分两段说明缓存命中率与端到端时延并不总是同步变化。", 192),
    ("Return just the number: 6 * 7.", 10),
)


def cases(path):
    if path is None:
        return list(EXAMPLES)
    with path.open("rb") as f:
        raw = f.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Input larger than 4 MiB")
    lines = raw.splitlines()
    if not 2 <= len(lines) <= MAX_CASES:
        raise ValueError(f"Expected 2..{MAX_CASES} JSONL records")
    result = []
    for i, line in enumerate(lines, 1):
        try:
            x = json.loads(line.decode("utf-8"))
        except ValueError:
            raise ValueError(f"Invalid UTF-8 JSON on line {i}") from None
        if (
            not isinstance(x, dict)
            or set(x) != {"prompt", "max_tokens"}
            or not isinstance(x["prompt"], str)
            or not x["prompt"].strip()
            or len(x["prompt"]) > 16384
            or type(x["max_tokens"]) is not int
            or not 1 <= x["max_tokens"] <= 512
        ):
            raise ValueError(f"Invalid schema on line {i}")
        result.append((x["prompt"], x["max_tokens"]))
    return result


def requests(tokenizer, prompts):
    out = []
    for n, (text, cap) in enumerate(prompts):
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True
        )
        if not ids or len(ids) + cap > 2048:
            raise ValueError(f"Context budget exceeded on line {n + 1}")
        out.append(SimpleNamespace(ids=ids, rid=n, limit=cap))
    return out


def first_fork(left, right):
    """Zero-based token offset. A length-only fork is at the shorter stop."""
    for i, (a, b) in enumerate(zip(left, right, strict=False)):
        if a != b:
            return i
    return None if len(left) == len(right) else min(len(left), len(right))


async def check(worker, jobs):
    orders = list(range(len(jobs)))

    async def run(sequence, size):
        await worker.reset()
        by_row = {}

        async def one(i):
            ids = tuple(await worker.generate(jobs[i]))
            if len(ids) > jobs[i].limit or any(not 0 <= t < 151936 or t in (151643, 151645) for t in ids):
                raise ValueError(f"Invalid generation on line {i + 1}")
            by_row[i] = ids

        for j in range(0, len(sequence), size):
            await asyncio.gather(*(one(i) for i in sequence[j : j + size]))
        return [by_row[i] for i in orders]

    serial = await run(orders, 1)
    drift = []
    matched = {}
    for name, sequence, size in (
        ("reverse8", orders[::-1], 8),
        ("strided5", orders[::2] + orders[1::2], 5),
    ):
        values = await run(sequence, size)
        matched[name] = 0
        for i, (left, right) in enumerate(zip(serial, values, strict=True)):
            fork = first_fork(left, right)
            if fork is None:
                matched[name] += 1
            else:
                cap = jobs[i].limit
                drift.append(
                    dict(
                        layout=name,
                        line=i + 1,
                        first_token=fork,
                        serial_stopped=len(left) < cap,
                        other_stopped=len(right) < cap,
                    )
                )
    empty = [i + 1 for i, ids in enumerate(serial) if not ids]
    return dict(
        kind="greedy-output-canary-v1",
        requests=len(jobs),
        serial_stops=sum(len(ids) < item.limit for ids, item in zip(serial, jobs, strict=True)),
        empty_lines=empty,
        exact_by_layout=matched,
        exact_all=len(jobs) - len({x["line"] for x in drift}),
        differences=drift,
        passed=not drift and not empty,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "draft", "report"):
        ap.add_argument("--" + name, type=Path, required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--prompts", type=Path, help='JSONL with "prompt" and "max_tokens" per line')
    g.add_argument("--self-test", action="store_true", help="Twelve mixed English and Chinese prompts")
    ap.add_argument("--arm", choices=("pinned", "compact", "order", "risk", "both"), default="compact")
    a = ap.parse_args()
    if not all(x.is_dir() for x in (a.model, a.draft, a.report.parent)) or a.report.exists():
        ap.error("Expected local model directories, an existing output directory and a new report name")
    prompts = cases(a.prompts)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer

    from scripts.isolated_wake import IsolatedWake

    jobs = requests(AutoTokenizer.from_pretrained(a.model.resolve(), local_files_only=True), prompts)
    worker = IsolatedWake(str(a.model.resolve()), str(a.draft.resolve()), a.arm, natural=True)
    try:
        result = asyncio.run(check(worker, jobs))
    finally:
        worker.shutdown()
    result.update(arm=a.arm, self_test=a.self_test)
    with a.report.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(result))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
