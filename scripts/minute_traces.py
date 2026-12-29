"""Continuous one-minute Azure clocks, new synthetic public tasks, no customer text."""

import argparse
import csv
import hashlib
import random
from pathlib import Path

from scripts.natural_tasks import ESSAYS
from scripts.natural_traces import TRACE_SHA, peak, ticks
from scripts.open_loop import encode
from scripts.report_open_loop import require

MINUTE = 600_000_000
CAPS = (128, 256, 512)
ROUNDS = 6
FIRST = 27000


def select(path, *, rank=0):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == TRACE_SHA, "Azure trace checksum")
    with path.open(encoding="utf-8") as f:
        records = [
            (ticks(r["TIMESTAMP"]), int(r["ContextTokens"]), int(r["GeneratedTokens"]))
            for r in csv.DictReader(f)
        ]
    origin = records[0][0]
    n = (records[-1][0] - origin) // MINUTE
    blocks = [[] for _ in range(n)]
    for j, (t, ctx, gen) in enumerate(records):
        idx, offset = divmod(t - origin, MINUTE)
        if idx < n:
            blocks[idx].append([j, offset, ctx, gen])
    for r in range(ROUNDS):
        region = range(r * n // ROUNDS, (r + 1) * n // ROUNDS)
        minute = sorted(region, key=lambda k: -peak([x[1] for x in blocks[k]]))[rank]
        yield minute, blocks[minute]


def layout(block, r):
    rank = {j: i for i, j in enumerate(sorted(range(len(block)), key=lambda i: block[i][3]))}
    pool = {cap: [] for cap in CAPS}
    rng = random.Random(FIRST + r)
    for j, (idx, dt, _, _) in enumerate(block):
        cap = CAPS[rank[j] * 3 // len(block)]
        if not pool[cap]:
            pool[cap] = list(range(24))
            rng.shuffle(pool[cap])
        yield idx, dt / 10000, cap, pool[cap].pop()


def ledger(idx, topic, ctx):
    rng = random.Random(101011 + idx)
    items = rng.sample(range(101, 999), min(10, max(3, ctx // 28)))
    key = rng.choice(items)
    rows = {k: (rng.randrange(64, 151), rng.randrange(7, 48)) for k in items}
    text = "\n".join(f"{k} | {a} | {b}" for k, (a, b) in rows.items())
    if topic < 12:
        prompt = f'Job | stock | reserved\n{text}\nFor job {key}, extract stock and reserved. Return ONLY a JSON object with integer values as in {{"stock":12,"reserved":3}}. No explanation.'
    else:
        prompt = f'工单 | 库存 | 预留\n{text}\n仅提取工单 {key} 的库存和预留。只返回形如 {{"stock":12,"reserved":3}} 的 JSON 对象，值用整数。不要解释。'
    return prompt, list(rows[key])


def task(idx, topic, cap, ctx):
    if cap == 128:
        return ledger(idx, topic, ctx)
    q = ESSAYS[topic][0]
    if topic < 12:
        detail = (
            "a concrete example",
            "one practical limitation",
            "a common misconception",
            "a way to check the explanation",
        )[idx % 4]
        prompt = f"{q} Explain the main causal link first, then give {detail}. Use about {65 if cap == 256 else 145} words for a general reader."
    else:
        detail = ("具体例子", "实际局限", "常见误解", "验证方法")[idx % 4]
        prompt = f"{q} 先点明核心原因，再提供一个{detail}。面向普通读者，用约{95 if cap == 256 else 205}个汉字回答。"
    return prompt, None


def make(tok, path, pilot=False):
    def ids(text):
        return tok.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True
        )

    traces = []
    for r, (minute, block) in enumerate(select(path)):
        prompts = []
        for (idx, at, cap, topic), row in zip(layout(block, r), block, strict=True):
            if pilot:
                idx += 40000
                cap = CAPS[len(prompts) % 3]
                at = len(prompts) * 70
            question, fields = task(idx, topic, cap, row[2])
            tokens = ids(question)
            require(len(tokens) + cap <= 2048, "length")
            prompts.append(dict(rid=idx, ids=tokens, at=at, limit=cap, topic=topic, fields=fields))
            if pilot and len(prompts) == 24:
                break
        traces.append(
            dict(
                natural=True,
                case="minute",
                seed=FIRST + r if not pilot else 28000,
                minute=minute,
                prompts=prompts,
                source=block if not pilot else [],
            )
        )
        if pilot:
            break
    warm = dict(
        natural=True,
        case="minute",
        seed=7,
        prompts=[
            dict(
                ids=ids(f"Summarize three ways to label storage box {i}."), rid=80000 + i, at=i * 10, limit=32
            )
            for i in range(8)
        ],
    )
    return dict(traces=traces, warm=[warm], prime=[warm])


def main():
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "source", "trace"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    data = make(AutoTokenizer.from_pretrained(a.model, local_files_only=True), a.source, a.pilot)
    with a.trace.open("xb") as f:
        f.write(encode(data))
    for t in data["traces"]:
        ps = t["prompts"]
        print(t["seed"], t["minute"], len(ps), ps[-1]["at"], max(len(p["ids"]) for p in ps))


if __name__ == "__main__":
    main()
