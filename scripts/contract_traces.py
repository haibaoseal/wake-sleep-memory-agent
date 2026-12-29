"""Six second-ranked disjoint Azure burst clocks, explicit operations and one common generation cap."""

import argparse
import random
from pathlib import Path

from scripts.contract_tasks import question
from scripts.minute_traces import layout, select
from scripts.open_loop import encode
from scripts.report_open_loop import require

FIRST = 31000
ARMS = ("base", "v1", "precise", "profile")
GROUPS = ("lookup", "short", "medium", "long")
BUDGETS = (1000, 1000, 4000, 8000)


def table(rid, ctx):
    rng = random.Random(1230011 + rid)
    keys = rng.sample(range(101, 999), min(10, max(3, ctx // 28)))
    items = [(key, rng.randrange(64, 151), rng.randrange(7, 48)) for key in keys]
    chosen = rng.randrange(len(items))
    payload = {"key": str(keys[chosen]), "rows": [f"{k} | {a} | {b}" for k, a, b in items]}
    return payload, list(items[chosen][1:])


def schedule(block, r):
    count = 0
    for (idx, at, cap, topic), row in zip(layout(block, r), block, strict=True):
        if cap == 128:
            group = (count + r) % 2
            count += 1
        else:
            group = 2 if cap == 256 else 3
        yield idx, at, group, topic, row[2]


def make(tok, source, pilot=False):
    def ids(text):
        return tok.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True
        )

    traces = []
    for r, (minute, block) in enumerate(select(source, rank=1)):
        prompts = []
        for idx, at, group, topic, ctx in schedule(block, r):
            if pilot:
                idx += 70000
                at = len(prompts) * 100
                topic = 0 if len(prompts) % 2 else 12
                group = len(prompts) % 4
            p = dict(rid=idx, at=at, group=group, limit=512, topic=topic)
            if not group:
                request, fields = table(idx, ctx)
                p.update(lookup=request, fields=fields, ids=[], limit=0)
            else:
                tokens = ids(question(idx, topic, (0, 128, 256, 512)[group]))
                require(0 < len(tokens) <= 1536, "context")
                p.update(ids=tokens, fields=None)
            prompts.append(p)
            if pilot and len(prompts) == 12:
                break
        traces.append(
            dict(
                case="contract",
                natural=True,
                seed=FIRST + r if not pilot else 32000,
                source=block if not pilot else [],
                minute=minute,
                prompts=prompts,
            )
        )
        if pilot:
            break
    warm = dict(
        case="contract",
        natural=True,
        seed=9,
        prompts=[
            dict(ids=ids(f"Suggest a name for storage bin {i}."), rid=90000 + i, at=i * 10, limit=32)
            for i in range(8)
        ],
    )
    return dict(warm=[warm], prime=[warm], traces=traces)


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
        print(
            t["seed"],
            t["minute"],
            [sum(p["group"] == g for p in ps) for g in range(4)],
            max(len(p["ids"]) for p in ps),
        )


if __name__ == "__main__":
    main()
