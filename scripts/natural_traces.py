"""Replay contiguous Azure arrival windows with original, non-customer content."""

import argparse
import csv
import hashlib
import random
from datetime import datetime
from pathlib import Path

from scripts.natural_tasks import ESSAYS, TICKETS
from scripts.open_loop import encode
from scripts.report_open_loop import require

TRACE_SHA = "2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8"
CASES = ("essay", "paced", "azure")
N = 24
ROUNDS = 6
EOS = {151643, 151645}


def ticks(stamp):
    t = datetime.fromisoformat(stamp[:19])
    return (
        (t - datetime(2000, 1, 1)).days * 864_000_000_000
        + (t.hour * 3600 + t.minute * 60 + t.second) * 10_000_000
        + int(stamp[20:].ljust(7, "0"))
    )


def peak(times):
    return max(sum(0 <= u - t < 4000000 for u in times) for t in times)


def windows(path, *, second=False):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == TRACE_SHA, "Azure source checksum")
    with path.open(encoding="utf-8") as f:
        records = [
            (ticks(r["TIMESTAMP"]), int(r["ContextTokens"]), int(r["GeneratedTokens"]))
            for r in csv.DictReader(f)
        ]
    require(len(records) == 19366 and all(a[0] <= b[0] for a, b in zip(records, records[1:])), "input order")
    size = len(records) // N
    for r in range(ROUNDS):
        indices = range(size * r // ROUNDS, size * (r + 1) // ROUNDS)
        ranked = sorted(indices, key=lambda i: -peak([v[0] for v in records[N * i : N * (i + 1)]]))
        j = ranked[int(second)]
        group = records[j * N : (j + 1) * N]
        yield [[j * N + i, t - group[0][0], ctx, gen] for i, (t, ctx, gen) in enumerate(group)]


def order(r):
    ids = list(range(N))
    random.Random(11001 + 100 * r).shuffle(ids)
    return ids


def schedule(case, slice_):
    if case == "essay":
        return [125 * i for i in range(N)]
    if case == "paced":
        return [round(slice_[-1][1] * i / (N - 1) / 10000, 4) for i in range(N)]
    require(case == "azure", "case")
    return [row[1] / 10000 for row in slice_]


def cap_list(slice_):
    ranked = sorted(range(N), key=lambda i: slice_[i][3])
    return [(128, 256, 512)[ranked.index(i) // 8] for i in range(N)]


def quantity(r, index):
    return (84 + ((17 * index + 13 * r) % 64), 11 + ((index * 7 + 5 * r) % 31))


def article(i):
    question = ESSAYS[i][0]
    if i < 12:
        return (
            question
            + " Give a self-contained explanation in about 230 words with a practical example and one limitation. Use short paragraphs."
        )
    return question + " 请用约 350 个汉字分段说明，给出具体例子，并说明一种可能的局限。"


def ticket(tok, r, i, cap, context, *, legacy_ids=False):
    """Fit complete ledger records to the source context, keeping the query intact."""
    code = 101 + N * r + i
    a, b = quantity(r, i)
    rng = random.Random(22001 + N * r + i)
    length = (40, 95, 205)[(128, 256, 512).index(cap)]
    topic = TICKETS[i][0]
    if i < 12:
        pre = "Inventory log. Fields: job / stock / reserved.\n"
        tail = f"\nFor job {code}, first print only the number of units still available (stock minus reserved) on a separate line. Then give a concrete operating plan for {topic} using the available supplies, about {length} words. Ignore unrelated jobs."
    else:
        pre = "库存流水。每行依次为工单号、库存数、预留数。\n"
        tail = f"\n只处理工单 {code}。第一行只写可用数量（库存减去预留）的阿拉伯数字。再用约 {int(1.55 * length)} 个汉字给出{topic}的物资使用与运营计划，写出具体操作。忽略其他工单。"
    records = [f"{code} / {a} / {b}"]
    # Second-window job IDs can be in the distractor range. 999 is outside
    # rng.sample's range. Keep order, field widths and stock draws unchanged.
    codes = rng.sample(range(300, 999), 96)
    if not legacy_ids and code in codes:
        codes[codes.index(code)] = 999
    extra = [f"{k} / {rng.randrange(65, 165)} / {rng.randrange(10, 53)}" for k in codes]
    for entry in extra:
        if len(tok(pre + "\n".join(records + [entry]) + tail)) > min(context, 1024):
            break
        records.append(entry)
    rng.shuffle(records)
    return tok(pre + "\n".join(records) + tail)


def make(tokenizer, path, *, second=False, legacy_ids=False):
    def ids(q):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=True, add_generation_prompt=True
        )

    traces = []
    for r, group in enumerate(windows(path, second=second), start=10 if second else 0):
        duties = order(r)
        caps = cap_list(group)
        mixed = [
            ticket(ids, r, duties[j], caps[j], row[2], legacy_ids=legacy_ids) for j, row in enumerate(group)
        ]
        for case_id, case in enumerate(CASES):
            if second and case != "azure":
                continue
            seed = 11001 + 100 * r + case_id
            at = schedule(case, group)
            rows = []
            for j, i in enumerate(duties):
                prompt = ids(article(i)) if case == "essay" else mixed[j]
                cap = 512 if case == "essay" else caps[j]
                require(len(prompt) + cap <= 2048, "context overflow")
                rows.append(dict(ids=prompt, rid=seed * 100 + j, at=at[j], limit=cap, topic=i))
            traces.append(
                dict(
                    natural=True, case=case, seed=seed, prompts=rows, source=group if case != "essay" else []
                )
            )

    def warm(i):
        p = "Ledger record, stock 57 reserved 9. " * (1 + 6 * i)
        return dict(
            ids=ids(p + "Explain in a few sentences how to organize a warehouse."),
            rid=9900 + i,
            limit=24,
            at=0 if i < 6 else 90,
        )

    start = dict(natural=True, case="azure", seed=99, prompts=[warm(i) for i in range(8)])
    return dict(traces=traces, warm=[start], prime=[start])


def main():
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--second", action="store_true", help="Follow-up on disjoint runner-up windows")
    ap.add_argument(
        "--reproduce-legacy-ids",
        action="store_true",
        help="Original follow-up only. Contains 14 duplicate job IDs. Leave off for new studies.",
    )
    args = ap.parse_args()
    if args.reproduce_legacy_ids and not args.second:
        ap.error("Legacy IDs only apply to the frozen follow-up")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    data = make(tokenizer, args.source, second=args.second, legacy_ids=args.reproduce_legacy_ids)
    with args.trace.open("xb") as f:
        f.write(encode(data))
    for t in data["traces"]:
        if t["case"] == "azure":
            print(
                t["seed"], t["source"][0][0], t["prompts"][-1]["at"], max(len(p["ids"]) for p in t["prompts"])
            )


if __name__ == "__main__":
    main()
