"""Compare every compact full-vocabulary vector with the pinned serial reference."""

import argparse
import json
from pathlib import Path

from scripts.factor_traces import FIRST, probes
from scripts.open_loop import digest, encode
from scripts.report_open_loop import require
from scripts.stable_logits import STEPS, VARIANTS, VOCAB, compare, replay

TRACE = "20ef6b385f45d8d133d00588002004d1500c0e2d3364140d0cebcba1435c9bfe"
LAYOUTS = ("serial", *VARIANTS)


def load_examples(folder):
    d = json.loads((folder / "factor.json").read_bytes())
    require(digest(d) == TRACE, "trace")
    for s, i in probes(d["traces"]):
        t = d["traces"][s - FIRST]
        job = t["prompts"][i]
        trial = json.loads((folder / "raw" / f"both-factor-{s}.json").read_bytes())
        row = trial["rows"][i]
        require(row["rid"] == job["rid"] and trial["trace_hash"] == digest(t), "probe binding")
        yield job["ids"], row["out"]


def measure(folder, path, development):
    import torch

    from src.wake_engine.agent import HuggingFaceLoRABackend
    from src.wake_engine.packed_generation import PackedModel, pack_frozen_worker
    from src.wake_engine.paged_kv import PagePool
    from src.wake_engine.reliable import pin_reductions

    pin_reductions()
    if development:
        from scripts.stable_logits import examples

        ex = list(examples(folder))
    else:
        ex = list(load_examples(folder))
    m = HuggingFaceLoRABackend(str(path.resolve()), load_in_4bit=False, temperature=0.0).model
    pack_frozen_worker(m)
    p = PagePool(8192, 16)
    p.allocate(m)
    with torch.inference_mode():
        pk = PackedModel(m, p.storage, 1.01, precise_head=True)
        ref = replay(pk, ex, "serial")
        result = {}
        for layout in LAYOUTS:
            diff = compare(ref, replay(pk, ex, layout, compact=True))
            print(layout, sum(n == 0 for n, t, e in diff), len(diff), max(e for n, t, e in diff), flush=True)
            result[layout] = diff
    return dict(
        vocab=VOCAB,
        trace="development" if development else TRACE,
        steps=list(STEPS),
        hashes=[digest(out) for _, out in ex],
        padded=sum(len(out) < 64 for _, out in ex),
        layouts=result,
    )


def verify(numbers, report):
    require(
        numbers["trace"] == TRACE and numbers["vocab"] == VOCAB and numbers["steps"] == list(STEPS),
        "audit identity",
    )
    rows = [report["windows"][s - FIRST]["arms"]["both"]["records"][i] for s, i in report["chosen"]]
    require(
        len(rows) == 24
        and [r[-1] for r in rows] == numbers["hashes"]
        and numbers["padded"] == sum(r[5] < 64 for r in rows),
        "audit binding",
    )
    require(set(numbers["layouts"]) == set(LAYOUTS), "variants")
    for rows in numbers["layouts"].values():
        require(
            len(rows) == 96
            and all(
                type(n) is int
                and 0 <= n <= VOCAB
                and t in (0, 1)
                and 0 <= e < float("inf")
                and (n or (t == 0 and e == 0))
                for n, t, e in rows
            ),
            "invalid vector",
        )
    return {k: sum(n == 0 for n, t, e in values) for k, values in numbers["layouts"].items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "model", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--development", action="store_true")
    a = ap.parse_args()
    d = measure(a.folder, a.model, a.development)
    with a.out.open("xb") as f:
        f.write(encode(d) + b"\n")


if __name__ == "__main__":
    main()
