"""Untimed Wake diagnostic. Freeze prefixes, vary batching, then compare every FP32 bit."""

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from scripts.open_loop import digest, encode
from scripts.report_open_loop import require
from scripts.report_stable import BUNDLE, DEFAULT, ROOT
from scripts.stable_traces import FIRST, probes

TARGET = ROOT / "reports/perf/stable_logits.json"
STEPS = (0, 1, 16, 64)
VARIANTS = ("reverse8", "strided5", "serial_split", "verify5")
MODES = ("ordinary", "pinned")
VOCAB = 151936


def examples(folder):
    data = json.loads((folder / "stable.json").read_bytes())
    require(digest(data) == BUNDLE, "input identity")
    for s, i in probes(data["traces"]):
        job = data["traces"][s - FIRST]["prompts"][i]
        trial = json.loads((folder / "raw" / f"guarded-stable-{s}.json").read_bytes())
        row = trial["rows"][i]
        require(
            row["rid"] == job["rid"] and trial["trace_hash"] == digest(data["traces"][s - FIRST]),
            "wrong prefix",
        )
        yield job["ids"], row["out"]


def replay(model, ex, variant, *, compact=False):
    """Use fresh KV ownership, no graph, no sampler, no prefix sharing."""
    import torch

    from src.wake_engine.packed_generation import MAX_ROWS, PAGE, plan
    from src.wake_engine.paged_kv import BlockTable, PagePool

    order = list(range(len(ex)))
    width = 1
    if variant == "reverse8":
        order = order[::-1]
        width = 8
    elif variant in ("strided5", "verify5"):
        order = order[::2] + order[1::2]
        width = 5
    results = {}
    for start in range(0, len(order), width):
        idx = order[start : start + width]
        pool = PagePool(8192, PAGE)
        group = [SimpleNamespace(table=BlockTable()) for _ in idx]
        inputs = [ex[i][0] for i in idx]
        feed = [(ex[i][1] + [42] * 64)[:64] for i in idx]

        def forward(chunks, verification=False):
            shape, packet = plan(pool, group, chunks, False, compact=compact)
            require(shape.rows == MAX_ROWS, "batch envelope")
            scores = model._forward(
                torch.tensor(packet, dtype=torch.int32, device="cuda"), replace(shape, verify=verification)
            )
            if verification:
                scores = scores[len(chunks[0]) - 1 : sum(map(len, chunks)) : len(chunks[0])]
            require(scores.dtype == torch.float32 and scores.shape[1] == VOCAB, "projection")
            return scores[: len(idx)]

        if variant in ("serial_split", "reverse8"):
            forward([x[:64] for x in inputs])
            inputs = [x[64:] for x in inputs]
        scores = forward(inputs)
        for end in STEPS:
            if end == 1:
                scores = forward([x[:1] for x in feed])
            if end > 1:
                first = 1 if end == 16 else 16
                if variant == "verify5":
                    for lo in range(first, end, 3):
                        scores = forward([x[lo : lo + 3] for x in feed], True)
                else:
                    scores = forward([x[first:end] for x in feed])
            results.update({(i, end): s for i, s in zip(idx, scores.cpu(), strict=True)})
        for g in group:
            pool.release(g.table)
    return torch.stack([results[k] for k in sorted(results)])


def compare(x, y):
    import torch

    require(bool(torch.isfinite(x).all() and torch.isfinite(y).all()), "non-finite logits")
    counts = (x.contiguous().view(torch.int32) != y.contiguous().view(torch.int32)).sum(1)
    tops = x.argmax(1) != y.argmax(1)
    errors = (x - y).abs().amax(1)
    return [[int(n), int(t), float(e)] for n, t, e in zip(counts, tops, errors, strict=True)]


def measure(folder, model_path, mode):
    import torch

    from src.wake_engine.agent import HuggingFaceLoRABackend
    from src.wake_engine.packed_generation import PackedModel, pack_frozen_worker
    from src.wake_engine.paged_kv import PagePool
    from src.wake_engine.reliable import pin_reductions

    if mode == "pinned":
        pin_reductions()
    ex = list(examples(folder))
    model = HuggingFaceLoRABackend(str(model_path.resolve()), load_in_4bit=False, temperature=0.0).model
    require(PackedModel.supports(model), "target")
    pack_frozen_worker(model)
    pool = PagePool(8192, 16)
    pool.allocate(model)
    with torch.inference_mode():
        # A non-unit penalty asks _forward for raw scores, before any adjustment.
        packed = PackedModel(model, pool.storage, 1.01, precise_head=True)
        ref = replay(packed, ex, "serial")
        results = {name: compare(ref, replay(packed, ex, name)) for name in VARIANTS}
    return dict(
        mode=mode,
        trace=BUNDLE,
        vocab=VOCAB,
        steps=list(STEPS),
        prefixes=[digest(out) for _, out in ex],
        padded=sum(len(out) < 64 for _, out in ex),
        layouts=results,
    )


def verify(data, study):
    require(set(data) == set(MODES), "modes")
    w = study["windows"]
    src = [w[s - FIRST]["arms"]["guarded"]["records"][i] for s, i in study["chosen"]]
    results = {}
    for key in MODES:
        trial = data[key]
        require(
            trial["mode"] == key
            and trial["trace"] == BUNDLE
            and trial["steps"] == list(STEPS)
            and trial["vocab"] == VOCAB,
            "model identity",
        )
        require(
            len(src) == 24
            and trial["prefixes"] == [r[-1] for r in src]
            and trial["padded"] == sum(r[5] < 64 for r in src),
            "prefix mismatch",
        )
        require(set(trial["layouts"]) == set(VARIANTS), "layouts")
        results[key] = {}
        for name, rows in trial["layouts"].items():
            require(len(rows) == len(src) * len(STEPS), "shape")
            for n, t, e in rows:
                require(
                    type(n) is int
                    and 0 <= n <= VOCAB
                    and type(t) is int
                    and t in (0, 1)
                    and math.isfinite(e)
                    and e >= 0
                    and (n or (not t and e == 0)),
                    "numeric row",
                )
            results[key][name] = dict(
                exact=sum(n == 0 for n, t, e in rows),
                argmax=sum(t == 0 for n, t, e in rows),
                different=sum(n for n, t, e in rows),
                max_abs=max(e for n, t, e in rows),
            )
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--measure", choices=MODES)
    ap.add_argument("--folder", type=Path)
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--report", type=Path, default=DEFAULT)
    ap.add_argument("--numbers", type=Path, default=TARGET)
    a = ap.parse_args()
    if a.measure:
        result = measure(a.folder, a.model, a.measure)
        with (a.folder / (a.measure + ".json")).open("xb") as f:
            f.write(encode(result))
        return
    if a.combine:
        require(a.numbers != TARGET, "write to private directory")
        d = {k: json.loads((a.folder / (k + ".json")).read_bytes()) for k in MODES}
    else:
        d = json.loads(a.numbers.read_bytes())
    print(json.dumps(verify(d, json.loads(a.report.read_bytes())), indent=2))
    if a.combine:
        with a.numbers.open("xb") as f:
            f.write(encode(d) + b"\n")


if __name__ == "__main__":
    main()
