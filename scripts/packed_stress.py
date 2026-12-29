"""Boundary and causal checks for real compact graph replays, outside the timing study."""

import argparse
import json
import random
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from scripts.open_loop import digest, encode
from scripts.report_open_loop import require
from scripts.stable_logits import VOCAB, compare

DEFAULT = Path(__file__).resolve().parents[1] / "reports/perf/factor/boundaries.json"
PREFIXES = ((15, 16, 17, 61, 127, 253, 511, 765), (19, 31, 766, 767, 768, 769, 1025, 2045))
SEED = 3904311


def fixtures():
    rng = random.Random(SEED)
    for case in PREFIXES:
        yield [[rng.randrange(100, 140000) for _ in range(n + 3)] for n in case]


def layout():
    for case in range(2):
        for width in range(1, 9):
            rows = list(range(7, 7 - width, -1))
            for change in (False, True):
                yield dict(
                    case=case,
                    rows=rows,
                    changed=change,
                    width=8 * ((3 * width + 7) // 8),
                    stride=128 if case else 48,
                )


def measure(path):
    import torch

    from src.wake_engine.agent import HuggingFaceLoRABackend
    from src.wake_engine.packed_generation import PackedModel, pack_frozen_worker, plan
    from src.wake_engine.paged_kv import BlockTable, PagePool
    from src.wake_engine.reliable import pin_reductions

    pin_reductions()
    model = HuggingFaceLoRABackend(str(path.resolve()), load_in_4bit=False, temperature=0.0).model
    pack_frozen_worker(model)
    pool = PagePool(16384, 16)
    pool.allocate(model)
    reports = []
    with torch.inference_mode():
        # Request FP32 logits directly after the head. No sampler or draft weights.
        worker = PackedModel(model, pool.storage, 1.01, precise_head=True)

        def make(rows, chunks, compact):
            shape, buf = plan(pool, rows, chunks, False, compact=compact)
            return shape, torch.tensor(buf, dtype=torch.int32, device="cuda")

        def forward(rows, chunks, compact=False):
            shape, data = make(rows, chunks, compact)
            return worker._forward(data, shape)

        for case, inputs in enumerate(fixtures()):
            rows = [SimpleNamespace(table=BlockTable()) for _ in inputs]
            teacher = []
            for row, sequence in zip(rows, inputs, strict=True):
                prefix = sequence[:-3]
                for start in range(0, len(prefix), 256):
                    forward([row], [prefix[start : start + 256]])
                teacher.append(torch.stack([forward([row], [[t]])[0] for t in sequence[-3:]]))
                pool.release(row.table)
            ref = torch.stack(teacher)
            require(ref.shape == (8, 3, VOCAB) and ref.dtype == torch.float32, "reference layout")
            rows = [SimpleNamespace(table=BlockTable()) for _ in inputs]
            for start in range(0, max(PREFIXES[case]), 128):
                alive = [i for i, n in enumerate(PREFIXES[case]) if start < n]
                forward([rows[i] for i in alive], [inputs[i][:-3][start : start + 128] for i in alive], True)

            for config in layout():
                if config["case"] != case:
                    continue
                order = config["rows"]
                group = [rows[i] for i in order]
                chunks = [inputs[i][-3:] for i in order]
                if config["changed"]:
                    # Change the two future inputs on every row. Only column zero is comparable.
                    for tokens in chunks:
                        tokens[1] += 11
                        tokens[2] += 37
                shape, data = make(group, chunks, True)
                shape = replace(shape, verify=True)
                require((shape.size, shape.stride) == (config["width"], config["stride"]), "packet coverage")
                if shape not in worker.graphs:
                    worker.graphs[shape] = worker._capture(shape, data.clone())
                entry = worker.graphs[shape]
                entry.inputs.copy_(data)
                entry.graph.replay()
                width = 1 if config["changed"] else 3
                x = ref[order, :width].reshape(-1, VOCAB)
                y = entry.outputs[: 3 * len(group)].view(-1, 3, VOCAB)[:, :width].reshape(-1, VOCAB)
                diff = compare(x, y)
                reports.append(dict(**config, diff=diff))
                for i in order:
                    pool.trim_uncommitted(rows[i].table, PREFIXES[case][i])
            for row in rows:
                pool.release(row.table)
            require(pool.used == 0, "KV leak")
            print("Completed boundary family", case, flush=True)
    return dict(seed=SEED, fixtures=digest(list(fixtures())), vocab=VOCAB, blocks=reports)


def verify(data):
    require(
        (data["seed"], data["fixtures"], data["vocab"]) == (SEED, digest(list(fixtures())), VOCAB),
        "stress identity",
    )
    out = {}
    for expected, row in zip(layout(), data["blocks"], strict=True):
        require(expected == {k: v for k, v in row.items() if k != "diff"}, "boundary layout")
        size = len(row["rows"]) * (1 if row["changed"] else 3)
        require(len(row["diff"]) == size, "boundary coverage")
        name = "causal" if row["changed"] else "serial"
        d = out.setdefault(name, dict(vectors=0, exact=0, top1_changes=0, different_scalars=0, max_abs=0.0))
        for count, top, err in row["diff"]:
            require(
                type(count) is int
                and 0 <= count <= VOCAB
                and top in (0, 1)
                and 0 <= err < float("inf")
                and (count or (not top and not err)),
                "boundary comparison",
            )
            d["vectors"] += 1
            d["exact"] += int(count == 0)
            d["top1_changes"] += top
            d["different_scalars"] += count
            d["max_abs"] = max(d["max_abs"], err)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--report", type=Path, default=DEFAULT)
    ap.add_argument("--require-exact", action="store_true")
    a = ap.parse_args()
    if a.model:
        data = measure(a.model)
        verify(data)
        with a.report.open("xb") as f:
            f.write(encode(data) + b"\n")
    else:
        data = json.loads(a.report.read_bytes())
    metrics = verify(data)
    print(json.dumps(metrics, indent=2))
    if a.require_exact and any(v["vectors"] != v["exact"] for v in metrics.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
