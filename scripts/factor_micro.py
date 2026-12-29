"""Untimed relative to delivery. Paired CUDA graph replays with fixed causal inputs."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from scripts.factor_logits import TRACE
from scripts.open_loop import digest, encode
from scripts.report_open_loop import require

ROUNDS = 9
REPEATS = 32
SHAPES = (1, 2, 4, 8)
DEFAULT = Path(__file__).resolve().parents[1] / "reports/perf/factor/micro.json"


def measure(path, trace, role):
    import torch

    from src.wake_engine.agent import HuggingFaceLoRABackend
    from src.wake_engine.packed_generation import PackedModel, pack_frozen_worker, plan
    from src.wake_engine.paged_kv import BlockTable, PagePool
    from src.wake_engine.reliable import pin_reductions

    doc = json.loads(trace.read_bytes())
    require(digest(doc) == TRACE, "trace")
    ids = [p["ids"] for p in doc["traces"][0]["prompts"][:8]]
    require(min(map(len, ids)) >= 123, "short prompt")
    pin_reductions()
    m = HuggingFaceLoRABackend(str(path.resolve()), load_in_4bit=False, temperature=0.0).model
    pack_frozen_worker(m)
    target = role == "target"
    count = 3 if target else 1
    storage = PagePool(8192, 16)
    storage.allocate(m)
    with torch.inference_mode():
        model = PackedModel(m, storage.storage, 1.0, precise_head=target)

        def packet(n, compact):
            pool = PagePool(8192, 16)
            group = [SimpleNamespace(table=BlockTable()) for _ in range(n)]
            shape, values = plan(pool, group, [x[:120] for x in ids[:n]], False, compact=compact)
            model._forward(torch.tensor(values, dtype=torch.int32, device="cuda"), shape)
            shape, values = plan(pool, group, [x[120 : 120 + count] for x in ids[:n]], False, compact=compact)
            return replace(shape, verify=target), values

        def timed(entry):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(REPEATS):
                entry.graph.replay()
            end.record()
            end.synchronize()
            return round(start.elapsed_time(end) * 1000 / REPEATS, 4)

        data = []
        for n in SHAPES:
            entries = []
            meta = []
            for opt in (False, True):
                model.proposal_only = opt and not target
                shape, values = packet(n, opt)
                meta.append([shape.size, len(values) * 4])
                entry = model._capture(shape, torch.tensor(values, dtype=torch.int32, device="cuda"))
                for _ in range(6):
                    entry.graph.replay()
                entries.append(entry)
            torch.cuda.synchronize()
            picks = [e.outputs[: n * count, 0].long().tolist() for e in entries]
            require(picks[0] == picks[1], "winner drift")
            pairs = []
            for rep in range(ROUNDS):
                times = [0.0, 0.0]
                for side in (rep % 2, 1 - rep % 2):
                    times[side] = timed(entries[side])
                pairs.append(times)
            data.append(dict(n=n, packets=meta, picks=digest(picks[0]), times_us=pairs))
    return dict(role=role, trace=TRACE, repeats=REPEATS, prefix=120, rows=data)


def verify(data):
    out = {}
    require(set(data) == {"target", "draft"}, "roles")
    for k, x in data.items():
        require((x["role"], x["trace"], x["repeats"], x["prefix"]) == (k, TRACE, REPEATS, 120), "trial")
        rows = []
        for n, row in zip(SHAPES, x["rows"], strict=True):
            pairs = row["times_us"]
            require(n == row["n"] and len(row["picks"]) == 64 and len(pairs) == ROUNDS, "samples")
            require(all(len(t) == 2 and all(0 < v < 1e6 for v in t) for t in pairs), "duration")
            width = n * (3 if k == "target" else 1)
            old, new = row["packets"]
            require(width <= new[0] <= old[0] and new[1] < old[1], "packet size")
            a, b = map(median, zip(*pairs, strict=True))
            rows.append(
                dict(
                    n=n,
                    pinned_us=a,
                    compact_us=b,
                    change_pct=round((b / a - 1) * 100, 3),
                    wins=sum(x > y for x, y in pairs),
                )
            )
        out[k] = rows
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--role", choices=["draft", "target"])
    for key in ("model", "folder"):
        ap.add_argument("--" + key, type=Path)
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--report", type=Path, default=DEFAULT)
    a = ap.parse_args()
    if a.role:
        d = measure(a.model, a.folder / "factor.json", a.role)
        with (a.folder / (a.role + ".micro.json")).open("xb") as f:
            f.write(encode(d))
        return
    if a.combine:
        d = {k: json.loads((a.folder / (k + ".micro.json")).read_bytes()) for k in ("draft", "target")}
        verify(d)
        with a.report.open("xb") as f:
            f.write(encode(d) + b"\n")
    else:
        d = json.loads(a.report.read_bytes())
    print(json.dumps(verify(d), indent=2))


if __name__ == "__main__":
    main()
