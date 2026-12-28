"""Hold the batch plan fixed when comparing eager and captured model steps.

Does not compare latency. The same model drives two independent KV pools. The
CPU chooses a deterministic refill schedule after each pair of decoding steps.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.open_loop import digest
from src.wake_engine.agent import HuggingFaceLoRABackend
from src.wake_engine.continuous import ContinuousDecoder
from src.wake_engine.paged_kv import PagePool


def audit(backend, trace, count):
    import torch

    def make(graph):
        pool = PagePool(16384, 16, prefix_caching=True)
        return Recorder(backend, pool, 1024, "triton", decode_cuda_graphs=graph)

    ref, opt = make(False), make(True)
    if len(trace["prompts"]) < count:
        raise ValueError("Not enough prompts")
    pending = list(enumerate(trace["prompts"][:count]))
    live = []
    steps = exact = 0
    same_confidence = 0
    while live or pending:
        # Intentionally exercise row movement, variable length and refills.
        batch = []
        for _ in range(min((3, 1, 4, 2)[steps % 4], 8 - len(live), len(pending))):
            rid, row = pending.pop(0)
            live.append(rid)
            batch.append((row["ids"], row["limit"]))
        with torch.inference_mode():
            a, b = ref.step(batch), opt.step(batch)
        if a.keys() != b.keys() or len(ref.rows) != len(opt.rows):
            raise RuntimeError("Different rows finished")
        for i in sorted(a, reverse=True):
            live.pop(i)
            same_confidence += int(a[i][1] == b[i][1])
            exact += int(ref.completed_ids[i] == opt.completed_ids[i])
        for eager, captured in zip(ref.rows, opt.rows, strict=True):
            if eager.table.pages != captured.table.pages or eager.table.length != captured.table.length:
                raise RuntimeError("Different page schedule")
        steps += 1
        if steps > count * 256:
            raise RuntimeError("No progress")
    # Count each generated position exactly once in sampler order.
    checked = sum(row["limit"] for row in trace["prompts"][:count])
    matched = sum(int(a == b) for a, b in zip(ref.emitted, opt.emitted, strict=True))
    if matched > checked or len(ref.emitted) != checked or ref.pool.used or opt.pool.used:
        raise RuntimeError("Wrong token count or leaked pages")
    result = {
        "case": trace["case"],
        "seed": trace["seed"],
        "trace_hash": digest(trace),
        "steps": steps,
        "sequences": count,
        "exact": exact,
        "confidence_equal": same_confidence,
        "tokens": checked,
        "matching_tokens": matched,
        "captures": opt.graph_captures,
        "replays": opt.graph_replays,
    }
    ref.close()
    opt.close()
    return result


class Recorder(ContinuousDecoder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.emitted = []

    def _sample(self, rows, scores):
        finished = super()._sample(rows, scores)
        self.emitted.extend(row.output[-1] for row in rows)
        return finished


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    backend = HuggingFaceLoRABackend(args.model, load_in_4bit=False, temperature=0.0)
    if not ContinuousDecoder.supported(backend) or backend.model.device.type != "cuda":
        raise RuntimeError("Requires a supported CUDA model")
    backend.model.generation_config.eos_token_id = []
    backend.model.generation_config.repetition_penalty = 1.0
    results = []
    for trace in json.loads(args.trace.read_bytes())["traces"]:
        if any(t["case"] == trace["case"] for t in results):
            continue
        result = audit(backend, trace, args.count)
        print(result, flush=True)
        results.append(result)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
    if any(
        t["exact"] != t["sequences"] or t["matching_tokens"] != t["tokens"] or not t["replays"]
        for t in results
    ):
        raise SystemExit("Replay gate failed")


if __name__ == "__main__":
    main()
