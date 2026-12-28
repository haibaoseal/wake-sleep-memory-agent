"""Measure the host enqueue boundary and the synchronized end of a decode step.

Run in a separate GPU process. Enqueue time can overlap kernels. These are
elapsed intervals, not an estimate of pure device time or of GPU utilization.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from src.wake_engine.agent import HuggingFaceLoRABackend
from src.wake_engine.continuous import ContinuousDecoder
from src.wake_engine.paged_kv import PagePool


class TimedDecoder(ContinuousDecoder):
    def _run_paged_forward(self, *args, **kwargs):
        self.begin = time.perf_counter()
        output = super()._run_paged_forward(*args, **kwargs)
        self.sent = time.perf_counter()
        return output


def measure(model, trace, graph=False):

    backend = HuggingFaceLoRABackend(model, load_in_4bit=False, temperature=0.0)
    assert ContinuousDecoder.supported(backend) and backend.model.device.type == "cuda"
    backend.model.generation_config.eos_token_id = []
    backend.model.generation_config.repetition_penalty = 1.0
    pool = PagePool(16384, 16, prefix_caching=True)
    decoder = TimedDecoder(backend, pool, 1024, "triton", decode_cuda_graphs=graph)
    result = []
    for case in ("solo", "shared"):
        prompts = next(t["prompts"] for t in trace["traces"] if t["case"] == case)
        for batch in (1, 8):
            timings = []
            for repeat in range(3):
                pool.clear_cache()
                decoder.step([(row["ids"], 17) for row in prompts[:batch]])
                while any(not row.output for row in decoder.rows):
                    decoder.step([])
                assert len(decoder.rows) == batch and all(len(row.output) == 1 for row in decoder.rows)
                for _ in range(16):
                    start = time.perf_counter()
                    decoder.step([])
                    finish = time.perf_counter()
                    if repeat:
                        timings.append(
                            [
                                (b - a) * 1000
                                for a, b in (
                                    (start, decoder.begin),
                                    (decoder.begin, decoder.sent),
                                    (decoder.sent, finish),
                                    (start, finish),
                                )
                            ]
                        )
                assert not decoder.rows and pool.used == 0
            parts = dict(
                zip(
                    ("setup_ms", "forward_return_ms", "sample_and_wait_ms", "step_ms"),
                    [round(statistics.median(x), 4) for x in zip(*timings, strict=True)],
                    strict=True,
                )
            )
            entry = {"case": case, "batch": batch, "steps": len(timings), **parts}
            print(entry, flush=True)
            result.append(entry)
    if graph and not decoder.graph_replays:
        raise RuntimeError("No graphs replayed")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--graph", action="store_true")
    args = ap.parse_args()
    res = measure(args.model, json.loads(args.trace.read_bytes()), args.graph)
    with args.output.open("x") as f:
        json.dump(res, f, indent=2)
