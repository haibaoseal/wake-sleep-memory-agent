"""Paired single-batch ablation. Same frozen models, table policy and graph shapes."""

import argparse
import json
import time
from pathlib import Path

from scripts.open_loop import digest
from scripts.report_open_loop import require
from scripts.shift_diagnostics import compute
from src.wake_engine.agent import HuggingFaceLoRABackend
from src.wake_engine.continuous import ContinuousDecoder
from src.wake_engine.horizon import Horizon
from src.wake_engine.neural_draft import NeuralDraft, _Cursor
from src.wake_engine.packed_generation import plan
from src.wake_engine.paged_kv import BlockTable, PagePool


class Synchronous(NeuralDraft):
    """Control that returns each proposed ID to Python and checks target choices on CPU."""

    def run(self, rows, pool, target, k):
        import torch

        packet = plan(pool, rows, [[r.output[-1]] + [0] * k for r in rows], False)
        cursors = [_Cursor(BlockTable(r.table.pages, r.draft_upto)) for r in rows]
        chunks = [(r.prompt + r.output)[r.draft_upto :] for r in rows]
        n = len(rows)
        for j in range(k):
            aux = plan(pool, cursors, chunks, False, reserved=True)
            picks, _ = self.runner.replay_packet(aux, j)
            self.host[:n, 0].copy_(picks[:n, 0], non_blocking=True)
            torch.cuda.current_stream().synchronize()
            chunks = [[int(x)] for x in self.host[:n, 0].tolist()]
            for i, chunk in enumerate(chunks):
                packet[1][i * (k + 1) + 1 + j] = chunk[0]
        choices, cold = target.verify(packet, n * (k + 1))
        offered = [min(r.limit - len(r.output) - 1, k) for r in rows]
        results = []
        for i, r in enumerate(rows):
            start = i * (k + 1)
            take = 1
            for j in range(offered[i]):
                if choices[start + j][0] != packet[1][start + 1 + j]:
                    break
                take += 1
            end = r.table.length - (k + 1) + take
            r.draft_upto = min(end, r.table.length - 1)
            pool.trim_uncommitted(r.table, end)
            results.append(choices[start : start + take])
        self.policy.learn(k, [len(result) - 1 for result in results], offered)
        self.policy.counts["readbacks"] += k + 1
        return results, cold


def measure(backend, pool, assistant, batch):
    import torch

    p = assistant.policy
    p.counts.clear()
    p.reset()
    decoder = ContinuousDecoder(backend, pool, 1024, "triton", True, "adaptive", assistant=assistant)
    require(not decoder.step([(p["ids"], p["limit"]) for p in batch]), "unexpected prefill finish")
    require(len(decoder.rows) == 8 and all(len(r.output) == 1 for r in decoder.rows), "incomplete prefill")
    live = list(range(8))
    answers = {}
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    while live:
        done = decoder.step([])
        for i in sorted(done, reverse=True):
            answers[live.pop(i)] = decoder.completed_ids[i]
    torch.cuda.synchronize()
    elapsed = time.perf_counter_ns() - start
    require(not pool.used and not pool.cached_pages and not pool.prefix_queries, "private pages retained")
    decoder.close(drop_pool=False)
    return dict(
        us=elapsed // 1000,
        proposal_reads=p.counts["readbacks"],
        calls=p.counts["calls"],
        proposed=p.counts["proposed"],
        accepted=p.counts["accepted"],
        forwards=decoder.forwards - 1,
        output_hash=digest([answers[i] for i in range(8)]),
    )


class Record(Horizon):
    def __init__(self):
        super().__init__(fixed=True)
        self.events = []

    def learn(self, k, accepted, offered):
        super().learn(k, accepted, offered)
        self.events.append([sum(x >= 1 for x in accepted), sum(x >= 1 for x in offered)])


def collect_signals(backend, pool, device, batch):
    # No arrivals during a group, no pressure feedback or shared context.
    policy = Record()
    device.policy = policy
    results = []
    for i in range(6):
        start = i * 8
        copy = []
        for j in range(start, start + 8):
            q = f"Write the digit {j % 10} separated by spaces exactly {90 + j} times. No introduction."
            ids = backend.tokenizer.apply_chat_template(
                [{"role": "user", "content": q}], tokenize=True, add_generation_prompt=True
            )
            copy.append({"ids": ids, "limit": 64})
        for kind, part in (("copy", copy), ("open", batch[start : start + 8])):
            policy.events = []
            result = measure(backend, pool, device, part)
            results.append(dict(kind=kind, events=policy.events, output_hash=result["output_hash"]))
    return results


def main():
    import torch

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    trace = next(t for t in json.loads(args.trace.read_bytes())["traces"] if t["seed"] == 8202)
    batch = trace["prompts"]
    target = HuggingFaceLoRABackend(args.model, load_in_4bit=False, temperature=0.0)
    target.model.generation_config.eos_token_id = []
    target.model.generation_config.repetition_penalty = 1.0
    draft = HuggingFaceLoRABackend(args.draft, load_in_4bit=False, temperature=0.0)
    pool = PagePool(16384, 16)
    host = Synchronous(draft.model, Horizon(fixed=True))
    device = NeuralDraft(draft.model, Horizon(fixed=True))
    rows = []
    with torch.inference_mode():
        # Keep exactly one packed copy of each model and one set of graph addresses.
        measure(target, pool, device, batch[:8])
        host.pool, host.runner, host.host = device.pool, device.runner, device.host
        for arm in [host, device]:
            for j in range(6):
                measure(target, pool, arm, batch[8 * j : 8 * j + 8])
        for i in range(12):
            offset = i % 6
            part = batch[offset * 8 : offset * 8 + 8]
            first = "host" if (i + i // 6) % 2 == 0 else "device"
            row = {"group": offset, "first": first}
            for name in [first, "host" if first == "device" else "device"]:
                row[name] = measure(target, pool, host if name == "host" else device, part)
            for k in ("calls", "proposed", "accepted", "forwards", "output_hash"):
                require(row["host"][k] == row["device"][k], f"pair drift in {k}")
            rows.append(row)
            print(i, row["host"]["us"], row["device"]["us"], flush=True)
        data = dict(
            trace_hash=digest(trace), pairs=rows, signals=collect_signals(target, pool, device, batch)
        )
        data["summary"] = compute(data)
    with args.out.open("x") as f:
        json.dump(data, f, indent=2)


if __name__ == "__main__":
    main()
