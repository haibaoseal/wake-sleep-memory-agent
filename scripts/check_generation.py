"""Measure greedy kernels and re-score real continuations on their own prefixes.

Run separately from the timed workers. No new tokens or feedback are sent to
them. A different implementation can legitimately choose a different maximum
under BF16 ties. This check measures local agreement, not language quality.
"""

import argparse
import json
from pathlib import Path
from statistics import median

from scripts.open_loop import digest
from scripts.report_generation import BREAKDOWN, require


def measure(fn):
    """Return a warmed graph executing 16 calls with fixed input addresses."""
    import torch

    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(16):
            fn()
    graph.replay()
    torch.cuda.synchronize()

    def trial():
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(20):
            graph.replay()
        end.record()
        end.synchronize()
        return round(1000 * start.elapsed_time(end) / 320, 4)

    return trial


def sampling(batch):
    import torch

    from src.wake_engine.packed_ops import greedy

    logits = torch.randn((batch, 151936), device="cuda", dtype=torch.bfloat16)

    def previous():
        scores = logits.float()
        ids = scores.argmax(dim=1, keepdim=True)
        logp = scores.log_softmax(dim=1).gather(1, ids)
        return torch.cat((ids.float(), logp), dim=1)

    def fused():
        return greedy(logits)

    a, b = previous(), fused()
    require(torch.equal(a[:, 0], b[:, 0]), "Wrong greedy IDs")
    error = float((a[:, 1] - b[:, 1]).abs().max())
    require(error < 3e-5, "Wrong greedy confidence")
    runners = dict(torch=measure(previous), triton=measure(fused))
    times = {key: [] for key in runners}
    for i in range(8):
        for key in list(runners)[:: -1 if i % 2 else 1]:
            times[key].append(runners[key]())
    return {
        "batch": batch,
        "max_logprob_error": error,
        "us": times,
        "median_us": {k: median(v) for k, v in times.items()},
    }


def check(model, trace, path, arm):
    import torch

    data = json.loads(path.read_bytes())
    require(data["trace_hash"] == digest(trace) and data["engine"] == arm, "Wrong trial")
    rows = data["rows"]
    matches = ties = within = count = 0
    largest = 0.0
    # Fixed subset by input order, independent of throughput and token agreement.
    for p, row in zip(trace["prompts"][:8], rows[:8], strict=True):
        target = row["out"]
        require(row["rid"] == p["rid"] and len(target) == p["limit"], "Wrong row")
        tokens = torch.tensor([p["ids"] + target[:-1]], device=model.device)
        logits = model(input_ids=tokens, use_cache=False, logits_to_keep=len(target)).logits[0].float()
        ids = torch.tensor(target, device=model.device)
        score, index = logits.max(dim=1)
        gap = score - logits.gather(1, ids[:, None]).squeeze(1)
        matches += int((ids == index).sum())
        ties += int((gap == 0).sum())
        within += int((gap <= 0.5).sum())
        count += len(ids)
        largest = max(largest, float(gap.max()))
    return {
        "case": trace["case"],
        "seed": trace["seed"],
        "trace_hash": data["trace_hash"],
        "engine": arm,
        "output_hash": digest([r["out"] for r in rows]),
        "rows": 8,
        "tokens": count,
        "argmax": matches,
        "including_ties": ties,
        "within_half_logit": within,
        "max_logit_gap": largest,
    }


def main():
    import torch

    from src.wake_engine.agent import HuggingFaceLoRABackend
    from src.wake_engine.packed_generation import PackedModel

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace", required=True, type=Path)
    ap.add_argument("--varied", required=True, type=Path)
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    torch.manual_seed(53)
    model = HuggingFaceLoRABackend(args.model, load_in_4bit=False, temperature=0.0).model
    require(PackedModel.supports(model), "Needs an unmodified BF16 Qwen2 checkpoint")
    observations = []
    with torch.inference_mode():
        samples = [sampling(n) for n in (1, 4, 8)]
        for t in samples:
            print(t["batch"], t["median_us"], flush=True)
        for bundle in (args.trace, args.varied):
            for t in json.loads(bundle.read_bytes())["traces"]:
                case = t["case"]
                if any(x["case"] == case for x in observations):
                    continue
                names = (
                    ("adaptive", "vllm", "verified")
                    if case in (*BREAKDOWN, "varied")
                    else ("adaptive", "vllm")
                )
                for arm in names:
                    path = args.raw / f"{arm}-{case}-{t['seed']}.json"
                    entry = check(model, t, path, arm)
                    print(arm, case, entry["argmax"], entry["tokens"], entry["max_logit_gap"], flush=True)
                    observations.append(entry)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump({"sampling": samples, "scores": observations}, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
