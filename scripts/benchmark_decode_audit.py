"""Balanced CUDA comparison of seven decode paths, with an independent FP32 oracle.

Run with python -m scripts.benchmark_decode_audit --output outputs/decode.json.
Synthetic single-layer inputs only. No checkpoints, HTTP calls or timing of input setup.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

from scripts.benchmark_triton_kernel import _time_cold_l2
from src.wake_engine.triton_paged_attn import (
    paged_attention_decode,
    store_kv_to_pages,
    triton_available,
)

METHODS = ("repeat", "gather_gqa", "dense_gqa", "per_head", "grouped", "gather_fold", "dense_fold")
SHAPES = ((1, 128), (8, 2048), (16, 2048))
PAGE, HEADS, KV_HEADS, DIM = 16, 12, 2, 128
WARMUP, ITERS = 20, 80


def trial(b, length, turn, flush):
    seed = 2900 + turn
    torch.manual_seed(seed)
    cfg = {"device": "cuda", "dtype": torch.bfloat16}
    pages = math.ceil(length / PAGE)
    total = pages * b
    table = torch.randperm(total, device="cuda").view(b, pages).int()
    pos = torch.arange(length, device="cuda")
    rp, ro = table[:, pos // PAGE].long(), pos % PAGE
    wp, wo = rp[:, -1], ro[-1:].expand(b)
    slots = (wp * PAGE + wo).int().view(b, 1)
    lens = torch.full((b,), length, device="cuda", dtype=torch.int32)
    k = torch.randn((total, KV_HEADS, PAGE, DIM), **cfg)
    v = torch.randn_like(k)
    q = torch.randn((b, HEADS, 1, DIM), **cfg)
    kn = torch.randn((b, KV_HEADS, 1, DIM), **cfg)
    vn = torch.randn_like(kn)
    # Start from the same logical history; no conversion charged to the dense layout.
    kd = k[rp, :, ro, :].transpose(1, 2).contiguous()
    vd = v[rp, :, ro, :].transpose(1, 2).contiguous()
    kd[:, :, -1:] = kn
    vd[:, :, -1:] = vn
    group = HEADS // KV_HEADS
    # Explicit attention over KV groups, independent of both SDPA and Triton.
    scores = q.float().view(b, KV_HEADS, group, DIM) @ kd.float().transpose(-1, -2)
    ref = ((scores / math.sqrt(DIM)).softmax(-1) @ vd.float()).reshape(b, 1, HEADS, DIM)

    def fold(keys, values):
        # For a single query position all G query heads see the same keys.
        # Fold G into noncausal query rows; SDPA no longer needs explicit KV copies.
        queries = q.view(b, KV_HEADS, group, DIM)
        return sdpa(queries, keys, values).reshape(b, 1, HEADS, DIM)

    def gather(native, folded=False):
        k[wp, :, wo, :] = kn[:, :, 0]
        v[wp, :, wo, :] = vn[:, :, 0]
        keys = k[rp, :, ro, :].transpose(1, 2)
        values = v[rp, :, ro, :].transpose(1, 2)
        if folded:
            return fold(keys, values)
        if not native:
            keys = keys.repeat_interleave(group, 1)
            values = values.repeat_interleave(group, 1)
        return sdpa(q, keys, values, enable_gqa=native).transpose(1, 2)

    def dense(folded=False):
        kd[:, :, -1:] = kn
        vd[:, :, -1:] = vn
        if folded:
            return fold(kd, vd)
        return sdpa(q, kd, vd, enable_gqa=True).transpose(1, 2)

    def paged(grouped):
        store_kv_to_pages(kn, vn, k, v, slots, PAGE)
        return paged_attention_decode(q, k, v, table, lens, DIM**-0.5, PAGE, use_gqa_grouped=grouped)

    fns = (
        lambda: gather(False),
        lambda: gather(True),
        dense,
        lambda: paged(False),
        lambda: paged(True),
        lambda: gather(True, True),
        lambda: dense(True),
    )
    order = [(turn + j) % len(fns) for j in range(len(fns))]
    results = {}
    for i in order:
        # Poison the slot so a broken write cannot inherit the previous method's answer.
        k[wp, :, wo, :] = float("nan")
        v[wp, :, wo, :] = float("nan")
        kd[:, :, -1:] = float("nan")
        vd[:, :, -1:] = float("nan")
        out = fns[i]()
        torch.testing.assert_close(out.float(), ref, rtol=0, atol=0.01)
        error = (out.float() - ref).abs().max().item()
        p50, p95, extra = _time_cold_l2(fns[i], flush, warmup=WARMUP, iters=ITERS)
        results[METHODS[i]] = dict(p50_us=p50, p95_us=p95, extra_mib=extra, max_abs_err=error)
    return dict(seed=seed, order=[METHODS[i] for i in order], results=results)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    if not triton_available():
        raise RuntimeError("A CUDA device, Triton and native PyTorch GQA are required")
    import triton

    torch.backends.cuda.matmul.allow_tf32 = False
    flush = torch.empty(96 * 1024**2, device="cuda", dtype=torch.uint8)
    cases = []
    for b, length in SHAPES:
        rounds = [trial(b, length, j, flush) for j in range(len(METHODS))]
        summary = {m: statistics.median(r["results"][m]["p50_us"] for r in rounds) for m in METHODS}
        print(b, length, summary, flush=True)
        cases.append(dict(batch=b, length=length, median_us=summary, rounds=rounds))
    report = dict(
        schema="decode-audit-v1",
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        triton=triton.__version__,
        cuda=torch.version.cuda,
        dtype="bf16",
        page=PAGE,
        heads=HEADS,
        kv_heads=KV_HEADS,
        head_dim=DIM,
        warmup=WARMUP,
        iterations=ITERS,
        sweep_mib=96,
        cases=cases,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
