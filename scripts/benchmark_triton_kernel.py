"""Micro-benchmark: Triton GQA-Grouped FlashDecoding vs Per-Head Triton vs PyTorch Gather+SDPA.

Includes an explicit 96 MiB L2-cache flush buffer (exceeding RTX 4080 AD104's 48 MiB L2)
before every timed iteration so reported HBM bandwidth reflects cold-L2 steady-state
decoding rather than L2-resident single-layer cache hits.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.wake_engine.triton_paged_attn import (
    _choose_num_splits,
    paged_attention_decode,
    store_kv_to_pages,
    triton_available,
)


def _time_cold_l2(
    fn: Any, flush_buf: torch.Tensor, warmup: int = 20, iters: int = 80
) -> tuple[float, float, float]:
    """Measure cold-L2 CUDA kernel latency (us) and peak extra activation VRAM (MiB)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_alloc = torch.cuda.memory_allocated()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        flush_buf.zero_()
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()

    peak_extra_mib = max(0.0, (torch.cuda.max_memory_allocated() - base_alloc) / (1024 * 1024))
    times_us = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends, strict=True))
    p50_us = statistics.median(times_us)
    p95_us = times_us[math.ceil(len(times_us) * 0.95) - 1]
    return round(p50_us, 2), round(p95_us, 2), round(peak_extra_mib, 3)


def benchmark_profile(
    name: str,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    batches: list[int],
    seq_lens: list[int],
    flush_buf: torch.Tensor,
) -> list[dict[str, Any]]:
    dtype = torch.bfloat16
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    gqa_group = num_q_heads // num_kv_heads
    scale = 1.0 / math.sqrt(head_dim)
    rows: list[dict[str, Any]] = []

    for batch in batches:
        for seq_len in seq_lens:
            pages_per_seq = (seq_len + page_size - 1) // page_size
            total_pages = batch * pages_per_seq + 4
            k_cache = torch.randn((total_pages, num_kv_heads, page_size, head_dim), device="cuda", dtype=dtype)
            v_cache = torch.randn_like(k_cache)
            perm = torch.randperm(total_pages, device="cpu").tolist()
            block_tables = torch.zeros((batch, pages_per_seq), device="cuda", dtype=torch.int32)
            read_pages = torch.zeros((batch, seq_len), device="cuda", dtype=torch.long)
            read_offs = torch.zeros((batch, seq_len), device="cuda", dtype=torch.long)
            slot_mapping = torch.zeros((batch, 1), device="cuda", dtype=torch.int32)
            write_pages = torch.zeros((batch,), device="cuda", dtype=torch.long)
            write_offs = torch.zeros((batch,), device="cuda", dtype=torch.long)

            for b in range(batch):
                seq_pages = perm[b * pages_per_seq : (b + 1) * pages_per_seq]
                block_tables[b] = torch.tensor(seq_pages, device="cuda", dtype=torch.int32)
                pos = torch.arange(seq_len, device="cuda")
                p_tensor = torch.tensor(seq_pages, device="cuda", dtype=torch.long)
                read_pages[b] = p_tensor[pos // page_size]
                read_offs[b] = pos % page_size
                last_p = seq_pages[(seq_len - 1) // page_size]
                last_o = (seq_len - 1) % page_size
                slot_mapping[b, 0] = last_p * page_size + last_o
                write_pages[b] = last_p
                write_offs[b] = last_o

            seq_lens_t = torch.full((batch,), seq_len, device="cuda", dtype=torch.int32)
            q = torch.randn((batch, num_q_heads, 1, head_dim), device="cuda", dtype=dtype)
            k_new = torch.randn((batch, num_kv_heads, 1, head_dim), device="cuda", dtype=dtype)
            v_new = torch.randn((batch, num_kv_heads, 1, head_dim), device="cuda", dtype=dtype)

            def run_gather_sdpa() -> torch.Tensor:
                k_cache[write_pages, :, write_offs, :] = k_new[:, :, 0, :]
                v_cache[write_pages, :, write_offs, :] = v_new[:, :, 0, :]
                k_dense = k_cache[read_pages, :, read_offs, :].transpose(1, 2)
                v_dense = v_cache[read_pages, :, read_offs, :].transpose(1, 2)
                k_rep = k_dense.repeat_interleave(gqa_group, dim=1)
                v_rep = v_dense.repeat_interleave(gqa_group, dim=1)
                out = F.scaled_dot_product_attention(q, k_rep, v_rep, scale=scale)
                return out.transpose(1, 2).contiguous()

            def run_triton_per_head() -> torch.Tensor:
                store_kv_to_pages(k_new, v_new, k_cache, v_cache, slot_mapping, page_size)
                return paged_attention_decode(
                    q, k_cache, v_cache, block_tables, seq_lens_t, scale, page_size, use_gqa_grouped=False
                )

            def run_triton_gqa() -> torch.Tensor:
                store_kv_to_pages(k_new, v_new, k_cache, v_cache, slot_mapping, page_size)
                return paged_attention_decode(
                    q, k_cache, v_cache, block_tables, seq_lens_t, scale, page_size, use_gqa_grouped=True
                )

            ref_out = run_gather_sdpa()
            tri_out = run_triton_gqa()
            max_abs_err = round(float((tri_out.float() - ref_out.float()).abs().max().item()), 6)

            gather_p50, gather_p95, gather_vram = _time_cold_l2(run_gather_sdpa, flush_buf)
            per_head_p50, _, _ = _time_cold_l2(run_triton_per_head, flush_buf)
            gqa_p50, gqa_p95, gqa_vram = _time_cold_l2(run_triton_gqa, flush_buf)

            # Minimum algorithmic HBM bytes for 1-token GQA decode: read K+V + Q + Out
            kv_bytes = 2 * batch * num_kv_heads * seq_len * head_dim * elem_bytes
            qo_bytes = 2 * batch * num_q_heads * head_dim * elem_bytes
            total_bytes = kv_bytes + qo_bytes
            gqa_bw_gbs = round((total_bytes / (gqa_p50 * 1e-6)) / 1e9, 1)
            gather_bw_gbs = round((total_bytes / (gather_p50 * 1e-6)) / 1e9, 1)
            flops = 4 * batch * num_q_heads * seq_len * head_dim
            arith_intensity = round(flops / total_bytes, 2)

            row = {
                "profile": name,
                "batch": batch,
                "seq_len": seq_len,
                "page_size": page_size,
                "num_splits": _choose_num_splits(batch, num_kv_heads, pages_per_seq, use_gqa=True),
                "gather_sdpa_p50_us": gather_p50,
                "gather_sdpa_p95_us": gather_p95,
                "gather_sdpa_extra_vram_mib": gather_vram,
                "gather_eff_bw_gbs": gather_bw_gbs,
                "triton_per_head_p50_us": per_head_p50,
                "triton_gqa_p50_us": gqa_p50,
                "triton_gqa_p95_us": gqa_p95,
                "triton_gqa_extra_vram_mib": gqa_vram,
                "triton_gqa_eff_bw_gbs": gqa_bw_gbs,
                "speedup_vs_gather": round(gather_p50 / gqa_p50, 2),
                "speedup_vs_per_head": round(per_head_p50 / gqa_p50, 2),
                "arithmetic_intensity_flops_per_byte": arith_intensity,
                "max_abs_err_bf16": max_abs_err,
            }
            rows.append(row)
            print(
                f"{name} B={batch:2d} T={seq_len:4d}: gather={gather_p50:7.1f}us ({gather_vram:6.2f}MiB) | "
                f"per-head={per_head_p50:6.1f}us | GQA-TC={gqa_p50:6.1f}us ({gqa_vram:5.2f}MiB) | "
                f"{row['speedup_vs_gather']:5.2f}x vs gather ({row['speedup_vs_per_head']:4.2f}x vs per-head) | "
                f"cold-L2 BW={gqa_bw_gbs:5.1f} GB/s | err={max_abs_err}",
                flush=True,
            )
            torch.cuda.empty_cache()

    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/perf/triton_paged_kernel.json"),
    )
    args = parser.parse_args()
    if not triton_available():
        raise RuntimeError("CUDA GPU and OpenAI Triton are required to run this benchmark")

    import triton

    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    # 96 MiB buffer > 48 MiB AD104 L2 cache to force genuine HBM reads each iteration.
    flush_buf = torch.empty(96 * 1024 * 1024 // 4, device="cuda", dtype=torch.int32)

    results: list[dict[str, Any]] = []
    results.extend(
        benchmark_profile(
            name="Qwen2.5-1.5B (Hq=12, Hkv=2, D=128)",
            num_q_heads=12,
            num_kv_heads=2,
            head_dim=128,
            page_size=16,
            batches=[1, 4, 8, 16],
            seq_lens=[256, 512, 1024, 2048],
            flush_buf=flush_buf,
        )
    )
    results.extend(
        benchmark_profile(
            name="Qwen2.5-0.5B (Hq=14, Hkv=2, D=64)",
            num_q_heads=14,
            num_kv_heads=2,
            head_dim=64,
            page_size=16,
            batches=[1, 8, 16],
            seq_lens=[512, 1024, 2048],
            flush_buf=flush_buf,
        )
    )

    payload = {
        "simulated": False,
        "gpu": gpu_name,
        "compute_capability": f"sm_{cc[0]}{cc[1]}",
        "l2_flush_mib": 96,
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "dtype": "bfloat16",
        "page_size": 16,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved cold-L2 kernel benchmark to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
