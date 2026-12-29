"""ID-only draft sampling. No probability mass or score leaves the GPU."""

from __future__ import annotations

from functools import lru_cache
from typing import Any


@lru_cache(maxsize=1)
def _kernels() -> tuple[Any, Any]:
    import triton
    import triton.language as tl

    @triton.jit
    def first(x, tmp, V: tl.constexpr, B: tl.constexpr):  # type: ignore[no-untyped-def]
        row = tl.program_id(0)
        part = tl.program_id(1)
        i = part * B + tl.arange(0, B)
        z = tl.load(x + row * V + i, i < V, other=-float("inf")).to(tl.float32)
        m = tl.max(z, 0)
        winner = tl.min(tl.where(z == m, i, V), 0)
        out = 2 * (row * tl.cdiv(V, B) + part)
        tl.store(tmp + out, m)
        tl.store(tmp + out + 1, winner)

    @triton.jit
    def last(tmp, ids, P: tl.constexpr, B: tl.constexpr, V: tl.constexpr):  # type: ignore[no-untyped-def]
        row = tl.program_id(0)
        i = tl.arange(0, B)
        loc = 2 * (row * P + i)
        val = tl.load(tmp + loc, i < P, other=-float("inf"))
        token = tl.load(tmp + loc + 1, i < P, other=V).to(tl.int32)
        win = tl.min(tl.where(val == tl.max(val, 0), token, V), 0)
        tl.store(ids + row, win)

    return first, last


def draft_ids(x: Any) -> Any:
    import torch
    import triton

    n, v = x.shape
    if not x.is_contiguous() or not x.is_cuda or not 0 < v <= 2**24 or x.dtype != torch.bfloat16:
        raise ValueError("Draft IDs need contiguous BF16 CUDA rows")
    p = triton.cdiv(v, 1024)
    tmp = torch.empty((n, p, 2), device=x.device, dtype=torch.float32)
    out = torch.empty((n, 1), device=x.device, dtype=torch.int32)
    a, b = _kernels()
    a[(n, p)](x, tmp, v, 1024, num_warps=4)
    b[(n,)](tmp, out, p, triton.next_power_of_2(p), v, num_warps=1)
    return out
