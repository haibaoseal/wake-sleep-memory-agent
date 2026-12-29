"""Single-tenant, process-scoped precision policy and bounded output controls."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from typing import Any


def pin_reductions() -> None:
    """Set once in the opt-in CUDA worker, before model creation and graph capture."""
    import torch

    torch.backends.cuda.preferred_blas_library("cublaslt")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, False)
    if (
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        or torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k
    ):
        raise RuntimeError("The requested BF16 reduction policy was not applied")


def repeated(ids: list[int] | tuple[int, ...], width: int = 12) -> bool:
    """Any identical block occurring three times without overlap."""
    spans: dict[tuple[int, ...], tuple[int, int]] = {}
    for j in range(len(ids) - width + 1):
        key = tuple(ids[j : j + width])
        n, until = spans.get(key, (0, 0))
        if j >= until:
            if n == 2:
                return True
            spans[key] = (n + 1, j + width)
    return False


class OutputGuard:
    """One per sequence. Read only tokens already committed on this prefix."""

    def __init__(self) -> None:
        self.spans: dict[tuple[int, ...], tuple[int, int]] = {}
        self.edits = 0
        self.armed = False

    def decide(
        self, history: list[int], pick: list[float], stops: set[int], counts: Counter[str]
    ) -> tuple[list[float], bool]:
        alt: float
        flag: float
        if len(pick) == 2:
            # A third disjoint 8-gram cannot finish within a <=4-token
            # verification packet unless two copies were already present.
            token, lp = pick
            alt, lp2, flag = -1, 0.0, 0
            counts["fast_positions"] += 1
        else:
            token, lp, alt, lp2, flag = pick
        counts["checked_positions"] += 1
        counts["close_positions"] += int(flag > 0)
        counts["reranked"] += int(flag == 2)
        if int(token) in stops or len(history) < 7:
            return [token, lp], False
        prefix = tuple(history[-7:])
        key = prefix + (int(token),)
        n, end = self.spans.get(key, (0, 0))
        changed = False
        if n >= 2 and len(history) >= end and self.edits < 4 and int(alt) not in stops:
            if alt < 0:
                raise RuntimeError("Missing risk candidate")
            token, lp = alt, lp2
            key = prefix + (int(token),)
            n, end = self.spans.get(key, (0, 0))
            self.edits += 1
            counts["cycle_breaks"] += 1
            changed = True
        if len(history) >= end:
            self.spans[key] = (n + 1, len(history) + 8)
            self.armed = self.armed or n >= 1
        return [token, lp], changed


@lru_cache(maxsize=1)
def _risk_ops() -> tuple[Any, Any]:
    import triton
    import triton.language as tl

    @triton.jit
    def local2(scores, parts, V: tl.constexpr, B: tl.constexpr):  # type: ignore[no-untyped-def]
        r = tl.program_id(0)
        b = tl.program_id(1)
        i = b * B + tl.arange(0, B)
        s = tl.load(scores + r * V + i, mask=i < V, other=-float("inf")).to(tl.float32)
        top = tl.max(s, 0)
        a = tl.min(tl.where(s == top, i, V), 0)
        rest = tl.where(i == a, -float("inf"), s)
        second = tl.max(rest, 0)
        z = tl.min(tl.where(rest == second, i, V), 0)
        mass = tl.sum(tl.exp(s - top), 0)
        at = (r * tl.cdiv(V, B) + b) * 5
        tl.store(parts + at, top)
        tl.store(parts + at + 1, a)
        tl.store(parts + at + 2, second)
        tl.store(parts + at + 3, z)
        tl.store(parts + at + 4, mass)

    @triton.jit
    def finish2(  # type: ignore[no-untyped-def]
        parts,
        hidden,
        weight,
        out,
        P: tl.constexpr,
        N: tl.constexpr,
        V: tl.constexpr,
        D: tl.constexpr,
        H: tl.constexpr,
        MARGIN: tl.constexpr,
    ):
        r = tl.program_id(0)
        i = tl.arange(0, N)
        off = (r * P + i) * 5
        s = tl.load(parts + off, i < P, other=-float("inf"))
        idx = tl.load(parts + off + 1, i < P, other=V).to(tl.int32)
        second = tl.load(parts + off + 2, i < P, other=-float("inf"))
        alt = tl.load(parts + off + 3, i < P, other=V).to(tl.int32)
        mass = tl.load(parts + off + 4, i < P, other=0.0)
        top = tl.max(s, 0)
        first = tl.min(tl.where(s == top, idx, V), 0)
        s2 = tl.where(idx == first, second, s)
        i2 = tl.where(idx == first, alt, idx)
        runner = tl.max(s2, 0)
        other = tl.min(tl.where(s2 == runner, i2, V), 0)
        lp = -tl.log(tl.sum(tl.exp(s - top) * mass, 0))
        lp2 = lp + runner - top
        close = (top - runner) <= MARGIN
        swapped = tl.full((), False, tl.int1)
        if close:
            d = tl.arange(0, H)
            x = tl.load(hidden + r * D + d, d < D, other=0.0).to(tl.float64)
            a = tl.load(weight + first * D + d, d < D, other=0.0).to(tl.float64)
            b = tl.load(weight + other * D + d, d < D, other=0.0).to(tl.float64)
            xx = tl.sum(a * x, 0)
            yy = tl.sum(b * x, 0)
            swapped = (yy > xx) | ((yy == xx) & (other < first))
        tl.store(out + r * 5, tl.where(swapped, other, first))
        tl.store(out + r * 5 + 1, tl.where(swapped, lp2, lp))
        tl.store(out + r * 5 + 2, tl.where(swapped, first, other))
        tl.store(out + r * 5 + 3, tl.where(swapped, lp, lp2))
        tl.store(out + r * 5 + 4, close.to(tl.int32) + swapped.to(tl.int32))

    return local2, finish2


def risk_top2(scores: Any, hidden: Any, weight: Any) -> Any:
    """Resolve narrow FP32 margins from two original BF16 weight rows in FP64 on GPU."""
    import torch
    import triton

    rows, v = scores.shape
    d = hidden.shape[1]
    if (
        v < 2
        or v > 2**24
        or scores.dtype != torch.float32
        or hidden.dtype != torch.bfloat16
        or weight.dtype != hidden.dtype
        or hidden.shape[0] != rows
        or weight.shape != (v, d)
        or any(not x.is_contiguous() or x.device != scores.device for x in (scores, hidden, weight))
    ):
        raise ValueError("Unsupported projection layout")
    parts = triton.cdiv(v, 1024)
    tmp = scores.new_empty((rows, parts, 5))
    result = scores.new_empty((rows, 5))
    a, b = _risk_ops()
    a[(rows, parts)](scores, tmp, v, 1024, num_warps=4)
    b[(rows,)](
        tmp,
        hidden,
        weight,
        result,
        parts,
        triton.next_power_of_2(parts),
        v,
        d,
        triton.next_power_of_2(d),
        0.125,
        num_warps=4,
    )
    return result
