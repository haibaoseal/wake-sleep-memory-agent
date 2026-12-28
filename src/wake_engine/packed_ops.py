"""GPU primitives for the opt-in Qwen2 packed inference path.

Triton is imported only by the GPU worker. Every physical write is indexed by
a slot owned by that sequence, including on padded graph replays.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any


@lru_cache(maxsize=1)
def kernels() -> dict[str, Any]:
    import triton
    import triton.language as tl

    @triton.jit
    def _rms(  # type: ignore[no-untyped-def]
        x, skip, w, residual, y, eps: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, ADD: tl.constexpr
    ):
        row = tl.program_id(0)
        i = tl.arange(0, BLOCK)
        offsets = row * D + i
        v = tl.load(x + offsets, mask=i < D, other=0.0)
        if ADD:
            v = (v + tl.load(skip + offsets, mask=i < D, other=0.0)).to(x.dtype.element_ty)
            tl.store(residual + offsets, v, mask=i < D)
        f = v.to(tl.float32)
        inv = tl.rsqrt(tl.sum(f * f, axis=0) / D + eps)
        norm = (f * inv).to(x.dtype.element_ty)
        tl.store(y + offsets, norm * tl.load(w + i, mask=i < D, other=0.0), mask=i < D)

    @triton.jit
    def _gate(x, out, WIDTH: tl.constexpr, BLOCK: tl.constexpr):  # type: ignore[no-untyped-def]
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        src = idx + (idx // WIDTH) * WIDTH
        f = tl.load(x + src).to(tl.float32)
        act = (f * tl.sigmoid(f)).to(x.dtype.element_ty)
        tl.store(out + idx, act * tl.load(x + src + WIDTH))

    @triton.jit
    def _rope_write(  # type: ignore[no-untyped-def]
        x,
        cos,
        sin,
        positions,
        slots,
        q,
        k,
        v,
        Q: tl.constexpr,
        KV: tl.constexpr,
        D: tl.constexpr,
        PAGE: tl.constexpr,
    ):
        row = tl.program_id(0)
        h = tl.program_id(1)
        off = tl.arange(0, D // 2)
        src = (row * (Q + 2 * KV) + h) * D + off
        a = tl.load(x + src)
        b = tl.load(x + src + D // 2)
        p = tl.load(positions + row)
        c = tl.load(cos + p * D + off)
        s = tl.load(sin + p * D + off)
        lo = (a * c).to(x.dtype.element_ty) - (b * s).to(x.dtype.element_ty)
        hi = (b * c).to(x.dtype.element_ty) + (a * s).to(x.dtype.element_ty)
        if h < Q:
            dst = (row * Q + h) * D + off
            tl.store(q + dst, lo)
            tl.store(q + dst + D // 2, hi)
        else:
            slot = tl.load(slots + row)
            if slot >= 0:
                dst = ((slot // PAGE * KV + h - Q) * PAGE + slot % PAGE) * D + off
                tl.store(k + dst, lo)
                tl.store(k + dst + D // 2, hi)
                tl.store(v + dst, tl.load(x + src + KV * D))
                tl.store(v + dst + D // 2, tl.load(x + src + KV * D + D // 2))

    @triton.jit
    def _attend(  # type: ignore[no-untyped-def]
        q,
        keys,
        values,
        tables,
        tiles,
        out,
        SCALE: tl.constexpr,
        Q: tl.constexpr,
        KV: tl.constexpr,
        D: tl.constexpr,
        PAGE: tl.constexpr,
        STRIDE: tl.constexpr,
        M: tl.constexpr,
        N: tl.constexpr,
    ):
        # Tile metadata is (owner, first packed token, absolute start, valid queries).
        tile = tl.program_id(0) * 4
        row = tl.load(tiles + tile)
        if row < 0:
            return
        start = tl.load(tiles + tile + 1)
        pos = tl.load(tiles + tile + 2)
        valid = tl.load(tiles + tile + 3)
        head = tl.program_id(1)
        kv_head = head // (Q // KV)
        m = tl.arange(0, M)
        d = tl.arange(0, D)
        qi = ((start + m[:, None]) * Q + head) * D + d[None, :]
        query = tl.load(q + qi, mask=m[:, None] < valid, other=0.0)
        mx = tl.full((M,), -float("inf"), tl.float32)
        acc = tl.zeros((M, D), tl.float32)
        denom = tl.zeros((M,), tl.float32)
        end = pos + valid
        for block in range(0, tl.cdiv(end, N)):
            n = block * N + tl.arange(0, N)
            logical = n // PAGE
            phys = tl.load(tables + row * STRIDE + logical, mask=n < end, other=0)
            idx = ((phys * KV + kv_head) * PAGE + n % PAGE)[:, None] * D + d[None, :]
            k = tl.load(keys + idx, mask=n[:, None] < end, other=0.0)
            v = tl.load(values + idx, mask=n[:, None] < end, other=0.0)
            logits = tl.dot(query, tl.trans(k)) * SCALE
            logits = tl.where(n[None, :] <= pos + m[:, None], logits, -float("inf"))
            new = tl.maximum(mx, tl.max(logits, axis=1))
            alpha = tl.exp(mx - new)
            probs = tl.exp(logits - new[:, None])
            acc = alpha[:, None] * acc + tl.dot(probs.to(v.dtype), v)
            denom = alpha * denom + tl.sum(probs, axis=1)
            mx = new
        tl.store(out + qi, acc / denom[:, None], mask=m[:, None] < valid)

    @triton.jit
    def _local(logits, parts, VOCAB: tl.constexpr, BLOCK: tl.constexpr):  # type: ignore[no-untyped-def]
        row = tl.program_id(0)
        col = tl.program_id(1)
        i = col * BLOCK + tl.arange(0, BLOCK)
        vals = tl.load(logits + row * VOCAB + i, mask=i < VOCAB, other=-float("inf")).to(tl.float32)
        top = tl.max(vals, axis=0)
        arg = tl.min(tl.where(vals == top, i, VOCAB), axis=0)
        mass = tl.sum(tl.where(vals == -float("inf"), 0.0, tl.exp(vals - top)), axis=0)
        offset = (row * tl.cdiv(VOCAB, BLOCK) + col) * 3
        tl.store(parts + offset, top)
        tl.store(parts + offset + 1, arg)
        tl.store(parts + offset + 2, mass)

    @triton.jit
    def _final(parts, output, P: tl.constexpr, WIDTH: tl.constexpr, VOCAB: tl.constexpr):  # type: ignore[no-untyped-def]
        row = tl.program_id(0)
        i = tl.arange(0, WIDTH)
        offset = (row * P + i) * 3
        val = tl.load(parts + offset, mask=i < P, other=-float("inf"))
        idx = tl.load(parts + offset + 1, mask=i < P, other=VOCAB)
        mass = tl.load(parts + offset + 2, mask=i < P, other=0.0)
        top = tl.max(val, axis=0)
        token = tl.min(tl.where(val == top, idx, VOCAB), axis=0)
        tl.store(output + row * 2, token)
        tl.store(output + row * 2 + 1, -tl.log(tl.sum(tl.exp(val - top) * mass, axis=0)))

    return {
        "rms": _rms,
        "gate": _gate,
        "rope": _rope_write,
        "attend": _attend,
        "local": _local,
        "final": _final,
    }


def greedy(scores: Any) -> Any:
    """Global argmax with first-index ties and the winning FP32 log probability."""
    import torch
    import triton

    n, vocab = scores.shape
    if not scores.is_contiguous() or vocab > 2**24 or vocab < 1:
        raise ValueError("Greedy sampling needs contiguous rows and exactly representable token IDs")
    count = triton.cdiv(vocab, 1024)
    parts = torch.empty((n, count, 3), device=scores.device, dtype=torch.float32)
    out = parts.new_empty((n, 2))
    kernels()["local"][(n, count)](scores, parts, vocab, 1024, num_warps=4)
    kernels()["final"][(n,)](parts, out, count, triton.next_power_of_2(count), vocab, num_warps=2)
    return out
