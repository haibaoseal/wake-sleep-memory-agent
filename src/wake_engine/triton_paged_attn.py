"""Fused OpenAI Triton kernels for block-addressed KV cache write, decode, and prefill.

Eliminates per-layer dense KV materialization (``index_select``) and ``repeat_kv``
copies during Qwen2 paged inference by indexing physical KV pages directly through
the sequence block table with FP32 online softmax:

- ``store_kv_to_pages``: single-launch fused K+V scatter into ``(P, H_kv, page_size, D)``.
- ``paged_attention_decode``: GQA-grouped Tensor Core FlashDecoding (loads each KV page
  once across all query heads in the KV group, with Split-KV parallelization for long
  contexts / small batches) plus a per-head fallback for MHA or sub-16 test page sizes.
- ``paged_attention_prefill``: FlashAttention-style tiled causal attention reading
  directly from paged KV blocks with arbitrary prior prefix lengths.
"""

from __future__ import annotations

import ctypes
import os
import sys
from typing import Any

_TRITON_STATE: dict[str, Any] = {"checked": False, "available": False, "error": None}
_REGISTERED_ATTN_NAME = "wake_sleep_triton_paged"


def _preload_windows_msvc_runtime() -> None:
    """Prefer System32 VC++ runtime over stale Conda DLLs before loading libtriton."""
    if sys.platform != "win32":
        return
    sys32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
    for dll in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll"):
        path = os.path.join(sys32, dll)
        if os.path.isfile(path):
            try:
                ctypes.WinDLL(path)
            except OSError:
                pass


def triton_available() -> bool:
    """Return True when OpenAI Triton and CUDA are both importable and usable."""
    if _TRITON_STATE["checked"]:
        return bool(_TRITON_STATE["available"])
    _TRITON_STATE["checked"] = True
    try:
        _preload_windows_msvc_runtime()
        import torch
        import triton  # noqa: F401

        _TRITON_STATE["available"] = bool(torch.cuda.is_available())
    except Exception as exc:
        _TRITON_STATE["available"] = False
        _TRITON_STATE["error"] = str(exc)
    return bool(_TRITON_STATE["available"])


def _load_kernels() -> dict[str, Any]:
    """Lazily import and define Triton JIT kernels on first CUDA use."""
    cached = _TRITON_STATE.get("kernels")
    if cached is not None:
        return dict(cached)

    _preload_windows_msvc_runtime()
    import triton
    import triton.language as tl

    @triton.jit
    def _store_kv_to_pages_kernel(  # type: ignore[no-untyped-def]
        k_ptr,
        v_ptr,
        k_cache_ptr,
        v_cache_ptr,
        slot_mapping_ptr,
        q_len,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vt,
        stride_vd,
        stride_kcp,
        stride_kch,
        stride_kct,
        stride_kcd,
        stride_vcp,
        stride_vch,
        stride_vct,
        stride_vcd,
        PAGE_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bt = tl.program_id(0)
        h = tl.program_id(1)
        b = pid_bt // q_len
        t = pid_bt % q_len

        slot = tl.load(slot_mapping_ptr + pid_bt)
        if slot < 0:
            return

        page_id = slot // PAGE_SIZE
        page_off = slot % PAGE_SIZE
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < HEAD_DIM

        k_in = k_ptr + b * stride_kb + h * stride_kh + t * stride_kt + offs_d * stride_kd
        v_in = v_ptr + b * stride_vb + h * stride_vh + t * stride_vt + offs_d * stride_vd
        k_vec = tl.load(k_in, mask=mask_d, other=0.0)
        v_vec = tl.load(v_in, mask=mask_d, other=0.0)

        k_out = k_cache_ptr + page_id * stride_kcp + h * stride_kch + page_off * stride_kct + offs_d * stride_kcd
        v_out = v_cache_ptr + page_id * stride_vcp + h * stride_vch + page_off * stride_vct + offs_d * stride_vcd
        tl.store(k_out, k_vec, mask=mask_d)
        tl.store(v_out, v_vec, mask=mask_d)

    @triton.jit
    def _gqa_paged_decode_stage1_kernel(  # type: ignore[no-untyped-def]
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        block_tables_ptr,
        seq_lens_ptr,
        out_ptr,
        mid_out_ptr,
        mid_m_ptr,
        mid_l_ptr,
        scale,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kcp,
        stride_kch,
        stride_kct,
        stride_kcd,
        stride_vcp,
        stride_vch,
        stride_vct,
        stride_vcd,
        stride_bt_b,
        stride_bt_p,
        stride_ob,
        stride_oh,
        stride_od,
        stride_mb,
        stride_mh,
        stride_ms,
        stride_md,
        stride_ml_b,
        stride_ml_h,
        stride_ml_s,
        GQA_GROUP: tl.constexpr,
        BLOCK_G: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        BLOCK_P: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        DOT_PRECISION: tl.constexpr,
    ):
        b = tl.program_id(0)
        h_kv = tl.program_id(1)
        split_id = tl.program_id(2)

        seq_len = tl.load(seq_lens_ptr + b)
        num_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
        pages_per_split = (num_pages + NUM_SPLITS - 1) // NUM_SPLITS
        p_start = split_id * pages_per_split
        p_end = tl.minimum(p_start + pages_per_split, num_pages)

        offs_g = tl.arange(0, BLOCK_G)
        offs_d = tl.arange(0, BLOCK_D)
        mask_g = offs_g < GQA_GROUP
        mask_d = offs_d < HEAD_DIM
        h_q = h_kv * GQA_GROUP + offs_g

        if p_start >= p_end:
            if NUM_SPLITS > 1:
                ml_offs = b * stride_ml_b + h_q * stride_ml_h + split_id * stride_ml_s
                tl.store(mid_m_ptr + ml_offs, -float("inf"), mask=mask_g)
                tl.store(mid_l_ptr + ml_offs, 0.0, mask=mask_g)
            return

        q = tl.load(
            q_ptr + b * stride_qb + h_q[:, None] * stride_qh + offs_d[None, :] * stride_qd,
            mask=mask_g[:, None] & mask_d[None, :],
            other=0.0,
        )

        offs_p = tl.arange(0, BLOCK_P)
        m_i = tl.full([BLOCK_G], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
        acc = tl.zeros([BLOCK_G, BLOCK_D], dtype=tl.float32)

        for p in range(p_start, p_end):
            page_id = tl.load(block_tables_ptr + b * stride_bt_b + p * stride_bt_p)
            tok_pos = p * PAGE_SIZE + offs_p
            mask_p = (offs_p < PAGE_SIZE) & (tok_pos < seq_len)

            k_offs = (
                page_id * stride_kcp
                + h_kv * stride_kch
                + offs_p[:, None] * stride_kct
                + offs_d[None, :] * stride_kcd
            )
            k = tl.load(k_cache_ptr + k_offs, mask=mask_p[:, None] & mask_d[None, :], other=0.0)

            qk = tl.dot(q, tl.trans(k), input_precision=DOT_PRECISION) * scale
            qk = tl.where(mask_p[None, :], qk, -float("inf"))

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            probs = tl.where(mask_p[None, :], tl.exp(qk - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(probs, axis=1)

            v_offs = (
                page_id * stride_vcp
                + h_kv * stride_vch
                + offs_p[:, None] * stride_vct
                + offs_d[None, :] * stride_vcd
            )
            v = tl.load(v_cache_ptr + v_offs, mask=mask_p[:, None] & mask_d[None, :], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(probs.to(v.dtype), v, input_precision=DOT_PRECISION)
            m_i = m_new

        if NUM_SPLITS == 1:
            out = acc / l_i[:, None]
            tl.store(
                out_ptr + b * stride_ob + h_q[:, None] * stride_oh + offs_d[None, :] * stride_od,
                out.to(out_ptr.dtype.element_ty),
                mask=mask_g[:, None] & mask_d[None, :],
            )
        else:
            m_out_offs = (
                b * stride_mb
                + h_q[:, None] * stride_mh
                + split_id * stride_ms
                + offs_d[None, :] * stride_md
            )
            tl.store(mid_out_ptr + m_out_offs, acc, mask=mask_g[:, None] & mask_d[None, :])
            ml_offs = b * stride_ml_b + h_q * stride_ml_h + split_id * stride_ml_s
            tl.store(mid_m_ptr + ml_offs, m_i, mask=mask_g)
            tl.store(mid_l_ptr + ml_offs, l_i, mask=mask_g)

    @triton.jit
    def _paged_decode_stage1_kernel(  # type: ignore[no-untyped-def]
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        block_tables_ptr,
        seq_lens_ptr,
        out_ptr,
        mid_out_ptr,
        mid_m_ptr,
        mid_l_ptr,
        scale,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kcp,
        stride_kch,
        stride_kct,
        stride_kcd,
        stride_vcp,
        stride_vch,
        stride_vct,
        stride_vcd,
        stride_bt_b,
        stride_bt_p,
        stride_ob,
        stride_oh,
        stride_od,
        stride_mb,
        stride_mh,
        stride_ms,
        stride_md,
        stride_ml_b,
        stride_ml_h,
        stride_ml_s,
        GQA_GROUP: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        BLOCK_P: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        b = tl.program_id(0)
        h_q = tl.program_id(1)
        split_id = tl.program_id(2)
        h_kv = h_q // GQA_GROUP

        seq_len = tl.load(seq_lens_ptr + b)
        num_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
        pages_per_split = (num_pages + NUM_SPLITS - 1) // NUM_SPLITS
        p_start = split_id * pages_per_split
        p_end = tl.minimum(p_start + pages_per_split, num_pages)

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < HEAD_DIM

        if p_start >= p_end:
            if NUM_SPLITS > 1:
                ml_off = b * stride_ml_b + h_q * stride_ml_h + split_id * stride_ml_s
                tl.store(mid_m_ptr + ml_off, -float("inf"))
                tl.store(mid_l_ptr + ml_off, 0.0)
            return

        q = tl.load(q_ptr + b * stride_qb + h_q * stride_qh + offs_d * stride_qd, mask=mask_d, other=0.0).to(
            tl.float32
        )
        q = q * scale

        offs_p = tl.arange(0, BLOCK_P)
        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        for p in range(p_start, p_end):
            page_id = tl.load(block_tables_ptr + b * stride_bt_b + p * stride_bt_p)
            tok_pos = p * PAGE_SIZE + offs_p
            mask_p = (offs_p < PAGE_SIZE) & (tok_pos < seq_len)

            k_offs = (
                page_id * stride_kcp
                + h_kv * stride_kch
                + offs_p[:, None] * stride_kct
                + offs_d[None, :] * stride_kcd
            )
            k = tl.load(k_cache_ptr + k_offs, mask=mask_p[:, None] & mask_d[None, :], other=0.0).to(tl.float32)

            qk = tl.sum(k * q[None, :], axis=1)
            qk = tl.where(mask_p, qk, -float("inf"))

            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            probs = tl.where(mask_p, tl.exp(qk - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(probs, axis=0)

            v_offs = (
                page_id * stride_vcp
                + h_kv * stride_vch
                + offs_p[:, None] * stride_vct
                + offs_d[None, :] * stride_vcd
            )
            v = tl.load(v_cache_ptr + v_offs, mask=mask_p[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
            acc = acc * alpha + tl.sum(probs[:, None] * v, axis=0)
            m_i = m_new

        if NUM_SPLITS == 1:
            out = acc / l_i
            tl.store(
                out_ptr + b * stride_ob + h_q * stride_oh + offs_d * stride_od,
                out.to(out_ptr.dtype.element_ty),
                mask=mask_d,
            )
        else:
            m_out_offs = b * stride_mb + h_q * stride_mh + split_id * stride_ms + offs_d * stride_md
            tl.store(mid_out_ptr + m_out_offs, acc, mask=mask_d)
            ml_off = b * stride_ml_b + h_q * stride_ml_h + split_id * stride_ml_s
            tl.store(mid_m_ptr + ml_off, m_i)
            tl.store(mid_l_ptr + ml_off, l_i)

    @triton.jit
    def _paged_decode_reduce_kernel(  # type: ignore[no-untyped-def]
        mid_out_ptr,
        mid_m_ptr,
        mid_l_ptr,
        out_ptr,
        stride_mb,
        stride_mh,
        stride_ms,
        stride_md,
        stride_ml_b,
        stride_ml_h,
        stride_ml_s,
        stride_ob,
        stride_oh,
        stride_od,
        NUM_SPLITS: tl.constexpr,
        BLOCK_S: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0)
        h_q = tl.program_id(1)
        offs_s = tl.arange(0, BLOCK_S)
        offs_d = tl.arange(0, BLOCK_D)
        mask_s = offs_s < NUM_SPLITS
        mask_d = offs_d < HEAD_DIM

        ml_offs = b * stride_ml_b + h_q * stride_ml_h + offs_s * stride_ml_s
        m_s = tl.load(mid_m_ptr + ml_offs, mask=mask_s, other=-float("inf"))
        l_s = tl.load(mid_l_ptr + ml_offs, mask=mask_s, other=0.0)

        m_global = tl.max(m_s, axis=0)
        valid_s = mask_s & (l_s > 0.0)
        w = tl.where(valid_s, tl.exp(m_s - m_global), 0.0)
        l_global = tl.sum(l_s * w, axis=0)

        m_out_offs = (
            b * stride_mb
            + h_q * stride_mh
            + offs_s[:, None] * stride_ms
            + offs_d[None, :] * stride_md
        )
        mid_acc = tl.load(mid_out_ptr + m_out_offs, mask=valid_s[:, None] & mask_d[None, :], other=0.0)
        acc = tl.sum(mid_acc * w[:, None], axis=0)
        out = acc / l_global
        tl.store(
            out_ptr + b * stride_ob + h_q * stride_oh + offs_d * stride_od,
            out.to(out_ptr.dtype.element_ty),
            mask=mask_d,
        )

    @triton.jit
    def _paged_prefill_kernel(  # type: ignore[no-untyped-def]
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        block_tables_ptr,
        prior_lens_ptr,
        chunk_lens_ptr,
        out_ptr,
        scale,
        q_len,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_qd,
        stride_kcp,
        stride_kch,
        stride_kct,
        stride_kcd,
        stride_vcp,
        stride_vch,
        stride_vct,
        stride_vcd,
        stride_bt_b,
        stride_bt_p,
        stride_ob,
        stride_ot,
        stride_oh,
        stride_od,
        NUM_Q_HEADS: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_P: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        DOT_PRECISION: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // NUM_Q_HEADS
        h_q = pid_bh % NUM_Q_HEADS
        h_kv = h_q // GQA_GROUP

        prior = tl.load(prior_lens_ptr + b)
        chunk_len = tl.load(chunk_lens_ptr + b)
        total_len = prior + chunk_len
        pad_left = q_len - chunk_len

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < q_len
        mask_d = offs_d < HEAD_DIM
        valid_q = (offs_m >= pad_left) & mask_m

        out_offs = b * stride_ob + offs_m[:, None] * stride_ot + h_q * stride_oh + offs_d[None, :] * stride_od
        if pid_m * BLOCK_M + BLOCK_M <= pad_left:
            zeros = tl.zeros([BLOCK_M, BLOCK_D], dtype=out_ptr.dtype.element_ty)
            tl.store(out_ptr + out_offs, zeros, mask=mask_m[:, None] & mask_d[None, :])
            return

        q_abs = prior + (offs_m - pad_left)
        q_abs_safe = tl.maximum(q_abs, 0)

        max_q_idx = tl.minimum(pid_m * BLOCK_M + BLOCK_M - 1, q_len - 1)
        max_q_abs = prior + (max_q_idx - pad_left)
        max_pages = (max_q_abs // PAGE_SIZE) + 1

        q_offs = b * stride_qb + h_q * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd
        q = tl.load(q_ptr + q_offs, mask=valid_q[:, None] & mask_d[None, :], other=0.0)

        offs_p = tl.arange(0, BLOCK_P)
        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

        for p in range(0, max_pages):
            page_id = tl.load(block_tables_ptr + b * stride_bt_b + p * stride_bt_p)
            kv_abs = p * PAGE_SIZE + offs_p
            mask_p = (offs_p < PAGE_SIZE) & (kv_abs < total_len)

            k_offs = (
                page_id * stride_kcp
                + h_kv * stride_kch
                + offs_p[:, None] * stride_kct
                + offs_d[None, :] * stride_kcd
            )
            k = tl.load(k_cache_ptr + k_offs, mask=mask_p[:, None] & mask_d[None, :], other=0.0)

            qk = tl.dot(q, tl.trans(k), input_precision=DOT_PRECISION) * scale
            mask_qk = mask_p[None, :] & (kv_abs[None, :] <= q_abs_safe[:, None])
            qk = tl.where(mask_qk, qk, -float("inf"))

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            probs = tl.where(mask_qk, tl.exp(qk - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(probs, axis=1)

            v_offs = (
                page_id * stride_vcp
                + h_kv * stride_vch
                + offs_p[:, None] * stride_vct
                + offs_d[None, :] * stride_vcd
            )
            v = tl.load(v_cache_ptr + v_offs, mask=mask_p[:, None] & mask_d[None, :], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(probs.to(v.dtype), v, input_precision=DOT_PRECISION)
            m_i = m_new

        out = tl.where(valid_q[:, None], acc / l_i[:, None], 0.0)
        tl.store(out_ptr + out_offs, out.to(out_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_d[None, :])

    kernels = {
        "store_kv": _store_kv_to_pages_kernel,
        "gqa_decode_stage1": _gqa_paged_decode_stage1_kernel,
        "decode_stage1": _paged_decode_stage1_kernel,
        "decode_reduce": _paged_decode_reduce_kernel,
        "prefill": _paged_prefill_kernel,
    }
    _TRITON_STATE["kernels"] = kernels
    return kernels


def store_kv_to_pages(
    key: Any,
    value: Any,
    k_cache: Any,
    v_cache: Any,
    slot_mapping: Any,
    page_size: int,
) -> None:
    """Scatter-write K/V tensors ``(B, H_kv, Q_LEN, D)`` into paged cache ``(P, H_kv, page_size, D)``."""
    import triton

    kernels = _load_kernels()
    batch, num_kv_heads, q_len, head_dim = key.shape
    if batch == 0 or q_len == 0:
        return
    block_d = triton.next_power_of_2(head_dim)
    grid = (batch * q_len, num_kv_heads)
    kernels["store_kv"][grid](
        key,
        value,
        k_cache,
        v_cache,
        slot_mapping,
        q_len,
        key.stride(0),
        key.stride(1),
        key.stride(2),
        key.stride(3),
        value.stride(0),
        value.stride(1),
        value.stride(2),
        value.stride(3),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        PAGE_SIZE=page_size,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        num_warps=4,
    )


def _choose_num_splits(batch: int, num_kv_heads: int, max_pages: int, use_gqa: bool) -> int:
    """Pick Split-KV factor balancing SM occupancy against CUDA launch overhead."""
    if max_pages < 32:
        return 1
    blocks = batch * num_kv_heads if use_gqa else batch * num_kv_heads * 4
    if blocks <= 16 and max_pages >= 64:
        return 4
    if blocks <= 16 and max_pages >= 32:
        return 2
    if blocks <= 32 and max_pages >= 64:
        return 2
    return 1


def paged_attention_decode(
    query: Any,
    k_cache: Any,
    v_cache: Any,
    block_tables: Any,
    seq_lens: Any,
    scale: float,
    page_size: int,
    num_splits: int | None = None,
    use_gqa_grouped: bool | None = None,
) -> Any:
    """Fused Triton PagedAttention decode kernel with GQA Tensor-Core grouping & Split-KV.

    Parameters
    ----------
    query : Tensor of shape ``(B, H_q, 1, D)``
    k_cache, v_cache : Tensors of shape ``(num_pages, H_kv, page_size, D)``
    block_tables : int32 Tensor of shape ``(B, max_pages)``
    seq_lens : int32 Tensor of shape ``(B,)``
    scale : Attention scaling factor ``1 / sqrt(D)``

    Returns
    -------
    Tensor of shape ``(B, 1, H_q, D)`` matching Transformers 4.49 attention interface.
    """
    import torch
    import triton

    kernels = _load_kernels()
    batch, num_q_heads, q_len, head_dim = query.shape
    if q_len != 1:
        raise ValueError(f"paged_attention_decode expects q_len=1, got {q_len}")
    num_kv_heads = k_cache.shape[1]
    gqa_group = num_q_heads // num_kv_heads
    max_pages = block_tables.shape[1]

    can_gqa = gqa_group > 1 and page_size >= 16 and head_dim >= 16
    use_gqa = can_gqa if use_gqa_grouped is None else (use_gqa_grouped and can_gqa)
    splits = _choose_num_splits(batch, num_kv_heads, max_pages, use_gqa) if num_splits is None else num_splits
    splits = max(1, min(splits, max_pages))

    q_squeezed = query[:, :, 0, :]
    out = torch.empty((batch, 1, num_q_heads, head_dim), device=query.device, dtype=query.dtype)
    out_view = out[:, 0, :, :]

    block_p = max(16, triton.next_power_of_2(page_size)) if use_gqa else triton.next_power_of_2(page_size)
    block_d = triton.next_power_of_2(head_dim)
    dot_precision = "ieee" if query.dtype == torch.float32 else "tf32"

    if splits == 1:
        mid_out = out_view
        mid_m = seq_lens
        mid_l = seq_lens
        sm_b = sm_h = sm_s = sm_d = 0
        sml_b = sml_h = sml_s = 0
    else:
        mid_out = torch.empty((batch, num_q_heads, splits, head_dim), device=query.device, dtype=torch.float32)
        mid_m = torch.empty((batch, num_q_heads, splits), device=query.device, dtype=torch.float32)
        mid_l = torch.empty((batch, num_q_heads, splits), device=query.device, dtype=torch.float32)
        sm_b, sm_h, sm_s, sm_d = mid_out.stride(0), mid_out.stride(1), mid_out.stride(2), mid_out.stride(3)
        sml_b, sml_h, sml_s = mid_m.stride(0), mid_m.stride(1), mid_m.stride(2)

    if use_gqa:
        block_g = max(16, triton.next_power_of_2(gqa_group))
        kernels["gqa_decode_stage1"][(batch, num_kv_heads, splits)](
            q_squeezed,
            k_cache,
            v_cache,
            block_tables,
            seq_lens,
            out_view,
            mid_out,
            mid_m,
            mid_l,
            scale,
            q_squeezed.stride(0),
            q_squeezed.stride(1),
            q_squeezed.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            k_cache.stride(3),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            v_cache.stride(3),
            block_tables.stride(0),
            block_tables.stride(1),
            out_view.stride(0),
            out_view.stride(1),
            out_view.stride(2),
            sm_b,
            sm_h,
            sm_s,
            sm_d,
            sml_b,
            sml_h,
            sml_s,
            GQA_GROUP=gqa_group,
            BLOCK_G=block_g,
            PAGE_SIZE=page_size,
            BLOCK_P=block_p,
            HEAD_DIM=head_dim,
            BLOCK_D=block_d,
            NUM_SPLITS=splits,
            DOT_PRECISION=dot_precision,
            num_warps=4,
            num_stages=2,
        )
    else:
        kernels["decode_stage1"][(batch, num_q_heads, splits)](
            q_squeezed,
            k_cache,
            v_cache,
            block_tables,
            seq_lens,
            out_view,
            mid_out,
            mid_m,
            mid_l,
            scale,
            q_squeezed.stride(0),
            q_squeezed.stride(1),
            q_squeezed.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            k_cache.stride(3),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            v_cache.stride(3),
            block_tables.stride(0),
            block_tables.stride(1),
            out_view.stride(0),
            out_view.stride(1),
            out_view.stride(2),
            sm_b,
            sm_h,
            sm_s,
            sm_d,
            sml_b,
            sml_h,
            sml_s,
            GQA_GROUP=gqa_group,
            PAGE_SIZE=page_size,
            BLOCK_P=block_p,
            HEAD_DIM=head_dim,
            BLOCK_D=block_d,
            NUM_SPLITS=splits,
            num_warps=4,
        )

    if splits > 1:
        block_s = triton.next_power_of_2(splits)
        kernels["decode_reduce"][(batch, num_q_heads)](
            mid_out,
            mid_m,
            mid_l,
            out_view,
            sm_b,
            sm_h,
            sm_s,
            sm_d,
            sml_b,
            sml_h,
            sml_s,
            out_view.stride(0),
            out_view.stride(1),
            out_view.stride(2),
            NUM_SPLITS=splits,
            BLOCK_S=block_s,
            HEAD_DIM=head_dim,
            BLOCK_D=block_d,
            num_warps=4,
        )
    return out


def paged_attention_prefill(
    query: Any,
    k_cache: Any,
    v_cache: Any,
    block_tables: Any,
    prior_lens: Any,
    chunk_lens: Any,
    scale: float,
    page_size: int,
) -> Any:
    """Fused Triton tiled causal attention reading directly from paged KV blocks.

    Supports arbitrary prior KV lengths (prefix cache hits or prior prefill chunks)
    and ragged left-padded chunks with zero dense KV materialization.

    Parameters
    ----------
    query : Tensor of shape ``(B, H_q, Q_LEN, D)``
    k_cache, v_cache : Tensors of shape ``(num_pages, H_kv, page_size, D)``
    block_tables : int32 Tensor of shape ``(B, max_pages)``
    prior_lens, chunk_lens : int32 Tensors of shape ``(B,)``
    scale : Attention scaling factor ``1 / sqrt(D)``

    Returns
    -------
    Tensor of shape ``(B, Q_LEN, H_q, D)`` matching Transformers 4.49 attention interface.
    """
    import torch
    import triton

    kernels = _load_kernels()
    batch, num_q_heads, q_len, head_dim = query.shape
    num_kv_heads = k_cache.shape[1]
    gqa_group = num_q_heads // num_kv_heads

    out = torch.empty((batch, q_len, num_q_heads, head_dim), device=query.device, dtype=query.dtype)
    block_m = 32 if q_len >= 32 else 16
    block_p = max(16, triton.next_power_of_2(page_size))
    block_d = triton.next_power_of_2(head_dim)
    grid = (triton.cdiv(q_len, block_m), batch * num_q_heads)

    kernels["prefill"][grid](
        query,
        k_cache,
        v_cache,
        block_tables,
        prior_lens,
        chunk_lens,
        out,
        scale,
        q_len,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        query.stride(3),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        block_tables.stride(0),
        block_tables.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        NUM_Q_HEADS=num_q_heads,
        GQA_GROUP=gqa_group,
        PAGE_SIZE=page_size,
        BLOCK_M=block_m,
        BLOCK_P=block_p,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        DOT_PRECISION="ieee" if query.dtype == torch.float32 else "tf32",
        num_warps=4,
        num_stages=2,
    )
    return out


def register_triton_paged_attention() -> str:
    """Register the custom paged attention implementation with Transformers 4.49."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if _REGISTERED_ATTN_NAME in ALL_ATTENTION_FUNCTIONS:
        return _REGISTERED_ATTN_NAME

    def _wake_sleep_triton_paged_forward(
        module: Any,
        query: Any,
        key: Any,
        value: Any,
        attention_mask: Any,
        dropout: float = 0.0,
        scaling: float | None = None,
        sliding_window: int | None = None,
        **kwargs: Any,
    ) -> tuple[Any, None]:
        paged_step = kwargs.get("paged_step")
        if (
            paged_step is None
            or not getattr(paged_step, "use_triton", False)
            or not getattr(paged_step, "past", 0)
            or sliding_window is not None
        ):
            out_sdpa, _ = sdpa_attention_forward(
                module,
                query,
                key,
                value,
                attention_mask,
                dropout=dropout,
                scaling=scaling,
                sliding_window=sliding_window,
                **kwargs,
            )
            return out_sdpa, None

        scale = float(scaling if scaling is not None else module.scaling)
        layer_idx = int(module.layer_idx)
        k_cache = paged_step.pool.storage[layer_idx, 0]
        v_cache = paged_step.pool.storage[layer_idx, 1]
        page_size = paged_step.pool.page_size

        if query.shape[2] == 1 and paged_step.is_decode:
            out = paged_attention_decode(
                query=query,
                k_cache=k_cache,
                v_cache=v_cache,
                block_tables=paged_step.block_tables,
                seq_lens=paged_step.seq_lens,
                scale=scale,
                page_size=page_size,
            )
            paged_step.triton_decode_calls += 1
            return out, None

        out = paged_attention_prefill(
            query=query,
            k_cache=k_cache,
            v_cache=v_cache,
            block_tables=paged_step.block_tables,
            prior_lens=paged_step.prior_lens,
            chunk_lens=paged_step.chunk_lens,
            scale=scale,
            page_size=page_size,
        )
        paged_step.triton_prefill_calls += 1
        return out, None

    ALL_ATTENTION_FUNCTIONS[_REGISTERED_ATTN_NAME] = _wake_sleep_triton_paged_forward
    return _REGISTERED_ATTN_NAME
