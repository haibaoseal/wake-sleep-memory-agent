"""Bounded, pool-local CUDA graphs for a single serialized Qwen2 worker.

Only the tensor forward is captured. Every replay uses the current token ids,
RoPE positions, lengths and physical pages. No response memoization.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.wake_engine.paged_kv import PagedStep


def graph_key(batch: int, width: int, pages: int) -> tuple[int, int, int] | None:
    # Do not cross a split-KV threshold. Actual page loop bounds come from
    # device-side lengths, including the partially filled last page.
    if not (1 <= batch <= 8 and 1 <= width <= 64 and 1 <= pages <= 128):
        return None
    return batch, width, 31 if pages < 32 else 63 if pages < 64 else 128


@dataclass
class _Capture:
    graph: Any
    packet: Any
    mask: Any
    logits: Any
    decode_calls: int
    prefill_calls: int


class PagedGraphs:
    """One cache per retained allocation. Never share graphs across replicas."""

    def __init__(self) -> None:
        self.entries: dict[tuple[int, int, int], _Capture] = {}
        self.owner: tuple[Any, Any] | None = None

    def clear(self) -> None:
        self.entries.clear()
        self.owner = None

    def run(self, model: Any, view: PagedStep, forward: Callable[..., Any]) -> tuple[Any, bool] | None:
        if (
            not view.use_triton
            or view.packet is None
            or view.past == 0
            or model.training
            or (view.input_ids.shape[1] == 1 and not view.is_decode)
            or model.config.model_type != "qwen2"
            or getattr(model, "is_quantized", False)
            or getattr(model.config, "rope_scaling", None)
            or getattr(model.config, "use_sliding_window", False)
            or str(model.dtype) not in ("torch.float16", "torch.bfloat16")
        ):
            return None
        key = graph_key(view.batch, view.input_ids.shape[1], view.block_tables.shape[1])
        if key is None:
            return None
        if self.owner is None or self.owner[0] is not model or self.owner[1] is not view.pool.storage:
            self.clear()
            self.owner = (model, view.pool.storage)
        entry = self.entries.get(key)
        captured = entry is None
        if entry is None:
            # Reserve half the slots for single-token decode. Uncommon shapes
            # keep using eager forward, without unbounded graph pool growth.
            if len(self.entries) >= 32 or (key[1] != 1 and sum(k[1] != 1 for k in self.entries) >= 16):
                return None
            entry = self._capture(model, view, forward)
            self.entries[key] = entry
        else:
            entry.packet.copy_(view.packet)
        entry.graph.replay()
        view.triton_decode_calls += entry.decode_calls
        view.triton_prefill_calls += entry.prefill_calls
        # Another forward (a one-token partial prefill) can use the same graph
        # in this scheduler iteration before logits have been concatenated.
        return entry.logits.clone(), captured

    @staticmethod
    def _capture(model: Any, view: PagedStep, forward: Callable[..., Any]) -> _Capture:
        import torch

        # Hold all input tensors, but never the logical tables or their owners.
        static = view
        with torch.cuda.device(model.device):
            current = torch.cuda.current_stream()
            stream = torch.cuda.Stream()
            stream.wait_stream(current)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                # These writes only overwrite the same new KV slots. No page
                # allocation, prefix commit, sampling or scheduling in capture.
                for _ in range(2):
                    forward(model, static, True)
                stream.synchronize()
                static.triton_decode_calls = static.triton_prefill_calls = 0
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    logits = forward(model, static, True)
                finally:
                    graph.capture_end()
            current.wait_stream(stream)
        result = _Capture(
            graph, static.packet, static.mask, logits, static.triton_decode_calls, static.triton_prefill_calls
        )
        static.triton_decode_calls = static.triton_prefill_calls = 0
        return result
