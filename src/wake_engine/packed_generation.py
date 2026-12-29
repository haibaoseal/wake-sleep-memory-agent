"""Optional single-worker BF16 Qwen2 execution with paged, packed queries.

A shape controls only storage and launch dimensions. The device receives fresh
logical lengths, positions and page owners on every replay. Keep all graphs
and packed weights private to an immutable model and one live KV allocation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from src.wake_engine.packed_ops import greedy, kernels
from src.wake_engine.triton_paged_attn import paged_attention_decode

MAX_ROWS = 8
PAGE = 16
MAX_PAGES = 128
TILE = 16
BUCKETS = (16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 640, 768, 1024)


@dataclass(frozen=True)
class Shape:
    rows: int
    size: int
    splits: int
    verify: bool = False
    stride: int = MAX_PAGES
    primary_only: bool = False

    @property
    def tiles(self) -> int:
        return 0 if self.splits else (self.size + TILE - 1) // TILE + MAX_ROWS - 1


def plan(
    pool: Any,
    group: list[Any],
    chunks: list[list[int]],
    decode: bool,
    *,
    reserved: bool = False,
    compact: bool = False,
) -> tuple[Shape, list[int]]:
    """Flatten ragged rows. Tail padding belongs to no sequence and has slot -1."""
    n = len(group)
    count = sum(map(len, chunks))
    if not 1 <= n <= MAX_ROWS or count > BUCKETS[-1] or any(not ch for ch in chunks):
        raise ValueError("Invalid packed dimensions")
    if decode and count != n:
        raise ValueError("Decode needs one input token per row")
    width = count if decode else next(b for b in BUCKETS if count <= b)
    rows = n if decode else MAX_ROWS
    ids: list[int] = []
    positions: list[int] = []
    slots: list[int] = []
    # Short speculative packets dominate the step count. Keep the full 2048-token
    # context as a separate graph key when a page table crosses the short bound.
    stride = MAX_PAGES
    if compact and not decode:
        if count <= 8:
            width = 8
        elif 16 < count <= 24:
            width = 24
        if all(
            max(s.table.length + len(c), len(s.table.pages) * PAGE) <= 48 * PAGE
            for s, c in zip(group, chunks, strict=True)
        ):
            stride = 48
    pages = [0] * (stride * rows)
    lengths = [0] * rows
    tails = [0] * rows
    tiles: list[int] = []
    for i, (seq, ch) in enumerate(zip(group, chunks, strict=True)):
        table = seq.table
        start = table.length
        if start + len(ch) > PAGE * MAX_PAGES:
            raise ValueError("Packed generation context exceeded")
        if reserved:
            # A temporary draft cursor borrows the same privately owned page numbers.
            if start < 0 or start + len(ch) > PAGE * len(table.pages):
                raise ValueError("Assistant exceeded reserved pages")
            table.length += len(ch)
        else:
            pool.extend(table, len(ch))
        for j in range(0, len(ch), TILE):
            if not decode:
                tiles.extend((i, len(ids) + j, start + j, min(TILE, len(ch) - j)))
        ids.extend(ch)
        positions.extend(range(start, table.length))
        slots.extend(table.pages[p // PAGE] * PAGE + p % PAGE for p in range(start, table.length))
        pages[i * stride : i * stride + len(table.pages)] = table.pages
        lengths[i] = table.length
        tails[i] = len(ids) - 1
    pad = width - count
    # A small batch leaves very few KV heads for the GPU. Use more splits
    # there and a stable graph shape even as the sequence crosses page 32.
    splits = (16 if rows <= 4 else 8) if decode else 0
    shape = Shape(rows, width, splits, stride=stride)
    return shape, (
        ids
        + [0] * pad
        + positions
        + [0] * pad
        + slots
        + [-1] * pad
        + pages
        + lengths
        + tails
        + tiles
        + [-1] * (shape.tiles * 4 - len(tiles))
    )


@dataclass
class _Graph:
    graph: Any
    inputs: Any
    outputs: Any
    staging: Any


def project_logits(hidden: Any, head: Any, precise: bool) -> Any:
    """Keep FP32 accumulators through argmax to avoid BF16 rounding ties.

    Opt-in only for plain, bias-free CUDA heads. No FP32 weight copy.
    """
    if not precise:
        return head(hidden)
    import torch

    if head.bias is not None or hidden.dtype != torch.bfloat16 or not hidden.is_cuda:
        raise ValueError("Precise projection requires an unbiased CUDA BF16 linear head")
    return torch.mm(hidden, head.weight.T, out_dtype=torch.float32)


def _projection_groups(layer: Any) -> tuple[tuple[Any, ...], ...]:
    attn = layer.self_attn
    parts = (attn.q_proj, attn.k_proj, attn.v_proj)
    return (
        tuple(p.weight for p in parts),
        tuple(p.bias for p in parts),
        (layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight),
    )


def pack_frozen_worker(model: Any) -> int:
    """Opt in only on a private inference model before any KV allocation/graph capture.

    Rebind each frozen parameter to its own disjoint view of a concatenated tensor.
    The packed path and HF fallback then read the same bytes. Never apply to a
    training model, optimizer-owned parameters, adapters or a shared service.
    """
    import torch

    if not PackedModel.supports(model) or hasattr(model, "_wake_frozen_blocks"):
        raise ValueError("Expected a fresh isolated BF16 Qwen2")
    groups = [_projection_groups(layer) for layer in model.model.layers]
    params = [p for parts in groups for group in parts for p in group]
    if len(set(map(id, params))) != len(params) or any(p.grad is not None for p in params):
        raise ValueError("Expected distinct inference projections without gradients")
    layers = []
    saved = 0
    model.requires_grad_(False)
    with torch.no_grad():
        for parts in groups:
            packed = []
            for group in parts:
                block = torch.cat(group)
                saved += block.numel() * block.element_size()
                views = block.split([p.shape[0] for p in group])
                for p, view in zip(group, views, strict=True):
                    if not torch.equal(p, view):
                        raise ValueError("Projection copy mismatch")
                    p.set_(view)
                packed.append(block)
            layers.append(tuple(packed))
    model._wake_frozen_blocks = tuple(layers)
    torch.cuda.empty_cache()
    return saved


class PackedModel:
    """No parameter replacement, training, adapter sharing or model mutation."""

    @staticmethod
    def supports(model: Any) -> bool:
        cfg = model.config
        dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        return bool(
            model.device.type == "cuda"
            and str(model.dtype) == "torch.bfloat16"
            and cfg.model_type == "qwen2"
            and not model.training
            and not getattr(model, "is_quantized", False)
            and not getattr(model, "_hf_peft_config_loaded", False)
            and not getattr(model, "peft_config", None)
            and not getattr(cfg, "use_sliding_window", False)
            and not getattr(cfg, "rope_scaling", None)
            and cfg.hidden_act == "silu"
            and dim in (16, 32, 64, 128)
            and cfg.hidden_size == cfg.num_attention_heads * dim
            and cfg.intermediate_size % 128 == 0
            and cfg.vocab_size <= 2**24
            and all(p.device == model.device and p.dtype == model.dtype for p in model.parameters())
        )

    def __init__(
        self,
        model: Any,
        storage: Any,
        penalty: float,
        *,
        precise_head: bool = False,
        guard: bool = False,
        proposal_only: bool = False,
    ) -> None:
        import torch

        self.precise_head = precise_head
        self.guard = guard
        self.proposal_only = proposal_only
        if proposal_only and (guard or penalty != 1.0):
            raise ValueError("Expected a greedy draft head")
        if guard and (not precise_head or penalty != 1.0):
            raise ValueError("Guarded sampling requires precise greedy projection")
        self.model = model
        self.storage = storage
        self.penalty = penalty
        self.graphs: dict[Shape, _Graph] = {}
        self.ops = kernels()
        self.device = model.device
        self.weights = []
        cfg = model.config
        self.q = cfg.num_attention_heads
        self.kv = cfg.num_key_value_heads
        self.head = cfg.hidden_size // self.q
        self.eps = cfg.rms_norm_eps
        self.mid = cfg.intermediate_size
        self.hidden = cfg.hidden_size
        shared = getattr(model, "_wake_frozen_blocks", None)
        # The default path allocates private immutable copies.
        self.packed_bytes = (
            cfg.num_hidden_layers
            * 2
            * ((self.hidden + 1) * (self.q + 2 * self.kv) * self.head + 2 * self.mid * self.hidden)
        )
        if shared is not None:
            if any(p.requires_grad for p in model.parameters()) or model.training:
                raise ValueError("Packed views require a frozen worker")
            self.packed_bytes = 0
        if torch.cuda.mem_get_info(self.device)[0] < self.packed_bytes + 2048 * 1024**2:
            raise MemoryError("Insufficient headroom for projection packing")
        for index, layer in enumerate(model.model.layers):
            groups = _projection_groups(layer)
            if shared is None:
                self.weights.append(tuple(torch.cat(group) for group in groups))
            else:
                for group, block in zip(groups, shared[index], strict=True):
                    for p, view in zip(group, block.split([v.shape[0] for v in group]), strict=True):
                        if (
                            p.data_ptr() != view.data_ptr()
                            or p.shape != view.shape
                            or p.stride() != view.stride()
                        ):
                            raise ValueError("Projection binding changed")
                self.weights.append(shared[index])
        pos = torch.arange(PAGE * MAX_PAGES, device=self.device).unsqueeze(0)
        cs, sn = model.model.rotary_emb(model.model.embed_tokens.weight, pos)
        self.cos, self.sin = cs.contiguous(), sn.contiguous()
        self.chosen = torch.empty((4, MAX_ROWS, 5 if guard else 2), device=self.device, dtype=torch.float32)
        self.host = torch.empty_like(self.chosen, device="cpu", pin_memory=True)
        self.verify_host = torch.empty((8 * MAX_ROWS, 2), dtype=torch.float32, device="cpu", pin_memory=True)
        self.stream = torch.cuda.Stream(device=self.device)

    def _norm(self, x: Any, skip: Any, weight: Any) -> tuple[Any, Any]:
        import torch
        import triton

        residual = x if skip is None else torch.empty_like(x)
        norm = torch.empty_like(x)
        self.ops["rms"][(len(x),)](
            x,
            x if skip is None else skip,
            weight,
            residual,
            norm,
            self.eps,
            self.hidden,
            triton.next_power_of_2(self.hidden),
            skip is not None,
            num_warps=4,
        )
        return residual, norm

    def _forward(self, packet: Any, shape: Shape) -> Any:
        import torch
        from torch.nn.functional import linear

        n, r = shape.size, shape.rows
        ids, pos, slots, table, lens, tails, tiles = packet.split(
            (n, n, n, r * shape.stride, r, r, 4 * shape.tiles)
        )
        table = table.view(r, shape.stride)
        x = self.model.model.embed_tokens(ids)
        residual: Any = None
        for i, layer in enumerate(self.model.model.layers):
            weight, bias, both = self.weights[i]
            residual, x = self._norm(x, residual, layer.input_layernorm.weight)
            qkv = linear(x, weight, bias)
            q = x.new_empty((n, self.q, self.head))
            k, v = self.storage[i, 0], self.storage[i, 1]
            self.ops["rope"][(n, self.q + self.kv)](
                qkv, self.cos, self.sin, pos, slots, q, k, v, self.q, self.kv, self.head, PAGE, num_warps=1
            )
            if shape.splits:
                attn = paged_attention_decode(
                    q.unsqueeze(2), k, v, table, lens, self.head**-0.5, PAGE, num_splits=shape.splits
                )
            else:
                attn = torch.zeros_like(q)
                self.ops["attend"][(shape.tiles, self.q)](
                    q,
                    k,
                    v,
                    table,
                    tiles,
                    attn,
                    self.head**-0.5,
                    self.q,
                    self.kv,
                    self.head,
                    PAGE,
                    shape.stride,
                    TILE,
                    64,
                    num_warps=2,
                    num_stages=2,
                )
            x = layer.self_attn.o_proj(attn.view(n, self.hidden))
            residual, x = self._norm(x, residual, layer.post_attention_layernorm.weight)
            proj = linear(x, both)
            gate = x.new_empty((n, self.mid))
            block = 256 if self.mid % 256 == 0 else 128
            self.ops["gate"][(n * self.mid // block,)](proj, gate, self.mid, block, num_warps=2)
            x = layer.mlp.down_proj(gate)
        if not shape.splits and not shape.verify:
            x = x.index_select(0, tails)
            residual = residual.index_select(0, tails)
        _, x = self._norm(x, residual, self.model.model.norm.weight)
        scores = project_logits(x, self.model.lm_head, self.precise_head)
        if self.proposal_only:
            from src.wake_engine.proposals import draft_ids

            return draft_ids(scores)
        if self.guard and not shape.primary_only:
            from src.wake_engine.reliable import risk_top2

            return risk_top2(scores, x, self.model.lm_head.weight)
        return greedy(scores) if self.penalty == 1.0 else scores

    def _capture(self, shape: Shape, inputs: Any) -> _Graph:
        import torch

        # No prefix commits, allocation of physical pages or sampling decisions
        # outside the graph are visible until the model has returned.
        graph = torch.cuda.CUDAGraph()
        current = torch.cuda.current_stream()
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            for _ in range(2):
                self._forward(inputs, shape)
            self.stream.synchronize()
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                output = self._forward(inputs, shape)
            finally:
                graph.capture_end()
        current.wait_stream(self.stream)
        host = torch.empty((4, inputs.numel()), device="cpu", dtype=torch.int32, pin_memory=True)
        return _Graph(graph, inputs, output, host)

    def replay_packet(
        self,
        packet: tuple[Shape, list[int]],
        stage: int,
        depth: int = 0,
        proposals: Any = None,
        *,
        primary_only: bool = False,
    ) -> tuple[Any, int]:
        """Chain assistant/target graphs on one stream without an intermediate host read."""
        import torch

        shape, data = packet
        if self.penalty != 1 or shape.splits or not 0 <= stage <= 3:
            raise ValueError("Neural replay requires packed greedy inputs")
        if depth:
            shape = replace(shape, verify=True, primary_only=primary_only)
        entry = self.graphs.get(shape)
        cpu = torch.tensor(data, dtype=torch.int32, device="cpu")
        cold = int(entry is None)
        if entry is None:
            entry = self._capture(shape, cpu.to(self.device))
            self.graphs[shape] = entry
        else:
            entry.staging[stage].copy_(cpu)
            entry.inputs.copy_(entry.staging[stage], non_blocking=True)
        if proposals is not None:
            rows = len(proposals)
            if depth:
                entry.inputs[: rows * (depth + 1)].view(rows, depth + 1)[:, 1:].copy_(proposals)
            else:
                entry.inputs[:rows].copy_(proposals)
        entry.graph.replay()
        return entry.outputs, cold

    def verify(
        self, packet: tuple[Shape, list[int]], count: int, histories: list[list[int]] | None = None
    ) -> tuple[list[Any], int]:
        """Verify every position of a packed, causal greedy batch in one pass."""
        import torch

        shape, data = packet
        if shape.splits or not 1 <= count <= shape.size <= 8 * MAX_ROWS:
            raise ValueError("Invalid verification batch")
        shape = replace(shape, verify=True)
        entry = self.graphs.get(shape)
        captured = int(entry is None)
        cpu = torch.tensor(data, dtype=torch.int32, device="cpu")
        if entry is None:
            entry = self._capture(shape, cpu.to(self.device))
            self.graphs[shape] = entry
        else:
            entry.staging[0].copy_(cpu)
            entry.inputs.copy_(entry.staging[0], non_blocking=True)
        entry.graph.replay()
        compact = self.verify_host[:count]
        choices = entry.outputs[:count]
        if self.penalty != 1:
            from transformers import RepetitionPenaltyLogitsProcessor

            if histories is None or len(histories) != count or not all(histories):
                raise ValueError("Every verification position needs a nonempty history")
            # Repeat an existing ID for left padding to leave the penalized set
            # unchanged. Never expose future guesses to earlier positions.
            width = max(map(len, histories))
            ids = torch.tensor(
                [[row[0]] * (width - len(row)) + row for row in histories],
                device=self.device,
                dtype=torch.long,
            )
            scores = RepetitionPenaltyLogitsProcessor(self.penalty)(ids, choices.float())
            choices = greedy(scores.contiguous())
        compact.copy_(choices, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        return compact.tolist(), captured

    def execute(
        self, steps: list[tuple[Shape, list[int]]], group: list[Any], pad: int
    ) -> tuple[list[Any], int]:
        """Chain bounded steps on the device, then transfer only winning IDs and scores."""
        import torch

        n = len(group)
        captures = 0
        history = None
        if self.penalty != 1.0:
            width = max(row.length for row in group)
            history = torch.tensor(
                [[pad] * (width - row.length) + row.prompt + row.output for row in group],
                device=self.device,
                dtype=torch.long,
            )
        for j, (shape, data) in enumerate(steps):
            # A dedicated staging row prevents host writes racing a pending DMA.
            entry = self.graphs.get(shape)
            cpu = torch.tensor(data, dtype=torch.int32, device="cpu")
            if entry is None:
                entry = self._capture(shape, cpu.to(self.device))
                self.graphs[shape] = entry
                captures += 1
            else:
                entry.staging[j].copy_(cpu)
                entry.inputs.copy_(entry.staging[j], non_blocking=True)
            if j:
                entry.inputs[:n].copy_(self.chosen[j - 1, :n, 0])
            entry.graph.replay()
            choices = entry.outputs[:n]
            if history is not None:
                from transformers import RepetitionPenaltyLogitsProcessor

                scores = RepetitionPenaltyLogitsProcessor(self.penalty)(history, choices.float())
                choices = greedy(scores.contiguous())
                if j + 1 < len(steps):
                    history = torch.cat((history, choices[:, :1].long()), dim=1)
            self.chosen[j, :n].copy_(choices)
        self.host[: len(steps)].copy_(self.chosen[: len(steps)], non_blocking=True)
        torch.cuda.current_stream().synchronize()
        return self.host[: len(steps), :n].tolist(), captures
