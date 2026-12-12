"""Block-addressed KV storage for the Transformers 4.49 Qwen2 attention interface."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass(eq=False)
class BlockTable:
    pages: list[int] = field(default_factory=list)
    length: int = 0


class PagePool:
    """One physical page ID covers the same token offsets at every layer."""

    def __init__(self, budget: int, page_size: int) -> None:
        if page_size < 1 or budget < page_size or budget % page_size:
            raise ValueError("KV token budget must be a positive multiple of page size")
        self.page_size = page_size
        self.capacity = budget // page_size
        self.free = list(reversed(range(self.capacity)))
        self.peak = self.allocations = self.reuses = 0
        self.storage: Any = None
        self._owners: dict[int, BlockTable] = {}

    @property
    def used(self) -> int:
        return self.capacity - len(self.free)

    def allocate(self, model: Any) -> None:
        import torch

        if self.storage is not None:
            return
        cfg = model.config
        dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        # The extra zero slot is only used by masked padding during gathers.
        shape = (cfg.num_hidden_layers, 2, self.capacity * self.page_size + 1, cfg.num_key_value_heads, dim)
        if model.device.type == "cuda":
            size = math.prod(shape) * torch.empty((), dtype=model.dtype).element_size()
            if torch.cuda.mem_get_info(model.device)[0] < size + 1536 * 1024**2:
                raise MemoryError("Insufficient GPU headroom for KV pool")
        self.storage = torch.empty(shape, device=model.device, dtype=model.dtype)
        self.storage[:, :, -1].zero_()

    def extend(self, table: BlockTable, count: int) -> None:
        if table.pages and self._owners.get(table.pages[-1]) is not table:
            raise RuntimeError("Foreign KV page")
        if count <= 0:
            raise ValueError("A KV append needs at least one token")
        needed = (table.length + count + self.page_size - 1) // self.page_size - len(table.pages)
        if needed > len(self.free):
            raise MemoryError("KV page pool exhausted")
        for _ in range(needed):
            page = self.free.pop()
            self.reuses += int(page < self.peak)
            self._owners[page] = table
            table.pages.append(page)
        table.length += count
        self.allocations += needed
        self.peak = max(self.peak, self.used)

    def release(self, table: BlockTable) -> None:
        for page in table.pages:
            if self._owners.get(page) is not table:
                raise RuntimeError("Foreign KV page")
            del self._owners[page]
            self.free.append(page)
        table.pages.clear()
        table.length = 0


class PagedStep:
    """Map one batched forward onto pages. Only a single layer is gathered for SDPA."""

    def __init__(self, pool: PagePool, tables: list[BlockTable], chunks: list[list[int]], pad: int) -> None:
        import torch

        self.pool = pool
        device = pool.storage.device
        self.past = max(t.length for t in tables)
        width = max(map(len, chunks))
        self.batch = len(tables)
        self.total = self.past + width
        ids, prior, lengths = [], [], []
        valid_inputs: list[int] = []
        for i, (table, chunk) in enumerate(zip(tables, chunks, strict=True)):
            prior.append(table.length)
            lengths.append(len(chunk))
            pool.extend(table, len(chunk))
            ids.append([pad] * (width - len(chunk)) + chunk)
            valid_inputs.extend(range((i + 1) * width - len(chunk), (i + 1) * width))

        # Align the cached prefix and the new suffix independently. Real RoPE
        # positions ignore both sets of padding, including partial last chunks.
        prefix = torch.tensor(prior, device=device)[:, None]
        sizes = torch.tensor(lengths, device=device)[:, None]
        positions = torch.arange(width, device=device) + sizes - width
        self.input_ids = torch.tensor(ids, device=device)
        self.position_ids = (prefix + positions).masked_fill(positions < 0, 1)
        old = torch.arange(self.past, device=device) + prefix - self.past
        visible = torch.cat((old >= 0, positions >= 0), dim=1)
        self.mask = visible.long()
        offsets = torch.cat((old, prefix + positions), dim=1).clamp_min_(0)
        max_pages = max(len(t.pages) for t in tables)
        block_ids = torch.tensor([t.pages + [0] * (max_pages - len(t.pages)) for t in tables], device=device)
        page = block_ids.gather(1, offsets // pool.page_size)
        slots = page * pool.page_size + offsets % pool.page_size
        self.read = slots.masked_fill_(~visible, pool.capacity * pool.page_size).flatten()
        self.write = slots[:, self.past :].reshape(-1)
        self.source: Any = None
        if len(valid_inputs) != self.batch * width:
            self.source = torch.tensor(valid_inputs, device=device)
            self.write = self.write.index_select(0, self.source)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.past

    def update(
        self, key_states: Any, value_states: Any, layer_idx: int, cache_kwargs: Any = None
    ) -> tuple[Any, Any]:
        # Called after RoPE. Padded tokens never write to owned or free pages.
        def store(bank: Any, states: Any) -> Any:
            flat = states.transpose(1, 2).flatten(0, 1)
            if self.source is not None:
                flat = flat.index_select(0, self.source)
            bank.index_copy_(0, self.write, flat)
            if not self.past:
                return states
            dense = bank.index_select(0, self.read)
            return dense.view(self.batch, self.total, *bank.shape[1:]).transpose(1, 2)

        banks = self.pool.storage[layer_idx]
        return store(banks[0], key_states), store(banks[1], value_states)
