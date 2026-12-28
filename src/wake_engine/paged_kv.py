"""Block-addressed KV storage with Automatic Prefix Caching and Triton zero-gather support."""

from __future__ import annotations

import hashlib
import math
import struct
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from src.wake_engine.paged_graph import PagedGraphs, graph_key
from src.wake_engine.triton_paged_attn import store_kv_to_pages, triton_available


def _chain_block_hash(parent_hash: int, tokens: tuple[int, ...]) -> int:
    """Compute a deterministic 64-bit chained block hash for prefix-cache lookup."""
    hasher = hashlib.blake2b(digest_size=8)
    hasher.update(struct.pack("<Q", parent_hash & 0xFFFFFFFFFFFFFFFF))
    hasher.update(struct.pack(f"<{len(tokens)}q", *tokens))
    return int.from_bytes(hasher.digest(), "little", signed=False)


@dataclass(eq=False)
class BlockTable:
    pages: list[int] = field(default_factory=list)
    length: int = 0
    hashed_pages: int = 0
    last_hash: int = 0


class PagePool:
    """Physical KV page allocator supporting ref-counted LRU Automatic Prefix Caching.

    Storage layout is ``(num_layers, 2, capacity + 1, num_kv_heads, page_size, head_dim)``:
    each ``(page, kv_head)`` slice is strictly contiguous for coalesced Triton loads,
    while page index ``capacity`` serves as a zero-filled sentinel for the CPU gather path.
    """

    def __init__(self, budget: int, page_size: int, prefix_caching: bool = False) -> None:
        if page_size < 1 or budget < page_size or budget % page_size:
            raise ValueError("KV token budget must be a positive multiple of page size")
        self.page_size = page_size
        self.capacity = budget // page_size
        self.prefix_caching = prefix_caching
        self.free: list[int] = list(reversed(range(self.capacity)))
        self.ref_counts: list[int] = [0] * self.capacity
        self.peak = self.allocations = self.reuses = 0
        self.prefix_queries = self.prefix_hits = self.prefix_cached_tokens = self.prefix_evictions = 0
        self.storage: Any = None
        self.graphs = PagedGraphs()
        self.packed_model: Any = None
        self._owners: dict[int, set[BlockTable]] = {}
        self.prefix_index: dict[int, int] = {}
        self.page_hashes: dict[int, int] = {}
        self.evictable: OrderedDict[int, int] = OrderedDict()

    @property
    def used(self) -> int:
        """Number of physical pages actively pinned by in-flight sequences."""
        return self.capacity - len(self.free) - len(self.evictable)

    @property
    def cached_pages(self) -> int:
        """Number of unpinned full prefix pages retained in VRAM for LRU reuse."""
        return len(self.evictable)

    @property
    def available_pages(self) -> int:
        """Pages immediately allocatable (free list + LRU-evictable prefix pages)."""
        return len(self.free) + len(self.evictable)

    def allocate(self, model: Any) -> None:
        import torch

        if self.storage is not None:
            return
        cfg = model.config
        dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        # Extra sentinel page at index `capacity` is used only by masked gather padding.
        shape = (cfg.num_hidden_layers, 2, self.capacity + 1, cfg.num_key_value_heads, self.page_size, dim)
        if model.device.type == "cuda":
            size = math.prod(shape) * torch.empty((), dtype=model.dtype).element_size()
            if torch.cuda.mem_get_info(model.device)[0] < size + 1536 * 1024**2:
                raise MemoryError("Insufficient GPU headroom for KV pool")
        self.storage = torch.empty(shape, device=model.device, dtype=model.dtype)
        self.storage[:, :, self.capacity].zero_()

    def _alloc_one_page(self) -> int:
        if self.free:
            page = self.free.pop()
            self.reuses += int(page < self.peak)
            return page
        if self.evictable:
            page, old_hash = self.evictable.popitem(last=False)
            self.prefix_index.pop(old_hash, None)
            self.page_hashes.pop(page, None)
            self.prefix_evictions += 1
            self.reuses += 1
            return page
        raise MemoryError("KV page pool exhausted")

    def match_prefix(self, table: BlockTable, prompt_tokens: list[int]) -> int:
        """Attach already-cached immutable prefix pages to ``table``.

        Always leaves at least one uncached token at the end of ``prompt_tokens`` so
        the model still executes a prefill forward pass to produce first-token logits.
        """
        if not self.prefix_caching:
            return 0
        if table.pages or table.length:
            raise RuntimeError("match_prefix must be called on an empty BlockTable")
        self.prefix_queries += 1
        max_blocks = (len(prompt_tokens) - 1) // self.page_size
        if max_blocks <= 0:
            return 0

        parent_hash = 0
        matched = 0
        for blk_idx in range(max_blocks):
            start = blk_idx * self.page_size
            chunk = tuple(prompt_tokens[start : start + self.page_size])
            block_hash = _chain_block_hash(parent_hash, chunk)
            page = self.prefix_index.get(block_hash)
            if page is None:
                break
            if self.ref_counts[page] == 0:
                self.evictable.pop(page, None)
            self.ref_counts[page] += 1
            self._owners.setdefault(page, set()).add(table)
            table.pages.append(page)
            table.length += self.page_size
            table.hashed_pages += 1
            table.last_hash = block_hash
            parent_hash = block_hash
            matched += self.page_size

        if matched > 0:
            self.prefix_hits += 1
            self.prefix_cached_tokens += matched
            self.peak = max(self.peak, self.used)
        return matched

    def commit_prefix_pages(self, table: BlockTable, prompt_tokens: list[int]) -> int:
        """Index newly completed full prompt pages for future prefix reuse."""
        if not self.prefix_caching:
            return 0
        completed_full_blocks = min(table.length, len(prompt_tokens)) // self.page_size
        newly_indexed = 0
        for blk_idx in range(table.hashed_pages, completed_full_blocks):
            start = blk_idx * self.page_size
            chunk = tuple(prompt_tokens[start : start + self.page_size])
            block_hash = _chain_block_hash(table.last_hash, chunk)
            page = table.pages[blk_idx]
            if block_hash not in self.prefix_index and page not in self.page_hashes:
                self.prefix_index[block_hash] = page
                self.page_hashes[page] = block_hash
                newly_indexed += 1
            table.hashed_pages = blk_idx + 1
            table.last_hash = block_hash
        return newly_indexed

    def extend(self, table: BlockTable, count: int) -> None:
        if table.pages and table not in self._owners.get(table.pages[-1], set()):
            raise RuntimeError("Foreign KV page")
        if count <= 0:
            raise ValueError("A KV append needs at least one token")
        needed = (table.length + count + self.page_size - 1) // self.page_size - len(table.pages)
        if needed > self.available_pages:
            raise MemoryError("KV page pool exhausted")
        for _ in range(needed):
            page = self._alloc_one_page()
            self.ref_counts[page] = 1
            self._owners.setdefault(page, set()).add(table)
            table.pages.append(page)
        table.length += count
        self.allocations += needed
        self.peak = max(self.peak, self.used)

    def trim_uncommitted(self, table: BlockTable, length: int) -> None:
        """Rollback a rejected suffix without touching any shared or indexed KV."""
        if not table.hashed_pages * self.page_size <= length <= table.length:
            raise ValueError("Cannot trim a committed prefix or grow a sequence")
        if length == table.length:
            return
        for page in table.pages[length // self.page_size :]:
            if self._owners.get(page) != {table} or self.ref_counts[page] != 1 or page in self.page_hashes:
                raise RuntimeError("Expected private, uncommitted pages")
        keep = (length + self.page_size - 1) // self.page_size
        while len(table.pages) > keep:
            page = table.pages.pop()
            del self._owners[page]
            self.ref_counts[page] = 0
            self.free.append(page)
        # Future attention is bounded by the new length. New writes overwrite
        # stale slots in a partially rejected final page before reading them.
        table.length = length

    def release(self, table: BlockTable) -> None:
        for page in table.pages:
            owners = self._owners.get(page)
            if not owners or table not in owners:
                raise RuntimeError("Foreign KV page")
            owners.remove(table)
            if not owners:
                del self._owners[page]
            self.ref_counts[page] -= 1
            if self.ref_counts[page] == 0:
                if self.prefix_caching and page in self.page_hashes:
                    self.evictable[page] = self.page_hashes[page]
                    self.evictable.move_to_end(page)
                else:
                    self.free.append(page)
        table.pages.clear()
        table.length = 0
        table.hashed_pages = 0
        table.last_hash = 0

    def clear_cache(self) -> None:
        """Drop all unpinned cached prefix pages back to the free list."""
        while self.evictable:
            page, old_hash = self.evictable.popitem(last=False)
            self.prefix_index.pop(old_hash, None)
            self.page_hashes.pop(page, None)
            self.free.append(page)


class PagedStep:
    """Map one batched forward onto physical KV pages.

    When ``use_triton=True`` on CUDA with OpenAI Triton available, ``update()``
    executes a single fused Triton KV scatter kernel and returns the physical
    page pool without materializing dense per-layer KV tensors. Otherwise it
    falls back to per-layer gathered SDPA for CPU CI and explicit baselines.
    """

    def __init__(
        self,
        pool: PagePool,
        tables: list[BlockTable],
        chunks: list[list[int]],
        pad: int,
        use_triton: bool = False,
        pack_metadata: bool = False,
    ) -> None:
        import torch

        self.pool = pool
        device = pool.storage.device
        self.past = max(t.length for t in tables)
        width = max(map(len, chunks))
        self.batch = len(tables)
        self.total = self.past + width
        self.is_decode = all(len(c) == 1 and t.length > 0 for t, c in zip(tables, chunks, strict=True))
        self.use_triton = bool(use_triton and device.type == "cuda" and triton_available())
        self.triton_decode_calls = 0
        self.triton_prefill_calls = 0

        ids: list[list[int]] = []
        prior: list[int] = []
        lengths: list[int] = []
        valid_inputs: list[int] = []
        for i, (table, chunk) in enumerate(zip(tables, chunks, strict=True)):
            prior.append(table.length)
            lengths.append(len(chunk))
            pool.extend(table, len(chunk))
            ids.append([pad] * (width - len(chunk)) + chunk)
            valid_inputs.extend(range((i + 1) * width - len(chunk), (i + 1) * width))

        # A compact, fixed-layout staging buffer replaces seven small blocking
        # host-to-device transfers on the hot path. Qwen2 accepts int32 indices.
        self.packet: Any = None
        if pack_metadata and self.use_triton and self.past:
            key = graph_key(self.batch, width, max(len(t.pages) for t in tables))
            if key is not None:
                self._pack(tables, ids, prior, lengths, key[-1])
                return

        # Align the cached prefix and the new suffix independently. Real RoPE
        # positions ignore both sets of padding, including partial last chunks.
        prefix = torch.tensor(prior, device=device)[:, None]
        sizes = torch.tensor(lengths, device=device)[:, None]
        positions = torch.arange(width, device=device) + sizes - width
        self.input_ids = torch.tensor(ids, device=device)
        self.position_ids = (prefix + positions).masked_fill(positions < 0, 1)

        max_pages = max(len(t.pages) for t in tables)
        padded_tables = [t.pages + [0] * (max_pages - len(t.pages)) for t in tables]

        if self.use_triton:
            self.block_tables = torch.tensor(padded_tables, device=device, dtype=torch.int32)
            self.prior_lens = torch.tensor(prior, device=device, dtype=torch.int32)
            self.chunk_lens = torch.tensor(lengths, device=device, dtype=torch.int32)
            self.seq_lens = self.prior_lens + self.chunk_lens
            slot_rows: list[list[int]] = []
            for table, pr, ch in zip(tables, prior, lengths, strict=True):
                pad_left = width - ch
                row = [-1] * pad_left
                for j in range(ch):
                    pos = pr + j
                    row.append(table.pages[pos // pool.page_size] * pool.page_size + (pos % pool.page_size))
                slot_rows.append(row)
            self.slot_mapping = torch.tensor(slot_rows, device=device, dtype=torch.int32)
            # For past > 0 (decode, chunked prefill continuation, prefix cache hits),
            # pass a 1-element 4D dummy mask so Qwen2Model skips allocating a full 4D
            # causal mask; Triton applies exact per-sequence causal bounds directly.
            # For fresh prefill (past == 0), pass the 2D padding mask for cuDNN SDPA.
            if self.past > 0:
                self.mask = torch.empty((1, 1, 1, 1), device=device, dtype=pool.storage.dtype)
            else:
                self.mask = (positions >= 0).long()
            self.read_pages: Any = None
            self.read_offs: Any = None
            self.write_pages: Any = None
            self.write_offs: Any = None
            self.source: Any = None
            return

        old = torch.arange(self.past, device=device) + prefix - self.past
        visible = torch.cat((old >= 0, positions >= 0), dim=1)
        self.mask = visible.long()
        offsets = torch.cat((old, prefix + positions), dim=1).clamp_min_(0)
        block_ids = torch.tensor(padded_tables, device=device)
        page = block_ids.gather(1, offsets // pool.page_size)
        in_page = offsets % pool.page_size
        self.read_pages = page.masked_fill(~visible, pool.capacity)
        self.read_offs = in_page.masked_fill(~visible, 0)
        self.write_pages = page[:, self.past :].reshape(-1)
        self.write_offs = in_page[:, self.past :].reshape(-1)
        self.source = None
        if len(valid_inputs) != self.batch * width:
            self.source = torch.tensor(valid_inputs, device=device)
            self.write_pages = self.write_pages.index_select(0, self.source)
            self.write_offs = self.write_offs.index_select(0, self.source)

    def _pack(
        self, tables: list[BlockTable], ids: list[list[int]], prior: list[int], lengths: list[int], pages: int
    ) -> None:
        import torch

        batch, width = len(ids), len(ids[0])
        n = batch * width
        offsets: list[int] = []
        slots: list[int] = []
        blocks: list[int] = []
        size = self.pool.page_size
        for table, start, count in zip(tables, prior, lengths, strict=True):
            left = width - count
            offsets.extend([1] * left)
            offsets.extend(range(start, start + count))
            slots.extend([-1] * left)
            slots.extend(table.pages[pos // size] * size + pos % size for pos in range(start, start + count))
            blocks.extend(table.pages)
            blocks.extend([0] * (pages - len(table.pages)))
        data = [v for row in ids for v in row] + offsets + slots + blocks
        data += prior + lengths + [t.length for t in tables]
        device = self.pool.storage.device
        self.packet = torch.tensor(data, device=device, dtype=torch.int32)
        (tokens, positions, mapping, tables_flat, self.prior_lens, self.chunk_lens, self.seq_lens) = (
            self.packet.split([n, n, n, batch * pages, batch, batch, batch])
        )
        self.input_ids = tokens.view(batch, width)
        self.position_ids = positions.view(batch, width)
        self.slot_mapping = mapping.view(batch, width)
        self.block_tables = tables_flat.view(batch, pages)
        self.mask = torch.empty((1, 1, 1, 1), device=device, dtype=self.pool.storage.dtype)
        self.read_pages = self.read_offs = self.write_pages = self.write_offs = self.source = None

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.past

    def update(
        self, key_states: Any, value_states: Any, layer_idx: int, cache_kwargs: Any = None
    ) -> tuple[Any, Any]:
        # Called after RoPE. Padded tokens never write to owned or free pages.
        banks = self.pool.storage[layer_idx]
        if self.use_triton:
            store_kv_to_pages(
                key=key_states,
                value=value_states,
                k_cache=banks[0],
                v_cache=banks[1],
                slot_mapping=self.slot_mapping,
                page_size=self.pool.page_size,
            )
            if not self.past:
                return key_states, value_states
            return banks[0], banks[1]

        def store(bank: Any, states: Any) -> Any:
            flat = states.transpose(1, 2).flatten(0, 1)
            if self.source is not None:
                flat = flat.index_select(0, self.source)
            bank[self.write_pages, :, self.write_offs, :] = flat
            if not self.past:
                return states
            dense = bank[self.read_pages, :, self.read_offs, :]
            return dense.transpose(1, 2)

        return store(banks[0], key_states), store(banks[1], value_states)
