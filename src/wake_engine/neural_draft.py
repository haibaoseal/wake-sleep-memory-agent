"""Isolated small-model assistance for Qwen2 greedy generation on a single GPU."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from src.wake_engine.horizon import Horizon
from src.wake_engine.packed_generation import MAX_PAGES, MAX_ROWS, PAGE, PackedModel, plan
from src.wake_engine.paged_kv import BlockTable, PagePool


@dataclass
class _Cursor:
    table: BlockTable


@lru_cache(maxsize=1)
def _accept_kernel() -> Any:
    import triton
    import triton.language as tl

    @triton.jit
    def _accept(  # type: ignore[no-untyped-def]
        ids,
        scores,
        limits,
        result,
        K: tl.constexpr,
        EOS_A: tl.constexpr = -1,
        EOS_B: tl.constexpr = -1,
        FIELDS: tl.constexpr = 2,
        SKIP_ALT: tl.constexpr = False,
    ):
        # One program per row. Reject everything from the first mismatch,
        # take the target correction (or bonus) and never emit past the limit.
        r = tl.program_id(0)
        i = tl.arange(0, 4)
        out = r * (2 + 4 * FIELDS)
        pos = (r * (K + 1) + i) * (2 if SKIP_ALT else FIELDS)
        winner = tl.load(scores + pos, mask=i <= K, other=-1.0)
        logp = tl.load(scores + pos + 1, mask=i <= K, other=0.0)
        proposal = tl.load(ids + r * 3 + i, mask=i < K, other=-1)
        offered = tl.minimum(tl.load(limits + r) - 1, K)
        first = tl.min(tl.where((i < offered) & (proposal != winner), i, offered), 0)
        # Only a target winner on the verified prefix can stop the request.
        terminal = (winner == EOS_A) | (winner == EOS_B)
        stop = tl.min(tl.where((i <= first) & terminal, i, 4), 0)
        first = tl.minimum(first, stop)
        offered = tl.minimum(offered, stop)
        tl.store(result + out, first + 1)
        tl.store(result + out + 1, offered)
        tl.store(result + out + 2 + FIELDS * i, tl.where(i <= first, winner, -1.0))
        tl.store(result + out + 3 + FIELDS * i, tl.where(i <= first, logp, 0.0))

        if FIELDS == 5 and not SKIP_ALT:
            for extra in tl.static_range(2, 5):
                x = tl.load(scores + pos + extra, mask=i <= first, other=0.0)
                tl.store(result + out + 2 + FIELDS * i + extra, x)

    return _accept


class NeuralDraft:
    """Separate KV storage, identical logical page ownership, no persistent token index."""

    def __init__(
        self,
        model: Any,
        policy: Horizon,
        *,
        staged: bool = False,
        precise_head: bool = False,
        stable: bool = False,
        guard: bool = False,
        compact: bool = False,
    ) -> None:
        if not PackedModel.supports(model):
            raise ValueError("Assistant requires an unmodified BF16 CUDA Qwen2")
        self.model = model
        self.policy = policy
        self.staged = staged
        self.precise_head = precise_head
        self.stable = stable
        self.guard = guard
        self.compact = compact
        if compact and not stable:
            raise ValueError("Compact path requires pinned reductions")
        self.risks: Counter[str] = Counter()
        self.fields = 5 if guard else 2
        self.stops = (-1, -1)
        self.runner: PackedModel | None = None
        self.pool: PagePool | None = None
        self.ids: Any = None
        self.limit: Any = None
        self.limits_host: Any = None
        self.out: Any = None
        self.host: Any = None

    def purge(self) -> None:
        self.runner = self.pool = self.ids = self.limit = self.limits_host = self.out = self.host = None
        self.policy.reset()

    def reserve(self, pool: PagePool, target: PackedModel) -> None:
        import torch

        if pool.prefix_caching or target.penalty != 1 or self.model.device != target.device:
            raise ValueError("Assistant requires same-device greedy target and isolated KV")
        if self.model.config.vocab_size != target.model.config.vocab_size:
            raise ValueError("Model vocabularies differ")
        if self.pool is pool:
            return
        self.purge()
        aux = PagePool(pool.capacity * PAGE, PAGE)
        aux.allocate(self.model)
        self.runner = PackedModel(self.model, aux.storage, 1.0, proposal_only=self.compact)
        self.ids = torch.empty((MAX_ROWS, 3), device=target.device, dtype=torch.int32)
        self.limit = torch.empty(MAX_ROWS, device=target.device, dtype=torch.int32)
        self.limits_host = torch.empty_like(self.limit, device="cpu", pin_memory=True)
        self.out = torch.zeros((MAX_ROWS, 2 + 4 * self.fields), device=target.device, dtype=torch.float32)
        self.host = torch.empty_like(self.out, device="cpu", pin_memory=True)
        self.pool = pool

    def configure_stops(self, eos: set[int]) -> None:
        ids = sorted(int(v) for v in eos if v is not None)
        if len(ids) > 2:
            raise ValueError("Neural verification supports at most two EOS IDs")
        first, second = (ids + [-1, -1])[:2]
        self.stops = (first, second)

    def stage_backlog(self, rows: list[Any], pool: PagePool, budget: int) -> None:
        """Pay down oversized prompt debt alongside an ordinary target packet.

        Only read committed input IDs in pages allocated by the target. Leave
        the last live token to generate the first real proposal. Stage 3 is
        disjoint from the proposal chain and the target readback fences it.
        """
        if not self.staged or self.runner is None or pool is not self.pool:
            return
        debt = sum(r.table.length - r.draft_upto for r in rows)
        if debt + len(rows) <= budget:
            return
        cursors, chunks = [], []
        available = budget
        for row in rows:
            start = row.draft_upto
            end = min(row.table.length, start + available)
            if end <= start:
                continue
            chunk = (row.prompt + row.output)[start:end]
            if len(chunk) != end - start:
                raise ValueError("Assistant tried to stage an uncommitted token")
            cursors.append(_Cursor(BlockTable(row.table.pages, start)))
            chunks.append(chunk)
            row.draft_upto = end
            available -= end - start
            if not available:
                break
        if chunks:
            aux = plan(pool, cursors, chunks, False, reserved=True, compact=self.compact)
            _, cold = self.runner.replay_packet(aux, 3)
            c = self.policy.counts
            c["staged_calls"] += 1
            c["staged_tokens"] += budget - available
            c["staged_captures"] += cold

    def depth(self, rows: list[Any], budget: int, pool: PagePool) -> int:
        cap = min(3, budget // len(rows) - 1, max(r.limit - len(r.output) - 1 for r in rows))
        if sum(r.length - r.draft_upto for r in rows) > budget:
            cap = 0
        while cap > 0:
            needed = sum((r.length + cap + PAGE - 1) // PAGE - len(r.table.pages) for r in rows)
            if needed <= pool.available_pages and all(r.length + cap <= MAX_PAGES * PAGE for r in rows):
                break
            cap -= 1
        return self.policy.choose(max(0, cap))

    def run(self, rows: list[Any], pool: PagePool, target: PackedModel, k: int) -> tuple[list[Any], int]:
        """One compact D2H transfer for the complete draft and verification cycle."""
        import torch

        if not 1 <= k <= 3 or self.pool is not pool or self.runner is None:
            raise ValueError("Uninitialized or invalid assistant call")
        start = time.perf_counter_ns()
        n = len(rows)
        packet = plan(pool, rows, [[r.output[-1]] + [0] * k for r in rows], False, compact=self.compact)
        cursors = [_Cursor(BlockTable(r.table.pages, r.draft_upto)) for r in rows]
        inputs = [(r.prompt + r.output)[r.draft_upto :] for r in rows]
        count = self.policy.counts
        count["backfill"] += sum(map(len, inputs)) - n
        remaining = [r.limit - len(r.output) for r in rows]
        self.limits_host[:n].copy_(torch.tensor(remaining, dtype=torch.int32))
        self.limit[:n].copy_(self.limits_host[:n], non_blocking=True)
        captures = 0
        for j in range(k):
            aux = plan(
                pool,
                cursors,
                inputs if not j else [[0] for _ in rows],
                False,
                reserved=True,
                compact=self.compact,
            )
            results, cold = self.runner.replay_packet(aux, j, proposals=self.ids[:n, j - 1] if j else None)
            captures += cold
            self.ids[:n, j].copy_(results[:n, 0])
        fast = self.guard and self.compact and not any(r.guard.armed and r.guard.edits < 4 for r in rows)
        scores, cold = target.replay_packet(packet, 0, depth=k, proposals=self.ids[:n, :k], primary_only=fast)
        _accept_kernel()[(n,)](
            self.ids,
            scores,
            self.limit,
            self.out,
            k,
            self.stops[0],
            self.stops[1],
            self.fields,
            fast,
            num_warps=1,
        )
        self.host[:n].copy_(self.out[:n], non_blocking=True)
        torch.cuda.current_stream().synchronize()
        elapsed = (time.perf_counter_ns() - start) // 1000
        count["draft_forwards"] += k
        count["draft_captures"] += captures
        count["readbacks"] += 1
        count["device_rows"] += n
        self.policy.clock(k, elapsed, 1, bool(cold or captures))
        records = self.host[:n].tolist()
        takes = [int(rec[0]) for rec in records]
        self.policy.learn(k, [v - 1 for v in takes], [int(rec[1]) for rec in records])
        out = []
        for r, take, rec in zip(rows, takes, records, strict=True):
            # The assistant has not yet consumed its last prediction. After full
            # acceptance the next pass must catch up by two actual output IDs.
            end = r.table.length - (k + 1) + take
            r.draft_upto = min(end, r.table.length - 1)
            pool.trim_uncommitted(r.table, end)
            out.append(
                [
                    rec[j : j + (2 if fast else self.fields)]
                    for j in range(2, 2 + self.fields * take, self.fields)
                ]
            )
        return out, cold
