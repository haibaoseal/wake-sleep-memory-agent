"""Experimental backlog policy for an isolated, single-backend batch queue."""

from __future__ import annotations

from collections import Counter
from typing import Any

from src.api.inference import InferenceScheduler, _Pending


class BoundedRefill(InferenceScheduler):
    """Let a long request start earlier with a strict displacement bound.

    Never wait to form a batch. Only refill existing active waves. Keep the
    ordinary worker responsible for admission, cancellation and deadlines.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if not (
            self.config.isolated_graphs
            and self.config.mixed_output_limits
            and self.config.batch_token_budget >= 2048 * self.config.batch_size
        ):
            raise ValueError("Bounded refill needs isolated full-size page reservations")
        self.skips: Counter[_Pending] = Counter()
        self.counts: Counter[str] = Counter()

    def prioritize(self, pending: list[_Pending], slots: int) -> list[_Pending]:
        if not 0 < slots < len(pending):
            return pending
        remaining = pending[:]
        prefix = []
        for _ in range(slots):
            oldest = remaining[0]
            pick = 0
            best = float(oldest.limit)
            for index, q in enumerate(remaining[:6]):
                if q.backend is not oldest.backend or q.result.cancelled():
                    break
                gap = max(q.arrival - oldest.arrival, 0)
                if gap > 1.2:
                    break
                rank = q.limit - 192 * gap
                if rank > best:
                    pick, best = index, rank
                if self.skips[q] >= 3:
                    break
            if pick:
                self.counts["moves"] += 1
                self.counts["crossings"] += pick
                for skipped in remaining[:pick]:
                    self.skips[skipped] += 1
                    if self.skips[skipped] == 3:
                        self.counts["protected"] += 1
            prefix.append(remaining.pop(pick))
        return prefix + remaining

    def _take_batch(self, active: list[_Pending]) -> list[_Pending]:
        slots = self.config.batch_size - len(active)
        if (
            active
            and 0 < slots < len(self._queue)
            and all(
                item.backend is active[0].backend and len(item.tokens) + item.limit <= 2048
                for item in self._queue
            )
        ):
            updated = self.prioritize(list(self._queue), slots)
            self._queue.clear()
            self._queue.extend(updated)
        batch = super()._take_batch(active)
        if self.skips:
            waiting = set(self._queue)
            for item in list(self.skips):
                if item not in waiting:
                    del self.skips[item]
        return batch
