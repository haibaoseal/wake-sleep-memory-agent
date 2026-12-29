"""Bounded online workload estimates for the single-tenant experimental worker."""

from __future__ import annotations

from collections import deque
from weakref import WeakKeyDictionary

from src.api.inference import _Pending
from src.api.remaining import QualityScheduler


class LengthSignals:
    """Keep only counts, lengths and hashed local context from completed requests.

    Common instructions contribute little when they occur in nearly every prompt.
    No request IDs, declared tiers, references or semantic verdicts enter this model.
    """

    def __init__(self) -> None:
        self.history: deque[tuple[set[int], int]] = deque()
        self.totals: dict[int, tuple[int, int]] = {}
        self.work = 0

    @staticmethod
    def features(tokens: list[int]) -> set[int]:
        line = tokens[-160:]
        pairs = {((x * 2654435761) ^ (y * 2246822519)) & 8191 for x, y in zip(line, line[1:], strict=False)}
        triples = {
            8192 + (((x * 2654435761) ^ (y * 2246822519) ^ (z * 911382323)) & 16383)
            for x, y, z in zip(line, line[1:], line[2:], strict=False)
        }
        return pairs | triples

    def observe(self, tokens: list[int], length: int) -> None:
        if not 0 <= length <= 2048:
            raise ValueError("Invalid training length")
        if len(self.history) == 192:
            old, amount = self.history.popleft()
            self.work -= amount
            for key in old:
                n, s = self.totals[key]
                if n == 1:
                    del self.totals[key]
                else:
                    self.totals[key] = (n - 1, s - amount)
        keys = self.features(tokens)
        self.history.append((keys, length))
        self.work += length
        for key in keys:
            n, s = self.totals.get(key, (0, 0))
            self.totals[key] = (n + 1, s + length)

    def estimate(self, tokens: list[int], limit: int, prior: int) -> int:
        if limit < 1:
            raise ValueError("Invalid generation cap")
        prior = max(1, min(limit, prior))
        m = len(self.history)
        if m < 8:
            return prior
        avg = self.work / m
        effects = []
        for key in self.features(tokens):
            n, s = self.totals.get(key, (0, 0))
            # Exclude one-offs and near-constant features. Shrink conditional
            # deviations with eight virtual observations at the current mean.
            if 3 <= n <= m - 3:
                delta = (s / n - avg) * (n / (n + 8))
                effects.append((abs(delta), delta))
        if not effects:
            return max(1, min(limit, round(avg)))
        strongest = sorted(effects, reverse=True)[:3]
        value = avg + sum(d for _, d in strongest) / len(strongest)
        return max(1, min(limit, round(value)))


class SignalScheduler(QualityScheduler):
    """Freeze estimates at first consideration, avoiding rescans of a waiting queue."""

    def reset_forecast(self) -> None:
        super().reset_forecast()
        self.signals = LengthSignals()
        self.pending_estimates: WeakKeyDictionary[_Pending, int] = WeakKeyDictionary()

    def estimate(self, item: _Pending) -> int:
        value = self.pending_estimates.get(item)
        if value is None:
            value = self.signals.estimate(item.tokens, item.limit, self.forecast.remaining(item.limit))
            self.pending_estimates[item] = value
        return value

    def observe(self, item: _Pending, length: int) -> None:
        self.pending_estimates.pop(item, None)
        self.signals.observe(item.tokens, length)
        super().observe(item, length)
