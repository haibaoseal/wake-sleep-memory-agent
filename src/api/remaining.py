"""Bounded, work-conserving predicted-duration scheduler for isolated workers."""

from __future__ import annotations

from collections import Counter, deque
from typing import Any

from src.api.inference import InferenceScheduler, _Pending
from src.wake_engine.continuous import ContinuousDecoder


class LengthForecast:
    """Estimate residual life conditioned on having survived to a given prefix.

    Store lengths only. A public output cap is a censoring bound on *work*.
    Reset between traces. Never look up a request by its prompt or identifier.
    """

    def __init__(self) -> None:
        self.history: dict[int, deque[int]] = {}

    def append(self, cap: int, length: int) -> None:
        if not 0 <= length <= cap:
            raise ValueError("Completion outside cap")
        self.history.setdefault(cap, deque(maxlen=64)).append(length)

    def remaining(self, cap: int, emitted: int = 0) -> int:
        if not 0 <= emitted <= cap:
            raise ValueError("Invalid emission count")
        if emitted == cap:
            return 0
        eligible = [n - emitted for n in self.history.get(cap, ()) if n >= emitted]
        # Two pseudo-observations shrink noisy cohorts toward half the remaining cap.
        return max(1, round((sum(eligible) + cap - emitted) / (2 + len(eligible))))


class ForecastScheduler(InferenceScheduler):
    """Select only already-arrived jobs, with FIFO age and displacement bounds."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if not (
            self.config.isolated_graphs
            and self.config.mixed_output_limits
            and self.config.batch_token_budget >= 2048 * self.config.batch_size
            and self.config.batch_wait_ms == 0
        ):
            raise ValueError("Requires the isolated mixed-budget, no-wait worker")
        self.reset_forecast()

    def reset_forecast(self) -> None:
        self.forecast = LengthForecast()
        self.observations: Counter[str] = Counter()
        self.passed: Counter[_Pending] = Counter()
        self.initial: dict[_Pending, int] = {}
        self.progress: dict[_Pending, int] = {}
        self.snapshot32: dict[_Pending, tuple[int, int]] = {}

    def estimate(self, item: _Pending) -> int:
        return self.forecast.remaining(item.limit)

    def observe(self, item: _Pending, length: int) -> None:
        self.forecast.append(item.limit, length)

    def _progress(
        self, active: list[_Pending], decoder: ContinuousDecoder, completed: list[_Pending]
    ) -> None:
        for item in completed:
            n = len(item.output_ids or ())
            self.observations["est_n"] += 1
            self.observations["est_abs"] += abs(self.initial.pop(item) - n)
            self.observations["cap_abs"] += item.limit - n
            if item in self.snapshot32:
                start, remaining = self.snapshot32.pop(item)
                self.observations["live_n"] += 1
                self.observations["live_abs"] += abs(remaining - (n - start))
                self.observations["live_cap_abs"] += item.limit - n
            self.observe(item, n)
            self.progress.pop(item, None)
        for q, row in zip(active, decoder.rows, strict=True):
            count = len(row.output)
            self.progress[q] = count
            if count >= 32 and q not in self.snapshot32:
                self.snapshot32[q] = (count, self.forecast.remaining(q.limit, count))

    def cost(self, item: _Pending) -> int:
        return self.estimate(item) + len(item.tokens) // 16

    def prioritize(self, line: list[_Pending], active: list[_Pending], slots: int) -> list[_Pending]:
        if not 0 < slots < len(line):
            return line
        # Don't reshuffle for trivial differences when a slot will soon open.
        soon = min((self.forecast.remaining(q.limit, self.progress.get(q, 0)) for q in active), default=512)
        threshold = 40 if soon < 16 else 12
        prefix = []
        pending = line.copy()
        for _ in range(slots):
            first = pending[0]
            best = self.cost(first)
            pick = 0
            for j, q in enumerate(pending[:12]):
                gap = max(0.0, q.arrival - first.arrival)
                if gap > 1.5 or q.result.cancelled() or q.backend is not first.backend:
                    break
                score = self.cost(q) + int(75 * gap)
                if score + threshold < best:
                    pick, best = j, score
                if self.passed[q] >= 5:
                    break
            if pick:
                self.observations["moves"] += 1
                self.observations["crossings"] += pick
                for skipped in pending[:pick]:
                    self.passed[skipped] += 1
            prefix.append(pending.pop(pick))
        return prefix + pending

    def _take_batch(self, active: list[_Pending]) -> list[_Pending]:
        slots = self.config.batch_size - len(active)
        if 0 < slots < len(self._queue) and all(
            q.backend is (active[0] if active else self._queue[0]).backend and len(q.tokens) + q.limit <= 2048
            for q in self._queue
        ):
            line = self.prioritize(list(self._queue), active, slots)
            self._queue.clear()
            self._queue.extend(line)
        batch = super()._take_batch(active)
        for q in batch:
            self.initial[q] = self.estimate(q)
        if self.passed and slots > 0:
            waiting = set(self._queue)
            for q in list(self.passed):
                if q not in waiting:
                    del self.passed[q]
        return batch


class OnlineLength:
    """Bounded sparse regression on hashed token pairs. Fit only on completed jobs.

    The intercept and coefficients are per-worker, never persisted. This is
    an experimental single-tenant estimator, not a privacy boundary.
    """

    def __init__(self) -> None:
        self.weights = [0.0] * 4096
        self.intercept = 96.0

    @staticmethod
    def features(tokens: list[int]) -> set[int]:
        tail = tokens[-48:]
        return {((x * 2654435761) ^ (y * 2246822519)) & 4095 for x, y in zip(tail, tail[1:], strict=False)}

    def predict(self, tokens: list[int], limit: int) -> int:
        value = self.intercept + sum(self.weights[i] for i in self.features(tokens))
        return max(1, min(limit, round(value)))

    def fit(self, tokens: list[int], length: int) -> None:
        keys = self.features(tokens)
        error = length - self.intercept - sum(self.weights[i] for i in keys)
        step = 0.75 * max(-160.0, min(error, 160.0)) / (1 + len(keys))
        self.intercept += step
        for i in keys:
            self.weights[i] += step


class ProfileScheduler(ForecastScheduler):
    """Estimate admission length without reading any class labels or future requests."""

    def reset_forecast(self) -> None:
        super().reset_forecast()
        self.model = OnlineLength()
        self.baseline: dict[_Pending, int] = {}

    def estimate(self, item: _Pending) -> int:
        return self.model.predict(item.tokens, item.limit)

    def _take_batch(self, active: list[_Pending]) -> list[_Pending]:
        batch = super()._take_batch(active)
        for q in batch:
            self.baseline[q] = self.forecast.remaining(q.limit)
        return batch

    def observe(self, item: _Pending, length: int) -> None:
        self.observations["rolling_abs"] += abs(self.baseline.pop(item) - length)
        self.model.fit(item.tokens, length)
        super().observe(item, length)


class QualityScheduler(ProfileScheduler):
    """Prefer low expected work per structurally viable completion.

    The proxy is observable on the worker without gold labels or judge feedback.
    Do not train on request IDs, declared task classes or future queue information.
    """

    def reset_forecast(self) -> None:
        super().reset_forecast()
        self.health: dict[int, deque[int]] = {}
        self.cohort: dict[_Pending, int] = {}

    def cost(self, item: _Pending) -> int:
        length = self.estimate(item)
        seen = self.health.get(length // 64, ())
        # Five virtual successes and a failure. Bound the maximum penalty.
        work = length + len(item.tokens) // 16 + 12
        weighted = round(work * min(1.5, (len(seen) + 6) / (sum(seen) + 5)))
        if seen:
            self.observations["weighted_scores"] += 1
        return weighted

    def _take_batch(self, active: list[_Pending]) -> list[_Pending]:
        batch = super()._take_batch(active)
        for q in batch:
            self.cohort[q] = self.initial[q] // 64
        return batch

    def observe(self, item: _Pending, length: int) -> None:
        from src.wake_engine.reliable import repeated

        viable = int(32 <= length < item.limit and not repeated(item.output_ids or ()))
        self.observations["proxy_misses"] += 1 - viable
        self.health.setdefault(self.cohort.pop(item), deque(maxlen=32)).append(viable)
        super().observe(item, length)


class NeighborhoodScheduler(QualityScheduler):
    """Shrink the median of similar recent completions toward the full-window estimate.

    A worker holds at most 96 hashed suffix sets. Labels and future queue entries
    are unavailable. Old and new forecasts are compared only after completion.
    """

    def reset_forecast(self) -> None:
        super().reset_forecast()
        self.recent: deque[tuple[set[int], int]] = deque(maxlen=96)

    def estimate(self, item: _Pending) -> int:
        from statistics import median

        prior = self.forecast.remaining(item.limit)
        if len(self.recent) < 8:
            return prior
        indices = OnlineLength.features(item.tokens)
        if not indices:
            return prior
        # Fixed history bounds the work and memory. Use completion order for ties.
        matches = [(len(indices & sig) / max(len(indices), len(sig)), n) for sig, n in self.recent]
        neighbors = [n for score, n in sorted(matches, key=lambda p: -p[0])[:7] if score >= 0.55]
        if not neighbors:
            return prior
        count = len(neighbors)
        return max(1, min(item.limit, round((median(neighbors) * count + prior * 3) / (count + 3))))

    def observe(self, item: _Pending, length: int) -> None:
        self.recent.append((OnlineLength.features(item.tokens), length))
        super().observe(item, length)
