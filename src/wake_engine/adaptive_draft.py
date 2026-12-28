"""Online draft-length control for request-local or isolated synthetic histories.

The clock samples enclose the synchronous GPU calls, including planning and
compact readback. Do not share a continuation table between security domains.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from src.wake_engine.draft import DraftIndex

DEPTH = 7
# Weak priors for a cold context. Longer matches carry more evidence.
PRIOR = (0.0, 0.15, 0.40, 0.63, 0.73, 0.80, 0.84, 0.88)


class AdaptiveDraft(DraftIndex):
    """Bounded suffix transitions and a throughput gate with a zero-draft action."""

    def __init__(self, *, fixed: bool = False, capacity: int = 24576, private: bool = False) -> None:
        super().__init__(capacity)
        self.fixed = fixed
        self.private = private
        self.counts: Counter[str] = Counter()
        self.reset()

    def reset(self) -> None:
        """Drop all predictive state. Lifetime counters support before/after deltas."""
        self.edges.clear()
        self.prob = list(PRIOR)
        self.cost = [1.07, 1.14, 1.24, 1.34]
        self.decode_ms = 9.0
        self.pressure = 0.0
        self.features: list[list[int]] = []
        self.window = 4
        self.last_verify = self.counts["choices"]

    def stats(self) -> dict[str, int]:
        keys = [
            "choices",
            "busy",
            "busy_verify",
            "empty",
            "bypass",
            "probes",
            "decode_steps",
            "decode_us",
            "verify_us",
            "decode_samples",
            "verify_samples",
            "cold_calls",
            "evaluated",
            "selected_rows",
            "active_rows",
            "queue_peak_events",
        ]
        return {"ctrl_" + k: self.counts[k] for k in keys + [f"depth_{i}" for i in range(DEPTH + 1)]}

    def backlog(self, waiting: int, oldest_ms: float) -> None:
        self.pressure = min(1.0, max(waiting / 8, oldest_ms / 150))

    def observe(self, output: list[int]) -> None:
        if self.private:
            return
        self._remember(self.edges, output)

    def _remember(self, edges: dict[tuple[int, ...], int], output: list[int]) -> None:
        if len(output) < 2:
            return
        for n in (1, 2, 3, 5, 7):
            if len(output) <= n:
                break
            key = tuple(output[-1 - n : -1])
            if len(edges) >= self.capacity and key not in edges:
                edges.pop(next(iter(edges)))
            edges[key] = output[-1]

    def candidate(
        self, output: list[int], remaining: int, edges: dict[tuple[int, ...], int] | None = None
    ) -> tuple[list[int], list[int]]:
        """Extend a path using only past target-emitted suffix transitions."""
        if edges is None:
            if self.private:
                raise ValueError("A request-local table is required")
            edges = self.edges
        ctx = output[-DEPTH:]
        tokens = []
        keys = []
        for _ in range(min(remaining - 1, DEPTH)):
            for n in (7, 5, 3, 2, 1):
                if len(ctx) >= n:
                    token = edges.get(tuple(ctx[-n:]))
                    if token is not None:
                        tokens.append(token)
                        keys.append(n)
                        ctx.append(token)
                        break
            else:
                break
        return tokens, keys

    def update_clock(self, width: int, steps: int, elapsed_us: int, cold: bool) -> None:
        """Update separate costs for decode and each padded verification shape."""
        if cold:
            self.counts["cold_calls"] += 1
            return
        label = "verify" if width else "decode"
        self.counts[label + "_samples"] += 1
        self.counts[label + "_us"] += elapsed_us
        if width:
            slot = (width - 1) // 16
            ratio = elapsed_us / (1000 * self.decode_ms)
            self.cost[slot] += 0.2 * (min(4.0, max(0.85, ratio)) - self.cost[slot])
        else:
            self.counts["decode_steps"] += steps
            ms = elapsed_us / (1000 * steps)
            self.decode_ms += 0.2 * (min(2 * self.decode_ms, max(0.5 * self.decode_ms, ms)) - self.decode_ms)

    def learn(self, row: int, guess: list[int], take: int) -> None:
        """Update through the first mismatch. Later guesses supply no evidence."""
        for i, n in enumerate(self.features[row][: min(take, len(guess))]):
            hit = float(i < take - 1)
            self.prob[n] += 0.035 * (hit - self.prob[n])
            self.counts["evaluated"] += 1

    def select(self, rows: list[Any], budget: int) -> list[list[int]]:
        """Choose prefixes jointly. Adjacent positions have decreasing survival.

        For each GPU bucket, globally rank marginal expected accepted tokens
        and fill the cheapest prefixes first. Equal gains use stable token
        order. A second step is useless if its first token would be rejected.
        """
        active = len(rows)
        c = self.counts
        c["choices"] += 1
        c["active_rows"] += active
        busy = self.pressure >= 0.5
        c["busy"] += int(busy)
        c["queue_peak_events"] += int(self.pressure >= 1)
        options = []
        features = []
        gains: list[tuple[float, int]] = []
        for i, r in enumerate(rows):
            edges = None
            if self.private:
                # Indexed output lives on the request, never on the scheduler.
                # No prompts or generated tokens are exported on completion.
                if r.transitions is None:
                    r.transitions = {}
                for pos in range(max(2, r.indexed + 1), len(r.output) + 1):
                    self._remember(r.transitions, r.output[max(0, pos - DEPTH - 1) : pos])
                r.indexed = len(r.output)
                edges = r.transitions
            path, sources = self.candidate(r.output, r.limit - len(r.output), edges)
            options.append(path)
            features.append(sources)
            survival = 1.0
            for source in sources:
                survival *= self.prob[source]
                if not self.fixed and survival < 0.04:
                    break
                gains.append((survival, i))
        self.features = features
        # Low occupancy favors quick re-entry into the scheduler. With a
        # backlog demand more useful work for every extra verification slot.
        gains.sort(key=lambda x: -x[0])
        best = 0
        self.window = 4
        if self.fixed:
            best = min(len(gains), max(0, budget - active))
        elif gains:
            threshold = 1.025 + 0.035 * self.pressure
            if active < 4 and not busy:
                threshold += 0.04
            best_score = threshold
            extra = 0.0
            for j, (gain, _) in enumerate(gains, 1):
                if j + active > budget:
                    break
                extra += gain
                cost = self.cost[(j + active - 1) // 16]
                # A longer pass under pressure delays refilling occupied slots.
                score = (1 + extra / active) / (cost + 0.004 * j * self.pressure / active)
                if score > best_score:
                    best, best_score = j, score
            # Probe occasionally to recover after a bad cost sample. Never
            # probe when there is no plausible continuation.
            if not best and c["choices"] - self.last_verify >= 12 and gains[0][0] >= 0.4 and budget > active:
                best = min(len(gains), 16 - active, budget - active)
                c["probes"] += 1
            if not best and self.pressure and gains[0][0] >= 0.2:
                self.window = 2
        if best:
            self.last_verify = c["choices"]
            c["busy_verify"] += int(busy)
        elif gains:
            c["bypass"] += 1
        else:
            c["empty"] += 1
        take = [0] * active
        for _, idx in gains[:best]:
            take[idx] += 1
        for n in take:
            c[f"depth_{n}"] += 1
            c["selected_rows"] += int(n > 0)
        return [p[:n] for p, n in zip(options, take, strict=True)]


class SpareDraft(AdaptiveDraft):
    """Follow-up experiment. Use unused slots in a joint forward of at most 64 positions."""

    def stats(self) -> dict[str, int]:
        extra = ("spare_calls", "spare_slots", "spare_proposed", "spare_accepted", "spare_rows", "spare_us")
        return {**super().stats(), **{k: self.counts[k] for k in extra}}

    def spare(self, rows: list[Any], slots: int) -> list[list[int]]:
        """Keep the same attention bucket and preserve every prompt position."""
        paths = []
        gains = []
        self.features = []
        for i, r in enumerate(rows):
            path, keys = self.candidate(r.output, r.limit - len(r.output)) if r.output else ([], [])
            self.features.append(keys)
            paths.append(path)
            survival = 1.0
            for n in keys:
                survival *= self.prob[n]
                if survival < 0.22 + 0.06 * self.pressure:
                    break
                gains.append((survival, i))
        sizes = [0] * len(rows)
        for _, i in sorted(gains, key=lambda x: -x[0])[:slots]:
            sizes[i] += 1
        if any(sizes):
            self.counts["spare_slots"] += slots
            self.counts["spare_proposed"] += sum(sizes)
            self.counts["spare_rows"] += sum(k > 0 for k in sizes)
        return [p[:k] for p, k in zip(paths, sizes, strict=True)]
