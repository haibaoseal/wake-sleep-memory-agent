"""Bounded lookahead for a neural assistant. Stores timings and counts only."""

from __future__ import annotations

from collections import Counter

FIELDS = (
    "calls",
    "proposed",
    "accepted",
    "evaluated",
    "bypasses",
    "observations",
    "probes",
    "changes",
    "pressure_changes",
    "acceptance_changes",
    "busy",
    "cold",
    "draft_forwards",
    "draft_captures",
    "device_rows",
    "backfill",
    "surplus",
    "readbacks",
    "ordinary_us",
    "ordinary_steps",
    "verify_us",
    "shortened",
    *(f"depth_{i}" for i in range(4)),
    *(f"tried_{i}" for i in range(1, 4)),
    *(f"hit_{i}" for i in range(1, 4)),
)


class Horizon:
    """Select a batch horizon from expected useful tokens per elapsed millisecond."""

    def __init__(self, *, fixed: bool = False, detect: bool = True) -> None:
        self.fixed = fixed
        self.detect = detect and not fixed
        self.counts: Counter[str] = Counter()
        self.reset()

    def reset(self) -> None:
        self.cost = [8.6, 12.1, 15.3, 18.5]
        self.prob = [0.69, 0.68, 0.66]
        self.pressure = 0.0
        self.was_busy = False
        self.misses = self.cooldown = 0
        self.down = self.up = 0.0

    def stats(self) -> dict[str, int]:
        return {k: self.counts[k] for k in FIELDS}

    def _change(self, reason: str, first: float) -> None:
        self.counts["changes"] += 1
        self.counts[reason + "_changes"] += 1
        self.prob = [first, 0.66, 0.64]
        self.down = self.up = 0.0
        self.cooldown = 5

    def backlog(self, waiting: int, age_ms: float) -> None:
        p = min(1.0, max(waiting / 8.0, age_ms / 150))
        if self.detect and not self.was_busy and p >= 0.75:
            self._change("pressure", min(0.69, self.prob[0]))
        if p >= 0.75 or p <= 0.2:
            self.was_busy = p >= 0.75
        self.pressure = p

    def choose(self, cap: int) -> int:
        if not 0 <= cap <= 3:
            raise ValueError("Invalid draft cap")
        c = self.counts
        c["observations"] += 1
        c["busy"] += int(self.pressure >= 0.75)
        k = 0
        if self.fixed:
            k = min(2, cap)
        elif cap:
            bound = min(cap, 1) if self.cooldown else cap
            best = 1.02 + 0.02 * self.pressure
            gain = survival = 1.0
            for i in range(1, bound + 1):
                survival *= self.prob[i - 1]
                gain += survival
                score = gain * self.cost[0] / self.cost[i]
                if score > best:
                    k, best = i, score
            if not k and self.misses >= 3:
                k = 1
                c["probes"] += 1
        if self.cooldown:
            c["shortened"] += int(cap > 1)
            self.cooldown -= 1
        c[f"depth_{k}"] += 1
        self.misses = 0 if k else self.misses + 1
        if not k:
            c["bypasses"] += 1
        return k

    def clock(self, k: int, micros: int, steps: int, cold: bool) -> None:
        if cold:
            self.counts["cold"] += 1
            return
        ms = micros / 1000 / steps
        old = self.cost[k]
        self.cost[k] += 0.125 * (max(old / 2, min(old * 2, ms)) - old)
        if k:
            self.counts["verify_us"] += micros
        else:
            self.counts["ordinary_us"] += micros
            self.counts["ordinary_steps"] += steps

    def learn(self, k: int, accepted: list[int], offered: list[int]) -> None:
        c = self.counts
        c["calls"] += 1
        c["proposed"] += sum(offered)
        c["accepted"] += sum(accepted)
        c["surplus"] += len(accepted) * k - sum(offered)
        for pos in range(1, k + 1):
            # A wrong first proposal censors every subsequent decision.
            trials = sum(a >= pos - 1 and n >= pos for a, n in zip(accepted, offered, strict=True))
            hits = sum(a >= pos for a in accepted)
            if not trials:
                continue
            c["evaluated"] += trials
            c[f"tried_{pos}"] += trials
            c[f"hit_{pos}"] += hits
            old = self.prob[pos - 1]
            sample = hits / trials
            if self.detect and pos == 1 and trials >= 3:
                # Two one-sided cumulative residuals discount small deviations.
                self.down = max(0.0, self.down + old - sample - 0.09)
                self.up = max(0.0, self.up + sample - old - 0.09)
                if max(self.down, self.up) > 0.79:
                    self._change("acceptance", max(0.25, min(0.88, sample)))
                    continue
            self.prob[pos - 1] += min(0.22, 0.03 * trials) * (sample - old)
