"""Trial-local proposals for isolated, synthetic fixed-length decoding only."""

from __future__ import annotations


class DraftIndex:
    """Bounded continuation table. Only target-emitted tokens may train it.

    One owner per benchmark trace, never installed by the application. A key
    collision only changes a guess. The verifier decides every emitted token.
    """

    def __init__(self, capacity: int = 4096) -> None:
        if capacity < 1:
            raise ValueError("Empty draft budget")
        self.capacity = capacity
        self.edges: dict[tuple[int, ...], int] = {}
        self.calls = self.proposed = self.accepted = 0

    def observe(self, output: list[int]) -> None:
        if len(output) < 4:
            return
        key = tuple(output[-4:-1])
        if len(self.edges) >= self.capacity and key not in self.edges:
            self.edges.pop(next(iter(self.edges)))
        self.edges[key] = output[-1]

    def propose(self, output: list[int], remaining: int) -> list[int]:
        key = tuple(output[-3:])
        draft: list[int] = []
        for _ in range(min(3, remaining - 1)):
            if key not in self.edges:
                break
            token = self.edges[key]
            draft.append(token)
            key = (*key[1:], token)
        return draft

    def confirmed(self, guess: list[int], scores: list[list[float]]) -> int:
        """Emit the matching prefix followed by one target correction or bonus."""
        if len(scores) != len(guess) + 1:
            raise ValueError("Need a target score at every speculative position")
        self.proposed += len(guess)
        for i, token in enumerate(guess):
            if scores[i][0] != token:
                return i + 1
            self.accepted += 1
        return len(scores)
