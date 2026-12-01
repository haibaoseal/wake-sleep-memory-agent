"""Replay mixer: combines new episodic SFT samples with general anchor samples.

Supports configurable `replay_ratio` (default 3.0 = 1:3 episodic:anchor) to prevent
catastrophic forgetting, and `replay_ratio=0.0` (0:1) for no-replay ablation studies.
"""

from __future__ import annotations

import random
from typing import Sequence

from pydantic import BaseModel

from src.sleep_worker.data_synthesizer import SFTExample

# Curated general reasoning & knowledge anchor pool (GSM8K + MMLU style)
BUILTIN_ANCHOR_POOL: list[tuple[str, str]] = [
    ("A store sells notebooks for $4 each. If Maya buys 7 notebooks and pays with a $50 bill, how much change does she receive?", "22"),
    ("A train travels at 80 km/h for 3.5 hours. How many kilometers does it cover?", "280"),
    ("There are 48 apples packed equally into 6 boxes. If 2 boxes are sold, how many apples remain?", "32"),
    ("If a rectangle has length 14 cm and width 9 cm, what is its perimeter in cm?", "46"),
    ("Liam saves $15 every week. How many weeks will it take him to save $180?", "12"),
    ("A bakery makes 120 muffins in the morning and sells 75% of them before noon. How many muffins are left?", "30"),
    ("Solve for x: 3x + 11 = 35.", "8"),
    ("A car uses 6 liters of fuel per 100 km. How many liters are needed for a 450 km trip?", "27"),
    ("Three friends split a restaurant bill of $114 equally. How much does each person pay?", "38"),
    ("If a machine produces 25 widgets per hour, how many widgets will 4 machines produce in 6 hours?", "600"),
    ("What is the chemical symbol for potassium?", "K"),
    ("Which organelle is primarily responsible for ATP production in eukaryotic cells?", "Mitochondria"),
    ("In computer science, what is the worst-case time complexity of binary search on a sorted array of n elements?", "O(log n)"),
    ("Which planet in our solar system has the largest number of confirmed moons as of recent observations?", "Saturn"),
    ("What is the SI unit of electrical resistance?", "Ohm"),
    ("In relational databases, what does ACID stand for?", "Atomicity, Consistency, Isolation, Durability"),
    ("Which law of thermodynamics states that entropy of an isolated system never decreases?", "Second law of thermodynamics"),
    ("What is the derivative of f(x) = 3x^2 + 5x - 2 with respect to x?", "6x + 5"),
    ("In HTTP, which status code indicates that a resource was not found?", "404"),
    ("What is the capital city of Australia?", "Canberra"),
    ("A jacket originally costs $80 and is discounted by 20%. What is the sale price?", "64"),
    ("How many degrees are in the interior angles of a regular pentagon?", "540"),
    ("In TCP/IP networking, which transport protocol is connectionless and does not guarantee delivery?", "UDP"),
    ("What is the powerhouse molecule that stores genetic information in most living organisms?", "DNA"),
]


class MixedDatasetReport(BaseModel):
    """Summary and payload of a replay-mixed training batch."""

    episodic_count: int
    anchor_count: int
    total_count: int
    configured_replay_ratio: float
    actual_replay_ratio: float
    examples: list[SFTExample]


class ReplayMixer:
    """Mixes new episodic SFT examples with anchor reasoning samples at configured ratio."""

    def __init__(
        self,
        replay_ratio: float = 3.0,
        seed: int = 42,
        anchor_pool: Sequence[tuple[str, str]] | None = None,
    ) -> None:
        if replay_ratio < 0.0:
            raise ValueError("replay_ratio must be >= 0.0")
        self.replay_ratio = float(replay_ratio)
        self.seed = seed
        self._anchor_pool = list(anchor_pool or BUILTIN_ANCHOR_POOL)

    def mix(
        self,
        episodic_examples: list[SFTExample],
        cycle: int = 1,
    ) -> MixedDatasetReport:
        """Mix episodic examples with `round(len(episodic) * replay_ratio)` anchor samples."""
        rng = random.Random(self.seed + cycle)
        n_ep = len(episodic_examples)
        n_anchor = int(round(n_ep * self.replay_ratio)) if n_ep > 0 and self.replay_ratio > 0 else 0

        anchors: list[SFTExample] = []
        if n_anchor > 0 and self._anchor_pool:
            for i in range(n_anchor):
                q, a = self._anchor_pool[rng.randrange(len(self._anchor_pool))]
                anchors.append(
                    SFTExample(
                        instruction=q,
                        input="",
                        output=a,
                        source_memory_id=f"anchor_{cycle}_{i}",
                        entity_key="general_anchor",
                        is_anchor=True,
                    )
                )

        combined = list(episodic_examples) + anchors
        rng.shuffle(combined)

        actual_ratio = (len(anchors) / n_ep) if n_ep > 0 else 0.0
        return MixedDatasetReport(
            episodic_count=n_ep,
            anchor_count=len(anchors),
            total_count=len(combined),
            configured_replay_ratio=self.replay_ratio,
            actual_replay_ratio=round(actual_ratio, 4),
            examples=combined,
        )
