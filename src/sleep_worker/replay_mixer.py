"""Replay mixer: combines new episodic SFT samples with general anchor samples.

Supports configurable `replay_ratio` (default 3.0 = 1:3 episodic:anchor) to prevent
catastrophic forgetting, and `replay_ratio=0.0` (0:1) for no-replay ablation studies.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Sequence

from pydantic import BaseModel

from src.sleep_worker.data_synthesizer import SFTExample


def load_anchor_pool_jsonl(path: str | Path) -> list[tuple[str, str]]:
    """Load on-policy self-distilled (instruction, output) anchor pairs from JSONL."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Self-distillation anchor dataset not found: {p}")
    pairs: list[tuple[str, str]] = []
    for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        inst = str(row.get("instruction", "")).strip()
        out = str(row.get("output", "")).strip()
        if not inst or not out:
            raise ValueError(f"Invalid anchor row at {p}:{lineno}")
        pairs.append((inst, out))
    if not pairs:
        raise ValueError(f"Anchor dataset is empty: {p}")
    return pairs

# Curated general reasoning & knowledge anchor pool (CoT math + factual/MC reasoning;
# strictly disjoint from evals/regression_v1.jsonl, verified by tests/test_no_leakage.py).
BUILTIN_ANCHOR_POOL: list[tuple[str, str]] = [
    (
        "Solve the following math problem step by step. At the end, write the final numeric answer on a new line as: #### <number>\n\n"
        "Question: A store sells notebooks for $4 each. If Maya buys 7 notebooks and pays with a $50 bill, how much change does she receive?\nSolution:",
        "7 notebooks cost 7 * $4 = $28.\nPaying with a $50 bill gives $50 - $28 = $22 in change.\n#### 22",
    ),
    (
        "Solve the following math problem step by step. At the end, write the final numeric answer on a new line as: #### <number>\n\n"
        "Question: A train travels at 80 km/h for 3.5 hours. How many kilometers does it cover?\nSolution:",
        "Distance equals speed multiplied by time: 80 * 3.5 = 280 km.\n#### 280",
    ),
    (
        "Solve the following math problem step by step. At the end, write the final numeric answer on a new line as: #### <number>\n\n"
        "Question: There are 48 apples packed equally into 6 boxes. If 2 boxes are sold, how many apples remain?\nSolution:",
        "Each box holds 48 / 6 = 8 apples.\nAfter selling 2 boxes, 6 - 2 = 4 boxes remain, which is 4 * 8 = 32 apples.\n#### 32",
    ),
    (
        "Solve the following math problem step by step. At the end, write the final numeric answer on a new line as: #### <number>\n\n"
        "Question: If a rectangle has length 14 cm and width 9 cm, what is its perimeter in cm?\nSolution:",
        "The perimeter of a rectangle is 2 * (length + width) = 2 * (14 + 9) = 2 * 23 = 46 cm.\n#### 46",
    ),
    (
        "Solve the following math problem step by step. At the end, write the final numeric answer on a new line as: #### <number>\n\n"
        "Question: Liam saves $15 every week. How many weeks will it take him to save $180?\nSolution:",
        "Divide the target savings by the weekly amount: 180 / 15 = 12 weeks.\n#### 12",
    ),
    (
        "Solve the following math problem step by step. At the end, write the final numeric answer on a new line as: #### <number>\n\n"
        "Question: A bakery makes 120 muffins in the morning and sells 75% of them before noon. How many muffins are left?\nSolution:",
        "75% of 120 is 0.75 * 120 = 90 muffins sold.\nThe remaining muffins are 120 - 90 = 30.\n#### 30",
    ),
    (
        "Solve the following math problem step by step. At the end, write the final numeric answer on a new line as: #### <number>\n\n"
        "Question: Solve for x: 3x + 11 = 35.\nSolution:",
        "Subtract 11 from both sides: 3x = 35 - 11 = 24.\nDivide by 3: x = 24 / 3 = 8.\n#### 8",
    ),
    (
        "Solve the following math problem step by step. At the end, write the final numeric answer on a new line as: #### <number>\n\n"
        "Question: A car uses 6 liters of fuel per 100 km. How many liters are needed for a 450 km trip?\nSolution:",
        "Fuel per km is 6 / 100 = 0.06 liters/km.\nFor 450 km, total fuel is 450 * 0.06 = 27 liters.\n#### 27",
    ),
    (
        "Solve the following math problem step by step. At the end, write the final numeric answer on a new line as: #### <number>\n\n"
        "Question: Three friends split a restaurant bill of $114 equally. How much does each person pay?\nSolution:",
        "Divide the total bill by 3 friends: 114 / 3 = 38 dollars each.\n#### 38",
    ),
    (
        "Solve the following math problem step by step. At the end, write the final numeric answer on a new line as: #### <number>\n\n"
        "Question: If a machine produces 25 widgets per hour, how many widgets will 4 machines produce in 6 hours?\nSolution:",
        "4 machines produce 4 * 25 = 100 widgets per hour.\nIn 6 hours, they produce 100 * 6 = 600 widgets.\n#### 600",
    ),
    (
        "Solve the following math problem step by step. At the end, write the final numeric answer on a new line as: #### <number>\n\n"
        "Question: A jacket originally costs $80 and is discounted by 20%. What is the sale price?\nSolution:",
        "20% of $80 is 0.20 * 80 = $16 discount.\nThe sale price is $80 - $16 = $64.\n#### 64",
    ),
    (
        "Solve the following math problem step by step. At the end, write the final numeric answer on a new line as: #### <number>\n\n"
        "Question: How many degrees are in the interior angles of a regular pentagon?\nSolution:",
        "The sum of interior angles of an n-sided polygon is (n - 2) * 180.\nFor n = 5, (5 - 2) * 180 = 3 * 180 = 540 degrees.\n#### 540",
    ),
    (
        "The following is a multiple choice question.\n\n"
        "What is the chemical symbol for potassium?\nA. P\nB. Po\nC. K\nD. Pt\nAnswer:",
        "C",
    ),
    (
        "The following is a multiple choice question.\n\n"
        "Which organelle is primarily responsible for ATP production in eukaryotic cells?\nA. Ribosome\nB. Mitochondria\nC. Golgi apparatus\nD. Lysosome\nAnswer:",
        "B",
    ),
    (
        "The following is a multiple choice question.\n\n"
        "What is the worst-case time complexity of binary search on a sorted array of n elements?\nA. O(log n)\nB. O(n)\nC. O(n log n)\nD. O(1)\nAnswer:",
        "A",
    ),
    (
        "The following is a multiple choice question.\n\n"
        "What is the SI unit of electrical resistance?\nA. Volt\nB. Ampere\nC. Watt\nD. Ohm\nAnswer:",
        "D",
    ),
    (
        "The following is a multiple choice question.\n\n"
        "In HTTP, which status code indicates that a resource was not found?\nA. 200\nB. 301\nC. 404\nD. 500\nAnswer:",
        "C",
    ),
    (
        "The following is a multiple choice question.\n\n"
        "In TCP/IP networking, which transport protocol is connectionless and does not guarantee delivery?\nA. TCP\nB. UDP\nC. TLS\nD. SCTP\nAnswer:",
        "B",
    ),
    (
        "The following is a multiple choice question.\n\n"
        "Which law of thermodynamics states that the entropy of an isolated system never decreases?\nA. Zeroth law\nB. First law\nC. Second law\nD. Third law\nAnswer:",
        "C",
    ),
    (
        "The following is a multiple choice question.\n\n"
        "What is the capital city of Australia?\nA. Sydney\nB. Melbourne\nC. Brisbane\nD. Canberra\nAnswer:",
        "D",
    ),
    (
        "The following is a multiple choice question.\n\n"
        "In relational databases, what does the 'I' in ACID stand for?\nA. Integrity\nB. Isolation\nC. Indexing\nD. Immutability\nAnswer:",
        "B",
    ),
    (
        "The following is a multiple choice question.\n\n"
        "What is the derivative of f(x) = 3x^2 + 5x - 2 with respect to x?\nA. 6x + 5\nB. 3x + 5\nC. 6x - 2\nD. 3x^2 + 5\nAnswer:",
        "A",
    ),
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

    @classmethod
    def from_jsonl(
        cls,
        jsonl_path: str | Path,
        replay_ratio: float = 3.0,
        seed: int = 42,
    ) -> ReplayMixer:
        """Construct a ReplayMixer backed by a persisted self-distillation anchor JSONL."""
        return cls(
            replay_ratio=replay_ratio,
            seed=seed,
            anchor_pool=load_anchor_pool_jsonl(jsonl_path),
        )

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
