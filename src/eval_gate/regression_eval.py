"""General capability anti-forgetting evaluator (real GSM8K + MMLU regression set)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

from pydantic import BaseModel, Field

from src.wake_engine.agent import BaseInferenceBackend, MockLoRABackend

# Compact built-in fallback used ONLY in fast unit tests when evals/regression_v1.jsonl is not requested.
DEFAULT_REGRESSION_BENCHMARK: list[tuple[str, str, str]] = [
    ("gsm8k", "A farmer has 36 eggs and puts them into cartons of 6. If he sells 4 cartons, how many eggs are left?", "12"),
    ("gsm8k", "Sarah reads 18 pages a day for 5 days, then reads 25 pages on the 6th day. How many pages did she read in total?", "115"),
    ("gsm8k", "A shirt costs $35 and a pair of jeans costs $55. With a $10 coupon, how much do both items cost together?", "80"),
    ("gsm8k", "A bus departs with 42 passengers. At the first stop 15 get off and 9 get on. How many passengers are on the bus now?", "36"),
    ("gsm8k", "If 5 identical pens cost $20, how much do 8 of those pens cost?", "32"),
    ("gsm8k", "A tank holds 240 liters of water and drains at 15 liters per minute. How many minutes until it is empty?", "16"),
    ("gsm8k", "Tom has 3 times as many marbles as Jerry. Together they have 48 marbles. How many marbles does Tom have?", "36"),
    ("gsm8k", "A square garden has an area of 81 square meters. What is its perimeter in meters?", "36"),
    ("gsm8k", "An item priced at $200 increases by 15%. What is the new price?", "230"),
    ("gsm8k", "A cyclist rides 24 km in 1.5 hours. What is the average speed in km/h?", "16"),
    ("mmlu", "Which data structure operates on a Last-In, First-Out (LIFO) principle?", "Stack"),
    ("mmlu", "What is the chemical formula of table salt?", "NaCl"),
    ("mmlu", "Which gas makes up approximately 78% of Earth's atmosphere?", "Nitrogen"),
    ("mmlu", "In object-oriented programming, what term describes bundling data and methods into a single unit?", "Encapsulation"),
    ("mmlu", "What is the largest organ of the human body?", "Skin"),
    ("mmlu", "Which planet is closest to the Sun?", "Mercury"),
    ("mmlu", "In binary, what is the decimal value of 10110?", "22"),
    ("mmlu", "Which blood type is known as the universal red-cell donor?", "O negative"),
    ("mmlu", "What is the speed of light in vacuum approximately in km/s?", "300000"),
    ("mmlu", "Which protocol secures HTTP traffic using TLS encryption?", "HTTPS"),
]


class RegressionEvalResult(BaseModel):
    """Result of evaluating general reasoning capability with paired per-item scores."""

    overall_accuracy: float
    gsm8k_accuracy: float
    mmlu_accuracy: float
    num_samples: int
    cumulative_forgetting_drop: float = 0.0
    per_item_scores: list[int] = Field(default_factory=list)
    simulated: bool = False


class RegressionEvaluator:
    """Evaluates general reasoning accuracy on GSM8K + MMLU to quantify forgetting."""

    def __init__(
        self,
        benchmark_items: Sequence[tuple[str, str, str]] | None = None,
        baseline_mock_accuracy: float = 0.85,
        answer_texts: Sequence[str] | None = None,
    ) -> None:
        self.items = list(benchmark_items or DEFAULT_REGRESSION_BENCHMARK)
        self.answer_texts = list(answer_texts) if answer_texts is not None else [""] * len(self.items)
        self.baseline_mock_accuracy = baseline_mock_accuracy

    @classmethod
    def from_jsonl(
        cls,
        jsonl_path: str | Path = "evals/regression_v1.jsonl",
        max_items: int | None = None,
    ) -> RegressionEvaluator:
        """Load the canonical real GSM8K + MMLU regression benchmark from JSONL."""
        path = Path(jsonl_path)
        items: list[tuple[str, str, str]] = []
        ans_texts: list[str] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row: dict[str, Any] = json.loads(line)
                items.append((str(row["domain"]), str(row["question"]), str(row["answer"])))
                ans_texts.append(str(row.get("answer_text", "")))
        if max_items is not None and max_items > 0:
            # Stratified slice: half GSM8K, half MMLU when both present
            gsm = [(i, t) for i, t in zip(items, ans_texts) if i[0] == "gsm8k"]
            mmlu = [(i, t) for i, t in zip(items, ans_texts) if i[0] != "gsm8k"]
            half = max_items // 2
            selected = gsm[:half] + mmlu[: max_items - min(half, len(gsm))]
            items = [i for i, _ in selected]
            ans_texts = [t for _, t in selected]
        return cls(benchmark_items=items, answer_texts=ans_texts)

    @staticmethod
    def _normalize(text: str) -> str:
        cleaned = re.sub(
            r"^\s*(?:final\s+answer|answer)\s*[:\-]\s*", "", text.strip(), flags=re.IGNORECASE
        )
        return " ".join(cleaned.lower().rstrip(".").split())

    @classmethod
    def _matches_answer(
        cls,
        domain: str,
        expected: str,
        prediction: str,
        answer_text: str = "",
    ) -> bool:
        norm_exp = cls._normalize(expected)
        norm_pred = cls._normalize(prediction)
        if not norm_pred:
            return False
        if norm_exp == norm_pred:
            return True

        if domain == "gsm8k":
            exp_nums = re.findall(r"-?\d+(?:\.\d+)?", norm_exp.replace(",", ""))
            pred_nums = re.findall(r"-?\d+(?:\.\d+)?", norm_pred.replace(",", ""))
            if exp_nums and pred_nums:
                return float(exp_nums[-1]) == float(pred_nums[-1])
            return False

        # Multiple-choice MMLU (expected is A/B/C/D)
        if norm_exp in {"a", "b", "c", "d"}:
            m = re.match(r"^\(?([a-d])\)?(?:[\.\:\)\s]|$)", norm_pred)
            if m and m.group(1) == norm_exp:
                return True
            if answer_text and cls._normalize(answer_text) in norm_pred:
                return True
            return False

        # Short factual MMLU: word-boundary match so "HTTPS" doesn't match "HTTP"
        return re.search(rf"(?<![a-z0-9]){re.escape(norm_exp)}(?![a-z0-9])", norm_pred) is not None

    def evaluate(
        self,
        backend: BaseInferenceBackend,
        simulated_drift: float = 0.0,
    ) -> RegressionEvalResult:
        """Evaluate general reasoning accuracy for a backend or candidate LoRA."""
        if isinstance(backend, MockLoRABackend):
            # UNIT-TEST / MOCK SIMULATION ONLY (marked simulated=True).
            n = max(1, len(self.items))
            overall = max(0.0, min(1.0, self.baseline_mock_accuracy - simulated_drift))
            hits = int(round(overall * n))
            per_item = [1] * hits + [0] * (n - hits)
            gsm8k = max(0.0, min(1.0, (self.baseline_mock_accuracy + 0.02) - simulated_drift * 1.1))
            mmlu = max(0.0, min(1.0, (self.baseline_mock_accuracy - 0.02) - simulated_drift * 0.9))
            return RegressionEvalResult(
                overall_accuracy=round(overall, 4),
                gsm8k_accuracy=round(gsm8k, 4),
                mmlu_accuracy=round(mmlu, 4),
                num_samples=n,
                cumulative_forgetting_drop=round(max(0.0, self.baseline_mock_accuracy - overall), 4),
                per_item_scores=per_item,
                simulated=True,
            )

        # Real LLM backend evaluation (HF / vLLM / OpenAI)
        gsm_hits, gsm_total = 0, 0
        mmlu_hits, mmlu_total = 0, 0
        prompts: list[str] = []
        for domain, question, expected in self.items:
            if domain == "mmlu" and expected in {"A", "B", "C", "D"}:
                prompts.append(
                    "Answer the multiple-choice question with only the option letter (A, B, C, or D).\n\n"
                    f"{question}\nAnswer:"
                )
            else:
                prompts.append(
                    "Answer the following question concisely with only the final answer.\n\n"
                    f"Question: {question}\nAnswer:"
                )

        if hasattr(backend, "generate_batch"):
            preds: list[str] = backend.generate_batch(prompts, max_new_tokens=32, batch_size=32)
        else:
            preds = [backend.generate(p, max_new_tokens=32)[0] for p in prompts]

        real_per_item: list[int] = []
        for (domain, _question, expected), ans_text, pred in zip(self.items, self.answer_texts, preds):
            ok = int(self._matches_answer(domain, expected, pred, answer_text=ans_text))
            real_per_item.append(ok)
            if domain == "gsm8k":
                gsm_total += 1
                gsm_hits += ok
            else:
                mmlu_total += 1
                mmlu_hits += ok

        total = max(1, gsm_total + mmlu_total)
        overall = (gsm_hits + mmlu_hits) / total
        return RegressionEvalResult(
            overall_accuracy=round(overall, 4),
            gsm8k_accuracy=round(gsm_hits / max(1, gsm_total), 4),
            mmlu_accuracy=round(mmlu_hits / max(1, mmlu_total), 4),
            num_samples=total,
            cumulative_forgetting_drop=0.0,
            per_item_scores=real_per_item,
            simulated=False,
        )
