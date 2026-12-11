"""General capability anti-forgetting evaluator (real GSM8K + MMLU regression set)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Sequence

from pydantic import BaseModel, Field

from src.config import EvalGateConfig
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
        dataset_path: str = "builtin",
        dataset_sha256: str = "",
    ) -> None:
        self.items = list(benchmark_items if benchmark_items is not None else DEFAULT_REGRESSION_BENCHMARK)
        self.answer_texts = list(answer_texts) if answer_texts is not None else [""] * len(self.items)
        self.baseline_mock_accuracy = baseline_mock_accuracy
        self.dataset_path = dataset_path
        if dataset_sha256:
            self.dataset_sha256 = dataset_sha256
        else:
            serialized = json.dumps(self.items, ensure_ascii=False).encode("utf-8")
            self.dataset_sha256 = hashlib.sha256(serialized).hexdigest()

    @classmethod
    def from_config(cls, eval_cfg: EvalGateConfig) -> RegressionEvaluator:
        """Strictly construct RegressionEvaluator from EvalGateConfig (no silent fallback)."""
        raw_path = (eval_cfg.regression_eval_path or "").strip()
        if not raw_path:
            raise ValueError("eval_gate.regression_eval_path is empty; specify a JSONL path or 'builtin'")
        if raw_path.lower() == "builtin":
            items = list(DEFAULT_REGRESSION_BENCHMARK)
            if eval_cfg.regression_subset_size > 0:
                items = items[: eval_cfg.regression_subset_size]
            return cls(benchmark_items=items, dataset_path="builtin")
        max_items = eval_cfg.regression_subset_size if eval_cfg.regression_subset_size > 0 else None
        return cls.from_jsonl(raw_path, max_items=max_items)

    @classmethod
    def from_jsonl(
        cls,
        jsonl_path: str | Path = "evals/regression_v1.jsonl",
        max_items: int | None = None,
    ) -> RegressionEvaluator:
        """Load a regression benchmark from JSONL with strict validation and SHA-256 provenance."""
        path = Path(jsonl_path)
        if not path.exists():
            raise FileNotFoundError(f"Configured regression eval dataset not found: {path}")
        if not path.is_file():
            raise ValueError(f"Configured regression eval path is not a file: {path}")

        raw_bytes = path.read_bytes()
        sha = hashlib.sha256(raw_bytes.replace(b"\r\n", b"\n")).hexdigest()
        items: list[tuple[str, str, str]] = []
        ans_texts: list[str] = []
        for lineno, line in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row: Any = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSON in regression dataset {path} at line {lineno}: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(
                    f"Expected JSON object in regression dataset {path} at line {lineno}"
                )
            for key in ("domain", "question", "answer"):
                value = row.get(key)
                valid_types = (str, int, float) if key == "answer" else (str,)
                if isinstance(value, bool) or not isinstance(value, valid_types) or not str(value).strip():
                    raise ValueError(
                        f"Invalid required field '{key}' in regression dataset {path} at line {lineno}"
                    )
            items.append((row["domain"].strip(), row["question"].strip(), str(row["answer"]).strip()))
            ans_texts.append(str(row.get("answer_text", "")))

        if not items:
            raise ValueError(f"Configured regression eval dataset is empty: {path}")

        if max_items is not None and max_items > 0 and max_items < len(items):
            # Stratified slice: half GSM8K, half MMLU when both present
            gsm = [(i, t) for i, t in zip(items, ans_texts) if i[0] == "gsm8k"]
            mmlu = [(i, t) for i, t in zip(items, ans_texts) if i[0] != "gsm8k"]
            if gsm and mmlu:
                # Keep both domains balanced; fill any shortage from the other domain.
                gsm_count = min(len(gsm), max(max_items // 2, max_items - len(mmlu)))
                selected = gsm[:gsm_count] + mmlu[:max_items - gsm_count]
            else:
                selected = list(zip(items, ans_texts))[:max_items]
            items = [i for i, _ in selected]
            ans_texts = [t for _, t in selected]
        return cls(
            benchmark_items=items,
            answer_texts=ans_texts,
            dataset_path=str(jsonl_path),
            dataset_sha256=sha,
        )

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
            if not exp_nums:
                return False
            exp_val = float(exp_nums[-1])
            clean_pred = prediction.replace(",", "")
            # Prefer explicit GSM8K marker (#### <num>) or LaTeX \boxed{<num>}, else last number
            m_hash = re.findall(r"####\s*\$?(-?\d+(?:\.\d+)?)", clean_pred)
            if m_hash:
                return abs(exp_val - float(m_hash[-1])) < 1e-6
            m_box = re.findall(r"\\boxed\{\s*\$?(-?\d+(?:\.\d+)?)\s*\}", clean_pred)
            if m_box:
                return abs(exp_val - float(m_box[-1])) < 1e-6
            pred_nums = re.findall(r"-?\d+(?:\.\d+)?", clean_pred)
            if pred_nums:
                return abs(exp_val - float(pred_nums[-1])) < 1e-6
            return False

        # Multiple-choice MMLU (expected is A/B/C/D)
        if norm_exp in {"a", "b", "c", "d"}:
            # 1) Leading letter e.g. "B", "B.", "(B)", "**B**"
            m_lead = re.match(r"^\s*\**\(?([a-d])\)?\**(?:[\.\:\)\s]|$)", norm_pred)
            if m_lead:
                return m_lead.group(1) == norm_exp
            # 2) Explicit phrasing e.g. "The correct answer is B." / "Option C"
            m_phrase = re.search(
                r"(?:(?:correct\s+)?answer|option|choice)\s*(?:is|:)?\s*\**\(?([a-d])\)?\**(?:[\.\:\)\s]|$)",
                norm_pred,
            )
            if m_phrase:
                return m_phrase.group(1) == norm_exp
            # 3) Standalone uppercase option letter in original prediction
            standalone = re.findall(r"(?<![A-Za-z])\(?([A-D])\)?(?![A-Za-z])", prediction)
            if standalone:
                return bool(str(standalone[-1]).lower() == norm_exp)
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
        # Separate GSM8K (CoT, max_new_tokens=320), MMLU multiple-choice (logit scoring when
        # supported, else short generation), and short factual items.
        gsm_hits, gsm_total = 0, 0
        mmlu_hits, mmlu_total = 0, 0
        gsm_indices: list[int] = []
        gsm_prompts: list[str] = []
        mc_indices: list[int] = []
        mc_prompts: list[str] = []
        short_indices: list[int] = []
        short_prompts: list[str] = []

        for idx, (domain, question, expected) in enumerate(self.items):
            if domain == "gsm8k":
                gsm_indices.append(idx)
                gsm_prompts.append(
                    "Solve the following math problem step by step. "
                    "At the end, write the final numeric answer on a new line as: #### <number>\n\n"
                    f"Question: {question}\nSolution:"
                )
            elif domain == "mmlu" and expected in {"A", "B", "C", "D"}:
                mc_indices.append(idx)
                mc_prompts.append(
                    f"The following is a multiple choice question.\n\n{question}\nAnswer:"
                )
            else:
                short_indices.append(idx)
                short_prompts.append(
                    "Answer the following question concisely with only the final answer.\n\n"
                    f"Question: {question}\nAnswer:"
                )

        preds: list[str] = [""] * len(self.items)
        # Keep batch_size=16 for CoT generation so 1.5B+ BF16 KV caches stay well inside 12GB VRAM
        if gsm_prompts:
            if hasattr(backend, "generate_batch"):
                gsm_preds = backend.generate_batch(gsm_prompts, max_new_tokens=320, batch_size=16)
            else:
                gsm_preds = [backend.generate(p, max_new_tokens=320)[0] for p in gsm_prompts]
            for idx, pred in zip(gsm_indices, gsm_preds):
                preds[idx] = pred

        if mc_prompts:
            if hasattr(backend, "score_multiple_choice_batch"):
                mc_preds = backend.score_multiple_choice_batch(mc_prompts, batch_size=16)
            elif hasattr(backend, "generate_batch"):
                mc_preds = backend.generate_batch(mc_prompts, max_new_tokens=24, batch_size=16)
            else:
                mc_preds = [backend.generate(p, max_new_tokens=24)[0] for p in mc_prompts]
            for idx, pred in zip(mc_indices, mc_preds):
                preds[idx] = pred

        if short_prompts:
            if hasattr(backend, "generate_batch"):
                short_preds = backend.generate_batch(short_prompts, max_new_tokens=24, batch_size=16)
            else:
                short_preds = [backend.generate(p, max_new_tokens=24)[0] for p in short_prompts]
            for idx, pred in zip(short_indices, short_preds):
                preds[idx] = pred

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
