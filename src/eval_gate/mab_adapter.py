"""Native adapter for HUST-AI-HYZ/MemoryAgentBench (ICLR 2026).

Directly imports and reuses MemoryAgentBench's official evaluation utilities
(`utils/eval_other_utils.py`, `utils/templates.py`, `utils/eval_data_utils.py`)
so that Long-Context, Pure RAG, Naive SFT, and Wake-Sleep Memory Agent are
evaluated on identical samples, prompts, and scoring functions.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import numpy as np
import tiktoken
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dynamic loader for third_party/MemoryAgentBench modules
# ---------------------------------------------------------------------------

def _ensure_editdistance_shim() -> None:
    """Provide a pure-Python Levenshtein shim if C-extension `editdistance` is absent on Windows/Py3.13."""
    if "editdistance" in sys.modules:
        return
    try:
        import editdistance  # noqa: F401
        return
    except ImportError:
        pass

    def _levenshtein(a: str, b: str) -> int:
        if len(a) < len(b):
            a, b = b, a
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, start=1):
            curr = [i] + [0] * len(b)
            for j, cb in enumerate(b, start=1):
                curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb))
            prev = curr
        return prev[-1]

    shim = ModuleType("editdistance")
    shim.eval = _levenshtein  # type: ignore[attr-defined]
    sys.modules["editdistance"] = shim


class _MABModuleBridge:
    """Loads official MemoryAgentBench utility modules from third_party/."""

    def __init__(self, mab_root: str | Path = "third_party/MemoryAgentBench") -> None:
        _ensure_editdistance_shim()
        self.mab_root = Path(mab_root).resolve()
        self.eval_other_utils: ModuleType = self._load_module(
            "mab_eval_other_utils", self.mab_root / "utils" / "eval_other_utils.py"
        )
        self.templates: ModuleType = self._load_module(
            "mab_templates", self.mab_root / "utils" / "templates.py"
        )
        self._eval_data_utils: ModuleType | None = None

    @staticmethod
    def _load_module(module_name: str, file_path: Path) -> ModuleType:
        if not file_path.exists():
            raise FileNotFoundError(
                f"MemoryAgentBench source not found at {file_path}. "
                "Please clone https://github.com/HUST-AI-HYZ/MemoryAgentBench into third_party/MemoryAgentBench."
            )
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to load module spec for {file_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def get_eval_data_utils(self) -> ModuleType:
        if self._eval_data_utils is None:
            mab_str = str(self.mab_root)
            if mab_str not in sys.path:
                sys.path.insert(0, mab_str)
            self._eval_data_utils = self._load_module(
                "mab_eval_data_utils", self.mab_root / "utils" / "eval_data_utils.py"
            )
        return self._eval_data_utils


# ---------------------------------------------------------------------------
# Standardized Data & Evaluation Schemas
# ---------------------------------------------------------------------------

class MABSample(BaseModel):
    """A single MemoryAgentBench evaluation episode (one context -> N queries)."""

    context_id: int
    dataset: str  # e.g. Conflict_Resolution | Test_Time_Learning
    sub_dataset: str  # e.g. factconsolidation_sh_6k | icl_banking77_5900shot_balance
    context: str
    chunks: list[str]
    questions: list[str]
    answers: list[Any]
    qa_pair_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentResponse(BaseModel):
    """Matches MemoryAgentBench AgentWrapper._create_standard_response schema."""

    output: str
    input_len: int
    output_len: int
    memory_construction_time: float = 0.0
    query_time_len: float = 0.0
    ttft_ms: float = 0.0
    e2e_ms: float = 0.0
    retrieved_count: int = 0
    active_lora_version: str = "base"
    bridge_used: bool = False
    bridge_subject: str | None = None
    bridge_resolved: str | None = None
    bridge_ttft_ms: float = 0.0
    rewritten_query: str | None = None

    def to_mab_dict(self) -> dict[str, Any]:
        return {
            "output": self.output,
            "input_len": self.input_len,
            "output_len": self.output_len,
            "memory_construction_time": self.memory_construction_time,
            "query_time_len": self.query_time_len,
        }


class MABEvalSummary(BaseModel):
    """Aggregated benchmark summary compatible with MAB JSON + README tables."""

    agent_name: str
    dataset: str
    sub_dataset: str
    primary_metric_name: str
    primary_metric_score: float
    averaged_metrics: dict[str, float]
    avg_prompt_tokens: float
    avg_ttft_ms: float
    num_queries: int
    total_elapsed_sec: float
    results: list[dict[str, Any]] = Field(default_factory=list)


class BaseMemoryAgent(ABC):
    """Unified interface for all baselines and Wake-Sleep Memory Agent."""

    agent_name: str
    mab_agent_type: str = "rag_agent"  # long_context_agent | rag_agent | agentic_memory_agent

    @abstractmethod
    def reset(self) -> None:
        """Reset per-context episodic state before a new benchmark episode."""

    @abstractmethod
    def memorize(self, chunk: str, chunk_idx: int, metadata: dict[str, Any] | None = None) -> float:
        """Ingest one incremental context chunk; return construction time (sec)."""

    @abstractmethod
    def query(
        self,
        question: str,
        prompt_template: str,
        context_id: int = 0,
        query_id: int = 0,
    ) -> AgentResponse:
        """Answer a query using the formatted MAB prompt template."""


# ---------------------------------------------------------------------------
# Token Counting Helper
# ---------------------------------------------------------------------------

def count_tokens_fast(text: str, model_name: str = "gpt-4o-mini") -> int:
    try:
        enc = tiktoken.encoding_for_model(model_name)
        return len(enc.encode(text, disallowed_special=()))
    except Exception:
        return max(1, len(text.split()))


def context_records(text: str) -> list[str]:
    """Keep an ICL utterance and its numeric label in the same retrieval record."""
    records: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        prefix, _, label = line.partition(":")
        if prefix.casefold() == "label" and label.strip().isdigit() and records:
            records[-1] += "\n" + line
        else:
            records.append(line)
    return records


def chunk_text_by_lines_or_tokens(text: str, chunk_size_tokens: int = 512) -> list[str]:
    """Split a long context into incremental chunks preserving line boundaries."""
    lines = context_records(text)
    if not lines:
        return [text] if text.strip() else []

    chunks: list[str] = []
    buf: list[str] = []
    buf_tokens = 0
    for line in lines:
        t = count_tokens_fast(line)
        if buf and buf_tokens + t > chunk_size_tokens:
            chunks.append("\n".join(buf))
            buf = [line]
            buf_tokens = t
        else:
            buf.append(line)
            buf_tokens += t
    if buf:
        chunks.append("\n".join(buf))
    return chunks


# ---------------------------------------------------------------------------
# Primary Metric Mapping (matches MemoryAgentBench README table)
# ---------------------------------------------------------------------------

def resolve_primary_metric(sub_dataset: str) -> str:
    sd = sub_dataset.lower()
    if "factconsolidation" in sd or "eventqa" in sd or "ruler_qa" in sd:
        return "substring_exact_match"
    if "icl" in sd or "detective" in sd:
        return "exact_match"
    if "recsys" in sd:
        return "recsys_recall@5"
    return "substring_exact_match"


# ---------------------------------------------------------------------------
# Main MemoryAgentBench Adapter
# ---------------------------------------------------------------------------

class MABAdapter:
    """Adapter bridging our agents with HUST-AI-HYZ/MemoryAgentBench."""

    def __init__(self, mab_root: str | Path = "third_party/MemoryAgentBench") -> None:
        self.bridge = _MABModuleBridge(mab_root)

    # --- Official MAB Template & Metric Pass-Throughs ---

    def get_prompt_template(
        self,
        sub_dataset: str,
        template_name: Literal["system", "memorize", "query"] = "query",
        agent_name: str = "rag_agent",
    ) -> str:
        """Fetch official prompt template from MemoryAgentBench/utils/templates.py."""
        return str(self.bridge.templates.get_template(sub_dataset, template_name, agent_name))

    def score_prediction(
        self,
        output: AgentResponse | dict[str, Any],
        answer: Any,
        sub_dataset: str,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        """Score a single prediction using MemoryAgentBench's official post_process."""
        out_dict = output.to_mab_dict() if isinstance(output, AgentResponse) else dict(output)
        dataset_config = {"sub_dataset": sub_dataset, "debug": False}
        metrics, extra = self.bridge.eval_other_utils.post_process(out_dict, answer, dataset_config)
        # Cast bools/np scalars to plain Python floats for JSON serialization
        clean_metrics = {k: float(v) for k, v in metrics.items()}
        return clean_metrics, extra

    # --- Data Loading (HuggingFace / Local / Built-in MAB-schema Smoke Fixtures) ---

    def load_samples(
        self,
        dataset: str = "Conflict_Resolution",
        sub_dataset: str = "factconsolidation_sh_6k",
        source: Literal["huggingface", "local", "builtin_sample"] = "huggingface",
        max_contexts: int = 1,
        max_queries_per_context: int | None = 100,
        chunk_size_tokens: int = 512,
        local_json_path: str | Path | None = None,
        seed: int = 42,
    ) -> list[MABSample]:
        """Load evaluation episodes in MemoryAgentBench schema."""
        if source == "builtin_sample":
            return self._load_builtin_mab_sample(
                dataset=dataset,
                sub_dataset=sub_dataset,
                max_queries=max_queries_per_context or 20,
                chunk_size_tokens=chunk_size_tokens,
            )

        if source == "local":
            if local_json_path is None:
                raise ValueError("local_json_path is required when source='local'")
            return self._load_local_json(
                Path(local_json_path),
                dataset=dataset,
                sub_dataset=sub_dataset,
                max_contexts=max_contexts,
                max_queries_per_context=max_queries_per_context,
                chunk_size_tokens=chunk_size_tokens,
            )

        # Official HuggingFace loader from MemoryAgentBench/utils/eval_data_utils.py
        eval_data_utils = self.bridge.get_eval_data_utils()
        loaded = eval_data_utils.load_data_huggingface(
            dataset_name=dataset,
            sub_dataset_source=sub_dataset,
            max_test_samples=max_contexts,
            seed=seed,
        )
        hf_ds = loaded["data"]
        samples: list[MABSample] = []
        for idx, row in enumerate(hf_ds):
            context_text: str = row["context"]
            questions: list[str] = list(row["questions"])
            answers: list[Any] = list(row["answers"])
            qa_ids: list[str] = [str(x) for x in row.get("qa_pair_ids", [])]
            if max_queries_per_context is not None:
                questions = questions[:max_queries_per_context]
                answers = answers[:max_queries_per_context]
                qa_ids = qa_ids[:max_queries_per_context]
            chunks = chunk_text_by_lines_or_tokens(context_text, chunk_size_tokens=chunk_size_tokens)
            samples.append(
                MABSample(
                    context_id=idx,
                    dataset=dataset,
                    sub_dataset=sub_dataset,
                    context=context_text,
                    chunks=chunks,
                    questions=questions,
                    answers=answers,
                    qa_pair_ids=qa_ids or [f"{sub_dataset}_{idx}_{q}" for q in range(len(questions))],
                    metadata={"source": row.get("source", sub_dataset)},
                )
            )
        return samples

    def _load_local_json(
        self,
        path: Path,
        dataset: str,
        sub_dataset: str,
        max_contexts: int,
        max_queries_per_context: int | None,
        chunk_size_tokens: int,
    ) -> list[MABSample]:
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            raw = [raw]
        samples: list[MABSample] = []
        for idx, row in enumerate(raw[:max_contexts]):
            context_text = row["context"]
            questions = list(row["questions"])
            answers = list(row["answers"])
            if max_queries_per_context is not None:
                questions = questions[:max_queries_per_context]
                answers = answers[:max_queries_per_context]
            samples.append(
                MABSample(
                    context_id=idx,
                    dataset=dataset,
                    sub_dataset=sub_dataset,
                    context=context_text,
                    chunks=chunk_text_by_lines_or_tokens(context_text, chunk_size_tokens),
                    questions=questions,
                    answers=answers,
                    qa_pair_ids=[f"local_{idx}_{i}" for i in range(len(questions))],
                    metadata=row.get("metadata", {}),
                )
            )
        return samples

    @staticmethod
    def _load_builtin_mab_sample(
        dataset: str,
        sub_dataset: str,
        max_queries: int = 20,
        chunk_size_tokens: int = 180,
    ) -> list[MABSample]:
        """Deterministic MAB-schema sample for offline smoke tests & CI.

        Strictly mirrors MemoryAgentBench's official formatting:
        - Conflict_Resolution (factconsolidation_sh_6k): serial-numbered facts
          where newer facts (higher serial number) supersede older facts for the
          same entity/relation.
        - Test_Time_Learning (icl_banking77_5900shot_balance): incremental
          utterance -> numeric label mapping examples.
        """
        if "icl" in sub_dataset.lower() or dataset == "Test_Time_Learning":
            examples = [
                ("I want to activate my new debit card.", "0"),
                ("How do I activate the card I just received?", "0"),
                ("My card payment was declined at the terminal.", "11"),
                ("Why did my card get declined when paying?", "11"),
                ("I lost my physical card and need to freeze it.", "34"),
                ("Someone stole my card, please block it now.", "34"),
                ("What is the exchange rate for euros to dollars?", "22"),
                ("How much fee do you charge on foreign currency?", "22"),
                ("I was charged twice for the same coffee purchase.", "18"),
                ("There is a duplicate transaction on my statement.", "18"),
                ("When will my international wire transfer arrive?", "55"),
                ("My bank transfer is still pending after 3 days.", "55"),
                ("I forgot my mobile banking PIN code.", "41"),
                ("How can I reset my card PIN?", "41"),
                ("Can I top up my account using Apple Pay?", "63"),
                ("How do I add funds to my wallet with a credit card?", "63"),
            ]
            context_lines = [
                f"Context: {text}\nlabel: {lbl}" for text, lbl in examples
            ]
            test_pairs = [
                ("Context: Please help me activate my newly arrived card.", ["0"]),
                ("Context: My transaction was declined at the supermarket.", ["11"]),
                ("Context: I misplaced my debit card, freeze it immediately.", ["34"]),
                ("Context: What currency conversion rate applies to GBP?", ["22"]),
                ("Context: I see two identical charges from the same store.", ["18"]),
                ("Context: Why hasn't my wire transfer cleared yet?", ["55"]),
                ("Context: I locked myself out after entering the wrong PIN.", ["41"]),
                ("Context: Can I top up my balance via Apple Pay?", ["63"]),
            ]
            context_text = "\n".join(context_lines)
            selected = test_pairs[:max_queries]
            return [
                MABSample(
                    context_id=0,
                    dataset="Test_Time_Learning",
                    sub_dataset=sub_dataset,
                    context=context_text,
                    chunks=chunk_text_by_lines_or_tokens(context_text, chunk_size_tokens),
                    questions=[q for q, _ in selected],
                    answers=[a for _, a in selected],
                    qa_pair_ids=[f"ttl_{i}" for i in range(len(selected))],
                    metadata={"source": sub_dataset, "mode": "builtin_sample"},
                )
            ]

        # Conflict_Resolution / FactConsolidation format (serial-numbered facts with overrides)
        facts = [
            "1. The head of Orion Research Lab is Elena Vance.",
            "2. The primary deployment region of Project Helios is us-east-1.",
            "3. The default timeout for Gateway Alpha is 30 seconds.",
            "4. The chief architect of Quantum Grid is Marcus Sterling.",
            "5. The capital city of Aurelia is Solis.",
            "6. The release manager for Nova OS is Priya Nair.",
            "7. The backup storage engine for VaultDB is RocksDB.",
            "8. The annual summit of Vertex AI is hosted in Zurich.",
            "9. The head of Orion Research Lab is Dr. Kenji Sato.",
            "10. The primary deployment region of Project Helios is eu-central-1.",
            "11. The default timeout for Gateway Alpha is 90 seconds.",
            "12. The chief architect of Quantum Grid is Hannah Brooks.",
            "13. The capital city of Aurelia is Valenport.",
            "14. The release manager for Nova OS is Daniel Cho.",
            "15. The backup storage engine for VaultDB is PebbleDB.",
            "16. The annual summit of Vertex AI is hosted in Singapore.",
            "17. The head of Orion Research Lab is Sofia Alvarez.",
            "18. The default timeout for Gateway Alpha is 120 seconds.",
        ]
        qa_pairs = [
            ("Who is the head of Orion Research Lab?", ["Sofia Alvarez"]),
            ("What is the primary deployment region of Project Helios?", ["eu-central-1"]),
            ("What is the default timeout for Gateway Alpha?", ["120 seconds"]),
            ("Who is the chief architect of Quantum Grid?", ["Hannah Brooks"]),
            ("What is the capital city of Aurelia?", ["Valenport"]),
            ("Who is the release manager for Nova OS?", ["Daniel Cho"]),
            ("What is the backup storage engine for VaultDB?", ["PebbleDB"]),
            ("Where is the annual summit of Vertex AI hosted?", ["Singapore"]),
        ]
        context_text = "\n".join(facts)
        selected = qa_pairs[:max_queries]
        return [
            MABSample(
                context_id=0,
                dataset="Conflict_Resolution",
                sub_dataset=sub_dataset,
                context=context_text,
                chunks=chunk_text_by_lines_or_tokens(context_text, chunk_size_tokens),
                questions=[q for q, _ in selected],
                answers=[a for _, a in selected],
                qa_pair_ids=[f"cr_{i}" for i in range(len(selected))],
                metadata={"source": sub_dataset, "mode": "builtin_sample"},
            )
        ]

    # --- Unified Benchmark Evaluation Loop ---

    def evaluate_agent(
        self,
        agent: BaseMemoryAgent,
        samples: list[MABSample],
    ) -> MABEvalSummary:
        """Run MemoryAgentBench's 'inject once, query multiple times' loop."""
        if not samples:
            raise ValueError("samples must be non-empty")

        dataset = samples[0].dataset
        sub_dataset = samples[0].sub_dataset
        primary_metric = resolve_primary_metric(sub_dataset)
        dataset_config = {"sub_dataset": sub_dataset, "debug": False}

        # Map agent type to MAB template key
        mab_template_agent_key = {
            "long_context_agent": "Long_context_agent",
            "rag_agent": "rag",
            "agentic_memory_agent": "Agentic_memory",
        }.get(agent.mab_agent_type, "rag")
        query_template = self.get_prompt_template(sub_dataset, "query", mab_template_agent_key)

        metrics: dict[str, list[float]] = defaultdict(list)
        results: list[dict[str, Any]] = []
        ttft_list: list[float] = []

        t0 = time.perf_counter()
        global_q_idx = 0

        for sample in samples:
            agent.reset()
            mem_time_total = 0.0
            for chunk_idx, chunk in enumerate(sample.chunks):
                mem_time_total += agent.memorize(
                    chunk,
                    chunk_idx=chunk_idx,
                    metadata={"context_id": sample.context_id, "sub_dataset": sub_dataset},
                )

            for q, ans, qa_id in zip(sample.questions, sample.answers, sample.qa_pair_ids):
                resp = agent.query(
                    question=q,
                    prompt_template=query_template,
                    context_id=sample.context_id,
                    query_id=global_q_idx,
                )
                resp.memory_construction_time = mem_time_total
                ttft_list.append(resp.ttft_ms)

                # Official MAB metrics_summarization
                metrics, results = self.bridge.eval_other_utils.metrics_summarization(
                    output=resp.to_mab_dict(),
                    query=q,
                    answer=ans,
                    dataset_config=dataset_config,
                    metrics=metrics,
                    results=results,
                    query_id=global_q_idx,
                    qa_pair_id=qa_id,
                )
                global_q_idx += 1

        elapsed = time.perf_counter() - t0
        averaged_metrics = {
            k: float(np.mean(v)) * (1.0 if ("_len" in k or "_time" in k) else 100.0)
            for k, v in metrics.items()
            if len(v) > 0
        }

        return MABEvalSummary(
            agent_name=agent.agent_name,
            dataset=dataset,
            sub_dataset=sub_dataset,
            primary_metric_name=primary_metric,
            primary_metric_score=averaged_metrics.get(primary_metric, 0.0),
            averaged_metrics=averaged_metrics,
            avg_prompt_tokens=averaged_metrics.get("input_len", 0.0),
            avg_ttft_ms=float(np.mean(ttft_list)) if ttft_list else 0.0,
            num_queries=global_q_idx,
            total_elapsed_sec=elapsed,
            results=results,
        )

    @staticmethod
    def format_comparison_markdown(summaries: list[MABEvalSummary]) -> str:
        """Render a README-ready Markdown comparison table across agents."""
        header = (
            "| Agent | Dataset | Sub-Dataset | Primary Metric | Score (%) | "
            "Exact Match (%) | F1 (%) | Avg Prompt Tokens | Avg TTFT (ms) |\n"
            "|---|---|---|---|---:|---:|---:|---:|---:|"
        )
        rows = [header]
        for s in summaries:
            em = s.averaged_metrics.get("exact_match", 0.0)
            f1 = s.averaged_metrics.get("f1", 0.0)
            rows.append(
                f"| {s.agent_name} | {s.dataset} | `{s.sub_dataset}` | `{s.primary_metric_name}` "
                f"| {s.primary_metric_score:.2f} | {em:.2f} | {f1:.2f} "
                f"| {s.avg_prompt_tokens:.1f} | {s.avg_ttft_ms:.2f} |"
            )
        return "\n".join(rows)
