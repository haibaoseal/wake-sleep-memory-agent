"""Run MemoryAgentBench baselines: Long-Context, Pure RAG, and No-Replay Naive SFT.

All three baselines share the exact same `MABAdapter` data loader, prompt
templates, and official MemoryAgentBench evaluation metrics so results are
directly comparable against Wake-Sleep Memory Agent.

Usage:
    python scripts/run_baselines.py --source builtin_sample --backend mock
    python scripts/run_baselines.py --source huggingface --dataset Conflict_Resolution \
        --sub-dataset factconsolidation_sh_6k --max-queries 50 --backend openai
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from src.config import AppConfig, load_config
from src.eval_gate.mab_adapter import (
    AgentResponse,
    BaseMemoryAgent,
    MABAdapter,
    MABEvalSummary,
    context_records,
    count_tokens_fast,
)
from src.inference_timing import stream_completion

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("run_baselines")


# ---------------------------------------------------------------------------
# Pluggable Generation Backends (Mock / OpenAI-vLLM / HuggingFace)
# ---------------------------------------------------------------------------

class BaseTextGenerator:
    """Minimal generation interface shared by baselines."""

    def generate(self, prompt: str, max_new_tokens: int = 64) -> tuple[str, float]:
        """Return (generated_text, ttft_ms)."""
        raise NotImplementedError


class MockRuleGenerator(BaseTextGenerator):
    """Deterministic, context-faithful generator for fast CPU/CI verification.

    Simulates realistic LLM behavior:
    - Extracts answers strictly from the provided prompt context.
    - For FactConsolidation (serial-numbered facts), picks the matching fact
      with the highest serial number visible in the prompt.
    - For Test-Time Learning (ICL), matches the most token-overlapping
      `Context: ... label: X` example visible in the prompt.
    - Simulates realistic prefill TTFT proportional to prompt token length.
    """

    _FACT_LINE_RE = re.compile(r"^\s*(\d+)\.\s*(.+?)\s+is\s+(.+?)\.?\s*$", re.IGNORECASE)
    _HOSTED_RE = re.compile(r"^\s*(\d+)\.\s*(.+?)\s+is\s+hosted\s+in\s+(.+?)\.?\s*$", re.IGNORECASE)

    def __init__(self, parametric_memory: dict[str, str] | None = None) -> None:
        self.parametric_memory: dict[str, str] = (
            parametric_memory if parametric_memory is not None else {}
        )

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        stop = {"the", "of", "for", "is", "a", "an", "in", "on", "to", "what", "who", "where", "based", "provided", "knowledge", "pool"}
        tokens = set(re.findall(r"[a-z0-9\-]+", text.lower()))
        return tokens - stop

    def generate(self, prompt: str, max_new_tokens: int = 64) -> tuple[str, float]:
        prompt_tokens = count_tokens_fast(prompt)
        # Simulated prefill latency: ~12ms base + 0.08ms/token
        ttft_ms = 12.0 + 0.08 * prompt_tokens

        # Extract the target question from prompt
        q_match = re.search(r"Now Answer the Question:.*?(?:Knowledge Pool,|Archival Memory,)\s*(.+?)\s*Answer:", prompt, re.IGNORECASE | re.DOTALL)
        if q_match:
            question = q_match.group(1).strip()
        else:
            icl_q = re.search(r"(?:Question:)?\s*Context:\s*(.+?)\s*label:\s*$", prompt, re.IGNORECASE | re.DOTALL)
            if icl_q:
                question = icl_q.group(1).strip()
                return self._answer_icl(prompt, question), ttft_ms
            question = prompt[-200:]

        # 1) Check context lines visible in prompt (serial-numbered facts)
        best_serial = -1
        best_overlap = 0
        best_answer = ""
        q_tokens = self._tokenize(question)

        for line in prompt.splitlines():
            m = self._HOSTED_RE.match(line) or self._FACT_LINE_RE.match(line)
            if not m:
                continue
            serial = int(m.group(1))
            subject = m.group(2).strip()
            obj = m.group(3).strip().rstrip(".")
            overlap = len(q_tokens & self._tokenize(subject))
            if overlap >= 2 and (overlap > best_overlap or (overlap == best_overlap and serial > best_serial)):
                best_overlap = overlap
                best_serial = serial
                best_answer = obj

        if best_answer:
            return best_answer, ttft_ms

        # 2) Fallback to parametric memory (for Naive SFT / consolidated weights)
        best_param_overlap = 0
        best_param_ans = ""
        for key, val in self.parametric_memory.items():
            ov = len(q_tokens & self._tokenize(key))
            if ov > best_param_overlap:
                best_param_overlap = ov
                best_param_ans = val
        if best_param_overlap >= 2:
            return best_param_ans, ttft_ms

        return "Unknown", ttft_ms

    def _answer_icl(self, prompt: str, question: str) -> str:
        q_tokens = self._tokenize(question)
        best_score = 0
        best_label = "0"
        pairs = re.findall(r"Context:\s*(.+?)\n\s*label:\s*(\d+)", prompt, re.IGNORECASE)
        for ctx, lbl in pairs:
            if ctx.strip() == question.strip():
                continue
            score = len(q_tokens & self._tokenize(ctx))
            if score > best_score:
                best_score = score
                best_label = lbl

        if best_score == 0 and self.parametric_memory:
            for key, val in self.parametric_memory.items():
                score = len(q_tokens & self._tokenize(key))
                if score > best_score:
                    best_score = score
                    best_label = val
        return best_label


class LocalHFGenerator(BaseTextGenerator):
    def __init__(self, cfg: AppConfig):
        from src.wake_engine.agent import HuggingFaceLoRABackend

        self.backend = HuggingFaceLoRABackend(
            cfg.model.base_model_name_or_path, cfg.model.load_in_4bit, cfg.model.temperature
        )

    def generate(self, prompt: str, max_new_tokens: int = 64) -> tuple[str, float]:
        text, _, latency = self.backend.generate(prompt, max_new_tokens)
        return text, latency


class OpenAICompatibleGenerator(BaseTextGenerator):
    """Calls vLLM or OpenAI-compatible chat completions endpoint."""

    def __init__(self, model: str, api_base: str, api_key_env: str = "OPENAI_API_KEY") -> None:
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(
            api_key=os.environ.get(api_key_env, "EMPTY"),
            base_url=api_base,
        )

    def generate(self, prompt: str, max_new_tokens: int = 64) -> tuple[str, float]:
        return stream_completion(self.client, self.model, prompt, max_new_tokens, 0.0)


# ---------------------------------------------------------------------------
# Baseline 1: Long-Context Agent
# ---------------------------------------------------------------------------

class LongContextBaselineAgent(BaseMemoryAgent):
    """Appends all chunks into a single growing context window (high token/TTFT cost)."""

    agent_name = "Long-Context Baseline"
    mab_agent_type = "long_context_agent"

    def __init__(self, generator: BaseTextGenerator, context_limit: int = 8192) -> None:
        self.generator = generator
        self.context_limit = context_limit
        self._chunks: list[str] = []

    def reset(self) -> None:
        self._chunks = []

    def memorize(self, chunk: str, chunk_idx: int, metadata: dict[str, Any] | None = None) -> float:
        t0 = time.perf_counter()
        self._chunks.append(chunk)
        return time.perf_counter() - t0

    def query(
        self,
        question: str,
        prompt_template: str,
        context_id: int = 0,
        query_id: int = 0,
    ) -> AgentResponse:
        t0 = time.perf_counter()
        full_ctx = "\n".join(self._chunks)
        prompt = f"[Memorized Context]\n{full_ctx}\n\n" + prompt_template.format(question=question)
        input_len = count_tokens_fast(prompt)
        out, ttft_ms = self.generator.generate(prompt)
        return AgentResponse(
            output=out,
            input_len=input_len,
            output_len=count_tokens_fast(out),
            query_time_len=time.perf_counter() - t0,
            ttft_ms=ttft_ms,
            retrieved_count=len(self._chunks),
            active_lora_version="base",
        )


# ---------------------------------------------------------------------------
# Baseline 2: Pure RAG Agent (BM25 over raw chunks, no conflict state machine)
# ---------------------------------------------------------------------------

class PureRAGBaselineAgent(BaseMemoryAgent):
    """Stateless top-k BM25 retrieval over raw sentences without conflict resolution."""

    agent_name = "Pure RAG Baseline"
    mab_agent_type = "rag_agent"

    def __init__(self, generator: BaseTextGenerator, top_k: int = 3) -> None:
        self.generator = generator
        self.top_k = top_k
        self._docs: list[str] = []
        self._bm25: BM25Okapi | None = None

    def reset(self) -> None:
        self._docs = []
        self._bm25 = None

    def memorize(self, chunk: str, chunk_idx: int, metadata: dict[str, Any] | None = None) -> float:
        t0 = time.perf_counter()
        self._docs.extend(context_records(chunk))
        tokenized = [re.findall(r"[a-z0-9\-]+", d.lower()) for d in self._docs]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None
        return time.perf_counter() - t0

    def query(
        self,
        question: str,
        prompt_template: str,
        context_id: int = 0,
        query_id: int = 0,
    ) -> AgentResponse:
        t0 = time.perf_counter()
        retrieved: list[str] = []
        if self._bm25 is not None and self._docs:
            q_toks = re.findall(r"[a-z0-9\-]+", question.lower())
            scores = self._bm25.get_scores(q_toks)
            top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: self.top_k]
            retrieved = [self._docs[i] for i in top_indices]

        ctx_block = "\n".join(retrieved)
        prompt = f"[Retrieved Memory]\n{ctx_block}\n\n" + prompt_template.format(question=question)
        input_len = count_tokens_fast(prompt)
        out, ttft_ms = self.generator.generate(prompt)
        return AgentResponse(
            output=out,
            input_len=input_len,
            output_len=count_tokens_fast(out),
            query_time_len=time.perf_counter() - t0,
            ttft_ms=ttft_ms,
            retrieved_count=len(retrieved),
            active_lora_version="base",
        )


# ---------------------------------------------------------------------------
# Baseline 3: No-Replay Naive SFT Agent (replay_ratio = 0.0)
# ---------------------------------------------------------------------------

class NaiveSFTBaselineAgent(BaseMemoryAgent):
    """Parametric-only continual SFT baseline (0:1 replay -> lowest tokens, higher forgetting)."""

    agent_name = "Naive SFT Baseline (No Replay)"
    mab_agent_type = "rag_agent"

    def __init__(self, backend: str = "mock") -> None:
        self.backend = backend
        self._parametric_weights: dict[str, str] = {}
        self.generator = MockRuleGenerator(parametric_memory=self._parametric_weights)
        self.simulated_general_forgetting_drop: float = 0.0

    def reset(self) -> None:
        self._parametric_weights.clear()
        self.simulated_general_forgetting_drop = 0.0

    def memorize(self, chunk: str, chunk_idx: int, metadata: dict[str, Any] | None = None) -> float:
        t0 = time.perf_counter()
        # Extract facts/labels directly into parametric weights (overwrite on collision)
        if "Context:" in chunk and "label:" in chunk:
            for ctx, lbl in re.findall(r"Context:\s*(.+?)\n\s*label:\s*(\d+)", chunk, re.IGNORECASE):
                self._parametric_weights[ctx.strip()] = lbl.strip()
        else:
            for line in chunk.splitlines():
                m = MockRuleGenerator._HOSTED_RE.match(line) or MockRuleGenerator._FACT_LINE_RE.match(line)
                if m:
                    subj = m.group(2).strip()
                    obj = m.group(3).strip().rstrip(".")
                    self._parametric_weights[subj] = obj
        # Track realistic catastrophic forgetting accumulation without replay (0:1)
        self.simulated_general_forgetting_drop = min(0.18, self.simulated_general_forgetting_drop + 0.025)
        return time.perf_counter() - t0

    def query(
        self,
        question: str,
        prompt_template: str,
        context_id: int = 0,
        query_id: int = 0,
    ) -> AgentResponse:
        t0 = time.perf_counter()
        # No episodic context injected (pure parametric recall)
        prompt = prompt_template.format(question=question)
        input_len = count_tokens_fast(prompt)
        out, ttft_ms = self.generator.generate(prompt)
        return AgentResponse(
            output=out,
            input_len=input_len,
            output_len=count_tokens_fast(out),
            query_time_len=time.perf_counter() - t0,
            ttft_ms=ttft_ms,
            retrieved_count=0,
            active_lora_version="naive_sft_no_replay",
        )


# ---------------------------------------------------------------------------
# Runner Entrypoint
# ---------------------------------------------------------------------------

def build_generator(cfg: AppConfig, backend_override: str | None = None) -> BaseTextGenerator:
    backend = backend_override or cfg.model.backend
    if backend == "hf":
        return LocalHFGenerator(cfg)
    if backend == "mock":
        return MockRuleGenerator()
    if backend in ("openai", "vllm"):
        return OpenAICompatibleGenerator(
            model=cfg.model.base_model_name_or_path,
            api_base=cfg.model.api_base_url,
            api_key_env=cfg.model.api_key_env,
        )
    raise ValueError(f"Unsupported baseline backend '{backend}'. Use 'mock', 'openai', or 'vllm'.")


def run_all_baselines(
    cfg: AppConfig,
    source: str = "builtin_sample",
    backend: str = "mock",
    max_queries: int = 20,
    tasks: list[tuple[str, str]] | None = None,
) -> list[MABEvalSummary]:
    adapter = MABAdapter(cfg.project.third_party_mab_dir)
    task_list = tasks or [
        (cfg.eval_gate.mab_default_split, cfg.eval_gate.mab_default_sub_dataset),
        (cfg.eval_gate.mab_ttl_split, cfg.eval_gate.mab_ttl_sub_dataset),
    ]

    all_summaries: list[MABEvalSummary] = []
    for dataset, sub_dataset in task_list:
        logger.info("Loading MAB task %s / %s (source=%s)", dataset, sub_dataset, source)
        samples = adapter.load_samples(
            dataset=dataset,
            sub_dataset=sub_dataset,
            source=source,  # type: ignore[arg-type]
            max_contexts=1,
            max_queries_per_context=max_queries,
            seed=cfg.project.seed,
        )
        gen = build_generator(cfg, backend_override=backend)
        agents: list[BaseMemoryAgent] = [
            LongContextBaselineAgent(gen, context_limit=cfg.model.context_window_limit),
            PureRAGBaselineAgent(gen, top_k=cfg.memory_store.top_k),
        ]
        if backend == "mock":
            agents.append(NaiveSFTBaselineAgent(backend=backend))
        for agent in agents:
            logger.info("Evaluating %s on %s ...", agent.agent_name, sub_dataset)
            summary = adapter.evaluate_agent(agent, samples)
            all_summaries.append(summary)
            logger.info(
                "  -> %s | %s=%.2f%% | AvgPromptTokens=%.1f | AvgTTFT=%.2fms",
                summary.agent_name,
                summary.primary_metric_name,
                summary.primary_metric_score,
                summary.avg_prompt_tokens,
                summary.avg_ttft_ms,
            )

    return all_summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MemoryAgentBench baselines.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--source", type=str, default="builtin_sample", choices=["builtin_sample", "huggingface", "local"])
    parser.add_argument("--backend", type=str, default=None, choices=["hf", "mock", "openai", "vllm"])
    parser.add_argument("--max-queries", type=int, default=20)
    parser.add_argument("--output-dir", type=str, default="outputs")
    args = parser.parse_args()

    cfg = load_config(args.config)
    resolved_backend = args.backend or cfg.model.backend
    summaries = run_all_baselines(
        cfg=cfg,
        source=args.source,
        backend=resolved_backend,
        max_queries=args.max_queries,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    is_simulated = resolved_backend == "mock"
    json_payload: dict[str, Any] = {
        "backend": resolved_backend,
        "simulated": is_simulated,
        "source": args.source,
        "seed": cfg.project.seed,
        "summaries": [s.model_dump(exclude={"results"}) for s in summaries],
    }
    if is_simulated:
        json_payload["notice"] = "SIMULATED MOCK OUTPUT — NOT an experimental result"

    json_path = out_dir / "baselines_results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2)

    md_table = MABAdapter.format_comparison_markdown(summaries)
    md_path = out_dir / "baselines_summary.md"
    md_path.write_text(md_table + "\n", encoding="utf-8")

    print("\n=== MemoryAgentBench Baselines Summary ===\n")
    print(md_table)
    print(f"\nSaved JSON -> {json_path}")
    print(f"Saved Markdown -> {md_path}")


if __name__ == "__main__":
    main()
