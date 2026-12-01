"""Unit tests for Milestone 1: MemoryAgentBench native adapter and baselines."""

from __future__ import annotations

from scripts.run_baselines import (
    run_all_baselines,
)
from src.config import load_config
from src.eval_gate.mab_adapter import AgentResponse, MABAdapter


def test_mab_official_templates_and_scoring() -> None:
    adapter = MABAdapter("third_party/MemoryAgentBench")

    cr_tmpl = adapter.get_prompt_template("factconsolidation_sh_6k", "query", "Long_context_agent")
    assert "Knowledge Pool" in cr_tmpl
    assert "{question}" in cr_tmpl

    ttl_tmpl = adapter.get_prompt_template("icl_banking77_5900shot_balance", "query", "rag")
    assert "numerical label" in ttl_tmpl
    assert "{question}" in ttl_tmpl

    # Test FactConsolidation substring_exact_match scoring via official post_process
    resp = AgentResponse(output="Answer: Sofia Alvarez", input_len=120, output_len=3)
    metrics, extra = adapter.score_prediction(resp, ["Sofia Alvarez"], "factconsolidation_sh_6k")
    assert metrics["substring_exact_match"] == 1.0
    assert metrics["exact_match"] == 1.0
    assert extra["parsed_output"] == "Sofia Alvarez"

    # Test Test-Time Learning (ICL) strict exact_match scoring
    icl_resp = AgentResponse(output="label: 34", input_len=80, output_len=2)
    icl_metrics, _ = adapter.score_prediction(icl_resp, ["34"], "icl_banking77_5900shot_balance")
    assert icl_metrics["substring_exact_match"] == 1.0


def test_baselines_end_to_end_conflict_resolution_and_ttl() -> None:
    cfg = load_config("configs/default.yaml")
    summaries = run_all_baselines(
        cfg=cfg,
        source="builtin_sample",
        backend="mock",
        max_queries=8,
    )
    # 2 tasks x 3 baselines = 6 summaries
    assert len(summaries) == 6

    cr_by_agent = {s.agent_name: s for s in summaries if s.dataset == "Conflict_Resolution"}
    assert set(cr_by_agent.keys()) == {
        "Long-Context Baseline",
        "Pure RAG Baseline",
        "Naive SFT Baseline (No Replay)",
    }

    lc = cr_by_agent["Long-Context Baseline"]
    rag = cr_by_agent["Pure RAG Baseline"]
    sft = cr_by_agent["Naive SFT Baseline (No Replay)"]

    # Long-Context must consume more prompt tokens than Pure RAG and Naive SFT
    assert lc.avg_prompt_tokens > rag.avg_prompt_tokens > sft.avg_prompt_tokens
    # These scores cover only the built-in mock fixture.
    assert lc.primary_metric_score == 100.0
    assert sft.primary_metric_score == 100.0

    # Markdown table formatting check
    md = MABAdapter.format_comparison_markdown(summaries)
    assert "| Long-Context Baseline |" in md
    assert "| Pure RAG Baseline |" in md
    assert "| Naive SFT Baseline (No Replay) |" in md


def test_official_banking_utterance_and_label_survive_chunk_boundaries():
    from src.eval_gate.mab_adapter import chunk_text_by_lines_or_tokens, context_records
    from src.wake_engine.trajectory_logger import TrajectoryLogger

    raw = "Can I order another card?\nlabel: 71\n\nCan I top up?\nlabel: 14"
    chunks = chunk_text_by_lines_or_tokens(raw, chunk_size_tokens=1)
    assert chunks == context_records(raw) == [
        "Can I order another card?\nlabel: 71", "Can I top up?\nlabel: 14"
    ]
    logger = TrajectoryLogger(None)
    assert [u.fact_value for chunk in chunks for u in logger.parse_chunk(chunk)] == ["71", "14"]
