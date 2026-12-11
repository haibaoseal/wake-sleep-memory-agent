"""Shadow evaluation gate & LoRA promoter with statistical hypothesis testing.

Supports two gate modes (configurable via `EvalGateConfig.gate_mode`):
1. `statistical` (default):
   - Evaluates internalization strictly on HELD-OUT question templates
     (`DataSynthesizer.synthesize_held_out_batch`, guaranteed disjoint from train).
   - Computes paired bootstrap (>=1000 resamples) + exact McNemar test on
     identical pre/post item sets.
   - Approves ONLY when:
     a) Internalization gain one-sided 95% lower bound > 0.0 (and point gain > threshold)
     b) General regression drop one-sided 95% upper bound < `max_general_regression_drop`
2. `legacy`:
   - Preserves original point-threshold comparison for backward compatibility.
"""

from __future__ import annotations

import logging
from threading import Event
from typing import Any

from pydantic import BaseModel, Field

from src.config import EvalGateConfig
from src.eval_gate.mab_adapter import MABAdapter
from src.eval_gate.regression_eval import RegressionEvaluator
from src.eval_gate.stats import PairedBootstrapResult, paired_bootstrap_ci
from src.memory_store.schema import MemoryRecord, MemoryStatus
from src.sleep_worker.data_synthesizer import DataSynthesizer
from src.sleep_worker.lora_consolidator import LoRATrainingResult
from src.wake_engine.agent import MockLoRABackend, WakeSleepMemoryAgent

logger = logging.getLogger(__name__)


class PromotionDecision(BaseModel):
    """Structured shadow evaluation report and promotion/rollback decision."""

    cycle: int
    candidate_version: str
    promoted: bool
    reason: str
    gate_mode: str = "statistical"
    pre_no_context_acc: float
    post_no_context_acc: float
    internalization_gain: float
    internalization_n: int = 0
    internalization_ci_95: tuple[float, float] = (0.0, 0.0)
    internalization_lower_95: float = 0.0
    pre_general_acc: float
    post_general_acc: float
    general_regression_drop: float
    regression_n: int = 0
    regression_eval_items: int = 0
    regression_dataset: str = ""
    regression_dataset_sha256: str = ""
    min_internalization_gain_threshold: float = 0.05
    max_general_regression_drop_threshold: float = 0.015
    regression_drop_upper_95: float = 0.0
    regression_mcnemar_p: float = 1.0
    promoted_memory_ids: list[str] = Field(default_factory=list)
    unconsolidated_memory_ids: list[str] = Field(default_factory=list)
    rolled_back: bool = False


class ShadowPromoter:
    """Evaluates candidate Sleep LoRA checkpoints before allowing online promotion."""

    def __init__(
        self,
        eval_config: EvalGateConfig | None = None,
        mab_adapter: MABAdapter | None = None,
        regression_evaluator: RegressionEvaluator | None = None,
    ) -> None:
        self.config = eval_config or EvalGateConfig()
        self.mab_adapter = mab_adapter or MABAdapter()
        self.regression_evaluator = regression_evaluator or RegressionEvaluator()
        self.synthesizer = DataSynthesizer()
        self._cumulative_mock_drift: float = 0.0
        self.history: list[PromotionDecision] = []

    def _eval_no_context_internalization_detailed(
        self,
        backend: Any,
        memories: list[MemoryRecord],
        sub_dataset: str = "factconsolidation_sh_6k",
    ) -> tuple[float, list[int], dict[str, float]]:
        """Evaluate zero-retrieval held-out accuracy overall and per memory_id."""
        held_out = self.synthesizer.synthesize_held_out_batch(memories)
        if not held_out:
            return 0.0, [], {}

        tmpl = self.mab_adapter.get_prompt_template(sub_dataset, "query", "rag")
        per_item: list[int] = []
        per_mem_hits: dict[str, list[int]] = {}
        for ex in held_out:
            question = ex.input if ex.entity_key.startswith("icl:") else ex.instruction
            prompt = tmpl.format(question=question)
            pred, _, _ = backend.generate(prompt, max_new_tokens=32)
            scores, _ = self.mab_adapter.score_prediction(
                {"output": pred, "input_len": 1, "output_len": 1},
                [ex.output],
                sub_dataset,
            )
            hit = int(
                scores.get("substring_exact_match", 0.0) >= 1.0
                or scores.get("exact_match", 0.0) >= 1.0
            )
            per_item.append(hit)
            per_mem_hits.setdefault(ex.source_memory_id, []).append(hit)
        per_mem_acc = {
            mid: sum(vals) / len(vals) for mid, vals in per_mem_hits.items() if vals
        }
        return round(sum(per_item) / len(per_item), 4), per_item, per_mem_acc

    def _eval_no_context_internalization(
        self,
        backend: Any,
        memories: list[MemoryRecord],
        sub_dataset: str = "factconsolidation_sh_6k",
    ) -> tuple[float, list[int]]:
        """Evaluate accuracy on HELD-OUT templates with ZERO episodic context injected."""
        acc, per_item, _ = self._eval_no_context_internalization_detailed(
            backend, memories, sub_dataset=sub_dataset
        )
        return acc, per_item

    def evaluate_and_promote(
        self,
        agent: WakeSleepMemoryAgent,
        candidate: LoRATrainingResult,
        target_memories: list[MemoryRecord],
        sub_dataset: str = "factconsolidation_sh_6k",
        bypass_gate: bool = False,
        precomputed_base_regression: Any | None = None,
        expected_generation: int | None = None,
        cancel_event: Event | None = None,
    ) -> PromotionDecision:
        """Run shadow evaluation on `candidate`; promote or roll back."""
        serving_backend = agent.backend
        pre_no_ctx, pre_int_scores = self._eval_no_context_internalization(
            serving_backend, target_memories, sub_dataset=sub_dataset
        )
        if precomputed_base_regression is not None:
            pre_gen_res = precomputed_base_regression
        else:
            pre_gen_res = self.regression_evaluator.evaluate(
                serving_backend, simulated_drift=self._cumulative_mock_drift
            )
        pre_gen = pre_gen_res.overall_accuracy

        shadow_backend = serving_backend.for_evaluation()
        promoted_flag = False
        promoted_ids: list[str] = []
        try:
            shadow_backend.hot_swap_lora(
                version=candidate.version,
                adapter_path=candidate.adapter_path,
                learned_knowledge=candidate.learned_knowledge,
            )
            candidate_drift = 0.0
            if isinstance(shadow_backend, MockLoRABackend):
                candidate_drift = self._cumulative_mock_drift + candidate.estimated_forgetting_drift

            post_no_ctx, post_int_scores, post_per_mem_acc = (
                self._eval_no_context_internalization_detailed(
                    shadow_backend, target_memories, sub_dataset=sub_dataset
                )
            )
            post_gen_res = self.regression_evaluator.evaluate(
                shadow_backend, simulated_drift=candidate_drift
            )
            post_gen = post_gen_res.overall_accuracy

            gain = round(post_no_ctx - pre_no_ctx, 4)
            gen_drop = round(max(0.0, pre_gen - post_gen), 4)

            int_boot: PairedBootstrapResult = paired_bootstrap_ci(
                pre_int_scores,
                post_int_scores,
                n_resamples=self.config.bootstrap_resamples,
            )
            reg_boot: PairedBootstrapResult = paired_bootstrap_ci(
                pre_gen_res.per_item_scores,
                post_gen_res.per_item_scores,
                n_resamples=self.config.bootstrap_resamples,
            )

            if self.config.gate_mode == "statistical":
                gain_ok = (int_boot.one_sided_lower_95 > 0.0) and (
                    gain > self.config.min_internalization_gain
                )
                # For small-sample mock/unit runs where discrete rounding can match point drop,
                # check bootstrap upper bound strictly against max_general_regression_drop.
                regression_ok = reg_boot.drop_upper_95 < self.config.max_general_regression_drop
            else:
                gain_ok = gain > self.config.min_internalization_gain
                regression_ok = gen_drop < self.config.max_general_regression_drop

            unconsolidated_ids: list[str] = []
            cancelled = False
            generation_drifted = False
            current_generation = 0
            with agent.state_lock:
                cancelled = bool(cancel_event is not None and cancel_event.is_set())
                current_generation = agent.db.serving_generation()
                generation_drifted = (
                    expected_generation is not None
                    and current_generation != expected_generation
                )
                stale_targets = any(
                    (record := agent.db.get_memory(mid)) is None
                    or record.status != MemoryStatus.ACTIVE
                    for mid in candidate.trained_memory_ids
                )
                superseded = (agent.backend is not serving_backend) or generation_drifted
                should_promote = (bypass_gate or (gain_ok and regression_ok)) and not (
                    stale_targets or superseded or cancelled
                )
                if generation_drifted:
                    agent.db.audit.append(
                        event_type="sleep.stale_generation_aborted",
                        entity_id=candidate.version,
                        actor="shadow_promoter",
                        payload={
                            "expected_generation": expected_generation,
                            "current_generation": current_generation,
                            "active_version": agent.backend.active_lora_version,
                        },
                    )
                if cancelled:
                    agent.db.audit.append(
                        event_type="sleep.job_cancelled_before_publish",
                        entity_id=candidate.version,
                        actor="shadow_promoter",
                        payload={"active_version": agent.backend.active_lora_version},
                    )
                if should_promote:
                    serving_meta = None
                    if not isinstance(shadow_backend, MockLoRABackend):
                        serving_meta = (
                            candidate.version,
                            candidate.adapter_path,
                            agent.config.model.base_model_name_or_path,
                        )
                    if self.config.selective_consolidation and post_per_mem_acc:
                        eligible_ids = [
                            mid
                            for mid in candidate.trained_memory_ids
                            if post_per_mem_acc.get(mid, 0.0)
                            >= self.config.min_per_memory_consolidation_acc
                        ]
                        unconsolidated_ids = [
                            mid
                            for mid in candidate.trained_memory_ids
                            if mid not in set(eligible_ids)
                        ]
                    else:
                        eligible_ids = list(candidate.trained_memory_ids)
                    promoted_ids = agent.db.mark_consolidated(
                        eligible_ids,
                        cycle=candidate.cycle,
                        reason=f"shadow_gate_promoted:{candidate.version}",
                        adapter=serving_meta,
                    )
                    agent.backend = shadow_backend
                    agent.current_cycle = candidate.cycle
                    promoted_flag = True
        finally:
            if not promoted_flag and hasattr(shadow_backend, "cleanup"):
                shadow_backend.cleanup()

        ds_path = getattr(self.regression_evaluator, "dataset_path", "builtin")
        ds_sha = getattr(self.regression_evaluator, "dataset_sha256", "")
        actual_reg_items = int(post_gen_res.num_samples)

        stats_summary = (
            f"mode={self.config.gate_mode}, "
            f"dataset={ds_path}(sha256={ds_sha[:12]}, n={actual_reg_items}), "
            f"thresholds=(min_gain>{self.config.min_internalization_gain:.2%}, "
            f"max_drop<{self.config.max_general_regression_drop:.2%}), "
            f"int_gain={gain:+.2%} (95%CI [{int_boot.ci_95_low:+.2%},{int_boot.ci_95_high:+.2%}], "
            f"lower95={int_boot.one_sided_lower_95:+.2%}, n={int_boot.n}), "
            f"reg_drop={gen_drop:.2%} (upper95={reg_boot.drop_upper_95:.2%}, "
            f"mcnemar_p={reg_boot.mcnemar_p:.4f}, n={reg_boot.n})"
        )

        if should_promote:
            self._cumulative_mock_drift = candidate_drift
            reason = (
                f"bypass_gate_ablation_promoted ({stats_summary})"
                if bypass_gate and not (gain_ok and regression_ok)
                else f"PASSED gate: {stats_summary}"
            )
            decision = PromotionDecision(
                cycle=candidate.cycle,
                candidate_version=candidate.version,
                promoted=True,
                reason=reason,
                gate_mode=self.config.gate_mode,
                pre_no_context_acc=pre_no_ctx,
                post_no_context_acc=post_no_ctx,
                internalization_gain=gain,
                internalization_n=int_boot.n,
                internalization_ci_95=(int_boot.ci_95_low, int_boot.ci_95_high),
                internalization_lower_95=int_boot.one_sided_lower_95,
                pre_general_acc=pre_gen,
                post_general_acc=post_gen,
                general_regression_drop=gen_drop,
                regression_n=reg_boot.n,
                regression_eval_items=actual_reg_items,
                regression_dataset=ds_path,
                regression_dataset_sha256=ds_sha,
                min_internalization_gain_threshold=self.config.min_internalization_gain,
                max_general_regression_drop_threshold=self.config.max_general_regression_drop,
                regression_drop_upper_95=reg_boot.drop_upper_95,
                regression_mcnemar_p=reg_boot.mcnemar_p,
                promoted_memory_ids=promoted_ids,
                unconsolidated_memory_ids=unconsolidated_ids,
                rolled_back=False,
            )
            logger.info("[Cycle %d] PROMOTED %s: %s", candidate.cycle, candidate.version, reason)
        else:
            reasons: list[str] = []
            if cancelled:
                reasons.append("sleep job cancelled before publication")
            if generation_drifted:
                reasons.append(
                    f"serving generation drifted during sleep "
                    f"(expected={expected_generation}, current={current_generation})"
                )
            elif superseded:
                reasons.append("serving adapter changed during evaluation")
            if stale_targets:
                reasons.append("training memories changed during evaluation")
            if not gain_ok:
                reasons.append(
                    f"internalization failed (lower95={int_boot.one_sided_lower_95:+.2%}, gain={gain:+.2%})"
                )
            if not regression_ok:
                reasons.append(
                    f"regression failed (drop_upper95={reg_boot.drop_upper_95:.2%} >= {self.config.max_general_regression_drop:.2%})"
                )
            reason = f"ROLLED BACK ({stats_summary}): " + "; ".join(reasons)
            decision = PromotionDecision(
                cycle=candidate.cycle,
                candidate_version=candidate.version,
                promoted=False,
                reason=reason,
                gate_mode=self.config.gate_mode,
                pre_no_context_acc=pre_no_ctx,
                post_no_context_acc=post_no_ctx,
                internalization_gain=gain,
                internalization_n=int_boot.n,
                internalization_ci_95=(int_boot.ci_95_low, int_boot.ci_95_high),
                internalization_lower_95=int_boot.one_sided_lower_95,
                pre_general_acc=pre_gen,
                post_general_acc=post_gen,
                general_regression_drop=gen_drop,
                regression_n=reg_boot.n,
                regression_eval_items=actual_reg_items,
                regression_dataset=ds_path,
                regression_dataset_sha256=ds_sha,
                min_internalization_gain_threshold=self.config.min_internalization_gain,
                max_general_regression_drop_threshold=self.config.max_general_regression_drop,
                regression_drop_upper_95=reg_boot.drop_upper_95,
                regression_mcnemar_p=reg_boot.mcnemar_p,
                promoted_memory_ids=[],
                rolled_back=True,
            )
            logger.warning("[Cycle %d] %s", candidate.cycle, reason)

        self.history.append(decision)
        return decision
