"""MemoryAgentBench adapter, regression evaluation, and shadow promotion gate."""

from typing import Any

from src.eval_gate.mab_adapter import (
    AgentResponse,
    BaseMemoryAgent,
    MABAdapter,
    MABEvalSummary,
    MABSample,
)


# These modules depend on the wake engine, which also uses the MAB adapter.
def __getattr__(name: str) -> Any:
    if name in {"PromotionDecision", "ShadowPromoter"}:
        from . import promoter
        return getattr(promoter, name)
    if name in {"DEFAULT_REGRESSION_BENCHMARK", "RegressionEvalResult", "RegressionEvaluator"}:
        from . import regression_eval
        return getattr(regression_eval, name)
    raise AttributeError(name)


__all__ = [
    "AgentResponse",
    "BaseMemoryAgent",
    "DEFAULT_REGRESSION_BENCHMARK",
    "MABAdapter",
    "MABEvalSummary",
    "MABSample",
    "PromotionDecision",
    "RegressionEvalResult",
    "RegressionEvaluator",
    "ShadowPromoter",
]
