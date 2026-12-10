"""Retrieval gating for context slimming and anti-duplication.

Core behavior:
- Default online wake path: filter out `consolidated` and `deprecated` memories,
  retrieving only `active` episodic memories so prompt tokens and TTFT shrink as
  knowledge is internalized into LoRA weights.
- Uncertainty / cross-validation fallback: when the model signals low confidence
  (< `uncertainty_fallback_threshold`) or explicit cross-check is requested,
  allow `consolidated` memories as a penalized fallback while STILL strictly
  blocking `deprecated` memories.
"""

from __future__ import annotations

from src.config import GatingConfig
from src.eval_gate.mab_adapter import count_tokens_fast
from src.memory_store.episodic_db import EpisodicMemoryDB
from src.memory_store.schema import MemoryStatus, RetrievedMemory


class RetrievalGate:
    """Controls which episodic memories enter the online prompt window."""

    def __init__(
        self,
        db: EpisodicMemoryDB,
        config: GatingConfig | None = None,
    ) -> None:
        self.db = db
        self.config = config or GatingConfig()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        model_confidence: float = 1.0,
        allow_consolidated_fallback: bool = False,
    ) -> list[RetrievedMemory]:
        """Retrieve gated memories under token budget.

        Args:
            query: User query text.
            top_k: Maximum number of candidate records to fetch.
            model_confidence: Estimated confidence [0, 1] of the parametric model.
            allow_consolidated_fallback: Explicitly enable consolidated recall.
        """
        trigger_fallback = allow_consolidated_fallback or (
            model_confidence < self.config.uncertainty_fallback_threshold
        )

        # Search across ACTIVE + CONSOLIDATED (never DEPRECATED) so when a query
        # specifically matches a verified CONSOLIDATED fact better than any ACTIVE
        # fact, we slim the prompt to zero tokens instead of injecting unrelated
        # ACTIVE memories.
        raw_hits = self.db.search(
            query=query,
            top_k=top_k * 2,
            allowed_statuses=[MemoryStatus.ACTIVE, MemoryStatus.CONSOLIDATED],
        )

        if self.config.filter_consolidated and not trigger_fallback:
            best_cons = max(
                (s for r, s in raw_hits if r.status == MemoryStatus.CONSOLIDATED),
                default=0.0,
            )
            best_active = max(
                (s for r, s in raw_hits if r.status == MemoryStatus.ACTIVE),
                default=0.0,
            )
            if best_cons > 0.2 and best_cons > best_active + 0.05:
                return []

        gated: list[RetrievedMemory] = []
        for rec, raw_score in raw_hits:
            if rec.status == MemoryStatus.DEPRECATED:
                continue
            is_consolidated = rec.status == MemoryStatus.CONSOLIDATED
            if is_consolidated and self.config.filter_consolidated and not trigger_fallback:
                continue

            penalty = self.config.consolidated_score_penalty if is_consolidated else 0.0
            gated_score = max(0.0, raw_score - penalty)
            if self.config.min_retrieval_score > 0.0 and raw_score < self.config.min_retrieval_score:
                continue
            gated.append(
                RetrievedMemory(
                    record=rec,
                    raw_score=raw_score,
                    gated_score=gated_score,
                    is_fallback=is_consolidated,
                )
            )

        gated.sort(key=lambda item: (item.gated_score, item.record.timestamp), reverse=True)

        # Enforce prompt token budget & top_k cap
        selected: list[RetrievedMemory] = []
        used_tokens = 0
        for item in gated:
            if len(selected) >= top_k:
                break
            toks = count_tokens_fast(item.record.content)
            if selected and used_tokens + toks > self.config.max_context_tokens:
                continue
            selected.append(item)
            used_tokens += toks

        return selected

    @staticmethod
    def format_context(retrieved: list[RetrievedMemory]) -> str:
        """Render gated memories into a compact prompt block."""
        if not retrieved:
            return ""
        lines: list[str] = []
        for item in retrieved:
            tag = "[FALLBACK-CONSOLIDATED]" if item.is_fallback else "[ACTIVE]"
            lines.append(f"{tag} {item.record.content}")
        return "\n".join(lines)
