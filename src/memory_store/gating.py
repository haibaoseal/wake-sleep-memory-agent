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

import re

from src.config import GatingConfig
from src.eval_gate.mab_adapter import count_tokens_fast
from src.memory_store.episodic_db import EpisodicMemoryDB
from src.memory_store.schema import MemoryRecord, MemoryStatus, RetrievedMemory

_QUERY_STOPWORDS = frozenset(
    {
        "what", "which", "who", "where", "when", "why", "how", "is", "are", "was", "were",
        "the", "a", "an", "of", "in", "on", "to", "for", "with", "by", "at", "from", "as",
        "did", "do", "does", "that", "this", "it", "its", "he", "she", "his", "her", "their",
        "location", "serve", "serves", "known", "associated", "about", "current", "latest",
    }
)

_RELATION_SYNONYMS: dict[str, set[str]] = {
    "spouse": {"married", "spouse", "wife", "husband"},
    "married": {"married", "spouse"},
    "pass": {"died", "death"},
    "away": {"died", "death"},
    "died": {"died", "death"},
    "death": {"died", "death"},
    "birthplace": {"born", "originated", "country", "city"},
    "origin": {"originated", "born", "country", "city"},
    "born": {"born", "originated"},
    "citizenship": {"citizen", "citizenship", "country"},
    "citizen": {"citizen", "citizenship"},
    "capital": {"capital"},
    "language": {"language", "speaks", "official"},
    "speak": {"speaks", "language"},
    "speaks": {"speaks", "language"},
    "sport": {"sport", "plays"},
    "position": {"position", "plays"},
    "continent": {"continent", "located"},
    "founder": {"founded", "founder"},
    "founded": {"founded", "founder"},
    "creator": {"created", "creator"},
    "created": {"created", "creator"},
    "author": {"author", "written", "wrote"},
    "director": {"director", "directed", "manager"},
    "manager": {"director", "manager"},
    "performer": {"performed", "performer"},
    "ceo": {"chief", "executive", "officer", "ceo"},
    "religion": {"religion", "affiliated"},
    "famous": {"famous", "work"},
    "work": {"worked", "works", "field", "famous"},
    "headquarters": {"headquarters", "located"},
    "educated": {"educated", "university", "univeristy"},
    "university": {"educated", "university", "univeristy"},
    "currency": {"currency"},
    "developer": {"developed", "developer"},
    "developed": {"developed", "developer"},
    "worked": {"worked", "works", "field"},
    "field": {"field", "works"},
    "region": {"region", "deployment"},
    "engine": {"engine", "storage"},
    "timeout": {"timeout"},
    "cipher": {"cipher", "encryption"},
    "budget": {"budget"},
}

_ENTITY_SPAN_RE = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9'\.\-]+(?:\s+(?:of|the|de|la|del|da|al|van|von|national|football|team|city|state|united|states|america|kingdom|[A-Z][A-Za-z0-9'\.\-]+)){0,5})\b"
)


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

        if self.config.max_graph_hops > 1:
            return self._expand_multihop_active_graph(
                query=query,
                initial_selected=selected,
                top_k=top_k,
                trigger_fallback=trigger_fallback,
            )

        return selected

    @staticmethod
    def _expand_query_cues(query: str) -> set[str]:
        toks = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if t not in _QUERY_STOPWORDS and len(t) > 1]
        cues = set(toks)
        for t in toks:
            cues.update(_RELATION_SYNONYMS.get(t, set()))
        return cues

    @staticmethod
    def _extract_query_entity_spans(query: str) -> list[str]:
        # Strip leading question word so "What" / "Which" / "In" doesn't pollute span extraction
        stripped = re.sub(
            r"^\s*(?:What|Which|Who|Where|When|In\s+which|At\s+which|For\s+which|On\s+which)\b\s*",
            "",
            query.strip(),
        )
        spans: list[str] = []
        seen: set[str] = set()
        for m in _ENTITY_SPAN_RE.finditer(stripped):
            s = m.group(0).strip(" .?,;:")
            # Drop trailing stopwords like "of" or "the"
            s = re.sub(r"\s+(?:of|the|in|on|for|at|by|to)$", "", s, flags=re.IGNORECASE).strip()
            if len(s) >= 3 and s.lower() not in _QUERY_STOPWORDS and s.lower() not in seen:
                seen.add(s.lower())
                spans.append(s)
                # Also extract tail entity after "of " (e.g., "CEO of Twitter" -> "Twitter")
                if " of " in s.lower():
                    tail = re.split(r"\bof\b", s, maxsplit=1, flags=re.IGNORECASE)[1].strip()
                    if len(tail) >= 3 and tail.lower() not in seen:
                        seen.add(tail.lower())
                        spans.append(tail)
        # Also include quoted spans (e.g., "Free as a Bird")
        for qm in re.finditer(r'"([^"]{3,60})"', query):
            qs = qm.group(1).strip()
            if qs.lower() not in seen:
                seen.add(qs.lower())
                spans.append(qs)
        # Prefer longer (more specific) spans first
        spans.sort(key=len, reverse=True)
        return spans[:8]

    def _expand_multihop_active_graph(
        self,
        query: str,
        initial_selected: list[RetrievedMemory],
        top_k: int,
        trigger_fallback: bool,
    ) -> list[RetrievedMemory]:
        """Follow ACTIVE entity-value bridges (never DEPRECATED) up to `max_graph_hops`."""
        allowed = (
            [MemoryStatus.ACTIVE, MemoryStatus.CONSOLIDATED]
            if (trigger_fallback or not self.config.filter_consolidated)
            else [MemoryStatus.ACTIVE]
        )
        cues = self._expand_query_cues(query)
        q_lower = query.lower()

        def _rel_score(rec: MemoryRecord) -> float:
            ek_toks = set(re.findall(r"[a-z0-9]+", rec.entity_key.lower()))
            overlap = len(ek_toks & cues)
            bonus = 2.0 if rec.entity_key and rec.entity_key in q_lower else 0.0
            return float(overlap) + bonus

        # Hop 1: Seed from exact SQLite entity-span anchors + vector hits
        hop1_candidates: dict[str, tuple[MemoryRecord, float]] = {}
        for span in self._extract_query_entity_spans(query):
            span_norm = re.sub(r"\s+", " ", re.sub(r"[^\w\s\-]", " ", span.lower())).strip()
            for rec in self.db.find_by_entity_mention(span, allowed_statuses=allowed, limit=12):
                # Prefer records where the span appears in entity_key (subject side)
                subj_bonus = 4.0 if span_norm in rec.entity_key else 0.5
                sc = subj_bonus + _rel_score(rec)
                prev = hop1_candidates.get(rec.memory_id)
                if prev is None or sc > prev[1]:
                    hop1_candidates[rec.memory_id] = (rec, sc)

        for item in initial_selected:
            sc = 1.5 * item.gated_score + _rel_score(item.record)
            prev = hop1_candidates.get(item.record.memory_id)
            if prev is None or sc > prev[1]:
                hop1_candidates[item.record.memory_id] = (item.record, sc)

        ranked_h1 = sorted(hop1_candidates.values(), key=lambda x: x[1], reverse=True)
        # Prefer exact entity-span anchors when found so noisy vector hits don't pollute Hop 1
        high_conf_h1 = [pair for pair in ranked_h1 if pair[1] >= 4.0]
        seed_h1 = high_conf_h1[:2] if high_conf_h1 else ranked_h1[:2]
        chain: list[RetrievedMemory] = []
        seen_ids: set[str] = set()
        frontier: list[MemoryRecord] = []

        for rec, sc in seed_h1:
            seen_ids.add(rec.memory_id)
            frontier.append(rec)
            chain.append(
                RetrievedMemory(
                    record=rec,
                    raw_score=sc,
                    gated_score=sc,
                    is_fallback=(rec.status == MemoryStatus.CONSOLIDATED),
                )
            )

        visited_bridges: set[str] = set()
        for _hop in range(2, self.config.max_graph_hops + 1):
            next_frontier: list[MemoryRecord] = []
            for parent in frontier:
                bridge = parent.fact_value.strip()
                bridge_norm = re.sub(r"\s+", " ", re.sub(r"[^\w\s\-]", " ", bridge.lower())).strip()
                if len(bridge_norm) < 2 or bridge_norm in visited_bridges:
                    continue
                visited_bridges.add(bridge_norm)
                outgoing: list[tuple[MemoryRecord, float]] = []
                for cand in self.db.find_by_entity_mention(bridge, allowed_statuses=allowed, limit=16):
                    if cand.memory_id in seen_ids:
                        continue
                    # Require bridge to appear in entity_key (subject side of next hop)
                    if bridge_norm not in cand.entity_key:
                        continue
                    outgoing.append((cand, 3.0 + _rel_score(cand)))
                outgoing.sort(key=lambda x: x[1], reverse=True)
                for cand, sc in outgoing[:2]:
                    seen_ids.add(cand.memory_id)
                    next_frontier.append(cand)
                    chain.append(
                        RetrievedMemory(
                            record=cand,
                            raw_score=sc,
                            gated_score=sc,
                            is_fallback=(cand.status == MemoryStatus.CONSOLIDATED),
                        )
                    )
            if not next_frontier:
                break
            frontier = next_frontier

        # Append any remaining initial vector hits up to max_items cap within token budget
        max_items = max(top_k, len(chain))
        combined = list(chain)
        for item in initial_selected:
            if item.record.memory_id not in seen_ids and len(combined) < max_items:
                seen_ids.add(item.record.memory_id)
                combined.append(item)

        final_sel: list[RetrievedMemory] = []
        used_tokens = 0
        for item in combined:
            toks = count_tokens_fast(item.record.content)
            if final_sel and used_tokens + toks > self.config.max_context_tokens:
                continue
            final_sel.append(item)
            used_tokens += toks
        return final_sel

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
