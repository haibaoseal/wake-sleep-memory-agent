"""Context-aware LLM structured memory extractor for natural bilingual conversations.

Handles multi-fact utterances, coreference resolution against active memories,
relative temporal/numeric updates, and explicit negation/cancellation actions
(`upsert` vs `deprecate`) without hardcoding dataset-specific regex templates.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel

from src.memory_store.episodic_db import EpisodicMemoryDB
from src.memory_store.schema import MemoryRecord, MemoryStatus


class DialogueMemoryOp(BaseModel):
    action: str = "upsert"  # upsert | deprecate
    entity_key: str
    fact_value: str = ""
    content: str = ""


class StructuredDialogueExtractor:
    """Extracts canonical memory upserts and deprecations from natural conversation turns."""

    _JSON_BLOCK_RE = re.compile(r"\[[\s\S]*\]|\{[\s\S]*\}")

    def __init__(self, backend: Any, max_context_memories: int = 20) -> None:
        self.backend = backend
        self.max_context_memories = max_context_memories

    def build_prompt(self, utterance: str, active_memories: list[MemoryRecord]) -> str:
        active_lines = [
            f"- key: {m.entity_key} | value: {m.fact_value or m.content}"
            for m in active_memories[: self.max_context_memories]
        ]
        ctx = "\n".join(active_lines) if active_lines else "(none)"
        return (
            "You are a memory state extractor for a bilingual (English/Chinese) AI assistant.\n"
            "Given the current active memories and a new conversational message, extract ALL factual "
            "updates, resolved coreferences, resolved relative time/number shifts, and explicit cancellations.\n"
            "Rules:\n"
            "1. Reuse an existing `entity_key` from Active Memories whenever the message updates or cancels it.\n"
            "2. If a message shifts a time or number relative to Active Memories (e.g. Wednesday delayed 2 days -> Friday), "
            "compute the resolved final `fact_value`.\n"
            "3. If a message cancels/stops/deprecates something (e.g. 'no longer used', '不用了', '取消了'), set `action` to `deprecate` "
            "and write a clear `content` stating it is deprecated/unused.\n"
            "4. Output ONLY a valid JSON array of objects with keys: "
            "`action` ('upsert' or 'deprecate'), `entity_key`, `fact_value`, `content`.\n\n"
            f"Active Memories:\n{ctx}\n\n"
            f"New Message:\n{utterance}\n\n"
            "JSON:"
        )

    @classmethod
    def parse_ops(cls, raw_output: str) -> list[DialogueMemoryOp]:
        text = raw_output.strip()
        if "```" in text:
            text = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()
        m = cls._JSON_BLOCK_RE.search(text)
        if not m:
            return []
        try:
            parsed = json.loads(m.group(0))
        except Exception:
            return []
        items = parsed if isinstance(parsed, list) else [parsed]
        ops: list[DialogueMemoryOp] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            ekey = str(item.get("entity_key", "")).strip().lower()
            val = str(item.get("fact_value", "")).strip()
            content = str(item.get("content", "")).strip()
            action = str(item.get("action", "upsert")).strip().lower()
            if action not in {"upsert", "deprecate"}:
                action = "upsert"
            if not ekey:
                continue
            if not content:
                content = f"{ekey}: {val}" if val else f"{ekey} ({action})"
            ops.append(
                DialogueMemoryOp(
                    action=action,
                    entity_key=ekey,
                    fact_value=val,
                    content=content,
                )
            )
        return ops

    def extract_and_apply(
        self,
        db: EpisodicMemoryDB,
        utterance: str,
        source: str = "dialogue_llm_extractor",
        consolidation_cycle: int = 0,
    ) -> tuple[list[MemoryRecord], list[str], list[DialogueMemoryOp]]:
        active = db.list_memories(status=MemoryStatus.ACTIVE, limit=self.max_context_memories)
        prompt = self.build_prompt(utterance, active)
        raw, _, _ = self.backend.generate(prompt, max_new_tokens=220)
        ops = self.parse_ops(raw)

        inserted: list[MemoryRecord] = []
        deprecated: list[str] = []
        if not ops:
            # Safe fallback: never lose user message if JSON extraction fails
            fallback_key = re.sub(r"\s+", " ", utterance[:64].strip().lower()) or "dialogue_note"
            rec, dep = db.upsert_memory(
                entity_key=fallback_key,
                content=utterance.strip(),
                fact_value="",
                source=f"{source}:fallback",
                consolidation_cycle=consolidation_cycle,
            )
            return [rec], dep, []

        for op in ops:
            if op.action == "deprecate":
                dep_ids = db.deprecate_by_entity_key(
                    op.entity_key,
                    reason="dialogue_negation",
                    consolidation_cycle=consolidation_cycle,
                )
                deprecated.extend(dep_ids)
                # Also store a concise active deprecation note so queries asking "is X still used?"
                # retrieve the explicit cancellation instead of hallucinating or returning stale facts.
                rec, extra_dep = db.upsert_memory(
                    entity_key=op.entity_key,
                    content=op.content,
                    fact_value=op.fact_value or "deprecated",
                    source=source,
                    metadata={"action": "deprecate", "raw_utterance": utterance},
                    consolidation_cycle=consolidation_cycle,
                )
                inserted.append(rec)
                deprecated.extend(extra_dep)
            else:
                rec, dep_ids = db.upsert_memory(
                    entity_key=op.entity_key,
                    content=op.content,
                    fact_value=op.fact_value,
                    source=source,
                    metadata={"action": "upsert", "raw_utterance": utterance},
                    consolidation_cycle=consolidation_cycle,
                )
                inserted.append(rec)
                deprecated.extend(dep_ids)
        return inserted, deprecated, ops
