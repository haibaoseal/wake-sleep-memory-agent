"""Pydantic schemas for the Wake-Sleep episodic memory state machine."""

from __future__ import annotations

import time
import uuid
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class MemoryStatus(str, Enum):
    """Lifecycle status of an episodic memory record."""

    ACTIVE = "active"
    CONSOLIDATED = "consolidated"
    DEPRECATED = "deprecated"


class MemoryRecord(BaseModel):
    """Canonical episodic memory record stored in SQLite + Qdrant.

    Required fields:
        memory_id, entity_key, content, status, consolidation_cycle, timestamp
    """

    memory_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    entity_key: str
    content: str
    status: MemoryStatus = MemoryStatus.ACTIVE
    consolidation_cycle: int = 0
    timestamp: float = Field(default_factory=time.time)
    conflict_group: str = ""
    fact_value: str = ""
    source: str = "wake_interaction"
    metadata: dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        if not self.conflict_group:
            self.conflict_group = self.entity_key


class RetrievedMemory(BaseModel):
    """Scored memory returned by vector search and processed by RetrievalGate."""

    record: MemoryRecord
    raw_score: float
    gated_score: float
    is_fallback: bool = False


class StateTransitionLog(BaseModel):
    """Audit trail entry for memory lifecycle state transitions."""

    memory_id: str
    entity_key: str
    old_status: str
    new_status: str
    reason: str
    cycle: int = 0
    timestamp: float = Field(default_factory=time.time)
