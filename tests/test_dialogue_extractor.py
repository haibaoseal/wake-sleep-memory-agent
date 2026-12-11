"""Unit tests for StructuredDialogueExtractor (coreference, temporal shift, negation, fallback)."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import MemoryStoreConfig
from src.memory_store.episodic_db import EpisodicMemoryDB
from src.memory_store.schema import MemoryStatus
from src.wake_engine.dialogue_extractor import StructuredDialogueExtractor


class _StubLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    def generate(self, prompt: str, max_new_tokens: int = 220) -> tuple[str, float, float]:
        _ = prompt, max_new_tokens
        return self._responses.pop(0), 0.95, 5.0


def test_dialogue_extractor_handles_multifact_temporal_and_negation(tmp_path: Path) -> None:
    db = EpisodicMemoryDB(
        MemoryStoreConfig(sqlite_path=str(tmp_path / "dlg.db"), qdrant_mode="memory")
    )
    try:
        turn1_ops = json.dumps(
            [
                {"action": "upsert", "entity_key": "项目验收时间", "fact_value": "周三", "content": "项目验收时间为周三"},
                {"action": "upsert", "entity_key": "测试环境", "fact_value": "staging-01", "content": "当前测试环境为 staging-01"},
            ],
            ensure_ascii=False,
        )
        turn2_ops = json.dumps(
            [
                {"action": "upsert", "entity_key": "项目验收时间", "fact_value": "周五", "content": "项目验收时间推迟两天改为周五"},
                {"action": "deprecate", "entity_key": "测试环境", "fact_value": "已停用", "content": "之前的测试环境 staging-01 已停用不用了"},
            ],
            ensure_ascii=False,
        )
        ext = StructuredDialogueExtractor(_StubLLM([turn1_ops, turn2_ops]))
        ins1, dep1, _ = ext.extract_and_apply(db, "项目定在周三验收，测试环境先用 staging-01。")
        assert len(ins1) == 2 and not dep1

        ins2, dep2, ops2 = ext.extract_and_apply(
            db, "上次说项目周三验收，后来客户临时改了，推迟两天。对了，之前那个测试环境也不用了。"
        )
        assert len(ops2) == 2
        assert len(ins2) == 2
        assert len(dep2) >= 2
        active = {m.entity_key: m.fact_value for m in db.list_memories(status=MemoryStatus.ACTIVE)}
        assert active["项目验收时间"] == "周五"
        assert active["测试环境"] == "已停用"
        assert db.count_by_status()["deprecated"] >= 2
    finally:
        db.close()


def test_dialogue_extractor_falls_back_gracefully_on_bad_json(tmp_path: Path) -> None:
    db = EpisodicMemoryDB(
        MemoryStoreConfig(sqlite_path=str(tmp_path / "dlg2.db"), qdrant_mode="memory")
    )
    try:
        ext = StructuredDialogueExtractor(_StubLLM(["not valid json at all"]))
        ins, dep, ops = ext.extract_and_apply(db, "Remember to ping Alice before release.")
        assert not ops
        assert len(ins) == 1
        assert not dep
    finally:
        db.close()
