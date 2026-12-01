"""Tests for multilingual free-text conflict extraction and discourse coreference."""

from __future__ import annotations

from src.config import MemoryStoreConfig
from src.memory_store.episodic_db import EpisodicMemoryDB
from src.memory_store.schema import MemoryStatus
from src.wake_engine.trajectory_logger import TrajectoryLogger


def _make_logger() -> tuple[EpisodicMemoryDB, TrajectoryLogger]:
    db = EpisodicMemoryDB(MemoryStoreConfig(sqlite_path=":memory:", qdrant_mode="memory"))
    return db, TrajectoryLogger(db)


def test_en_coreference_and_negation_deprecates_stale_turns() -> None:
    db, logger = _make_logger()
    try:
        logger.ingest_chunk("Team note: we set up Demo Proxy with cache mode = LRU.")
        logger.ingest_chunk(
            "Quick update on it: that service moved its cache mode to LFU last sprint."
        )
        _, dep = logger.ingest_chunk(
            "Correction — Demo Proxy is no longer using LFU for cache mode; "
            "we switched it to TinyLFU today."
        )
        assert len(dep) == 1
        active = db.list_memories(status=MemoryStatus.ACTIVE)
        deprecated = db.list_memories(status=MemoryStatus.DEPRECATED)
        assert len(active) == 1
        assert len(deprecated) == 2
        assert active[0].fact_value == "TinyLFU"
        assert "LFU" not in active[0].content.replace("TinyLFU", "")
    finally:
        db.close()


def test_zh_coreference_and_negation_deprecates_stale_turns() -> None:
    db, logger = _make_logger()
    try:
        logger.ingest_chunk("会议纪要：示例网关的路由策略最初定为轮询。")
        logger.ingest_chunk("补充一下，刚才提到的该服务把路由策略临时改成了加权。")
        _, dep = logger.ingest_chunk(
            "最新更正：示例网关不再使用加权作为路由策略，它现在已正式切换为一致性哈希。"
        )
        assert len(dep) == 1
        active = db.list_memories(status=MemoryStatus.ACTIVE)
        assert len(active) == 1
        assert active[0].fact_value == "一致性哈希"
    finally:
        db.close()


def test_bilingual_code_switched_conflict_override() -> None:
    db, logger = _make_logger()
    try:
        logger.ingest_chunk("最初配置里 Demo Worker 的并发数写的是 16。")
        _, dep = logger.ingest_chunk(
            "Note: we are no longer keeping 16 on it — Demo Worker 的并发数已统一更新为 64。"
        )
        assert len(dep) == 1
        active = db.list_memories(status=MemoryStatus.ACTIVE)
        assert len(active) == 1
        assert active[0].fact_value == "64"
    finally:
        db.close()
