"""Tests for general SPO conflict parsing and Active-Graph multi-hop traversal."""

from __future__ import annotations

from src.config import AppConfig
from src.memory_store.schema import MemoryStatus
from src.wake_engine.agent import MockLoRABackend, WakeSleepMemoryAgent


def test_multihop_active_graph_follows_updated_chain_and_ignores_deprecated() -> None:
    cfg = AppConfig()
    cfg.memory_store.sqlite_path = ":memory:"
    cfg.memory_store.qdrant_mode = "memory"
    cfg.gating.max_graph_hops = 3

    agent = WakeSleepMemoryAgent(config=cfg, backend=MockLoRABackend())
    try:
        chunk = "\n".join(
            [
                "10. The author of Our Mutual Friend is Charles Dickens.",
                "11. Charles Dickens is married to Catherine Dickens.",
                "12. Catherine Dickens is a citizen of United Kingdom.",
                "13. Charles Darwin is married to Emma Darwin.",
                "14. Emma Darwin is a citizen of Belgium.",
                # Conflict override: author updated from Charles Dickens -> Charles Darwin
                "20. The author of Our Mutual Friend is Charles Darwin.",
                # Ensure different predicates on the same subject do NOT deprecate each other
                "21. Charles Darwin died in the city of Downe.",
            ]
        )
        agent.memorize(chunk, chunk_idx=0)

        # Old author record must be DEPRECATED; Charles Darwin's marriage and death must BOTH be ACTIVE
        active = agent.db.list_memories(status=MemoryStatus.ACTIVE)
        dep = agent.db.list_memories(status=MemoryStatus.DEPRECATED)
        assert any("Charles Dickens" in r.content and "Our Mutual Friend" in r.content for r in dep)
        assert any("married to Emma Darwin" in r.content for r in active)
        assert any("died in the city of Downe" in r.content for r in active)

        hits = agent.gate.retrieve(
            "What is the country of citizenship of the spouse of the author of Our Mutual Friend?",
            top_k=3,
        )
        contents = "\n".join(h.record.content for h in hits)
        assert "Charles Darwin" in contents
        assert "Emma Darwin" in contents
        assert "Belgium" in contents
        assert "Charles Dickens" not in contents
    finally:
        agent.db.close()
