"""Unit tests for Milestone 4: FastAPI service endpoints and chart generation."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from scripts.plot_metrics import generate_plots
from src.api.server import create_app
from src.config import AppConfig


def test_fastapi_wake_sleep_lifecycle(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.memory_store.sqlite_path = ":memory:"
    cfg.memory_store.qdrant_mode = "memory"
    cfg.memory_store.embedding_dim = 128
    cfg.sleep_worker.lora.output_dir = str(tmp_path / "adapters")

    app = create_app(cfg)
    client = TestClient(app)

    assert client.post("/sleep/trigger", json={}).status_code == 409
    assert app.state.service.sleep_cycle_counter == 0
    # 1. Health check
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["active_lora_version"] == "base"

    # 2. Ingest initial fact + conflict override
    r1 = client.post(
        "/wake/ingest",
        json={"text": "1. The default timeout for Gateway Alpha is 30 seconds."},
    )
    assert r1.status_code == 200
    assert r1.json()["status_counts"]["active"] == 1

    r2 = client.post(
        "/wake/ingest",
        json={"text": "11. The default timeout for Gateway Alpha is 90 seconds."},
    )
    assert r2.status_code == 200
    assert len(r2.json()["deprecated_ids"]) == 1
    assert r2.json()["status_counts"] == {"active": 1, "consolidated": 0, "deprecated": 1}

    # 3. Online query returns latest rule
    q1 = client.post(
        "/wake/query",
        json={"question": "What is the default timeout for Gateway Alpha?"},
    )
    assert q1.status_code == 200
    assert "90 seconds" in q1.json()["answer"]
    assert q1.json()["retrieved_count"] == 1
    tokens_before_sleep = q1.json()["input_len"]

    # Another worker holds the sleep slot. The API must still serve wake queries.
    with app.state.service._sleep_lock:
        assert client.post("/sleep/trigger", json={}).status_code == 409
        assert client.post("/wake/query", json={"question": "What is the timeout?"}).status_code == 200
    assert app.state.service.sleep_cycle_counter == 0
    assert client.post("/sleep/trigger", json={"replay_ratio": -1}).status_code == 422

    # 4. Trigger Sleep with 0:1 no-replay -> Shadow Gate MUST roll back
    s_bad = client.post("/sleep/trigger", json={"replay_ratio": 0.0})
    assert s_bad.status_code == 200
    assert s_bad.json()["decision"]["promoted"] is False
    assert s_bad.json()["decision"]["rolled_back"] is True
    assert s_bad.json()["active_lora_version"] == "base"

    # 5. Trigger Sleep with 1:3 replay -> Shadow Gate MUST promote
    s_good = client.post("/sleep/trigger", json={"replay_ratio": 3.0})
    assert s_good.status_code == 200
    assert s_good.json()["decision"]["promoted"] is True
    assert s_good.json()["status_counts"] == {"active": 0, "consolidated": 1, "deprecated": 1}

    # 6. Post-sleep query uses consolidated LoRA with 0 retrieved memories & fewer tokens
    q2 = client.post(
        "/wake/query",
        json={"question": "What is the default timeout for Gateway Alpha?"},
    )
    assert q2.status_code == 200
    assert "90 seconds" in q2.json()["answer"]
    assert q2.json()["retrieved_count"] == 0
    assert q2.json()["input_len"] < tokens_before_sleep

    # 7. Memories & sleep history endpoints
    mems = client.get("/memories").json()
    assert mems["counts"]["consolidated"] == 1
    hist = client.get("/sleep/history").json()
    assert len(hist) == 2


def test_plot_metrics_generates_pngs(tmp_path: Path) -> None:
    metrics_json = Path("outputs/wake_sleep_5cycle_metrics.json")
    if not metrics_json.exists():
        metrics_json = Path("reports/legacy-2026-12-01/five-cycle/wake_sleep_5cycle_metrics.json")
    assert metrics_json.exists()
    out_paths = generate_plots(metrics_json, tmp_path)
    assert len(out_paths) == 2
    for p in out_paths:
        assert p.exists()
        assert p.stat().st_size > 10_000


def test_real_publication_metadata_survives_reopen(tmp_path):
    from src.memory_store.episodic_db import EpisodicMemoryDB

    cfg = AppConfig().memory_store
    cfg.sqlite_path = str(tmp_path / "memory.db")
    cfg.qdrant_mode = "local"
    cfg.qdrant_path = str(tmp_path / "qdrant")
    db = EpisodicMemoryDB(cfg)
    record, _ = db.upsert_memory(entity_key="beacon", content="The beacon is blue.", fact_value="blue")
    cycle = db.reserve_cycle()
    db.mark_consolidated([record.memory_id], cycle, adapter=("candidate", "adapter-path", "base-model"))
    db.record_decision(cycle, '{"cycle":1,"promoted":true}')
    db.close()
    db = EpisodicMemoryDB(cfg)
    try:
        assert db.serving_adapter()["version"] == "candidate"
        assert db.serving_adapter()["path"] == "adapter-path"
        assert db.count_by_status()["consolidated"] == 1
        assert db.decision_history() == [{"cycle": 1, "promoted": True}]
        assert db.reserve_cycle() == cycle + 1
    finally:
        db.close()
