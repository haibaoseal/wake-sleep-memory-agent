"""Tests for online parametric bridge via FastAPI, async Sleep jobs + cancel,
generation CAS concurrency control, e2e latency metrics, and indexed entity lookup.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from src.api.server import create_app
from src.config import AppConfig
from src.memory_store.episodic_db import EpisodicMemoryDB
from src.memory_store.schema import MemoryStatus


def _make_cfg(tmp_path: Path, enable_bridge: bool = False) -> AppConfig:
    cfg = AppConfig()
    cfg.model.backend = "mock"
    cfg.memory_store.sqlite_path = str(tmp_path / "state.db")
    cfg.memory_store.qdrant_mode = "memory"
    cfg.sleep_worker.lora.output_dir = str(tmp_path / "adapters")
    cfg.eval_gate.regression_eval_path = "builtin"
    cfg.eval_gate.regression_subset_size = 20
    cfg.gating.enable_parametric_bridge = enable_bridge
    return cfg


def test_online_parametric_bridge_via_fastapi_query_and_metrics(tmp_path: Path) -> None:
    """FastAPI /v1/wake/query resolves Hop-1 alias from LoRA and Hop-2 update from ACTIVE DB."""
    app = create_app(_make_cfg(tmp_path, enable_bridge=True))
    client = TestClient(app)

    # 1. Ingest Hop-1 codename bridge and consolidate into LoRA via Sleep
    ing1 = client.post(
        "/v1/wake/ingest",
        json={
            "text": "1. The real system for Project Nightingale is Helios Grid.",
            "entity_key": "real system for project nightingale",
            "fact_value": "Helios Grid",
        },
    )
    assert ing1.status_code == 200
    slp = client.post("/v1/sleep/trigger", json={"replay_ratio": 3.0})
    assert slp.status_code == 200
    assert slp.json()["decision"]["promoted"] is True
    assert slp.json()["status_counts"]["consolidated"] == 1
    assert slp.json()["status_counts"]["active"] == 0

    # 2. Online streaming conflict updates arrive AFTER Sleep (only v2 stays ACTIVE)
    assert (
        client.post(
            "/v1/wake/ingest",
            json={
                "text": "10. The deployment region of Helios Grid is us-east-1.",
                "entity_key": "deployment region of helios grid",
                "fact_value": "us-east-1",
            },
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/v1/wake/ingest",
            json={
                "text": "20. The deployment region of Helios Grid is eu-central-1.",
                "entity_key": "deployment region of helios grid",
                "fact_value": "eu-central-1",
            },
        ).status_code
        == 200
    )

    # 3. Query 2-hop via FastAPI -> parametric bridge resolves Project Nightingale -> Helios Grid
    q_resp = client.post(
        "/v1/wake/query",
        json={"question": "What is the current deployment region of Project Nightingale?"},
    )
    assert q_resp.status_code == 200
    body = q_resp.json()
    assert body["answer"] == "eu-central-1"
    assert body["bridge_used"] is True
    assert body["bridge_subject"] == "Project Nightingale"
    assert body["bridge_resolved"] == "Helios Grid"
    assert body["rewritten_query"] == "What is the current deployment region of Helios Grid?"
    assert body["e2e_ms"] >= 0.0

    # 4. Prometheus /metrics reports both e2e histogram and bridge hit counter
    metrics_text = client.get("/metrics").text
    assert "ws_e2e_ms_count 1" in metrics_text
    assert "ws_parametric_bridge_hits_total 1" in metrics_text


def test_async_sleep_job_returns_202_nonblocking_and_completes(tmp_path: Path) -> None:
    """POST /v1/sleep/jobs returns 202 immediately while training runs on a background thread."""
    app = create_app(_make_cfg(tmp_path))
    svc = app.state.service
    client = TestClient(app)

    client.post(
        "/v1/wake/ingest",
        json={
            "text": "1. The storage engine of VaultDB is PebbleDB.",
            "entity_key": "storage engine of vaultdb",
            "fact_value": "PebbleDB",
        },
    )

    entered = threading.Event()
    release = threading.Event()
    orig_consolidate = svc.consolidator.consolidate

    def _slow_consolidate(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        release.wait(timeout=5.0)
        return orig_consolidate(*args, **kwargs)

    svc.consolidator.consolidate = _slow_consolidate

    t0 = time.perf_counter()
    resp = client.post("/v1/sleep/jobs", json={"replay_ratio": 3.0})
    elapsed = time.perf_counter() - t0
    assert resp.status_code == 202
    assert elapsed < 1.0
    job_id = resp.json()["job_id"]
    assert resp.json()["status"] == "running"
    assert resp.json()["poll_url"] == f"/v1/sleep/jobs/{job_id}"

    assert entered.wait(timeout=3.0)
    # Concurrent Sleep submission must be rejected with 409
    assert client.post("/v1/sleep/jobs", json={"replay_ratio": 3.0}).status_code == 409
    # Online Wake queries stay responsive while background Sleep trains
    q = client.post("/v1/wake/query", json={"question": "What is the storage engine of VaultDB?"})
    assert q.status_code == 200
    assert q.json()["answer"] == "PebbleDB"

    release.set()
    deadline = time.time() + 5.0
    final_job: dict[str, Any] = {}
    while time.time() < deadline:
        poll = client.get(f"/v1/sleep/jobs/{job_id}")
        assert poll.status_code == 200
        final_job = poll.json()
        if final_job["status"] == "completed":
            break
        time.sleep(0.05)
    assert final_job["status"] == "completed"
    assert final_job["result"]["promoted"] is True


def test_async_sleep_job_cancellation_blocks_publication(tmp_path: Path) -> None:
    """POST /v1/sleep/jobs/{job_id}/cancel prevents stale candidate promotion."""
    app = create_app(_make_cfg(tmp_path))
    svc = app.state.service
    client = TestClient(app)

    client.post(
        "/v1/wake/ingest",
        json={
            "text": "1. The consensus engine of ChronosDB is Raft.",
            "entity_key": "consensus engine of chronosdb",
            "fact_value": "Raft",
        },
    )

    entered = threading.Event()
    release = threading.Event()
    orig_consolidate = svc.consolidator.consolidate

    def _slow_consolidate(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        release.wait(timeout=5.0)
        return orig_consolidate(*args, **kwargs)

    svc.consolidator.consolidate = _slow_consolidate

    resp = client.post("/v1/sleep/jobs", json={"replay_ratio": 3.0})
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]
    assert entered.wait(timeout=3.0)

    cancel_resp = client.post(f"/v1/sleep/jobs/{job_id}/cancel")
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["cancelled"] is True
    assert cancel_resp.json()["status"] == "cancelled"

    release.set()
    # Wait for worker thread to finish cleanly
    time.sleep(0.2)
    job_after = client.get(f"/v1/sleep/jobs/{job_id}").json()
    assert job_after["status"] == "cancelled"
    assert client.get("/healthz").json()["active_lora_version"] == "base"
    assert svc.agent.db.count_by_status()["active"] == 1
    assert svc.agent.db.audit.verify_chain().valid is True


def test_concurrent_admin_rollback_and_user_correction_beats_in_flight_sleep(tmp_path: Path) -> None:
    """Generation CAS guard + stale-target check ensure manual rollback & user edit always win."""
    app = create_app(_make_cfg(tmp_path))
    svc = app.state.service
    client = TestClient(app)

    # Publish v1 and v2 first
    client.post(
        "/v1/wake/ingest",
        json={
            "text": "1. The cache of Helios is Redis.",
            "entity_key": "cache of helios",
            "fact_value": "Redis",
        },
    )
    v1 = client.post("/v1/sleep/trigger", json={"replay_ratio": 3.0}).json()["active_lora_version"]
    client.post(
        "/v1/wake/ingest",
        json={
            "text": "2. The broker of Pulse is NATS.",
            "entity_key": "broker of pulse",
            "fact_value": "NATS",
        },
    )
    v2 = client.post("/v1/sleep/trigger", json={"replay_ratio": 3.0}).json()["active_lora_version"]
    assert v1 != v2

    # Ingest a fact and start async Sleep #3
    client.post(
        "/v1/wake/ingest",
        json={
            "text": "3. The release manager of Nova is Victor Lin.",
            "entity_key": "release manager of nova",
            "fact_value": "Victor Lin",
        },
    )

    entered = threading.Event()
    release = threading.Event()
    orig_consolidate = svc.consolidator.consolidate

    def _blocked_consolidate(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        release.wait(timeout=5.0)
        return orig_consolidate(*args, **kwargs)

    svc.consolidator.consolidate = _blocked_consolidate

    sub = client.post("/v1/sleep/jobs", json={"replay_ratio": 3.0})
    assert sub.status_code == 202
    job_id = sub.json()["job_id"]
    assert entered.wait(timeout=3.0)

    # While Sleep #3 is training: (a) admin rolls back to v1, (b) user updates Nova manager -> Daniel Cho
    rb = client.post(f"/v1/adapters/{v1}/rollback")
    assert rb.status_code == 200
    assert rb.json()["serving_generation"] > sub.json()["base_generation"]

    corr = client.post(
        "/v1/wake/ingest",
        json={
            "text": "4. The release manager of Nova is Daniel Cho.",
            "entity_key": "release manager of nova",
            "fact_value": "Daniel Cho",
        },
    )
    assert corr.status_code == 200

    # Release Sleep #3 -> CAS guard must abort publication cleanly
    release.set()
    deadline = time.time() + 5.0
    job_final: dict[str, Any] = {}
    while time.time() < deadline:
        job_final = client.get(f"/v1/sleep/jobs/{job_id}").json()
        if job_final["status"] == "completed":
            break
        time.sleep(0.05)

    assert job_final["status"] == "completed"
    assert job_final["result"]["promoted"] is False
    assert "serving generation drifted" in job_final["result"]["reason"]
    assert client.get("/healthz").json()["active_lora_version"] == v1

    # User's correction ("Daniel Cho") remains active and wins on query
    ans = client.post(
        "/v1/wake/query",
        json={"question": "Who is the release manager of Nova?"},
    )
    assert ans.status_code == 200
    assert ans.json()["answer"] == "Daniel Cho"

    events = [e["event_type"] for e in client.get("/v1/audit/events").json()]
    assert "sleep.stale_generation_aborted" in events
    assert client.get("/v1/audit/verify").json()["valid"] is True


def test_indexed_entity_mention_uses_btree_index_not_full_scan(tmp_path: Path) -> None:
    """Verify find_by_entity_mention uses idx_memory_entity_terms_term instead of scanning memories."""
    cfg = _make_cfg(tmp_path)
    db = EpisodicMemoryDB(cfg.memory_store)
    try:
        for i in range(50):
            db.upsert_memory(
                entity_key=f"deployment region of service-{i:03d}",
                content=f"{i}. The deployment region of Service-{i:03d} is us-east-1.",
                fact_value="us-east-1",
            )
        db.upsert_memory(
            entity_key="real system for project nightingale",
            content="99. The real system for Project Nightingale is Helios Grid.",
            fact_value="Helios Grid",
        )
        hits = db.find_by_entity_mention("Project Nightingale", [MemoryStatus.ACTIVE])
        assert len(hits) == 1
        assert hits[0].fact_value == "Helios Grid"

        plan = db._conn.execute(
            """
            EXPLAIN QUERY PLAN
            SELECT m.* FROM memory_entity_terms t
            JOIN memories m ON m.memory_id = t.memory_id
            WHERE t.term = ? AND m.status IN (?)
            """,
            ("project nightingale", MemoryStatus.ACTIVE.value),
        ).fetchall()
        plan_text = " ".join(str(row[-1]) for row in plan)
        assert "idx_memory_entity_terms_term" in plan_text or "sqlite_autoindex_memory_entity_terms" in plan_text
        assert "SCAN memories" not in plan_text
    finally:
        db.close()
