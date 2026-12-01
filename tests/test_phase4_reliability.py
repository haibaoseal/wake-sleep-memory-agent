"""Phase 4 reliability tests: hash audit chain, AdapterRegistry, reconcile, SleepJobQueue, /v1 API, Alembic."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from qdrant_client.models import PointIdsList, PointStruct

from src.api.server import create_app
from src.audit.logger import GENESIS_HASH, HashChainAuditLogger
from src.config import AppConfig, MemoryStoreConfig
from src.memory_store.episodic_db import EpisodicMemoryDB, _memory_id_to_point_id
from src.memory_store.schema import MemoryStatus
from src.registry import AdapterRecord, AdapterRegistry
from src.sleep_worker.job_queue import SleepJobQueue, SleepJobStatus

# ---------------------------------------------------------------------------
# 1. Hash-Chained Audit Logger Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("hmac_key", [None, "test-secret-key-123"])
def test_audit_chain_append_verify_and_export(tmp_path: Path, hmac_key: str | None) -> None:
    conn = sqlite3.connect(":memory:")
    audit = HashChainAuditLogger(conn, hmac_key=hmac_key)
    assert audit.verify_chain().valid is True
    assert audit.verify_chain().event_count == 0

    e1 = audit.append("memory.ingested", "m1", {"k": "v1"}, actor="wake")
    e2 = audit.append("memory.consolidated", "m1", {"cycle": 1}, actor="sleep")
    e3 = audit.append("adapter.promoted", "lora_v1", {"gain": 0.9}, actor="gate")

    assert e1.seq == 1 and e1.prev_hash == GENESIS_HASH
    assert e2.seq == 2 and e2.prev_hash == e1.event_hash
    assert e3.seq == 3 and e3.prev_hash == e2.event_hash

    verdict = audit.verify_chain()
    assert verdict.valid is True
    assert verdict.event_count == 3
    assert verdict.head_seq == 3
    assert verdict.head_hash == e3.event_hash

    ndjson_path = tmp_path / "audit.ndjson"
    exp_verdict = audit.export_ndjson(ndjson_path)
    assert exp_verdict.valid is True
    lines = ndjson_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    conn.close()


@pytest.mark.parametrize("tamper_mode", ["payload", "delete_middle", "prev_hash"])
def test_audit_chain_detects_tampering(tamper_mode: str) -> None:
    conn = sqlite3.connect(":memory:")
    audit = HashChainAuditLogger(conn)
    for i in range(4):
        audit.append("ev", f"id_{i}", {"i": i})
    assert audit.verify_chain().valid is True

    with conn:
        if tamper_mode == "payload":
            conn.execute("UPDATE audit_events SET payload_json = '{\"tampered\":1}' WHERE seq = 2")
        elif tamper_mode == "delete_middle":
            conn.execute("DELETE FROM audit_events WHERE seq = 2")
        elif tamper_mode == "prev_hash":
            conn.execute("UPDATE audit_events SET prev_hash = 'deadbeef' WHERE seq = 3")

    verdict = audit.verify_chain()
    assert verdict.valid is False
    assert verdict.error is not None
    conn.close()


# ---------------------------------------------------------------------------
# 2. Adapter Registry & CLI Tests
# ---------------------------------------------------------------------------

def test_adapter_registry_promote_rollback_and_cli(tmp_path: Path) -> None:
    db_path = tmp_path / "registry.db"
    reg = AdapterRegistry(db_path)
    reg.register(
        AdapterRecord(
            version="lora_v1",
            parent_version="base",
            adapter_path=str(tmp_path / "v1"),
            base_model="Qwen2.5-0.5B",
            precision="bf16",
            data_sha256="a" * 64,
            git_commit="abc1234",
            gate_report={"promoted": True},
        )
    )
    reg.register(
        AdapterRecord(
            version="lora_v2",
            parent_version="lora_v1",
            adapter_path=str(tmp_path / "v2"),
            base_model="Qwen2.5-0.5B",
            precision="bf16",
            data_sha256="b" * 64,
            git_commit="def5678",
            gate_report={"promoted": True},
        )
    )
    reg.promote("lora_v1", actor="tester")
    assert reg.get_active().version == "lora_v1"  # type: ignore[union-attr]

    reg.promote("lora_v2", actor="tester")
    assert reg.get_active().version == "lora_v2"  # type: ignore[union-attr]

    reg.rollback("lora_v1", actor="ops", reason="regression_spotted")
    assert reg.get_active().version == "lora_v1"  # type: ignore[union-attr]
    assert reg.audit.verify_chain().valid is True

    with pytest.raises(KeyError):
        reg.promote("nonexistent_v9")
    with pytest.raises(KeyError):
        reg.rollback("nonexistent_v9")
    reg.close()

    # CLI end-to-end
    out = subprocess.check_output(
        [sys.executable, "-m", "src.registry", "--db", str(db_path), "list"],
        text=True,
    )
    assert "lora_v1" in out and "lora_v2" in out
    ver = subprocess.check_output(
        [sys.executable, "-m", "src.registry", "--db", str(db_path), "verify-audit"],
        text=True,
    )
    assert '"valid": true' in ver


# ---------------------------------------------------------------------------
# 3. Reconcile & Crash-Injection Tests
# ---------------------------------------------------------------------------

def test_reconcile_repairs_missing_drifted_and_orphaned_qdrant_points() -> None:
    db = EpisodicMemoryDB(
        MemoryStoreConfig(sqlite_path=":memory:", qdrant_mode="memory", embedding_dim=128)
    )
    try:
        r1, _ = db.upsert_memory("k1", "1. k1 is v1.", fact_value="v1")
        r2, _ = db.upsert_memory("k2", "2. k2 is v2.", fact_value="v2")
        db.mark_consolidated([r2.memory_id], cycle=1)

        # Fault injection 1: delete r1 from Qdrant (simulates crash before Qdrant upsert)
        db._qdrant.delete(
            collection_name=db._collection,
            points_selector=PointIdsList(points=[_memory_id_to_point_id(r1.memory_id)]),
        )
        # Fault injection 2: drift r2 payload status in Qdrant back to ACTIVE
        db._qdrant.set_payload(
            collection_name=db._collection,
            payload={"status": "active", "consolidation_cycle": 0},
            points=[_memory_id_to_point_id(r2.memory_id)],
        )
        # Fault injection 3: insert orphan point in Qdrant absent from SQLite
        db._qdrant.upsert(
            collection_name=db._collection,
            points=[
                PointStruct(
                    id=999999999,
                    vector=db.embedder.embed("orphan"),
                    payload={"memory_id": "orphan_id", "status": "active"},
                )
            ],
        )

        rep = db.reconcile()
        assert rep["sqlite_total"] == 2
        assert rep["repaired_missing"] == 1
        assert rep["repaired_status"] == 1
        assert rep["removed_orphans"] == 1

        # Second reconcile must be a clean no-op
        rep2 = db.reconcile()
        assert rep2 == {
            "sqlite_total": 2,
            "repaired_missing": 0,
            "repaired_status": 0,
            "removed_orphans": 0,
        }
        assert db.audit.verify_chain().valid is True

        # Verify r1 is searchable again as ACTIVE
        hits = db.search("k1", top_k=3, allowed_statuses=[MemoryStatus.ACTIVE])
        assert [rec.memory_id for rec, _ in hits] == [r1.memory_id]
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 4. Persistent SleepJobQueue Tests
# ---------------------------------------------------------------------------

def test_sleep_job_queue_single_flight_recovery_cancel_and_oom() -> None:
    conn = sqlite3.connect(":memory:")
    q = SleepJobQueue(conn)

    j1 = q.enqueue_and_start(replay_ratio=3.0)
    assert j1.status == SleepJobStatus.RUNNING
    assert q.has_running_job() is True

    # Single-flight prevents concurrent job
    with pytest.raises(RuntimeError, match="already running"):
        q.enqueue_and_start(replay_ratio=3.0)

    # Crash recovery frees stale running job
    recovered = q.recover_stale_jobs()
    assert recovered == [j1.job_id]
    assert q.get(j1.job_id).status == SleepJobStatus.FAILED  # type: ignore[union-attr]
    assert q.has_running_job() is False

    # OOM failure marks oom_rolled_back
    j2 = q.enqueue_and_start(replay_ratio=1.0)
    q.fail(j2.job_id, "CUDA out of memory", oom=True)
    assert q.get(j2.job_id).status == SleepJobStatus.OOM_ROLLED_BACK  # type: ignore[union-attr]

    # Cancel active job
    j3 = q.enqueue_and_start(replay_ratio=3.0)
    assert q.cancel(j3.job_id) is True
    assert q.get(j3.job_id).status == SleepJobStatus.CANCELLED  # type: ignore[union-attr]
    assert len(q.list_jobs()) == 3
    conn.close()


# ---------------------------------------------------------------------------
# 5. Versioned /v1 API, Probes, Prometheus /metrics, Auth & Error Envelope
# ---------------------------------------------------------------------------

def test_v1_api_probes_metrics_auth_and_error_envelope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WS_API_KEY", "secret-operator-token")
    cfg = AppConfig()
    cfg.memory_store.sqlite_path = str(tmp_path / "api.db")
    cfg.memory_store.qdrant_mode = "memory"
    cfg.memory_store.embedding_dim = 128
    cfg.sleep_worker.lora.output_dir = str(tmp_path / "adapters")

    app = create_app(cfg)
    client = TestClient(app)

    # Unauthenticated probes & Prometheus metrics
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200
    assert client.get("/readyz").json()["ready"] is True
    m_resp = client.get("/metrics")
    assert m_resp.status_code == 200
    assert "ws_queries_total" in m_resp.text
    assert "ws_ttft_ms_bucket" in m_resp.text

    # Auth enforcement (missing or wrong Bearer -> 401 with uniform error envelope)
    unauth = client.post("/v1/wake/ingest", json={"text": "1. X is Y."})
    assert unauth.status_code == 401
    assert "error" in unauth.json() and unauth.json()["error"]["code"] == 401

    wrong = client.post(
        "/v1/wake/ingest",
        headers={"Authorization": "Bearer wrong-key"},
        json={"text": "1. X is Y."},
    )
    assert wrong.status_code == 401

    headers = {"Authorization": "Bearer secret-operator-token"}
    ing = client.post(
        "/v1/wake/ingest",
        headers=headers,
        json={"text": "1. The default timeout for Gateway Alpha is 90 seconds."},
    )
    assert ing.status_code == 200
    assert "X-Request-ID" in ing.headers

    qry = client.post(
        "/v1/wake/query",
        headers=headers,
        json={"question": "What is the default timeout for Gateway Alpha?"},
    )
    assert qry.status_code == 200
    assert "90 seconds" in qry.json()["answer"]

    rec = client.post("/v1/memories/reconcile", headers=headers)
    assert rec.status_code == 200
    assert rec.json()["sqlite_total"] == 1

    slp = client.post("/v1/sleep/trigger", headers=headers, json={"replay_ratio": 3.0})
    assert slp.status_code == 200
    assert slp.json()["decision"]["promoted"] is True

    adapters = client.get("/v1/adapters", headers=headers).json()
    assert len(adapters) == 1
    jobs = client.get("/v1/sleep/jobs", headers=headers).json()
    assert len(jobs) == 1 and jobs[0]["status"] == "completed"

    ver = client.get("/v1/audit/verify", headers=headers).json()
    assert ver["valid"] is True and ver["event_count"] >= 2

    # Metrics updated after query & promotion
    m_after = client.get("/metrics").text
    assert "ws_queries_total 1" in m_after
    assert "ws_gate_promotions_total 1" in m_after


# ---------------------------------------------------------------------------
# 6. Alembic Upgrade / Downgrade Migration Test
# ---------------------------------------------------------------------------

def test_alembic_upgrade_head_and_downgrade_base(tmp_path: Path) -> None:
    db_file = tmp_path / "alembic_test.db"
    env = dict(os.environ)
    env["WS_DATABASE_URL"] = f"sqlite:///{db_file.as_posix()}"

    rc1 = subprocess.call([sys.executable, "-m", "alembic", "upgrade", "head"], env=env)
    assert rc1 == 0

    conn = sqlite3.connect(db_file)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    conn.close()
    for expected in (
        "memories",
        "state_transitions",
        "audit_events",
        "adapter_registry",
        "sleep_jobs",
    ):
        assert expected in tables

    rc2 = subprocess.call([sys.executable, "-m", "alembic", "downgrade", "base"], env=env)
    assert rc2 == 0
    rc3 = subprocess.call([sys.executable, "-m", "alembic", "upgrade", "head"], env=env)
    assert rc3 == 0
