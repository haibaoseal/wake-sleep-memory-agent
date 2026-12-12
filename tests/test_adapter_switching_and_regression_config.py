"""End-to-end backend tests for unified adapter switching/rollback and configured regression eval."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.server import create_app
from src.config import AppConfig
from src.memory_store.schema import MemoryStatus
from src.registry import AdapterRecord


def _make_persistent_cfg(tmp_path: Path, reg_path: str = "evals/regression_v1.jsonl", reg_size: int = 20) -> AppConfig:
    cfg = AppConfig()
    cfg.model.backend = "mock"
    cfg.model.base_model_name_or_path = "mock/qwen-test"
    cfg.memory_store.sqlite_path = str(tmp_path / "state.db")
    cfg.memory_store.qdrant_mode = "local"
    cfg.memory_store.qdrant_path = str(tmp_path / "qdrant")
    cfg.memory_store.embedding_dim = 128
    cfg.sleep_worker.lora.output_dir = str(tmp_path / "adapters")
    cfg.eval_gate.regression_eval_path = reg_path
    cfg.eval_gate.regression_subset_size = reg_size
    return cfg


def test_manual_promote_rollback_query_and_restart_persistence(tmp_path: Path) -> None:
    """Verify B -> query -> rollback A -> query -> promote B -> rollback A -> restart -> query."""
    cfg = _make_persistent_cfg(tmp_path)
    app1 = create_app(cfg)
    client1 = TestClient(app1)
    try:
        # Cycle 1: promote Adapter A
        assert client1.post(
            "/v1/wake/ingest",
            json={"text": "1. The default timeout for Gateway Alpha is 30 seconds."},
        ).status_code == 200
        s1 = client1.post("/v1/sleep/trigger", json={"replay_ratio": 3.0})
        assert s1.status_code == 200
        ver_a = s1.json()["active_lora_version"]
        assert ver_a == "lora_cycle_1_r3"

        # Cycle 2: promote Adapter B
        assert client1.post(
            "/v1/wake/ingest",
            json={"text": "2. The backup storage engine for VaultDB is PebbleDB."},
        ).status_code == 200
        s2 = client1.post("/v1/sleep/trigger", json={"replay_ratio": 3.0})
        assert s2.status_code == 200
        ver_b = s2.json()["active_lora_version"]
        assert ver_b == "lora_cycle_2_r3"

        # Independent backend inspection confirms Adapter B is actually loaded
        assert app1.state.service.agent.backend.get_loaded_adapter_info()["active_lora_version"] == ver_b
        q_b = client1.post("/v1/wake/query", json={"question": "What is the backup storage engine for VaultDB?"})
        assert q_b.status_code == 200
        assert q_b.json()["active_lora_version"] == ver_b
        assert "pebbledb" in q_b.json()["answer"].lower()

        # Manual rollback to Adapter A
        rb = client1.post(f"/v1/adapters/{ver_a}/rollback")
        assert rb.status_code == 200
        rb_data = rb.json()
        assert rb_data["loaded_adapter"]["active_lora_version"] == ver_a
        assert app1.state.service.agent.backend.get_loaded_adapter_info()["active_lora_version"] == ver_a
        # Fact from rolled-back Adapter B must be re-activated so it remains retrievable
        assert len(rb_data["reactivated_memory_ids"]) >= 1

        q_after_rb = client1.post(
            "/v1/wake/query", json={"question": "What is the backup storage engine for VaultDB?"}
        )
        assert q_after_rb.status_code == 200
        assert q_after_rb.json()["active_lora_version"] == ver_a
        assert q_after_rb.json()["retrieved_count"] >= 1
        assert "pebbledb" in q_after_rb.json()["answer"].lower()

        # Manual promote back to Adapter B, then rollback to A before restart
        pr = client1.post(f"/v1/adapters/{ver_b}/promote")
        assert pr.status_code == 200
        assert app1.state.service.agent.backend.get_loaded_adapter_info()["active_lora_version"] == ver_b
        q_b2 = client1.post("/v1/wake/query", json={"question": "What is the default timeout for Gateway Alpha?"})
        assert q_b2.json()["active_lora_version"] == ver_b

        assert client1.post(f"/v1/adapters/{ver_a}/rollback").status_code == 200
        assert app1.state.service.agent.backend.get_loaded_adapter_info()["active_lora_version"] == ver_a
    finally:
        app1.state.service.agent.db.close()

    # Restart from same persisted SQLite + Qdrant
    app2 = create_app(cfg)
    client2 = TestClient(app2)
    try:
        assert app2.state.service.agent.backend.get_loaded_adapter_info()["active_lora_version"] == ver_a
        q_restart = client2.post(
            "/v1/wake/query", json={"question": "What is the backup storage engine for VaultDB?"}
        )
        assert q_restart.status_code == 200
        assert q_restart.json()["active_lora_version"] == ver_a
        assert "pebbledb" in q_restart.json()["answer"].lower()
        assert client2.get("/v1/audit/verify").json()["valid"] is True
    finally:
        app2.state.service.agent.db.close()


def test_rollback_never_resurrects_user_corrected_deprecated_fact(tmp_path: Path) -> None:
    """Rolling back from B -> A must reactivate B's newer fact but NEVER resurrect deprecated old facts."""
    cfg = _make_persistent_cfg(tmp_path)
    app = create_app(cfg)
    client = TestClient(app)
    try:
        # Cycle 1: ingest old value 30s -> consolidate into A
        client.post(
            "/v1/wake/ingest",
            json={"text": "1. The default timeout for Gateway Alpha is 30 seconds."},
        )
        s1 = client.post("/v1/sleep/trigger", json={"replay_ratio": 3.0})
        ver_a = s1.json()["active_lora_version"]

        # Cycle 2: user corrects to 90s (30s becomes DEPRECATED) -> consolidate into B
        ing2 = client.post(
            "/v1/wake/ingest",
            json={"text": "2. The default timeout for Gateway Alpha is 90 seconds."},
        )
        assert len(ing2.json()["deprecated_ids"]) == 1
        s2 = client.post("/v1/sleep/trigger", json={"replay_ratio": 3.0})
        assert s2.json()["active_lora_version"] == "lora_cycle_2_r3"

        # Rollback to A
        rb = client.post(f"/v1/adapters/{ver_a}/rollback")
        assert rb.status_code == 200

        db = app.state.service.agent.db
        deprecated = db.list_memories(status=MemoryStatus.DEPRECATED)
        active = db.list_memories(status=MemoryStatus.ACTIVE)
        assert any("30 seconds" in m.content for m in deprecated)
        assert all("30 seconds" not in m.content for m in active)
        assert any("90 seconds" in m.content for m in active)

        q = client.post("/v1/wake/query", json={"question": "What is the default timeout for Gateway Alpha?"})
        assert q.status_code == 200
        assert q.json()["active_lora_version"] == ver_a
        assert "90 seconds" in q.json()["answer"]
        assert "30 seconds" not in q.json()["answer"]
    finally:
        app.state.service.agent.db.close()


def test_switch_adapter_failure_preserves_serving_version_and_audits(tmp_path: Path) -> None:
    """Missing weight path or base-model mismatch must return 422, preserve live adapter, and audit."""
    cfg = _make_persistent_cfg(tmp_path)
    app = create_app(cfg)
    client = TestClient(app)
    try:
        client.post(
            "/v1/wake/ingest",
            json={"text": "1. The default timeout for Gateway Alpha is 30 seconds."},
        )
        s1 = client.post("/v1/sleep/trigger", json={"replay_ratio": 3.0})
        ver_a = s1.json()["active_lora_version"]

        # Register broken adapter (missing path) and mismatched base-model adapter
        reg = app.state.service.registry
        reg.register(
            AdapterRecord(
                version="broken_missing_path",
                adapter_path=str(tmp_path / "does_not_exist"),
                base_model=cfg.model.base_model_name_or_path,
            )
        )
        other_dir = tmp_path / "other_model_adapter"
        other_dir.mkdir(parents=True, exist_ok=True)
        reg.register(
            AdapterRecord(
                version="wrong_base_model",
                adapter_path=str(other_dir),
                base_model="other/incompatible-model",
            )
        )

        r_miss = client.post("/v1/adapters/broken_missing_path/promote")
        assert r_miss.status_code == 422
        assert app.state.service.agent.backend.get_loaded_adapter_info()["active_lora_version"] == ver_a
        assert reg.get_active() is not None and reg.get_active().version == ver_a

        r_mismatch = client.post("/v1/adapters/wrong_base_model/promote")
        assert r_mismatch.status_code == 422
        assert app.state.service.agent.backend.get_loaded_adapter_info()["active_lora_version"] == ver_a
        assert reg.get_active() is not None and reg.get_active().version == ver_a

        # Online query still works on preserved Adapter A
        q = client.post("/v1/wake/query", json={"question": "What is the default timeout for Gateway Alpha?"})
        assert q.status_code == 200
        assert q.json()["active_lora_version"] == ver_a

        events = client.get("/v1/audit/events").json()
        failed_events = [e for e in events if e["event_type"] == "adapter.switch_failed"]
        assert len(failed_events) >= 2
        assert client.get("/v1/audit/verify").json()["valid"] is True
    finally:
        app.state.service.agent.db.close()


def _write_custom_reg(path: Path, count: int, prefix: str) -> str:
    rows = [
        {"domain": "mmlu", "question": f"{prefix} question {i}?", "answer": "A"}
        for i in range(count)
    ]
    content = "\n".join(json.dumps(r) for r in rows) + "\n"
    path.write_text(content, encoding="utf-8")
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def test_sleep_uses_configured_regression_dataset_and_tracks_provenance(tmp_path: Path) -> None:
    """Changing eval_gate.regression_eval_path must update dataset, SHA-256, item count, and rationale."""
    ds_a = tmp_path / "reg_a.jsonl"
    ds_b = tmp_path / "reg_b.jsonl"
    sha_a = _write_custom_reg(ds_a, count=6, prefix="SetA")
    sha_b = _write_custom_reg(ds_b, count=10, prefix="SetB")

    cfg = _make_persistent_cfg(tmp_path, reg_path=str(ds_a), reg_size=50)
    app = create_app(cfg)
    client = TestClient(app)
    try:
        client.post(
            "/v1/wake/ingest",
            json={"text": "1. The default timeout for Gateway Alpha is 30 seconds."},
        )
        r1 = client.post("/v1/sleep/trigger", json={"replay_ratio": 3.0})
        assert r1.status_code == 200
        dec1 = r1.json()["decision"]
        assert dec1["regression_dataset"] == str(ds_a)
        assert dec1["regression_dataset_sha256"] == sha_a
        assert dec1["regression_eval_items"] == 6
        assert dec1["min_internalization_gain_threshold"] == cfg.eval_gate.min_internalization_gain
        assert dec1["max_general_regression_drop_threshold"] == cfg.eval_gate.max_general_regression_drop
        assert sha_a[:12] in dec1["reason"]

        # Switch configured dataset to ds_b
        app.state.service.config.eval_gate.regression_eval_path = str(ds_b)
        client.post(
            "/v1/wake/ingest",
            json={"text": "2. The backup storage engine for VaultDB is PebbleDB."},
        )
        r2 = client.post("/v1/sleep/trigger", json={"replay_ratio": 3.0})
        assert r2.status_code == 200
        dec2 = r2.json()["decision"]
        assert dec2["regression_dataset"] == str(ds_b)
        assert dec2["regression_dataset_sha256"] == sha_b
        assert dec2["regression_eval_items"] == 10
        assert dec2["regression_dataset_sha256"] != dec1["regression_dataset_sha256"]
        assert sha_b[:12] in dec2["reason"]
    finally:
        app.state.service.agent.db.close()


def test_sleep_rejects_missing_empty_or_malformed_regression_dataset(tmp_path: Path) -> None:
    """Missing, empty, or malformed regression dataset must return 422 and never silently fall back."""
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("\n", encoding="utf-8")
    bad_file = tmp_path / "bad.jsonl"
    bad_file.write_text("{not valid json\n", encoding="utf-8")

    cfg = _make_persistent_cfg(tmp_path, reg_path=str(tmp_path / "missing.jsonl"), reg_size=20)
    app = create_app(cfg)
    client = TestClient(app)
    try:
        client.post(
            "/v1/wake/ingest",
            json={"text": "1. The default timeout for Gateway Alpha is 30 seconds."},
        )
        # 1. Missing file
        r_miss = client.post("/v1/sleep/trigger", json={"replay_ratio": 3.0})
        assert r_miss.status_code == 422
        assert "not found" in r_miss.json()["detail"].lower()
        assert app.state.service.agent.backend.active_lora_version == "base"

        # 2. Empty file
        app.state.service.config.eval_gate.regression_eval_path = str(empty_file)
        r_empty = client.post("/v1/sleep/trigger", json={"replay_ratio": 3.0})
        assert r_empty.status_code == 422
        assert "empty" in r_empty.json()["detail"].lower()
        assert app.state.service.agent.backend.active_lora_version == "base"

        # 3. Malformed JSON file
        app.state.service.config.eval_gate.regression_eval_path = str(bad_file)
        r_bad = client.post("/v1/sleep/trigger", json={"replay_ratio": 3.0})
        assert r_bad.status_code == 422
        assert "malformed json" in r_bad.json()["detail"].lower()
        assert app.state.service.agent.backend.active_lora_version == "base"
    finally:
        app.state.service.agent.db.close()


@pytest.mark.parametrize("restart", [False, True], ids=["live", "cold-start"])
def test_out_of_band_cli_rollback_hot_reloads_on_next_query(tmp_path: Path, restart: bool) -> None:
    """Offline CLI registry rollback updates serving_adapter and running service hot-reloads on next query."""
    from src.registry import AdapterRegistry

    cfg = _make_persistent_cfg(tmp_path)
    app = create_app(cfg)
    client = TestClient(app)
    try:
        client.post("/v1/wake/ingest", json={"text": "1. The default timeout for Gateway Alpha is 30 seconds."})
        ver_a = client.post("/v1/sleep/trigger", json={"replay_ratio": 3.0}).json()["active_lora_version"]
        client.post("/v1/wake/ingest", json={"text": "2. The backup storage engine for VaultDB is PebbleDB."})
        ver_b = client.post("/v1/sleep/trigger", json={"replay_ratio": 3.0}).json()["active_lora_version"]
        assert app.state.service.agent.backend.get_loaded_adapter_info()["active_lora_version"] == ver_b

        # Simulate separate CLI process rolling back SQLite directly
        cli_reg = AdapterRegistry(cfg.memory_store.sqlite_path)
        try:
            cli_reg.rollback(ver_a, actor="cli", reason="external_cli_rollback")
        finally:
            cli_reg.close()

        if restart:
            app.state.service.agent.db.close()
            app = create_app(cfg)
            client = TestClient(app)

        # A never learned B's fact. Both live reload and cold startup must restore retrieval.
        q = client.post("/v1/wake/query", json={"question": "What is the backup storage engine for VaultDB?"})
        assert q.status_code == 200
        assert q.json()["active_lora_version"] == ver_a
        assert q.json()["retrieved_count"] >= 1
        assert "PebbleDB" in q.json()["answer"]
        active = app.state.service.agent.db.list_memories(status=MemoryStatus.ACTIVE)
        assert [row.fact_value for row in active] == ["PebbleDB"]
    finally:
        app.state.service.agent.db.close()


@pytest.mark.parametrize("gsm_count,mmlu_count", [(9, 1), (1, 9), (5, 5)])
def test_uneven_regression_subset_fills_requested_size(tmp_path, gsm_count, mmlu_count):
    from src.eval_gate.regression_eval import RegressionEvaluator

    rows = [
        {"domain": domain, "question": f"{domain} {i}", "answer": 0, "answer_text": f"sample {i}"}
        for domain, count in [("gsm8k", gsm_count), ("mmlu", mmlu_count)]
        for i in range(count)
    ]
    path = tmp_path / "reg.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    evaluator = RegressionEvaluator.from_jsonl(path, max_items=6)
    assert len(evaluator.items) == 6
    assert {domain for domain, _, _ in evaluator.items} == {"gsm8k", "mmlu"}
    for (_, question, answer), answer_text in zip(evaluator.items, evaluator.answer_texts):
        assert answer_text == f"sample {question.split()[1]}"
        assert answer == "0"


@pytest.mark.parametrize("key,invalid", [("question", None), ("answer", []), ("domain", False)])
def test_invalid_regression_fields_fail_before_training(tmp_path, key, invalid):
    row = {"domain": "mmlu", "question": "example?", "answer": "A", key: invalid}
    path = tmp_path / "invalid.jsonl"
    path.write_text(json.dumps(row), encoding="utf-8")
    app = create_app(_make_persistent_cfg(tmp_path, reg_path=str(path)))
    try:
        client = TestClient(app)
        client.post("/v1/wake/ingest", json={"text": "1. The backup engine is PebbleDB."})
        response = client.post("/v1/sleep/trigger", json={})
        assert response.status_code == 422
        assert key in response.json()["detail"] and "line 1" in response.json()["detail"]
        assert client.get("/v1/sleep/jobs").json() == []
    finally:
        app.state.service.agent.db.close()


@pytest.mark.parametrize("switch", ["api", "cli"])
def test_in_flight_query_finishes_on_original_backend(tmp_path, monkeypatch, switch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from src.registry import AdapterRegistry
    from src.wake_engine.agent import MockLoRABackend

    cfg = _make_persistent_cfg(tmp_path)
    app = create_app(cfg)
    service = app.state.service
    client = TestClient(app)
    old = service.agent.backend
    entered, allow_generation, unloaded = Event(), Event(), Event()
    original_generate = MockLoRABackend.generate

    def blocked_generate(self, *args, **kwargs):
        if self is old:
            entered.set()
            assert allow_generation.wait(15)
            assert not unloaded.is_set(), "The request's model was unloaded during generation"
        return original_generate(self, *args, **kwargs)

    def cleanup(self):
        if self is old:
            unloaded.set()

    monkeypatch.setattr(MockLoRABackend, "generate", blocked_generate)
    monkeypatch.setattr(MockLoRABackend, "cleanup", cleanup, raising=False)
    service.registry.register(AdapterRecord(
        version="B", base_model=cfg.model.base_model_name_or_path, adapter_path=str(tmp_path)
    ))
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(client.post, "/v1/wake/query", json={"question": "Hello?"})
            try:
                assert entered.wait(15)
                if switch == "api":
                    assert client.post("/v1/adapters/B/promote").status_code == 200
                else:
                    registry = AdapterRegistry(cfg.memory_store.sqlite_path)
                    try:
                        registry.promote("B")
                    finally:
                        registry.close()
                newer = client.post("/v1/wake/query", json={"question": "Hello?"})
                assert newer.json()["active_lora_version"] == "B"
            finally:
                allow_generation.set()
            assert pending.result(timeout=15).json()["active_lora_version"] == "base"
    finally:
        service.agent.db.close()


def test_restart_prefers_committed_serving_pointer_over_stale_registry(tmp_path):
    cfg = _make_persistent_cfg(tmp_path)
    app = create_app(cfg)
    service = app.state.service
    try:
        service.registry.register(AdapterRecord(
            version="old", adapter_path=str(tmp_path), base_model=cfg.model.base_model_name_or_path,
            is_active=True,
        ))
        service.agent.db.set_serving_adapter(2, "published", str(tmp_path), cfg.model.base_model_name_or_path)
    finally:
        service.agent.db.close()
    restarted = create_app(cfg)
    try:
        with TestClient(restarted) as client:
            response = client.post("/v1/wake/query", json={"question": "Hello?"})
            response.raise_for_status()
            assert response.json()["active_lora_version"] == "published"
    finally:
        restarted.state.service.agent.db.close()
