"""No CUDA required. Prove that drain, dispatch and cache release do not race."""

from __future__ import annotations

import asyncio
import secrets
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from src.api import server
from src.api.inference import InferenceScheduler
from src.config import APIConfig, AppConfig


@pytest.fixture
def worker(tmp_path, monkeypatch):
    monkeypatch.delenv("WS_API_KEY", raising=False)
    monkeypatch.delenv("WS_MAINTENANCE_KEY", raising=False)
    cfg = AppConfig()
    cfg.memory_store.sqlite_path = str(tmp_path / "worker.db")
    cfg.memory_store.qdrant_mode = "memory"
    cfg.sleep_worker.lora.output_dir = str(tmp_path / "adapters")
    app = server.create_app(cfg)
    backend = SimpleNamespace(
        tokenizer=SimpleNamespace(chat_template=None, encode=lambda _: [1]),
        model=SimpleNamespace(config=SimpleNamespace()),
    )
    scheduler = InferenceScheduler(backend, APIConfig(batch_size=1))
    app.state.service.scheduler = scheduler
    return app, scheduler, backend


def test_console_shows_checked_archive_but_requires_auth_for_live_data(worker, monkeypatch):
    from scripts.export_console import TARGET, export

    app, scheduler, _ = worker
    key = secrets.token_urlsafe(24)
    monkeypatch.setenv("WS_API_KEY", key)
    with TestClient(app) as client:
        for asset in ("", "/style.css", "/app.js", "/bench.json"):
            response = client.get("/console" + asset)
            assert response.status_code == 200 and key not in response.text
            assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
            assert "no-store" in response.headers["cache-control"]
        assert client.get("/console/reports").status_code == 404
        assert TARGET.read_text(encoding="utf-8") == export()
        path = "/v1/ops/summary"
        assert client.get(path).status_code == 401
        assert client.get(path, headers={"Authorization": "Bearer bad"}).status_code == 401
        scheduler.maintenance("drain")
        res = client.get(path, headers={"Authorization": "Bearer " + key})
        assert res.status_code == 200 and key not in res.text
        data = res.json()
        assert data["queries"]["queries"] == 0 and data["queries"]["mean_e2e_ms"] is None
        assert data["scheduler"]["draining"] and data["scheduler"]["active"] == 0
        assert "/" not in data["model"] and "\\" not in data["model"]


def test_maintenance_disabled_by_default_and_readiness(worker, monkeypatch):
    app, scheduler, _ = worker
    key = secrets.token_urlsafe(24)
    auth = {"Authorization": "Bearer " + key}
    path = "/v1/admin/inference/"
    with TestClient(app) as client:
        assert client.post(path + "drain").status_code == 404
        monkeypatch.setenv("WS_MAINTENANCE_KEY", key)
        assert client.post(path + "drain").status_code == 403
        assert client.post(path + "purge", headers=auth).status_code == 409
        scheduler.admit()
        assert not client.post(path + "drain", headers=auth).json()["idle"]
        assert client.get("/readyz").status_code == 503
        assert client.get("/healthz").status_code == 200
        for route in ("/wake/query", "/v1/wake/query"):
            reply = client.post(route, json={"question": "test"})
            assert reply.status_code == 503 and reply.headers["Retry-After"] == "1"
        assert client.post(path + "purge", headers=auth).status_code == 409
        scheduler.release()
        assert client.post(path + "purge", headers=auth).json()["purges"] == 1
        assert not client.post(path + "resume", headers=auth).json()["draining"]
        assert client.get("/readyz").status_code == 200
        assert "ws_inference_drain_rejections_total 2" in client.get("/metrics").text


def test_dispatch_teardown_still_prevents_purge(worker, monkeypatch):
    _, scheduler, backend = worker
    finish = Event()

    def dispatch(batch):
        batch[0].result.set_result(("ok", 0, 0))
        assert finish.wait(5)

    monkeypatch.setattr(scheduler, "_dispatch", dispatch)
    scheduler.admit()
    scheduler.maintenance("drain")
    try:
        # A request already admitted before drain may submit subsequent passes.
        assert scheduler.wait(scheduler.submit(backend, "test", 1))[0] == "ok"
        scheduler.release()
        assert not scheduler.maintenance()["idle"]
        with pytest.raises(HTTPException) as error:
            scheduler.maintenance("purge")
        assert error.value.status_code == 409
    finally:
        finish.set()


@pytest.mark.parametrize("running", [True, False])
def test_cancelled_http_caller_never_releases_live_slot(worker, monkeypatch, running):
    app, scheduler, _ = worker
    route = next(r.endpoint for r in app.routes if getattr(r, "path", None) == "/v1/wake/query")
    entered, leave = Event(), Event()

    def blocking(_):
        entered.set()
        assert leave.wait(4)
        return None

    monkeypatch.setattr(app.state.service, "query", blocking)
    with ThreadPoolExecutor(max_workers=1) as pool:

        async def cancel(func):
            if running:
                pool.submit(func)
                assert entered.wait(3)
            raise asyncio.CancelledError

        monkeypatch.setattr(server, "run_in_threadpool", cancel)
        try:
            with pytest.raises(asyncio.CancelledError):
                asyncio.run(route(server.QueryRequest(question="test")))
            assert scheduler.maintenance("drain")["inflight"] == int(running)
        finally:
            leave.set()
    assert scheduler.maintenance()["idle"]
