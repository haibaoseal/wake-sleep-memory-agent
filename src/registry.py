"""SQLite Adapter Registry + CLI (`python -m src.registry list|promote|rollback`).

Tracks every trained LoRA version's lineage (version, parent_version, base_model,
precision, data_sha256, git_commit, gate_report, publisher, published_at, status)
and chains every promotion/rollback into the HashChainAuditLogger.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.audit.logger import HashChainAuditLogger


class AdapterRecord(BaseModel):
    version: str
    parent_version: str = "base"
    adapter_path: str
    base_model: str
    precision: str = "bf16"
    data_sha256: str = ""
    git_commit: str = "unknown"
    gate_report: dict[str, Any] = Field(default_factory=dict)
    publisher: str = "shadow_promoter"
    published_at: float = Field(default_factory=time.time)
    is_active: bool = False


class AdapterRegistry:
    """Versioned LoRA Adapter Registry backed by SQLite + hash-chained audit."""

    def __init__(
        self,
        db_path: str | Path,
        conn: sqlite3.Connection | None = None,
        audit: HashChainAuditLogger | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self._owns_conn = conn is None
        if conn is not None:
            self._conn = conn
        else:
            if self.db_path != ":memory:":
                Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
        self.audit = audit or HashChainAuditLogger(self._conn)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS adapter_registry (
                    version TEXT PRIMARY KEY,
                    parent_version TEXT NOT NULL,
                    adapter_path TEXT NOT NULL,
                    base_model TEXT NOT NULL,
                    precision TEXT NOT NULL,
                    data_sha256 TEXT NOT NULL,
                    git_commit TEXT NOT NULL,
                    gate_report_json TEXT NOT NULL,
                    publisher TEXT NOT NULL,
                    published_at REAL NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0
                )
                """
            )

    def close(self) -> None:
        if self._owns_conn:
            self._conn.close()

    def _sync_serving_adapter_cur(self, target: AdapterRecord) -> None:
        """Keep `serving_adapter` table synchronized and increment its generation atomically."""
        tbl = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='serving_adapter'"
        ).fetchone()
        if tbl is None:
            return
        cycle = int(target.gate_report.get("cycle", 0)) if isinstance(target.gate_report, dict) else 0
        cols = {
            str(r[1])
            for r in self._conn.execute("PRAGMA table_info(serving_adapter)").fetchall()
        }
        if "generation" in cols:
            row = self._conn.execute("SELECT generation FROM serving_adapter WHERE slot=1").fetchone()
            next_gen = (int(row[0]) if row is not None and row[0] is not None else 0) + 1
            self._conn.execute(
                "INSERT OR REPLACE INTO serving_adapter (slot, cycle, version, path, base, generation) "
                "VALUES (1, ?, ?, ?, ?, ?)",
                (cycle, target.version, target.adapter_path, target.base_model, next_gen),
            )
        else:
            self._conn.execute(
                "INSERT OR REPLACE INTO serving_adapter (slot, cycle, version, path, base) "
                "VALUES (1, ?, ?, ?, ?)",
                (cycle, target.version, target.adapter_path, target.base_model),
            )

    def register(self, rec: AdapterRecord) -> AdapterRecord:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO adapter_registry (
                    version, parent_version, adapter_path, base_model, precision,
                    data_sha256, git_commit, gate_report_json, publisher, published_at, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.version,
                    rec.parent_version,
                    rec.adapter_path,
                    rec.base_model,
                    rec.precision,
                    rec.data_sha256,
                    rec.git_commit,
                    json.dumps(rec.gate_report, ensure_ascii=False),
                    rec.publisher,
                    rec.published_at,
                    int(rec.is_active),
                ),
            )
        self.audit.append(
            event_type="adapter.registered",
            entity_id=rec.version,
            actor=rec.publisher,
            payload={
                "parent_version": rec.parent_version,
                "precision": rec.precision,
                "data_sha256": rec.data_sha256,
                "git_commit": rec.git_commit,
            },
        )
        return rec

    def list_adapters(self) -> list[AdapterRecord]:
        rows = self._conn.execute(
            "SELECT * FROM adapter_registry ORDER BY published_at DESC"
        ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def get(self, version: str) -> AdapterRecord | None:
        row = self._conn.execute(
            "SELECT * FROM adapter_registry WHERE version = ?", (version,)
        ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def get_active(self) -> AdapterRecord | None:
        row = self._conn.execute(
            "SELECT * FROM adapter_registry WHERE is_active = 1 LIMIT 1"
        ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def promote(self, version: str, actor: str = "cli") -> AdapterRecord:
        target = self.get(version)
        if target is None:
            raise KeyError(f"Adapter version not found: {version}")
        prev = self.get_active()
        now = time.time()
        with self._conn:
            self._conn.execute("UPDATE adapter_registry SET is_active = 0")
            self._conn.execute(
                "UPDATE adapter_registry SET is_active = 1, publisher = ?, published_at = ? WHERE version = ?",
                (actor, now, version),
            )
            self._sync_serving_adapter_cur(target)
        self.audit.append(
            event_type="adapter.promoted",
            entity_id=version,
            actor=actor,
            payload={"previous_version": prev.version if prev else "base"},
        )
        updated = self.get(version)
        assert updated is not None
        return updated

    def rollback(self, version: str, actor: str = "cli", reason: str = "manual_rollback") -> AdapterRecord:
        target = self.get(version)
        if target is None:
            raise KeyError(f"Rollback target version not found: {version}")
        prev = self.get_active()
        now = time.time()
        with self._conn:
            self._conn.execute("UPDATE adapter_registry SET is_active = 0")
            self._conn.execute(
                "UPDATE adapter_registry SET is_active = 1, publisher = ?, published_at = ? WHERE version = ?",
                (actor, now, version),
            )
            self._sync_serving_adapter_cur(target)
        self.audit.append(
            event_type="adapter.rolled_back",
            entity_id=version,
            actor=actor,
            payload={"from_version": prev.version if prev else "base", "reason": reason},
        )
        updated = self.get(version)
        assert updated is not None
        return updated

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> AdapterRecord:
        return AdapterRecord(
            version=str(row["version"]),
            parent_version=str(row["parent_version"]),
            adapter_path=str(row["adapter_path"]),
            base_model=str(row["base_model"]),
            precision=str(row["precision"]),
            data_sha256=str(row["data_sha256"]),
            git_commit=str(row["git_commit"]),
            gate_report=json.loads(str(row["gate_report_json"] or "{}")),
            publisher=str(row["publisher"]),
            published_at=float(row["published_at"]),
            is_active=bool(row["is_active"]),
        )


def _call_live_api(api_url: str, action: str, version: str) -> tuple[int, str]:
    """Delegate promote/rollback to a running Wake-Sleep FastAPI server for live hot-swap."""
    url = f"{api_url.rstrip('/')}/v1/adapters/{version}/{action}"
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("WS_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=b"{}", headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return int(resp.status), resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return int(exc.code), body


def main() -> int:
    parser = argparse.ArgumentParser(description="Wake-Sleep Adapter Registry CLI")
    parser.add_argument("--db", default="data/memory_state.db", help="SQLite DB path")
    parser.add_argument(
        "--api-url",
        default=os.environ.get("WS_API_URL", ""),
        help="Optional running FastAPI base URL (e.g. http://127.0.0.1:8765) for immediate live hot-swap",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="List all registered adapter versions")
    p_prom = sub.add_parser("promote", help="Promote an adapter version to active")
    p_prom.add_argument("version")
    p_prom.add_argument("--actor", default="cli")
    p_rb = sub.add_parser("rollback", help="Roll back active adapter to a previous version")
    p_rb.add_argument("version")
    p_rb.add_argument("--actor", default="cli")
    p_rb.add_argument("--reason", default="manual_rollback")
    p_ver = sub.add_parser("verify-audit", help="Verify hash-chained audit log")
    p_ver.add_argument("--export-ndjson", default="")

    args = parser.parse_args()
    if args.api_url and args.cmd in ("promote", "rollback"):
        status, body = _call_live_api(args.api_url, args.cmd, args.version)
        print(body)
        return 0 if 200 <= status < 300 else 1

    reg = AdapterRegistry(args.db)
    try:
        if args.cmd == "list":
            print(json.dumps([r.model_dump() for r in reg.list_adapters()], indent=2))
            return 0
        if args.cmd == "promote":
            rec = reg.promote(args.version, actor=args.actor)
            print(json.dumps(rec.model_dump(), indent=2))
            return 0
        if args.cmd == "rollback":
            rec = reg.rollback(args.version, actor=args.actor, reason=args.reason)
            print(json.dumps(rec.model_dump(), indent=2))
            return 0
        if args.cmd == "verify-audit":
            if args.export_ndjson:
                verdict = reg.audit.export_ndjson(args.export_ndjson)
            else:
                verdict = reg.audit.verify_chain()
            print(verdict.model_dump_json(indent=2))
            return 0 if verdict.valid else 1
    finally:
        reg.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
