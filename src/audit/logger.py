"""Tamper-evident hash-chained audit logger ordered by explicit monotonic seq.

Inspired by sentinel-mcp's audit chain: every memory state transition and
adapter registry promotion/rollback is chained via SHA-256(prev_hash || seq || payload),
supporting full chain verification (`verify_chain`) and NDJSON export.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

GENESIS_HASH = "0" * 64


class AuditEvent(BaseModel):
    seq: int
    event_type: str
    actor: str
    entity_id: str
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: float
    prev_hash: str
    event_hash: str


class AuditVerifyResult(BaseModel):
    valid: bool
    event_count: int
    head_seq: int
    head_hash: str
    error: str | None = None


def _compute_hash(
    seq: int,
    event_type: str,
    actor: str,
    entity_id: str,
    payload_json: str,
    timestamp: float,
    prev_hash: str,
    hmac_key: bytes | None = None,
) -> str:
    body = f"{seq}|{event_type}|{actor}|{entity_id}|{payload_json}|{timestamp:.6f}|{prev_hash}".encode(
        "utf-8"
    )
    if hmac_key:
        return hmac.new(hmac_key, body, hashlib.sha256).hexdigest()
    return hashlib.sha256(body).hexdigest()


class HashChainAuditLogger:
    """Append-only SQLite hash-chained audit log with verify and NDJSON export."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        hmac_key: str | None = None,
    ) -> None:
        self._conn = conn
        self._hmac_key = hmac_key.encode("utf-8") if hmac_key else None
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    prev_hash TEXT NOT NULL,
                    event_hash TEXT NOT NULL
                )
                """
            )

    def append(
        self,
        event_type: str,
        entity_id: str,
        payload: dict[str, Any] | None = None,
        actor: str = "system",
        timestamp: float | None = None,
    ) -> AuditEvent:
        now = timestamp if timestamp is not None else time.time()
        payload_dict = payload or {}
        payload_json = json.dumps(payload_dict, sort_keys=True, ensure_ascii=False)

        with self._conn:
            last = self._conn.execute(
                "SELECT seq, event_hash FROM audit_events ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            prev_hash = str(last[1]) if last is not None else GENESIS_HASH
            next_seq = int(last[0]) + 1 if last is not None else 1
            ev_hash = _compute_hash(
                seq=next_seq,
                event_type=event_type,
                actor=actor,
                entity_id=entity_id,
                payload_json=payload_json,
                timestamp=now,
                prev_hash=prev_hash,
                hmac_key=self._hmac_key,
            )
            self._conn.execute(
                """
                INSERT INTO audit_events (
                    seq, event_type, actor, entity_id, payload_json, timestamp, prev_hash, event_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (next_seq, event_type, actor, entity_id, payload_json, now, prev_hash, ev_hash),
            )

        return AuditEvent(
            seq=next_seq,
            event_type=event_type,
            actor=actor,
            entity_id=entity_id,
            payload=payload_dict,
            timestamp=now,
            prev_hash=prev_hash,
            event_hash=ev_hash,
        )

    def list_events(self, limit: int = 200) -> list[AuditEvent]:
        rows = self._conn.execute(
            """
            SELECT seq, event_type, actor, entity_id, payload_json, timestamp, prev_hash, event_hash
            FROM audit_events
            ORDER BY seq ASC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [
            AuditEvent(
                seq=int(r[0]),
                event_type=str(r[1]),
                actor=str(r[2]),
                entity_id=str(r[3]),
                payload=json.loads(str(r[4])),
                timestamp=float(r[5]),
                prev_hash=str(r[6]),
                event_hash=str(r[7]),
            )
            for r in rows
        ]

    def verify_chain(self) -> AuditVerifyResult:
        rows = self._conn.execute(
            """
            SELECT seq, event_type, actor, entity_id, payload_json, timestamp, prev_hash, event_hash
            FROM audit_events
            ORDER BY seq ASC
            """
        ).fetchall()
        if not rows:
            return AuditVerifyResult(
                valid=True, event_count=0, head_seq=0, head_hash=GENESIS_HASH
            )

        expected_prev = GENESIS_HASH
        expected_seq = 1
        head_hash = GENESIS_HASH
        for r in rows:
            seq = int(r[0])
            ev_type, actor, entity_id = str(r[1]), str(r[2]), str(r[3])
            payload_json, ts = str(r[4]), float(r[5])
            prev_hash, stored_hash = str(r[6]), str(r[7])

            if seq != expected_seq:
                return AuditVerifyResult(
                    valid=False,
                    event_count=len(rows),
                    head_seq=seq,
                    head_hash=stored_hash,
                    error=f"Sequence gap: expected seq={expected_seq}, got {seq}",
                )
            if prev_hash != expected_prev:
                return AuditVerifyResult(
                    valid=False,
                    event_count=len(rows),
                    head_seq=seq,
                    head_hash=stored_hash,
                    error=f"Broken prev_hash link at seq={seq}",
                )
            recomputed = _compute_hash(
                seq=seq,
                event_type=ev_type,
                actor=actor,
                entity_id=entity_id,
                payload_json=payload_json,
                timestamp=ts,
                prev_hash=prev_hash,
                hmac_key=self._hmac_key,
            )
            if not hmac.compare_digest(recomputed, stored_hash):
                return AuditVerifyResult(
                    valid=False,
                    event_count=len(rows),
                    head_seq=seq,
                    head_hash=stored_hash,
                    error=f"Hash mismatch (tampered payload) at seq={seq}",
                )
            expected_prev = stored_hash
            head_hash = stored_hash
            expected_seq += 1

        return AuditVerifyResult(
            valid=True,
            event_count=len(rows),
            head_seq=expected_seq - 1,
            head_hash=head_hash,
        )

    def export_ndjson(self, output_path: str | Path) -> AuditVerifyResult:
        verdict = self.verify_chain()
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        events = self.list_events(limit=100_000)
        with path.open("w", encoding="utf-8") as f:
            for ev in events:
                f.write(ev.model_dump_json() + "\n")
        return verdict
