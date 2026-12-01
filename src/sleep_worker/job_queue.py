"""Persistent single-flight Sleep job queue with crash recovery, timeout, and OOM handling."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from enum import Enum
from typing import Any

from pydantic import BaseModel


class SleepJobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    OOM_ROLLED_BACK = "oom_rolled_back"


class SleepJob(BaseModel):
    job_id: str
    status: SleepJobStatus
    replay_ratio: float
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    timeout_sec: float = 1800.0
    error: str | None = None
    result: dict[str, Any] | None = None


class SleepJobQueue:
    """SQLite-backed single-flight Sleep job queue."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sleep_jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    replay_ratio REAL NOT NULL,
                    created_at REAL NOT NULL,
                    started_at REAL,
                    finished_at REAL,
                    timeout_sec REAL NOT NULL DEFAULT 1800.0,
                    error TEXT,
                    result_json TEXT
                )
                """
            )

    def recover_stale_jobs(self, now: float | None = None) -> list[str]:
        """Mark interrupted or timed-out `running` jobs as FAILED after process restart."""
        ts = now if now is not None else time.time()
        recovered: list[str] = []
        with self._conn:
            rows = self._conn.execute(
                "SELECT job_id, started_at, timeout_sec FROM sleep_jobs WHERE status = ?",
                (SleepJobStatus.RUNNING.value,),
            ).fetchall()
            for r in rows:
                jid = str(r[0])
                self._conn.execute(
                    "UPDATE sleep_jobs SET status = ?, finished_at = ?, error = ? WHERE job_id = ?",
                    (
                        SleepJobStatus.FAILED.value,
                        ts,
                        "recovered_after_crash_or_timeout",
                        jid,
                    ),
                )
                recovered.append(jid)
        return recovered

    def has_running_job(self) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM sleep_jobs WHERE status = ? LIMIT 1",
            (SleepJobStatus.RUNNING.value,),
        ).fetchone()
        return row is not None

    def enqueue_and_start(self, replay_ratio: float, timeout_sec: float = 1800.0) -> SleepJob:
        """Atomically start a new Sleep job if no other job is currently RUNNING."""
        now = time.time()
        job_id = f"sleep_{uuid.uuid4().hex[:10]}"
        with self._conn:
            if self.has_running_job():
                raise RuntimeError("A sleep job is already running")
            self._conn.execute(
                """
                INSERT INTO sleep_jobs (
                    job_id, status, replay_ratio, created_at, started_at, timeout_sec
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (job_id, SleepJobStatus.RUNNING.value, replay_ratio, now, now, timeout_sec),
            )
        return SleepJob(
            job_id=job_id,
            status=SleepJobStatus.RUNNING,
            replay_ratio=replay_ratio,
            created_at=now,
            started_at=now,
            timeout_sec=timeout_sec,
        )

    def complete(self, job_id: str, result: dict[str, Any]) -> None:
        now = time.time()
        with self._conn:
            self._conn.execute(
                "UPDATE sleep_jobs SET status = ?, finished_at = ?, result_json = ? WHERE job_id = ?",
                (SleepJobStatus.COMPLETED.value, now, json.dumps(result, ensure_ascii=False), job_id),
            )

    def fail(self, job_id: str, error: str, oom: bool = False) -> None:
        now = time.time()
        status = SleepJobStatus.OOM_ROLLED_BACK if oom else SleepJobStatus.FAILED
        with self._conn:
            self._conn.execute(
                "UPDATE sleep_jobs SET status = ?, finished_at = ?, error = ? WHERE job_id = ?",
                (status.value, now, error, job_id),
            )

    def cancel(self, job_id: str) -> bool:
        now = time.time()
        with self._conn:
            cur = self._conn.execute(
                "UPDATE sleep_jobs SET status = ?, finished_at = ?, error = ? "
                "WHERE job_id = ? AND status IN (?, ?)",
                (
                    SleepJobStatus.CANCELLED.value,
                    now,
                    "cancelled_by_operator",
                    job_id,
                    SleepJobStatus.QUEUED.value,
                    SleepJobStatus.RUNNING.value,
                ),
            )
            return cur.rowcount > 0

    def get(self, job_id: str) -> SleepJob | None:
        r = self._conn.execute(
            """
            SELECT job_id, status, replay_ratio, created_at, started_at, finished_at,
                   timeout_sec, error, result_json
            FROM sleep_jobs WHERE job_id = ?
            """,
            (job_id,),
        ).fetchone()
        if r is None:
            return None
        return SleepJob(
            job_id=str(r[0]),
            status=SleepJobStatus(str(r[1])),
            replay_ratio=float(r[2]),
            created_at=float(r[3]),
            started_at=float(r[4]) if r[4] is not None else None,
            finished_at=float(r[5]) if r[5] is not None else None,
            timeout_sec=float(r[6]),
            error=str(r[7]) if r[7] is not None else None,
            result=json.loads(str(r[8])) if r[8] else None,
        )

    def list_jobs(self, limit: int = 50) -> list[SleepJob]:
        rows = self._conn.execute(
            """
            SELECT job_id, status, replay_ratio, created_at, started_at, finished_at,
                   timeout_sec, error, result_json
            FROM sleep_jobs ORDER BY created_at DESC LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [
            SleepJob(
                job_id=str(r[0]),
                status=SleepJobStatus(str(r[1])),
                replay_ratio=float(r[2]),
                created_at=float(r[3]),
                started_at=float(r[4]) if r[4] is not None else None,
                finished_at=float(r[5]) if r[5] is not None else None,
                timeout_sec=float(r[6]),
                error=str(r[7]) if r[7] is not None else None,
                result=json.loads(str(r[8])) if r[8] else None,
            )
            for r in rows
        ]
