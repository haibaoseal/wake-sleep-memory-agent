"""Initial Wake-Sleep SQLite schema (memories, transitions, audit, registry, sleep_jobs).

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-02
"""

from __future__ import annotations

from alembic import op

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS memories (
            memory_id TEXT PRIMARY KEY,
            entity_key TEXT NOT NULL,
            conflict_group TEXT NOT NULL,
            content TEXT NOT NULL,
            fact_value TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL,
            consolidation_cycle INTEGER NOT NULL DEFAULT 0,
            timestamp REAL NOT NULL,
            source TEXT NOT NULL DEFAULT 'wake_interaction',
            metadata_json TEXT NOT NULL DEFAULT '{}'
        )
        """
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_memories_entity_key ON memories(entity_key)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_memories_status ON memories(status)")
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS state_transitions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            memory_id TEXT NOT NULL,
            entity_key TEXT NOT NULL,
            old_status TEXT NOT NULL,
            new_status TEXT NOT NULL,
            reason TEXT NOT NULL,
            cycle INTEGER NOT NULL DEFAULT 0,
            timestamp REAL NOT NULL
        )
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS sleep_runs (
            cycle INTEGER PRIMARY KEY,
            decision TEXT
        )
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS serving_adapter (
            slot INTEGER PRIMARY KEY,
            cycle INTEGER,
            version TEXT,
            path TEXT,
            base TEXT
        )
        """
    )
    op.execute(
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
    op.execute(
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
    op.execute(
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


def downgrade() -> None:
    for table in (
        "sleep_jobs",
        "adapter_registry",
        "audit_events",
        "serving_adapter",
        "sleep_runs",
        "state_transitions",
        "memories",
    ):
        op.execute(f"DROP TABLE IF EXISTS {table}")
