"""Add inverted entity-term index and monotonic serving_adapter generation column.

Revision ID: 0002_entity_idx_gen
Revises: 0001_initial
Create Date: 2026-12-11
"""

from __future__ import annotations

from alembic import op

revision = "0002_entity_idx_gen"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS memory_entity_terms (
            term TEXT NOT NULL,
            memory_id TEXT NOT NULL,
            is_entity_key INTEGER NOT NULL DEFAULT 1,
            PRIMARY KEY (term, memory_id)
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_memory_entity_terms_term "
        "ON memory_entity_terms(term, is_entity_key)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_memory_entity_terms_mid "
        "ON memory_entity_terms(memory_id)"
    )
    conn = op.get_bind()
    cols = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(serving_adapter)").fetchall()}
    if "generation" not in cols:
        op.execute("ALTER TABLE serving_adapter ADD COLUMN generation INTEGER NOT NULL DEFAULT 0")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS idx_memory_entity_terms_mid")
    op.execute("DROP INDEX IF EXISTS idx_memory_entity_terms_term")
    op.execute("DROP TABLE IF EXISTS memory_entity_terms")
