"""Add task-scoped execution blobs and widen PostgreSQL event IDs.

Overlap: old processes ignore the new table and read bigint IDs as Python
integers. PostgreSQL takes an exclusive lock for the width change, so schedule
before enabling event storage on high-volume deployments. SQLite INTEGER
PRIMARY KEY already allocates signed 64-bit rowids.
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "20261228_execution_blobs"
down_revision = "20261222_slack_user_scopes"


def upgrade() -> None:
    if op.get_context().dialect.name == "postgresql":
        op.alter_column("task_execution_events", "id", type_=sa.BigInteger())
        op.execute("ALTER SEQUENCE task_execution_events_id_seq AS bigint")
    op.create_table(
        "task_execution_blobs",
        sa.Column(
            "task_id",
            sa.Integer(),
            sa.ForeignKey("tasks.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("kind", sa.String(64), primary_key=True),
        sa.Column("content_hash", sa.String(80), primary_key=True),
        sa.Column(
            "payload", sa.JSON().with_variant(JSONB(), "postgresql"), nullable=False
        ),
        sa.Column("payload_bytes", sa.BigInteger(), nullable=False),
    )


def downgrade() -> None:
    # Never discard live references or narrow IDs that no longer fit.
    if op.get_bind().scalar(sa.text("SELECT 1 FROM task_execution_blobs LIMIT 1")):
        raise RuntimeError("Cannot downgrade with live execution blobs")
    if op.get_context().dialect.name == "postgresql":
        op.alter_column("task_execution_events", "id", type_=sa.Integer())
        op.execute("ALTER SEQUENCE task_execution_events_id_seq AS integer")
    op.drop_table("task_execution_blobs")
