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
    # Metadata may have created the whole schema already, or Alembic may
    # run before the metadata-owned task tables exist. Offline SQL targets
    # an existing installation and cannot inspect its schema.
    context = op.get_context()
    schema = None if context.as_sql else sa.inspect(op.get_bind())
    if context.dialect.name == "postgresql" and (
        schema is None or schema.has_table("task_execution_events")
    ):
        op.alter_column("task_execution_events", "id", type_=sa.BigInteger())
        op.execute("ALTER SEQUENCE task_execution_events_id_seq AS bigint")
    if schema is not None and (
        not schema.has_table("tasks") or schema.has_table("task_execution_blobs")
    ):
        return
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
    # Offline SQL cannot check for live references before dropping the table.
    if op.get_context().as_sql:
        raise RuntimeError("Execution blob downgrade requires an online connection")
    bind = op.get_bind()
    schema = sa.inspect(bind)
    has_blobs = schema.has_table("task_execution_blobs")
    if has_blobs and bind.scalar(sa.text("SELECT 1 FROM task_execution_blobs LIMIT 1")):
        raise RuntimeError("Cannot downgrade with live execution blobs")
    if bind.dialect.name == "postgresql" and schema.has_table("task_execution_events"):
        op.alter_column("task_execution_events", "id", type_=sa.Integer())
        op.execute("ALTER SEQUENCE task_execution_events_id_seq AS integer")
    if has_blobs:
        op.drop_table("task_execution_blobs")
