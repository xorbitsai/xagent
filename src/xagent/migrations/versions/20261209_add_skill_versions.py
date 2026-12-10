"""add skill_blobs, skill_versions and skill_version_files for skill history

Existing skills get no rows.

MIGRATION_OVERLAP_REVIEW: three new tables, no change to existing ones. The
older release never reads or writes them and its models have no relationship
to them, so its reads and writes of users and user_skills are unaffected. A
user_skills or users row it deletes takes the rows of these tables with it
through ON DELETE CASCADE (SQLite connections enforce foreign keys), and the
SET NULL on actor_user_id keeps a version whose actor it deletes. Nothing in
this revision writes the tables; skills created or edited before version
recording exists simply have no versions. No backfill.

Revision ID: 20261209_skill_versions
Revises: 20261209_config_operations
Create Date: 2026-12-09

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "20261209_skill_versions"
down_revision: Union[str, None] = "20261209_config_operations"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

BLOBS = "skill_blobs"
VERSIONS = "skill_versions"
VERSION_FILES = "skill_version_files"
# (table, column) of every single-column index, in creation order.
INDEXES = (
    (VERSIONS, "user_id"),
    (VERSIONS, "actor_user_id"),
    (VERSION_FILES, "blob_id"),
)


def _index(table: str, column: str) -> str:
    return f"ix_{table}_{column}"


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    # ``users`` and ``user_skills`` are metadata-owned in Alembic-only
    # installations; these tables are then created from the models with them.
    if (
        not inspector.has_table("users")
        or not inspector.has_table("user_skills")
        or inspector.has_table(VERSIONS)
    ):
        return
    op.create_table(
        BLOBS,
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "skill_id",
            sa.Integer(),
            sa.ForeignKey("user_skills.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("size_bytes", sa.Integer(), nullable=False),
        sa.Column("content", sa.LargeBinary(), nullable=False),
        sa.UniqueConstraint(
            "skill_id", "sha256", name="uq_skill_blobs_skill_id_sha256"
        ),
    )
    op.create_table(
        VERSIONS,
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "skill_id",
            sa.Integer(),
            sa.ForeignKey("user_skills.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "user_id",
            sa.Integer(),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("skill_name", sa.String(100), nullable=False),
        sa.Column("version_no", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("actor_kind", sa.String(16), nullable=False),
        sa.Column(
            "actor_user_id",
            sa.Integer(),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("actor_key_prefix", sa.String(32), nullable=True),
        sa.Column("actor_source", sa.String(64), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.UniqueConstraint(
            "skill_id", "version_no", name="uq_skill_versions_skill_id_version_no"
        ),
        sqlite_autoincrement=True,
    )
    op.create_table(
        VERSION_FILES,
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "skill_version_id",
            sa.Integer(),
            sa.ForeignKey(f"{VERSIONS}.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("path", sa.String(500), nullable=False),
        sa.Column(
            "blob_id",
            sa.Integer(),
            sa.ForeignKey(f"{BLOBS}.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.UniqueConstraint(
            "skill_version_id",
            "path",
            name="uq_skill_version_files_skill_version_id_path",
        ),
    )
    for table, column in INDEXES:
        op.create_index(_index(table, column), table, [column])


def downgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    for table in (VERSION_FILES, VERSIONS, BLOBS):
        if not inspector.has_table(table):
            continue
        for index_table, column in INDEXES:
            if index_table == table:
                op.drop_index(_index(table, column), table_name=table)
        op.drop_table(table)
