"""Rollback records for 20261222_slack_user_scopes only.

New databases stamp head and seed directly. Keep this release's snapshot
independent of the live catalog so both installation paths can record the
same ownership evidence without importing a revision at runtime.
"""

from __future__ import annotations

import json
from typing import NamedTuple

import sqlalchemy as sa

PREVIOUS_SCOPES = [
    "chat:write",
    "chat:write.public",
    "channels:read",
    "channels:history",
    "channels:join",
    "groups:read",
    "groups:history",
    "im:read",
    "im:history",
    "mpim:read",
    "mpim:history",
    "reactions:write",
    "files:write",
]
ADDED = ["users:read", "users:read.email"]
CURRENT_SCOPES = PREVIOUS_SCOPES + ADDED


CHANGES = sa.Table(
    "_slack_scope_changes_20261222",
    sa.MetaData(),
    sa.Column("target", sa.String(32), primary_key=True),
    sa.Column("identity", sa.JSON, nullable=False),
    sa.Column("before", sa.Text),
    sa.Column("installed", sa.JSON, nullable=False),
)


class SlackScopes(NamedTuple):
    table: sa.TableClause
    unchanged: sa.ColumnElement[bool]
    field: str
    identity: list[str]
    raw: str | None


def read_slack_scopes(bind: sa.Connection, name: str) -> SlackScopes | None:
    key, field = {
        "public_mcp_apps": ("app_id", "oauth_scopes"),
        "oauth_providers": ("provider_name", "default_scopes"),
    }[name]
    inspector = sa.inspect(bind)
    if not inspector.has_table(name):
        return None
    columns = {c["name"] for c in inspector.get_columns(name)}
    if not {key, field} <= columns:
        return None
    # The app generation survives normal edits but not deletion and recreation.
    # Older/reduced schemas may have only a logical key.
    ids = [c for c in ("id", "generation") if c in columns]
    table = sa.table(
        name, sa.column(key), sa.column(field, sa.JSON), *(sa.column(c) for c in ids)
    )
    # Cast before reading to tolerate malformed SQLite JSON.
    row = bind.execute(
        sa.select(
            sa.cast(table.c[field], sa.Text),
            *(sa.cast(table.c[c], sa.Text) for c in ids),
        )
        .where(table.c[key] == "slack")
        .with_for_update()
    ).first()
    if row is None:
        return None
    # SQLite ignores FOR UPDATE, so guard the write against concurrent edits
    # and replacement of the logical "slack" row too.
    unchanged = sa.and_(
        table.c[key] == "slack",
        *(
            sa.cast(table.c[c], sa.Text).is_not_distinct_from(value)
            for c, value in zip([field, *ids], row, strict=True)
        ),
    )
    return SlackScopes(table, unchanged, field, list(row[1:]), row[0])


def remember_change(
    bind: sa.Connection, row: SlackScopes, *, before: str | None, installed: list[str]
) -> None:
    CHANGES.create(bind, checkfirst=True)
    bind.execute(CHANGES.delete().where(CHANGES.c.target == row.table.name))
    bind.execute(
        CHANGES.insert().values(
            target=row.table.name,
            identity=row.identity,
            before=before,
            installed=installed,
        )
    )


def remember_fresh_slack_seed(bind: sa.Connection, name: str) -> None:
    """Called only for the Slack row just inserted by the fresh database seed."""
    row = read_slack_scopes(bind, name)
    if row is not None and row.raw and json.loads(row.raw) == CURRENT_SCOPES:
        remember_change(
            bind, row, before=json.dumps(PREVIOUS_SCOPES), installed=CURRENT_SCOPES
        )
