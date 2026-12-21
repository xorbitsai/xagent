"""Request Slack user directory permissions for member mentions.

Revision ID: 20261221_slack_user_scopes
Revises: 20261217_tool_call_durations
"""

import json
import logging

import sqlalchemy as sa
from alembic import op

from xagent.migrations.slack_scope_history import (
    ADDED,
    CHANGES,
    PREVIOUS_SCOPES,
    read_slack_scopes,
    remember_change,
)

revision = "20261221_slack_user_scopes"
down_revision = "20261217_tool_call_durations"
branch_labels = None
depends_on = None


def _update_scopes(*, upgrade: bool) -> None:
    bind = op.get_bind()
    if not upgrade and not sa.inspect(bind).has_table(CHANGES.name):
        return
    for name in ("public_mcp_apps", "oauth_providers"):
        row = read_slack_scopes(bind, name)
        if row is None:
            continue
        try:
            scopes = json.loads(row.raw) if row.raw is not None else None
        except ValueError:
            scopes = row.raw
        # The admin API persists an explicit clear as JSON null. Only SQL
        # NULL is uninitialized. A typed JSON read would conflate the two.
        if row.raw is not None and scopes is None:
            continue
        if scopes is not None and (
            not isinstance(scopes, list) or not all(isinstance(s, str) for s in scopes)
        ):
            logging.getLogger(__name__).warning(
                "Skipping invalid Slack scopes in %s", name
            )
            continue

        updated: object
        if upgrade:
            # Older revisions could append channels:join last. Keep that order.
            if scopes is not None and set(scopes) != set(PREVIOUS_SCOPES):
                continue
            installed = (PREVIOUS_SCOPES if scopes is None else scopes) + ADDED
            updated = installed
        else:
            saved = bind.execute(
                sa.select(CHANGES).where(CHANGES.c.target == name)
            ).first()
            if (
                saved is None
                or saved.identity != row.identity
                or saved.installed != scopes
            ):
                continue
            # Preserve SQL NULL separately from JSON null.
            updated = sa.null() if saved.before is None else json.loads(saved.before)
        result = bind.execute(
            row.table.update().where(row.unchanged).values({row.field: updated})
        )
        if upgrade and result.rowcount:
            remember_change(bind, row, before=row.raw, installed=installed)


def upgrade() -> None:
    _update_scopes(upgrade=True)


def downgrade() -> None:
    _update_scopes(upgrade=False)
    CHANGES.drop(op.get_bind(), checkfirst=True)
