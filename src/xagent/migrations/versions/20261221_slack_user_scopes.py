"""Request Slack user directory permissions for member mentions.

Revision ID: 20261221_slack_user_scopes
Revises: 20261217_tool_call_durations
"""

import json
import logging

import sqlalchemy as sa
from alembic import op

revision = "20261221_slack_user_scopes"
down_revision = "20261217_tool_call_durations"
branch_labels = None
depends_on = None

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


def _update_scopes(*, upgrade: bool) -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    # The app row mirrors the built-in registry. Authorizations without an
    # app_id use the provider row, which can contain operator customizations.
    for table_name, key, field in (
        ("public_mcp_apps", "app_id", "oauth_scopes"),
        ("oauth_providers", "provider_name", "default_scopes"),
    ):
        if not inspector.has_table(table_name) or not {key, field}.issubset(
            c["name"] for c in inspector.get_columns(table_name)
        ):
            continue
        table = sa.table(
            table_name, sa.column(key, sa.String), sa.column(field, sa.JSON)
        )
        slack = table.c[key] == "slack"
        # Read as text so a malformed SQLite value cannot abort the migration.
        query = (
            sa.select(sa.cast(table.c[field], sa.Text)).where(slack).with_for_update()
        )
        row = bind.execute(query).first()
        if row is None:
            continue
        try:
            scopes = json.loads(row[0]) if row[0] is not None else None
        except ValueError:
            scopes = row[0]  # Invalid JSON follows the same skip path as a non-list.
        if scopes is None:
            if not upgrade:
                continue
            scopes = PREVIOUS_SCOPES
        if not isinstance(scopes, list) or not all(isinstance(s, str) for s in scopes):
            logging.getLogger(__name__).warning(
                "Skipping invalid Slack scopes in %s", table_name
            )
            continue
        # Preserve explicit custom defaults, including old grants that already
        # requested one directory scope. App-specific OAuth also merges the
        # built-in scopes. Custom app-id-less flows need an operator review.
        # The previous migration could append channels:join last.
        if upgrade:
            if set(scopes) != set(PREVIOUS_SCOPES):
                continue
            updated = scopes + ADDED
        else:
            if set(scopes) != set(CURRENT_SCOPES):
                continue
            updated = [s for s in scopes if s not in ADDED]
        bind.execute(table.update().where(slack).values({field: updated}))


def upgrade() -> None:
    _update_scopes(upgrade=True)


def downgrade() -> None:
    _update_scopes(upgrade=False)
