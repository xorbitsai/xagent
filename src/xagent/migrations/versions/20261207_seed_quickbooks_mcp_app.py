"""seed built-in QuickBooks (Composio OAuth) MCP connector

Revision ID: 20261207_seed_quickbooks
Revises: 20261207_mcp_oauth_account_identity
Create Date: 2026-12-07 00:00:00.000000

QuickBooks connects only through Composio's managed QuickBooks app
(ITDEV-1136), so unlike the other OAuth seeds no ``oauth_providers`` row is
created: there is no native Intuit client to configure.
"""

import logging
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

from xagent.builtin_identity import (
    builtin_provenance_identity,
    canonicalize_builtin_identity,
)

logger = logging.getLogger(__name__)

# revision identifiers, used by Alembic.
revision: str = "20261207_seed_quickbooks"
down_revision: Union[str, None] = "20261207_mcp_oauth_account_identity"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

PUBLIC_MCP_APPS_TABLE = sa.table(
    "public_mcp_apps",
    sa.column("app_id", sa.String),
    sa.column("name", sa.String),
    sa.column("description", sa.Text),
    sa.column("icon", sa.String),
    sa.column("transport", sa.String),
    sa.column("provider_name", sa.String),
    sa.column("category", sa.String),
    sa.column("oauth_scopes", sa.JSON),
    sa.column("is_visible_in_connector", sa.Boolean),
    sa.column("launch_config", sa.JSON),
)

APP_ID = "quickbooks"
BUILTIN_PROVENANCE = {
    "registry": "xagent",
    "app_id": APP_ID,
    "version": 1,
}

# Kept equal to the builtin registry's row (a test pins the two together).
ROW = {
    "app_id": APP_ID,
    "name": "QuickBooks",
    "description": (
        "Connect to QuickBooks Online to query customers, vendors, invoices, "
        "bills, payments and other records, run reports such as profit and "
        "loss, balance sheet and aged receivables, and create, update, void, "
        "delete or email records with confirmation."
    ),
    "icon": "https://www.google.com/s2/favicons?domain=quickbooks.intuit.com&sz=128",
    "transport": "oauth",
    "provider_name": APP_ID,
    "category": "Accounting",
    "oauth_scopes": ["com.intuit.quickbooks.accounting"],
    # The catalog still shows it only where its Composio settings are
    # configured (mcp_apps), so a deployment without them never offers it.
    "is_visible_in_connector": True,
    "launch_config": {
        "command": "python",
        "args": ["-m", "xagent.web.tools.mcp.quickbooks"],
        "builtin_provenance": BUILTIN_PROVENANCE,
    },
}


def _has_provenance(launch_config: object) -> bool:
    return isinstance(launch_config, dict) and builtin_provenance_identity(
        launch_config.get("builtin_provenance")
    ) == builtin_provenance_identity(BUILTIN_PROVENANCE)


def _columns(bind: sa.engine.Connection) -> set[str] | None:
    inspector = sa.inspect(bind)
    if "public_mcp_apps" not in set(inspector.get_table_names()):
        return None
    return {c["name"] for c in inspector.get_columns("public_mcp_apps")}


def upgrade() -> None:
    bind = op.get_bind()
    columns = _columns(bind)
    if columns is None:
        return
    # The provenance marker lives in launch_config, and it is what lets the
    # registry overlay and the connect flow tell this row from an operator's
    # own. Without the column the seeded row could not be trusted.
    if "launch_config" not in columns:
        raise RuntimeError(
            "Cannot seed builtin QuickBooks identity: "
            "public_mcp_apps.launch_config is required for provenance"
        )

    identity_keys = {
        canonicalize_builtin_identity(APP_ID),
        canonicalize_builtin_identity(ROW["name"]),
    }
    for existing in (
        bind.execute(
            sa.select(
                PUBLIC_MCP_APPS_TABLE.c.app_id,
                PUBLIC_MCP_APPS_TABLE.c.name,
                PUBLIC_MCP_APPS_TABLE.c.launch_config,
            )
        )
        .mappings()
        .all()
    ):
        if existing["app_id"] == APP_ID:
            if _has_provenance(existing["launch_config"]):
                return
            # An unprovenanced row on the exact app_id the builtin overlay
            # keys off is a misidentification risk: fail closed and leave it
            # for an operator to rename or remove before re-running.
            raise RuntimeError(
                "Cannot seed builtin QuickBooks connector: an existing "
                f"public_mcp_apps row with app_id={APP_ID!r} has no matching "
                "builtin_provenance"
            )
        if {
            canonicalize_builtin_identity(existing["app_id"]),
            canonicalize_builtin_identity(existing["name"]),
        } & identity_keys:
            # The connect flow rejects a catalog whose normalized id or name
            # collides with another row, so a seed here would be unconnectable.
            logger.warning(
                "Not seeding builtin %r: existing public_mcp_apps row "
                "app_id=%r name=%r collides with it after normalization",
                APP_ID,
                existing["app_id"],
                existing["name"],
            )
            return

    dropped_keys = sorted(set(ROW) - columns)
    if dropped_keys:
        logger.warning(
            "public_mcp_apps is missing columns %s; seeding %r without them",
            dropped_keys,
            APP_ID,
        )
    row = {k: v for k, v in ROW.items() if k in columns}
    bind.execute(sa.insert(PUBLIC_MCP_APPS_TABLE), [row])


def downgrade() -> None:
    bind = op.get_bind()
    columns = _columns(bind)
    if columns is None or "launch_config" not in columns:
        return
    existing = bind.execute(
        sa.select(PUBLIC_MCP_APPS_TABLE.c.launch_config).where(
            PUBLIC_MCP_APPS_TABLE.c.app_id == APP_ID
        )
    ).scalar_one_or_none()
    # Only the row carrying this migration's provenance is removed; an
    # operator's row under the same app_id stays. Connect-driven
    # MCPServer/UserMCPServer rows are cleaned up by the normal disconnect
    # path.
    if _has_provenance(existing):
        bind.execute(
            sa.delete(PUBLIC_MCP_APPS_TABLE).where(
                PUBLIC_MCP_APPS_TABLE.c.app_id == APP_ID
            )
        )
