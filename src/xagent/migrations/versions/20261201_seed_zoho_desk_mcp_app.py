"""seed built-in Zoho Desk (OAuth) MCP connector, hidden

Revision ID: 20261201_seed_zoho_desk
Revises: 20261201_user_oauth_account_prefs
Create Date: 2026-12-01 00:00:00.000000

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
revision: str = "20261201_seed_zoho_desk"
down_revision: Union[str, None] = "20261201_user_oauth_account_prefs"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

OAUTH_PROVIDERS_TABLE = sa.table(
    "oauth_providers",
    sa.column("provider_name", sa.String),
    sa.column("name", sa.String),
    sa.column("client_id", sa.String),
    sa.column("client_secret", sa.String),
    sa.column("auth_url", sa.String),
    sa.column("token_url", sa.String),
    sa.column("redirect_uri", sa.String),
    sa.column("userinfo_url", sa.String),
    sa.column("user_id_path", sa.String),
    sa.column("email_path", sa.String),
    sa.column("default_scopes", sa.JSON),
)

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

APP_ID = "zoho-desk"
BUILTIN_PROVENANCE = {
    "registry": "xagent",
    "app_id": APP_ID,
    "version": 1,
}

# Blank credentials make the runtime read ZOHO_DESK_CLIENT_ID,
# ZOHO_DESK_CLIENT_SECRET and ZOHO_DESK_REDIRECT_URI at request time. The
# token request always goes to the account's own data center
# (zoho_desk_oauth), so token_url only marks the row as configured.
PROVIDER_ROW = {
    "provider_name": APP_ID,
    "name": "Zoho Desk",
    "client_id": "",
    "client_secret": "",
    "auth_url": "https://accounts.zoho.com/oauth/v2/auth",
    "token_url": "https://accounts.zoho.com/oauth/v2/token",
    "redirect_uri": "",
    "userinfo_url": "",
    "user_id_path": "",
    "email_path": "",
    "default_scopes": [],
}

ROW = {
    "app_id": APP_ID,
    "name": "Zoho Desk",
    "description": (
        "Connect to Zoho Desk to search and read tickets, conversations and "
        "contacts, create and update tickets, reply to customers and add "
        "comments."
    ),
    "icon": "https://www.google.com/s2/favicons?domain=zoho.com&sz=128",
    "transport": "oauth",
    "provider_name": APP_ID,
    "category": "Support",
    "oauth_scopes": [
        "Desk.tickets.READ",
        "Desk.tickets.CREATE",
        "Desk.tickets.UPDATE",
        "Desk.contacts.READ",
        "Desk.search.READ",
        "Desk.basic.READ",
        "Desk.organization.READ",
    ],
    # Hidden until verified against a live organization
    # (xorbitsai/xagent-saas#3706).
    "is_visible_in_connector": False,
    "launch_config": {
        "command": "python",
        "args": ["-m", "xagent.web.tools.mcp.zoho_desk"],
        "env_mapping": {
            "ZOHO_DESK_ACCESS_TOKEN": "access_token",
            "ZOHO_DESK_DATA_CENTER": "zoho_desk_data_center",
            "ZOHO_DESK_ORG_ID": "zoho_desk_org_id",
        },
        "builtin_provenance": BUILTIN_PROVENANCE,
    },
}


def _has_provenance(launch_config: object) -> bool:
    return isinstance(launch_config, dict) and builtin_provenance_identity(
        launch_config.get("builtin_provenance")
    ) == builtin_provenance_identity(BUILTIN_PROVENANCE)


def _columns(bind: sa.engine.Connection, table: str) -> set[str] | None:
    inspector = sa.inspect(bind)
    if table not in set(inspector.get_table_names()):
        return None
    return {c["name"] for c in inspector.get_columns(table)}


def _insert_provider(bind: sa.engine.Connection) -> None:
    columns = _columns(bind, "oauth_providers")
    if columns is None or "provider_name" not in columns:
        return
    exists = bind.execute(
        sa.select(OAUTH_PROVIDERS_TABLE.c.provider_name).where(
            OAUTH_PROVIDERS_TABLE.c.provider_name == APP_ID
        )
    ).first()
    if exists is not None:
        # An operator-created row keeps its own credentials and settings.
        return
    row = {k: v for k, v in PROVIDER_ROW.items() if k in columns}
    bind.execute(sa.insert(OAUTH_PROVIDERS_TABLE), [row])


def _insert_app(bind: sa.engine.Connection) -> None:
    columns = _columns(bind, "public_mcp_apps")
    if columns is None:
        return
    # The provenance marker lives in launch_config, and it is what lets the
    # registry overlay and the connect flow tell this row from an operator's
    # own. Without the column the seeded row could not be trusted.
    if "launch_config" not in columns:
        raise RuntimeError(
            "Cannot seed builtin Zoho Desk identity: "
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
                "Cannot seed builtin Zoho Desk connector: an existing "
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


def upgrade() -> None:
    bind = op.get_bind()
    _insert_provider(bind)
    _insert_app(bind)


def downgrade() -> None:
    bind = op.get_bind()
    columns = _columns(bind, "public_mcp_apps")
    if columns is not None and "launch_config" in columns:
        existing = bind.execute(
            sa.select(PUBLIC_MCP_APPS_TABLE.c.launch_config).where(
                PUBLIC_MCP_APPS_TABLE.c.app_id == APP_ID
            )
        ).scalar_one_or_none()
        # Only the row carrying this migration's provenance is removed; an
        # operator's row under the same app_id stays. Connect-driven
        # MCPServer/UserMCPServer rows are cleaned up by the normal
        # disconnect path.
        if _has_provenance(existing):
            bind.execute(
                sa.delete(PUBLIC_MCP_APPS_TABLE).where(
                    PUBLIC_MCP_APPS_TABLE.c.app_id == APP_ID
                )
            )

    provider_columns = _columns(bind, "oauth_providers")
    if provider_columns is None or not {
        "provider_name",
        "client_id",
        "client_secret",
    }.issubset(provider_columns):
        return
    # The provider row is removed only while it still has blank credentials,
    # as seeded; one an operator filled in is kept.
    bind.execute(
        sa.delete(OAUTH_PROVIDERS_TABLE).where(
            OAUTH_PROVIDERS_TABLE.c.provider_name == APP_ID,
            sa.func.coalesce(OAUTH_PROVIDERS_TABLE.c.client_id, "") == "",
            sa.func.coalesce(OAUTH_PROVIDERS_TABLE.c.client_secret, "") == "",
        )
    )
