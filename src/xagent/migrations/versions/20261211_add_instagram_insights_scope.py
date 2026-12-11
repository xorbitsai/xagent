"""add instagram_manage_insights scope to the Instagram connector

Revision ID: 20261211_instagram_insights_scope
Revises: 20261209_kb_web_recrawl

The Instagram insights tools (ITDEV-1701, xagent-saas#4005) need
``instagram_manage_insights`` on a Facebook Login grant.

MIGRATION_OVERLAP_REVIEW: data only, no schema change. It rewrites the
built-in ``instagram`` row's ``oauth_scopes`` to the registry's new value and,
on a deployment that asks Meta for the registry's scopes (no Meta Login
Configuration, not Composio-backed), clears stored Instagram access tokens so
users reconnect and see the new permission. Composio-backed rows are kept:
their token is Composio's connected account id. Bare ``provider='meta'``
grants, which still satisfy Instagram, are left alone too: a user on one gets
the insights tools' "reconnect Instagram" error, and the reconnect writes a
newer ``instagram`` row that the tools then use. The older release never reads
``oauth_scopes`` from this row at authorize time (it takes the registry's), so
it keeps requesting its own scopes and only logs catalog drift; a cleared token
reads as disconnected on both releases, the same as any expired grant.
"""

import logging
import os
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

logger = logging.getLogger(__name__)

revision: str = "20261211_instagram_insights_scope"
down_revision: Union[str, None] = "20261209_kb_web_recrawl"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


PUBLIC_MCP_APPS_TABLE = sa.table(
    "public_mcp_apps",
    sa.column("app_id", sa.String),
    sa.column("oauth_scopes", sa.JSON),
)

USER_OAUTH_TABLE = sa.table(
    "user_oauth",
    sa.column("provider", sa.String),
    sa.column("access_token", sa.String),
    sa.column("token_type", sa.String),
)
# A Composio-backed row stores Composio's connected account id as its access
# token (composio_auth); clearing it would orphan the Composio connection.
COMPOSIO_TOKEN_TYPE = "composio"

APP_ID = "instagram"
NEW_SCOPE = "instagram_manage_insights"
PREVIOUS_SCOPES = [
    "pages_show_list",
    "pages_read_engagement",
    "instagram_basic",
    "instagram_content_publish",
]
CURRENT_SCOPES = [*PREVIOUS_SCOPES, NEW_SCOPE]

# Either one makes the authorize request send a Login Configuration instead
# of a scope list (auth._meta_login_config_id).
_LOGIN_CONFIGURATION_ENV_VARS = ("META_INSTAGRAM_CONFIG_ID", "META_CONFIG_ID")
_INSTAGRAM_AUTH_BACKEND_ENV = "XAGENT_INSTAGRAM_AUTH_BACKEND"


def _has_columns(bind: sa.engine.Connection, table: str, columns: set[str]) -> bool:
    inspector = sa.inspect(bind)
    if table not in set(inspector.get_table_names()):
        return False
    return columns.issubset({c["name"] for c in inspector.get_columns(table)})


def _set_scopes(bind: sa.engine.Connection, scopes: list[str]) -> None:
    """Keep the persisted row in step with the code registry.

    This does not change what is requested at authorize time: for a built-in
    app the registry is the source (see
    20260728_add_facebook_pages_read_user_content_scope). The write keeps
    validate_builtin_public_mcp_apps from reporting drift.
    """
    if not _has_columns(bind, "public_mcp_apps", {"app_id", "oauth_scopes"}):
        return
    bind.execute(
        sa.update(PUBLIC_MCP_APPS_TABLE)
        .where(PUBLIC_MCP_APPS_TABLE.c.app_id == APP_ID)
        .values(oauth_scopes=scopes)
    )


def _scopes_come_from_elsewhere() -> str | None:
    """Why a reconnect would not offer the new scope, if it would not.

    The Composio backend is checked first: new connections then go through
    Composio even where a Login Configuration is also set.
    """
    if os.environ.get(_INSTAGRAM_AUTH_BACKEND_ENV, "").strip().lower() == "composio":
        return (
            f"{_INSTAGRAM_AUTH_BACKEND_ENV}=composio: add "
            "instagram_business_manage_insights to the Composio Instagram auth "
            "config"
        )
    for env_var in _LOGIN_CONFIGURATION_ENV_VARS:
        if os.environ.get(env_var):
            return f"{env_var} is set: add {NEW_SCOPE} to that Meta Login Configuration"
    return None


def upgrade() -> None:
    bind = op.get_bind()
    _set_scopes(bind, CURRENT_SCOPES)

    reason = _scopes_come_from_elsewhere()
    if reason:
        # Clearing tokens would only make users reconnect into the same
        # permissions; leave them and say what has to change instead.
        logger.warning(
            "Existing Instagram grants were left connected. %s, then have "
            "users reconnect Instagram to use the insights tools.",
            reason,
        )
        return

    if not _has_columns(bind, "user_oauth", {"provider", "access_token"}):
        return
    # Meta's token response carries no scope, so a stored grant cannot be
    # checked for the new permission; every one predates it.
    statement = sa.update(USER_OAUTH_TABLE).where(USER_OAUTH_TABLE.c.provider == APP_ID)
    # A table that predates token_type holds no Composio rows.
    if _has_columns(bind, "user_oauth", {"token_type"}):
        statement = statement.where(
            sa.or_(
                USER_OAUTH_TABLE.c.token_type.is_(None),
                USER_OAUTH_TABLE.c.token_type != COMPOSIO_TOKEN_TYPE,
            )
        )
    bind.execute(statement.values(access_token=""))


def downgrade() -> None:
    # Cleared tokens are not restored: users reconnect either way.
    _set_scopes(op.get_bind(), PREVIOUS_SCOPES)
