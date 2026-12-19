"""update the QuickBooks connector description for the Composio tools surface

The QuickBooks connector now runs nine fixed Composio QuickBooks operations
(read customers, invoices and items, the profit and loss and balance sheet
reports, create a customer or an invoice, and email an invoice) instead of the
entity-generic query/update/void/delete tools, so a seeded catalog row's
description no longer says what the connector does.

Data-only: one column of one row, and only while it still holds the seeded
text, so an operator's own description is left alone. No table, column,
constraint or index change, no backfill, and no lock of its own beyond the
single-row update.

Offline rendering (``alembic upgrade --sql``) has no connection to inspect, so
the existence and column checks of the online path cannot run there; the guard
moves into the statement itself, which keeps the same "only the seeded text"
condition in both directions.

Revision ID: 20261218_update_quickbooks_description
Revises: 20261217_tool_call_durations
Create Date: 2026-12-18

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "20261218_update_quickbooks_description"
down_revision: Union[str, None] = "20261217_tool_call_durations"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# Data-only, and the older release serves through it: it reads the same
# public_mcp_apps row it read before, and the only write is one description
# string on the row whose app_id and previous description this revision names.
MIGRATION_OVERLAP_REVIEW: str = (
    "data-only update of one public_mcp_apps.description value, guarded by the "
    "published app_id and the exact previous text, so it is a single-row UPDATE "
    "on a table both releases already read and write; it adds no table, column, "
    "constraint or index, backfills nothing, and costs one row lock for the "
    "duration of that statement; the older release neither reads nor depends on "
    "the description it replaces (it only lists and launches the connector from "
    "the other columns), and a connect or a tool call started on either release "
    "is unaffected because no grant, token or runtime value is touched"
)

PUBLIC_MCP_APPS_TABLE = sa.table(
    "public_mcp_apps",
    sa.column("app_id", sa.String),
    sa.column("description", sa.Text),
)

APP_ID = "quickbooks"

PREVIOUS_DESCRIPTION = (
    "Connect to QuickBooks Online to query customers, vendors, invoices, bills, "
    "payments and other records, run reports such as profit and loss, balance "
    "sheet and aged receivables, and create, update, void, delete or email "
    "records with confirmation."
)
CURRENT_DESCRIPTION = (
    "Connect to QuickBooks Online to read the company's details, query "
    "customers, invoices and items, read the profit and loss and balance sheet "
    "reports, create customers and invoices, and email an invoice with "
    "confirmation."
)


def _columns_present(
    bind: sa.engine.Connection, table_name: str, required_columns: set[str]
) -> bool:
    """Whether ``table_name`` exists and has all of ``required_columns``.

    This migration must be a no-op (not an error) against a database mid-way
    through a schema this old, or an admin's reduced-schema table, rather than
    assume a table shape that matches only the current model.
    """
    inspector = sa.inspect(bind)
    if table_name not in set(inspector.get_table_names()):
        return False
    columns = {c["name"] for c in inspector.get_columns(table_name)}
    return required_columns.issubset(columns)


def _set_description_if_unchanged(
    bind: sa.engine.Connection, expected_current: str, new_value: str
) -> None:
    """Refresh the stale registry description on an already-seeded row,
    without clobbering a customization.

    ``description`` is not in admin_mcp's _BUILTIN_PROTECTED_FIELDS, so an
    operator can legitimately have edited it via the admin PATCH endpoint.
    Only overwrite when the persisted value still equals the last-known
    canonical value; an edited value matches neither the previous nor the
    current canonical value and is left alone in either direction.

    ``description`` is also excluded from builtin_mcp_registry.py's own
    _BUILTIN_EXECUTION_FIELD_NAMES drift sync (unlike oauth_scopes/
    launch_config/etc., which self-heal on every read), and the seed
    migration only ever inserts a row once -- so without this migration, an
    already-provisioned install's quickbooks row would keep describing the
    removed generic tools forever.
    """
    if not _columns_present(bind, "public_mcp_apps", {"app_id", "description"}):
        return

    bind.execute(
        sa.update(PUBLIC_MCP_APPS_TABLE)
        .where(
            PUBLIC_MCP_APPS_TABLE.c.app_id == APP_ID,
            PUBLIC_MCP_APPS_TABLE.c.description == expected_current,
        )
        .values(description=new_value)
    )


def _set_description_in_sql(expected_current: str, new_value: str) -> None:
    """Render the guarded UPDATE for offline (``--sql``) mode.

    There is no connection to inspect offline, so the same "still the seeded
    text" condition is emitted as the statement's own guard, with the app id
    and both texts inline: the rendered SQL rewrites the row only when it can
    still be the seeded one.
    """
    op.execute(
        sa.update(PUBLIC_MCP_APPS_TABLE)
        .where(
            PUBLIC_MCP_APPS_TABLE.c.app_id == op.inline_literal(APP_ID),
            PUBLIC_MCP_APPS_TABLE.c.description == op.inline_literal(expected_current),
        )
        .values(description=op.inline_literal(new_value))
    )


def upgrade() -> None:
    if op.get_context().as_sql:
        _set_description_in_sql(PREVIOUS_DESCRIPTION, CURRENT_DESCRIPTION)
        return
    _set_description_if_unchanged(
        op.get_bind(), PREVIOUS_DESCRIPTION, CURRENT_DESCRIPTION
    )


def downgrade() -> None:
    if op.get_context().as_sql:
        _set_description_in_sql(CURRENT_DESCRIPTION, PREVIOUS_DESCRIPTION)
        return
    _set_description_if_unchanged(
        op.get_bind(), CURRENT_DESCRIPTION, PREVIOUS_DESCRIPTION
    )
