"""The grant account identity column migrates both ways."""

import importlib

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

MIGRATION = "xagent.migrations.versions.20261207_mcp_oauth_account_identity"


def _columns(inspector: sa.Inspector, table: str) -> set[str]:
    if table not in inspector.get_table_names():
        return set()
    return {column["name"] for column in inspector.get_columns(table)}


@pytest.mark.parametrize("table_present", [True, False])
def test_account_identity_column_migrates_both_ways(tmp_path, table_present):
    migration = importlib.import_module(MIGRATION)
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'm.db'}")
    metadata = sa.MetaData()
    sa.Table(
        "mcp_oauth_grants", metadata, sa.Column("id", sa.Integer, primary_key=True)
    )
    if table_present:
        metadata.create_all(engine)

    with (
        engine.begin() as connection,
        Operations.context(MigrationContext.configure(connection)),
    ):
        migration.upgrade()
        migration.upgrade()
        inspector = sa.inspect(connection)
        if table_present:
            assert "account_identity" in _columns(inspector, "mcp_oauth_grants")
        else:
            assert inspector.get_table_names() == []
        migration.downgrade()
        inspector = sa.inspect(connection)
        assert {
            table: _columns(inspector, table) for table in inspector.get_table_names()
        } == ({"mcp_oauth_grants": {"id"}} if table_present else {})
    engine.dispose()
