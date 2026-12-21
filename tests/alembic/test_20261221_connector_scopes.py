from importlib import import_module
from io import StringIO

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

from tests.shared.postgres_disposable import disposable_database_factory
from xagent.web.models.database import Base


def check_schema(engine):
    migration = import_module("xagent.migrations.versions.20261221_connector_scopes")
    with engine.begin() as conn:
        # Partial legacy databases are completed later by metadata.create_all.
        with Operations.context(MigrationContext.configure(conn)):
            migration.upgrade()
            assert sa.inspect(conn).has_table("actor_scope_requests")
            assert not sa.inspect(conn).has_table("user_oauth")
            migration.downgrade()
            assert not sa.inspect(conn).has_table("actor_scope_requests")
        conn.execute(sa.text("CREATE TABLE user_oauth (id INTEGER PRIMARY KEY)"))
        conn.execute(sa.text("INSERT INTO user_oauth (id) VALUES (1)"))
        with Operations.context(MigrationContext.configure(conn)):
            migration.upgrade()
            migration.upgrade()
            conn.execute(sa.text("INSERT INTO user_oauth (id) VALUES (2)"))
            assert conn.execute(
                sa.text("SELECT scope_decision FROM user_oauth")
            ).scalars().all() == [None, None]
            table = "actor_scope_requests"
            assert {c["name"] for c in sa.inspect(conn).get_columns(table)} == set(
                Base.metadata.tables[table].columns.keys()
            )
            assert sa.inspect(conn).get_pk_constraint(table)["constrained_columns"] == [
                "owner_app"
            ]
            assert all(not c["nullable"] for c in sa.inspect(conn).get_columns(table))
            if conn.dialect.name == "postgresql":
                assert conn.scalar(sa.text("SHOW lock_timeout")) == "3s"
                conn.execute(sa.text("SET LOCAL lock_timeout = '0'"))
            assert Base.metadata.tables["user_oauth"].c.scope_decision.nullable
            migration.downgrade()
            if conn.dialect.name == "postgresql":
                assert conn.scalar(sa.text("SHOW lock_timeout")) == "3s"
            assert not sa.inspect(conn).has_table(table)
            assert conn.scalar(sa.text("SELECT count(*) FROM user_oauth")) == 2
            assert [c["name"] for c in sa.inspect(conn).get_columns("user_oauth")] == [
                "id"
            ]


def test_scope_schema_sqlite():
    check_schema(sa.create_engine("sqlite://"))


@pytest.mark.postgresql
def test_scope_schema_postgresql():
    with disposable_database_factory("xagent_scope_mig") as make:
        check_schema(make("scope"))


def test_offline_postgresql():
    migration = import_module("xagent.migrations.versions.20261221_connector_scopes")
    sql = StringIO()
    with Operations.context(
        MigrationContext.configure(
            dialect_name="postgresql", opts={"as_sql": True, "output_buffer": sql}
        )
    ):
        migration.upgrade()
        migration.downgrade()
    statements = sql.getvalue()
    assert statements.count("SET LOCAL lock_timeout") == 2
    assert "CREATE TABLE actor_scope_requests" in statements
    assert "ADD COLUMN scope_decision" in statements
    assert "DROP COLUMN scope_decision" in statements
    assert "DROP TABLE actor_scope_requests" in statements
