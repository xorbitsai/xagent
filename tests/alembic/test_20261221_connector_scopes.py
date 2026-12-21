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
        if conn.dialect.name == "postgresql":
            conn.execute(sa.text("SET LOCAL lock_timeout = '7s'"))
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
            decision = sa.Table(
                "user_oauth", sa.MetaData(), autoload_with=conn
            ).c.scope_decision
            assert isinstance(decision.type, sa.JSON)
            assert decision.nullable
            # Bind None with the model type, not the reflected JSON defaults.
            value = sa.bindparam(
                "value",
                None,
                type_=Base.metadata.tables["user_oauth"].c.scope_decision.type,
            )
            conn.execute(
                sa.text("UPDATE user_oauth SET scope_decision = :value").bindparams(
                    value
                )
            )
            assert (
                conn.scalar(
                    sa.text(
                        "SELECT count(*) FROM user_oauth WHERE scope_decision IS NULL"
                    )
                )
                == 2
            )
            if conn.dialect.name == "postgresql":
                assert conn.scalar(sa.text("SHOW lock_timeout")) == "7s"
                conn.execute(sa.text("SET LOCAL lock_timeout = '11s'"))
            migration.downgrade()
            if conn.dialect.name == "postgresql":
                assert conn.scalar(sa.text("SHOW lock_timeout")) == "11s"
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


def _offline_sql(direction: str) -> str:
    migration = import_module("xagent.migrations.versions.20261221_connector_scopes")
    sql = StringIO()
    with Operations.context(
        MigrationContext.configure(
            dialect_name="postgresql", opts={"as_sql": True, "output_buffer": sql}
        )
    ):
        getattr(migration, direction)()
    return sql.getvalue()


def test_offline_postgresql():
    upgrade = _offline_sql("upgrade")
    downgrade = _offline_sql("downgrade")
    timeout = "SET LOCAL lock_timeout = '3s'"
    assert upgrade.index(timeout) < upgrade.index("CREATE TABLE actor_scope_requests")
    assert "ADD COLUMN scope_decision JSON" in upgrade
    assert downgrade.index(timeout) < downgrade.index("DROP COLUMN scope_decision")
    assert "DROP TABLE actor_scope_requests" in downgrade


@pytest.mark.postgresql
def test_offline_sql_restores_timeout_for_adjacent_revisions():
    # Alembic runs the offline range in one transaction. The next revision
    # must see the operator's previous setting, even when it differs from RESET.
    with disposable_database_factory("xagent_scope_sql") as make:
        with make("timeout").begin() as conn:
            conn.exec_driver_sql("CREATE TABLE user_oauth (id INTEGER PRIMARY KEY)")
            conn.exec_driver_sql("SET LOCAL lock_timeout = '9s'")
            conn.exec_driver_sql(_offline_sql("upgrade"))
            assert conn.scalar(sa.text("SHOW lock_timeout")) == "9s"
            conn.exec_driver_sql("SET LOCAL lock_timeout = '13s'")
            conn.exec_driver_sql(_offline_sql("downgrade"))
            assert conn.scalar(sa.text("SHOW lock_timeout")) == "13s"
