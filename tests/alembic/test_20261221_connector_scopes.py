from importlib import import_module

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

from tests.shared.postgres_disposable import disposable_database_factory
from xagent.web.models.database import Base


def check_schema(engine):
    migration = import_module("xagent.migrations.versions.20261221_connector_scopes")
    with engine.begin() as conn:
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
            assert Base.metadata.tables["user_oauth"].c.scope_decision.nullable
            migration.downgrade()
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
