"""Tests for the read-only Azure Cosmos DB connector seed migration."""

import importlib.util
import json
import logging
from pathlib import Path
from unittest.mock import patch

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine, text


def _load_migration_module():
    migration_file = (
        Path(__file__).parent.parent.parent
        / "src/xagent/migrations/versions/20261118_seed_cosmos_mcp_app.py"
    )
    spec = importlib.util.spec_from_file_location(
        "seed_cosmos_migration", migration_file
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _operations(connection):
    return Operations(MigrationContext.configure(connection))


_COLUMNS = """
    id INTEGER PRIMARY KEY,
    app_id VARCHAR(100) NOT NULL UNIQUE,
    name VARCHAR(200) NOT NULL,
    description TEXT,
    icon VARCHAR(1000),
    transport VARCHAR(50) NOT NULL DEFAULT 'oauth',
    provider_name VARCHAR(50),
    category VARCHAR(100),
    oauth_scopes JSON,
    is_visible_in_connector BOOLEAN NOT NULL DEFAULT 1,
    launch_config JSON
"""


def _create_table(connection, columns: str = _COLUMNS):
    connection.execute(text(f"CREATE TABLE public_mcp_apps ({columns})"))


def _app_ids(connection):
    return set(connection.execute(text("SELECT app_id FROM public_mcp_apps")).scalars())


def _insert_custom(
    connection,
    *,
    app_id: str,
    name: str,
    launch_config: dict | None = None,
    visible: int = 0,
):
    connection.execute(
        text(
            "INSERT INTO public_mcp_apps (app_id, name, transport, "
            "is_visible_in_connector, launch_config) "
            "VALUES (:app_id, :name, 'stdio', :visible, :launch)"
        ),
        {
            "app_id": app_id,
            "name": name,
            "visible": visible,
            "launch": json.dumps(launch_config or {"command": "operator-cmd"}),
        },
    )


def _upgrade(migration, connection):
    with patch.object(migration, "op", _operations(connection)):
        migration.upgrade()


def test_upgrade_inserts_the_row(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _create_table(connection)
        _upgrade(migration, connection)
        row = (
            connection.execute(
                text(
                    "SELECT name, transport, provider_name, is_visible_in_connector, "
                    "launch_config FROM public_mcp_apps WHERE app_id='cosmos'"
                )
            )
            .mappings()
            .one()
        )
    assert row["name"] == "Azure Cosmos DB"
    assert row["transport"] == "stdio"
    assert row["provider_name"] is None
    # Hidden until verified against a live account.
    assert row["is_visible_in_connector"] == 0
    launch = json.loads(row["launch_config"])
    assert launch["args"] == ["-m", "xagent.web.tools.mcp.cosmos"]
    assert launch["builtin_provenance"] == {
        "registry": "xagent",
        "app_id": "cosmos",
        "version": 1,
    }


def test_seed_row_carries_no_secret():
    migration = _load_migration_module()
    launch_config = migration.ROW["launch_config"]
    assert set(launch_config) == {
        "command",
        "args",
        "required_env",
        "read_only_tools",
        "builtin_provenance",
    }
    assert launch_config["required_env"] == [
        "COSMOS_ENDPOINT",
        "COSMOS_KEY",
        "COSMOS_DATABASE",
    ]
    for forbidden in ("env", "headers", "auth"):
        assert forbidden not in launch_config


def test_seed_row_matches_registry():
    from xagent.web.builtin_mcp_registry import get_builtin_public_mcp_app_rows

    migration = _load_migration_module()
    registry_row = next(
        r for r in get_builtin_public_mcp_app_rows() if r["app_id"] == "cosmos"
    )
    # The migration is a frozen snapshot; connect_card display data is added
    # by the code-owned registry overlay and needs no migration.
    launch_config = dict(registry_row["launch_config"])
    launch_config.pop("connect_card")
    assert migration.ROW == {**registry_row, "launch_config": launch_config}


def test_seed_row_classifies_api_key():
    from xagent.web.mcp_apps import classify_app_auth

    migration = _load_migration_module()
    assert (
        classify_app_auth(migration.ROW["transport"], migration.ROW["launch_config"])
        == "api_key"
    )


def test_collision_identities_are_the_app_id_and_the_name():
    """The seed checks both the app_id and the display name for collisions
    after normalization; the name folds to a different identity than the id."""
    from xagent.builtin_identity import canonicalize_builtin_identity

    migration = _load_migration_module()
    assert canonicalize_builtin_identity(migration.APP_ID) == "cosmos"
    assert canonicalize_builtin_identity(migration.ROW["name"]) == "azure-cosmos-db"


def test_upgrade_is_idempotent(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _create_table(connection)
        _upgrade(migration, connection)
        _upgrade(migration, connection)
        count = connection.execute(
            text("SELECT COUNT(*) FROM public_mcp_apps WHERE app_id='cosmos'")
        ).scalar()
    assert count == 1


def test_missing_launch_config_column_fails_loudly(tmp_path):
    """The provenance marker lives in launch_config: dropping it silently
    would seed a row the registry overlay and the connect flow cannot trust."""
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    columns = _COLUMNS.replace("launch_config JSON", "extra TEXT")
    with engine.begin() as connection:
        _create_table(connection, columns)
        with pytest.raises(RuntimeError, match="launch_config"):
            _upgrade(migration, connection)
        assert _app_ids(connection) == set()


def test_missing_optional_column_warns_and_still_inserts(tmp_path, caplog):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    columns = "\n".join(
        line for line in _COLUMNS.splitlines() if "description" not in line
    )
    with engine.begin() as connection:
        _create_table(connection, columns)
        with caplog.at_level(logging.WARNING):
            _upgrade(migration, connection)
        assert "cosmos" in _app_ids(connection)
    assert any("missing columns" in r.getMessage() for r in caplog.records)


def test_existing_row_with_matching_provenance_is_left_alone(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _create_table(connection)
        _upgrade(migration, connection)
        connection.execute(text("UPDATE public_mcp_apps SET is_visible_in_connector=1"))
        _upgrade(migration, connection)
        rows = connection.execute(
            text(
                "SELECT is_visible_in_connector FROM public_mcp_apps "
                "WHERE app_id = 'cosmos'"
            )
        ).all()
    # The seed ships hidden; an operator who showed the row keeps it shown.
    assert [row[0] for row in rows] == [1]


def test_upgrade_refuses_an_exact_app_id_row_without_provenance(tmp_path):
    """A hand-made row under this exact app_id squats on the identity the
    builtin overlay keys off, so the seed fails closed (as the rocketlane and
    atlassian seeds do) instead of stamping the revision without seeding. The
    operator's row is left untouched."""
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _create_table(connection)
        _insert_custom(
            connection, app_id="cosmos", name="Operator Azure Cosmos DB", visible=1
        )
        with pytest.raises(RuntimeError, match="builtin_provenance"):
            _upgrade(migration, connection)
        row = (
            connection.execute(
                text(
                    "SELECT name, is_visible_in_connector, launch_config "
                    "FROM public_mcp_apps WHERE app_id='cosmos'"
                )
            )
            .mappings()
            .one()
        )
    assert row["name"] == "Operator Azure Cosmos DB"
    assert row["is_visible_in_connector"] == 1
    assert json.loads(row["launch_config"]) == {"command": "operator-cmd"}


@pytest.mark.parametrize(
    "app_id, name",
    [
        ("custom-cosmos", "Azure Cosmos DB"),
        ("custom-cosmos", "  azure   COSMOS db "),
        ("Cosmos", "Something Else"),
    ],
)
def test_normalized_identity_collision_with_another_row_skips_the_seed(
    tmp_path, caplog, app_id, name
):
    """The connect flow rejects a catalog whose normalized id/name collides
    with another row, so seeding next to one would only create a connector
    nobody can connect. Skip it, loudly, and leave the other row untouched."""
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _create_table(connection)
        _insert_custom(connection, app_id=app_id, name=name)
        with caplog.at_level(logging.WARNING):
            _upgrade(migration, connection)
        assert _app_ids(connection) == {app_id}
    assert any("collides" in r.getMessage() for r in caplog.records)


def test_downgrade_removes_the_seeded_row(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _create_table(connection)
        _upgrade(migration, connection)
        with patch.object(migration, "op", _operations(connection)):
            migration.downgrade()
        assert "cosmos" not in _app_ids(connection)


def test_downgrade_leaves_a_row_without_provenance_alone(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _create_table(connection)
        _insert_custom(connection, app_id="cosmos", name="Operator Azure Cosmos DB")
        with patch.object(migration, "op", _operations(connection)):
            migration.downgrade()
        assert "cosmos" in _app_ids(connection)


def test_upgrade_and_downgrade_no_op_without_table(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    migration = _load_migration_module()
    with engine.begin() as connection:
        _upgrade(migration, connection)
        with patch.object(migration, "op", _operations(connection)):
            migration.downgrade()
        tables = set(
            connection.execute(
                text("SELECT name FROM sqlite_master WHERE type='table'")
            ).scalars()
        )
    assert "public_mcp_apps" not in tables


def test_registry_row_matches_the_seeded_visibility() -> None:
    from xagent.web.builtin_mcp_registry import get_builtin_public_mcp_app_rows

    (row,) = [
        row for row in get_builtin_public_mcp_app_rows() if row["app_id"] == "cosmos"
    ]
    assert row["is_visible_in_connector"] is False
    assert _load_migration_module().ROW["is_visible_in_connector"] is False
