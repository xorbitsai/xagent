"""``shared_with_team`` on the /v1 MCP connector body."""

from typing import Any

import pytest
from sqlalchemy.exc import OperationalError

from xagent.web.models.mcp import MCPServer, UserMCPServer
from xagent.web.services import connector_team_scope

from ..conftest import _direct_db_session, client
from .test_mcp_servers import (
    _create_body,
    _get_one,
    _holder,
    _list,
    _list_hook,
    _seed,
)

pytestmark = pytest.mark.usefixtures("_test_db")


@pytest.fixture(autouse=True)
def _no_team_hooks():
    connector_team_scope.set_connector_team_hooks()
    yield
    connector_team_scope.set_connector_team_hooks()


@pytest.fixture
def bob():
    return _holder("bob")


@pytest.fixture
def carol():
    return _holder("carol")


def _raising_visibility(_db, _user_id):
    raise OperationalError("SELECT 1", {}, Exception("boom"))


def _counting_visibility(ids: set[int], calls: list[int]):
    def hook(_db, _user_id):
        calls.append(1)
        return {"mcp": set(ids), "custom_api": set()}

    return hook


@pytest.mark.parametrize("surface", ["list", "detail"])
@pytest.mark.parametrize(
    ("cell", "expected"),
    [
        ("own_not_shared", False),
        ("own_shared", True),
        ("team_only", True),
        ("no_hooks", False),
    ],
)
def test_shared_with_team_by_cell(bob, carol, cell, expected, surface):
    server_id = _seed("target", owner=carol if cell == "team_only" else bob)
    if cell == "own_not_shared":
        connector_team_scope.set_connector_team_hooks(visibility=_list_hook(set()))
    elif cell in ("own_shared", "team_only"):
        connector_team_scope.set_connector_team_hooks(
            visibility=_list_hook({server_id})
        )

    if surface == "list":
        body = next(row for row in _list(bob) if row["id"] == server_id)
    else:
        resp = _get_one(bob, server_id)
        assert resp.status_code == 200, resp.text
        body = resp.json()

    assert body["shared_with_team"] is expected
    if cell == "team_only":
        assert body["access"] == "team"


def test_hook_call_counts(bob, carol):
    own = _seed("own", owner=bob)
    team_only = _seed("team-only", owner=carol)
    calls: list[int] = []
    connector_team_scope.set_connector_team_hooks(
        visibility=_counting_visibility({team_only}, calls)
    )

    assert len(_list(bob)) == 2
    assert len(calls) == 1

    calls.clear()
    assert _get_one(bob, own).status_code == 200
    assert len(calls) == 1

    # A team-only row is shared by definition: the one call is the list hook
    # deciding whether the holder can see it, and the projection adds none.
    calls.clear()
    assert _get_one(bob, team_only).status_code == 200
    assert len(calls) == 1


def _write_create(bob, server_id):
    return client.post("/v1/mcp-servers", headers=bob.headers, json=_create_body())


def _write_update(bob, server_id):
    return client.patch(
        f"/v1/mcp-servers/{server_id}",
        headers=bob.headers,
        json={"description": "changed"},
    )


def _write_enable(bob, server_id):
    return client.put(
        f"/v1/mcp-servers/{server_id}/enabled",
        headers=bob.headers,
        json={"enabled": False},
    )


def _persisted(write: str, server_id: int) -> bool:
    db = _direct_db_session()
    try:
        if write == "create":
            return (
                db.query(MCPServer).filter(MCPServer.name == "new-connector").count()
                == 1
            )
        row: Any = db.get(MCPServer, server_id)
        if write == "update":
            return row.description == "changed"
        link = db.query(UserMCPServer).filter_by(mcpserver_id=server_id).one()
        return link.is_active is False
    finally:
        db.close()


@pytest.mark.parametrize(
    ("write", "call"),
    [("create", _write_create), ("update", _write_update), ("enable", _write_enable)],
)
def test_hook_failure_after_write_is_500_and_write_persists(bob, write, call):
    server_id = _seed("bobs", owner=bob)
    connector_team_scope.set_connector_team_hooks(visibility=_raising_visibility)

    resp = call(bob, server_id)

    assert resp.status_code == 500, resp.text
    assert resp.json()["error"]["code"] == "internal_error"
    assert _persisted(write, server_id)


def test_hook_failure_fails_own_detail(bob):
    server_id = _seed("bobs", owner=bob)
    connector_team_scope.set_connector_team_hooks(visibility=_raising_visibility)

    resp = _get_one(bob, server_id)

    assert resp.status_code == 500, resp.text
    assert resp.json()["error"]["code"] == "internal_error"
