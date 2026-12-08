"""``shared_with_team`` on the /v1 MCP connector body."""

import logging
from typing import Any

import pytest
from sqlalchemy.exc import OperationalError

from xagent.web.models.mcp import MCPServer, UserMCPServer
from xagent.web.services import connector_team_scope

from ..conftest import _direct_db_session, client
from .test_mcp_servers import (
    _access_hook,
    _create_body,
    _get_one,
    _holder,
    _key_prefix,
    _link,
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


def test_a_team_row_the_access_hook_admits_is_shared_without_the_list_hook(bob, carol):
    server_id = _seed("team-only", owner=carol)
    calls: list[int] = []
    # The list hook leaves the row out. The access hook admitting it through
    # the team is what makes it visible, and a team row is shared by definition.
    connector_team_scope.set_connector_team_hooks(
        access=_access_hook({server_id}),
        visibility=_counting_visibility(set(), calls),
    )

    resp = _get_one(bob, server_id)

    assert resp.status_code == 200, resp.text
    assert resp.json()["access"] == "team"
    assert resp.json()["shared_with_team"] is True
    assert calls == []


@pytest.mark.parametrize(
    "listed", [False, True], ids=["list_hook_omits", "list_hook_lists"]
)
def test_an_own_row_follows_the_list_hook_when_an_access_hook_is_installed(bob, listed):
    server_id = _seed("bobs", owner=bob)
    connector_team_scope.set_connector_team_hooks(
        access=_access_hook({server_id}),
        visibility=_list_hook({server_id} if listed else set()),
    )

    resp = _get_one(bob, server_id)

    assert resp.status_code == 200, resp.text
    assert resp.json()["access"] == "own"
    assert resp.json()["shared_with_team"] is listed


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


def _write_empty_update(bob, server_id):
    return client.patch(f"/v1/mcp-servers/{server_id}", headers=bob.headers, json={})


def _persisted(write: str, server_id: int) -> bool:
    db = _direct_db_session()
    try:
        if write == "create":
            return (
                db.query(MCPServer).filter(MCPServer.name == "new-connector").count()
                == 1
            )
        row: Any = db.get(MCPServer, server_id)
        if write in ("update", "empty_update"):
            return row.description == "changed"
        link = db.query(UserMCPServer).filter_by(mcpserver_id=server_id).one()
        return link.is_active is False
    finally:
        db.close()


def _created_id() -> int:
    db = _direct_db_session()
    try:
        return int(
            db.query(MCPServer.id).filter(MCPServer.name == "new-connector").one()[0]
        )
    finally:
        db.close()


_WRITE_LOG = "personal key mcp server write:"


def _write_lines(caplog) -> list[str]:
    return [
        r.getMessage() for r in caplog.records if r.getMessage().startswith(_WRITE_LOG)
    ]


_CHANGES = [
    ("update", _write_update),
    ("enable", _write_enable),
    ("empty_update", _write_empty_update),
]


def test_hook_failure_after_a_create_is_500_with_the_create_stored_and_logged(
    bob, caplog
):
    # A new connector has no id to ask about before the web function creates
    # it, so the team list hook is asked only after the create has committed.
    connector_team_scope.set_connector_team_hooks(visibility=_raising_visibility)

    with caplog.at_level(logging.INFO):
        resp = _write_create(bob, 0)

    assert resp.status_code == 500, resp.text
    assert resp.json()["error"]["code"] == "internal_error"
    assert _persisted("create", 0)
    assert _write_lines(caplog) == [
        f"{_WRITE_LOG} action=create key_prefix={_key_prefix(bob)} "
        f"user_id={bob.user_id} server_id={_created_id()}"
    ]


@pytest.mark.parametrize(("write", "call"), _CHANGES)
def test_hook_failure_before_a_change_is_500_and_nothing_is_written(bob, write, call):
    server_id = _seed("bobs", owner=bob)
    connector_team_scope.set_connector_team_hooks(visibility=_raising_visibility)

    resp = call(bob, server_id)

    assert resp.status_code == 500, resp.text
    assert resp.json()["error"]["code"] == "internal_error"
    assert not _persisted(write, server_id)


@pytest.mark.parametrize(("write", "call"), _CHANGES)
def test_a_change_asks_the_team_hook_once(bob, write, call):
    server_id = _seed("bobs", owner=bob)
    calls: list[int] = []
    connector_team_scope.set_connector_team_hooks(
        visibility=_counting_visibility({server_id}, calls)
    )

    resp = call(bob, server_id)

    assert resp.status_code == 200, resp.text
    assert len(calls) == 1
    assert resp.json()["shared_with_team"] is True


def _catalog_connector(bob, carol):
    return _seed("conn-auth-provider", owner=bob, auth={"provider": "acme"})


def _local_connector(bob, carol):
    return _seed("local", owner=bob, transport="stdio", url=None, command="launch")


def _linked_not_owned(bob, carol):
    server_id = _seed("carols", owner=carol)
    _link(bob, server_id, is_owner=False, is_active=True)
    return server_id


def _own_connector(bob, carol):
    return _seed("bobs", owner=bob)


# cell -> (seed, body, status, error code)
_REFUSED_BEFORE_THE_HOOK = {
    "catalog": (
        _catalog_connector,
        {"description": "x"},
        409,
        "connector_not_editable",
    ),
    "local_transport": (
        _local_connector,
        {"description": "x"},
        400,
        "transport_not_supported",
    ),
    "not_permitted": (
        _linked_not_owned,
        {"description": "x"},
        403,
        "connector_forbidden",
    ),
    "invalid_body": (_own_connector, {"description": None}, 400, "invalid_input"),
}


@pytest.mark.parametrize("cell", list(_REFUSED_BEFORE_THE_HOOK))
def test_a_refusal_without_a_lock_answers_before_a_failing_hook(bob, carol, cell):
    assert len(_REFUSED_BEFORE_THE_HOOK) == 4
    seed, body, status, code = _REFUSED_BEFORE_THE_HOOK[cell]
    server_id = seed(bob, carol)
    connector_team_scope.set_connector_team_hooks(visibility=_raising_visibility)

    resp = client.patch(f"/v1/mcp-servers/{server_id}", headers=bob.headers, json=body)

    assert resp.status_code == status, resp.text
    assert resp.json()["error"]["code"] == code


def test_hook_failure_fails_own_detail(bob):
    server_id = _seed("bobs", owner=bob)
    connector_team_scope.set_connector_team_hooks(visibility=_raising_visibility)

    resp = _get_one(bob, server_id)

    assert resp.status_code == 500, resp.text
    assert resp.json()["error"]["code"] == "internal_error"
