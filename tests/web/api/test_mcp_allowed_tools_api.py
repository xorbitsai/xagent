"""Owner tool allowlist for custom MCP servers, and tool listing on test."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from xagent.core.tools.adapters.vibe.mcp_adapter import MCPLoadResult
from xagent.web.api import mcp as mcp_module
from xagent.web.models.mcp import MCPServer, UserMCPServer
from xagent.web.models.user import User

from .conftest import _admin_headers, _direct_db_session, _register_second_user, client

pytestmark = pytest.mark.usefixtures("_test_db")

URL = "https://mcp.example.test/mcp"
NAME = "my-own-server"


def _create(headers: dict[str, str], **fields: Any):
    body: dict[str, Any] = {
        "name": NAME,
        "transport": "streamable_http",
        "config": {"url": URL},
    }
    body.update(fields)
    return client.post("/api/mcp/servers", json=body, headers=headers)


def _create_ok(headers: dict[str, str], **fields: Any) -> int:
    resp = _create(headers, **fields)
    assert resp.status_code == 201, resp.text
    return int(resp.json()["id"])


def _stored(server_id: int) -> Any:
    db = _direct_db_session()
    try:
        return db.query(MCPServer).filter(MCPServer.id == server_id).one().allowed_tools
    finally:
        db.close()


def _put(headers, server_id, tools):
    return client.put(
        f"/api/mcp/servers/{server_id}/allowed-tools",
        json={"allowed_tools": tools},
        headers=headers,
    )


def test_create_without_allowed_tools_stores_none():
    headers = _admin_headers()
    server_id = _create_ok(headers)
    assert _stored(server_id) is None
    listed = client.get(f"/api/mcp/servers/{server_id}", headers=headers).json()
    assert listed["allowed_tools"] is None


def test_created_server_is_personal_and_not_shared():
    headers = _admin_headers()
    server_id = _create_ok(headers, allowed_tools=["a", "b", "a"])
    db = _direct_db_session()
    try:
        links = (
            db.query(UserMCPServer)
            .filter(UserMCPServer.mcpserver_id == server_id)
            .all()
        )
        assert len(links) == 1
        assert links[0].is_owner is True
        assert links[0].user_id == db.query(User).one().id
    finally:
        db.close()
    assert _stored(server_id) == ["a", "b"]


def test_set_and_clear_allowed_tools():
    headers = _admin_headers()
    server_id = _create_ok(headers)

    resp = _put(headers, server_id, ["read_one", "read_two"])
    assert resp.status_code == 200, resp.text
    assert resp.json()["allowed_tools"] == ["read_one", "read_two"]
    assert _stored(server_id) == ["read_one", "read_two"]

    resp = client.delete(f"/api/mcp/servers/{server_id}/allowed-tools", headers=headers)
    assert resp.status_code == 200, resp.text
    assert resp.json()["allowed_tools"] is None
    assert _stored(server_id) is None


@pytest.mark.parametrize(
    "tools", [[], [""], ["  "], ["ok", 3], "tool", None, ["x" * 257]]
)
def test_invalid_allowed_tools_are_rejected(tools):
    headers = _admin_headers()
    server_id = _create_ok(headers, allowed_tools=["keep"])
    assert _put(headers, server_id, tools).status_code == 422
    assert _stored(server_id) == ["keep"]


def test_empty_allowlist_says_to_pick_a_tool():
    headers = _admin_headers()
    server_id = _create_ok(headers)
    resp = _put(headers, server_id, [])
    assert "Select at least one tool" in resp.text
    assert _create(headers, name="other", allowed_tools=[]).status_code == 422


def test_non_owner_cannot_change_or_clear():
    owner = _admin_headers()
    server_id = _create_ok(owner, allowed_tools=["keep"])
    other = _register_second_user()
    db = _direct_db_session()
    try:
        bob = db.query(User).filter(User.username == "bob").one()
        db.add(
            UserMCPServer(
                user_id=bob.id, mcpserver_id=server_id, is_owner=False, is_active=True
            )
        )
        db.commit()
    finally:
        db.close()

    assert _put(other, server_id, ["evil"]).status_code == 403
    assert (
        client.delete(
            f"/api/mcp/servers/{server_id}/allowed-tools", headers=other
        ).status_code
        == 403
    )
    assert _stored(server_id) == ["keep"]


def test_unlinked_user_gets_404_and_nothing_changes():
    owner = _admin_headers()
    server_id = _create_ok(owner, allowed_tools=["keep"])
    other = _register_second_user()
    assert _put(other, server_id, ["evil"]).status_code == 404
    assert (
        client.delete(
            f"/api/mcp/servers/{server_id}/allowed-tools", headers=other
        ).status_code
        == 404
    )
    assert _stored(server_id) == ["keep"]


def test_generic_update_cannot_touch_allowed_tools():
    headers = _admin_headers()
    server_id = _create_ok(headers, allowed_tools=["keep"])
    resp = client.put(
        f"/api/mcp/servers/{server_id}",
        json={"description": "x", "allowed_tools": ["evil"]},
        headers=headers,
    )
    assert resp.status_code == 200, resp.text
    assert _stored(server_id) == ["keep"]


def _raw_tool(name: str, description: Any, annotations: Any):
    from xagent.core.tools.adapters.vibe.mcp_adapter import classify_write_hint

    return SimpleNamespace(
        mcp_tool=SimpleNamespace(name=name, description=description),
        write_hint=classify_write_hint(annotations),
    )


@pytest.mark.asyncio
async def test_connection_test_lists_each_tool_with_its_hint(monkeypatch):
    tools = (
        _raw_tool("get_item", "Fetch one", {"readOnlyHint": True}),
        _raw_tool("drop_item", "Delete", {"destructiveHint": True}),
        _raw_tool("mystery", None, None),
        _raw_tool("both", "x" * 5000, {"readOnlyHint": True, "destructiveHint": True}),
    )

    async def fake_load(connection):
        return MCPLoadResult(tools=tools, loaded_servers=("test",), failures=())

    monkeypatch.setattr(mcp_module, "_load_mcp_connection_test_tools", fake_load)
    response = await mcp_module.test_mcp_connection(
        mcp_module.MCPConnectionTest(
            name="remote", transport="sse", config={"url": URL}
        )
    )

    assert response.success is True
    assert response.details["tool_count"] == 4
    listed = {t["name"]: t for t in response.details["tools"]}
    assert listed["get_item"] == {
        "name": "get_item",
        "description": "Fetch one",
        "read_only_hint": True,
    }
    assert listed["drop_item"]["read_only_hint"] is False
    assert listed["mystery"] == {
        "name": "mystery",
        "description": "",
        "read_only_hint": False,
    }
    assert listed["both"]["read_only_hint"] is False
    assert len(listed["both"]["description"]) == 1000


def _second_owner_link(server_id: int) -> None:
    _register_second_user()
    db = _direct_db_session()
    try:
        bob = db.query(User).filter(User.username == "bob").one()
        db.add(
            UserMCPServer(
                user_id=bob.id, mcpserver_id=server_id, is_owner=True, is_active=True
            )
        )
        db.commit()
    finally:
        db.close()


def test_shared_row_with_several_owner_links_is_refused():
    """The OAuth callback gives every connecting user an is_owner link."""
    headers = _admin_headers()
    server_id = _create_ok(headers, allowed_tools=["keep"])
    _second_owner_link(server_id)
    assert _put(headers, server_id, ["x"]).status_code == 403
    assert (
        client.delete(
            f"/api/mcp/servers/{server_id}/allowed-tools", headers=headers
        ).status_code
        == 403
    )
    assert _stored(server_id) == ["keep"]


@pytest.mark.parametrize(
    "auth", [{"app_id": "github"}, {"builtin_provenance": {"registry": "xagent"}}]
)
def test_server_claiming_a_catalog_identity_is_refused(auth):
    headers = _admin_headers()
    server_id = _create_ok(headers)
    db = _direct_db_session()
    try:
        db.query(MCPServer).filter(MCPServer.id == server_id).one().auth = auth
        db.commit()
    finally:
        db.close()
    assert _put(headers, server_id, ["x"]).status_code == 403
    assert _stored(server_id) is None


def test_server_named_like_a_catalog_app_is_refused():
    from xagent.web.models.public_mcp import PublicMCPApp

    headers = _admin_headers()
    server_id = _create_ok(headers, name="legacy-copy")
    db = _direct_db_session()
    try:
        db.add(
            PublicMCPApp(
                app_id="legacy-copy",
                name="Legacy Copy",
                description="d",
                transport="stdio",
                launch_config={"command": "npx"},
            )
        )
        db.commit()
    finally:
        db.close()
    assert _put(headers, server_id, ["x"]).status_code == 403


def test_server_whose_owner_set_is_emptied_before_the_write_is_refused(monkeypatch):
    """The owner set is re-queried inside the custom-server check (the link
    re-read after the lock is covered by the PostgreSQL race tests)."""
    headers = _admin_headers()
    server_id = _create_ok(headers, allowed_tools=["keep"])
    real = mcp_module._is_positively_custom_server

    def revoke_then_check(db, server, owner_user_id):
        db.query(UserMCPServer).filter(UserMCPServer.mcpserver_id == server_id).update(
            {"is_owner": False}
        )
        return real(db, server, owner_user_id)

    monkeypatch.setattr(mcp_module, "_is_positively_custom_server", revoke_then_check)
    assert _put(headers, server_id, ["x"]).status_code == 403
    assert _stored(server_id) == ["keep"]


def test_admin_who_is_not_the_owner_is_refused():
    admin = _admin_headers()
    other = _register_second_user()
    server_id = _create_ok(other, name="bobs-server", allowed_tools=["keep"])
    db = _direct_db_session()
    try:
        admin_id = db.query(User).filter(User.is_admin.is_(True)).one().id
        db.add(
            UserMCPServer(
                user_id=admin_id, mcpserver_id=server_id, is_owner=False, is_active=True
            )
        )
        db.commit()
    finally:
        db.close()
    assert _put(admin, server_id, ["x"]).status_code == 403
    assert (
        client.delete(
            f"/api/mcp/servers/{server_id}/allowed-tools", headers=admin
        ).status_code
        == 403
    )
    assert _stored(server_id) == ["keep"]


@pytest.mark.parametrize(
    "tools",
    [[" search"], ["search "], ["ok", ""], ["x" * 257], [f"t{i}" for i in range(501)]],
)
def test_create_and_set_reject_unusable_names_and_oversize_lists(tools):
    headers = _admin_headers()
    assert _create(headers, allowed_tools=tools).status_code == 422
    server_id = _create_ok(headers, name="plain")
    assert _put(headers, server_id, tools).status_code == 422
    assert _stored(server_id) is None


@pytest.mark.parametrize(
    "auth", [{"app_id": "github"}, {"builtin_provenance": {"registry": "xagent"}}]
)
def test_create_with_a_catalog_identity_cannot_carry_a_list(auth):
    headers = _admin_headers()
    resp = _create(headers, config={"url": URL, "auth": auth}, allowed_tools=["a"])
    assert resp.status_code == 400, resp.text


def test_listing_skips_unsavable_names_and_caps_the_count():
    tools = [_raw_tool("x" * 257, "d", None), _raw_tool(" padded", "d", None)]
    tools += [_raw_tool(f"t{i}", "d", None) for i in range(600)]
    described = mcp_module._describe_connection_test_tools(tools)
    assert len(described) == 500
    assert described[0]["name"] == "t0"


@pytest.mark.asyncio
async def test_connection_test_omits_tools_when_nothing_can_be_described(monkeypatch):
    async def fake_load(connection):
        return MCPLoadResult(
            tools=(SimpleNamespace(),), loaded_servers=("test",), failures=()
        )

    monkeypatch.setattr(mcp_module, "_load_mcp_connection_test_tools", fake_load)
    response = await mcp_module.test_mcp_connection(
        mcp_module.MCPConnectionTest(
            name="remote", transport="sse", config={"url": URL}
        )
    )
    assert "tools" not in response.details
