"""A provisional MCP server (``pending_connect_until``) is never visible or loaded.

An embedding application can create a server only so its owner can sign in with
MCP OAuth before the server is shown. Until the application clears the marker,
the server must not be listed, loaded into a task or started by a connector
session, even when it already holds a valid OAuth grant and the agent selects
every MCP server.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from xagent.core.execution_scope import ExecutionScope
from xagent.core.tools.adapters.vibe import mcp_tools
from xagent.core.tools.adapters.vibe.factory import ToolFactory
from xagent.core.utils.encryption import encrypt_value
from xagent.web.api.mcp import get_mcp_servers
from xagent.web.models.database import Base
from xagent.web.models.mcp import MCPServer, UserMCPServer
from xagent.web.models.mcp_oauth import MCPOAuthClient, MCPOAuthGrant
from xagent.web.models.user import User
from xagent.web.services.connector_runtime import _load_visible_runtime_connectors
from xagent.web.services import mcp_connector_session
from xagent.web.services.mcp_connector_session import (
    ConnectorToolsOutcome,
    ConnectorToolsResult,
    find_visible_server,
    list_connector_tools,
)
from xagent.web.services.mcp_server_management import (
    _visible_mcp_listing,
    resolve_holder_connector,
)
from xagent.web.tools.config import WebToolConfig

ISSUER = "https://issuer.example"
PENDING_URL = "https://pending.example/mcp"
OPEN_URL = "https://open.example/mcp"


def _add_server(db, user, *, name: str, url: str, pending: bool):
    server = MCPServer.from_config(
        {
            "name": name,
            "managed": "external",
            "transport": "streamable_http",
            "url": url,
            "auth": {
                "type": "mcp_oauth",
                "resource": url,
                "issuer": ISSUER,
                "client_id": "client",
                "scope": "read",
            },
        }
    )
    if pending:
        server.pending_connect_until = datetime.now(timezone.utc) + timedelta(hours=1)
    db.add(server)
    db.flush()
    db.add(
        UserMCPServer(
            user_id=int(user.id),
            mcpserver_id=int(server.id),
            is_owner=True,
            is_active=True,
        )
    )
    client = MCPOAuthClient(
        mcp_server_id=int(server.id),
        issuer=ISSUER,
        authorization_endpoint=f"{ISSUER}/authorize",
        token_endpoint=f"{ISSUER}/token",
        client_id="client",
        token_endpoint_auth_method="none",
        redirect_uri="https://xagent.example/callback",
    )
    db.add(client)
    db.flush()
    # A valid, unexpired grant: the marker, not a missing credential, keeps it out.
    db.add(
        MCPOAuthGrant(
            mcp_server_id=int(server.id),
            user_id=int(user.id),
            mcp_oauth_client_id=int(client.id),
            resource_owner_key=f"xagent:user:{user.id}",
            issuer=ISSUER,
            resource=url,
            scope="read",
            access_token=encrypt_value(f"{name}-token"),
            expires_at=datetime(2099, 1, 1, tzinfo=timezone.utc),
            status="active",
        )
    )
    return server


@pytest.fixture()
def seeded(tmp_path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'pending.db'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    db = session_factory()
    user = User(username="owner", password_hash="x", is_admin=False)
    db.add(user)
    db.commit()
    db.refresh(user)
    pending = _add_server(
        db, user, name="pending-server", url=PENDING_URL, pending=True
    )
    open_ = _add_server(db, user, name="open-server", url=OPEN_URL, pending=False)
    db.commit()
    try:
        yield SimpleNamespace(
            db=db,
            user=user,
            pending=pending,
            open=open_,
            session_factory=session_factory,
            workspace_dir=str(tmp_path / "workspace"),
        )
    finally:
        db.close()
        engine.dispose()


def _config(seeded) -> WebToolConfig:
    # No tool-selection spec: the agent has no ``tool_categories`` restriction,
    # so every visible MCP server is requested.
    return WebToolConfig(
        db=seeded.db,
        db_factory=seeded.session_factory,
        request=None,
        user=seeded.user,
        user_id=int(seeded.user.id),
        workspace_config={"base_dir": seeded.workspace_dir, "task_id": "1"},
    )


def _names(configs: list[dict]) -> set[str]:
    return {config["name"] for config in configs}


# --- Listings --------------------------------------------------------------


def test_a_pending_server_is_not_listed(seeded) -> None:
    listed = get_mcp_servers(current_user=seeded.user, db=seeded.db)
    assert {item.name for item in listed} == {"open-server"}

    rows, _ = _visible_mcp_listing(seeded.db, int(seeded.user.id))
    assert {server.name for server, _link in rows} == {"open-server"}
    assert (
        resolve_holder_connector(seeded.db, int(seeded.user.id), int(seeded.pending.id))
        is None
    )


def test_clearing_the_marker_makes_the_server_a_normal_one(seeded) -> None:
    seeded.pending.pending_connect_until = None
    seeded.db.commit()

    listed = get_mcp_servers(current_user=seeded.user, db=seeded.db)
    assert {item.name for item in listed} == {"open-server", "pending-server"}


def test_runtime_connector_views_leave_out_a_pending_server(seeded) -> None:
    visible = _load_visible_runtime_connectors(seeded.db, user_id=int(seeded.user.id))
    ids = {ref.connector_id for ref in visible}
    assert int(seeded.open.id) in ids
    assert int(seeded.pending.id) not in ids


def _team_answer(seeded) -> dict[str, set[int]]:
    # A team hook that reports the pending server's id as team-shared.
    return {"mcp": {int(seeded.pending.id)}, "custom_api": set()}


def test_a_team_hook_reporting_a_pending_id_does_not_re_add_it(seeded) -> None:
    user_id = int(seeded.user.id)
    pending_id = int(seeded.pending.id)
    # Another holder, so the pending row is not the caller's own link.
    other = User(username="other", password_hash="x", is_admin=False)
    seeded.db.add(other)
    seeded.db.commit()
    seeded.db.query(UserMCPServer).filter(
        UserMCPServer.mcpserver_id == pending_id
    ).update({"user_id": int(other.id)})
    seeded.db.commit()
    answer = _team_answer(seeded)

    with (
        patch(
            "xagent.web.services.mcp_server_management.visible_team_connector_ids",
            return_value=answer,
        ),
        patch(
            "xagent.web.services.connector_team_scope.visible_team_connector_ids",
            return_value=answer,
        ),
    ):
        rows, _ = _visible_mcp_listing(seeded.db, user_id)
        assert {server.name for server, _link in rows} == {"open-server"}
        assert resolve_holder_connector(seeded.db, user_id, pending_id) is None
        listed = get_mcp_servers(current_user=seeded.user, db=seeded.db)
        assert {item.name for item in listed} == {"open-server"}
        with patch(
            "xagent.web.services.connector_team_scope.team_connector_hook_installed",
            return_value=True,
        ):
            visible = _load_visible_runtime_connectors(seeded.db, user_id=user_id)
        assert pending_id not in {ref.connector_id for ref in visible}


def test_an_access_hook_cannot_reach_a_pending_server_by_id(seeded) -> None:
    pending_id = int(seeded.pending.id)
    other = User(username="other", password_hash="x", is_admin=False)
    seeded.db.add(other)
    seeded.db.commit()

    with (
        patch(
            "xagent.web.services.mcp_server_management.connector_access_hook_installed",
            return_value=True,
        ),
        patch(
            "xagent.web.services.mcp_server_management.resolve_one_connector_access_or_raise",
            return_value=object(),
        ),
    ):
        assert resolve_holder_connector(seeded.db, int(other.id), pending_id) is None


# --- The three ways a task loads MCP tools ---------------------------------


async def _created(config: WebToolConfig) -> tuple[list, AsyncMock]:
    created = AsyncMock(return_value=[])
    with patch.object(ToolFactory, "_create_mcp_tools_from_configs", created):
        tools = await mcp_tools.create_mcp_tools(config)
    return tools, created


def _requested(created: AsyncMock) -> set[str]:
    if not created.await_args_list:
        return set()
    return _names(created.await_args_list[0].args[0])


@pytest.mark.asyncio
async def test_direct_load_never_requests_a_pending_server(seeded) -> None:
    config = _config(seeded)

    assert _names(await config.get_mcp_server_configs()) == {"open-server"}
    _tools, created = await _created(_config(seeded))
    assert _requested(created) == {"open-server"}


@pytest.mark.asyncio
async def test_sandboxed_load_never_requests_a_pending_server(seeded) -> None:
    config = _config(seeded)
    config.set_sandbox(SimpleNamespace(name="sandbox"))

    _tools, created = await _created(config)

    assert _requested(created) == {"open-server"}
    assert created.await_args_list[0].kwargs["sandbox"] is config.get_sandbox()


@pytest.mark.asyncio
async def test_execution_scoped_load_never_requests_a_pending_server(seeded) -> None:
    config = _config(seeded)
    config.set_execution_scope(ExecutionScope(sandbox_key_suffix="scoped"))

    assert _names(await config.get_mcp_server_configs()) == {"open-server"}
    _tools, created = await _created(config)

    assert _requested(created) == {"open-server"}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["direct", "sandboxed", "scoped"])
async def test_a_pending_server_alone_loads_no_tool(seeded, mode) -> None:
    seeded.open.pending_connect_until = datetime.now(timezone.utc) + timedelta(hours=1)
    seeded.db.commit()
    config = _config(seeded)
    if mode == "sandboxed":
        config.set_sandbox(SimpleNamespace(name="sandbox"))
    if mode == "scoped":
        config.set_execution_scope(ExecutionScope(sandbox_key_suffix="scoped"))

    assert await config.get_mcp_server_configs() == []
    tools, created = await _created(config)

    assert tools == []
    created.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_expired_marker_does_not_make_the_server_load(seeded) -> None:
    seeded.pending.pending_connect_until = datetime.now(timezone.utc) - timedelta(
        days=1
    )
    seeded.db.commit()

    assert _names(await _config(seeded).get_mcp_server_configs()) == {"open-server"}


@pytest.mark.asyncio
async def test_the_legacy_factory_loader_skips_a_pending_server(seeded) -> None:
    seen: list[str] = []

    async def build(db, server, **_kwargs):
        seen.append(str(server.name))
        return SimpleNamespace(connection=None, diagnostic={})

    with patch("xagent.web.services.mcp_runtime.build_mcp_runtime_connection", build):
        await ToolFactory.create_mcp_tools(seeded.db, int(seeded.user.id))

    assert seen == ["open-server"]


# --- A caller that starts one pending server on purpose --------------------


def test_a_connector_session_does_not_find_a_pending_server_by_default(seeded) -> None:
    def find(**extra):
        return find_visible_server(
            seeded.db,
            user_id=int(seeded.user.id),
            server_id=int(seeded.pending.id),
            connector_team_id=None,
            **extra,
        )

    assert find() is None
    found = find(include_pending=True)
    assert found is not None and found.name == "pending-server"


@pytest.mark.asyncio
async def test_only_include_pending_loads_the_config_of_a_pending_server(
    seeded,
) -> None:
    config = _config(seeded)
    server_id = int(seeded.pending.id)

    assert await config.load_mcp_server_config(server_id) is None
    loaded = await config.load_mcp_server_config(server_id, include_pending=True)
    assert loaded is not None and loaded["name"] == "pending-server"
    # The default loader still leaves it out afterwards.
    assert _names(await config.get_mcp_server_configs()) == {"open-server"}


@pytest.mark.asyncio
async def test_listing_the_tools_of_a_pending_server_needs_the_flag(seeded) -> None:
    refused = await list_connector_tools(
        seeded.db,
        user=seeded.user,
        server_id=int(seeded.pending.id),
        name_prefix="p_",
    )
    assert refused.outcome is ConnectorToolsOutcome.NOT_FOUND


@pytest.mark.asyncio
async def test_include_pending_hands_the_pending_config_to_the_session(seeded) -> None:
    started = AsyncMock(
        return_value=ConnectorToolsResult(
            ConnectorToolsOutcome.OK, int(seeded.pending.id), "pending-server"
        )
    )
    with patch.object(mcp_connector_session, "_start_and_list", started):
        found = await list_connector_tools(
            seeded.db,
            user=seeded.user,
            server_id=int(seeded.pending.id),
            name_prefix="p_",
            include_pending=True,
        )

    assert found.outcome is ConnectorToolsOutcome.OK
    started.assert_awaited_once()
    assert started.await_args.args[1]["name"] == "pending-server"
