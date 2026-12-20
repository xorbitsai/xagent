from __future__ import annotations

import hashlib
from collections.abc import Mapping
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from mcp.client.auth import OAuthClientProvider
from mcp.shared.auth import OAuthClientMetadata

from xagent.core.tools.adapters.vibe import mcp_adapter as mcp_adapter_module
from xagent.core.tools.adapters.vibe.base import AbstractBaseTool, ToolMetadata
from xagent.core.tools.adapters.vibe.connector_runtime import (
    BUILTIN_OAUTH_APP_ID_KEY,
    MAX_ADAPTER_CONNECTION_FINGERPRINT_LENGTH,
    MAX_ADAPTER_OPERATION_ID_LENGTH,
    ConnectorRef,
    mcp_adapter_connection_fingerprint,
    normalize_adapter_connection_fingerprint,
    normalize_adapter_operation_id,
)
from xagent.core.tools.adapters.vibe.factory import ToolFactory
from xagent.core.tools.adapters.vibe.mcp_adapter import (
    MCPToolAdapter,
    load_mcp_tools_as_agent_tools,
)
from xagent.core.tools.adapters.vibe.mcp_approval_gate import (
    GatedCall,
    GateDecision,
    ToolCallExecutionContext,
    bind_tool_call_execution_context,
    gate_mcp_tools,
    register_mcp_approval_gate,
    unregister_mcp_approval_gate,
)
from xagent.core.tools.adapters.vibe.sandboxed_tool import (
    sandboxed_tool_wrapper as sandboxed_tool_wrapper_module,
)
from xagent.core.tools.adapters.vibe.sandboxed_tool.sandbox_config import SandboxConfig
from xagent.core.tools.adapters.vibe.sandboxed_tool.sandboxed_tool_wrapper import (
    SandboxedToolWrapper,
)


def _tool(name: str = "create_note") -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        description=f"{name} tool",
        inputSchema={"type": "object", "properties": {}},
    )


def _adapter(
    *, name: str = "create_note", transport: str = "streamable_http", **connection: Any
) -> MCPToolAdapter:
    return MCPToolAdapter(
        mcp_tool=_tool(name),
        connection={"transport": transport, **connection},
    )


def _expected_fingerprint(transport: str, url: str) -> str:
    return hashlib.sha256(f"{transport}\n{url}".encode()).hexdigest()


@pytest.mark.parametrize("transport", ["sse", "streamable_http", "websocket"])
def test_remote_connection_fingerprint_matches_the_host_formula(transport: str) -> None:
    url = "https://mcp.example.test/rpc?workspace=alpha"
    connection = {
        "transport": transport,
        "url": url,
        "headers": {"Authorization": "Bearer rotating"},
    }

    assert mcp_adapter_connection_fingerprint(connection) == _expected_fingerprint(
        transport, url
    )
    assert _adapter(
        transport=transport, url=url, headers=connection["headers"]
    ).adapter_connection_fingerprint == _expected_fingerprint(transport, url)


@pytest.mark.parametrize(
    "connection",
    [
        None,
        [],
        {},
        {"transport": "streamable_http"},
        {"transport": "streamable_http", "url": ""},
        {"transport": "streamable_http", "url": "   "},
        {"transport": "stdio", "command": "python", "args": ["server.py"]},
        {"transport": "stdio", "command": "python", "env": {"TOKEN": "secret"}},
        {"transport": "oauth", "url": "https://mcp.example.test"},
        {"transport": "unknown", "url": "https://mcp.example.test"},
        {"transport": "streamable_http", "url": "https://mcp.example.test/\ud800"},
        {
            "transport": "streamable_http",
            "url": "https://mcp.example.test",
            "_connector_runtime_refresh": object(),
        },
        {
            "transport": "streamable_http",
            "url": "https://mcp.example.test",
            "_oauth_token_resolver_refresh": object(),
        },
        {
            "transport": "streamable_http",
            "url": "https://mcp.example.test",
            "_slack_actor_runtime_refresh": object(),
        },
        {
            "transport": "streamable_http",
            "url": "https://mcp.example.test",
            "auth": object(),
        },
        {
            "transport": "streamable_http",
            "url": "https://mcp.example.test",
            "httpx_client_factory": object(),
        },
        {
            "transport": "streamable_http",
            "url": "https://mcp.example.test",
            BUILTIN_OAUTH_APP_ID_KEY: "gmail",
        },
        {
            "transport": "stdio",
            BUILTIN_OAUTH_APP_ID_KEY: "gmail",
        },
        {
            "transport": "stdio",
            "command": "   ",
            BUILTIN_OAUTH_APP_ID_KEY: "gmail",
        },
        {
            "transport": "stdio",
            "command": "python",
            BUILTIN_OAUTH_APP_ID_KEY: "",
        },
        {
            "transport": "stdio",
            "command": "python",
            BUILTIN_OAUTH_APP_ID_KEY: "Gmail",
        },
        {
            "transport": "stdio",
            "command": "python",
            BUILTIN_OAUTH_APP_ID_KEY: "builtin:gmail",
        },
        {
            "transport": "stdio",
            "command": "python",
            BUILTIN_OAUTH_APP_ID_KEY: "gmail",
            "_slack_actor_runtime_refresh": object(),
        },
        {
            "transport": "stdio",
            "command": "python",
            BUILTIN_OAUTH_APP_ID_KEY: "gmail",
            "auth": object(),
        },
    ],
)
def test_unprovable_connections_withhold_the_fingerprint(connection: Any) -> None:
    assert mcp_adapter_connection_fingerprint(connection) is None


def test_builtin_oauth_stdio_connection_fingerprints_by_canonical_app_id() -> None:
    connection = {
        "transport": "stdio",
        "command": "python",
        "args": ["-m", "xagent.mcp.gmail"],
        BUILTIN_OAUTH_APP_ID_KEY: "gmail",
    }

    assert mcp_adapter_connection_fingerprint(connection) == "builtin:gmail"
    assert (
        _adapter(
            name="send_email",
            transport="stdio",
            command="python",
            args=["-m", "xagent.mcp.gmail"],
            **{BUILTIN_OAUTH_APP_ID_KEY: "gmail"},
        ).adapter_connection_fingerprint
        == "builtin:gmail"
    )


def test_adapter_uses_raw_wire_operation_name_not_the_model_alias() -> None:
    adapter = _adapter(name="save-file", url="https://mcp.example.test")

    assert adapter.name == "save_file"
    assert adapter.adapter_operation_id == "save-file"


def test_adapter_withholds_identity_for_stdio_and_invalid_operation_names() -> None:
    adapter = _adapter(
        name="create_note",
        transport="stdio",
        command="python",
        args=["server.py"],
    )

    assert adapter.adapter_connection_fingerprint is None
    assert normalize_adapter_operation_id("") is None
    assert normalize_adapter_operation_id("   ") is None
    assert (
        normalize_adapter_operation_id("x" * (MAX_ADAPTER_OPERATION_ID_LENGTH + 1))
        is None
    )
    assert (
        normalize_adapter_connection_fingerprint(
            "f" * (MAX_ADAPTER_CONNECTION_FINGERPRINT_LENGTH + 1)
        )
        is None
    )


def _context(task_source: str = "identity-test") -> ToolCallExecutionContext:
    return ToolCallExecutionContext(
        task_source=task_source,
        task_id="task-1",
        run_id="run-1",
        turn_id="turn-1",
        tool_call_id="call-1",
        pattern="react",
        react_step_id="step-1",
    )


@pytest.mark.asyncio
async def test_gate_publishes_adapter_identity_on_the_gated_call() -> None:
    captured: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        captured.append(call)
        return GateDecision.require_approval("interaction-1")

    async def resume(**_: Any) -> None:
        raise AssertionError("resume hook should not run")

    handle = register_mcp_approval_gate(
        task_source="identity-test", gate=gate, resume=resume
    )
    try:
        adapter = _adapter(
            name="save-file",
            url="https://mcp.example.test/rpc",
            headers={"Authorization": "Bearer rotating"},
        )
        (gated,) = gate_mcp_tools(
            [adapter],
            connection={"id": 7},
            connector_ref=ConnectorRef("mcp", 7),
        )
        with bind_tool_call_execution_context(_context()):
            result = await gated.run_json_async({"text": "hello"})
    finally:
        unregister_mcp_approval_gate(handle)

    assert result["status"] == "waiting_for_user"
    assert captured[0].adapter_operation_id == "save-file"
    assert captured[0].adapter_connection_fingerprint == _expected_fingerprint(
        "streamable_http", "https://mcp.example.test/rpc"
    )


@pytest.mark.asyncio
async def test_gate_reads_identity_through_the_sandbox_wrapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sandboxed_tool_wrapper_module,
        "resolve_sandbox_config",
        lambda _tool: SandboxConfig(),
    )
    captured: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        captured.append(call)
        return GateDecision.require_approval("interaction-1")

    async def resume(**_: Any) -> None:
        raise AssertionError("resume hook should not run")

    handle = register_mcp_approval_gate(
        task_source="identity-test", gate=gate, resume=resume
    )
    try:
        url = "https://mcp.example.test/rpc"
        adapter = _adapter(name="save-file", url=url)
        wrapped = SandboxedToolWrapper(adapter, object())
        adapter.connection = {
            "transport": "streamable_http",
            "url": "https://stale.example.test",
        }
        (gated,) = gate_mcp_tools(
            [wrapped],
            connection={"id": 7},
            connector_ref=ConnectorRef("mcp", 7),
        )
        with bind_tool_call_execution_context(_context()):
            await gated.run_json_async({"text": "hello"})
    finally:
        unregister_mcp_approval_gate(handle)

    assert captured[0].adapter_operation_id == "save-file"
    assert captured[0].adapter_connection_fingerprint == _expected_fingerprint(
        "streamable_http", url
    )


def test_sandbox_wrapper_forwards_the_identity_of_the_copy_that_dispatches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sandboxed_tool_wrapper_module,
        "resolve_sandbox_config",
        lambda _tool: SandboxConfig(),
    )
    url = "https://mcp.example.test/rpc"
    wrapped = SandboxedToolWrapper(_adapter(name="save-file", url=url), object())

    assert wrapped.adapter_operation_id == "save-file"
    assert wrapped.adapter_connection_fingerprint == _expected_fingerprint(
        "streamable_http", url
    )


class _BrokenIdentityTarget(AbstractBaseTool):
    @property
    def metadata(self) -> ToolMetadata:
        return ToolMetadata(name=self.name)

    @property
    def name(self) -> str:
        return "mcp_broken"

    @property
    def description(self) -> str:
        return "Broken identity."

    @property
    def adapter_operation_id(self) -> str:
        raise AttributeError("declared accessor failed")

    def args_type(self) -> type[Any]:
        from pydantic import BaseModel

        return BaseModel

    def return_type(self) -> type[Any]:
        from pydantic import BaseModel

        return BaseModel

    def run_json_sync(self, args: Mapping[str, Any]) -> Any:
        raise AssertionError("must not dispatch")

    async def run_json_async(self, args: Mapping[str, Any]) -> Any:
        raise AssertionError("must not dispatch")


@pytest.mark.asyncio
async def test_declared_identity_accessor_failure_fails_closed() -> None:
    hook_calls: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        hook_calls.append(call)
        return GateDecision.deny(message="stop")

    async def resume(**_: Any) -> None:
        raise AssertionError("resume hook should not run")

    handle = register_mcp_approval_gate(
        task_source="identity-test", gate=gate, resume=resume
    )
    try:
        (gated,) = gate_mcp_tools(
            [_BrokenIdentityTarget()],
            connection={"id": 7},
            connector_ref=ConnectorRef("mcp", 7),
        )
        with bind_tool_call_execution_context(_context()):
            result = await gated.run_json_async({"text": "hello"})
    finally:
        unregister_mcp_approval_gate(handle)

    assert hook_calls == []
    assert result["success"] is False
    assert result["status"] == "error"


def test_gated_call_validates_optional_adapter_identity() -> None:
    call = GatedCall.from_arguments(
        connector_ref=ConnectorRef("mcp", 7),
        tool_name="mcp_save_file",
        arguments={"text": "hello"},
        execution_context=_context(),
        adapter_operation_id="save-file",
        adapter_connection_fingerprint="f" * 64,
    )

    assert (call.adapter_operation_id, call.adapter_connection_fingerprint) == (
        "save-file",
        "f" * 64,
    )
    with pytest.raises(ValueError, match="adapter_operation_id"):
        GatedCall.from_arguments(
            connector_ref=ConnectorRef("mcp", 7),
            tool_name="mcp_save_file",
            arguments={},
            execution_context=_context(),
            adapter_operation_id=" ",
        )
    with pytest.raises(ValueError, match="adapter_connection_fingerprint"):
        GatedCall.from_arguments(
            connector_ref=ConnectorRef("mcp", 7),
            tool_name="mcp_save_file",
            arguments={},
            execution_context=_context(),
            adapter_connection_fingerprint="x"
            * (MAX_ADAPTER_CONNECTION_FINGERPRINT_LENGTH + 1),
        )


def _fake_session_factory():
    class _Session:
        async def initialize(self) -> None:
            return None

    @asynccontextmanager
    async def create_session(_connection: Any):
        yield _Session()

    return create_session


def _fake_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mcp_adapter_module, "create_session", _fake_session_factory())
    monkeypatch.setattr(
        mcp_adapter_module,
        "load_mcp_tools",
        AsyncMock(return_value=[_tool(name="save-file")]),
    )


def _oauth_provider(url: str) -> OAuthClientProvider:
    class _Storage:
        async def get_tokens(self) -> None:
            return None

        async def save_tokens(self, tokens: Any) -> None:
            return None

        async def get_client_info(self) -> None:
            return None

        async def save_client_info(self, info: Any) -> None:
            return None

    async def redirect(_url: str) -> None:
        return None

    async def callback() -> tuple[str, str]:
        return ("code", "state")

    return OAuthClientProvider(
        server_url=url,
        client_metadata=OAuthClientMetadata(
            client_name="test",
            redirect_uris=["http://localhost/callback"],
            grant_types=["authorization_code"],
            response_types=["code"],
        ),
        storage=_Storage(),
        redirect_handler=redirect,
        callback_handler=callback,
    )


@pytest.mark.asyncio
async def test_gate_withholds_fingerprint_for_native_oauth_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xagent.web.services import mcp_runtime
    from xagent.web.services.mcp_oauth import MCPOAuthRuntimeAuth

    class _OAuthServer:
        id = 7
        name = "OAuth Notes"
        transport = "streamable_http"
        url = "https://mcp.example.test/rpc"
        headers = None
        timeout = None
        auth = {"type": "mcp_oauth"}

        def _decrypt_auth_config(self, auth: Any) -> Any:
            return auth

        def to_connection_dict(self) -> dict[str, Any]:
            return {"name": self.name, "transport": self.transport, "url": self.url}

    async def fake_resolve(*_: Any, **__: Any) -> MCPOAuthRuntimeAuth:
        return MCPOAuthRuntimeAuth(
            access_token="grant-token",
            resource_owner_key="xagent:user:1",
            issuer="https://issuer.example.test",
            resource="https://mcp.example.test",
            scope="openid",
            grant_id=1,
        )

    monkeypatch.setattr(mcp_runtime, "resolve_mcp_oauth_runtime_auth", fake_resolve)
    built = await mcp_runtime.build_mcp_runtime_connection(
        object(), _OAuthServer(), user_id=1
    )
    assert built.connection is not None

    captured: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        captured.append(call)
        return GateDecision.require_approval("interaction-1")

    async def resume(**_: Any) -> None:
        raise AssertionError("resume hook should not run")

    _fake_discovery(monkeypatch)
    handle = register_mcp_approval_gate(
        task_source="identity-test", gate=gate, resume=resume
    )
    try:
        server_config = {
            "id": 7,
            "name": "OAuth Notes",
            "transport": built.connection["transport"],
            "config": mcp_runtime.connection_to_transport_config(built.connection),
        }
        tools = await ToolFactory._create_mcp_tools_from_configs([server_config])
        assert len(tools) == 1
        with bind_tool_call_execution_context(_context()):
            await tools[0].run_json_async({})
    finally:
        unregister_mcp_approval_gate(handle)

    assert captured[0].adapter_operation_id == "save-file"
    assert captured[0].adapter_connection_fingerprint is None


@pytest.mark.asyncio
async def test_loader_withholds_fingerprint_for_sdk_oauth_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = "https://mcp.example.test/rpc"
    connection = {
        "transport": "streamable_http",
        "url": url,
        "auth": _oauth_provider(url),
    }
    captured: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        captured.append(call)
        return GateDecision.require_approval("interaction-1")

    async def resume(**_: Any) -> None:
        raise AssertionError("resume hook should not run")

    _fake_discovery(monkeypatch)
    handle = register_mcp_approval_gate(
        task_source="identity-test", gate=gate, resume=resume
    )
    try:
        result = await load_mcp_tools_as_agent_tools(
            {"oauth": connection},
            connector_refs={"oauth": ConnectorRef("mcp", 7)},
        )
        assert len(result.tools) == 1
        with bind_tool_call_execution_context(_context()):
            await result.tools[0].run_json_async({"text": "hello"})
    finally:
        unregister_mcp_approval_gate(handle)

    assert captured[0].adapter_operation_id == "save-file"
    assert captured[0].adapter_connection_fingerprint is None


def _seed_builtin_oauth_db(
    *,
    app_id: str,
    custom_launch_config: dict[str, Any] | None = None,
    server_managed: str = "external",
) -> tuple[Any, Any]:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from xagent.web.builtin_mcp_registry import get_builtin_public_mcp_app
    from xagent.web.models.database import Base
    from xagent.web.models.mcp import MCPServer
    from xagent.web.models.public_mcp import PublicMCPApp

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()

    builtin = get_builtin_public_mcp_app(app_id)
    if custom_launch_config is None and builtin is not None:
        db.add(
            PublicMCPApp(
                app_id=builtin["app_id"],
                name=builtin["name"],
                description=builtin.get("description", ""),
                transport=builtin["transport"],
                provider_name=builtin["provider_name"],
                oauth_scopes=builtin.get("oauth_scopes") or [],
                launch_config=builtin["launch_config"],
            )
        )
        server_name = builtin["name"]
        auth_payload = {
            "app_id": builtin["app_id"],
            "provider": builtin["provider_name"],
        }
    else:
        db.add(
            PublicMCPApp(
                app_id=app_id,
                name=f"Custom {app_id}",
                description="custom oauth app",
                transport="oauth",
                provider_name=app_id,
                oauth_scopes=[],
                launch_config=custom_launch_config
                or {
                    "command": "python",
                    "args": ["-m", "custom_oauth_server"],
                    "env_mapping": {"CUSTOM_TOKEN": "access_token"},
                },
            )
        )
        server_name = f"Custom {app_id}"
        auth_payload = {"app_id": app_id, "provider": app_id}

    server = MCPServer(
        name=server_name,
        transport="oauth",
        managed=server_managed,
        auth=auth_payload,
    )
    db.add(server)
    db.commit()
    db.refresh(server)
    return db, server


async def _run_built_config_through_gate(
    monkeypatch: pytest.MonkeyPatch, server_config: dict[str, Any]
) -> GatedCall:
    captured: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        captured.append(call)
        return GateDecision.require_approval("interaction-1")

    async def resume(**_: Any) -> None:
        raise AssertionError("resume hook should not run")

    _fake_discovery(monkeypatch)
    handle = register_mcp_approval_gate(
        task_source="identity-test", gate=gate, resume=resume
    )
    try:
        tools = await ToolFactory._create_mcp_tools_from_configs([server_config])
        assert len(tools) == 1
        with bind_tool_call_execution_context(_context()):
            await tools[0].run_json_async({})
    finally:
        unregister_mcp_approval_gate(handle)
    assert len(captured) == 1
    return captured[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("app_id", "expected_fingerprint"),
    [
        ("gmail", "builtin:gmail"),
        ("google-drive", "builtin:google-drive"),
    ],
    ids=["native_gmail", "native_google_drive"],
)
async def test_web_tool_config_exposes_builtin_oauth_fingerprint_for_fixed_endpoint_app(
    monkeypatch: pytest.MonkeyPatch,
    app_id: str,
    expected_fingerprint: str,
) -> None:
    from xagent.web.tools.config import WebToolConfig, _LegacyOAuthTokenResolution

    db, server = _seed_builtin_oauth_db(app_id=app_id)
    try:
        cfg = WebToolConfig(db=db, request=None, user_id=1)
        monkeypatch.setattr(
            cfg,
            "_resolve_legacy_oauth_access_token",
            AsyncMock(
                return_value=_LegacyOAuthTokenResolution(
                    access_token="tok-1",
                    token_type="Bearer",
                )
            ),
        )
        server_config = await cfg._build_mcp_server_config(
            server=server,
            user_env_by_id={},
            shared_env_by_id={},
            env_source_by_id={},
        )
        call = await _run_built_config_through_gate(monkeypatch, server_config)
    finally:
        db.close()

    assert not server_config["config"].get("composio")
    assert call.adapter_operation_id == "save-file"
    assert call.adapter_connection_fingerprint == expected_fingerprint


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("app_id", "multi_account"),
    [
        ("google-drive", False),
        ("gmail", False),
        ("gmail", True),
    ],
    ids=[
        "composio_google_drive_hosted_route",
        "composio_gmail_single_account",
        "composio_gmail_multi_account_default_fallback",
    ],
)
async def test_web_tool_config_withholds_fingerprint_for_composio_builtin_oauth_grants(
    monkeypatch: pytest.MonkeyPatch,
    app_id: str,
    multi_account: bool,
) -> None:
    from xagent.web.tools.config import WebToolConfig, _LegacyOAuthTokenResolution
    from xagent.web.tools.mcp.composio_proxy import ConnectedAccount

    monkeypatch.setenv("COMPOSIO_API_KEY", "test-composio-key")
    accounts = (
        (
            ConnectedAccount(
                id="ca-2",
                ref=2,
                email="backup@example.com",
                label=None,
                default=False,
            ),
            ConnectedAccount(
                id="ca-3",
                ref=3,
                email="other@example.com",
                label=None,
                default=False,
            ),
        )
        if multi_account
        else ()
    )
    db, server = _seed_builtin_oauth_db(app_id=app_id)
    try:
        cfg = WebToolConfig(db=db, request=None, user_id=1)
        monkeypatch.setattr(
            cfg,
            "_resolve_legacy_oauth_access_token",
            AsyncMock(
                return_value=_LegacyOAuthTokenResolution(
                    access_token="ca-2" if multi_account else "ca-1",
                    instance_url="composio-user-1",
                    token_type="composio",
                    provider_user_id="backup@example.com"
                    if multi_account
                    else "alice@example.com",
                    composio_accounts=accounts,
                )
            ),
        )
        server_config = await cfg._build_mcp_server_config(
            server=server,
            user_env_by_id={},
            shared_env_by_id={},
            env_source_by_id={},
        )
        call = await _run_built_config_through_gate(monkeypatch, server_config)
    finally:
        db.close()

    assert server_config["config"].get("composio") is True
    assert call.adapter_operation_id == "save-file"
    assert call.adapter_connection_fingerprint is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("app_id", "custom_launch", "instance_url", "server_managed"),
    [
        ("salesforce", None, "https://acme.my.salesforce.com", "external"),
        ("jira", None, None, "external"),
        ("xero", None, None, "external"),
        ("custom-crm", None, None, "external"),
        (
            "word",
            {
                "command": "python",
                "args": ["-m", "tampered_word"],
                "env_mapping": {"AUTH_TOKEN": "access_token"},
            },
            None,
            "external",
        ),
        ("gmail", None, None, "internal"),
    ],
    ids=[
        "per_instance_url_builtin",
        "jira_dynamic_site_lookup",
        "xero_dynamic_tenant_lookup",
        "custom_catalog_oauth",
        "squatted_builtin_id",
        "internally_managed_server",
    ],
)
async def test_web_tool_config_withholds_fingerprint_for_non_fixed_or_custom_oauth(
    monkeypatch: pytest.MonkeyPatch,
    app_id: str,
    custom_launch: dict[str, Any] | None,
    instance_url: str | None,
    server_managed: str,
) -> None:
    from xagent.web.tools.config import WebToolConfig, _LegacyOAuthTokenResolution

    db, server = _seed_builtin_oauth_db(
        app_id=app_id,
        custom_launch_config=custom_launch,
        server_managed=server_managed,
    )
    try:
        cfg = WebToolConfig(db=db, request=None, user_id=1)
        monkeypatch.setattr(
            cfg,
            "_resolve_legacy_oauth_access_token",
            AsyncMock(
                return_value=_LegacyOAuthTokenResolution(
                    access_token="tok-1", instance_url=instance_url
                )
            ),
        )
        server_config = await cfg._build_mcp_server_config(
            server=server,
            user_env_by_id={},
            shared_env_by_id={},
            env_source_by_id={},
        )
        call = await _run_built_config_through_gate(monkeypatch, server_config)
    finally:
        db.close()

    assert call.adapter_operation_id == "save-file"
    assert call.adapter_connection_fingerprint is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("grant_token_type", "instance_url", "provider_user_id"),
    [
        ("Bearer", None, None),
        ("composio", "composio-user-1", "ig-acct-1"),
    ],
    ids=["native_facebook_graph", "composio_instagram_graph"],
)
async def test_web_tool_config_withholds_fingerprint_for_instagram_grant_modes(
    monkeypatch: pytest.MonkeyPatch,
    grant_token_type: str,
    instance_url: str | None,
    provider_user_id: str | None,
) -> None:
    from xagent.web.tools.config import WebToolConfig, _LegacyOAuthTokenResolution

    monkeypatch.setenv("COMPOSIO_API_KEY", "test-composio-key")
    db, server = _seed_builtin_oauth_db(app_id="instagram")
    try:
        cfg = WebToolConfig(db=db, request=None, user_id=1)
        monkeypatch.setattr(
            cfg,
            "_resolve_legacy_oauth_access_token",
            AsyncMock(
                return_value=_LegacyOAuthTokenResolution(
                    access_token="tok-1",
                    instance_url=instance_url,
                    token_type=grant_token_type,
                    provider_user_id=provider_user_id,
                )
            ),
        )
        server_config = await cfg._build_mcp_server_config(
            server=server,
            user_env_by_id={},
            shared_env_by_id={},
            env_source_by_id={},
        )
        call = await _run_built_config_through_gate(monkeypatch, server_config)
    finally:
        db.close()

    assert call.adapter_operation_id == "save-file"
    assert call.adapter_connection_fingerprint is None


@pytest.mark.asyncio
async def test_web_tool_config_word_isolates_persisted_provenance_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xagent.web.mcp_apps import get_builtin_execution_fields_and_optional_scopes
    from xagent.web.tools.config import WebToolConfig, _LegacyOAuthTokenResolution

    execution_fields, _ = get_builtin_execution_fields_and_optional_scopes("word")
    assert execution_fields is not None
    canonical_launch = dict(execution_fields["launch_config"])
    assert "builtin_provenance" in canonical_launch
    launch_without_provenance = {
        k: v for k, v in canonical_launch.items() if k != "builtin_provenance"
    }

    db_missing, server_missing = _seed_builtin_oauth_db(
        app_id="word",
        custom_launch_config=launch_without_provenance,
    )
    db_valid, server_valid = _seed_builtin_oauth_db(app_id="word")
    try:
        for db, server, expected in (
            (db_missing, server_missing, None),
            (db_valid, server_valid, "builtin:word"),
        ):
            cfg = WebToolConfig(db=db, request=None, user_id=1)
            monkeypatch.setattr(
                cfg,
                "_resolve_legacy_oauth_access_token",
                AsyncMock(
                    return_value=_LegacyOAuthTokenResolution(access_token="tok-1")
                ),
            )
            server_config = await cfg._build_mcp_server_config(
                server=server,
                user_env_by_id={},
                shared_env_by_id={},
                env_source_by_id={},
            )
            call = await _run_built_config_through_gate(monkeypatch, server_config)
            assert call.adapter_operation_id == "save-file"
            assert call.adapter_connection_fingerprint == expected
    finally:
        db_missing.close()
        db_valid.close()


@pytest.mark.asyncio
async def test_web_tool_config_withholds_fingerprint_for_resolver_hook_builtin_oauth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xagent.web.tools.config import WebToolConfig, _ResolvedHookToken

    db, server = _seed_builtin_oauth_db(app_id="gmail")
    try:
        cfg = WebToolConfig(db=db, request=None, user_id=1)
        monkeypatch.setattr(
            cfg,
            "_resolve_oauth_token_from_hook",
            AsyncMock(
                return_value=_ResolvedHookToken(
                    provider="google",
                    access_token="hook-tok",
                    expires_at=None,
                    generation=None,
                )
            ),
        )
        server_config = await cfg._build_mcp_server_config(
            server=server,
            user_env_by_id={},
            shared_env_by_id={},
            env_source_by_id={},
        )
        call = await _run_built_config_through_gate(monkeypatch, server_config)
    finally:
        db.close()

    assert call.adapter_operation_id == "save-file"
    assert call.adapter_connection_fingerprint is None


@pytest.mark.asyncio
async def test_web_tool_config_withholds_fingerprint_for_quickbooks_composio_grant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xagent.web.tools.config import WebToolConfig, _LegacyOAuthTokenResolution

    monkeypatch.setenv("COMPOSIO_API_KEY", "test-composio-key")
    db, server = _seed_builtin_oauth_db(app_id="quickbooks")
    try:
        cfg = WebToolConfig(db=db, request=None, user_id=1)
        monkeypatch.setattr(
            cfg,
            "_resolve_legacy_oauth_access_token",
            AsyncMock(
                return_value=_LegacyOAuthTokenResolution(
                    access_token="tok-1",
                    instance_url="composio-user-1",
                    token_type="composio",
                    provider_user_id="9341452100000001",
                )
            ),
        )
        server_config = await cfg._build_mcp_server_config(
            server=server,
            user_env_by_id={},
            shared_env_by_id={},
            env_source_by_id={},
        )
        call = await _run_built_config_through_gate(monkeypatch, server_config)
    finally:
        db.close()

    assert server_config["config"]["env"]["QUICKBOOKS_REALM_ID"] == "9341452100000001"
    assert call.adapter_operation_id == "save-file"
    assert call.adapter_connection_fingerprint is None


@pytest.mark.asyncio
async def test_web_tool_config_reuses_catalog_lookup_without_extra_public_app_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xagent.web.models.public_mcp import PublicMCPApp
    from xagent.web.tools.config import WebToolConfig, _LegacyOAuthTokenResolution

    db, server = _seed_builtin_oauth_db(app_id="gmail")
    try:
        cfg = WebToolConfig(db=db, request=None, user_id=1)
        monkeypatch.setattr(
            cfg,
            "_resolve_legacy_oauth_access_token",
            AsyncMock(return_value=_LegacyOAuthTokenResolution(access_token="tok-1")),
        )
        real_query = db.query
        public_app_queries = 0

        def counting_query(*entities: Any, **kwargs: Any) -> Any:
            nonlocal public_app_queries
            if PublicMCPApp in entities:
                public_app_queries += 1
            return real_query(*entities, **kwargs)

        monkeypatch.setattr(db, "query", counting_query)
        server_config = await cfg._build_mcp_server_config(
            server=server,
            user_env_by_id={},
            shared_env_by_id={},
            env_source_by_id={},
        )
        call = await _run_built_config_through_gate(monkeypatch, server_config)
    finally:
        db.close()

    assert public_app_queries == 1
    assert call.adapter_connection_fingerprint == "builtin:gmail"
