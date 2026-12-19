from __future__ import annotations

import hashlib
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import pytest

from xagent.core.tools.adapters.vibe.base import AbstractBaseTool, ToolMetadata
from xagent.core.tools.adapters.vibe.connector_runtime import (
    MAX_ADAPTER_CONNECTION_FINGERPRINT_LENGTH,
    MAX_ADAPTER_OPERATION_ID_LENGTH,
    ConnectorRef,
    mcp_adapter_connection_fingerprint,
    normalize_adapter_connection_fingerprint,
    normalize_adapter_operation_id,
)
from xagent.core.tools.adapters.vibe.mcp_adapter import MCPToolAdapter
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
    ],
)
def test_unprovable_connections_withhold_the_fingerprint(connection: Any) -> None:
    assert mcp_adapter_connection_fingerprint(connection) is None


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

    handle = register_mcp_approval_gate(
        task_source="identity-test", gate=gate, resume=resume
    )
    try:
        adapter = MCPToolAdapter(
            mcp_tool=_tool(name="save-file"), connection=built.connection
        )
        (gated,) = gate_mcp_tools(
            [adapter],
            connection={"id": 7},
            connector_ref=ConnectorRef("mcp", 7),
        )
        with bind_tool_call_execution_context(_context()):
            await gated.run_json_async({"text": "hello"})
    finally:
        unregister_mcp_approval_gate(handle)

    assert captured[0].adapter_operation_id == "save-file"
    assert captured[0].adapter_connection_fingerprint is None


def test_static_bearer_connection_still_fingerprints() -> None:
    url = "https://mcp.example.test/rpc"
    adapter = _adapter(
        name="save-file",
        url=url,
        headers={"Authorization": "Bearer configured"},
    )

    assert adapter.adapter_connection_fingerprint == _expected_fingerprint(
        "streamable_http", url
    )
