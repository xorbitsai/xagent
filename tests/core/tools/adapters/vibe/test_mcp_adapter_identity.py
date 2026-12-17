"""Trusted adapter identity on GatedCall: raw MCP operation and live connection."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from contextlib import asynccontextmanager
from typing import Any

import pytest
from mcp.types import CallToolResult
from mcp.types import Tool as MCPTool
from pydantic import BaseModel

from xagent.core.tools.adapters.vibe import mcp_adapter as mcp_adapter_module
from xagent.core.tools.adapters.vibe import mcp_approval_gate as approval_gate_module
from xagent.core.tools.adapters.vibe.base import AbstractBaseTool, ToolMetadata
from xagent.core.tools.adapters.vibe.connector_runtime import (
    BUILTIN_OAUTH_APP_ID_KEY,
    MAX_ADAPTER_CONNECTION_FINGERPRINT_LENGTH,
    MAX_ADAPTER_OPERATION_ID_LENGTH,
    mcp_adapter_connection_fingerprint,
)
from xagent.core.tools.adapters.vibe.mcp_adapter import _build_mcp_tool_adapter
from xagent.core.tools.adapters.vibe.mcp_approval_gate import (
    GatedCall,
    GateDecision,
    MCPApprovalReplayContext,
    ToolCallExecutionContext,
    ToolInteractionSettlement,
    bind_tool_call_execution_context,
    current_mcp_approval_replay_context,
    gate_mcp_tools,
    register_mcp_approval_gate,
    unregister_mcp_approval_gate,
)
from xagent.core.tools.adapters.vibe.output_filter_wrapper import (
    OutputFilteredToolWrapper,
)
from xagent.core.tools.adapters.vibe.sandboxed_tool import (
    sandboxed_tool_wrapper as wrapper_module,
)
from xagent.core.tools.adapters.vibe.sandboxed_tool.sandbox_config import SandboxConfig
from xagent.core.tools.adapters.vibe.sandboxed_tool.sandboxed_tool_wrapper import (
    SandboxedToolWrapper,
)


class _Args(BaseModel):
    text: str = ""


class _FakeTarget(AbstractBaseTool):
    def __init__(
        self,
        *,
        operation_id: object = None,
        connection_fingerprint: object = None,
    ) -> None:
        self._operation_id = operation_id
        self._connection_fingerprint = connection_fingerprint
        self.calls: list[dict[str, Any]] = []
        self.replay_contexts: list[Any] = []
        self._metadata = ToolMetadata(name=self.name)

    @property
    def adapter_operation_id(self) -> object:
        return self._operation_id

    @property
    def adapter_connection_fingerprint(self) -> object:
        return self._connection_fingerprint

    @property
    def metadata(self) -> ToolMetadata:
        return self._metadata

    @property
    def name(self) -> str:
        return "mcp_docs_save_file"

    @property
    def description(self) -> str:
        return "Test tool"

    def args_type(self) -> type[BaseModel]:
        return _Args

    def return_type(self) -> type[BaseModel]:
        return BaseModel

    def run_json_sync(self, args: Mapping[str, Any]) -> Any:
        self.calls.append(dict(args))
        return {"success": True}

    async def run_json_async(self, args: Mapping[str, Any]) -> Any:
        self.calls.append(dict(args))
        self.replay_contexts.append(current_mcp_approval_replay_context())
        return {"success": True}


def _context() -> ToolCallExecutionContext:
    return ToolCallExecutionContext(
        task_source="slack",
        task_id="248032",
        run_id="run-1",
        turn_id="turn-1",
        tool_call_id="call-1",
        pattern="react",
        react_step_id="react-1",
    )


async def _unused_resume(**_: Any) -> None:
    raise AssertionError("resume hook should not run")


@pytest.fixture
def registrations() -> list[Any]:
    handles: list[Any] = []
    yield handles
    for handle in reversed(handles):
        unregister_mcp_approval_gate(handle)


def _register(
    registrations: list[Any], gate: Any, resume: Any = _unused_resume
) -> None:
    registrations.append(
        register_mcp_approval_gate(task_source="slack", gate=gate, resume=resume)
    )


def _mcp_tool(name: str) -> MCPTool:
    return MCPTool(
        name=name,
        description="",
        inputSchema={
            "type": "object",
            "properties": {"text": {"type": "string"}},
        },
    )


def _custom_connection(url: str = "https://mcp.example.test/rpc") -> dict[str, Any]:
    return {
        "transport": "streamable_http",
        "url": url,
        "headers": {"Authorization": "Bearer top-secret-token"},
        "env": {"SERVICE_TOKEN": "top-secret-env"},
    }


def _expected_custom_fingerprint(
    transport: str = "streamable_http", endpoint: str = "https://mcp.example.test/rpc"
) -> str:
    return hashlib.sha256(f"{transport}\n{endpoint}".encode()).hexdigest()


def test_gated_call_identity_fields_are_optional_and_backward_compatible() -> None:
    connector_ref = approval_gate_module._connector_ref({"id": 41})
    assert connector_ref is not None
    context = _context()

    legacy = GatedCall.from_arguments(
        connector_ref=connector_ref,
        tool_name="mcp_docs_save_file",
        arguments={"text": "hi"},
        execution_context=context,
    )
    assert legacy.adapter_operation_id is None
    assert legacy.adapter_connection_fingerprint is None

    identified = GatedCall.from_arguments(
        connector_ref=connector_ref,
        tool_name="mcp_docs_save_file",
        arguments={"text": "hi"},
        execution_context=context,
        adapter_operation_id="save-file",
        adapter_connection_fingerprint="a" * 64,
    )
    assert identified.adapter_operation_id == "save-file"
    assert identified.adapter_connection_fingerprint == "a" * 64


@pytest.mark.parametrize(
    "value",
    ["", "   ", "x" * (MAX_ADAPTER_OPERATION_ID_LENGTH + 1), 42],
)
def test_gated_call_rejects_malformed_operation_identity(value: object) -> None:
    connector_ref = approval_gate_module._connector_ref({"id": 41})
    assert connector_ref is not None
    with pytest.raises(ValueError, match="adapter_operation_id"):
        GatedCall.from_arguments(
            connector_ref=connector_ref,
            tool_name="mcp_docs_save_file",
            arguments={"text": "hi"},
            execution_context=_context(),
            adapter_operation_id=value,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "value",
    ["", "   ", "x" * (MAX_ADAPTER_CONNECTION_FINGERPRINT_LENGTH + 1), 42],
)
def test_gated_call_rejects_malformed_connection_identity(value: object) -> None:
    connector_ref = approval_gate_module._connector_ref({"id": 41})
    assert connector_ref is not None
    with pytest.raises(ValueError, match="adapter_connection_fingerprint"):
        GatedCall.from_arguments(
            connector_ref=connector_ref,
            tool_name="mcp_docs_save_file",
            arguments={"text": "hi"},
            execution_context=_context(),
            adapter_connection_fingerprint=value,  # type: ignore[arg-type]
        )


def test_custom_connection_fingerprint_matches_policy_algorithm_without_secrets() -> (
    None
):
    connection = _custom_connection()
    fingerprint = mcp_adapter_connection_fingerprint(connection)

    assert fingerprint == _expected_custom_fingerprint()
    assert "top-secret" not in str(fingerprint)
    assert "mcp.example" not in str(fingerprint)

    # Env/headers/args/runtime callbacks are not part of connection identity.
    changed_credentials = dict(connection)
    changed_credentials["headers"] = {"Authorization": "Bearer another-token"}
    changed_credentials["env"] = {"SERVICE_TOKEN": "another-env"}
    changed_credentials["_connector_runtime_refresh"] = object()
    assert mcp_adapter_connection_fingerprint(changed_credentials) == fingerprint


def test_stdio_connection_fingerprint_uses_command_and_detects_connection_changes() -> (
    None
):
    connection = {"transport": "stdio", "command": "npx server-a", "args": ["--one"]}
    first = mcp_adapter_connection_fingerprint(connection)
    assert first == hashlib.sha256(b"stdio\nnpx server-a").hexdigest()

    changed_args = {**connection, "args": ["--two"]}
    assert mcp_adapter_connection_fingerprint(changed_args) == first

    changed_command = {**connection, "command": "npx server-b"}
    changed = mcp_adapter_connection_fingerprint(changed_command)
    assert changed == hashlib.sha256(b"stdio\nnpx server-b").hexdigest()
    assert changed != first


def test_builtin_connection_fingerprint_uses_catalog_app_id() -> None:
    connection = {
        "transport": "stdio",
        "command": "python",
        "env": {"GITHUB_ACCESS_TOKEN": "secret"},
        BUILTIN_OAUTH_APP_ID_KEY: "github",
    }
    assert mcp_adapter_connection_fingerprint(connection) == "builtin:github"

    changed = {**connection, "env": {"GITHUB_ACCESS_TOKEN": "refreshed-secret"}}
    assert mcp_adapter_connection_fingerprint(changed) == "builtin:github"


@pytest.mark.parametrize(
    "connection",
    [
        None,
        "not-a-mapping",
        {"transport": "stdio"},
        {"transport": "streamable_http", "url": ""},
        {"transport": "stdio", "command": "   "},
        {"transport": "", "url": "https://mcp.example.test"},
        {BUILTIN_OAUTH_APP_ID_KEY: ""},
        {BUILTIN_OAUTH_APP_ID_KEY: "   "},
        {BUILTIN_OAUTH_APP_ID_KEY: 42},
        {
            BUILTIN_OAUTH_APP_ID_KEY: "x"
            * (MAX_ADAPTER_CONNECTION_FINGERPRINT_LENGTH + 1)
        },
    ],
)
def test_missing_or_malformed_connection_evidence_stays_none(
    connection: object,
) -> None:
    assert mcp_adapter_connection_fingerprint(connection) is None


def test_real_adapter_keeps_raw_operation_distinct_from_colliding_alias() -> None:
    connection = _custom_connection()
    dash = _build_mcp_tool_adapter("docs", connection, _mcp_tool("save-file"))
    underscore = _build_mcp_tool_adapter("docs", connection, _mcp_tool("save_file"))

    # The model-facing alias is lossy and collides for these two operations.
    assert dash.name == underscore.name == "mcp_docs_save_file"
    assert dash.adapter_operation_id == "save-file"
    assert underscore.adapter_operation_id == "save_file"
    assert dash.adapter_operation_id != underscore.adapter_operation_id
    assert dash.adapter_connection_fingerprint == _expected_custom_fingerprint()


def test_real_adapter_fingerprint_tracks_the_retained_live_connection() -> None:
    connection = _custom_connection("https://mcp.example.test/a")
    adapter = _build_mcp_tool_adapter("docs", connection, _mcp_tool("save_file"))
    first = adapter.adapter_connection_fingerprint
    assert first == _expected_custom_fingerprint(endpoint="https://mcp.example.test/a")

    adapter.connection = _custom_connection("https://mcp.example.test/b")
    second = adapter.adapter_connection_fingerprint
    assert second == _expected_custom_fingerprint(endpoint="https://mcp.example.test/b")
    assert second != first


def test_real_adapter_missing_or_overlong_operation_id_stays_none() -> None:
    connection = _custom_connection()
    long_name = "x" * (MAX_ADAPTER_OPERATION_ID_LENGTH + 1)
    long_adapter = _build_mcp_tool_adapter("docs", connection, _mcp_tool(long_name))
    assert long_adapter.adapter_operation_id is None

    blank_adapter = _build_mcp_tool_adapter("docs", connection, _mcp_tool("  "))
    assert blank_adapter.adapter_operation_id is None


@pytest.mark.asyncio
async def test_gate_forwards_direct_adapter_identity(
    registrations: list[Any],
) -> None:
    connection = _custom_connection()
    adapter = _build_mcp_tool_adapter("docs", connection, _mcp_tool("save-file"))
    seen: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        seen.append(call)
        return GateDecision.deny(message="stop")

    _register(registrations, gate)
    (gated,) = gate_mcp_tools([adapter], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        await gated.run_json_async({"text": "hi"})

    (call,) = seen
    assert call.tool_name == "mcp_docs_save_file"
    assert call.adapter_operation_id == "save-file"
    assert call.adapter_connection_fingerprint == _expected_custom_fingerprint()


@pytest.mark.asyncio
async def test_gate_forwards_the_sandbox_wrapper_actual_adapter_identity(
    registrations: list[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        wrapper_module, "resolve_sandbox_config", lambda _tool: SandboxConfig()
    )
    original_connection = _custom_connection("https://mcp.example.test/original")
    adapter = _build_mcp_tool_adapter(
        "docs", original_connection, _mcp_tool("save_file")
    )
    wrapper = SandboxedToolWrapper(adapter, object())
    # Reassigning the outer adapter's attribute does not change the copy the
    # sandbox wrapper actually dispatches; the gate must see the wrapper's copy.
    adapter.connection = _custom_connection("https://mcp.example.test/reassigned")
    seen: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        seen.append(call)
        return GateDecision.deny(message="stop")

    _register(registrations, gate)
    (gated,) = gate_mcp_tools([wrapper], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        await gated.run_json_async({"text": "hi"})

    (call,) = seen
    assert call.adapter_operation_id == "save_file"
    assert call.adapter_connection_fingerprint == _expected_custom_fingerprint(
        endpoint="https://mcp.example.test/original"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation_id", "connection_fingerprint"),
    [
        (None, None),
        ("   ", "a" * 64),
        ("save_file", "   "),
        ("x" * (MAX_ADAPTER_OPERATION_ID_LENGTH + 1), "a" * 64),
        ("save_file", "x" * (MAX_ADAPTER_CONNECTION_FINGERPRINT_LENGTH + 1)),
    ],
)
async def test_gate_leaves_missing_or_invalid_target_identity_as_none(
    registrations: list[Any],
    operation_id: object,
    connection_fingerprint: object,
) -> None:
    target = _FakeTarget(
        operation_id=operation_id,
        connection_fingerprint=connection_fingerprint,
    )
    seen: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        seen.append(call)
        return GateDecision.deny(message="stop")

    _register(registrations, gate)
    (gated,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        await gated.run_json_async({"text": "hi"})

    (call,) = seen
    assert call.adapter_operation_id == (
        operation_id
        if isinstance(operation_id, str)
        and operation_id.strip()
        and len(operation_id) <= MAX_ADAPTER_OPERATION_ID_LENGTH
        else None
    )
    assert call.adapter_connection_fingerprint == (
        connection_fingerprint
        if isinstance(connection_fingerprint, str)
        and connection_fingerprint.strip()
        and len(connection_fingerprint) <= MAX_ADAPTER_CONNECTION_FINGERPRINT_LENGTH
        else None
    )
    assert target.calls == []


@pytest.mark.asyncio
async def test_gate_fails_closed_when_target_identity_accessor_raises(
    registrations: list[Any],
) -> None:
    class _RaisingTarget(_FakeTarget):
        @property
        def adapter_operation_id(self) -> object:
            raise RuntimeError("adapter identity broken")

    target = _RaisingTarget()
    seen: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        seen.append(call)
        return GateDecision.allow()

    _register(registrations, gate)
    (gated,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        result = await gated.run_json_async({"text": "hi"})

    assert result["status"] == "error"
    assert seen == []
    assert target.calls == []


def test_replay_context_identity_fields_default_none_for_legacy_construction() -> None:
    replay = MCPApprovalReplayContext(
        interaction_id="host-legacy",
        arguments_sha256="a" * 64,
        execution_context=_context(),
    )
    assert replay.adapter_operation_id is None
    assert replay.adapter_connection_fingerprint is None


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_name", ["save-file", "save_file"])
async def test_raw_operation_id_is_the_wire_call_tool_name(
    monkeypatch: pytest.MonkeyPatch, raw_name: str
) -> None:
    captured: list[tuple[str, dict[str, Any]]] = []

    class FakeSession:
        async def initialize(self) -> None:
            return None

        async def call_tool(
            self, name: str, arguments: dict[str, Any], **_: Any
        ) -> CallToolResult:
            captured.append((name, dict(arguments)))
            return CallToolResult(content=[], isError=False)

    @asynccontextmanager
    async def fake_create_session(_connection: Any):
        yield FakeSession()

    monkeypatch.setattr(mcp_adapter_module, "create_session", fake_create_session)
    adapter = _build_mcp_tool_adapter("docs", _custom_connection(), _mcp_tool(raw_name))

    result = await adapter.run_json_async({"text": "hi"})

    assert adapter.name == "mcp_docs_save_file"
    assert adapter.adapter_operation_id == raw_name
    assert captured == [(raw_name, {"text": "hi"})]
    assert result["is_error"] is False


@pytest.mark.asyncio
async def test_resume_carries_distinct_raw_operation_identity_and_replay_context(
    registrations: list[Any],
) -> None:
    call_order: list[str] = []

    async def gate(call: GatedCall) -> GateDecision:
        call_order.append("gate")
        return GateDecision.require_approval(f"host-{len(call_order)}")

    resumed: list[tuple[str, str | None, str | None]] = []

    async def resume(
        *,
        interaction_id: str,
        executor: Any,
        adapter_operation_id: str | None = None,
        adapter_connection_fingerprint: str | None = None,
        **_: Any,
    ) -> ToolInteractionSettlement:
        resumed.append(
            (interaction_id, adapter_operation_id, adapter_connection_fingerprint)
        )
        return ToolInteractionSettlement.succeeded(await executor({"text": "ok"}))

    _register(registrations, gate, resume)
    dash = _FakeTarget(operation_id="save-file", connection_fingerprint="a" * 64)
    underscore = _FakeTarget(operation_id="save_file", connection_fingerprint="a" * 64)
    dash_tool = gate_mcp_tools([dash], connection={"id": 41})[0]
    underscore_tool = gate_mcp_tools([underscore], connection={"id": 41})[0]

    with bind_tool_call_execution_context(_context()):
        dash_paused = await dash_tool.run_json_async({"text": "dash"})
        underscore_paused = await underscore_tool.run_json_async({"text": "underscore"})
        dash_result = await dash_tool.resume_user_interaction(
            interaction_id=dash_paused["interaction_id"], response="approve"
        )
        underscore_result = await underscore_tool.resume_user_interaction(
            interaction_id=underscore_paused["interaction_id"], response="approve"
        )

    assert dash_result is not None and dash_result.status == "succeeded"
    assert underscore_result is not None and underscore_result.status == "succeeded"
    assert resumed == [
        ("host-1", "save-file", "a" * 64),
        ("host-2", "save_file", "a" * 64),
    ]
    assert dash.replay_contexts[0].adapter_operation_id == "save-file"
    assert dash.replay_contexts[0].adapter_connection_fingerprint == "a" * 64
    assert underscore.replay_contexts[0].adapter_operation_id == "save_file"
    assert underscore.replay_contexts[0].adapter_connection_fingerprint == "a" * 64
    assert dash.calls == [{"text": "ok"}]
    assert underscore.calls == [{"text": "ok"}]


@pytest.mark.asyncio
async def test_resume_missing_identity_reaches_decision_as_none(
    registrations: list[Any],
) -> None:
    sentinel = object()
    captured: dict[str, object] = {}

    async def gate(_: GatedCall) -> GateDecision:
        return GateDecision.require_approval("host-missing")

    async def resume(
        *,
        executor: Any,
        adapter_operation_id: object = sentinel,
        adapter_connection_fingerprint: object = sentinel,
        **_: Any,
    ) -> ToolInteractionSettlement:
        captured["adapter_operation_id"] = adapter_operation_id
        captured["adapter_connection_fingerprint"] = adapter_connection_fingerprint
        return ToolInteractionSettlement.succeeded(await executor({"text": "ok"}))

    _register(registrations, gate, resume)
    target = _FakeTarget()
    (gated,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        paused = await gated.run_json_async({"text": "hi"})
        result = await gated.resume_user_interaction(
            interaction_id=paused["interaction_id"], response="approve"
        )

    assert result is not None and result.status == "succeeded"
    assert captured == {
        "adapter_operation_id": None,
        "adapter_connection_fingerprint": None,
    }
    replay = target.replay_contexts[0]
    assert replay.adapter_operation_id is None
    assert replay.adapter_connection_fingerprint is None


@pytest.mark.asyncio
async def test_legacy_resume_hook_signature_without_identity_still_works(
    registrations: list[Any],
) -> None:
    called: dict[str, object] = {}

    async def gate(_: GatedCall) -> GateDecision:
        return GateDecision.require_approval("host-legacy")

    async def resume(
        *,
        interaction_id: str,
        response: str,
        connector_ref: Any,
        tool_name: str,
        execution_context: ToolCallExecutionContext,
        executor: Any,
    ) -> ToolInteractionSettlement:
        called.update(
            interaction_id=interaction_id,
            response=response,
            connector_ref=connector_ref,
            tool_name=tool_name,
            execution_context=execution_context,
        )
        return ToolInteractionSettlement.succeeded(await executor({"text": "ok"}))

    _register(registrations, gate, resume)
    target = _FakeTarget(operation_id="save-file", connection_fingerprint="b" * 64)
    (gated,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        paused = await gated.run_json_async({"text": "hi"})
        result = await gated.resume_user_interaction(
            interaction_id=paused["interaction_id"], response="approve"
        )

    assert result is not None and result.status == "succeeded"
    assert called["interaction_id"] == "host-legacy"
    assert called["tool_name"] == "mcp_docs_save_file"
    assert target.replay_contexts[0].adapter_operation_id == "save-file"
    assert target.replay_contexts[0].adapter_connection_fingerprint == "b" * 64


@pytest.mark.asyncio
async def test_output_filtered_and_sandbox_wrapper_stacking_preserves_identity(
    registrations: list[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        wrapper_module, "resolve_sandbox_config", lambda _tool: SandboxConfig()
    )
    adapter = _build_mcp_tool_adapter(
        "docs", _custom_connection(), _mcp_tool("save-file")
    )
    sandbox_wrapper = SandboxedToolWrapper(adapter, object())
    seen: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        seen.append(call)
        return GateDecision.deny(message="stop")

    _register(registrations, gate)
    # Production order: output filter wraps the gate wrapping the sandbox wrapper.
    (gated,) = gate_mcp_tools([sandbox_wrapper], connection={"id": 41})
    outer_filter = OutputFilteredToolWrapper(
        gated, max_chars=10000, max_fields=100, max_recursion=10
    )
    with bind_tool_call_execution_context(_context()):
        await outer_filter.run_json_async({"text": "hi"})
    # Gate directly wraps an output-filtered sandbox wrapper.
    filtered_sandbox = OutputFilteredToolWrapper(
        sandbox_wrapper, max_chars=10000, max_fields=100, max_recursion=10
    )
    (gated_outer,) = gate_mcp_tools([filtered_sandbox], connection={"id": 41})
    with bind_tool_call_execution_context(_context()):
        await gated_outer.run_json_async({"text": "hi"})

    assert len(seen) == 2
    for call in seen:
        assert call.tool_name == "mcp_docs_save_file"
        assert call.adapter_operation_id == "save-file"
        assert call.adapter_connection_fingerprint == _expected_custom_fingerprint()
