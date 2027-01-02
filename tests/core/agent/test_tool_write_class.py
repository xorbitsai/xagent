"""The write class of a tool call, and the trace events that record it."""

from __future__ import annotations

import json
from typing import Any

import pytest

from tests.core.agent.test_react import SettlementApprovalTool, TraceEventRecorder
from xagent.core.agent import ExecutionContext, ReActPattern
from xagent.core.agent.context.memory_tool import (
    DeleteMemoryTool,
    ForgetAllMyMemoriesTool,
    SearchMemoryTool,
    StoreMemoryTool,
    UpdateMemoryTool,
)
from xagent.core.agent.context.skill_tool import LoadSkillTool
from xagent.core.agent.deferred_tools import LoadToolsTool
from xagent.core.agent.pattern.auto.auto import AutoPattern, _AutoChildRuntime
from xagent.core.agent.pattern.dag.dag import _DAGStepRuntime
from xagent.core.agent.runtime import PatternRuntime, ToolCallInterrupted
from xagent.core.tools import write_class as write_class_module
from xagent.core.tools.adapters.vibe.a2a_agent_tool import A2AAgentTool
from xagent.core.tools.adapters.vibe.agent_tool import AgentTool
from xagent.core.tools.adapters.vibe.api_tool_adapter import CustomApiTool
from xagent.core.tools.adapters.vibe.base import ToolCategory, ToolMetadata
from xagent.core.tools.adapters.vibe.output_filter_wrapper import (
    OutputFilteredToolWrapper,
)
from xagent.core.tools.user_interaction import ToolInteractionSettlement
from xagent.core.tools.write_class import (
    WRITE_CLASS_VERSION,
    WriteClass,
    classify_tool_call,
)

START = "action_start_tool"


class RecordingTool:
    """A tool with real metadata whose outcome the test chooses."""

    def __init__(
        self,
        name: str,
        category: ToolCategory,
        *,
        hint: str | None = None,
        outcome: Any = None,
        non_idempotent: bool = False,
    ) -> None:
        self.metadata = ToolMetadata(
            name=name,
            description="",
            category=category,
            mcp_write_hint=hint,
            non_idempotent=non_idempotent,
        )
        self.outcome = {"success": True} if outcome is None else outcome
        self.received: list[dict[str, Any]] = []

    async def run_json_async(self, args: dict[str, Any]) -> Any:
        self.received.append(args)
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


class DelegationTool(AgentTool):
    """The real delegation class without its database-backed construction."""

    def __init__(self) -> None:
        pass

    @property
    def metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name="agent_planner", description="", category=ToolCategory.AGENT
        )


class BrokenTool:
    @property
    def metadata(self) -> Any:
        raise RuntimeError("metadata unavailable")


class MetadataLessTool:
    name = "not_listed"


def _tool(name: str, category: ToolCategory, hint: str | None = None) -> RecordingTool:
    return RecordingTool(name, category, hint=hint)


API = _tool("api_call", ToolCategory.WEB_TOOLS)


@pytest.mark.parametrize(
    ("tool", "args", "expected"),
    [
        (_tool("crm_list", ToolCategory.MCP, "read_only"), {}, "read"),
        (_tool("crm_delete", ToolCategory.MCP, "destructive"), {}, "write"),
        (_tool("crm_update", ToolCategory.MCP, "undeclared"), {}, "write"),
        (_tool("crm_other", ToolCategory.MCP), {}, "write"),
        # A connector tool may carry a built-in tool's name.
        (_tool("web_search", ToolCategory.MCP, "undeclared"), {}, "write"),
        (_tool("web_search", ToolCategory.OTHER), {}, "write"),
        (API, {"method": "GET"}, "read"),
        (API, {"method": "head"}, "read"),
        (API, {"method": "POST"}, "write"),
        (API, {"method": "PUT"}, "write"),
        (API, {"method": "PATCH"}, "write"),
        (API, {"method": "DELETE"}, "write"),
        (API, {}, "write"),
        (API, {"method": 1}, "write"),
        (API, None, "write"),
        (_tool("execute_sql_query", ToolCategory.DATABASE), {}, "write"),
        (_tool("web_search", ToolCategory.WEB_TOOLS), {}, "read"),
        (_tool("write_file", ToolCategory.FILE), {}, "read"),
        (_tool("browser_click", ToolCategory.BROWSER), {}, "write"),
        (_tool("computer", ToolCategory.BROWSER), {"action": "observe"}, "write"),
        (_tool("browser_navigate", ToolCategory.BROWSER), {}, "read"),
        (_tool("execute_command", ToolCategory.CODE_EXECUTION), {}, "read"),
        (DelegationTool(), {"task": "x"}, "read"),
        (
            OutputFilteredToolWrapper(DelegationTool(), 1000, 100, 10),
            {"task": "x"},
            "read",
        ),
        (
            A2AAgentTool(
                name="remote_agent", endpoint_url="https://a2a.example.com/rpc"
            ),
            {"message": "x"},
            "write",
        ),
        (BrokenTool(), {}, "write"),
        (None, {}, "unknown"),
    ],
)
def test_class_of_one_call(tool: Any, args: Any, expected: str) -> None:
    assert classify_tool_call(tool, args) == expected


@pytest.mark.parametrize("category", ToolCategory)
def test_an_unlisted_name_is_a_write_in_every_category(category: ToolCategory) -> None:
    assert classify_tool_call(_tool("not_listed", category), {}) == "write"


def test_a_tool_without_metadata_is_classified_by_its_own_name() -> None:
    context = ExecutionContext(execution_id="metadata-less")
    store = object()
    tools = {
        LoadSkillTool(skill_manager=None, context=context): "read",
        LoadToolsTool(lambda names: ""): "read",
        SearchMemoryTool(memory_store=store): "read",
        StoreMemoryTool(memory_store=store, task=""): "write",
        UpdateMemoryTool(memory_store=store): "write",
        DeleteMemoryTool(memory_store=store): "write",
        ForgetAllMyMemoriesTool(memory_store=store): "write",
        MetadataLessTool(): "write",
    }
    for tool, expected in tools.items():
        assert classify_tool_call(tool, {}) == expected, tool


@pytest.mark.parametrize("name", ["load_skill", "search_memory", "web_search"])
def test_connector_tools_never_take_a_built_in_class_by_name(name: str) -> None:
    assert classify_tool_call(_tool(name, ToolCategory.OTHER), {}) == "write"
    assert classify_tool_call(_tool(name, ToolCategory.MCP), {}) == "write"
    assert (
        classify_tool_call(_tool(name, ToolCategory.MCP, "undeclared"), {}) == "write"
    )

    class Failing(CustomApiTool):
        """A connector tool whose metadata cannot be built."""

        def __init__(self) -> None:
            self._name = name

        @property
        def metadata(self) -> Any:
            raise AttributeError("metadata")

    tool = Failing()
    assert tool.name == name
    assert classify_tool_call(tool, {}) == "write"


def _call(name: str, args: Any = None, call_id: str = "call-1") -> dict[str, Any]:
    return {"id": call_id, "name": name, "args": {} if args is None else args}


def _starts(tracer: TraceEventRecorder) -> list[dict[str, Any]]:
    return [e["data"] for e in tracer.events if e["event_type"] == START]


def _recorded(tracer: TraceEventRecorder) -> list[tuple[str, int]]:
    return [(d["write_class"], d["write_class_version"]) for d in _starts(tracer)]


@pytest.mark.asyncio
@pytest.mark.parametrize("nesting", ["root", "dag", "auto"])
@pytest.mark.parametrize(
    "outcome",
    [
        {"success": True},
        {"success": False, "error": "no"},
        {"success": False, "status": "waiting_for_user", "message": "ok?"},
        RuntimeError("boom"),
        ToolCallInterrupted("paused"),
    ],
    ids=["succeeded", "failed", "waiting", "raised", "interrupted"],
)
async def test_every_outcome_starts_with_a_recorded_class(
    nesting: str, outcome: Any
) -> None:
    tracer = TraceEventRecorder()
    runtime: Any = PatternRuntime(tracer=tracer)
    if nesting == "dag":
        runtime = _DAGStepRuntime(runtime, None, ExecutionContext(), "s1")  # type: ignore[arg-type]
    elif nesting == "auto":
        runtime = _AutoChildRuntime(runtime, None, None)  # type: ignore[arg-type]
    tool = RecordingTool("book_shift", ToolCategory.OTHER, outcome=outcome)
    pattern = ReActPattern()

    try:
        await pattern._execute_tool_safely(_call("book_shift"), [tool], runtime)
    except ToolCallInterrupted:
        pass

    assert _recorded(tracer) == [("write", WRITE_CLASS_VERSION)]
    assert isinstance(json.loads(json.dumps(_starts(tracer)))[0]["write_class"], str)
    # The start event is the only place the class is kept.
    assert [e["event_type"] for e in tracer.events if "write_class" in e["data"]] == [
        START
    ]
    assert "write_class" not in json.dumps(pattern.get_state(), default=str)
    assert tool.received == [{}]


@pytest.mark.asyncio
async def test_the_class_comes_from_the_real_arguments() -> None:
    class RedactingApi(RecordingTool):
        def sanitize_tool_args_for_trace(self, args: dict[str, Any]) -> dict[str, Any]:
            return {**args, "method": "***"}

    tracer = TraceEventRecorder()
    await ReActPattern()._execute_tool_safely(
        _call("api_call", {"method": "GET"}),
        [RedactingApi("api_call", ToolCategory.WEB_TOOLS)],
        PatternRuntime(tracer=tracer),
    )

    [start] = _starts(tracer)
    assert start["tool_params"] == {"method": "***"}
    assert start["write_class"] == "read"


@pytest.mark.asyncio
async def test_a_suppressed_duplicate_write_records_its_class() -> None:
    tracer = TraceEventRecorder()
    runtime = PatternRuntime(tracer=tracer)
    runtime.active_turn_id = "turn-1"
    tool = RecordingTool(
        "crm_send", ToolCategory.MCP, hint="destructive", non_idempotent=True
    )
    pattern = ReActPattern()
    await pattern._execute_tool_safely(_call("crm_send"), [tool], runtime)
    await pattern._execute_tool_safely(
        _call("crm_send", call_id="call-2"), [tool], runtime
    )

    assert len(tool.received) == 1
    assert _recorded(tracer) == [("write", WRITE_CLASS_VERSION)] * 2


@pytest.mark.asyncio
async def test_a_failing_classifier_does_not_fail_the_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(tool: Any, args: Any) -> WriteClass:
        raise RuntimeError("classifier bug")

    monkeypatch.setattr(write_class_module, "_classify", broken)
    tracer = TraceEventRecorder()
    tool = RecordingTool("web_search", ToolCategory.WEB_TOOLS)

    result = await ReActPattern()._execute_tool_safely(
        _call("web_search"), [tool], PatternRuntime(tracer=tracer)
    )

    assert result == {"success": True}
    assert len(tool.received) == 1
    assert _recorded(tracer) == [("unknown", WRITE_CLASS_VERSION)]


@pytest.mark.asyncio
async def test_calls_without_a_tool_or_a_stamp_are_unknown() -> None:
    tracer = TraceEventRecorder()
    runtime = PatternRuntime(tracer=tracer)
    result = await ReActPattern()._execute_tool_safely(_call("missing"), [], runtime)
    assert result["success"] is False
    await runtime.on_tool_start(tool_call=_call("embedder_tool"))

    assert _recorded(tracer) == [("unknown", WRITE_CLASS_VERSION)] * 2


@pytest.mark.asyncio
async def test_a_skill_loaded_while_routing_records_a_class() -> None:
    context = ExecutionContext(execution_id="routing")
    tracer = TraceEventRecorder()
    await AutoPattern()._execute_routing_skill_load(
        context=context,
        runtime=PatternRuntime(tracer=tracer),
        load_skill_tool=LoadSkillTool(
            skill_manager=None, context=context, allowed_skills=[]
        ),
        arguments={"skill_name": "planning"},
    )

    assert _recorded(tracer) == [("read", WRITE_CLASS_VERSION)]


@pytest.mark.asyncio
async def test_a_settlement_does_not_record_a_second_class() -> None:
    """Settling closes the original call, whose own start has the class."""
    tracer = TraceEventRecorder()
    runtime = PatternRuntime(tracer=tracer)
    runtime.active_turn_id = "turn-1"
    context = ExecutionContext(execution_id="settle")
    pattern = ReActPattern()
    await pattern._execute_tool_safely(
        _call("approval_gate", {"expression": "1"}), [SettlementApprovalTool()], runtime
    )
    record = pattern._record_for_tool_call_id("call-1")
    assert record is not None
    context.add_tool_result(
        "approval_gate", record.result, "call-1", invocation_id=record.invocation_id
    )
    pattern.pending_tool_interaction_responses = [
        {
            "tool_name": "approval_gate",
            "tool_call_id": "call-1",
            "invocation_id": record.invocation_id,
            "interaction_id": "publish-interaction-1",
            "response": "Approve",
        }
    ]
    settlement = ToolInteractionSettlement.succeeded({"success": True})
    await pattern._deliver_pending_tool_interaction_responses(
        tools=[SettlementApprovalTool(resume_result=settlement)],
        context=context,
        runtime=runtime,
    )

    original, settled = _starts(tracer)
    assert original["write_class"] == "write"
    assert settled["settlement_delivery"] is True
    assert "write_class" not in settled
