"""The request prefix (system message, then tools) must not change mid-run.

Providers cache by prefix, and the system message comes first. A tool joining
the schema mid-run (a loaded deferred tool, or the stored-result reader after a
spill) may only append to the tools array; it must never alter the system text.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from os.path import commonprefix
from pathlib import Path
from typing import Any

import pytest

from tests.core.agent.test_react import (
    FakeLLM,
    FakeReadToolResultTool,
    FakeTool,
    FakeWorkspaceOutputTool,
    _tool_call_response,
)
from tests.core.agent.test_react_deferred_builtin_schemas import (
    CATEGORIES,
    BuiltinTool,
)
from tests.core.agent.test_react_deferred_connector_schemas import ConnectorTool
from xagent.core.agent.context.execution import (
    CLOCK_TIMEZONE_METADATA_KEY,
    TOOL_EVIDENCE_REMOVED_METADATA_KEY,
    ExecutionContext,
)
from xagent.core.agent.deferred_tools import LOAD_TOOLS_NAME
from xagent.core.agent.grounding import evidence_facts, grounding_rule
from xagent.core.agent.pattern.react import ReActPattern
from xagent.core.file_ref import final_deliverable_file_reference_instructions
from xagent.core.tools.adapters.vibe.base import ToolCategory
from xagent.core.tools.tool_result_spill import (
    SPILL_READ_TOOL_NAME,
    SPILL_RESERVED_RESULT_KEY,
    SpillTarget,
    spill_dir_for_workspace,
    spill_oversized_values,
)


def _system(call: dict[str, Any]) -> str:
    return "\n".join(
        str(m["content"]) for m in call["messages"] if m.get("role") == "system"
    )


def _tools(call: dict[str, Any]) -> list[str]:
    return [json.dumps(t, sort_keys=True) for t in call.get("tools") or []]


def _names(call: dict[str, Any]) -> list[str]:
    return [t["function"]["name"] for t in call.get("tools") or []]


def _spilling_tool(tmp_path: Path) -> FakeTool:
    target = SpillTarget(spill_dir=spill_dir_for_workspace(tmp_path), max_chars=100)

    class SpillingTool(FakeTool):
        async def run_json_async(self, args: dict[str, Any]) -> Any:
            spilled, records = spill_oversized_values(
                {"output": "x" * 300},
                target,
                tool_name="calculator",
                max_recursion=20,
            )
            return {**spilled, SPILL_RESERVED_RESULT_KEY: records}

    return SpillingTool()


def _ctx(tmp_path: Path) -> ExecutionContext:
    context = ExecutionContext()
    context.attach_workspace("ws", str(tmp_path))
    context.add_user_message("q")
    return context


def _assert_prefix_stable(before: dict[str, Any], after: dict[str, Any]) -> None:
    assert _system(before) == _system(after)
    old, new = _tools(before), _tools(after)
    assert new[: len(old)] == old


def _spill_call() -> dict[str, Any]:
    return _tool_call_response("s", "calculator", '{"expression": "1+1"}')


def _final() -> dict[str, Any]:
    return _tool_call_response("f", "final_answer", '{"answer": "done"}')


@pytest.mark.asyncio
@pytest.mark.parametrize("lookup", [False, True])
async def test_flash_shares_rules_before_tool_permissions_diverge(lookup: bool) -> None:
    context = ExecutionContext(system_prompt="You are helpful.")
    context.metadata[TOOL_EVIDENCE_REMOVED_METADATA_KEY] = False
    context.add_user_message("Calculate 1+1")
    tool = FakeTool()
    tools = [tool, FakeWorkspaceOutputTool()] if lookup else [tool]
    llm = FakeLLM(responses=[_spill_call(), _final()])
    await ReActPattern(max_iterations=2, finalize_after_tool_result=True).run(
        context=context, tools=tools, llm=llm
    )

    work, answer = llm.calls
    shared = commonprefix([_system(work), _system(answer)])
    assert "the exact markdown_link" in shared
    assert "Preserve every returned file_id exactly" in shared
    assert "Never include internal FileRefs" in shared
    assert "reported under the wrong entity" in shared
    assert "A citation or search snippet" in shared
    assert "An observed mismatch, age, correlation" in shared
    assert shared.endswith("report the gap instead. ")
    for call, can_work in ((work, True), (answer, False)):
        prompt = _system(call)
        heading_count = prompt.count("## FINAL DELIVERABLE FILE REFERENCES")
        assert heading_count == (0 if can_work else 1)
        can_lookup = can_work and lookup
        assert ("get_workspace_output_files" in _names(call)) == can_lookup
        assert ("call get_workspace_output_files once" in prompt) == can_lookup
        assert ("lookup is unavailable" in prompt) != can_lookup
        # Moving the shared paragraphs must neither drop nor duplicate a rule.
        file_rules = final_deliverable_file_reference_instructions(
            can_lookup=can_lookup, include_heading=False
        )
        for paragraph in file_rules.split("\n\n"):
            assert prompt.count(paragraph) == 1
        assert prompt.count("Do not introduce specific entities") == 1
        assert ("use an appropriate tool to verify" in prompt) == can_work
        assert ("tool-call arguments that assert facts" in prompt) == can_work
        assert ("If requested source content was not inspected" in prompt) != can_work
    assert tool.calls == [{"expression": "1+1"}]
    assert _names(answer) == ["final_answer"]
    assert answer["tool_choice"] == "required"
    assert (
        "Available tool names for this LLM call" not in answer["messages"][1]["content"]
    )


@pytest.mark.parametrize(
    ("flash", "state"), [(False, "intact"), (True, "unknown"), (True, "removed")]
)
def test_work_prompt_keeps_default_grounding_outside_intact_flash(
    flash: bool, state: str
) -> None:
    context = ExecutionContext()
    if state != "unknown":
        context.metadata[TOOL_EVIDENCE_REMOVED_METADATA_KEY] = state == "removed"
    context.add_user_message("Calculate 1+1")
    messages = ReActPattern(finalize_after_tool_result=flash)._messages_for_llm(
        context, has_tools=True, tool_names=["calculator"]
    )
    prompt = messages[0]["content"]
    assert grounding_rule() in prompt
    assert grounding_rule(common_first=True) not in prompt
    assert (
        final_deliverable_file_reference_instructions(
            can_lookup=False, include_heading=False
        )
        in prompt
    )


@pytest.mark.parametrize("state", ["unknown", "removed"])
def test_flash_keeps_evidence_warning_before_grounding(state: str) -> None:
    context = ExecutionContext()
    if state == "removed":
        context.metadata[TOOL_EVIDENCE_REMOVED_METADATA_KEY] = True
    context.add_user_message("What did the tool return?")
    messages = ReActPattern(finalize_after_tool_result=True)._messages_for_llm(
        context, has_tools=True, force_final_answer=True, tool_names=["final_answer"]
    )
    prompt = messages[0]["content"]
    assert final_deliverable_file_reference_instructions(can_lookup=False) in prompt
    assert prompt.index(evidence_facts(state)) < prompt.index(
        grounding_rule(can_call_tools=False)
    )


@pytest.mark.asyncio
async def test_spill_reader_joining_mid_run_leaves_the_system_message_alone(
    tmp_path: Path,
) -> None:
    llm = FakeLLM(responses=[_spill_call(), _final()])
    await ReActPattern(max_iterations=4).run(
        context=_ctx(tmp_path),
        tools=[_spilling_tool(tmp_path), FakeReadToolResultTool()],
        llm=llm,
    )

    assert SPILL_READ_TOOL_NAME not in _names(llm.calls[0])
    assert _names(llm.calls[1])[-1] == SPILL_READ_TOOL_NAME
    _assert_prefix_stable(llm.calls[0], llm.calls[1])
    # The reader is still announced, by a sentence that never changes.
    turn = llm.calls[0]["messages"][1]["content"]
    assert SPILL_READ_TOOL_NAME in turn
    assert turn == llm.calls[1]["messages"][1]["content"]


@pytest.mark.asyncio
async def test_loads_then_a_spill_never_touch_the_system_message(
    tmp_path: Path,
) -> None:
    tools = [
        _spilling_tool(tmp_path),
        FakeReadToolResultTool(),
        ConnectorTool("notion_search", "notion"),
        BuiltinTool("generate_image", ToolCategory.IMAGE),
    ]
    llm = FakeLLM(
        responses=[
            _tool_call_response("l1", LOAD_TOOLS_NAME, '{"names": ["notion_search"]}'),
            _tool_call_response("l2", LOAD_TOOLS_NAME, '{"names": ["image"]}'),
            _spill_call(),
            _final(),
        ]
    )
    await ReActPattern(
        max_iterations=8,
        defer_connector_schemas=True,
        defer_builtin_tool_categories=CATEGORIES,
    ).run(context=_ctx(tmp_path), tools=tools, llm=llm)

    assert len(llm.calls) == 4
    assert _names(llm.calls[1])[-1] == "notion_search"
    assert _names(llm.calls[2])[-1] == "generate_image"
    assert SPILL_READ_TOOL_NAME in _names(llm.calls[3])
    for before, after in zip(llm.calls, llm.calls[1:]):
        assert _system(before) == _system(after)
    # Each load only appends. (The reader is placed ahead of loaded tools, so
    # the spill call is checked on the system message alone.)
    assert _tools(llm.calls[2])[: len(_tools(llm.calls[1]))] == _tools(llm.calls[1])


class _FakeSender:
    """A run of one workspace for one sender: same built-ins, own connectors."""

    def __init__(self, *connectors: tuple[str, str]) -> None:
        self.tools: list[Any] = [
            FakeTool(),
            BuiltinTool("web_search", ToolCategory.WEB_TOOLS),
            *(ConnectorTool(name, source) for name, source in connectors),
        ]


async def _first_call(
    sender: _FakeSender, *, zone: str, **pattern_kwargs: Any
) -> dict[str, Any]:
    context = ExecutionContext()
    context.metadata[CLOCK_TIMEZONE_METADATA_KEY] = zone
    context.add_user_message("What is on my calendar?")
    llm = FakeLLM(responses=[_final()])
    await ReActPattern(max_iterations=2, **pattern_kwargs).run(
        context=context, tools=sender.tools, llm=llm
    )
    return llm.calls[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("defer", [True, False])
async def test_senders_of_a_workspace_share_system_and_a_tool_prefix(
    defer: bool,
) -> None:
    a = _FakeSender(("hubspot_search", "hubspot"), ("notion_search", "notion"))
    b = _FakeSender(("slack_post", "slack"))
    call_a = await _first_call(
        a, zone="Australia/Melbourne", defer_connector_schemas=defer
    )
    call_b = await _first_call(
        b, zone="America/New_York", defer_connector_schemas=defer
    )

    # Different senders, different zones and connectors: same system bytes.
    assert _system(call_a) == _system(call_b)
    names_a = _names(call_a)
    connector_names = {"hubspot_search", "notion_search", "slack_post"}
    lead = next(
        (i for i, n in enumerate(names_a) if n in connector_names), len(names_a)
    )
    # Everything before the first sender-specific tool is shared, and holds
    # the shared tools and the control tools.
    assert lead >= 3 and "final_answer" in names_a[:lead]
    assert _tools(call_a)[:lead] == _tools(call_b)[:lead]
    if not defer:
        assert names_a[lead] in connector_names
        assert not connector_names & set(names_a[:lead])
    # The per-sender facts are still sent, in the turn context.
    turn_a = call_a["messages"][-1]["content"]
    assert "Turn-start date (Australia/Melbourne)" in turn_a
    assert "hubspot_search" in turn_a


@pytest.mark.asyncio
@pytest.mark.parametrize("flash", [False, True])
async def test_connector_discovery_order_does_not_change_prompt_prefix(
    flash: bool,
) -> None:
    async def run(names: list[str]) -> list[dict[str, Any]]:
        connectors = [ConnectorTool(name, "calendar") for name in names]
        tools = [*connectors, FakeTool()]
        context = ExecutionContext(created_at=datetime(2026, 1, 1, tzinfo=timezone.utc))
        context.add_user_message("Find tomorrow's meetings")
        llm = FakeLLM(
            responses=[
                _tool_call_response("c", "find_events", '{"query": "tomorrow"}'),
                _final(),
            ]
        )
        await ReActPattern(max_iterations=2, finalize_after_tool_result=flash).run(
            context=context, tools=tools, llm=llm
        )
        assert [tool.name for tool in tools[:2]] == names
        assert [tool.name for tool in connectors if tool.calls] == ["find_events"]
        return llm.calls

    first = await run(["list_calendars", "find_events"])
    second = await run(["find_events", "list_calendars"])
    assert first[0]["messages"] == second[0]["messages"]
    assert json.dumps(first[0]["tools"]) == json.dumps(second[0]["tools"])
    assert _names(first[0])[-2:] == ["find_events", "list_calendars"]
    if flash:
        assert _names(first[1]) == _names(second[1]) == ["final_answer"]
    else:
        _assert_prefix_stable(first[0], first[1])
        _assert_prefix_stable(second[0], second[1])
