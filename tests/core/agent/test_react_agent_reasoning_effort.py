"""``agent_reasoning_effort``: the agent's reasoning preference on the ReAct
main loop.

Only the main loop's model call carries it. A turn that forces a tool call
withholds ``low`` / ``medium`` / ``high`` (a model rejects reasoning together
with a required tool call); ``off`` is always sent.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from xagent.core.agent import ExecutionContext, ReActPattern
from xagent.core.agent.runtime import PatternRuntime

from .test_react_tool_choice_capability import _ScriptedLLM, _tool_call

_FINAL_CALL = _tool_call(
    "final_answer",
    json.loads(
        json.dumps(
            {"response_language": "English", "answer": "Done.", "outcome": "completed"}
        )
    ),
    "done",
)


class _EffortLLM(_ScriptedLLM):
    def __init__(self, *, supported: bool, forwarded: bool | None = None) -> None:
        super().__init__([_FINAL_CALL], supports_forced_tool_choice=True)
        self.supports_reasoning_effort = supported
        if forwarded is not None:
            self.reasoning_effort_forwarded = forwarded


async def _spy(monkeypatch, hook: str) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []
    original = getattr(PatternRuntime, hook)

    async def spy(self, *, metadata=None, **kwargs):
        seen.append(dict(metadata or {}))
        return await original(self, metadata=metadata, **kwargs)

    monkeypatch.setattr(PatternRuntime, hook, spy)
    return seen


async def _run_one_turn(
    llm: Any,
    effort: str | None,
    *,
    tool_choice: str | None = "auto",
    forced: bool = False,
) -> None:
    pattern = ReActPattern(
        max_iterations=2,
        agent_tool_choice=tool_choice,
        agent_reasoning_effort=effort,
    )
    pattern.force_final_answer_next = forced
    context = ExecutionContext(execution_id="agent-reasoning-effort")
    context.add_user_message("Reply.")
    result = await pattern.run(context=context, tools=[], llm=llm)
    assert result["success"] is True, result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("effort", "tool_choice", "forced", "supported", "decision", "sent"),
    [
        ("high", "auto", False, True, "requested", "high"),
        ("high", "required", True, True, "forced_tool_choice", None),
        ("medium", None, False, True, "forced_tool_choice", None),
        ("high", "auto", False, False, "unsupported", None),
        ("off", "required", True, True, "requested", "off"),
        (None, "auto", False, True, "not_requested", None),
    ],
    ids=[
        "auto_turn",
        "forced_turn",
        "unset_tool_choice",
        "unsupported",
        "off",
        "unset",
    ],
)
async def test_effort_is_sent_only_where_the_model_can_take_it(
    effort, tool_choice, forced, supported, decision, sent, monkeypatch
) -> None:
    llm = _EffortLLM(supported=supported)
    started = await _spy(monkeypatch, "on_llm_start")
    ended = await _spy(monkeypatch, "on_llm_end")

    await _run_one_turn(llm, effort, tool_choice=tool_choice, forced=forced)

    assert llm.calls[0].get("agent_reasoning_effort") == sent
    assert ("agent_reasoning_effort" in llm.calls[0]) is (sent is not None)
    assert "reasoning_effort" not in llm.calls[0]
    assert started[0]["agent_reasoning_effort"] == effort
    assert started[0]["reasoning_effort_decision"] == decision
    assert ended[-1]["reasoning_effort_decision"] == decision
    assert ("reasoning_effort_applied" in ended[-1]) is (decision == "requested")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("forwarded", "applied"), [(None, True), (True, True), (False, False)]
)
async def test_applied_follows_what_the_serving_model_kept(
    forwarded, applied, monkeypatch
) -> None:
    llm = _EffortLLM(supported=True, forwarded=forwarded)
    ended = await _spy(monkeypatch, "on_llm_end")

    await _run_one_turn(llm, "low")

    assert ended[-1]["reasoning_effort_applied"] is applied
