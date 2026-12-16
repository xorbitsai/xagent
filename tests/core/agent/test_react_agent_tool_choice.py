"""``agent_tool_choice``: the agent's own preference on the ReAct main loop.

``None`` and ``"required"`` keep the forced tool call; ``"auto"`` lets the
model decide, so ordinary and forced-answer turns both send ``auto`` and an
ordinary turn may be answered in plain text. A forced-answer turn never
allows plain text.
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any

import pytest

from xagent.core.agent import ExecutionContext, ReActPattern
from xagent.core.agent.runtime import PatternRuntime

from .test_react_tool_choice_capability import _ScriptedLLM, _tool_call

_FINAL = json.dumps(
    {"response_language": "English", "answer": "Done.", "outcome": "completed"}
)
_FINAL_CALL = _tool_call("final_answer", json.loads(_FINAL), "done")
_EMPTY_FINAL_CALL = _tool_call(
    "final_answer",
    {"response_language": "English", "answer": "", "outcome": "completed"},
    "empty",
)
_PLAIN_TEXT_RULE = "plain assistant text only when the task is fully complete"


def _openai_llm(mocker) -> tuple[Any, Any]:
    def chunk(tool_calls=None, finish_reason=None):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content=None, tool_calls=tool_calls),
                    finish_reason=finish_reason,
                )
            ]
        )

    async def stream():
        yield chunk(
            [
                SimpleNamespace(
                    index=0,
                    id="call_final",
                    type="function",
                    function=SimpleNamespace(name="final_answer", arguments=_FINAL),
                )
            ]
        )
        yield chunk(finish_reason="tool_calls")

    client = mocker.AsyncMock()
    client.chat.completions.create.side_effect = lambda **_kw: stream()
    mocker.patch("xagent.core.model.chat.basic.openai.AsyncOpenAI", return_value=client)
    from xagent.core.model.chat.basic.openai import OpenAILLM

    llm = OpenAILLM(model_name="gpt-4o-mini", base_url=None, api_key="test-key")
    return llm, lambda: [
        dict(c.kwargs) for c in client.chat.completions.create.call_args_list
    ]


def _llm(kind: str, mocker) -> tuple[Any, Any]:
    """A model of the given kind and a function returning the requests it got."""
    if kind == "openai":
        return _openai_llm(mocker)
    llm = _ScriptedLLM([_FINAL_CALL], supports_forced_tool_choice=True)
    return llm, lambda: list(llm.calls)


def _without_clock(requests: list[Any]) -> str:
    """The requests as text, minus the turn-start time (it differs per run)."""
    return re.sub(
        r"\d{2}:\d{2}:\d{2} UTC",
        "HH:MM:SS UTC",
        json.dumps(requests, sort_keys=True, default=str),
    )


async def _run_one_turn(llm: Any, agent_tool_choice: str | None, *, forced: bool):
    pattern = ReActPattern(max_iterations=2, agent_tool_choice=agent_tool_choice)
    pattern.force_final_answer_next = forced
    context = ExecutionContext(execution_id="agent-tool-choice")
    context.add_user_message("Reply.")
    result = await pattern.run(context=context, tools=[], llm=llm)
    assert result["success"] is True, result


@pytest.mark.asyncio
@pytest.mark.parametrize("forced", [False, True], ids=["ordinary", "forced_answer"])
async def test_auto_sends_auto_and_allows_plain_text_only_on_an_ordinary_turn(
    forced, mocker, monkeypatch
) -> None:
    llm, requests = _llm("openai", mocker)
    allowed: list[bool] = []
    original = ReActPattern._messages_for_llm

    def spy(self, *args, allow_plain_text_final_answer=False, **kwargs):
        allowed.append(allow_plain_text_final_answer)
        return original(
            self,
            *args,
            allow_plain_text_final_answer=allow_plain_text_final_answer,
            **kwargs,
        )

    monkeypatch.setattr(ReActPattern, "_messages_for_llm", spy)

    await _run_one_turn(llm, "auto", forced=forced)

    assert [r["tool_choice"] for r in requests()] == ["auto"]
    assert allowed[-1] is (not forced)
    assert (_PLAIN_TEXT_RULE in str(requests()[0]["messages"][0]["content"])) is (
        not forced
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["scripted", "openai"])
async def test_unset_agent_setting_sends_the_request_it_always_did(
    kind, mocker
) -> None:
    """With no agent setting the request is, field for field, the one an
    explicit ``required`` makes: a forced tool call, no plain-text answer."""
    llm, requests = _llm(kind, mocker)
    await _run_one_turn(llm, None, forced=False)
    unset = requests()
    llm, requests = _llm(kind, mocker)
    await _run_one_turn(llm, "required", forced=False)

    assert [r["tool_choice"] for r in unset] == ["required"]
    assert _without_clock(unset) == _without_clock(requests())
    assert _PLAIN_TEXT_RULE not in str(unset[0]["messages"][0]["content"])


async def _spy(monkeypatch, hook: str) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []
    original = getattr(PatternRuntime, hook)

    async def spy(self, *, metadata=None, **kwargs):
        seen.append(dict(metadata or {}))
        return await original(self, metadata=metadata, **kwargs)

    monkeypatch.setattr(PatternRuntime, hook, spy)
    return seen


@pytest.mark.asyncio
async def test_trace_metadata_carries_the_setting_and_the_effective_choice(
    monkeypatch,
) -> None:
    llm = _ScriptedLLM([_FINAL_CALL], supports_forced_tool_choice=True)
    seen = await _spy(monkeypatch, "on_llm_start")

    await _run_one_turn(llm, "auto", forced=False)

    assert seen[0]["agent_tool_choice"] == "auto"
    assert seen[0]["effective_tool_choice"] == "auto"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scripts", "channel"),
    [
        ([_FINAL_CALL], "final_answer_tool"),
        ([{"content": "All done, plainly.", "done": True}], "plain_text"),
        ([_EMPTY_FINAL_CALL, _FINAL_CALL], "final_answer_tool"),
    ],
    ids=["tool", "plain", "after_protocol_retry"],
)
async def test_llm_call_end_trace_records_how_the_answer_arrived(
    scripts, channel, monkeypatch
) -> None:
    llm = _ScriptedLLM(scripts, supports_forced_tool_choice=True)
    ended = await _spy(monkeypatch, "on_llm_end")

    await _run_one_turn(llm, "auto", forced=False)

    assert ended[-1]["answer_channel"] == channel


def _batch(*calls: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "tool_calls": [
            {"id": f"c{i}", "name": name, "args": args}
            for i, (name, args) in enumerate(calls)
        ]
    }


_ASK = ("ask_user_question", {"message": "Which one?"})
_FINAL_ARGS = ("final_answer", json.loads(_FINAL))


def _send(expect_response: bool) -> tuple[str, dict[str, Any]]:
    return ("send_message", {"message": "Note.", "expect_response": expect_response})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("batch", "interaction", "channel"),
    [
        (_batch(_ASK, _FINAL_ARGS), True, None),
        (_batch(_send(True), _FINAL_ARGS), True, None),
        (_batch(_send(False), _FINAL_ARGS), True, "final_answer_tool"),
        (_batch(_send(False), _FINAL_ARGS), False, None),
        (_batch(_FINAL_ARGS, _send(False)), False, None),
    ],
    ids=[
        "ask_pauses",
        "send_expecting_reply_pauses",
        "send_without_reply_continues",
        "interaction_disabled_send_first",
        "interaction_disabled_send_last",
    ],
)
async def test_answer_channel_skips_a_final_answer_the_run_cancels(
    batch, interaction, channel, monkeypatch
) -> None:
    """A ``final_answer`` behind a control call that waits for the user, or in
    a batch with a disabled user-interaction tool, is cancelled, so that
    response's LLM END trace must not report an answer."""
    llm = _ScriptedLLM([batch, _FINAL_CALL], supports_forced_tool_choice=True)
    ended = await _spy(monkeypatch, "on_llm_end")
    pattern = ReActPattern(
        max_iterations=3,
        agent_tool_choice="auto",
        user_interaction_enabled=interaction,
    )
    context = ExecutionContext(execution_id="agent-tool-choice")
    context.add_user_message("Reply.")

    await pattern.run(context=context, tools=[], llm=llm)

    assert ended[0].get("answer_channel") == channel
