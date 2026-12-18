"""How an ``agent_reasoning_effort`` becomes a provider request."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from xagent.core.model.chat.basic.deepseek import DeepSeekLLM
from xagent.core.model.chat.basic.openai import OpenAICompatibleLLM, OpenAILLM
from xagent.core.model.chat.basic.openrouter import OpenRouterLLM

MESSAGES = [{"role": "user", "content": "Hello"}]


def _response() -> Any:
    message = SimpleNamespace(content="ok", tool_calls=None, reasoning_content=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=None,
        model_dump=lambda: {"id": "r"},
    )


def _stream_chunk(**delta: Any) -> Any:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(content="ok", tool_calls=None, **delta),
                finish_reason="stop",
            )
        ],
        usage=None,
    )


async def _request(llm: Any, mocker, entry: str = "chat", **kwargs: Any) -> dict:
    """The keyword arguments the SDK's ``create`` received for one call."""

    async def stream() -> Any:
        yield _stream_chunk()

    client = mocker.AsyncMock()
    client.chat.completions.create.side_effect = (
        (lambda **_kw: stream()) if entry == "stream_chat" else None
    )
    if entry != "stream_chat":
        client.chat.completions.create.return_value = _response()
    mocker.patch("xagent.core.model.chat.basic.openai.AsyncOpenAI", return_value=client)
    if entry == "stream_chat":
        async for _chunk in llm.stream_chat(MESSAGES, **kwargs):
            pass
    else:
        await getattr(llm, entry)(MESSAGES, **kwargs)
    return dict(client.chat.completions.create.call_args.kwargs)


def _openai(name: str, abilities: list[str] | None = None) -> OpenAILLM:
    return OpenAILLM(
        model_name=name,
        base_url="http://localhost:1/v1",
        api_key="k",
        abilities=abilities or ["chat", "tool_calling", "vision"],
    )


def _switches(request: dict) -> dict:
    return request.get("extra_body", {}).get("chat_template_kwargs", {})


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["chat", "stream_chat", "vision_chat"])
async def test_every_entry_point_translates_before_building_the_request(
    entry, mocker
) -> None:
    request = await _request(
        _openai("deepseek-v4-flash"), mocker, entry, agent_reasoning_effort="low"
    )

    assert request["reasoning_effort"] == "low"
    assert "agent_reasoning_effort" not in request
    assert _switches(request) == {"thinking": True, "enable_thinking": True}


@pytest.mark.asyncio
async def test_deepseek_name_off_sets_both_thinking_switches_off(mocker) -> None:
    request = await _request(
        _openai("deepseek-v4-flash"), mocker, agent_reasoning_effort="off"
    )

    assert "reasoning_effort" not in request
    assert "agent_reasoning_effort" not in request
    assert _switches(request) == {"thinking": False, "enable_thinking": False}


@pytest.mark.asyncio
@pytest.mark.parametrize(("effort", "sent"), [("off", "low"), ("high", "high")])
async def test_glm53_name_sends_the_effort_and_keeps_its_floor_for_off(
    effort, sent, mocker
) -> None:
    request = await _request(_openai("glm-5.3"), mocker, agent_reasoning_effort=effort)

    assert request["reasoning_effort"] == sent


@pytest.mark.asyncio
async def test_a_thinking_setting_from_the_caller_wins_over_the_effort(mocker) -> None:
    request = await _request(
        _openai("deepseek-v4-flash"),
        mocker,
        agent_reasoning_effort="off",
        thinking={"type": "enabled"},
    )

    assert "reasoning_effort" not in request
    assert _switches(request) == {"thinking": True, "enable_thinking": True}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "llm",
    [
        OpenRouterLLM(model_name="deepseek/deepseek-v4-flash", api_key="k"),
        _openai("gpt-4o-mini"),
        OpenAICompatibleLLM(
            model_name="deepseek-v4-flash",
            base_url="http://localhost:1/v1",
            api_key="k",
        ),
    ],
    ids=["openrouter", "other_name", "compatible_base"],
)
async def test_a_model_that_does_not_support_it_drops_the_effort(llm, mocker) -> None:
    assert llm.supports_reasoning_effort is False

    request = await _request(llm, mocker, agent_reasoning_effort="high")

    assert "reasoning_effort" not in request
    assert "agent_reasoning_effort" not in request
    assert "reasoning_effort" not in request.get("extra_body", {})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "effort"),
    [("deepseek-v4-flash", "low"), ("glm-5.3", "high"), ("gpt-4o-mini", "max")],
)
async def test_a_provider_value_the_caller_chose_is_never_touched(
    name, effort, mocker
) -> None:
    request = await _request(_openai(name), mocker, reasoning_effort=effort)

    assert request.get("reasoning_effort") == effort


@pytest.mark.asyncio
async def test_the_agent_value_decides_the_provider_effort_when_both_are_given(
    mocker,
) -> None:
    request = await _request(
        _openai("deepseek-v4-flash"),
        mocker,
        agent_reasoning_effort="low",
        reasoning_effort="max",
    )

    assert request["reasoning_effort"] == "low"
    assert "agent_reasoning_effort" not in request


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["max", None])
async def test_an_agent_value_outside_the_known_set_is_dropped(bad, mocker) -> None:
    request = await _request(
        _openai("deepseek-v4-flash"), mocker, agent_reasoning_effort=bad
    )

    assert "reasoning_effort" not in request
    assert "agent_reasoning_effort" not in request


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["chat", "stream_chat"])
async def test_deepseek_llm_high_enables_thinking(entry, mocker) -> None:
    llm = DeepSeekLLM(api_key="k")
    assert llm.supports_reasoning_effort is True

    request = await _request(llm, mocker, entry, agent_reasoning_effort="high")

    assert request["reasoning_effort"] == "high"
    assert "agent_reasoning_effort" not in request
    assert request["extra_body"]["thinking"] == {"type": "enabled"}


@pytest.mark.asyncio
async def test_deepseek_llm_off_disables_thinking_and_ignores_the_environment(
    mocker, monkeypatch
) -> None:
    monkeypatch.setenv("DEEPSEEK_REASONING_EFFORT", "high")

    request = await _request(
        DeepSeekLLM(api_key="k"), mocker, agent_reasoning_effort="off"
    )

    assert "reasoning_effort" not in request
    assert request["extra_body"]["thinking"] == {"type": "disabled"}


@pytest.mark.asyncio
async def test_deepseek_llm_environment_default_still_applies_without_an_agent_effort(
    mocker, monkeypatch
) -> None:
    monkeypatch.setenv("DEEPSEEK_REASONING_EFFORT", "high")

    request = await _request(DeepSeekLLM(api_key="k"), mocker)

    assert request["reasoning_effort"] == "high"
    assert request["extra_body"]["thinking"] == {"type": "disabled"}
