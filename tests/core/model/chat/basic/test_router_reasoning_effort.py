"""Auto keeps or drops an ``agent_reasoning_effort`` per downstream model."""

from __future__ import annotations

from typing import Any, AsyncIterator

import httpx
import openai
import pytest

from xagent.core.model.chat.basic import router as router_module
from xagent.core.model.chat.basic.base import BaseLLM
from xagent.core.model.chat.basic.router import RouterLLM
from xagent.core.model.chat.types import ChunkType, StreamChunk

PRIMARY = "deepseek/deepseek-v4-flash"
FALLBACK = "bedrock/claude-haiku"
MESSAGES = [{"role": "user", "content": "hello"}]


class _Model(BaseLLM):
    """A model that rejects an ``agent_reasoning_effort`` it does not support."""

    def __init__(self, name: str, *, supports: bool, fail: bool = False) -> None:
        self._name = name
        self._supports = supports
        self.fail = fail
        self.requests: list[dict[str, Any]] = []

    @property
    def abilities(self) -> list[str]:
        return ["chat", "tool_calling"]

    @property
    def model_name(self) -> str:
        return self._name

    @property
    def supports_thinking_mode(self) -> bool:
        return False

    @property
    def supports_reasoning_effort(self) -> bool:
        return self._supports

    def _record(self, kwargs: dict[str, Any]) -> None:
        self.requests.append(dict(kwargs))
        if "agent_reasoning_effort" in kwargs and not self._supports:
            raise ValueError("Unsupported request parameters: agent_reasoning_effort")
        if self.fail:
            raise openai.APIConnectionError(
                request=httpx.Request("POST", "https://x.invalid")
            )

    async def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        del messages
        self._record(kwargs)
        return self._name

    async def vision_chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        return await self.chat(messages, **kwargs)

    async def stream_chat(
        self, messages: list[dict[str, Any]], **kwargs: Any
    ) -> AsyncIterator[StreamChunk]:
        del messages
        self._record(kwargs)
        yield StreamChunk(type=ChunkType.TOKEN, content=self._name, delta=self._name)


@pytest.fixture(autouse=True)
def _fresh_cooldowns():
    router_module._CANDIDATE_COOLDOWNS.clear()
    yield
    router_module._CANDIDATE_COOLDOWNS.clear()


async def _prepared(monkeypatch, models: dict[str, _Model]):
    router = RouterLLM(
        downstream_resolver=lambda profile, **_kw: models[profile],
        mode="routing",
        candidate_models=list(models),
        fallback_model=FALLBACK,
        use_environment_fallback=False,
    )

    async def select_model(prompt: str, **_kwargs: Any) -> str:
        return PRIMARY

    monkeypatch.setattr(router, "_select_model", select_model)
    monkeypatch.setattr(router, "_profile_context_window", lambda _model: None)
    return await router.prepare_for_call(MESSAGES)


async def _drain(stream: AsyncIterator[StreamChunk]) -> None:
    async for _chunk in stream:
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False], ids=["stream", "chat"])
@pytest.mark.parametrize(
    ("first_supports", "second_supports"),
    [(True, False), (False, True)],
    ids=["supporting_then_not", "not_then_supporting"],
)
async def test_failover_re_decides_the_effort_for_each_downstream(
    monkeypatch, streaming, first_supports, second_supports
) -> None:
    first = _Model("first", supports=first_supports, fail=True)
    second = _Model("second", supports=second_supports)
    prepared = await _prepared(monkeypatch, {PRIMARY: first, FALLBACK: second})
    kwargs = {
        "agent_reasoning_effort": "high",
        "reasoning_effort": "max",
        "tools": None,
    }

    if streaming:
        await _drain(prepared.stream_chat(MESSAGES, **kwargs))
    else:
        await prepared.chat(MESSAGES, **kwargs)

    assert ("agent_reasoning_effort" in first.requests[0]) is first_supports
    assert ("agent_reasoning_effort" in second.requests[0]) is second_supports
    # A caller's own provider value reaches every downstream.
    assert first.requests[0]["reasoning_effort"] == "max"
    assert second.requests[0]["reasoning_effort"] == "max"
    assert prepared.reasoning_effort_forwarded is second_supports
    # The caller's own kwargs are never changed.
    assert kwargs == {
        "agent_reasoning_effort": "high",
        "reasoning_effort": "max",
        "tools": None,
    }


@pytest.mark.asyncio
async def test_forwarded_is_unset_until_a_call_and_false_without_an_effort(
    monkeypatch,
) -> None:
    model = _Model("only", supports=True)
    prepared = await _prepared(monkeypatch, {PRIMARY: model, FALLBACK: model})
    assert prepared.reasoning_effort_forwarded is None
    assert prepared.supports_reasoning_effort is True

    await prepared.chat(MESSAGES)

    assert "agent_reasoning_effort" not in model.requests[0]
    assert prepared.reasoning_effort_forwarded is False
