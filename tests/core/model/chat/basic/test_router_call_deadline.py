"""Tests for the wall-clock deadline on a configured Auto call (#4246).

A call that can still move to a fallback gives its model
``XAGENT_AUTO_PRIMARY_DEADLINE_SECONDS`` and then moves; the whole call,
failover included, ends by ``XAGENT_AUTO_CALL_DEADLINE_SECONDS``.

Timings are real but the margins are wide: a model that would hold the call
sleeps for seconds, and each test only checks that the call did not wait for
it.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, AsyncIterator

import pytest

from xagent.core.agent.interruption import InterruptionReason, classify_run_failure
from xagent.core.model.chat.basic import router as router_module
from xagent.core.model.chat.basic.adapter import attach_chat_retry_wrapper
from xagent.core.model.chat.basic.auto_deadline import AutoCallDeadline
from xagent.core.model.chat.basic.base import BaseLLM
from xagent.core.model.chat.basic.call_boundary import (
    TIMEOUT,
    classify_provider_failure,
)
from xagent.core.model.chat.basic.router import RouterLLM
from xagent.core.model.chat.types import ChunkType, StreamChunk

PRIMARY = "deepseek/deepseek-v4-flash"
FALLBACK = "anthropic/claude-haiku-5.5"
THIRD = "z-ai/glm-5.3"
MESSAGES = [{"role": "user", "content": "who is on break tonight?"}]

# Long enough that a call which waited for it is unmistakable.
HANG = 10.0
# Well under HANG, well over any scheduling jitter.
PROMPT = 2.0


class _SlowLLM(BaseLLM):
    """A model that takes ``delay`` before answering (or its first chunk)."""

    def __init__(
        self,
        model_id: str,
        *,
        delay: float = 0.0,
        chunk_gap: float = 0.0,
        context_window: int | None = None,
    ) -> None:
        self._model_id = model_id
        self.delay = delay
        self.chunk_gap = chunk_gap
        self.context_window = context_window
        self.calls = 0
        self.cancelled = False
        self.started = asyncio.Event()

    @property
    def abilities(self) -> list[str]:
        return ["chat", "tool_calling"]

    @property
    def model_name(self) -> str:
        return self._model_id

    @property
    def supports_thinking_mode(self) -> bool:
        return False

    async def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        del messages, kwargs
        self.calls += 1
        self.started.set()
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return self._model_id

    async def vision_chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        return await self.chat(messages, **kwargs)

    async def stream_chat(
        self, messages: list[dict[str, Any]], **kwargs: Any
    ) -> AsyncIterator[StreamChunk]:
        del messages, kwargs
        self.calls += 1
        self.started.set()
        try:
            await asyncio.sleep(self.delay)
            yield StreamChunk(
                type=ChunkType.TOKEN, content=self._model_id, delta=self._model_id
            )
            await asyncio.sleep(self.chunk_gap)
            yield StreamChunk(
                type=ChunkType.END, content=self._model_id, finish_reason="stop"
            )
        except asyncio.CancelledError:
            self.cancelled = True
            raise


@pytest.fixture(autouse=True)
def _fresh_cooldowns():
    router_module._CANDIDATE_COOLDOWNS.clear()
    yield
    router_module._CANDIDATE_COOLDOWNS.clear()


@pytest.fixture(autouse=True)
def _deadlines(monkeypatch: pytest.MonkeyPatch) -> None:
    """A short limit for a model that can move, a longer one for the call."""
    monkeypatch.setenv("XAGENT_AUTO_PRIMARY_DEADLINE_SECONDS", "0.05")
    monkeypatch.setenv("XAGENT_AUTO_CALL_DEADLINE_SECONDS", str(PROMPT))


def _router(
    monkeypatch: pytest.MonkeyPatch,
    models: dict[str, BaseLLM],
    *,
    fallback: str | None = FALLBACK,
    configured: bool = True,
    mode: str = "routing",
) -> RouterLLM:
    def resolve(profile: str, *, limit_attempts: bool = False) -> BaseLLM:
        del limit_attempts
        return models[profile]

    router = RouterLLM(
        downstream_resolver=resolve,
        mode=mode,
        candidate_models=list(models) if configured else None,
        fallback_model=None if mode == "sequential_failover" else fallback,
        use_environment_fallback=False,
    )

    async def select_model(prompt: str, **_kwargs: Any) -> str:
        del prompt
        return PRIMARY

    monkeypatch.setattr(router, "_select_model", select_model)
    monkeypatch.setattr(router, "_profile_context_window", lambda _model: None)
    return router


async def _timed(call: Any) -> tuple[Any, float]:
    started = time.monotonic()
    result = await call
    return result, time.monotonic() - started


async def _stream_text(router: RouterLLM) -> list[str]:
    return [
        chunk.content
        async for chunk in router.stream_chat(MESSAGES)
        if chunk.type == ChunkType.TOKEN
    ]


@pytest.mark.asyncio
async def test_a_slow_model_that_can_move_is_cut_and_the_fallback_answers(
    monkeypatch,
):
    primary = _SlowLLM("primary", delay=HANG)
    fallback = _SlowLLM("fallback")
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: fallback})

    answer, elapsed = await _timed(router.chat(MESSAGES))

    assert answer == "fallback"
    assert elapsed < PROMPT
    # The attempt in flight is cancelled, not left running behind the answer.
    assert primary.cancelled


@pytest.mark.asyncio
async def test_the_deadline_is_not_spent_on_a_retry_of_the_slow_model(monkeypatch):
    slow = _SlowLLM("primary", delay=HANG)
    primary = attach_chat_retry_wrapper(slow, 10, failover_max_attempts=2)
    fallback = _SlowLLM("fallback")
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: fallback})

    answer, elapsed = await _timed(router.chat(MESSAGES))

    assert answer == "fallback"
    assert elapsed < PROMPT
    assert slow.calls == 1


@pytest.mark.asyncio
async def test_the_fallback_gets_what_is_left_of_the_call_not_the_primary_limit(
    monkeypatch,
):
    primary = _SlowLLM("primary", delay=HANG)
    # Four times the primary limit, far inside what is left of the call.
    fallback = _SlowLLM("fallback", delay=0.2)
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: fallback})

    assert await router.chat(MESSAGES) == "fallback"


@pytest.mark.asyncio
async def test_the_call_ends_by_its_deadline_when_the_fallback_is_slow_too(
    monkeypatch,
):
    monkeypatch.setenv("XAGENT_AUTO_CALL_DEADLINE_SECONDS", "0.3")
    primary = _SlowLLM("primary", delay=HANG)
    fallback = _SlowLLM("fallback", delay=HANG)
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: fallback})

    started = time.monotonic()
    with pytest.raises(TimeoutError) as raised:
        await router.chat(MESSAGES)

    assert time.monotonic() - started < PROMPT
    assert fallback.cancelled
    # A provider timeout to the failover and cooldown logic, and a failure
    # the task can be resumed from, as a provider's own timeout is.
    assert classify_provider_failure(raised.value) == TIMEOUT
    assert classify_run_failure(raised.value) == InterruptionReason.LLM_UNAVAILABLE


@pytest.mark.asyncio
async def test_a_call_whose_time_is_up_does_not_move_again(monkeypatch):
    monkeypatch.setenv("XAGENT_AUTO_PRIMARY_DEADLINE_SECONDS", "0.15")
    monkeypatch.setenv("XAGENT_AUTO_CALL_DEADLINE_SECONDS", "0.3")
    first = _SlowLLM("first", delay=HANG)
    second = _SlowLLM("second", delay=HANG)
    third = _SlowLLM("third")
    router = _router(
        monkeypatch,
        {PRIMARY: first, FALLBACK: second, THIRD: third},
        mode="sequential_failover",
    )

    started = time.monotonic()
    with pytest.raises(TimeoutError):
        await router.chat(MESSAGES)

    assert time.monotonic() - started < PROMPT
    # The second model used the rest of the call; the third would get none.
    assert third.calls == 0


@pytest.mark.asyncio
async def test_the_clock_starts_again_for_each_call_on_a_prepared_model(
    monkeypatch,
):
    monkeypatch.setenv("XAGENT_AUTO_PRIMARY_DEADLINE_SECONDS", "0.8")
    monkeypatch.setenv("XAGENT_AUTO_CALL_DEADLINE_SECONDS", "1.0")
    # Under the primary limit each time, but two calls together pass the
    # call deadline: a clock shared between them would move the second.
    primary = _SlowLLM("primary", delay=0.6)
    fallback = _SlowLLM("fallback")
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: fallback})
    prepared = await router.prepare_for_call(MESSAGES)

    assert await prepared.chat(MESSAGES) == "primary"
    assert await prepared.chat(MESSAGES) == "primary"
    assert fallback.calls == 0


@pytest.mark.asyncio
async def test_a_model_cut_by_the_deadline_cools_down_like_a_provider_timeout(
    monkeypatch,
):
    primary = _SlowLLM("primary", delay=HANG)
    fallback = _SlowLLM("fallback")
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: fallback})

    await router.chat(MESSAGES)
    assert await router.chat(MESSAGES) == "fallback"

    assert primary.calls == 1


@pytest.mark.asyncio
async def test_a_call_with_no_fallback_keeps_running(monkeypatch):
    monkeypatch.setenv("XAGENT_AUTO_CALL_DEADLINE_SECONDS", "0.05")
    primary = _SlowLLM("primary", delay=0.3)
    router = _router(monkeypatch, {PRIMARY: primary}, fallback=None)

    assert await router.chat(MESSAGES) == "primary"


@pytest.mark.asyncio
async def test_a_call_keeps_running_when_its_fallback_window_is_smaller(monkeypatch):
    # The fallback never takes a call sized for a larger window, so cutting
    # the model would only fail the call.
    primary = _SlowLLM("primary", delay=0.3, context_window=200_000)
    fallback = _SlowLLM("fallback", context_window=100_000)
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: fallback})

    assert await router.chat(MESSAGES) == "primary"
    assert fallback.calls == 0


@pytest.mark.asyncio
async def test_legacy_auto_with_an_environment_fallback_keeps_running(monkeypatch):
    primary = _SlowLLM("primary", delay=0.3)
    fallback = _SlowLLM("fallback")
    router = _router(
        monkeypatch, {PRIMARY: primary, FALLBACK: fallback}, configured=False
    )

    assert await router.chat(MESSAGES) == "primary"
    assert fallback.calls == 0


@pytest.mark.asyncio
async def test_a_zero_call_deadline_turns_the_deadline_off(monkeypatch):
    monkeypatch.setenv("XAGENT_AUTO_CALL_DEADLINE_SECONDS", "0")
    primary = _SlowLLM("primary", delay=0.3)
    fallback = _SlowLLM("fallback")
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: fallback})

    assert await router.chat(MESSAGES) == "primary"
    assert fallback.calls == 0


@pytest.mark.asyncio
async def test_sequential_failover_moves_a_slow_candidate_on(monkeypatch):
    primary = _SlowLLM("primary", delay=HANG)
    fallback = _SlowLLM("fallback")
    router = _router(
        monkeypatch,
        {PRIMARY: primary, FALLBACK: fallback},
        mode="sequential_failover",
    )

    answer, elapsed = await _timed(router.chat(MESSAGES))

    assert answer == "fallback"
    assert elapsed < PROMPT


@pytest.mark.asyncio
async def test_a_sequential_call_keeps_running_when_every_later_window_is_smaller(
    monkeypatch,
):
    first = _SlowLLM("first", delay=0.3, context_window=200_000)
    second = _SlowLLM("second", context_window=100_000)
    router = _router(
        monkeypatch,
        {PRIMARY: first, FALLBACK: second},
        mode="sequential_failover",
    )

    assert await router.chat(MESSAGES) == "first"
    assert second.calls == 0


@pytest.mark.asyncio
async def test_a_sequential_call_moves_past_a_small_candidate_to_one_that_fits(
    monkeypatch,
):
    first = _SlowLLM("first", delay=HANG, context_window=200_000)
    second = _SlowLLM("second", context_window=100_000)
    third = _SlowLLM("third", context_window=200_000)
    router = _router(
        monkeypatch,
        {PRIMARY: first, FALLBACK: second, THIRD: third},
        mode="sequential_failover",
    )

    answer, elapsed = await _timed(router.chat(MESSAGES))

    assert answer == "third"
    assert elapsed < PROMPT
    assert second.calls == 0


@pytest.mark.asyncio
async def test_a_moved_sequential_call_keeps_running_when_the_rest_are_smaller(
    monkeypatch,
):
    # After the first move the call is sized for the second model's window;
    # the third cannot take it, so the second is not cut.
    first = _SlowLLM("first", delay=HANG, context_window=100_000)
    second = _SlowLLM("second", delay=0.3, context_window=200_000)
    third = _SlowLLM("third", context_window=100_000)
    router = _router(
        monkeypatch,
        {PRIMARY: first, FALLBACK: second, THIRD: third},
        mode="sequential_failover",
    )

    assert await router.chat(MESSAGES) == "second"
    assert third.calls == 0


@pytest.mark.asyncio
async def test_a_prepared_model_left_with_nowhere_to_move_keeps_running(
    monkeypatch,
):
    # A caller may reuse one prepared model for several calls. Once a call has
    # used up its fallbacks, the next one has nowhere to move, so its model is
    # not cut.
    class _FailsFirst(_SlowLLM):
        async def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
            if self.calls == 0:
                self.calls += 1
                raise ConnectionError("connection reset")
            return await super().chat(messages, **kwargs)

    primary = _FailsFirst("primary", delay=0.3)
    fallback = _SlowLLM("fallback")
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: fallback})
    fallback_builds = [0]

    def resolve(profile: str, *, limit_attempts: bool = False) -> BaseLLM:
        del limit_attempts
        if profile == FALLBACK:
            fallback_builds[0] += 1
            # Builds for the router's check, then not when the call needs it.
            if fallback_builds[0] > 1:
                raise RuntimeError("fallback endpoint is misconfigured")
            return fallback
        return primary

    router._downstream_resolver = resolve
    prepared = await router.prepare_for_call(MESSAGES)

    with pytest.raises(ConnectionError):
        await prepared.chat(MESSAGES)
    assert await prepared.chat(MESSAGES) == "primary"


@pytest.mark.asyncio
async def test_cancelling_the_call_is_not_turned_into_a_failover(monkeypatch):
    monkeypatch.setenv("XAGENT_AUTO_PRIMARY_DEADLINE_SECONDS", str(PROMPT))
    primary = _SlowLLM("primary", delay=HANG)
    fallback = _SlowLLM("fallback")
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: fallback})

    call = asyncio.create_task(router.chat(MESSAGES))
    await asyncio.wait_for(primary.started.wait(), PROMPT)
    call.cancel()

    with pytest.raises(asyncio.CancelledError):
        await call
    assert fallback.calls == 0


@pytest.mark.asyncio
async def test_a_stream_with_no_first_chunk_moves_to_the_fallback(monkeypatch):
    primary = _SlowLLM("primary", delay=HANG)
    fallback = _SlowLLM("fallback")
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: fallback})

    text, elapsed = await _timed(_stream_text(router))

    assert text == ["fallback"]
    assert elapsed < PROMPT
    assert primary.cancelled


@pytest.mark.asyncio
async def test_a_stream_is_not_cut_after_its_first_chunk(monkeypatch):
    # The gap after the first chunk is six times the primary limit.
    primary = _SlowLLM("primary", chunk_gap=0.3)
    fallback = _SlowLLM("fallback")
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: fallback})

    chunks = [chunk async for chunk in router.stream_chat(MESSAGES)]

    assert [chunk.type for chunk in chunks] == [ChunkType.TOKEN, ChunkType.END]
    assert fallback.calls == 0


@pytest.mark.asyncio
async def test_a_timeout_the_model_raises_itself_is_not_relabelled():
    deadline = AutoCallDeadline(total_seconds=PROMPT, primary_seconds=PROMPT)

    with pytest.raises(TimeoutError) as raised:
        async with deadline.bound(PRIMARY, failover_available=True):
            raise TimeoutError("read timed out")

    assert type(raised.value) is TimeoutError
