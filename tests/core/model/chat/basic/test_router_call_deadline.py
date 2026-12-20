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
from xagent.core.model.chat.basic.auto_deadline import (
    AutoCallDeadline,
    AutoCallDeadlineExceeded,
)
from xagent.core.model.chat.basic.base import BaseLLM
from xagent.core.model.chat.basic.call_boundary import (
    TIMEOUT,
    classify_provider_failure,
)
from xagent.core.model.chat.basic.router import RouterLLM
from xagent.core.model.chat.error import retry_on
from xagent.core.model.chat.exceptions import LLMRetryableError
from xagent.core.model.chat.types import ChunkType, StreamChunk
from xagent.core.retry.discard_stream import (
    DiscardStreamHook,
    use_discard_stream_hook,
)
from xagent.core.retry.strategy import FixedDelay
from xagent.core.retry.wrapper import create_retry_wrapper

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
async def test_a_call_whose_time_is_up_does_not_move_again(monkeypatch, caplog):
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
    # It is not moved to either, so it is not reported as failed: a move into
    # it would be refused on entry and logged as its failure.
    assert third.calls == 0
    assert not any(
        record.getMessage().startswith(f"Auto candidate {THIRD} failed")
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_the_clock_starts_again_for_each_call_on_a_prepared_model(
    monkeypatch,
):
    monkeypatch.setenv("XAGENT_AUTO_PRIMARY_DEADLINE_SECONDS", "0.8")
    monkeypatch.setenv("XAGENT_AUTO_CALL_DEADLINE_SECONDS", "1.0")
    # Well under the primary limit each time, but four calls together pass
    # the call deadline: a clock shared between them would move the last.
    primary = _SlowLLM("primary", delay=0.3)
    fallback = _SlowLLM("fallback")
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: fallback})
    prepared = await router.prepare_for_call(MESSAGES)

    for _ in range(4):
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


class _RateLimited(Exception):
    status_code = 429


class _BacksOffAfterRateLimit(_SlowLLM):
    """A 429, then a backoff the deadline cuts, as the retry wrapper sleeps one.

    The wrapper sleeps inside its ``except``, so the cancellation carries the
    429 as its context.
    """

    async def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        del messages, kwargs
        self.calls += 1
        try:
            raise _RateLimited("rate limited")
        except _RateLimited:
            await asyncio.sleep(HANG)
        return self._model_id


@pytest.mark.asyncio
async def test_a_cut_during_a_rate_limit_backoff_cools_down_as_a_timeout(
    monkeypatch, caplog
):
    primary = _BacksOffAfterRateLimit("primary")
    fallback = _SlowLLM("fallback")
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: fallback})

    assert await router.chat(MESSAGES) == "fallback"
    # A rate limit would not cool the primary down; the cut does.
    assert await router.chat(MESSAGES) == "fallback"
    assert primary.calls == 1
    assert any(
        record.getMessage().startswith(f"Auto candidate {PRIMARY} failed")
        and "code=timeout" in record.getMessage()
        for record in caplog.records
    )


class _FailsWithItsOwnContext(_SlowLLM):
    """A request failure raised while handling another error, as SDKs raise them."""

    def _fail(self) -> None:
        self.calls += 1
        try:
            raise KeyError("the provider's own cause")
        except KeyError:
            raise ValueError("bad request")  # noqa: B904 - the context is the point

    async def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        del messages, kwargs
        self._fail()
        return self._model_id

    async def stream_chat(
        self, messages: list[dict[str, Any]], **kwargs: Any
    ) -> AsyncIterator[StreamChunk]:
        del messages, kwargs
        self._fail()
        yield  # pragma: no cover - makes this an async generator


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
async def test_a_failure_that_does_not_move_keeps_its_own_context(
    monkeypatch, streamed
):
    # A caller can call the model while it handles an error of its own (the
    # runtime's compaction fallback does). The failure must reach it with the
    # context it was raised with: the failure classifiers read that context.
    primary = _FailsWithItsOwnContext("primary")
    fallback = _SlowLLM("fallback")
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: fallback})

    try:
        raise RuntimeError("the caller's own error")
    except RuntimeError:
        with pytest.raises(ValueError) as raised:
            if streamed:
                async for _chunk in router.stream_chat(MESSAGES):
                    pass
            else:
                await router.chat(MESSAGES)

    assert isinstance(raised.value.__context__, KeyError)
    assert fallback.calls == 0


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


class _FailsFast(_SlowLLM):
    """A model whose every call fails at once with a failover failure."""

    async def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        del messages, kwargs
        self.calls += 1
        raise ConnectionError("connection reset")

    async def stream_chat(
        self, messages: list[dict[str, Any]], **kwargs: Any
    ) -> AsyncIterator[StreamChunk]:
        del messages, kwargs
        self.calls += 1
        raise ConnectionError("connection reset")
        yield  # pragma: no cover - makes this an async generator


def _stall_next_window_lookup(
    monkeypatch: pytest.MonkeyPatch, router: RouterLLM
) -> dict[str, bool]:
    """Make the next catalog window lookup block its worker thread.

    Armed by the caller once the call is prepared, so only a lookup made
    during the call stalls. The lookup runs in the default executor, as the
    real one does; only the first one after arming stalls.
    """
    armed = {"on": False}

    def lookup(_profile: str) -> int | None:
        if armed["on"]:
            armed["on"] = False
            time.sleep(1.5)
        return None

    monkeypatch.setattr(router, "_profile_context_window", lookup)
    return armed


@pytest.mark.asyncio
async def test_a_slow_move_to_the_fallback_ends_by_the_call_deadline(monkeypatch):
    monkeypatch.setenv("XAGENT_AUTO_CALL_DEADLINE_SECONDS", "0.3")
    primary = _FailsFast("primary")
    fallback = _SlowLLM("fallback")
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: fallback})
    armed = _stall_next_window_lookup(monkeypatch, router)
    prepared = await router.prepare_for_call(MESSAGES)
    armed["on"] = True

    started = time.monotonic()
    with pytest.raises(AutoCallDeadlineExceeded) as raised:
        await prepared.chat(MESSAGES)

    assert time.monotonic() - started < 1.0
    # The call was out of time before the fallback could start.
    assert fallback.calls == 0
    assert classify_run_failure(raised.value) == InterruptionReason.LLM_UNAVAILABLE


@pytest.mark.asyncio
async def test_a_slow_move_in_a_stream_ends_by_the_call_deadline(monkeypatch):
    monkeypatch.setenv("XAGENT_AUTO_CALL_DEADLINE_SECONDS", "0.3")
    primary = _FailsFast("primary")
    fallback = _SlowLLM("fallback")
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: fallback})
    armed = _stall_next_window_lookup(monkeypatch, router)
    prepared = await router.prepare_for_call(MESSAGES)
    armed["on"] = True

    started = time.monotonic()
    with pytest.raises(AutoCallDeadlineExceeded):
        async for _chunk in prepared.stream_chat(MESSAGES):
            pass

    assert time.monotonic() - started < 1.0
    assert fallback.calls == 0


@pytest.mark.asyncio
async def test_a_move_cut_short_leaves_the_fallback_for_the_next_call(monkeypatch):
    monkeypatch.setenv("XAGENT_AUTO_CALL_DEADLINE_SECONDS", "0.3")
    primary = _FailsFast("primary")
    fallback = _SlowLLM("fallback")
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: fallback})
    armed = _stall_next_window_lookup(monkeypatch, router)
    prepared = await router.prepare_for_call(MESSAGES)
    armed["on"] = True
    with pytest.raises(AutoCallDeadlineExceeded):
        await prepared.chat(MESSAGES)

    # A caller reusing the prepared model can still move to the fallback.
    assert await prepared.chat(MESSAGES) == "fallback"


class _CredentialRejected(Exception):
    status_code = 401


class _Refuses(_SlowLLM):
    """A model whose every call is refused, as a rejected credential is."""

    async def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        del messages, kwargs
        self.calls += 1
        raise _CredentialRejected("invalid api key")

    async def stream_chat(
        self, messages: list[dict[str, Any]], **kwargs: Any
    ) -> AsyncIterator[StreamChunk]:
        del messages, kwargs
        self.calls += 1
        raise _CredentialRejected("invalid api key")
        yield  # pragma: no cover - makes this an async generator


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
async def test_a_refusal_whose_move_runs_out_leaves_the_task_resumable(
    monkeypatch, streamed
):
    # The refusal belongs to one candidate; the call ended because time ran
    # out before the fallback could take it, which resuming can fix.
    monkeypatch.setenv("XAGENT_AUTO_CALL_DEADLINE_SECONDS", "0.3")
    primary = _Refuses("primary")
    fallback = _SlowLLM("fallback")
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: fallback})
    armed = _stall_next_window_lookup(monkeypatch, router)
    prepared = await router.prepare_for_call(MESSAGES)
    armed["on"] = True

    with pytest.raises(AutoCallDeadlineExceeded) as raised:
        if streamed:
            async for _chunk in prepared.stream_chat(MESSAGES):
                pass
        else:
            await prepared.chat(MESSAGES)

    assert classify_provider_failure(raised.value) == TIMEOUT
    assert classify_run_failure(raised.value) == InterruptionReason.LLM_UNAVAILABLE


@pytest.mark.asyncio
async def test_a_move_finished_past_the_deadline_starts_no_model(monkeypatch, caplog):
    # Building a client is synchronous, so a move can end past the deadline
    # without an await the deadline could cut. The model it moved to never
    # ran, so it is neither started nor reported as failed.
    monkeypatch.setenv("XAGENT_AUTO_CALL_DEADLINE_SECONDS", "0.3")
    primary = _FailsFast("primary")
    fallback = _SlowLLM("fallback", context_window=200_000)
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: fallback})
    builds = [0]

    def resolve(profile: str, *, limit_attempts: bool = False) -> BaseLLM:
        del limit_attempts
        if profile == FALLBACK:
            builds[0] += 1
            if builds[0] > 1:
                time.sleep(0.4)
            return fallback
        return primary

    router._downstream_resolver = resolve
    prepared = await router.prepare_for_call(MESSAGES)

    with pytest.raises(AutoCallDeadlineExceeded):
        await prepared.chat(MESSAGES)

    assert fallback.calls == 0
    assert not any(
        record.getMessage().startswith(f"Auto candidate {FALLBACK} failed")
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_a_bound_entered_after_the_deadline_does_not_run_its_body():
    deadline = AutoCallDeadline(total_seconds=0.01, primary_seconds=0.01)
    await asyncio.sleep(0.05)
    entered = False

    with pytest.raises(TimeoutError):
        async with deadline.bound(FALLBACK, failover_available=False):
            entered = True

    assert not entered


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
async def test_a_hidden_fragment_still_cuts_a_retrying_stream_at_the_attempt_deadline(
    monkeypatch,
):
    class _FragmentThenHang(_SlowLLM):
        async def stream_chat(
            self, messages: list[dict[str, Any]], **kwargs: Any
        ) -> AsyncIterator[StreamChunk]:
            del messages, kwargs
            self.calls += 1
            if self.calls == 1:
                yield StreamChunk(
                    type=ChunkType.TOOL_CALL,
                    tool_calls=[
                        {
                            "id": "call_1",
                            "function": {
                                "name": "calculator",
                                "arguments": '{"expression":"2+',
                            },
                        }
                    ],
                )
                raise LLMRetryableError("connection reset")
            try:
                await asyncio.sleep(HANG)
            except asyncio.CancelledError:
                self.cancelled = True
                raise
            yield StreamChunk(type=ChunkType.END)

    slow = _FragmentThenHang("primary")
    primary = create_retry_wrapper(
        slow,
        BaseLLM,  # type: ignore[type-abstract]
        retry_methods={"stream_chat"},
        strategy=FixedDelay(delay_ms=0),
        max_retries=3,
        retry_on=retry_on,
    )
    fallback = _SlowLLM("fallback")
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: fallback})
    hook = DiscardStreamHook(can_discard=lambda: True, on_discard=lambda: None)
    received: list[str] = []

    started = time.monotonic()
    with use_discard_stream_hook(hook):
        async for chunk in router.stream_chat(MESSAGES):
            received.append(chunk.content)
    elapsed = time.monotonic() - started

    assert received[-1] == "fallback"
    assert elapsed < PROMPT
    assert slow.calls == 2
    assert slow.cancelled
    assert fallback.calls == 1


@pytest.mark.asyncio
async def test_a_discardable_stream_does_not_refresh_its_candidate_deadline(
    monkeypatch,
):
    class _TricklingToolCalls(_SlowLLM):
        async def stream_chat(
            self, messages: list[dict[str, Any]], **kwargs: Any
        ) -> AsyncIterator[StreamChunk]:
            del messages, kwargs
            self.calls += 1
            for index in range(10):
                await asyncio.sleep(0.04)
                yield StreamChunk(
                    type=ChunkType.TOOL_CALL,
                    tool_calls=[
                        {
                            "id": "call_1",
                            "function": {
                                "name": "calculator",
                                "arguments": f'{{"expression":"{index}+',
                            },
                        }
                    ],
                )
            yield StreamChunk(type=ChunkType.END)

    primary = _TricklingToolCalls("primary")
    fallback = _SlowLLM("fallback")
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: fallback})
    hook = DiscardStreamHook(can_discard=lambda: True, on_discard=lambda: None)

    started = time.monotonic()
    with use_discard_stream_hook(hook):
        chunks = [chunk async for chunk in router.stream_chat(MESSAGES)]
    elapsed = time.monotonic() - started

    assert any(chunk.content == "fallback" for chunk in chunks)
    assert elapsed < 0.25
    assert fallback.calls == 1


@pytest.mark.asyncio
async def test_a_committed_stream_is_not_cut_by_the_auto_deadline(monkeypatch):
    monkeypatch.setenv("XAGENT_AUTO_CALL_DEADLINE_SECONDS", "0.2")
    primary = _SlowLLM("primary", chunk_gap=0.4)
    fallback = _SlowLLM("fallback")
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: fallback})
    hook = DiscardStreamHook(can_discard=lambda: False, on_discard=lambda: None)

    started = time.monotonic()
    with use_discard_stream_hook(hook):
        chunks = [chunk async for chunk in router.stream_chat(MESSAGES)]
    elapsed = time.monotonic() - started

    assert [chunk.type for chunk in chunks] == [ChunkType.TOKEN, ChunkType.END]
    assert primary.calls == 1
    assert not primary.cancelled
    assert fallback.calls == 0
    assert elapsed >= 0.35


@pytest.mark.asyncio
async def test_a_timeout_the_model_raises_itself_is_not_relabelled():
    deadline = AutoCallDeadline(total_seconds=PROMPT, primary_seconds=PROMPT)

    with pytest.raises(TimeoutError) as raised:
        async with deadline.bound(PRIMARY, failover_available=True):
            raise TimeoutError("read timed out")

    assert type(raised.value) is TimeoutError


@pytest.mark.asyncio
async def test_stalled_cache_discovery_never_costs_the_primary_its_deadline(
    monkeypatch,
):
    from collections import OrderedDict

    import httpx
    from openai import AsyncOpenAI

    from xagent.core.model.chat import xinference_compat as compat
    from xagent.core.model.chat.basic.openai import OpenAICompatibleLLM
    from xagent.core.model.chat.cache_lifecycle import AgentCacheSession

    host = "https://example.test/v1"
    monkeypatch.setattr(compat, "_hosts", frozenset([host]))
    monkeypatch.setattr(compat, "_capabilities", OrderedDict())
    started = asyncio.Event()
    unblock = asyncio.Event()

    async def respond(request):
        if request.method == "GET":
            started.set()
            await unblock.wait()
            return httpx.Response(200, json={"supports_agent_cache_lifecycle": True})
        return httpx.Response(
            200,
            json={
                "id": "test",
                "object": "chat.completion",
                "model": PRIMARY,
                "created": 1,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "primary"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    async with AsyncOpenAI(
        api_key="test",
        base_url=host,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    ) as client:
        primary = OpenAICompatibleLLM(PRIMARY, host, "test")
        primary._client = client
        # Let the SDK initialize its lazy completion resources without a
        # cache session. Only capability discovery should be cold below.
        await primary.chat(MESSAGES)
        assert not started.is_set()
        fallback = _SlowLLM("fallback")
        router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: fallback})
        try:
            answer = await AgentCacheSession().create_task(router.chat(MESSAGES))
            await asyncio.wait_for(started.wait(), PROMPT)
            assert fallback.calls == 0
            assert answer["content"] == "primary"
            assert not router._cooling_down(primary)
        finally:
            unblock.set()
            await asyncio.gather(*compat._probes)
