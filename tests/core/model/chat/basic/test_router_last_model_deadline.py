"""The configured Auto budget when a call starts on its last model (#4399)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from tests.core.model.chat.basic.test_router_call_deadline import (
    FALLBACK,
    MESSAGES,
    PRIMARY,
    _router,
    _SlowLLM,
    _stream_text,
)
from xagent.core.agent.candidate_failure_trace import (
    LLM_CANDIDATE_FAILED,
    LLM_CANDIDATE_FAILOVER,
    candidate_failure_trace_reporter,
)
from xagent.core.agent.interruption import InterruptionReason, classify_run_failure
from xagent.core.model.chat.basic import router as router_module
from xagent.core.model.chat.basic.adapter import attach_chat_retry_wrapper
from xagent.core.model.chat.basic.auto_deadline import AutoCallDeadlineExceeded
from xagent.core.model.chat.basic.base import BaseLLM
from xagent.core.model.chat.candidate_failure import candidate_failure_reporter
from xagent.core.model.chat.types import StreamChunk

# A valid slow reply would arrive well after the total deadline. Keep it
# finite so losing the deadline fails with a late reply rather than a hang.
LATE = 1.0


@pytest.fixture(autouse=True)
def _limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XAGENT_AUTO_PRIMARY_DEADLINE_SECONDS", "0.05")
    monkeypatch.setenv("XAGENT_AUTO_CALL_DEADLINE_SECONDS", "0.3")
    monkeypatch.setenv("XAGENT_AUTO_CANDIDATE_COOLDOWN_SECONDS", "300")
    monkeypatch.setattr(
        router_module, "_CANDIDATE_COOLDOWNS", router_module._CandidateCooldowns()
    )


@pytest.mark.parametrize("mode", ["routing", "sequential_failover"])
@pytest.mark.parametrize("both_cooling", [False, True])
@pytest.mark.parametrize("method", ["chat", "vision_chat", "stream_chat"])
async def test_cooldown_cannot_remove_the_last_models_deadline(
    monkeypatch: pytest.MonkeyPatch, mode: str, both_cooling: bool, method: str
) -> None:
    primary = _SlowLLM("primary")
    last = _SlowLLM("last", delay=LATE)
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: last}, mode=mode)
    cooldowns = router_module._CANDIDATE_COOLDOWNS
    cooldowns.start(primary.model_id, 300)
    if both_cooling:
        cooldowns.start(last.model_id, 300)

    loop = asyncio.get_running_loop()
    started = loop.time()
    with pytest.raises(AutoCallDeadlineExceeded):
        if method == "stream_chat":
            await _stream_text(router)
        elif method == "vision_chat":
            await router.vision_chat(MESSAGES)
        else:
            await router.chat(MESSAGES)

    # The final candidate gets the total, even if the primary is skipped.
    assert 0.25 <= loop.time() - started < LATE
    assert primary.calls == 0
    assert last.calls == 1
    assert last.cancelled


async def test_resumed_call_times_out_and_reports_no_phantom_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Reproduce the two model calls in Stage SG task 1573. The second
    # routing decision sees the cooldown left by the first call.
    primary = _SlowLLM("primary", delay=LATE)
    last = _SlowLLM("last", delay=LATE)
    models: dict[str, BaseLLM] = {PRIMARY: primary, FALLBACK: last}
    tracer = AsyncMock()
    token = candidate_failure_reporter.set(
        candidate_failure_trace_reporter(tracer, "1573")
    )
    try:
        for _ in range(2):
            router = _router(monkeypatch, models)
            with pytest.raises(AutoCallDeadlineExceeded) as raised:
                await router.chat(MESSAGES)
            assert (
                classify_run_failure(raised.value) == InterruptionReason.LLM_UNAVAILABLE
            )
    finally:
        candidate_failure_reporter.reset(token)

    assert primary.calls == 1
    assert last.calls == 2
    events = tracer.trace_event.await_args_list
    assert [event.args[0] for event in events] == [
        LLM_CANDIDATE_FAILED,
        LLM_CANDIDATE_FAILOVER,
        LLM_CANDIDATE_FAILED,
        LLM_CANDIDATE_FAILED,
    ]
    reports = [event.kwargs["data"] for event in events]
    assert [report["candidate"] for report in reports] == [
        PRIMARY,
        PRIMARY,
        FALLBACK,
        FALLBACK,
    ]
    assert reports[1]["next_candidate"] == FALLBACK
    assert reports[-1]["model"] == "last"
    for report in reports:
        assert report["__audit_only__"] is True
        assert report["error_code"] == "timeout"
        assert report["error"]


async def test_prepared_model_gets_a_fresh_total_after_using_its_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = _SlowLLM("primary", delay=LATE)
    last = _SlowLLM("last", delay=LATE)
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: last})
    prepared = await router.prepare_for_call(MESSAGES)

    with pytest.raises(AutoCallDeadlineExceeded):
        await prepared.chat(MESSAGES)

    # Longer than the primary share, within a fresh call's budget.
    last.delay = 0.15
    with monkeypatch.context() as fresh_call:
        fresh_call.setenv("XAGENT_AUTO_CALL_DEADLINE_SECONDS", "1.0")
        assert await prepared.chat(MESSAGES) == "last"

    last.delay = LATE
    with pytest.raises(AutoCallDeadlineExceeded):
        await prepared.chat(MESSAGES)
    assert primary.calls == 1
    assert last.calls == 3


@pytest.mark.parametrize("mode", ["routing", "sequential_failover"])
async def test_smaller_fallback_window_does_not_remove_the_call_limit(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    primary = _SlowLLM("primary", delay=LATE, context_window=200_000)
    small = _SlowLLM("small", context_window=100_000)
    router = _router(monkeypatch, {PRIMARY: primary, FALLBACK: small}, mode=mode)

    with pytest.raises(AutoCallDeadlineExceeded):
        await router.chat(MESSAGES)
    assert primary.cancelled
    assert small.calls == 0


class _BusyOnce(_SlowLLM):
    """A provider that asks for a retry outside the Auto call budget."""

    async def chat(
        self, messages: list[dict[str, Any]], *args: Any, **kwargs: Any
    ) -> str:
        if not self.calls:
            self.calls += 1
            response = httpx.Response(
                503,
                request=httpx.Request("POST", "https://provider.example/chat"),
                headers={"Retry-After": "2"},
            )
            response.raise_for_status()
        return await super().chat(messages, **kwargs)


async def test_last_model_retry_backoff_is_inside_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    busy = _BusyOnce("busy")
    wrapped = attach_chat_retry_wrapper(busy, max_retries=2)
    router = _router(monkeypatch, {PRIMARY: wrapped}, fallback=None)

    with pytest.raises(AutoCallDeadlineExceeded) as raised:
        await router.chat(MESSAGES)
    assert busy.calls == 1
    assert classify_run_failure(raised.value) == InterruptionReason.LLM_UNAVAILABLE


class _TrackedStream(_SlowLLM):
    closed = False

    async def stream_chat(
        self, messages: list[dict[str, Any]], *args: Any, **kwargs: Any
    ) -> AsyncIterator[StreamChunk]:
        try:
            async for chunk in super().stream_chat(messages, **kwargs):
                yield chunk
        finally:
            self.closed = True


async def test_last_stream_is_closed_on_first_output_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    last = _TrackedStream("last", delay=LATE)
    router = _router(monkeypatch, {PRIMARY: last}, fallback=None)

    with pytest.raises(AutoCallDeadlineExceeded):
        await _stream_text(router)
    assert last.cancelled
    assert last.closed


async def test_last_stream_may_continue_past_the_budget_after_first_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # First token after the primary share, end of stream after the total.
    monkeypatch.setenv("XAGENT_AUTO_CALL_DEADLINE_SECONDS", "1.0")
    last = _TrackedStream("last", delay=0.15, chunk_gap=1.2)
    router = _router(monkeypatch, {PRIMARY: last}, fallback=None)

    assert await _stream_text(router) == ["last"]
    assert last.closed
    assert not last.cancelled


async def test_caller_cancellation_of_last_stream_stays_a_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    last = _TrackedStream("last", delay=LATE)
    router = _router(monkeypatch, {PRIMARY: last}, fallback=None)
    task = asyncio.create_task(_stream_text(router))
    await asyncio.wait_for(last.started.wait(), timeout=2)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert last.calls == 1
    assert last.closed


async def test_explicitly_disabled_limit_still_allows_a_slow_last_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAGENT_AUTO_CALL_DEADLINE_SECONDS", "0")
    last = _SlowLLM("last", delay=0.4)
    router = _router(monkeypatch, {PRIMARY: last}, fallback=None)

    assert await router.chat(MESSAGES) == "last"


async def test_legacy_auto_remains_outside_the_configured_call_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    last = _SlowLLM("last", delay=0.4)
    router = _router(monkeypatch, {PRIMARY: last}, configured=False, fallback=None)

    assert await router.chat(MESSAGES) == "last"
