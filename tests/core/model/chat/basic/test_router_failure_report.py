"""Tests for what an Auto call reports when a candidate fails or the call moves.

The report goes to whoever runs the call (an agent run puts it on the task's
trace). It never changes how the call ends.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Iterator
from typing import Any, AsyncIterator

import httpx
import openai
import pytest

from xagent.core.model.chat.basic import router as router_module
from xagent.core.model.chat.basic.auto_deadline import (
    AutoCallDeadline,
    AutoCallDeadlineExceeded,
)
from xagent.core.model.chat.basic.base import BaseLLM
from xagent.core.model.chat.basic.router import RouterLLM
from xagent.core.model.chat.candidate_failure import (
    CandidateFailure,
    candidate_failure_reporter,
)
from xagent.core.model.chat.types import ChunkType, StreamChunk

PRIMARY = "candidate:11"
FALLBACK = "candidate:12"
MESSAGES = [{"role": "user", "content": "summarize the report"}]
_REQUEST = httpx.Request("POST", "https://provider.example/v1/chat/completions")


class _FakeLLM(BaseLLM):
    def __init__(
        self,
        model_name: str,
        *,
        error: Exception | None = None,
        error_after_chunks: bool = False,
        error_chunk: Exception | None = None,
    ) -> None:
        self._model_id = model_name
        self._model_name = model_name
        self.error = error
        self.error_after_chunks = error_after_chunks
        self.error_chunk = error_chunk
        self.calls = 0

    @property
    def abilities(self) -> list[str]:
        return ["chat", "tool_calling"]

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def supports_thinking_mode(self) -> bool:
        return False

    async def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        del messages, kwargs
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self._model_name

    async def stream_chat(
        self, messages: list[dict[str, Any]], **kwargs: Any
    ) -> AsyncIterator[StreamChunk]:
        del messages, kwargs
        self.calls += 1
        if self.error is not None and not self.error_after_chunks:
            raise self.error
        if self.error_chunk is not None and not self.error_after_chunks:
            yield StreamChunk(type=ChunkType.ERROR, raw=self.error_chunk)
            return
        yield StreamChunk(
            type=ChunkType.TOKEN, content=self._model_name, delta=self._model_name
        )
        if self.error_chunk is not None:
            yield StreamChunk(type=ChunkType.ERROR, raw=self.error_chunk)
        if self.error is not None:
            raise self.error


@pytest.fixture(autouse=True)
def _fresh_cooldowns() -> Iterator[None]:
    router_module._CANDIDATE_COOLDOWNS.clear()
    yield
    router_module._CANDIDATE_COOLDOWNS.clear()


@pytest.fixture
def reports() -> Iterator[list[CandidateFailure]]:
    received: list[CandidateFailure] = []

    async def receive(failure: CandidateFailure) -> None:
        received.append(failure)

    token = candidate_failure_reporter.set(receive)
    yield received
    candidate_failure_reporter.reset(token)


def _unavailable() -> Exception:
    return openai.APIConnectionError(request=_REQUEST)


def _bad_request() -> Exception:
    return openai.BadRequestError(
        "provider said no", response=httpx.Response(400, request=_REQUEST), body=None
    )


def _router(primary: _FakeLLM, *fallbacks: _FakeLLM) -> RouterLLM:
    models = {
        f"candidate:{11 + index}": model
        for index, model in enumerate((primary, *fallbacks))
    }
    return RouterLLM(
        downstream_resolver=lambda candidate, **_kwargs: models[candidate],
        mode="sequential_failover",
        candidate_models=list(models),
        use_environment_fallback=False,
    )


def _primary_failure(**moved: str) -> CandidateFailure:
    return CandidateFailure(
        candidate=PRIMARY,
        model="deepseek-v4.1-flash",
        error_code="provider_unavailable",
        error="Connection error.",
        **moved,
    )


_MOVED = {"next_candidate": FALLBACK, "next_model": "claude-haiku-5-5"}


@pytest.mark.asyncio
async def test_a_call_that_moves_reports_the_failure_and_then_the_move(
    reports: list[CandidateFailure],
) -> None:
    router = _router(
        _FakeLLM("deepseek-v4.1-flash", error=_unavailable()),
        _FakeLLM("claude-haiku-5-5"),
    )
    prepared = await router.prepare_for_call(MESSAGES)

    assert await prepared.chat(MESSAGES) == "claude-haiku-5-5"

    assert reports == [_primary_failure(), _primary_failure(**_MOVED)]


@pytest.mark.asyncio
async def test_every_failed_candidate_is_reported_when_none_answers(
    reports: list[CandidateFailure],
) -> None:
    last_error = _unavailable()
    router = _router(
        _FakeLLM("deepseek-v4.1-flash", error=_unavailable()),
        _FakeLLM("claude-haiku-5-5", error=last_error),
    )
    prepared = await router.prepare_for_call(MESSAGES)

    with pytest.raises(openai.APIConnectionError) as raised:
        await prepared.chat(MESSAGES)

    assert raised.value is last_error
    assert reports == [
        _primary_failure(),
        _primary_failure(**_MOVED),
        CandidateFailure(
            candidate=FALLBACK,
            model="claude-haiku-5-5",
            error_code="provider_unavailable",
            error="Connection error.",
        ),
    ]


@pytest.mark.asyncio
async def test_a_failure_that_does_not_move_reports_no_move(
    reports: list[CandidateFailure],
) -> None:
    router = _router(
        _FakeLLM("deepseek-v4.1-flash", error=_bad_request()),
        _FakeLLM("claude-haiku-5-5"),
    )
    prepared = await router.prepare_for_call(MESSAGES)

    with pytest.raises(openai.BadRequestError):
        await prepared.chat(MESSAGES)

    [failure] = reports
    assert (failure.candidate, failure.error) == (PRIMARY, "provider said no")
    assert failure.next_candidate is None


@pytest.mark.asyncio
@pytest.mark.parametrize("as_error_chunk", [False, True])
async def test_a_stream_that_fails_before_output_reports_the_failure_and_the_move(
    reports: list[CandidateFailure], as_error_chunk: bool
) -> None:
    failure = {"error_chunk" if as_error_chunk else "error": _unavailable()}
    router = _router(
        _FakeLLM("deepseek-v4.1-flash", **failure), _FakeLLM("claude-haiku-5-5")
    )
    prepared = await router.prepare_for_call(MESSAGES)

    chunks = [chunk async for chunk in prepared.stream_chat(MESSAGES)]

    assert [chunk.content for chunk in chunks] == ["claude-haiku-5-5"]
    assert reports == [_primary_failure(), _primary_failure(**_MOVED)]


@pytest.mark.asyncio
@pytest.mark.parametrize("as_error_chunk", [False, True])
async def test_a_stream_that_fails_after_output_reports_only_the_failure(
    reports: list[CandidateFailure], as_error_chunk: bool
) -> None:
    failure = {"error_chunk" if as_error_chunk else "error": _unavailable()}
    router = _router(
        _FakeLLM("deepseek-v4.1-flash", error_after_chunks=True, **failure),
        _FakeLLM("claude-haiku-5-5"),
    )
    prepared = await router.prepare_for_call(MESSAGES)

    # An error chunk is passed on; a raised error ends the stream.
    ends = (
        contextlib.nullcontext()
        if as_error_chunk
        else pytest.raises(openai.APIConnectionError)
    )
    with ends:
        async for _chunk in prepared.stream_chat(MESSAGES):
            pass

    assert reports == [_primary_failure()]


@pytest.mark.asyncio
async def test_the_reported_error_is_redacted(
    reports: list[CandidateFailure],
) -> None:
    router = _router(
        _FakeLLM("deepseek-v4.1-flash", error=RuntimeError("api_key=sk-secret-value"))
    )
    prepared = await router.prepare_for_call(MESSAGES)

    with pytest.raises(RuntimeError):
        await prepared.chat(MESSAGES)

    [failure] = reports
    assert "sk-secret-value" not in failure.error


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback_fails", [False, True])
async def test_a_broken_reporter_changes_neither_the_move_nor_the_error(
    fallback_fails: bool,
) -> None:
    async def broken(_failure: CandidateFailure) -> None:
        raise RuntimeError("trace store is down")

    last_error = _unavailable()
    router = _router(
        _FakeLLM("deepseek-v4.1-flash", error=_unavailable()),
        _FakeLLM("claude-haiku-5-5", error=last_error if fallback_fails else None),
    )
    prepared = await router.prepare_for_call(MESSAGES)
    token = candidate_failure_reporter.set(broken)
    try:
        if fallback_fails:
            with pytest.raises(openai.APIConnectionError) as raised:
                await prepared.chat(MESSAGES)
            assert raised.value is last_error
        else:
            assert await prepared.chat(MESSAGES) == "claude-haiku-5-5"
    finally:
        candidate_failure_reporter.reset(token)


@pytest.mark.asyncio
async def test_a_run_cancelled_during_a_report_starts_no_further_model() -> None:
    """Best effort covers a report that fails, not a run that is stopped."""
    fallback = _FakeLLM("claude-haiku-5-5")
    router = _router(_FakeLLM("deepseek-v4.1-flash", error=_unavailable()), fallback)
    prepared = await router.prepare_for_call(MESSAGES)
    reporting = asyncio.Event()

    async def receive(_failure: CandidateFailure) -> None:
        reporting.set()
        await asyncio.Event().wait()

    token = candidate_failure_reporter.set(receive)
    try:
        call = asyncio.create_task(prepared.chat(MESSAGES))
        await reporting.wait()
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
    finally:
        candidate_failure_reporter.reset(token)

    assert fallback.calls == 0


@pytest.mark.asyncio
async def test_the_cooldown_starts_before_the_failure_is_reported() -> None:
    """A slow report must not keep other calls on the failed candidate."""
    cooling_down: list[bool] = []
    primary = _FakeLLM("deepseek-v4.1-flash", error=_unavailable())
    router = _router(primary, _FakeLLM("claude-haiku-5-5"))

    async def receive(_failure: CandidateFailure) -> None:
        cooling_down.append(router._cooling_down(primary))

    prepared = await router.prepare_for_call(MESSAGES)
    token = candidate_failure_reporter.set(receive)
    try:
        await prepared.chat(MESSAGES)
    finally:
        candidate_failure_reporter.reset(token)

    assert cooling_down == [True, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("slow_report", ["failure", "move"])
async def test_a_slow_report_costs_the_call_none_of_its_time(
    monkeypatch: pytest.MonkeyPatch, slow_report: str, stream: bool
) -> None:
    """A slow trace store must not use up the time the fallback has to answer."""
    fallback = _FakeLLM("claude-haiku-5-5")
    router = _router(_FakeLLM("deepseek-v4.1-flash", error=_unavailable()), fallback)
    prepared = await router.prepare_for_call(MESSAGES)
    monkeypatch.setattr(
        type(prepared),
        "_call_deadline",
        lambda self: AutoCallDeadline(total_seconds=0.2, primary_seconds=0.1),
    )

    async def receive(failure: CandidateFailure) -> None:
        if (failure.next_candidate is not None) == (slow_report == "move"):
            await asyncio.sleep(0.4)

    token = candidate_failure_reporter.set(receive)
    try:
        if stream:
            chunks = [chunk async for chunk in prepared.stream_chat(MESSAGES)]
            assert [chunk.content for chunk in chunks] == ["claude-haiku-5-5"]
        else:
            assert await prepared.chat(MESSAGES) == "claude-haiku-5-5"
    finally:
        candidate_failure_reporter.reset(token)

    assert not router._cooling_down(fallback)


@pytest.mark.asyncio
async def test_a_move_the_call_had_no_time_to_use_is_not_reported(
    monkeypatch: pytest.MonkeyPatch, reports: list[CandidateFailure]
) -> None:
    """The report of a move means that the model it names was called."""
    fallback = _FakeLLM("claude-haiku-5-5")
    router = _router(_FakeLLM("deepseek-v4.1-flash", error=_unavailable()), fallback)
    prepared = await router.prepare_for_call(MESSAGES)
    monkeypatch.setattr(
        type(prepared),
        "_call_deadline",
        lambda self: AutoCallDeadline(total_seconds=0.05, primary_seconds=0.05),
    )
    bind = type(prepared)._bind

    def slow_bind(self: Any, *args: Any) -> None:
        bind(self, *args)
        time.sleep(0.1)

    monkeypatch.setattr(type(prepared), "_bind", slow_bind)

    with pytest.raises(AutoCallDeadlineExceeded, match=PRIMARY):
        await prepared.chat(MESSAGES)

    assert fallback.calls == 0
    assert reports == [_primary_failure()]


@pytest.mark.asyncio
async def test_a_call_outside_a_run_reports_to_nobody() -> None:
    router = _router(
        _FakeLLM("deepseek-v4.1-flash", error=_unavailable()),
        _FakeLLM("claude-haiku-5-5"),
    )
    prepared = await router.prepare_for_call(MESSAGES)

    assert candidate_failure_reporter.get() is None
    assert await prepared.chat(MESSAGES) == "claude-haiku-5-5"
