"""Gateway SSE error frames arrive after an HTTP 200 has begun.

A Xinference Model API stream failure is delivered as a statusless
``openai.APIError``. It must resume the run from its checkpoint, while the
retry wrapper never replays the HTTP 200 stream on the same endpoint, and a
forwarded backend rejection must stay terminal.
"""

import json
from contextlib import nullcontext
from typing import Any, AsyncIterator, List

import httpx
import openai
import pytest

from xagent.core.agent.interruption import InterruptionReason, classify_run_failure
from xagent.core.model.chat.basic.base import BaseLLM
from xagent.core.model.chat.basic.call_boundary import (
    INVALID_REQUEST,
    MODEL_NOT_AVAILABLE,
    PROVIDER_UNAVAILABLE,
    RATE_LIMITED,
    ProviderCallError,
    classify_provider_failure,
    guard_llm_calls,
)
from xagent.core.model.chat.basic.openai import _model_provider_error
from xagent.core.model.chat.error import (
    is_recoverable_llm_error,
    is_transient_stream_error_frame,
    retry_on,
    xinference_stream_frame_status,
)
from xagent.core.retry.wrapper import RetryWrapper

REQUEST = httpx.Request("POST", "https://gateway.example/v1/chat/completions")
MESSAGES = [{"role": "user", "content": "hi"}]

TRANSIENT_FRAMES = [
    ({"code": "upstream_error"}, 502, PROVIDER_UNAVAILABLE),
    ({"code": "upstream_rate_limited"}, 429, RATE_LIMITED),
]
REJECTED_STATUSES = [400, 404, 409, 413, 415, 422]


def _frame(**fields: Any) -> dict[str, Any]:
    """An ``error`` event a Xinference Model API stream sends after its headers."""
    return {
        "message": "The upstream model stream failed.",
        "type": "upstream_error",
        "param": None,
        **fields,
    }


def _sdk_error(frame: dict[str, Any]) -> openai.APIError:
    # The SDK turns the frame into a statusless APIError whose body is the frame.
    return openai.APIError(frame["message"], REQUEST, body=frame)


def _wrapped(error: BaseException):
    """What the OpenAI adapter raises for that frame."""
    wrapped = _model_provider_error("OpenAI API error", error)
    wrapped.__cause__ = error
    return wrapped


class _FailingLLM(BaseLLM):
    def __init__(self, error: BaseException) -> None:
        self.error = error

    @property
    def abilities(self) -> List[str]:
        return ["chat"]

    @property
    def model_name(self) -> str:
        return "sse-frame-model"

    @property
    def supports_thinking_mode(self) -> bool:
        return False

    async def chat(self, messages, **kwargs):  # type: ignore[override]
        raise self.error

    async def stream_chat(  # type: ignore[override]
        self, messages, **kwargs
    ) -> AsyncIterator[Any]:
        raise self.error
        yield  # pragma: no cover


class _StreamingCall:
    """One streamed completion, the unit ``RetryWrapper`` retries."""

    def __init__(self, client: openai.AsyncOpenAI) -> None:
        self.client = client

    async def ainvoke(self, *args: Any, **kwargs: Any) -> None:
        stream = await self.client.chat.completions.create(
            model="gateway-model",
            messages=MESSAGES,
            stream=True,
        )
        async for _ in stream:
            pass


async def _drain_with_retry_wrapper(
    frame: dict[str, Any],
) -> tuple[list[httpx.URL], openai.APIError]:
    posts: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        posts.append(request.url)
        body = f"event: error\ndata: {json.dumps({'error': frame})}\n\n"
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=body.encode(),
        )

    client = openai.AsyncOpenAI(
        api_key="synthetic-key",
        base_url="http://gateway.test/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    wrapper = RetryWrapper(
        target=_StreamingCall(client), retry_on=retry_on, max_retries=3
    )
    try:
        with pytest.raises(openai.APIError) as caught:
            await wrapper.ainvoke()
    finally:
        await client.close()
    return posts, caught.value


class TestTransientFrames:
    @pytest.mark.parametrize(("frame", "status", "failure_code"), TRANSIENT_FRAMES)
    async def test_recovery_resumes_without_replaying_the_stream(
        self, frame, status, failure_code
    ):
        posts, error = await _drain_with_retry_wrapper(_frame(**frame))
        # The retry predicate refuses the frame: one POST, never a replay.
        assert len(posts) == 1
        assert retry_on(error) is False

        assert xinference_stream_frame_status(error) == status
        assert is_transient_stream_error_frame(error) is True
        assert is_recoverable_llm_error(error) is True
        assert classify_provider_failure(error) == failure_code

        wrapped = _wrapped(error)
        assert is_recoverable_llm_error(wrapped) is True
        assert classify_run_failure(wrapped) is InterruptionReason.LLM_UNAVAILABLE

    @pytest.mark.parametrize(("frame", "status", "failure_code"), TRANSIENT_FRAMES)
    async def test_boundary_reports_the_frame_as_transient(
        self, frame, status, failure_code
    ):
        error = _sdk_error(_frame(**frame))
        guarded = guard_llm_calls(_FailingLLM(error), call_scope=nullcontext)
        with pytest.raises(ProviderCallError) as caught:
            await guarded.chat(MESSAGES)
        assert caught.value.code == failure_code
        assert caught.value.transient is True
        assert xinference_stream_frame_status(error) == status


class TestRejectedFrames:
    @pytest.mark.parametrize("status", REJECTED_STATUSES)
    async def test_a_forwarded_rejection_stays_terminal(self, status):
        error = _sdk_error(_frame(code="upstream_rejected", status=status))
        # The exact status survives for diagnostics only.
        assert xinference_stream_frame_status(error) == status
        assert retry_on(error) is False
        assert is_transient_stream_error_frame(error) is False
        assert is_recoverable_llm_error(error) is False
        assert classify_run_failure(_wrapped(error)) is None

        guarded = guard_llm_calls(_FailingLLM(error), call_scope=nullcontext)
        with pytest.raises(ProviderCallError) as caught:
            await guarded.chat(MESSAGES)
        assert caught.value.transient is False
        expected = MODEL_NOT_AVAILABLE if status == 404 else INVALID_REQUEST
        assert caught.value.code == expected


class TestEdgeCases:
    def test_a_bool_status_is_not_a_status(self):
        error = _sdk_error(_frame(code="upstream_rejected", status=True))
        assert xinference_stream_frame_status(error) is None
        assert is_recoverable_llm_error(error) is False

    def test_a_status_error_is_never_a_frame(self):
        error = openai.BadRequestError(
            "rejected",
            response=httpx.Response(400, request=REQUEST),
            body=_frame(code="upstream_error"),
        )
        assert xinference_stream_frame_status(error) is None
        assert retry_on(error) is False
        assert is_recoverable_llm_error(error) is False

    def test_a_nested_error_body_is_read(self):
        error = openai.APIError(
            "failed", REQUEST, body={"error": _frame(code="upstream_error")}
        )
        assert xinference_stream_frame_status(error) == 502
        assert is_recoverable_llm_error(error) is True

    def test_a_wrapped_cause_and_an_implicit_context_are_found(self):
        error = _sdk_error(_frame(code="upstream_rate_limited"))
        assert is_recoverable_llm_error(_wrapped(error)) is True

        try:
            raise error
        except openai.APIError:
            try:
                raise RuntimeError("wrapper")
            except RuntimeError as wrapper:
                assert wrapper.__cause__ is None
                assert is_recoverable_llm_error(wrapper) is True

    def test_a_status_veto_still_stops_recovery(self):
        response = httpx.Response(
            503, headers={"x-should-retry": "false"}, request=REQUEST
        )
        error = openai.InternalServerError("busy", response=response, body=None)
        assert retry_on(error) is False
        assert is_recoverable_llm_error(error) is False
