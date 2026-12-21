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
from xagent.core.model.chat.basic.adapter import attach_chat_retry_wrapper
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
from xagent.core.model.chat.basic.openai import (
    OpenAICompatibleLLM,
    _model_provider_error,
)
from xagent.core.model.chat.error import (
    is_recoverable_llm_error,
    is_transient_stream_error_frame,
    retry_on,
    stream_frame_confirms_no_charge,
    stream_frame_reports_unknown_usage,
    xinference_stream_frame_status,
)

REQUEST = httpx.Request("POST", "https://gateway.example/v1/chat/completions")
MESSAGES = [{"role": "user", "content": "hi"}]

RESUMABLE_FRAMES = [
    (
        {"code": "upstream_error", "financial_state": "released"},
        502,
        PROVIDER_UNAVAILABLE,
    ),
    (
        {"code": "upstream_rate_limited", "financial_state": "not_charged"},
        429,
        RATE_LIMITED,
    ),
    ({"code": "upstream_error", "charged": False}, 502, PROVIDER_UNAVAILABLE),
]
MARKERLESS_FRAMES = [
    ({"code": "upstream_error"}, 502, PROVIDER_UNAVAILABLE),
    ({"code": "upstream_rate_limited"}, 429, RATE_LIMITED),
]
UNSETTLED_FRAMES = [
    (
        {"code": "upstream_error", "financial_state": "usage_unknown"},
        502,
        PROVIDER_UNAVAILABLE,
    ),
    (
        {"code": "upstream_rate_limited", "financial_state": "usage_unknown"},
        429,
        RATE_LIMITED,
    ),
    ({"code": "upstream_error", "charged": True}, 502, PROVIDER_UNAVAILABLE),
    ({"code": "upstream_rate_limited", "financial_state": "held"}, 429, RATE_LIMITED),
]
REJECTED_STATUSES = [400, 404, 409, 413, 415, 422]


@pytest.fixture(autouse=True)
def _no_retry_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XAGENT_LLM_RETRY_DEADLINE_SECONDS", raising=False)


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


async def _drain_with_retry_wrapper(
    frame: dict[str, Any],
) -> tuple[list[httpx.URL], BaseException]:
    """Drive the production streaming adapter through its retry wrapper."""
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
    llm = OpenAICompatibleLLM(
        model_name="gateway-model",
        base_url="http://gateway.test/v1",
        api_key="synthetic-key",
    )
    # Skip client construction so the SDK client carrying the mock transport
    # is the one the adapter streams through.
    llm._client = client
    retrying = attach_chat_retry_wrapper(llm, max_retries=3)
    assert retrying is not None
    try:
        with pytest.raises(Exception) as caught:
            async for _ in retrying.stream_chat(MESSAGES):
                pass
    finally:
        await client.close()
    return posts, caught.value


class TestResumableFrames:
    @pytest.mark.parametrize(("frame", "status", "failure_code"), RESUMABLE_FRAMES)
    async def test_recovery_resumes_without_replaying_the_stream(
        self, frame, status, failure_code
    ):
        posts, error = await _drain_with_retry_wrapper(_frame(**frame))
        # The retry predicate refuses the frame: one POST, never a replay.
        assert len(posts) == 1
        assert retry_on(error) is False

        sdk_error = error.__cause__
        assert isinstance(sdk_error, openai.APIError)
        assert xinference_stream_frame_status(sdk_error) == status
        assert is_transient_stream_error_frame(sdk_error) is True
        assert is_recoverable_llm_error(error) is True
        assert classify_provider_failure(error) == failure_code
        assert classify_run_failure(error) is InterruptionReason.LLM_UNAVAILABLE

        guarded = guard_llm_calls(_FailingLLM(error), call_scope=nullcontext)
        with pytest.raises(ProviderCallError) as caught:
            await guarded.chat(MESSAGES)
        assert caught.value.resubmit_unsafe is False
        assert classify_run_failure(caught.value) is InterruptionReason.LLM_UNAVAILABLE

    @pytest.mark.parametrize(("frame", "status", "failure_code"), RESUMABLE_FRAMES)
    async def test_boundary_reports_the_frame_as_transient(
        self, frame, status, failure_code
    ):
        error = _sdk_error(_frame(**frame))
        guarded = guard_llm_calls(_FailingLLM(error), call_scope=nullcontext)
        with pytest.raises(ProviderCallError) as caught:
            await guarded.chat(MESSAGES)
        assert caught.value.code == failure_code
        assert caught.value.transient is True
        assert caught.value.resubmit_unsafe is False
        assert xinference_stream_frame_status(error) == status


class TestNoChargeProof:
    @pytest.mark.parametrize(
        "proof",
        [
            {"financial_state": "released"},
            {"financial_state": "not_charged"},
            {"charged": False},
        ],
    )
    def test_an_affirmative_proof_allows_resume(self, proof):
        error = _sdk_error(_frame(code="upstream_error", **proof))
        assert stream_frame_confirms_no_charge(error) is True
        assert is_transient_stream_error_frame(error) is True

    @pytest.mark.parametrize(
        "proof",
        [
            {},
            {"financial_state": "usage_unknown"},
            {"financial_state": "held"},
            {"financial_state": "charged"},
            {"charged": True},
        ],
    )
    def test_a_missing_or_unsafe_proof_never_resumes(self, proof):
        error = _sdk_error(_frame(code="upstream_error", **proof))
        assert stream_frame_confirms_no_charge(error) is False
        assert is_transient_stream_error_frame(error) is False

    def test_both_envelope_levels_veto_a_charge(self):
        unsafe_top = openai.APIError(
            "failed",
            REQUEST,
            body={
                "charged": True,
                "error": _frame(code="upstream_error", financial_state="released"),
            },
        )
        assert stream_frame_confirms_no_charge(unsafe_top) is False

        unsafe_nested = openai.APIError(
            "failed",
            REQUEST,
            body={
                "charged": False,
                "error": _frame(code="upstream_error", financial_state="held"),
            },
        )
        assert stream_frame_confirms_no_charge(unsafe_nested) is False

    def test_an_unlisted_state_vetoes_even_with_charged_false(self):
        error = _sdk_error(
            _frame(code="upstream_error", financial_state="pending", charged=False)
        )
        assert stream_frame_confirms_no_charge(error) is False
        assert is_transient_stream_error_frame(error) is False
        assert classify_run_failure(_wrapped(error)) is None

    def test_a_nested_unlisted_state_vetoes_a_released_outer(self):
        error = openai.APIError(
            "failed",
            REQUEST,
            body={
                "financial_state": "released",
                "error": _frame(code="upstream_error", financial_state="pending"),
            },
        )
        assert stream_frame_confirms_no_charge(error) is False
        assert is_transient_stream_error_frame(error) is False
        assert classify_run_failure(_wrapped(error)) is None

    def test_a_nested_proof_is_enough(self):
        error = openai.APIError(
            "failed",
            REQUEST,
            body={
                "error": _frame(code="upstream_error", financial_state="not_charged")
            },
        )
        assert stream_frame_confirms_no_charge(error) is True
        assert is_transient_stream_error_frame(error) is True

    def test_a_status_error_never_proves_no_charge(self):
        error = openai.BadRequestError(
            "rejected",
            response=httpx.Response(400, request=REQUEST),
            body=_frame(code="upstream_error", financial_state="released"),
        )
        assert stream_frame_confirms_no_charge(error) is False


class TestMarkerlessFrames:
    @pytest.mark.parametrize(("frame", "status", "failure_code"), MARKERLESS_FRAMES)
    async def test_a_markerless_frame_is_diagnostic_only(
        self, frame, status, failure_code
    ):
        error = _sdk_error(_frame(**frame))
        # The diagnostic status survives for both codes.
        assert xinference_stream_frame_status(error) == status
        assert retry_on(error) is False
        assert is_transient_stream_error_frame(error) is False
        assert is_recoverable_llm_error(error) is False
        assert classify_provider_failure(error) == failure_code

        guarded = guard_llm_calls(_FailingLLM(error), call_scope=nullcontext)
        with pytest.raises(ProviderCallError) as caught:
            await guarded.chat(MESSAGES)
        assert caught.value.code == failure_code
        assert caught.value.transient is False
        assert caught.value.resubmit_unsafe is True

        # Terminal on both the unguarded and the guarded path.
        assert classify_run_failure(_wrapped(error)) is None
        assert classify_run_failure(caught.value) is None


class TestUnsettledFrames:
    @pytest.mark.parametrize(("frame", "status", "failure_code"), UNSETTLED_FRAMES)
    @pytest.mark.parametrize("nested", [False, True], ids=["top-level", "nested"])
    async def test_status_is_kept_but_the_frame_never_resumes(
        self, frame, status, failure_code, nested
    ):
        payload = _frame(**frame)
        body = {"error": payload} if nested else payload
        error = openai.APIError(payload["message"], REQUEST, body=body)

        # The diagnostic status survives for both codes.
        assert xinference_stream_frame_status(error) == status
        assert retry_on(error) is False
        assert is_transient_stream_error_frame(error) is False
        assert is_recoverable_llm_error(error) is False
        assert classify_provider_failure(error) == failure_code

        guarded = guard_llm_calls(_FailingLLM(error), call_scope=nullcontext)
        with pytest.raises(ProviderCallError) as caught:
            await guarded.chat(MESSAGES)
        assert caught.value.code == failure_code
        assert caught.value.transient is False
        assert caught.value.resubmit_unsafe is True

        # Terminal on both the unguarded and the guarded path.
        assert classify_run_failure(_wrapped(error)) is None
        assert classify_run_failure(caught.value) is None

    @pytest.mark.parametrize(
        "marker",
        [
            {"financial_state": "usage_unknown"},
            {"usage_unknown": True},
            {"unknown_usage": True},
            {"usage_status": "unknown"},
        ],
    )
    def test_each_unknown_usage_marker_is_recognized(self, marker):
        error = _sdk_error(_frame(code="upstream_error", **marker))
        assert stream_frame_reports_unknown_usage(error) is True
        assert stream_frame_confirms_no_charge(error) is False
        assert is_transient_stream_error_frame(error) is False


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
            "failed",
            REQUEST,
            body={"error": _frame(code="upstream_error", financial_state="released")},
        )
        assert xinference_stream_frame_status(error) == 502
        assert is_recoverable_llm_error(error) is True

    def test_a_wrapped_cause_and_an_implicit_context_are_found(self):
        error = _sdk_error(
            _frame(code="upstream_rate_limited", financial_state="released")
        )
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


class TestTaskSettlementBoundary:
    @pytest.mark.parametrize(("frame", "status", "failure_code"), MARKERLESS_FRAMES)
    async def test_a_markerless_frame_settles_as_a_terminal_failure(
        self, frame, status, failure_code
    ):
        from xagent.web.services.task_auto_recovery import (
            settlement_interruption_for_failure,
        )

        error = _sdk_error(_frame(**frame))
        assert settlement_interruption_for_failure(_wrapped(error)) is None

        guarded = guard_llm_calls(_FailingLLM(error), call_scope=nullcontext)
        with pytest.raises(ProviderCallError) as caught:
            await guarded.chat(MESSAGES)
        assert settlement_interruption_for_failure(caught.value) is None

    @pytest.mark.parametrize(("frame", "status", "failure_code"), RESUMABLE_FRAMES)
    async def test_a_proven_no_charge_frame_settles_as_resumable(
        self, frame, status, failure_code
    ):
        from xagent.web.services.task_auto_recovery import (
            settlement_interruption_for_failure,
        )

        error = _sdk_error(_frame(**frame))
        assert (
            settlement_interruption_for_failure(_wrapped(error))
            is InterruptionReason.LLM_UNAVAILABLE
        )

        guarded = guard_llm_calls(_FailingLLM(error), call_scope=nullcontext)
        with pytest.raises(ProviderCallError) as caught:
            await guarded.chat(MESSAGES)
        assert (
            settlement_interruption_for_failure(caught.value)
            is InterruptionReason.LLM_UNAVAILABLE
        )
