from typing import Any

import httpx
import openai

from ..public_http import is_model_network_policy_error
from .exceptions import (
    LLMContextLengthError,
    LLMRetryableError,
    LLMToolProtocolError,
)

ZaiAPIStatusError: "type[_ZaiAPIStatusError] | None"
try:
    from zai.core._errors import APIStatusError as _ZaiAPIStatusError
except ImportError:
    ZaiAPIStatusError = None
else:
    ZaiAPIStatusError = _ZaiAPIStatusError


_CONTEXT_LENGTH_ERROR_MARKERS = (
    "context_length_exceeded",
    "context length exceeded",
    "maximum context length",
    "exceeds the context window",
    "exceeds the maximum number of tokens allowed",
    "input is too long",
    "prompt is too long",
    "too many input tokens",
)


def matches_context_length_error(error: BaseException) -> bool:
    """Whether this one exception is a context-window failure.

    Unlike :func:`is_context_length_error`, no linked exception is followed,
    so a caller can choose its own chain walk.
    """
    if isinstance(error, LLMContextLengthError):
        return True
    message = str(error).lower()
    return any(marker in message for marker in _CONTEXT_LENGTH_ERROR_MARKERS)


def is_context_length_error(error: BaseException) -> bool:
    """Recognize provider context-window failures through wrapper exceptions."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if matches_context_length_error(current):
            return True
        current = current.__cause__ or current.__context__
    return False


# Transient HTTP statuses, in one place so every consumer compares the same
# set. 408 and 409 are here because the provider SDKs retried them and this
# layer replaced those budgets (see ``OpenAICompatibleLLM._ensure_client``);
# omitting them would fail a request the SDK would have recovered.
_TRANSIENT_HTTP_STATUSES = frozenset({408, 409, 429})


def is_retryable_http_status(status: int) -> bool:
    """Whether an HTTP status is worth replaying the identical request for."""
    return status in _TRANSIENT_HTTP_STATUSES or 500 <= status < 600


# The Xinference Model API opens the upstream connection after it has sent the
# SSE headers, so an upstream failure arrives as an ``error`` event on an HTTP
# 200 stream, and the openai SDK raises an ``APIError`` with no status for it.
# The frame's ``type`` is always ``upstream_error`` and its ``code`` says what
# failed (xinference-saas docs/inference-api-errors.md, "Streaming
# responses"). Each code stands for the status the gateway answers the same
# failure with when its headers are not out yet: ``upstream_error`` is a
# backend 5xx, a transport failure or a backend status it does not pass on,
# which it answers with a 502; ``upstream_rate_limited`` is the backend's 429;
# ``upstream_rejected`` carries in ``status`` a backend 4xx the gateway passes
# on, one of the statuses below.
_XINFERENCE_STREAM_FRAME_STATUSES = {
    "upstream_error": 502,
    "upstream_rate_limited": 429,
}
# The backend statuses the gateway passes on as a rejection: its
# ``_UPSTREAM_CLIENT_STATUSES`` (xinference-saas
# backend/app/api/inference_errors.py) without 429, which has its own code. It
# turns any other backend status, 401, 402 and 403 included, into
# ``upstream_error``, so a rejection naming one says nothing about the caller's
# credential or quota.
_XINFERENCE_STREAM_REJECTION_STATUSES = frozenset({400, 404, 409, 413, 415, 422})


def xinference_stream_frame_status(exc: BaseException) -> int | None:
    """The status a Xinference stream error frame stands for, if ``exc`` is one."""
    if getattr(exc, "type", None) != "upstream_error":
        return None
    code = getattr(exc, "code", None)
    if code == "upstream_rejected":
        body = getattr(exc, "body", None)
        status = body.get("status") if isinstance(body, dict) else None
        # A bool is an int, and unhashable statuses would raise on the set test.
        if (
            isinstance(status, int)
            and not isinstance(status, bool)
            and status in _XINFERENCE_STREAM_REJECTION_STATUSES
        ):
            return status
        return None
    if not isinstance(code, str):
        return None
    return _XINFERENCE_STREAM_FRAME_STATUSES.get(code)


_UNKNOWN_USAGE_FLAGS = ("usage_unknown", "unknown_usage")
_UNKNOWN_USAGE_CODES = frozenset({"usage_unknown", "unknown_usage"})
_UNKNOWN_FINANCIAL_STATES = frozenset({"usage_unknown"})
_NO_CHARGE_FINANCIAL_STATES = frozenset({"released", "not_charged"})


def _stream_frame_payloads(error: BaseException) -> list[dict[str, Any]]:
    """The frame body and its nested ``error`` object, as dicts."""
    body = getattr(error, "body", None)
    if not isinstance(body, dict):
        return []
    payloads = [body]
    nested = body.get("error")
    if isinstance(nested, dict):
        payloads.append(nested)
    return payloads


def stream_frame_reports_unknown_usage(error: BaseException) -> bool:
    """Whether a gateway stream error frame explicitly reports unknown usage.

    A frame that says so may have left billable work this response could not
    measure, so it must not be replayed even if no caller-visible chunk was
    produced. An absent financial marker is not the same as an explicit one.
    """
    for payload in _stream_frame_payloads(error):
        if any(payload.get(flag) is True for flag in _UNKNOWN_USAGE_FLAGS):
            return True
        if payload.get("usage_status") == "unknown":
            return True
        state = payload.get("financial_state")
        if isinstance(state, str) and state in _UNKNOWN_FINANCIAL_STATES:
            return True
    for field in ("code", "type"):
        value = getattr(error, field, None)
        if isinstance(value, str) and value in _UNKNOWN_USAGE_CODES:
            return True
    return False


def stream_frame_confirms_no_charge(error: BaseException) -> bool:
    """Whether a gateway stream error frame says the request was not charged.

    Only an explicit financial state counts: an unmarked frame cannot show
    that the first request's prepaid hold was released.
    """
    return any(
        isinstance(payload.get("financial_state"), str)
        and payload.get("financial_state") in _NO_CHARGE_FINANCIAL_STATES
        for payload in _stream_frame_payloads(error)
    )


def _status_code_of(error: BaseException) -> int | None:
    """Read a provider status error's HTTP status, or ``None`` if unusable."""
    status = getattr(error, "status_code", None)
    return status if isinstance(status, int) else None


_RETRY_VETOED_ATTR = "_xagent_retry_vetoed"


def mark_provider_retry_vetoed(error: BaseException) -> None:
    """Record a provider retry veto seen outside the exception's own headers."""
    try:
        setattr(error, _RETRY_VETOED_ATTR, True)
    except Exception:  # noqa: BLE001 - a veto marker must not replace the error
        pass


def is_stream_retry_vetoed(error: BaseException) -> bool:
    """Whether ``error`` or its cause chain carries a live-stream retry veto."""
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if getattr(current, _RETRY_VETOED_ATTR, False):
            return True
        current = current.__cause__
    return False


def response_header_retry_vetoed(subject: Any) -> bool:
    """Whether ``subject``'s response headers ask us not to replay it.

    ``x-should-retry: false`` is an explicit veto the SDK honoured ahead of its
    own status classification; disabling the SDK's retries took that
    precedence with it. Also reads a live stream, whose SSE ``APIError``
    carries no response of its own.
    """
    headers = getattr(getattr(subject, "response", None), "headers", None)
    getter = getattr(headers, "get", None)
    if not callable(getter):
        return False
    return str(getter("x-should-retry") or "").strip().lower() == "false"


def response_header_allows_retry(subject: Any) -> bool:
    """Whether ``subject``'s response headers affirmatively allow a replay.

    Only an explicit ``x-should-retry: true`` counts: an absent header says
    nothing about whether replaying would charge a second prepaid request.
    """
    headers = getattr(getattr(subject, "response", None), "headers", None)
    getter = getattr(headers, "get", None)
    if not callable(getter):
        return False
    return str(getter("x-should-retry") or "").strip().lower() == "true"


def _retry_vetoed(error: BaseException, *, honor_stream_veto: bool = True) -> bool:
    """Whether the provider told us not to replay this response.

    ``honor_stream_veto=False`` only bypasses the live-stream marker: recovery
    classification resumes from a checkpoint, not from this response, but a
    status response's own header veto applies in both modes.
    """
    if response_header_retry_vetoed(error):
        return True
    return honor_stream_veto and is_stream_retry_vetoed(error)


def is_transient_stream_error_frame(error: BaseException) -> bool:
    """Whether ``error`` is an intrinsically transient gateway SSE error frame.

    The replay veto is deliberately not read here: a vetoed frame still names
    the provider's transient failure, which checkpoint recovery must see. A
    rejection frame is never transient: the gateway forbids replaying it.
    """
    if isinstance(error, openai.APIStatusError):
        return False
    if getattr(error, "type", None) != "upstream_error":
        return False
    code = getattr(error, "code", None)
    return isinstance(code, str) and code in _XINFERENCE_STREAM_FRAME_STATUSES


def is_retryable_stream_error_frame(error: BaseException) -> bool:
    """Whether ``error`` is a transient gateway frame the provider lets us replay.

    Replay needs affirmative safety evidence: an unmarked frame may still have
    left the first request's prepaid hold open.
    """
    if _retry_vetoed(error) or stream_frame_reports_unknown_usage(error):
        return False
    if not is_transient_stream_error_frame(error):
        return False
    return response_header_allows_retry(error) or stream_frame_confirms_no_charge(error)


def retry_on(e: Exception, *, honor_stream_veto: bool = True) -> bool:
    """Whether replaying the identical request may help.

    ``honor_stream_veto=False`` classifies the failure's transient nature only:
    a live-stream veto stops immediate replay, not checkpoint recovery.
    """
    if honor_stream_veto and is_stream_retry_vetoed(e):
        return False
    if is_model_network_policy_error(e):
        return False
    if is_context_length_error(e):
        return False

    ERRORS = (
        httpx.TimeoutException,
        httpx.NetworkError,
        openai.RateLimitError,
        openai.APIConnectionError,
        openai.APITimeoutError,
    )

    def _is_retryable(exc: BaseException) -> bool:
        # These failures need a changed agent-level decision or repair prompt.
        # Blindly replaying the identical provider request only burns the retry
        # budget and hides the structured error from the execution pattern.
        if isinstance(exc, LLMToolProtocolError):
            return exc.code not in {
                "malformed_tool_arguments",
                "unavailable_tool_call",
            }

        # Handle LLM-specific retryable errors
        # These are explicitly marked as retryable by the LLM implementation
        if isinstance(exc, LLMRetryableError):
            return True

        # Handle httpx errors
        if isinstance(exc, httpx.HTTPStatusError):
            return (
                exc.response.status_code == 429 or 500 <= exc.response.status_code < 600
            )

        # Handle openai SDK status errors. The status lives on the exception,
        # not on an httpx response the branch above can reach, so a provider
        # 5xx arriving through the openai SDK used to fall through to the
        # tuple test below and be treated as permanent. The SDK's own retry
        # budget hid that; now that the clients are built with
        # ``max_retries=0`` (see ``OpenAICompatibleLLM._ensure_client``) this
        # is the only layer left to recognize them, which is also what
        # ``OpenRouterLLM._chat_with_compat_retry``'s contract already assumed.
        #
        # Deliberately additive: these branches can only turn a "no" into a
        # "yes" and never the reverse, so no failure shape that retries today
        # stops retrying. An unusable status falls through to the tuple test
        # rather than raising out of the predicate, which would turn a
        # retryable provider error into an unrelated crash.
        #
        # A vetoed status error skips this branch in both modes. A vetoed 429
        # still reaches the tuple test below: narrowing that is a separate change.
        if isinstance(exc, openai.APIStatusError) and not _retry_vetoed(
            exc, honor_stream_veto=honor_stream_veto
        ):
            status = _status_code_of(exc)
            if status is not None and is_retryable_http_status(status):
                return True

        # Gateway stream error frames arrive as a status-less ``APIError``.
        # Recovery classification stays independent of replay safety.
        if isinstance(exc, openai.APIError) and is_transient_stream_error_frame(exc):
            return is_retryable_stream_error_frame(exc) if honor_stream_veto else True

        # Handle Zai/Zhipu SDK errors
        if (
            ZaiAPIStatusError is not None
            and isinstance(exc, ZaiAPIStatusError)
            and not _retry_vetoed(exc, honor_stream_veto=honor_stream_veto)
        ):
            status = _status_code_of(exc)
            if status is not None and is_retryable_http_status(status):
                return True

        return isinstance(exc, ERRORS)

    if _is_retryable(e):
        return True

    # Check the underlying cause (fix for RuntimeError wrapping)
    if e.__cause__ and _is_retryable(e.__cause__):
        return True

    return False
