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


def _status_code_of(error: BaseException) -> int | None:
    """Read a provider status error's HTTP status, or ``None`` if unusable."""
    status = getattr(error, "status_code", None)
    return status if isinstance(status, int) else None


def _provider_vetoed_retry(error: BaseException) -> bool:
    """Whether the provider told us not to replay this response.

    ``x-should-retry: false`` is an explicit veto that the SDK honoured ahead
    of its own status classification. Disabling the SDK's retries took that
    precedence with it, so this layer has to apply it.
    """
    response = getattr(error, "response", None)
    getter = getattr(getattr(response, "headers", None), "get", None)
    if not callable(getter):
        return False
    return str(getter("x-should-retry") or "").strip().lower() == "false"


# A statusless ``openai.APIError`` on an HTTP 200 is a Xinference stream
# error frame; its ``code`` stands for the status due before the headers.
_XINFERENCE_STREAM_FRAME_STATUSES = {
    "upstream_error": 502,
    "upstream_rate_limited": 429,
}
# The backend 4xx statuses passed on as ``upstream_rejected``; any other
# backend status, 401/402/403 included, is answered as ``upstream_error``.
_XINFERENCE_STREAM_REJECTION_STATUSES = frozenset({400, 404, 409, 413, 415, 422})


def _xinference_stream_frame(error: BaseException) -> dict[str, object] | None:
    """The frame of a statusless gateway stream error, if ``error`` is one."""
    if not isinstance(error, openai.APIError) or isinstance(
        error, openai.APIStatusError
    ):
        return None
    body = getattr(error, "body", None)
    if not isinstance(body, dict):
        return None
    nested = body.get("error")
    return nested if isinstance(nested, dict) else body


def xinference_stream_frame_status(error: BaseException) -> int | None:
    """The status a gateway stream error frame stands for, or ``None``."""
    frame = _xinference_stream_frame(error)
    if frame is None or frame.get("type") != "upstream_error":
        return None
    code = frame.get("code")
    if code == "upstream_rejected":
        # Diagnostics only: a rejection is never replayed nor resumed.
        status = frame.get("status")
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


def _frame_reports_unknown_usage(frame: dict[str, object]) -> bool:
    return (
        frame.get("financial_state") == "usage_unknown"
        or frame.get("usage_unknown") is True
        or frame.get("unknown_usage") is True
        or frame.get("usage_status") == "unknown"
    )


def stream_frame_reports_unknown_usage(error: BaseException) -> bool:
    """Whether a statusless gateway frame says the request's usage is unsettled.

    Such a frame keeps its diagnostic status but is never resubmitted: a
    prepaid gateway may still hold the original request's credit.
    """
    if not isinstance(error, openai.APIError) or isinstance(
        error, openai.APIStatusError
    ):
        return False
    body = getattr(error, "body", None)
    if not isinstance(body, dict):
        return False
    frames = [body]
    nested = body.get("error")
    if isinstance(nested, dict):
        frames.append(nested)
    return any(_frame_reports_unknown_usage(frame) for frame in frames)


def is_transient_stream_error_frame(error: BaseException) -> bool:
    """Whether ``error`` is a gateway SSE frame naming a transient failure.

    An unknown-usage frame is excluded: replaying it could place a second
    hold on the original request.
    """
    if stream_frame_reports_unknown_usage(error):
        return False
    return xinference_stream_frame_status(error) in {429, 502}


def is_recoverable_llm_error(error: BaseException) -> bool:
    """Whether checkpoint recovery should resume after ``error``.

    ``retry_on`` keeps its own answer for ``error`` -- ``False`` for a
    statusless gateway frame, so the retry wrapper never replays an HTTP 200
    stream -- and recovery adds those frames, found down the cause chain or
    when one is the implicit context of a wrapper.
    """
    if isinstance(error, Exception) and retry_on(error):
        return True
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if is_transient_stream_error_frame(current):
            return True
        current = current.__cause__ or current.__context__
    return False


def retry_on(e: Exception) -> bool:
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
        # The veto is checked here rather than around the whole predicate for
        # the same reason: a vetoed 429 reaches the tuple test below and keeps
        # retrying exactly as it did before this layer existed. Narrowing that
        # is a behaviour change, not a repair of what this layer introduced.
        if isinstance(exc, openai.APIStatusError) and not _provider_vetoed_retry(exc):
            status = _status_code_of(exc)
            if status is not None and is_retryable_http_status(status):
                return True

        # Handle Zai/Zhipu SDK errors
        if (
            ZaiAPIStatusError is not None
            and isinstance(exc, ZaiAPIStatusError)
            and not _provider_vetoed_retry(exc)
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
