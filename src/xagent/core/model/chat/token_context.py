"""Usage tracking using contextvars, for LLM tokens and non-LLM media calls.

Tracks usage across calls without threading it through function signatures:
contextvars let statistics be collected automatically during task execution.

Two dimensions live here. LLM tokens use ``add_token_usage`` and aggregate via
``aggregate_token_usage_by_model``. Non-LLM media calls — image, video, TTS,
ASR, music, sound effect, embedding, rerank, web search, Composio connector
calls — use the ``MediaUnit`` / ``MediaCallType`` vocabulary, record through
``add_media_usage``, and aggregate via ``aggregate_media_usage_by_model``.
Both write into the same ``TokenUsage.details`` list, discriminated by each
row's ``type``, so existing persistence and quota paths carry media rows with
no schema change.
"""

import contextvars
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Sentinel: "argument not supplied", distinct from any value a caller could pass.
_ABSENT = object()
_MAX_OPTIONAL_MEDIA_TOKENS = 1_000_000_000


class MediaUnit(str, Enum):
    """Billable dimension of a non-LLM media call.

    One unit per modality, chosen so a given (model, call_type) always reports
    the same unit regardless of how complete the provider's response was — a
    price table keyed on (model, unit) is only usable if the unit is stable.
    ``REQUESTS`` means exactly one provider call and always carries
    ``quantity=1``; use it only when the modality genuinely has no finer
    billable dimension, never as a degraded fallback for a missing measurement.
    """

    IMAGES = "images"
    SECONDS = "seconds"
    CHARACTERS = "characters"
    TEXTS = "texts"
    REQUESTS = "requests"


class MediaCallType(str, Enum):
    """Modality/operation that produced a media usage entry.

    Each member carries the unit it bills in, reachable as ``.unit``. That makes
    a wrong (unit, modality) pair unrepresentable rather than merely rejected:
    the unit is a property of the modality, never of the response, so a
    duration-billed call whose length is unknown records ``seconds`` with
    ``quantity=0`` rather than degrading to ``requests``. A ``(model, unit)``
    price table is unusable if one modality can report two units.

    Stating that rule in docstrings was tried and did not hold — an earlier
    revision of this work had three docstrings asserting it and ten call sites
    in its own tests violating it. Deriving the unit removes the opportunity.
    """

    # Declared so the payload set in __new__ is a typed attribute rather than
    # one mypy has to infer through the enum metaclass.
    _unit: "MediaUnit"

    def __new__(cls, value: str, unit: "MediaUnit") -> "MediaCallType":
        # str.__new__ so the member stays a real str: `.value`, equality with a
        # plain string, JSON serialisation and dict-key use are all unchanged.
        member = str.__new__(cls, value)
        member._value_ = value
        member._unit = unit
        return member

    @property
    def unit(self) -> "MediaUnit":
        """The billable dimension this modality reports in."""
        return self._unit

    GENERATE_IMAGE = ("generate_image", MediaUnit.IMAGES)
    EDIT_IMAGE = ("edit_image", MediaUnit.IMAGES)
    VIDEO = ("video", MediaUnit.SECONDS)
    TTS = ("tts", MediaUnit.CHARACTERS)
    ASR = ("asr", MediaUnit.SECONDS)
    MUSIC = ("music", MediaUnit.SECONDS)
    SOUND_EFFECT = ("sound_effect", MediaUnit.SECONDS)
    EMBEDDING = ("embedding", MediaUnit.TEXTS)
    RERANK = ("rerank", MediaUnit.REQUESTS)
    # Platform-metered requests with nothing finer to bill than the call
    # itself: one successful search against a search provider's key, and one
    # request Composio accepted on the platform's grant. A connector tool call
    # can make several such requests, so a ``composio`` call is metered per
    # request and the connector reports its count in the MCP result ``_meta``.
    WEB_SEARCH = ("web_search", MediaUnit.REQUESTS)
    COMPOSIO = ("composio", MediaUnit.REQUESTS)


_MEDIA_CALL_TYPE_VALUES = frozenset(member.value for member in MediaCallType)


def _validated_media_call_type(call_type: "MediaCallType | str | None") -> str:
    """Normalise ``call_type`` to a known :class:`MediaCallType` value.

    Empty is allowed: ``call_type`` is optional metadata rather than a billing
    dimension on its own, and omitting it is a legitimate caller choice.
    """
    if call_type is None:
        return ""
    value = call_type.value if isinstance(call_type, MediaCallType) else str(call_type)
    if value and value not in _MEDIA_CALL_TYPE_VALUES:
        raise ValueError(
            f"Unknown media call type {value!r}; expected one of "
            f"{sorted(_MEDIA_CALL_TYPE_VALUES)}"
        )
    return value


@dataclass
class TokenUsage:
    """Token usage statistics for a task or operation.

    Attributes:
        input_tokens: Number of tokens in prompts sent to LLM
        output_tokens: Number of tokens generated by LLM
        llm_calls: Number of LLM API calls made
        tool_errors: Number of tool invocations that ended in a tool error
        details: Detailed breakdown by model/call type
    """

    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    # Keyword-only: callers construct TokenUsage positionally as
    # (input, output, llm_calls, tool_calls, details), so a new positional
    # field here would silently receive their details list.
    tool_errors: int = field(default=0, kw_only=True)
    details: List[Dict] = field(default_factory=list)

    @property
    def media_calls(self) -> int:
        """Number of media rows, derived rather than stored.

        Mirrors ``total_tokens``. A stored counter has to be threaded through
        every constructor, copy and seed path — ``TaskTracker`` has three — and
        an earlier revision of this work dropped it in exactly those places,
        reporting 0 while the rows survived. There is no DB column for it, so
        deriving it makes that class of drift impossible.
        """
        return sum(
            1
            for item in self.details
            if isinstance(item, dict) and item.get("type") == "media"
        )

    @property
    def total_tokens(self) -> int:
        """Total tokens used (input + output)."""
        return self.input_tokens + self.output_tokens

    def add_input_tokens(
        self,
        tokens: int,
        model: str = "",
        call_type: str = "",
        model_id: str = "",
        cached_tokens: int = 0,
        cache_write_tokens: int = 0,
    ) -> None:
        """Add input tokens from a prompt.

        ``cached_tokens`` is the subset of ``tokens`` served from the provider's
        prompt cache (usually billed cheaper); 0 when unknown/unsupported.
        ``cache_write_tokens`` is the subset of ``tokens`` written to the cache
        this call (Claude bills these at a premium); 0 when unknown.
        """
        self.input_tokens += tokens
        if model or call_type:
            self.details.append(
                {
                    "type": "input",
                    "tokens": tokens,
                    "cached_tokens": cached_tokens,
                    "cache_write_tokens": cache_write_tokens,
                    "model": model,
                    "model_id": model_id,
                    "call_type": call_type,
                }
            )

    def add_output_tokens(
        self, tokens: int, model: str = "", call_type: str = "", model_id: str = ""
    ) -> None:
        """Add output tokens from a completion."""
        self.output_tokens += tokens
        if model or call_type:
            self.details.append(
                {
                    "type": "output",
                    "tokens": tokens,
                    "model": model,
                    "model_id": model_id,
                    "call_type": call_type,
                }
            )

    def record_media_call(
        self,
        call_type: "MediaCallType | str",
        quantity: float,
        model: str = "",
        model_id: str = "",
        input_tokens: int = 0,
        output_tokens: int = 0,
        resolution: str = "",
        tokens_estimated: bool = False,
        provider_text_input_tokens: Any = _ABSENT,
        provider_image_input_tokens: Any = _ABSENT,
        provider_billed_units: Any = _ABSENT,
        input_has_video: Any = _ABSENT,
    ) -> None:
        """Append one media detail row. The only media write path.

        There is no counter to keep in step: ``media_calls`` is derived from
        these rows, so the call count and the per-model breakdown are two
        readings of the same list and cannot drift apart.

        The unit is not a parameter — it is derived from ``call_type``, so a
        mismatched pair cannot be expressed. ``call_type`` is required for the
        same reason: without it there is nothing to derive from.

        **Not thread-safe.** ``TokenUsage`` has no lock, for its pre-existing
        ``tool_calls`` and token counters either. A concurrent reader gets a
        non-snapshot view of ``details`` — it may see a partially built list, so
        a derived count can disagree with a separately taken reading of the same
        list. Callers wanting a stable view should snapshot (``details.copy()``)
        before reading. Locking a class used well beyond media billing is
        tracked in #1526, out of scope here.
        """
        call_type_value = _validated_media_call_type(call_type)
        unit_value = MediaCallType(call_type_value).unit.value  # type: ignore[call-arg]
        # Coerced here rather than only in the module-level ``add_media_usage``:
        # this is the actual write boundary, so a caller holding a TokenUsage
        # gets the same guarantees instead of persisting a boolean, negative or
        # non-finite quantity that cannot be repaired once written.
        #
        # The raw value is kept only to name what the caller actually passed in
        # the REQUESTS error below; no layer above coerces first.
        raw_quantity = quantity
        quantity = _coerce_float(quantity)
        # REQUESTS means exactly one provider call, so its quantity is not a
        # free variable. Letting 0/0.5/2 through would make the billable
        # quantity disagree with the media_calls / aggregate `calls` count
        # derived from the same row, so quota and pricing would read different
        # numbers off one record. Raised rather than clamped: a caller passing
        # something else has a real bug and silently rewriting it hides that.
        # Rejecting before any mutation means a bad call leaves no state at
        # all — no row, and so nothing for media_calls to derive from.
        # Producers route through
        # ``media_usage.record_media_usage``, which swallows this so an
        # accounting bug still cannot break the user's media call.
        if unit_value == MediaUnit.REQUESTS.value and quantity != 1.0:
            raise ValueError(
                f"MediaUnit.REQUESTS means exactly one call, so quantity must "
                f"be 1; got {raw_quantity!r}"
            )
        # max(0, ...) at the media boundary only: _coerce_int itself must keep
        # returning negatives, because add_token_usage does `if input_tokens:`
        # and flooring there would flip a real negative from "added" to
        # "silently skipped" on the live LLM path.
        # Booleans first: _coerce_int(True) is 1, so a provider returning a
        # JSON boolean for a token count would bill one token. `quantity`
        # already rejects bools, and a boundary that accepts them for tokens
        # while rejecting them for quantity is inconsistent. Not fixed inside
        # _coerce_int -- its bool handling is pre-existing and deliberate on the
        # LLM path.
        input_tokens = max(0, _coerce_media_tokens(input_tokens))
        output_tokens = max(0, _coerce_media_tokens(output_tokens))
        detail = {
            "type": "media",
            "unit": unit_value,
            "quantity": quantity,
            "provider_tokens": input_tokens + output_tokens,
            "provider_input_tokens": input_tokens,
            "provider_output_tokens": output_tokens,
            # `is True`, not bool(...): the aggregator tests this for
            # truthiness, so a provider string would mark the group
            # estimated and real measured usage would go unbilled. bool()
            # fixes the stored *type* but not that: bool("no") is True.
            # Only a genuine True means estimated; anything else is treated
            # as provider-reported, which is the safe default because
            # billing refuses to price estimates.
            "tokens_estimated": tokens_estimated is True,
            # Stripped here, the only media write path: the aggregate strips
            # when grouping, so an unstripped raw row would disagree with
            # the rollup's view of it and miss a price-table join.
            "model": model.strip() if isinstance(model, str) else model,
            "model_id": (model_id.strip() if isinstance(model_id, str) else model_id),
            "call_type": call_type_value,
            # Stripped for the same reason as model/model_id above: it is
            # part of the aggregate key, so ' 1K ' and '1K' would bill as
            # two separate line items for one resolution tier.
            "resolution": (
                resolution.strip() if isinstance(resolution, str) else resolution
            ),
        }
        # Modality splits are optional metadata. Missing or malformed means
        # "unknown", which must remain distinguishable from a provider's
        # explicit zero; consequently invalid values omit the key rather than
        # being coerced to 0 like the backwards-compatible aggregate fields.
        for key, value in (
            ("provider_text_input_tokens", provider_text_input_tokens),
            ("provider_image_input_tokens", provider_image_input_tokens),
        ):
            optional_tokens = _coerce_optional_media_tokens(value)
            if optional_tokens is not None:
                detail[key] = optional_tokens
        # The provider's own count of what it charged, in its own billing
        # unit (ElevenLabs reports credits per request). Kept beside
        # `quantity`, never in place of it: `quantity` is always in the
        # modality's declared unit, so the price table keeps one meaning per
        # (model, unit), and a consumer can price either. Same optional rule
        # as the modality splits: absent stays absent, an explicit 0 is kept.
        billed_units = _coerce_optional_media_tokens(provider_billed_units)
        if billed_units is not None:
            detail["provider_billed_units"] = billed_units
        # Whether the request sent to the provider contained a video. Some
        # vendors charge a different per-token rate for such a request, and
        # the token count alone cannot tell the two apart. Only a real bool is
        # kept: absent or malformed stays absent, meaning "unknown", so no
        # producer that does not report it changes shape.
        if isinstance(input_has_video, bool):
            detail["input_has_video"] = input_has_video
        self.details.append(detail)

    def increment_llm_calls(self) -> None:
        """Increment the LLM call counter."""
        self.llm_calls += 1

    def increment_tool_calls(self, count: int = 1) -> None:
        """Increment the tool-call counter (one per tool invocation)."""
        self.tool_calls += count

    def increment_tool_errors(self, count: int = 1) -> None:
        """Increment the tool-error counter (one per failed tool invocation)."""
        self.tool_errors += count

    def merge(self, other: "TokenUsage") -> None:
        """Merge another TokenUsage into this one."""
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.llm_calls += other.llm_calls
        self.tool_calls += other.tool_calls
        self.tool_errors += other.tool_errors
        self.details.extend(other.details)

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "llm_calls": self.llm_calls,
            "media_calls": self.media_calls,
            "tool_calls": self.tool_calls,
            "tool_errors": self.tool_errors,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "TokenUsage":
        """Create from dictionary."""
        return cls(
            input_tokens=data.get("input_tokens", 0),
            output_tokens=data.get("output_tokens", 0),
            llm_calls=data.get("llm_calls", 0),
            tool_calls=data.get("tool_calls", 0),
            tool_errors=data.get("tool_errors", 0),
            # Coerced, not passed through: a persisted `details: null` used to be
            # harmless because media_calls was a stored field, but it is now
            # derived by iterating this list, so a None would raise on every
            # read — including inside to_dict. Non-list shapes get the same
            # treatment; details is append-only downstream and a str/dict here
            # would fail later and further from the cause.
            details=(data["details"] if isinstance(data.get("details"), list) else []),
        )


# ContextVar for thread-local token tracking. Default is None (not a shared
# TokenUsage instance): a single shared default would accumulate forever for
# untracked paths (preview/builder that never call set_token_usage), leaking
# memory. get_token_usage() lazily creates a per-context instance instead.
token_context: contextvars.ContextVar[Optional[TokenUsage]] = contextvars.ContextVar(
    "token_context", default=None
)

# A scoped observer sees provider usage even when a nested call uses its own
# TokenContextManager. It does not change the existing billing counters.
token_usage_observer: contextvars.ContextVar[Callable[[int, int], None] | None] = (
    contextvars.ContextVar("token_usage_observer", default=None)
)


class TokenContextManager:
    """Manager for token context with automatic cleanup.

    Example:
        with TokenContextManager() as manager:
            # LLM calls here will be tracked
            await llm.chat(messages)
        # After exiting, usage can be retrieved
        usage = manager.get_usage()
    """

    def __init__(self, parent_usage: Optional[TokenUsage] = None):
        """Initialize the context manager.

        Args:
            parent_usage: Optional parent TokenUsage to merge into
        """
        self._token_usage = TokenUsage()
        if parent_usage:
            self._token_usage.merge(parent_usage)
        self._previous_token: Optional[TokenUsage] = None

    def __enter__(self) -> "TokenContextManager":
        """Enter the context and start tracking."""
        self._previous_token = token_context.get(None)
        token_context.set(self._token_usage)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Exit the context and restore the previous state.

        Restores whatever was there before (``None`` when nothing was set), so
        leaving a manager block doesn't reintroduce a lingering shared
        TokenUsage instance — matching the None default on the ContextVar.
        """
        token_context.set(self._previous_token)

    def get_usage(self) -> TokenUsage:
        """Get the current token usage."""
        return self._token_usage

    def add_input_tokens(
        self, tokens: int, model: str = "", call_type: str = ""
    ) -> None:
        """Add input tokens (convenience method)."""
        self._token_usage.add_input_tokens(tokens, model, call_type)

    def add_output_tokens(
        self, tokens: int, model: str = "", call_type: str = ""
    ) -> None:
        """Add output tokens (convenience method)."""
        self._token_usage.add_output_tokens(tokens, model, call_type)


# Global functions for easier access


class _UnboundTokenUsage(TokenUsage):
    """The usage :func:`get_token_usage` binds when nothing else has.

    Trackers and usage scopes bind a ``TokenUsage`` of their own, so rows
    recorded here have nothing set up to report them; the type lets a metered
    row say so.
    """


def get_token_usage() -> TokenUsage:
    """Get the current token usage, lazily creating a per-context instance."""
    usage = token_context.get()
    if usage is None:
        usage = _UnboundTokenUsage()
        token_context.set(usage)
    return usage


def _coerce_int(value: Any) -> int:
    """Best-effort int; 0 if the value isn't a usable number (e.g. None/mock)."""
    if isinstance(value, bool):
        return int(value)
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        # OverflowError, not just TypeError/ValueError: int(float("inf")) raises
        # it, and this runs inside the media write path where an uncaught raise
        # propagates out and the error-swallowing wrapper drops the entire
        # billing row — losing a call that did happen, to salvage one bad field.
        # Image providers pass prompt_tokens straight from provider JSON, so a
        # malformed payload reaches here unfiltered.
        #
        # None/absent is expected (provider omitted the field) — stay quiet.
        # A present-but-malformed value signals a provider-adapter bug worth
        # surfacing rather than silently billing it as zero.
        if value is not None:
            logger.warning("Discarding non-numeric token count: %r", value)
        return 0


def _coerce_media_tokens(value: Any) -> int:
    """``_coerce_int`` for the media boundary, where booleans are not counts.

    ``_coerce_int(True)`` is ``1`` because ``bool`` is an ``int`` subclass, and
    that is intentional on the LLM path. A provider handing back a JSON boolean
    for a media token count is malformed metadata, not a count of one, and
    ``quantity`` at this same boundary already rejects booleans.
    """
    if isinstance(value, bool):
        return 0
    return _coerce_int(value)


def _coerce_float(value: Any) -> float:
    """A finite, non-negative float; 0.0 if the value isn't a usable quantity.

    Media quantities can be fractional (e.g. audio seconds), so quantity uses
    this rather than ``_coerce_int``.

    Rejects what a billable quantity can never be, because this is the last
    boundary before the value is persisted and it cannot be repaired
    afterwards:

    * ``bool`` — ``True``/``False`` are almost certainly a caller bug, not a
      quantity of 1 or 0.
    * negatives — no modality can consume a negative amount, and a negative
      would subtract from a bill.
    * ``NaN``/``inf`` — these are not JSON-serialisable, so they would produce
      literal ``NaN``/``Infinity`` tokens in the persisted task and quota
      details that strict parsers reject.

    A rejected value records 0.0, matching the "call happened but is
    unmeasured" convention rather than dropping the record entirely.
    """
    if isinstance(value, bool):
        logger.warning("Discarding boolean media quantity: %r", value)
        return 0.0
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        # OverflowError, not just TypeError/ValueError: float(10**400) raises it,
        # and an uncaught raise here would propagate out and drop the whole
        # billing row — the opposite of this function's reject-to-0.0 contract.
        # _coerce_int already catches it; these two must stay in step.
        if value is not None:
            logger.warning("Discarding non-numeric media quantity: %r", value)
        return 0.0
    if not math.isfinite(result):
        logger.warning("Discarding non-finite media quantity: %r", value)
        return 0.0
    if result < 0:
        logger.warning("Discarding negative media quantity: %r", value)
        return 0.0
    return result


def _coerce_optional_media_tokens(value: Any) -> Optional[int]:
    """A non-negative token count, or ``None`` when unavailable/invalid.

    Unlike the established aggregate media-token fields, optional modality
    splits cannot fold bad input to zero: zero is a meaningful provider report
    while absence means the provider supplied no usable split.
    """
    if value is _ABSENT or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 0 <= value <= _MAX_OPTIONAL_MEDIA_TOKENS else None
    if isinstance(value, (str, bytes, bytearray)):
        try:
            text = value.decode() if isinstance(value, (bytes, bytearray)) else value
            result = int(text.strip())
        except (TypeError, ValueError, UnicodeDecodeError):
            return None
        return result if 0 <= result <= _MAX_OPTIONAL_MEDIA_TOKENS else None
    if isinstance(value, float):
        if (
            not math.isfinite(value)
            or value < 0
            or value > _MAX_OPTIONAL_MEDIA_TOKENS
            or not value.is_integer()
        ):
            return None
        return int(value)
    try:
        result = int(value)
        if not bool(value == result):
            return None
    except Exception:  # noqa: BLE001
        return None
    return result if 0 <= result <= _MAX_OPTIONAL_MEDIA_TOKENS else None


def _usage_field(usage: Any, name: str) -> Any:
    """Read a field from a provider usage payload (SDK object or plain dict)."""
    if isinstance(usage, dict):
        return usage.get(name)
    return getattr(usage, name, None)


def extract_cached_input_tokens(usage: Any) -> int:
    """Prompt-cache-hit input tokens from an OpenAI-style usage payload.

    Handles both attribute-style SDK objects and plain dicts (streaming chunks
    often arrive as dicts). DeepSeek reports ``prompt_cache_hit_tokens``;
    OpenAI/DashScope/Zhipu report ``prompt_tokens_details.cached_tokens``.
    Returns 0 when unavailable.
    """
    return reported_cached_input_tokens(usage) or 0


def reported_cached_input_tokens(usage: Any) -> int | None:
    """Keep an observed zero distinct from a missing counter in stream usage."""
    hit = _usage_field(usage, "prompt_cache_hit_tokens")
    value = _coerce_int(hit)
    if value > 0:
        return value
    # Some proxies default the top-level field to zero even on a hit.
    details = _usage_field(usage, "prompt_tokens_details")
    cached = _usage_field(details, "cached_tokens")
    value = _coerce_int(cached)
    if value > 0:
        return value
    if any(type(n) is int and n == 0 for n in (hit, cached)):
        return 0
    return None


def aggregate_token_usage_by_model(details: Any) -> List[Dict[str, Any]]:
    """Aggregate persisted token detail entries by the actual model used.

    ``model_id`` is preferred as the identity because different configured
    models can share a provider-facing name. A legacy name-only group is
    merged into an id-backed group only when that name identifies exactly one
    configured model. Entries without either an id or name are retained as an
    unattributed group rather than silently dropping tokens from the breakdown.
    """
    if not isinstance(details, list):
        return []

    grouped: Dict[tuple[str, str], Dict[str, Any]] = {}
    for detail in details:
        if not isinstance(detail, dict):
            continue
        token_type = detail.get("type")
        if token_type not in {"input", "output"}:
            continue
        tokens = max(0, _coerce_int(detail.get("tokens")))
        if tokens == 0:
            continue

        raw_model_id = detail.get("model_id")
        raw_model_name = detail.get("model")
        model_id = raw_model_id.strip() if isinstance(raw_model_id, str) else ""
        model_name = raw_model_name.strip() if isinstance(raw_model_name, str) else ""
        key = ("id", model_id) if model_id else ("name", model_name)
        if not model_id and not model_name:
            key = ("unknown", "")

        aggregate = grouped.setdefault(
            key,
            {
                "model_id": model_id,
                "model_name": model_name,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "cached_input_tokens": 0,
                "cache_write_input_tokens": 0,
            },
        )
        # Some legacy adapters only stamped the name on one of the pair.
        if not aggregate["model_name"] and model_name:
            aggregate["model_name"] = model_name
        aggregate[f"{token_type}_tokens"] += tokens
        aggregate["total_tokens"] += tokens
        if token_type == "input":
            # Legacy entries predate cache tracking; clamp to the entry's
            # own input tokens so malformed data can't exceed the total.
            cached = min(tokens, max(0, _coerce_int(detail.get("cached_tokens"))))
            cache_write = min(
                tokens, max(0, _coerce_int(detail.get("cache_write_tokens")))
            )
            aggregate["cached_input_tokens"] += cached
            aggregate["cache_write_input_tokens"] += cache_write

    id_keys_by_name: Dict[str, List[tuple[str, str]]] = {}
    for key, aggregate in grouped.items():
        if key[0] == "id" and aggregate["model_name"]:
            id_keys_by_name.setdefault(aggregate["model_name"], []).append(key)

    for key, aggregate in list(grouped.items()):
        if key[0] != "name":
            continue
        matching_id_keys = id_keys_by_name.get(aggregate["model_name"], [])
        if len(matching_id_keys) != 1:
            continue
        target = grouped[matching_id_keys[0]]
        target["input_tokens"] += aggregate["input_tokens"]
        target["output_tokens"] += aggregate["output_tokens"]
        target["total_tokens"] += aggregate["total_tokens"]
        target["cached_input_tokens"] += aggregate["cached_input_tokens"]
        target["cache_write_input_tokens"] += aggregate["cache_write_input_tokens"]
        del grouped[key]

    sorted_groups = sorted(
        grouped.values(),
        key=lambda item: (
            -item["total_tokens"],
            item["model_name"].casefold(),
            item["model_id"].casefold(),
        ),
    )
    return [
        {
            "model_id": item["model_id"],
            "model_name": item["model_name"],
            "input_tokens": item["input_tokens"],
            "output_tokens": item["output_tokens"],
            "cached_input_tokens": item["cached_input_tokens"],
            "cache_write_input_tokens": item["cache_write_input_tokens"],
        }
        for item in sorted_groups
    ]


def add_token_usage(
    input_tokens: int = 0,
    output_tokens: int = 0,
    model: str = "",
    call_type: str = "",
    model_id: str = "",
    cached_input_tokens: int = 0,
    cache_write_input_tokens: int = 0,
) -> None:
    """Add token usage to the current context.

    Args:
        input_tokens: Number of input tokens
        output_tokens: Number of output tokens
        model: Model name for tracking
        call_type: Type of call (chat, stream_chat, vision_chat, etc.)
        model_id: Unique model id (disambiguates identically-named models)
        cached_input_tokens: Subset of input_tokens served from prompt cache
        cache_write_input_tokens: Subset of input_tokens written to the cache
    """
    # Coerce defensively: a provider/response that yields a non-int token count
    # (or a mock in tests) must never crash the LLM call over accounting.
    input_tokens = _coerce_int(input_tokens)
    output_tokens = _coerce_int(output_tokens)
    cached_input_tokens = _coerce_int(cached_input_tokens)
    cache_write_input_tokens = _coerce_int(cache_write_input_tokens)

    usage = get_token_usage()
    if input_tokens or output_tokens:
        # Increment LLM call counter for each API call
        usage.increment_llm_calls()
    if input_tokens:
        usage.add_input_tokens(
            input_tokens,
            model,
            call_type,
            model_id,
            cached_input_tokens,
            cache_write_input_tokens,
        )
    if output_tokens:
        usage.add_output_tokens(output_tokens, model, call_type, model_id)

    observer = token_usage_observer.get()
    if observer is not None:
        observer(input_tokens, output_tokens)

    logger.debug(
        f"Token usage added: input={input_tokens}, output={output_tokens}, "
        f"model={model}, model_id={model_id}, call_type={call_type}, "
        f"total_input={usage.input_tokens}, total_output={usage.output_tokens}, "
        f"total_calls={usage.llm_calls}"
    )


def add_tool_call_usage(count: int = 1) -> None:
    """Record one (or more) tool invocations on the current context."""
    get_token_usage().increment_tool_calls(count)


def add_tool_error_usage(count: int = 1) -> None:
    """Record one (or more) failed tool invocations on the current context."""
    get_token_usage().increment_tool_errors(count)


def reset_token_usage() -> TokenUsage:
    """Reset and return the current token usage."""
    new_usage = TokenUsage()
    token_context.set(new_usage)
    return new_usage


def set_token_usage(usage: TokenUsage) -> TokenUsage:
    token_context.set(usage)
    return usage


def call_with_own_usage(
    fn: Callable[[Any], Any], arg: Any
) -> tuple[TokenUsage, Any, Optional[BaseException]]:
    """Run ``fn(arg)`` recording into a fresh ``TokenUsage`` of its own.

    For work submitted to a thread pool, which does not carry the caller's
    context: the worker records into this private usage, and the caller merges
    it into its own on its own thread (``get_token_usage().merge(usage)``), so
    no ``TokenUsage`` is ever appended to from two threads. Runs in a copied
    context, leaving the pool thread's own context untouched for whatever
    task reuses it next.

    Returns ``(usage, result, error)``. The error is returned rather than
    raised so the caller can merge the usage first -- calls the provider
    billed before the failure still count.
    """
    usage = TokenUsage()

    def _run() -> Any:
        token_context.set(usage)
        return fn(arg)

    try:
        return usage, contextvars.copy_context().run(_run), None
    except Exception as e:  # noqa: BLE001
        return usage, None, e


def get_and_reset_token_usage() -> TokenUsage:
    """Get current usage and reset the context."""
    usage = get_token_usage()
    reset_token_usage()
    return usage


def estimate_media_tokens(text: Any) -> int:
    """Language-aware token estimate for providers that report no usage.

    CJK characters are roughly one token each, while Latin script averages
    about four characters per token; a flat chars/4 heuristic therefore
    undercounts Chinese text by close to 4x. Accepts a string or an iterable of
    strings and ignores anything else, so a malformed input can never raise in
    an accounting path. Callers must pass ``tokens_estimated=True`` alongside
    the result so billing can tell this apart from a measured count.
    """
    if isinstance(text, str):
        items: List[str] = [text]
    else:
        # Any iterable of strings, including generators: the docstring promises
        # that, and an embedding producer passing a generator would otherwise
        # silently estimate 0 tokens for a real batch. Non-iterables and
        # non-string members are ignored rather than raising, since this runs in
        # an accounting path.
        try:
            items = [item for item in text if isinstance(item, str)]
        except Exception as e:  # noqa: BLE001
            # Not just TypeError: a custom iterable's __iter__/__next__ can
            # raise anything, and this runs in an accounting path whose
            # documented contract is that malformed input never breaks the call
            # being measured. Estimate 0 and say so.
            logger.warning("Token estimation failed for %r: %s", type(text), e)
            return 0

    cjk = 0
    other = 0
    for item in items:
        for char in item:
            # CJK Unified Ideographs, Japanese kana, and Hangul syllables —
            # all roughly one token per character.
            code = ord(char)
            if (
                0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
                or 0x3400 <= code <= 0x4DBF  # CJK Ext-A
                or 0x3000 <= code <= 0x303F  # CJK punctuation (、。「」etc.)
                or 0x3040 <= code <= 0x30FF  # Japanese kana
                or 0xAC00 <= code <= 0xD7AF  # Hangul syllables
                or 0x3100 <= code <= 0x312F  # Bopomofo
                or 0xF900 <= code <= 0xFAFF  # CJK Compatibility Ideographs
                or 0xFF5F <= code <= 0xFFEF  # Halfwidth/fullwidth forms
                # U+FF01-FF5E is fullwidth ASCII, which mixes two rates in one
                # block: fullwidth *letters and digits* tokenize like Latin
                # (billing "ＡＢＣＤ" per character over-counts ~4x), while
                # fullwidth *punctuation* like （）：！ appears in CJK text and
                # tokenizes per character. Split on the character itself rather
                # than on the block.
                or (0xFF01 <= code <= 0xFF5E and not char.isalnum())
            ):
                cjk += 1
            else:
                other += 1
    # Round up rather than truncate: `other // 4` alone estimates zero for any
    # 1-3 character Latin string, so short non-empty text would bill nothing.
    # A non-empty input must never estimate 0 tokens.
    latin_tokens = -(-other // 4)  # ceil division
    return cjk + latin_tokens


def aggregate_media_usage_by_model(details: Any) -> List[Dict[str, Any]]:
    """Aggregate ``type:"media"`` detail entries by model/unit/call_type/resolution.

    Companion to :func:`aggregate_token_usage_by_model`, which only keeps
    input/output token entries. Media entries are billed per non-token unit
    (images, seconds, ...), so they are grouped separately by their unit and
    modality rather than summed into a single token total. Resolution is part of
    the key because an image model's price varies by resolution, so different
    resolutions of the same model surface as separate billable line items.
    Returns one entry per (model, unit, call_type, resolution) combination with
    the summed quantity, call count and provider-reported tokens. A group is
    marked ``tokens_estimated`` when any entry in it carried estimated tokens,
    so a consumer never prices a mixed group as if it were measured.
    Provider input-modality splits are emitted only when every row in a group
    carries both valid fields; otherwise known subtotals stay hidden rather
    than being presented as complete coverage of a legacy/unknown row.
    ``provider_billed_units`` follows the same rule.

    Pass a list you own. This iterates ``details`` directly, so handing in a
    live ``TokenUsage.details`` that another thread is appending to yields a
    non-snapshot view: unlike dicts and sets, a list raises nothing here, it
    just keeps handing out elements as they arrive, so the aggregate silently
    reflects a moving list rather than any single point in time. Pass
    ``details.copy()``, or a value read from the DB column as the API path does.
    """
    if not isinstance(details, list):
        return []

    grouped: Dict[tuple[str, str, str, str], Dict[str, Any]] = {}
    for detail in details:
        if not isinstance(detail, dict):
            continue
        if detail.get("type") != "media":
            continue
        quantity = max(0.0, _coerce_float(detail.get("quantity")))
        # Zero-quantity entries are deliberately KEPT. Unlike a zero-token LLM
        # entry, a zero-quantity media entry is meaningful: the duration-billed
        # tools record quantity=0 precisely to say "this provider call happened
        # but its size is unknown" (an async video with no duration yet).
        # Dropping it would hide the whole media popover and report
        # media_calls=0 for a task that really did make billable calls.
        tokens = max(0, _coerce_int(detail.get("provider_tokens")))

        raw_model_id = detail.get("model_id")
        raw_model_name = detail.get("model")
        raw_unit = detail.get("unit")
        raw_call_type = detail.get("call_type")
        raw_resolution = detail.get("resolution")
        model_id = raw_model_id.strip() if isinstance(raw_model_id, str) else ""
        model_name = raw_model_name.strip() if isinstance(raw_model_name, str) else ""
        unit = raw_unit if isinstance(raw_unit, str) else ""
        call_type = raw_call_type if isinstance(raw_call_type, str) else ""
        resolution = raw_resolution if isinstance(raw_resolution, str) else ""
        # model_id is redundant in the key: it equals identity when set, and is
        # constant "" otherwise.
        identity = model_id or model_name
        key = (identity, unit, call_type, resolution)

        aggregate = grouped.setdefault(
            key,
            {
                "model_id": model_id,
                "model_name": model_name,
                "unit": unit,
                "call_type": call_type,
                "resolution": resolution,
                "quantity": 0.0,
                "calls": 0,
                "provider_tokens": 0,
                "tokens_estimated": False,
                "_provider_input_modality_complete": True,
                "_provider_billed_units_complete": True,
            },
        )
        if not aggregate["model_name"] and model_name:
            aggregate["model_name"] = model_name
        if not aggregate["model_id"] and model_id:
            aggregate["model_id"] = model_id
        aggregate["quantity"] += quantity
        aggregate["calls"] += 1
        aggregate["provider_tokens"] += tokens
        modality_values: list[int] = []
        for token_field in (
            "provider_text_input_tokens",
            "provider_image_input_tokens",
        ):
            modality_tokens = (
                _coerce_optional_media_tokens(detail.get(token_field))
                if token_field in detail
                else None
            )
            if modality_tokens is None:
                aggregate["_provider_input_modality_complete"] = False
                break
            modality_values.append(modality_tokens)
        if len(modality_values) == 2:
            aggregate["provider_text_input_tokens"] = (
                aggregate.get("provider_text_input_tokens", 0) + modality_values[0]
            )
            aggregate["provider_image_input_tokens"] = (
                aggregate.get("provider_image_input_tokens", 0) + modality_values[1]
            )
        billed_units = (
            _coerce_optional_media_tokens(detail.get("provider_billed_units"))
            if "provider_billed_units" in detail
            else None
        )
        if billed_units is None:
            aggregate["_provider_billed_units_complete"] = False
        else:
            aggregate["provider_billed_units"] = (
                aggregate.get("provider_billed_units", 0) + billed_units
            )
        if detail.get("tokens_estimated"):
            aggregate["tokens_estimated"] = True

    for aggregate in grouped.values():
        complete = aggregate.pop("_provider_input_modality_complete")
        if not complete:
            aggregate.pop("provider_text_input_tokens", None)
            aggregate.pop("provider_image_input_tokens", None)
        # A partial sum would read as the provider's full charge for the
        # group while some of its calls reported nothing, so it is withheld.
        if not aggregate.pop("_provider_billed_units_complete"):
            aggregate.pop("provider_billed_units", None)

    return sorted(
        grouped.values(),
        key=lambda item: (
            -item["quantity"],
            str(item["model_name"]).casefold(),
            str(item["unit"]).casefold(),
            str(item["call_type"]).casefold(),
            str(item["resolution"]).casefold(),
        ),
    )


def add_media_usage(
    call_type: "MediaCallType | str",
    quantity: float,
    model: str = "",
    model_id: str = "",
    input_tokens: int = 0,
    output_tokens: int = 0,
    resolution: str = "",
    tokens_estimated: bool = False,
    provider_text_input_tokens: Any = _ABSENT,
    provider_image_input_tokens: Any = _ABSENT,
    provider_billed_units: Any = _ABSENT,
    input_has_video: Any = _ABSENT,
) -> None:
    """Record non-LLM media model usage on the current context.

    Mirrors ``add_token_usage`` for image/video/tts/asr/embedding/rerank and any
    other non-chat modality. The resulting ``type:"media"`` detail entry flows
    through the same ``TokenUsage.details`` list into DB persistence and the
    quota ``delta_details`` contract, so callers need only this one call.

    Args:
        call_type: Modality/operation; see :class:`MediaCallType`. Required, and
            the billable unit is derived from it, so a mismatched (unit,
            modality) pair cannot be expressed.
        quantity: Amount of the derived unit consumed (may be fractional, e.g.
            seconds). Always 1 when the unit is ``MediaUnit.REQUESTS``.
        model: Model name for tracking.
        model_id: Unique model id (disambiguates identically-named models).
        input_tokens: Provider-reported input tokens; 0 if none.
        output_tokens: Provider-reported output tokens; 0 if none.
        resolution: Size tier ("1K"/"2K"/"4K" or "1024x1024") for image models
            whose price varies by resolution; "" when not applicable.
            Token-reporting providers (Gemini / OpenAI gpt-image) also fill
            input/output_tokens, recorded as raw ``provider_tokens`` for a
            future consumer. Deliberately NOT claimed as a pricing rule:
            nothing here expresses or enforces "price by tokens instead of by
            unit", the row schema carries no such discriminator, and the
            aggregate groups purely by (model, unit, call_type, resolution).
            Defining that precedence is tracked in #1461.
        tokens_estimated: True when the token counts are a local heuristic
            rather than provider-reported, so billing can refuse to price them.
        provider_text_input_tokens: Provider-reported text portion of input
            tokens. Omitted when unavailable; an explicit 0 is preserved.
        provider_image_input_tokens: Provider-reported image portion of input
            tokens. Omitted when unavailable; an explicit 0 is preserved.
        provider_billed_units: The provider's own report of what it charged,
            in its own billing unit (e.g. ElevenLabs credits). Recorded beside
            ``quantity``, which stays in the modality's unit. Omitted when
            unavailable; an explicit 0 is preserved.
        input_has_video: Whether the request sent to the provider contained a
            video. Kept only when it is a bool; omitted otherwise, which means
            unknown.

    Raises:
        ValueError: If ``call_type`` is not a known :class:`MediaCallType`
            value, or if its unit is ``MediaUnit.REQUESTS`` and ``quantity`` is
            not exactly 1. Both are rejected before any mutation, so a bad call
            leaves no state behind. Producers route through
            ``media_usage.record_media_usage``, which swallows both so an
            accounting bug can never break the underlying media call.
    """
    # No pre-coercion here: record_media_call coerces at the write boundary, and
    # forwarding the caller's raw value lets it report what was actually passed
    # in the REQUESTS error message.
    usage = get_token_usage()
    usage.record_media_call(
        call_type=call_type,
        quantity=quantity,
        model=model,
        model_id=model_id,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        provider_text_input_tokens=provider_text_input_tokens,
        provider_image_input_tokens=provider_image_input_tokens,
        provider_billed_units=provider_billed_units,
        input_has_video=input_has_video,
        resolution=resolution,
        tokens_estimated=tokens_estimated,
    )
    if isinstance(usage, _UnboundTokenUsage):
        logger.debug(
            "%s usage recorded with no tracker or usage scope bound to report it",
            call_type,
        )
