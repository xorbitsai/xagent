from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Coroutine, Mapping
from contextlib import asynccontextmanager, nullcontext, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Callable, cast
from uuid import NAMESPACE_URL, uuid4, uuid5

from ...config import COMPACT_THRESHOLD_DEFAULT
from ..agent.prompt_composition import (
    PROMPT_COMPOSITION_KEY,
    build_prompt_composition,
    call_kind_from_metadata,
)
from ..agent.result_card import RESULT_CARD_DISPLAY, RESULT_CARD_MESSAGE_TYPE
from ..agent.trace import (
    TraceAction,
    TraceCategory,
    TraceEventType,
    TraceScope,
    normalize_llm_trace_payload,
    trace_handler_timeout,
)
from ..context_materializer import (
    ContextReferenceResolver,
    materialize_llm_kwargs,
    reduce_frames_after_rejection,
)
from ..guardrails.output import (
    BLOCKED_OUTPUT,
    OUTPUT_REVIEW_TIMEOUT_SECONDS,
    UNAVAILABLE_OUTPUT,
    OutputDecision,
    OutputGuardrail,
    ProtectedInteractionError,
    ReviewedOutputStream,
)
from ..inline_file_delivery import InlineFileDelivery, InlineFileStreamGuard
from ..model.chat.basic.base import BaseLLM
from ..model.chat.basic.call_boundary import (
    BUDGET_INSENSITIVE_FAILURE_CODES,
    ProviderCallError,
)
from ..model.chat.cache_lifecycle import AgentCacheSession
from ..model.chat.error import is_context_length_error, retry_on
from ..model.chat.exceptions import (
    LLMContextLengthError,
    LLMToolProtocolError,
    ModelProviderError,
)
from ..model.chat.stream_progress import (
    NO_PAYLOAD_STREAM_FALLBACK,
    STREAM_ABORTED_KEY,
)
from ..model.chat.token_context import extract_cached_input_tokens
from ..model.chat.tool_protocol import TOOL_PROTOCOL_ERROR_KEY
from ..model.chat.types import ChunkType
from ..task_runtime import (
    PREFERRED_INPUT_MODALITIES_METADATA_KEY,
    normalize_input_modalities,
)
from ..tools.user_interaction import (
    WAITING_FOR_USER_STATUS,
    tool_result_waits_for_user,
)
from ..tools.write_class import WRITE_CLASS_VERSION, WriteClass
from . import inference_diagnostics
from .budget import (
    ExecutionBudget,
    active_execution_budget,
    budget_llm_kwargs,
    budget_warning_handler,
)
from .checkpoint import (
    CheckpointPersistenceError,
    ExecutionEventPersistenceError,
    TraceCheckpointStore,
)
from .context.execution import (
    COMPACT_SUMMARY_FALLBACK_BUDGETS,
    COMPACT_THRESHOLD_SOURCE_DEFAULT,
    COMPACT_THRESHOLD_SOURCE_UNKNOWN,
    LLM_COMPACT_CONTEXT_WINDOW_UNKNOWN_KEY,
    LLM_COMPACT_TOKENIZER_UNAVAILABLE_KEY,
    CompactResult,
    ExecutionContext,
    context_checkpoint_gate,
    derive_compact_threshold,
)
from .live_input import LiveInputMailbox, LiveInputResult, LiveUserInput
from .prompt_prefix import PROMPT_PREFIX_KEY, PromptPrefixObserver
from .result import normalize_tool_failure_code, tool_result_succeeded
from .streaming import merge_streamed_tool_call_arguments
from .turn_stop import (
    STOP_CUT_READ_ONLY_MESSAGE,
    STOP_CUT_UNKNOWN_MESSAGE,
    STOP_RECORD_HANDLER_TIMEOUT_SECONDS,
    active_turn_stop_signal,
    read_only_claim,
    stop_requested,
    stopped_tool_wait,
)
from .visualization import (
    VISUALIZATION_DISPLAY,
    VISUALIZATION_MESSAGE_TYPE,
    VISUALIZATION_TOOL_NAME,
    VisualizationSpec,
    VisualizationV1,
    visualization_fallback,
    visualization_metadata,
)

logger = logging.getLogger(__name__)

# Parallel tool tasks inherit their ReAct turn's scope. Sibling DAG steps
# share a runtime and cache session, but must not inherit each other's waits.
_tool_cache_batch: ContextVar[str | None] = ContextVar("tool_cache_batch", default=None)

_VISUALIZATION_SOURCE_KEYS = (
    "tool_attempt_id",
    "assistant_message_id",
    "invocation_id",
    "step_id",
    "dag_step_id",
    "turn_id",
    "tool_call_id",
    "tool_name",
)


def _visualization_identity(message_source: Mapping[str, Any]) -> tuple[str, str]:
    for key in ("tool_attempt_id", "invocation_id"):
        value = message_source.get(key)
        if value and str(value).strip():
            return key, str(value)
    raise ValueError(
        "A visualization message requires a tool attempt or invocation id."
    )


def _visualization_server_id(identity: tuple[str, str]) -> str:
    return str(uuid5(NAMESPACE_URL, json.dumps(["tool-visualization", *identity])))


def _visualization_event_id(identity: tuple[str, str]) -> str:
    return str(
        uuid5(NAMESPACE_URL, json.dumps(["tool-visualization-event", *identity]))
    )


def _is_visualization_tool_call(tool_call: Mapping[str, Any]) -> bool:
    return tool_call.get("name") == VISUALIZATION_TOOL_NAME


# Keys already warned about running compaction without a usable context
# window (see ``warn_once_per_model``). One line per model per process is
# enough to point at the missing column; one per task or per iteration would
# bury it.
_COMPACT_WINDOW_WARNED_MODELS: set[str] = set()

# Roles a model can be warned about; the same model can hold both.
THRESHOLD_WARNING_KEY_PREFIX = "threshold:"
COMPACT_MODEL_WARNING_KEY_PREFIX = "compact:"


def compact_model_key(llm: Any) -> str:
    """Name a model for the once-per-model compaction warnings.

    Prefers the stable ``model_id`` so identically-named rows under two
    providers each get their own warning; falls back to the model name, then
    the class name for test doubles and wrappers that carry neither.
    """
    for attribute in ("model_id", "model_name"):
        value = getattr(llm, attribute, None)
        if isinstance(value, str) and value:
            return value
    return type(llm).__name__


def warn_once_per_model(key: str, message: str, *args: Any) -> None:
    """Log ``message`` at WARNING the first time ``key`` is seen in this process.

    ``key`` should combine the warning's role with ``compact_model_key`` so the
    same model can be reported once as the agent model and once as the compact
    model; the two messages describe different failures.
    """
    if key in _COMPACT_WINDOW_WARNED_MODELS:
        return
    _COMPACT_WINDOW_WARNED_MODELS.add(key)
    logger.warning(message, *args)


def warn_restored_compact_threshold(context: Any, llm: Any) -> None:
    """Re-issue the fallback warning for a context restored from a checkpoint.

    ``AgentRunner`` only resolves the threshold at task start, so a task
    resumed in a fresh process would otherwise run on the default threshold
    with no line in this process's log saying so. Checkpoints written before
    ``threshold_source`` existed restore as ``unknown`` and are warned about
    too, on the same terms, when the live model still has no window.
    """
    compact_config = getattr(context, "compact_config", None)
    if llm is None or compact_config is None:
        return
    # The live model row may have been populated since the checkpoint was
    # written, and a virtual model resolves its window per call; neither is
    # running on the fallback for lack of a window.
    if derive_compact_threshold(getattr(llm, "context_window", None)) is not None:
        return
    if callable(getattr(llm, "prepare_for_call", None)):
        return
    if getattr(compact_config, "threshold_source", None) not in (
        COMPACT_THRESHOLD_SOURCE_DEFAULT,
        COMPACT_THRESHOLD_SOURCE_UNKNOWN,
    ):
        return
    model_key = compact_model_key(llm)
    warn_once_per_model(
        THRESHOLD_WARNING_KEY_PREFIX + model_key,
        "Model %s has no context_window; the resumed task keeps its context "
        "compaction threshold of %s tokens (%s). Set context_window on the "
        "model so new tasks compact at a fraction of its real window instead.",
        model_key,
        getattr(compact_config, "threshold", None),
        COMPACT_THRESHOLD_DEFAULT,
    )


# Fixed final_answer stream close reasons. ReAct's fail() call sites import
# these names directly (react.py already imports this module at module
# scope, so that adds no new dependency edge) instead of writing their own
# copies of the literal text, so there is exactly one place that spells each
# reason and exactly one place that recognizes it for logging.
INTERRUPTED_DURING_LLM_STREAM_REASON = "interrupted during LLM stream"
UNAVAILABLE_TOOL_CALL_RESTORING_TOOLS_REASON = (
    "unavailable tool call, restoring available tools"
)
INVALID_TOOL_PROTOCOL_RETRYING_REASON = "invalid tool protocol, retrying"
DISCARDED_BUNDLED_FINAL_ANSWER_REASON = (
    "discarded an answer that arrived together with tool "
    "calls; answering again once the tools have run"
)
INVALID_TOOL_PROTOCOL_AFTER_RECOVERY_REASON = "invalid tool protocol after recovery"
INVALID_TOOL_PROTOCOL_AFTER_RETRY_REASON = "invalid tool protocol after retry"
NO_DELIVERABLE_FINAL_ANSWER_REASON = "no deliverable final_answer in this batch"

_KNOWN_STREAM_CLOSE_REASONS = frozenset(
    {
        INTERRUPTED_DURING_LLM_STREAM_REASON,
        UNAVAILABLE_TOOL_CALL_RESTORING_TOOLS_REASON,
        INVALID_TOOL_PROTOCOL_RETRYING_REASON,
        DISCARDED_BUNDLED_FINAL_ANSWER_REASON,
        INVALID_TOOL_PROTOCOL_AFTER_RECOVERY_REASON,
        INVALID_TOOL_PROTOCOL_AFTER_RETRY_REASON,
        NO_DELIVERABLE_FINAL_ANSWER_REASON,
    }
)

# react.py's LLMToolProtocolError handler builds this reason as
# f"invalid {exc.code} tool protocol, retrying", where exc.code comes
# straight from the provider's error payload. _normalize_stream_close_reason
# folds it to a fixed shape that keeps exc.code's length, never its text.
_TOOL_PROTOCOL_RETRY_PREFIX = "invalid "
_TOOL_PROTOCOL_RETRY_SUFFIX = " tool protocol, retrying"
_TOOL_PROTOCOL_RETRY_TEMPLATE_MIN_LENGTH = len(_TOOL_PROTOCOL_RETRY_PREFIX) + len(
    _TOOL_PROTOCOL_RETRY_SUFFIX
)


def _normalize_stream_close_reason(reason: str) -> str:
    """Classify a final_answer stream close reason for logging.

    ``reason`` is whatever ``FinalAnswerStreamSession.fail`` was called with:
    a fixed string this codebase wrote, a provider-error-code-derived
    template, or an arbitrary provider exception's ``str(exc)``. It still
    reaches the frontend unchanged either way - this function only decides
    what gets logged - and the classification works from the string's
    content alone; there is no side channel telling it where a reason came
    from.

    - An exact match against a known fixed string is logged verbatim.
    - A match against the "invalid <code> tool protocol, retrying" template
      is folded to a fixed shape that keeps the length of the
      provider-controlled ``code`` value but not its text. The exact-match
      check above runs first, so the one known literal that could otherwise
      overlap this template ("invalid tool protocol, retrying", with a
      single space doing double duty as both the prefix's and the suffix's
      space) is already resolved by the time this check runs; the length
      guard here is a second, independent reason it cannot match anyway,
      since a real templated reason is always longer.
    - Anything else - including a raw provider exception message - is
      reduced to its length. Never guess a class name or any other
      structure out of unrecognized text: that would smuggle part of it
      into the logs, which is the one thing this function exists to
      prevent.
    """

    if reason in _KNOWN_STREAM_CLOSE_REASONS:
        return reason
    if (
        len(reason) > _TOOL_PROTOCOL_RETRY_TEMPLATE_MIN_LENGTH
        and reason.startswith(_TOOL_PROTOCOL_RETRY_PREFIX)
        and reason.endswith(_TOOL_PROTOCOL_RETRY_SUFFIX)
    ):
        code_chars = len(reason) - _TOOL_PROTOCOL_RETRY_TEMPLATE_MIN_LENGTH
        return f"invalid tool protocol (code:{code_chars} chars), retrying"
    return f"<unparsed>:{len(reason)}"


class ExecutionInterrupted(Exception):
    """Base signal for an execution interrupted at an active I/O boundary."""


class LLMCallInterrupted(ExecutionInterrupted):
    """Raised when an active LLM call is cancelled by an execution interrupt."""


LLM_CALL_PREEMPTED_MESSAGE = "preempted by a live user message"


class LLMCallPreempted(Exception):
    """A preemptible model request was dropped for a waiting live user message.

    Not an :class:`ExecutionInterrupted`: the execution carries on, and only
    the one model request is abandoned.
    """


class ToolCallInterrupted(ExecutionInterrupted):
    """Raised when an active tool call is cancelled by an execution interrupt."""


async def resolve_virtual_llm(
    *,
    llm: Any,
    messages: list[dict[str, Any]],
    context: Any,
) -> Any:
    """Resolve a virtual model (Auto) to the concrete model one call runs on.

    Returns ``llm`` itself when it has no per-call preparation hook. Unlike
    :func:`prepare_llm_for_context` this never touches the compaction
    threshold, so a caller resolving a *secondary* model (the compact model)
    cannot overwrite the threshold derived from the main model's window.
    """
    prepare = getattr(llm, "prepare_for_call", None)
    if not callable(prepare):
        return llm
    metadata = getattr(context, "metadata", None)
    preferred_modalities = normalize_input_modalities(
        ()
        if not metadata or not isinstance(metadata, Mapping)
        else metadata.get(PREFERRED_INPUT_MODALITIES_METADATA_KEY)
    )
    prepared = prepare(
        messages,
        preferred_input_modalities=preferred_modalities,
    )
    if inspect.isawaitable(prepared):
        prepared = await prepared
    return prepared


async def prepare_llm_for_context(
    *,
    llm: Any,
    messages: list[dict[str, Any]],
    context: Any,
) -> Any:
    """Resolve virtual models before compaction and apply their context window.

    Models without a per-call preparation hook are returned unchanged.
    RouterLLM implements the hook and returns a one-call wrapper for the
    concrete xrouter selection, ensuring the selected model is reused after
    compaction instead of routing twice.
    """
    prepared = await resolve_virtual_llm(llm=llm, messages=messages, context=context)

    context_window = getattr(prepared, "context_window", None)
    compact_config = getattr(context, "compact_config", None)
    derived = derive_compact_threshold(context_window)
    # Fixed-model thresholds are initialized once by AgentRunner and restored
    # verbatim from checkpoints. Recompute only when a virtual model resolves to
    # a concrete per-call wrapper whose window was unavailable at task start.
    if prepared is not llm and compact_config is not None and derived is not None:
        compact_config.threshold, compact_config.threshold_source = derived
    elif prepared is not llm and compact_config is not None:
        # The standing threshold may have been derived from an earlier selection;
        # it no longer describes the active model, so stop claiming that source.
        compact_config.threshold_source = COMPACT_THRESHOLD_SOURCE_UNKNOWN
        # The virtual model was exempt from AgentRunner's warning because its
        # window is only known here, and the concrete model it picked has
        # none. The threshold is left as it was -- the fallback, or one
        # derived from an earlier selection -- and the message says which.
        model_key = compact_model_key(prepared)
        warn_once_per_model(
            THRESHOLD_WARNING_KEY_PREFIX + model_key,
            "Model %s (selected by a virtual model) has no context_window; "
            "the context compaction threshold stays at %s tokens "
            "(threshold_source=%s). Set context_window on the model so "
            "compaction triggers at a fraction of its real window instead.",
            model_key,
            getattr(compact_config, "threshold", None),
            getattr(compact_config, "threshold_source", None),
        )

    return prepared


async def resolve_compact_llm(*, llm: Any, context: Any) -> Any:
    """Resolve an explicitly configured compact model before it compacts.

    A virtual compact model (Auto) carries no context window of its own; only
    the concrete model it selects does. Handed over unresolved, it reads as
    "no context_window" and switches compaction off. Patterns resolve their
    main model per turn already, so this is for the explicit compact model
    only, and it leaves the compaction threshold the main model's window set
    untouched. A model that cannot be resolved yields ``None``, which
    compaction treats as having no summarizer and so drops messages instead of
    failing the turn.
    """
    if llm is None or not callable(getattr(llm, "prepare_for_call", None)):
        return llm
    try:
        return await resolve_virtual_llm(
            llm=llm,
            messages=_messages_for_compact_routing(context),
            context=context,
        )
    except (LLMCallInterrupted, ExecutionEventPersistenceError):
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Could not resolve the compact model for context compaction "
            "(%s: %s); falling back to dropping messages. execution_id=%s",
            type(exc).__name__,
            exc,
            getattr(context, "execution_id", None),
        )
        return None


def _messages_for_compact_routing(context: Any) -> list[dict[str, Any]]:
    getter = getattr(context, "get_messages_for_llm", None)
    if not callable(getter):
        return []
    messages = getter()
    return list(messages) if isinstance(messages, list) else []


def resolved_llm_metadata(llm: Any) -> dict[str, Any]:
    """Trace metadata for an already-resolved virtual model."""
    metadata: dict[str, Any] = {}
    model_name = getattr(llm, "model_name", None)
    context_window = getattr(llm, "context_window", None)
    if isinstance(model_name, str) and model_name:
        metadata["selected_model"] = model_name
    if isinstance(context_window, int) and context_window > 0:
        metadata["context_window"] = context_window
    return metadata


def _new_cache_session() -> AgentCacheSession:
    return AgentCacheSession(observe=inference_diagnostics.cache_hint)


def _budget_cannot_help(exc: Exception) -> bool:
    """True when asking again with a smaller output budget is pointless.

    Either the failure is transient by class (``retry_on``), so the model's
    own retries are already spent, or it is a ``ProviderCallError`` -- which
    by construction carries no cause for ``retry_on`` to read -- whose code a
    smaller budget cannot fix, or whose ``transient`` flag says the guarded
    model's retry layer already treated it as transient. ``retry_on`` itself
    is deliberately not taught these: a host that wraps a guarded model in
    another retry layer would then retry every exhausted call again.
    """
    if retry_on(exc):
        return True
    return isinstance(exc, ProviderCallError) and (
        exc.code in BUDGET_INSENSITIVE_FAILURE_CODES or exc.transient
    )


@dataclass
class PatternRuntime:
    """Thin runtime services shared by execution patterns.

    Patterns own execution state; the runtime owns cross-cutting concerns such as
    checkpoint emission and interrupt requests.
    """

    tracer: Any | None = None
    _prompt_prefix_observer: PromptPrefixObserver | None = field(
        default=None, init=False, repr=False
    )
    execution_id: str | None = None
    interrupt_checker: Callable[[], bool] | Callable[[], Any] | None = None
    outbound_message_handler: Callable[[dict[str, Any]], Any] | None = None
    context_ref_resolver: ContextReferenceResolver | None = None
    output_guardrail: OutputGuardrail | None = None
    _approved_questions: set[str] = field(default_factory=set, init=False, repr=False)
    _interrupt_requested: bool = False
    interrupt_reason: str | None = None
    budget_stopped: bool = False
    budget_owner: bool = False
    budget_warning_language: str = ""
    last_checkpoint: dict[str, Any] | None = None
    checkpoints: list[dict[str, Any]] = field(default_factory=list)
    outbound_messages: list[dict[str, Any]] = field(default_factory=list)
    spans: list[dict[str, Any]] = field(default_factory=list)
    finished_spans: list[dict[str, Any]] = field(default_factory=list)
    trace_runs: list[dict[str, Any]] = field(default_factory=list)
    active_react_step_id: str | None = None
    # The durable per-turn id (sourced from the triggering user Message's
    # metadata["turn_id"], see _dag_turn_id) for whichever ReAct turn is
    # currently running. Set in on_pattern_start alongside
    # active_react_step_id, and read back by on_tool_start/on_tool_end/
    # on_tool_error so tool trace events can be joined to their turn without
    # relying on step_id or timestamp-adjacency heuristics.
    active_turn_id: str | None = None
    # Set by on_pattern_error() before it does anything else, so the
    # runner's CheckpointPersistenceError guard can tell whether the
    # failing pattern already reported its own terminal trace (as
    # DAGPattern and ReActPattern do) or whether it needs a fallback
    # report for a custom pattern that only raises.
    pattern_error_reported: bool = False
    last_final_answer_stream_message_id: str | None = None
    # When this run emitted its first non-empty final-answer chunk; None when
    # it streamed no answer text. The first text of an answer that is later
    # given up for a live user message counts too.
    first_final_answer_delta_at: datetime | None = None
    inline_file_delivery: InlineFileDelivery | None = None
    _approved_answers: dict[str, OutputDecision] = field(
        default_factory=dict, init=False, repr=False
    )
    _inline_stream_guards: dict[str, InlineFileStreamGuard] = field(
        default_factory=dict, init=False, repr=False
    )
    _reviewed_output_streams: dict[str, ReviewedOutputStream] = field(
        default_factory=dict, init=False, repr=False
    )
    _active_llm_tasks: set[asyncio.Future[Any]] = field(
        default_factory=set,
        init=False,
        repr=False,
    )
    _active_tool_tasks: set[asyncio.Future[Any]] = field(
        default_factory=set,
        init=False,
        repr=False,
    )
    _preemptible_llm_tasks: set[asyncio.Future[Any]] = field(
        default_factory=set,
        init=False,
        repr=False,
    )
    _preempted_llm_tasks: set[asyncio.Future[Any]] = field(
        default_factory=set,
        init=False,
        repr=False,
    )
    _cache_session: AgentCacheSession = field(
        default_factory=_new_cache_session, init=False, repr=False
    )
    _cache_pattern_count: int = field(default=0, init=False, repr=False)
    # Messages offered while the execution runs wait here for a safe point.
    # None means this execution does not take live input.
    live_input: LiveInputMailbox | None = None
    # Admits one mailbox item on behalf of the owner of this execution.
    _live_input_injector: (
        Callable[[LiveUserInput], Awaitable[LiveInputResult]] | None
    ) = field(default=None, init=False, repr=False)

    @asynccontextmanager
    async def tool_cache_batch(self) -> AsyncIterator[None]:
        """Keep a tool wait across gaps between segments of one ReAct turn."""
        session_id = self._cache_session.id
        token = _tool_cache_batch.set(session_id)
        try:
            yield
        finally:
            _tool_cache_batch.reset(token)
            if _tool_cache_batch.get() != session_id and not self._active_tool_tasks:
                await self._sync_cache_phase()

    def _tool_wait_is_live(self, task: asyncio.Future[Any]) -> bool:
        return (
            not self._interrupt_requested
            and not stop_requested()
            and not self._caller_cancelled()
            and not (isinstance(task, asyncio.Task) and task.cancelling())
        )

    def _sole_wait(self, task: asyncio.Future[Any]) -> bool:
        return self._active_tool_tasks == {task} and not self._active_llm_tasks

    async def refine_tool_wait(
        self, task: asyncio.Task[Any], name: str, elapsed_ms: int
    ) -> None:
        """Only the final live tool of this ReAct turn can refine its wait."""
        if (
            _tool_cache_batch.get() == self._cache_session.id
            and self._sole_wait(task)
            and self._tool_wait_is_live(task)
        ):
            await self._cache_session.refine_tool_wait(name, elapsed_ms)

    async def _sync_cache_phase(
        self,
        expected_wait_ms: int | None = None,
        wait_window_ms: tuple[int, int] | None = None,
    ) -> None:
        phase = (
            "waiting"
            if self._active_tool_tasks and not self._active_llm_tasks
            else "active"
        )
        if phase != "waiting" or len(self._active_tool_tasks) != 1:
            expected_wait_ms = None
            wait_window_ms = None
        await self._cache_session.transition(
            phase, expected_wait_ms=expected_wait_ms, wait_window_ms=wait_window_ms
        )

    async def finish_cache_session(self) -> None:
        self._cache_pattern_count = 0
        await self._cache_session.transition("finished")

    async def _cache_pattern_finished(self) -> None:
        self._cache_pattern_count = max(0, self._cache_pattern_count - 1)
        if not self._cache_pattern_count:
            await self.finish_cache_session()

    def request_interrupt(self, reason: str | None = None) -> None:
        self._interrupt_requested = True
        self.interrupt_reason = reason
        for task in list(self._active_llm_tasks):
            if not task.done():
                task.cancel()
        for task in list(self._active_tool_tasks):
            if not task.done():
                task.cancel()

    def request_llm_preempt(self) -> bool:
        """Cancel the in-flight preemptible model requests, if no tool is running.

        Only requests started with ``preemptible=True`` are cancelled, each
        at most once: a request already being given up is left to finish its
        cleanup. They raise :class:`LLMCallPreempted` to their caller instead
        of failing, unless an interrupt was also requested, which always wins,
        or the caller's own task was cancelled, which then reaches the caller
        as it is. Returns whether any request was cancelled.
        """
        if self._active_tool_tasks:
            return False
        cancelled = False
        for task in list(self._preemptible_llm_tasks):
            if not task.done() and task not in self._preempted_llm_tasks:
                self._preempted_llm_tasks.add(task)
                task.cancel()
                cancelled = True
        return cancelled

    @staticmethod
    def _caller_cancelled() -> bool:
        """Whether the task running this call was itself asked to cancel."""
        current = asyncio.current_task()
        return current is not None and current.cancelling() > 0

    def _raise_if_live_input_pending(self) -> None:
        mailbox = self.live_input
        if mailbox is not None and mailbox.pending():
            raise LLMCallPreempted(LLM_CALL_PREEMPTED_MESSAGE)

    def clear_interrupt(self) -> None:
        self._interrupt_requested = False
        self.interrupt_reason = None

    async def should_interrupt(self) -> bool:
        if self._interrupt_requested:
            return True
        result = self.interrupt_checker() if self.interrupt_checker else False
        if inspect.isawaitable(result):
            result = await result
        if result:
            # A checker may return a string to both signal interruption AND
            # supply the reason (e.g. a quota gate surfacing why the run was
            # stopped); a bare truthy value keeps the previous reason-less
            # behaviour. Only a truthy result sets the reason, so a falsey ""
            # neither interrupts nor clobbers an existing reason.
            if isinstance(result, str):
                self.interrupt_reason = result
            self._interrupt_requested = True
            self.request_interrupt(self.interrupt_reason)
            return True
        return False

    async def admit_live_user_messages(
        self, context: Any, *, tools_settled: bool
    ) -> int:
        """Admit queued live input into ``context``; return how many were applied.

        Only valid where no tool call is pending or running: a user message
        between a tool call and its result would detach the pair from the model
        input. Interruption is checked before each message is taken, so a stop
        request leaves the rest in the mailbox for the owner to hand back. Each
        message that is applied becomes the current turn. A taken message stays
        known to the mailbox until its injector returns or raises.
        """
        if not tools_settled or self._active_tool_tasks:
            raise RuntimeError(
                "Live user messages can only be admitted when no tool call is "
                "pending or running."
            )
        mailbox = self.live_input
        injector = self._live_input_injector
        if mailbox is None or injector is None or not mailbox.pending():
            return 0
        applied = 0
        while mailbox.pending():
            if await self.should_interrupt():
                break
            item = mailbox.take_next()
            if item is None:
                break
            try:
                result = await injector(item)
            finally:
                mailbox.settle(item)
            if result is LiveInputResult.APPLIED:
                applied += 1
                self.active_turn_id = self._dag_turn_id(context)
        return applied

    async def _record_stopped_tool_call(
        self, tool_call: dict[str, Any] | None, task: asyncio.Future[Any], tool: Any
    ) -> None:
        """Write the end event of a call whose wait a stop's cancellation ended.

        Called once the tool task has settled, so its state says what the
        call did. A tool task that ended cancelled was cut while it ran, and
        its outcome is unknown, unless the stop lets tools finish and the tool
        itself declares that it only reads: then the call produced nothing. A
        tool task that returned or raised, before the cancellation reached its
        waiter or while the stop let it finish, is recorded with that outcome,
        through the same callbacks and payload as a call that was not stopped.
        If the stop lets tools finish, the event of such a call also says
        ``during_stop`` when it has no usable result: no model saw how the
        call ended, so the next turn has to be told. All of this holds for a
        call that a pause had cut before the stop, too. The pattern writes no end
        event for a call whose wait was cancelled, so this is the only one.

        The write runs as its own task, so a further cancellation of this one
        does not cut it short. Storing the event has no time limit, and each
        trace handler that delivers it gets at most
        ``STOP_RECORD_HANDLER_TIMEOUT_SECONDS`` with it (see ``turn_stop``),
        so a client that stops reading does not hold the stop. A write that
        raises is counted, and the cancellation goes on as it would have. A
        failed commit of the event store is left to the store's own report;
        any other failure is logged here by its type only, without its text.
        """
        signal = active_turn_stop_signal.get()
        if (
            signal is None
            or not signal.requested
            or tool_call is None
            or not (tool_call.get("invocation_id") or tool_call.get("id"))
        ):
            return
        if signal.tool_wait_over is not None:
            tool_call = {**tool_call, "during_stop": True}
        error = None if task.cancelled() else task.exception()
        record: Coroutine[Any, Any, None]
        if not task.cancelled() and error is None:
            record = self.on_tool_end(tool_call=tool_call, result=task.result())
        elif isinstance(error, Exception) and not isinstance(
            error, (ToolCallInterrupted, ExecutionEventPersistenceError)
        ):
            # The same callback and payload as a call that raises without a
            # stop (``ReActPattern``'s tool execution).
            record = self.on_tool_error(
                tool_call=tool_call,
                error=error,
                result={
                    "success": False,
                    "error": str(error),
                    "tool_name": tool_call.get("name"),
                },
            )
        else:
            # Cancelled, interrupted, or ended without an ordinary result or
            # error: nothing says whether the call took effect, except that a
            # read-only one has none.
            no_effect = (
                signal.tool_wait_over is not None and read_only_claim(tool) == "own"
            )
            record = self.on_tool_cancelled(
                tool_call=tool_call,
                reason=(
                    STOP_CUT_READ_ONLY_MESSAGE
                    if no_effect
                    else STOP_CUT_UNKNOWN_MESSAGE
                ),
                outcome_unknown=not no_effect,
            )
        # The task copies the current context as it is created, so the limit
        # applies to this write alone and is gone before this coroutine
        # traces anything else.
        limit = trace_handler_timeout.set(STOP_RECORD_HANDLER_TIMEOUT_SECONDS)
        try:
            write = asyncio.ensure_future(record)
        finally:
            trace_handler_timeout.reset(limit)
        signal.end_event_attempts += 1
        while not write.done():
            try:
                await asyncio.shield(write)
            except asyncio.CancelledError:
                continue
            except Exception:  # noqa: BLE001
                break
        if write.cancelled() or write.exception() is not None:
            signal.end_event_failures += 1
            failure = None if write.cancelled() else write.exception()
            # A failed commit of the event store is reported by the store
            # itself, so it is not logged again here. Any other failure is
            # logged by its type only: its text, or the error it was raised
            # from, can carry task content.
            if not isinstance(failure, ExecutionEventPersistenceError):
                logger.error(
                    "Could not record the end of tool call %s after a stop: %s",
                    tool_call.get("name"),
                    "cancelled" if failure is None else type(failure).__name__,
                )

    async def _before_work_call(self) -> bool:
        # Budget admission is separate from interruption polling: a response
        # already paid for may still be delivered, including a final answer
        # that crosses the limit. Only additional work is refused.
        if await self.should_interrupt() or self._interrupt_requested:
            return True
        budget = active_execution_budget.get()
        if (
            budget is not None
            and not budget.exhausted
            and budget.soft_reached
            and not budget.soft_notified
        ):
            await budget.notify(
                budget_warning_handler.get() or self._send_budget_warning
            )
        # Notification delivery can yield while an explicit stop arrives or an
        # admitted sibling reports usage. Recheck admission before starting work.
        if self._interrupt_requested:
            return True
        if budget is not None and budget.exhausted:
            self.budget_stopped = True
            self.interrupt_reason = "Execution stopped at the token budget limit."
            return True
        return False

    async def _send_budget_warning(self, budget: ExecutionBudget) -> bool:
        """Best-effort user notification, separate from the model instruction."""
        if self.outbound_message_handler is None:
            return False
        if "Traditional Chinese" in self.budget_warning_language:
            message = (
                f"本次執行已使用 {budget.used_tokens} / {budget.policy.max_tokens} tokens，"
                "接近設定上限。達到上限後將停止新增呼叫，並保留已有結果。"
            )
        elif "Chinese" in self.budget_warning_language:
            message = (
                f"本次执行已使用 {budget.used_tokens} / {budget.policy.max_tokens} tokens，"
                "接近设置上限。达到上限后将停止新增调用，并保留已有结果。"
            )
        else:
            message = (
                f"This execution has used {budget.used_tokens} of "
                f"{budget.policy.max_tokens} tokens and is approaching its limit. "
                "At the limit, new calls will stop and existing results will be retained."
            )
        try:
            await self.send_message(
                message=message,
                metadata={
                    "execution_budget": budget.model_dump(),
                    "kind": "budget_warning",
                },
            )
        except Exception:
            logger.warning("Could not deliver execution budget warning", exc_info=True)
            return False
        return True

    async def run_llm_call(
        self, llm: Any, *, preemptible: bool = False, **kwargs: Any
    ) -> Any:
        """Run an LLM call as a cancellable subtask owned by this runtime.

        A ``preemptible`` call is also dropped, with :class:`LLMCallPreempted`,
        when a live user message is already waiting before it is sent, or when
        :meth:`request_llm_preempt` is called while it runs.
        """

        frames: list[dict[str, Any]] = []
        kwargs = await materialize_llm_kwargs(
            llm=llm,
            kwargs=budget_llm_kwargs(kwargs),
            resolver=self.context_ref_resolver,
            frame_parts=frames,
        )
        try:
            return await self._send_llm_call(llm, kwargs, preemptible)
        except Exception as exc:
            if not reduce_frames_after_rejection(exc, frames):
                raise
        return await self._send_llm_call(llm, kwargs, preemptible)

    async def _send_llm_call(
        self, llm: Any, kwargs: dict[str, Any], preemptible: bool
    ) -> Any:
        # Setup may yield before a provider task exists for cancellation.
        if await self._before_work_call():
            raise LLMCallInterrupted(
                self.interrupt_reason or "interrupted before LLM call"
            )
        if preemptible:
            self._raise_if_live_input_pending()
        sample = inference_diagnostics.start("llm")
        try:
            call = llm.chat(**kwargs)
        except Exception:
            if sample:
                sample.finish(status="error")
            raise
        if not inspect.isawaitable(call):
            if sample:
                sample.finish(call)
            return call

        with sample.scope() if sample else nullcontext():
            task: asyncio.Future[Any] = self._cache_session.create_task(call)
        self._active_llm_tasks.add(task)
        if preemptible:
            self._preemptible_llm_tasks.add(task)
        try:
            await self._sync_cache_phase()
            result = await task
            if sample:
                sample.finish(result)
            return result
        except asyncio.CancelledError as exc:
            if self._interrupt_requested:
                raise LLMCallInterrupted(
                    self.interrupt_reason or "interrupted during LLM call"
                ) from exc
            if task in self._preempted_llm_tasks and not self._caller_cancelled():
                raise LLMCallPreempted(LLM_CALL_PREEMPTED_MESSAGE) from exc
            raise
        except Exception as exc:  # noqa: BLE001
            if is_context_length_error(exc):
                if isinstance(exc, LLMContextLengthError):
                    raise
                raise LLMContextLengthError(str(exc)) from exc
            raise
        finally:
            try:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
            finally:
                if sample and not sample.done:
                    sample.finish(status="cancelled" if task.cancelled() else "error")
                self._active_llm_tasks.discard(task)
                self._preemptible_llm_tasks.discard(task)
                self._preempted_llm_tasks.discard(task)
                await self._sync_cache_phase()

    async def run_tool_call(
        self,
        invoke: Callable[[], Any],
        *,
        tool_call: dict[str, Any] | None = None,
        tool: Any = None,
        stamp_tool_call: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        expected_wait_ms: int | None = None,
        wait_window_ms: tuple[int, int] | None = None,
    ) -> Any:
        """Run a tool call as a cancellable subtask owned by this runtime.

        With ``tool_call``, a call whose wait the cancel of a stopped turn
        ends gets its end event here, once the tool task has settled, and the
        cancellation then goes on (see ``_record_stopped_tool_call``). A tool
        that swallows the cancellation and returns hands its result back as
        usual, and the pattern records it.

        ``tool`` is the object being called; its declarations decide whether a
        stop that lets tools finish waits for it (see ``stopped_tool_wait``).
        While it waits, the stop does not cancel the tool, and a further
        cancellation of this coroutine changes nothing. When the wait ends the
        cancellation goes on, whatever the tool returned.

        ``stamp_tool_call`` returns ``tool_call`` with what the pattern adds
        to the end event of a call that is not stopped, such as ReAct's
        measured duration. It is applied once the tool task has settled and
        before that end event is written, so a call that had already returned
        or raised gets the same payload as when nothing is stopped. The end
        event of a cut call does not copy those fields. It must not raise.
        """

        if await self._before_work_call():
            raise ToolCallInterrupted(
                self.interrupt_reason or "interrupted before tool call"
            )

        sample = inference_diagnostics.start("tool")
        try:
            call = invoke()
        except Exception:
            if sample:
                sample.finish(status="error")
            raise
        if not inspect.isawaitable(call):
            if sample:
                sample.finish()
            return call

        with sample.scope() if sample else nullcontext():
            task: asyncio.Future[Any] = asyncio.ensure_future(call)
        self._active_tool_tasks.add(task)
        tool_name = tool_call.get("name") if tool_call is not None else None
        wait_cancelled = False
        try:
            await self._sync_cache_phase(expected_wait_ms, wait_window_ms)
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                if task.done() or stopped_tool_wait(tool_name, tool) is not None:
                    raise
                # Hand the cancellation on, as awaiting the task itself would.
                task.cancel()
            result = await task
            if sample:
                # A malformed tool result must never fail the call for diagnostics.
                with suppress(Exception):
                    if (
                        self._tool_wait_is_live(task)
                        and tool_result_succeeded(result)
                        and not tool_result_waits_for_user(result)
                    ):
                        # Keep returns without an eligible window visible, even
                        # when parallel refinement was skipped or too late.
                        sample.fields["wait_window"] = "unscored"
                        if self._sole_wait(task):
                            sample.fields.update(self._cache_session.wait_observation())
                sample.finish(result)
            return result
        except asyncio.CancelledError as exc:
            wait_cancelled = True
            # A stop outranks a pause that came first: the run is cancelled.
            if self._interrupt_requested and not stop_requested():
                raise ToolCallInterrupted(
                    self.interrupt_reason or "interrupted during tool call"
                ) from exc
            raise
        finally:
            try:
                if (over := stopped_tool_wait(tool_name, tool)) is not None:
                    while not (task.done() or over.done()):
                        try:
                            await asyncio.wait(
                                {task, over}, return_when=asyncio.FIRST_COMPLETED
                            )
                        except asyncio.CancelledError:
                            continue
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
            finally:
                if sample and not sample.done:
                    # A tool that a stop let finish has returned by now.
                    failed = not task.cancelled() and task.exception() is not None
                    ended = "error" if failed else "ok"
                    sample.finish(status="cancelled" if task.cancelled() else ended)
                self._active_tool_tasks.discard(task)
                # Only bridge untimed gaps in this turn. A duration belongs to
                # the tool that just finished, even while its batch is open.
                keep_wait = (
                    _tool_cache_batch.get() == self._cache_session.id
                    and expected_wait_ms is None
                    and not self._cache_session.has_wait_estimate
                    and not self._active_tool_tasks
                    and not self._active_llm_tasks
                )
                if not keep_wait:
                    await self._sync_cache_phase()
                if wait_cancelled:
                    if stamp_tool_call is not None and tool_call is not None:
                        tool_call = stamp_tool_call(tool_call)
                    await self._record_stopped_tool_call(tool_call, task, tool)

    async def stream_final_answer(
        self, llm: Any, *, preemptible: bool = False, **kwargs: Any
    ) -> Any:
        """Stream only the final user-facing answer through the outbound boundary.

        A ``preemptible`` request opens the answer stream only once it has
        answer text to send. When it is dropped for a live user message, a
        partial answer is closed with an interrupted start frame, not a
        failure, and :class:`LLMCallPreempted` propagates; a request dropped
        before any text sends no frame.
        """

        if self.outbound_message_handler is None or not self._has_native_stream_chat(
            llm
        ):
            return await self.run_llm_call(llm, preemptible=preemptible, **kwargs)

        from .pattern.final_answer_stream import FinalAnswerStreamSession

        stream = FinalAnswerStreamSession(self)
        # A request that may be given up opens the stream only once it has
        # answer text to send, so one dropped before that sends no frame.
        if not preemptible and await stream.start() is None:
            return await self.run_llm_call(llm, preemptible=preemptible, **kwargs)

        async def emit_text_delta(chunk: Any) -> None:
            delta = self._chunk_text_delta(chunk)
            if delta:
                await stream.emit_delta(delta)

        try:
            response = await self.run_streaming_llm_call(
                llm, on_chunk=emit_text_delta, preemptible=preemptible, **kwargs
            )
            content = self._response_content(response)
            await stream.finish(content)
            return response
        except LLMCallPreempted:
            await stream.interrupt()
            raise
        except Exception as exc:
            if self.last_final_answer_stream_message_id != stream.message_id:
                await stream.fail(str(exc))
            raise
        finally:
            # Includes cancellation, which is not an Exception on Python 3.11+.
            # Once end has started broadcasting, it cannot safely be retracted
            # with a contradictory error frame after partial delivery.
            if self.last_final_answer_stream_message_id != stream.message_id:
                await stream.fail("Final answer stream abandoned")

    async def run_streaming_llm_call(
        self,
        llm: Any,
        *,
        on_chunk: Callable[[Any], Any] | None = None,
        preemptible: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Run a native streaming LLM call and reconstruct a chat-like response.

        ``preemptible`` has the meaning it has for :meth:`run_llm_call`,
        including for a model that has to fall back to it.
        """

        stream_chat = getattr(llm, "stream_chat", None)
        if not callable(stream_chat) or not self._has_native_stream_chat(llm):
            return await self.run_llm_call(llm, preemptible=preemptible, **kwargs)
        frames: list[dict[str, Any]] = []
        kwargs = await materialize_llm_kwargs(
            llm=llm,
            kwargs=budget_llm_kwargs(kwargs),
            resolver=self.context_ref_resolver,
            frame_parts=frames,
        )
        if await self._before_work_call():
            raise LLMCallInterrupted(
                self.interrupt_reason or "interrupted before LLM stream"
            )
        if preemptible:
            self._raise_if_live_input_pending()

        sample = inference_diagnostics.start("llm")

        started = False

        async def consume_stream() -> Any:
            nonlocal started
            content_parts: list[str] = []
            tool_call_chunks: dict[int, dict[str, Any]] = {}
            usage_payload: dict[str, Any] = {}
            provider_payload: dict[str, Any] = {}
            protocol_error_payload: dict[str, Any] = {}
            saw_payload_chunk = False
            finish_reason = ""
            stream = aiter(stream_chat(**kwargs))
            loop_completed = False
            try:
                async for chunk in stream:
                    # Buffered streams and synchronous callbacks may never suspend.
                    # Give API requests and cancellation callbacks a scheduling turn
                    # before checking interruption or provider errors. Keep this above
                    # the protocol-error continue so every chunk yields; cancellation
                    # deliberately takes precedence over a concurrently received error.
                    await asyncio.sleep(0)
                    await self._raise_if_interrupted("interrupted during LLM stream")
                    self._raise_for_stream_error(chunk)
                    started = True
                    is_protocol_error = (
                        callable(getattr(chunk, "is_protocol_error", None))
                        and chunk.is_protocol_error()
                    )
                    if (
                        getattr(chunk, "type", None) == ChunkType.PROTOCOL_ERROR
                        or is_protocol_error
                    ):
                        payload = getattr(chunk, "protocol_error", None)
                        if isinstance(payload, dict):
                            protocol_error_payload.update(payload)
                        saw_payload_chunk = True
                        if on_chunk is not None:
                            await self._maybe_await(on_chunk(chunk))
                        continue
                    if sample:
                        sample.observe_id(getattr(chunk, "raw", None))
                    text_delta = self._chunk_text_delta(chunk)
                    if text_delta:
                        saw_payload_chunk = True
                        content_parts.append(text_delta)
                    chunk_tool_calls = self._chunk_tool_calls(chunk)
                    if sample and (text_delta or chunk_tool_calls):
                        sample.first_delta()
                    if chunk_tool_calls:
                        saw_payload_chunk = True
                        self._merge_tool_call_chunks(tool_call_chunks, chunk_tool_calls)
                    chunk_usage = self._chunk_usage(chunk)
                    if chunk_usage:
                        self._merge_usage(usage_payload, chunk_usage)
                    self._merge_provider_payload(provider_payload, chunk)
                    chunk_finish_reason = getattr(chunk, "finish_reason", None)
                    if isinstance(chunk_finish_reason, str) and chunk_finish_reason:
                        finish_reason = chunk_finish_reason
                    if on_chunk is not None:
                        await self._maybe_await(on_chunk(chunk))
                loop_completed = True
            finally:
                close = getattr(stream, "aclose", None)
                if callable(close):
                    try:
                        # A checker can cancel this consumer itself. Deliver that
                        # pending cancellation before entering async cleanup, but
                        # close in this same task for task-affine generators.
                        try:
                            await asyncio.sleep(0)
                        finally:
                            await close()
                    except Exception as exc:
                        if loop_completed:
                            raise
                        # Preserve the original provider/callback error on abort.
                        logger.warning(
                            "LLM stream close failed (%s)", type(exc).__name__
                        )

            content = "".join(content_parts)
            tool_calls = [
                tool_call_chunks[index] for index in sorted(tool_call_chunks.keys())
            ]

            def stamp_stream_markers(response: dict[str, Any]) -> dict[str, Any]:
                # Keep a truncated or usage-less stream visible in the trace
                # (#2786): ``on_llm_end`` lifts both keys onto ``llm_call_end``.
                # ``usage_missing`` is stamped here, not inferred from an absent
                # ``usage`` key downstream, because non-streaming envelopes
                # never carry top-level usage and must not be counted as
                # truncated streams. Every dict return is stamped. Text cut
                # off at the output limit is always returned as a dict; the
                # bare-string return at the end is for other plain text.
                if finish_reason:
                    response["finish_reason"] = finish_reason
                if not usage_payload:
                    response["usage_missing"] = True
                return response

            if protocol_error_payload:
                protocol_response = {
                    "type": "tool_protocol_error",
                    "content": "",
                    "tool_calls": [],
                    TOOL_PROTOCOL_ERROR_KEY: protocol_error_payload,
                }
                if usage_payload:
                    protocol_response["usage"] = usage_payload
                return stamp_stream_markers(protocol_response)
            if tool_calls:
                response: dict[str, Any] = {
                    "content": content,
                    "tool_calls": tool_calls,
                }
                if usage_payload:
                    response["usage"] = usage_payload
                if provider_payload:
                    response.update(provider_payload)
                return stamp_stream_markers(response)
            if not saw_payload_chunk:
                # A stream that produced neither content nor a tool call
                # (an aborted or cap-cut reasoning-only stream, #2785) is
                # retried non-streaming. Log and mark it: the #2786 markers
                # above only cover streams that returned a dict, so this
                # path was invisible in the trace.
                logger.warning(
                    "LLM stream ended with no content or tool calls "
                    "(finish_reason=%s); retrying as a non-streaming call",
                    finish_reason or "none",
                )
                if sample:
                    sample.finish({"usage": usage_payload}, status="empty_stream")
                fallback_response = await self.run_llm_call(llm, **kwargs)
                return self._stamp_stream_fallback(
                    fallback_response,
                    finish_reason,
                    stream_aborted=provider_payload.get(STREAM_ABORTED_KEY),
                    stream_usage=usage_payload,
                )
            if usage_payload:
                response = {
                    "content": content,
                    "usage": usage_payload,
                }
                if provider_payload:
                    response.update(provider_payload)
                return stamp_stream_markers(response)
            if provider_payload or finish_reason in {"length", "max_tokens"}:
                return stamp_stream_markers({"content": content, **provider_payload})
            return content

        async def send_stream() -> Any:
            try:
                return await consume_stream()
            except Exception as exc:
                if started or not reduce_frames_after_rejection(exc, frames):
                    raise
            if await self._before_work_call():
                raise LLMCallInterrupted(
                    self.interrupt_reason or "interrupted before LLM stream retry"
                )
            if preemptible:
                self._raise_if_live_input_pending()
            return await consume_stream()

        with sample.scope() if sample else nullcontext():
            task: asyncio.Future[Any] = self._cache_session.create_task(send_stream())
        self._active_llm_tasks.add(task)
        if preemptible:
            self._preemptible_llm_tasks.add(task)
        try:
            await self._sync_cache_phase()
            result = await task
            if sample:
                sample.finish(result)
            return result
        except asyncio.CancelledError as exc:
            if self._interrupt_requested:
                raise LLMCallInterrupted(
                    self.interrupt_reason or "interrupted during LLM stream"
                ) from exc
            if task in self._preempted_llm_tasks and not self._caller_cancelled():
                raise LLMCallPreempted(LLM_CALL_PREEMPTED_MESSAGE) from exc
            raise
        finally:
            try:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
            finally:
                if sample and not sample.done:
                    sample.finish(status="cancelled" if task.cancelled() else "error")
                self._active_llm_tasks.discard(task)
                self._preemptible_llm_tasks.discard(task)
                self._preempted_llm_tasks.discard(task)
                await self._sync_cache_phase()

    def _stamp_stream_fallback(
        self,
        response: Any,
        stream_finish_reason: str,
        *,
        stream_aborted: Any = None,
        stream_usage: dict[str, Any] | None = None,
    ) -> Any:
        """Mark a non-streaming retry taken because the stream had no payload.

        ``stream_fallback`` says the retry happened; ``stream_finish_reason``
        is how the discarded stream ended (``no_progress`` for an abort,
        ``length`` for a cap cut); ``stream_aborted`` names the predicate
        that aborted it; ``stream_usage`` is the discarded stream's usage
        when the provider sent one. ``on_llm_end`` lifts all of them onto
        ``llm_call_end``. A bare-string response cannot carry them and is
        returned unchanged.
        """
        if not isinstance(response, dict):
            return response
        response["stream_fallback"] = NO_PAYLOAD_STREAM_FALLBACK
        if stream_finish_reason:
            response["stream_finish_reason"] = stream_finish_reason
        if isinstance(stream_aborted, str) and stream_aborted:
            response[STREAM_ABORTED_KEY] = stream_aborted
        if stream_usage:
            response["stream_usage"] = dict(stream_usage)
        return response

    async def _raise_if_interrupted(self, message: str) -> None:
        if await self.should_interrupt():
            raise LLMCallInterrupted(self.interrupt_reason or message)

    def _raise_for_stream_error(self, chunk: Any) -> None:
        chunk_type = getattr(chunk, "type", None)
        is_error = callable(getattr(chunk, "is_error", None)) and chunk.is_error()
        if chunk_type == ChunkType.ERROR or is_error:
            # Unguarded adapters may report a rejection as the first chunk.
            # Keep the status without exposing the raw provider exception.
            from ..model.chat.basic.call_boundary import (
                INVALID_REQUEST,
                ProviderCallError,
                is_payload_too_large,
            )

            raw = getattr(chunk, "raw", None)
            if isinstance(raw, BaseException) and is_payload_too_large(raw):
                raise ProviderCallError(INVALID_REQUEST, payload_too_large=True)
            raise RuntimeError(getattr(chunk, "content", "") or "LLM stream failed")

    def _chunk_text_delta(self, chunk: Any) -> str:
        chunk_type = getattr(chunk, "type", None)
        is_token = callable(getattr(chunk, "is_token", None)) and chunk.is_token()
        if chunk_type != ChunkType.TOKEN and not is_token:
            return ""
        return str(getattr(chunk, "delta", "") or getattr(chunk, "content", "") or "")

    def _chunk_tool_calls(self, chunk: Any) -> list[dict[str, Any]]:
        chunk_type = getattr(chunk, "type", None)
        is_tool_call = (
            callable(getattr(chunk, "is_tool_call", None)) and chunk.is_tool_call()
        )
        if chunk_type != ChunkType.TOOL_CALL and not is_tool_call:
            return []
        tool_calls = getattr(chunk, "tool_calls", None)
        return list(tool_calls or [])

    def _chunk_usage(self, chunk: Any) -> dict[str, Any]:
        chunk_type = getattr(chunk, "type", None)
        is_usage = callable(getattr(chunk, "is_usage", None)) and chunk.is_usage()
        if chunk_type != ChunkType.USAGE and not is_usage:
            return {}
        usage = getattr(chunk, "usage", None)
        if not usage:
            return {}
        if isinstance(usage, dict):
            payload = dict(usage)
        else:
            payload = {}
            for key in (
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "input_tokens",
                "output_tokens",
                "prompt_token_count",
                "completion_token_count",
                "candidates_token_count",
                "cached_input_tokens",
            ):
                value = getattr(usage, key, None)
                if value is not None:
                    payload[key] = value
        if "cached_input_tokens" not in payload:
            cached = extract_cached_input_tokens(usage)
            if cached:
                payload["cached_input_tokens"] = cached
        return payload

    def _merge_usage(
        self,
        current: dict[str, Any],
        incoming: dict[str, Any],
    ) -> None:
        for key, value in incoming.items():
            if isinstance(value, int):
                current[key] = value
            elif isinstance(value, float):
                current[key] = int(value)
            elif value is not None:
                current[key] = value

    def _merge_provider_payload(
        self,
        current: dict[str, Any],
        chunk: Any,
    ) -> None:
        raw = getattr(chunk, "raw", None)
        model_dump = getattr(raw, "model_dump", None)
        if callable(model_dump):
            raw = model_dump()
        if not isinstance(raw, dict):
            return
        for key in ("reasoning_content", "reasoning", STREAM_ABORTED_KEY):
            if key in raw and raw[key] is not None:
                current[key] = raw[key]
        provider_state = raw.get("_xagent_provider_state")
        if isinstance(provider_state, dict):
            current["_xagent_provider_state"] = provider_state

    def _merge_tool_call_chunks(
        self,
        accumulator: dict[int, dict[str, Any]],
        tool_calls: list[Any],
    ) -> None:
        for position, raw_tool_call in enumerate(tool_calls):
            tool_call = self._tool_call_to_dict(raw_tool_call)
            index_value = tool_call.get("index", position)
            index = index_value if isinstance(index_value, int) else position
            current = accumulator.setdefault(index, {})
            self._merge_tool_call_dict(current, tool_call)

    def _tool_call_to_dict(self, tool_call: Any) -> dict[str, Any]:
        if isinstance(tool_call, dict):
            return dict(tool_call)
        function_payload = getattr(tool_call, "function", None)
        payload: dict[str, Any] = {
            key: getattr(tool_call, key)
            for key in ("id", "index", "type")
            if getattr(tool_call, key, None) is not None
        }
        if function_payload is not None:
            payload["function"] = {
                key: getattr(function_payload, key)
                for key in ("name", "arguments")
                if getattr(function_payload, key, None) is not None
            }
        return payload

    def _merge_tool_call_dict(
        self,
        current: dict[str, Any],
        incoming: dict[str, Any],
    ) -> None:
        for key, value in incoming.items():
            if key == "function" and isinstance(value, dict):
                function_payload = current.setdefault("function", {})
                if isinstance(function_payload, dict):
                    self._merge_tool_call_function(function_payload, value)
                continue
            if value is not None:
                current[key] = value

    def _merge_tool_call_function(
        self,
        current: dict[str, Any],
        incoming: dict[str, Any],
    ) -> None:
        name = incoming.get("name")
        if name:
            current["name"] = name

        arguments = incoming.get("arguments")
        if not isinstance(arguments, str):
            if arguments is not None:
                current["arguments"] = arguments
            return

        existing = current.get("arguments")
        if not isinstance(existing, str) or not existing:
            current["arguments"] = arguments
        else:
            mode = incoming.get("arguments_mode") or incoming.get(
                "arguments_stream_mode"
            )
            current["arguments"] = merge_streamed_tool_call_arguments(
                existing,
                arguments,
                mode=str(mode) if isinstance(mode, str) else None,
            )

    def _response_content(self, response: Any) -> str:
        if isinstance(response, str):
            return response
        if isinstance(response, dict):
            value = (
                response.get("content")
                or response.get("answer")
                or response.get("output")
                or response.get("message")
                or ""
            )
            return str(value)
        return str(response)

    async def _emit_outbound(self, payload: dict[str, Any]) -> None:
        if self.outbound_message_handler is not None:
            await self._maybe_await(self.outbound_message_handler(payload))

    async def start_final_answer_stream(self) -> str | None:
        if self.outbound_message_handler is None:
            return None
        message_id = f"final_answer_{uuid4().hex}"
        if self.output_guardrail is not None:
            try:
                local_stream = self.output_guardrail.open_stream()
            except Exception:
                # The entire answer can still be reviewed before delivery.
                local_stream = None
            if local_stream is not None:
                self._reviewed_output_streams[message_id] = local_stream
        if self.inline_file_delivery is not None:
            self._inline_stream_guards[message_id] = InlineFileStreamGuard()
        self.last_final_answer_stream_message_id = None
        try:
            await self._emit_outbound(
                {
                    "type": "final_answer_start",
                    "message_id": message_id,
                    "task_id": self.execution_id,
                }
            )
        except BaseException:
            self._inline_stream_guards.pop(message_id, None)
            self._reviewed_output_streams.pop(message_id, None)
            raise
        logger.info(
            "final_answer stream opened. task_id=%s step=%s turn=%s message_id=%s",
            self.execution_id,
            self.active_react_step_id,
            self.active_turn_id,
            message_id,
        )
        return message_id

    async def emit_final_answer_delta(self, message_id: str, delta: str) -> None:
        if self.output_guardrail is not None:
            local_stream = self._reviewed_output_streams.get(message_id)
            if local_stream is None:
                return
            try:
                async with asyncio.timeout(OUTPUT_REVIEW_TIMEOUT_SECONDS):
                    delta = await local_stream.feed(delta)
            except Exception:
                self._reviewed_output_streams.pop(message_id, None)
                self._inline_stream_guards.pop(message_id, None)
                return
        if delta and (guard := self._inline_stream_guards.get(message_id)) is not None:
            delta = guard.feed(delta)
        await self._publish_final_answer_delta(message_id, delta)

    async def _publish_final_answer_delta(self, message_id: str, delta: str) -> None:
        if not delta:
            return
        if self.first_final_answer_delta_at is None:
            self.first_final_answer_delta_at = datetime.now(timezone.utc)
        await self._emit_outbound(
            {
                "type": "final_answer_delta",
                "message_id": message_id,
                "task_id": self.execution_id,
                "delta": delta,
            }
        )

    async def prepare_final_answer(self, content: str) -> str:
        return (await self._prepare_final_answer(content)).text

    async def _check_output(
        self, content: str, *, structured: bool = False
    ) -> OutputDecision:
        if self.output_guardrail is None:
            return OutputDecision("allow", content)
        try:
            async with asyncio.timeout(OUTPUT_REVIEW_TIMEOUT_SECONDS):
                if structured:
                    return await self.output_guardrail.check(content, structured=True)
                return await self.output_guardrail.check(content)
        except Exception:
            # Reviewer failures may include the candidate in their exception.
            return OutputDecision("block", UNAVAILABLE_OUTPUT)

    async def _prepare_final_answer(self, content: str) -> OutputDecision:
        if self.output_guardrail is not None:
            from .result import unwrap_final_answer_content

            content = unwrap_final_answer_content(content)
            fingerprint = hashlib.sha256(
                content.encode("utf-8", errors="surrogatepass")
            ).hexdigest()
            cached = self._approved_answers.get(fingerprint)
            if cached is not None:
                return cached
            decision = await self._check_output(content)
            if decision.action == "allow":
                decision = replace(
                    decision, text=await self._deliver_inline_answer(decision.text)
                )
            self._approved_answers[fingerprint] = decision
            return decision
        return OutputDecision("allow", await self._deliver_inline_answer(content))

    async def _deliver_inline_answer(self, content: str) -> str:
        if self.inline_file_delivery is None or "base64" not in content.lower():
            return content
        return await asyncio.to_thread(self.inline_file_delivery.transform, content)

    async def end_final_answer_stream(self, message_id: str, content: str) -> None:
        guard = self._inline_stream_guards.pop(message_id, None)
        local_stream = self._reviewed_output_streams.pop(message_id, None)
        original = content
        if self.output_guardrail is None:
            content = await self.prepare_final_answer(content)
        else:
            decision = await self._prepare_final_answer(content)
            content = decision.text
            if decision.action == "block" and content == UNAVAILABLE_OUTPUT:
                await self.fail_final_answer_stream(message_id, UNAVAILABLE_OUTPUT)
                return
        if local_stream is not None:
            try:
                suffix = local_stream.approved_suffix(content)
            except Exception:
                suffix = ""
                guard = None
            if guard is not None:
                if suffix:
                    suffix = guard.feed(suffix) + guard.flush()
                elif content == original:
                    suffix = guard.flush()
            await self._publish_final_answer_delta(message_id, suffix)
        elif guard is not None:
            await self._publish_final_answer_delta(message_id, guard.flush())
        self.last_final_answer_stream_message_id = message_id
        await self._emit_outbound(
            {
                "type": "final_answer_end",
                "message_id": message_id,
                "task_id": self.execution_id,
                "content": content,
            }
        )
        logger.info(
            "final_answer stream closed. task_id=%s step=%s turn=%s "
            "message_id=%s content_chars=%d",
            self.execution_id,
            self.active_react_step_id,
            self.active_turn_id,
            message_id,
            len(content),
        )

    def discard_final_answer_streams(self) -> None:
        """Release per-run buffers even if a pattern abandoned a candidate."""
        self._inline_stream_guards.clear()
        self._reviewed_output_streams.clear()

    async def fail_final_answer_stream(self, message_id: str, error: str) -> None:
        if self.output_guardrail is not None and error != UNAVAILABLE_OUTPUT:
            error = "The answer stream could not be completed."
        self._inline_stream_guards.pop(message_id, None)
        self._reviewed_output_streams.pop(message_id, None)
        if self.last_final_answer_stream_message_id == message_id:
            self.last_final_answer_stream_message_id = None
        await self._emit_outbound(
            {
                "type": "final_answer_error",
                "message_id": message_id,
                "task_id": self.execution_id,
                "error": error,
            }
        )
        logger.warning(
            "final_answer stream failed. task_id=%s step=%s turn=%s "
            "message_id=%s reason=%s",
            self.execution_id,
            self.active_react_step_id,
            self.active_turn_id,
            message_id,
            _normalize_stream_close_reason(error),
        )

    async def interrupt_final_answer_stream(self, message_id: str) -> None:
        """Close a partial answer as interrupted, on the same message.

        The answer was cut short because a newer message is being taken in,
        so it is not reported as an error. The new start frame carries the
        same ``message_id`` with ``status`` ``interrupted``.
        """
        self._inline_stream_guards.pop(message_id, None)
        self._reviewed_output_streams.pop(message_id, None)
        await self._emit_outbound(
            {
                "type": "final_answer_start",
                "message_id": message_id,
                "task_id": self.execution_id,
                "status": "interrupted",
            }
        )
        logger.info(
            "final_answer stream interrupted. task_id=%s step=%s turn=%s message_id=%s",
            self.execution_id,
            self.active_react_step_id,
            self.active_turn_id,
            message_id,
        )

    def _has_native_stream_chat(self, llm: Any) -> bool:
        stream_chat = getattr(type(llm), "stream_chat", None)
        return stream_chat is not None and stream_chat is not BaseLLM.stream_chat

    async def checkpoint(
        self,
        label: str,
        *,
        context: Any,
        pattern: Any,
        status: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        # Keep ordinary checkpoint writes concurrent. A future exclusive
        # injection must cover snapshot construction as well as persistence.
        gate = (
            context_checkpoint_gate(context).shared()
            if isinstance(context, ExecutionContext)
            else nullcontext()
        )
        async with gate:
            if (
                isinstance(context, ExecutionContext)
                and context_checkpoint_gate(context).injection_uncertain
            ):
                # Tool steps after the fence may re-run on explicit resume.
                raise ExecutionInterrupted(
                    "Injection outcome unknown; explicit resume must reload the checkpoint."
                )
            payload = self._build_checkpoint_payload(
                label=label,
                context=context,
                pattern=pattern,
                status=status,
                metadata=metadata,
            )
            self.last_checkpoint = payload
            self.checkpoints.append(payload)
            await self._emit_checkpoint(payload)
            return payload

    async def checkpoint_context_tail(
        self, label: str, *, context: ExecutionContext
    ) -> dict[str, Any] | None:
        """Re-persist the last checkpoint with context changes made after it.

        The runner still edits the context once the pattern's final checkpoint
        is written (it appends or rewrites the delivered answer). The pattern
        state is reused from that checkpoint, never rebuilt, because the
        pattern has already returned. Returns ``None`` when nothing was
        written: no checkpoint in this run, a fenced context, or no change.
        """
        gate = context_checkpoint_gate(context)
        async with gate.shared():
            baseline = self.last_checkpoint
            if baseline is None or gate.injection_uncertain:
                return None
            # ``to_dict`` snapshots every container a writer mutates in place,
            # so the stored payload is an exact record of what was persisted
            # and equality is precise. It is also the serialization the write
            # itself needs, so the comparison adds no extra snapshot.
            context_payload = context.to_dict()
            if baseline.get("context") == context_payload:
                return None
            payload = {**baseline, "label": label, "context": context_payload}
            await self._emit_checkpoint(payload)
            self.last_checkpoint = payload
            self.checkpoints.append(payload)
            return payload

    @staticmethod
    def _question_candidate(message: str, message_type: str, interactions: Any) -> str:
        return json.dumps(
            [message, message_type, interactions or []],
            ensure_ascii=False,
            default=str,
            sort_keys=True,
        )

    async def approve_waiting_result(self, result: dict[str, Any]) -> bool:
        """Check a restored question that did not pass through send_message this run."""
        if self.output_guardrail is None:
            return True
        message = str(
            result.get("message")
            or result.get("output")
            or result.get("response")
            or ""
        )
        message_type = str(result.get("message_type") or "question")
        candidates = {
            self._question_candidate(message, message_type, result.get("interactions"))
        }
        draft = result.get("clarification_draft")
        if draft is not None:
            candidates.add(
                self._question_candidate(
                    draft.message, draft.message_type, draft.interactions
                )
            )
        for candidate in candidates - self._approved_questions:
            if (await self._check_output(candidate, structured=True)).action != "allow":
                return False
        self._approved_questions.update(candidates)
        result["message"] = message
        result["message_type"] = message_type
        result["output"] = message
        return True

    @property
    def delivers_messages(self) -> bool:
        """Whether a message sent now reaches the user.

        Without an outbound handler (a delegated sub-agent) ``send_message``
        only buffers the message in memory.
        """
        return self.outbound_message_handler is not None

    async def send_message(
        self,
        *,
        message: str,
        message_type: str = "info",
        expect_response: bool = False,
        visible: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Emit an agent-to-user message through the runtime boundary."""

        outbound_metadata = dict(metadata or {})
        if message_type != RESULT_CARD_MESSAGE_TYPE:
            # Only a message of the card type can carry card metadata.
            if outbound_metadata.get("display") == RESULT_CARD_DISPLAY:
                outbound_metadata.pop("display")
            outbound_metadata.pop("result_card", None)
        # Visualization payloads are server-attributed, like cards. Ordinary
        # messages may not claim the type or metadata reserved for them.
        if outbound_metadata.get("display") == VISUALIZATION_DISPLAY:
            outbound_metadata.pop("display")
        outbound_metadata.pop("visualization", None)
        if message_type == VISUALIZATION_MESSAGE_TYPE:
            message_type = "info"
        return await self._send_outbound_message(
            message=message,
            message_type=message_type,
            expect_response=expect_response,
            visible=visible,
            outbound_metadata=outbound_metadata,
        )

    async def send_visualization(
        self,
        spec: VisualizationSpec,
        *,
        message_source: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Emit a server-attributed visualization message for a tool attempt.

        Each tool attempt or legacy invocation identifies one visualization.
        Reuse the same spec on retries and combine multiple views in that spec.
        """

        identity = _visualization_identity(message_source)
        validated = (
            spec
            if isinstance(spec, VisualizationSpec)
            else VisualizationSpec.model_validate(spec)
        )
        visualization = VisualizationV1(
            id=_visualization_server_id(identity),
            version=1,
            **validated.model_dump(include={"title", "columns", "rows", "views"}),
        )
        fallback = visualization_fallback(visualization)
        source = {
            key: message_source[key]
            for key in _VISUALIZATION_SOURCE_KEYS
            if key in message_source and message_source[key] is not None
        }
        metadata = {
            **source,
            "display": VISUALIZATION_DISPLAY,
            "visualization": visualization.model_dump(mode="json"),
        }
        payload = await self._send_outbound_message(
            message=fallback,
            message_type=VISUALIZATION_MESSAGE_TYPE,
            expect_response=False,
            visible=True,
            outbound_metadata=metadata,
            event_id=_visualization_event_id(identity),
        )
        payload["shown"] = (
            self.delivers_messages and visualization_metadata(payload) is not None
        )
        return payload

    async def _send_outbound_message(
        self,
        *,
        message: str,
        message_type: str,
        expect_response: bool,
        visible: bool,
        outbound_metadata: dict[str, Any],
        event_id: str | None = None,
    ) -> dict[str, Any]:
        if self.output_guardrail is not None and (visible or expect_response):
            # Check structured metadata as well as the display text. A
            # provider rewrite cannot safely preserve interaction identity.
            structured = bool(outbound_metadata) or message_type not in {
                "info",
                "question",
            }
            candidate = (
                json.dumps(
                    {
                        "message": message,
                        "type": message_type,
                        "metadata": outbound_metadata,
                    },
                    ensure_ascii=False,
                    default=str,
                )
                if structured
                else message
            )
            decision = await self._check_output(candidate, structured=structured)
            if expect_response and decision.action == "allow":
                self._approved_questions.add(
                    self._question_candidate(
                        message, message_type, outbound_metadata.get("interactions")
                    )
                )
            if decision.action != "allow":
                if expect_response or message_type == "question":
                    raise ProtectedInteractionError(
                        unavailable=decision.text == UNAVAILABLE_OUTPUT
                    )
                message = (
                    BLOCKED_OUTPUT
                    if structured and decision.text != UNAVAILABLE_OUTPUT
                    else decision.text
                )
                outbound_metadata = {}
                message_type = "info"
                event_id = None
        step_id = (
            outbound_metadata.get("step_id")
            or outbound_metadata.get("dag_step_id")
            or self.active_react_step_id
        )
        if step_id:
            outbound_metadata.setdefault("step_id", str(step_id))

        payload = {
            "type": "agent_message",
            "execution_id": self.execution_id,
            "message": message,
            "message_type": message_type,
            "expect_response": expect_response,
            "visible": visible,
            "metadata": outbound_metadata,
        }
        sources = outbound_metadata.get("tool_calls") or [outbound_metadata]
        attempts = [source.get("tool_attempt_id") for source in sources]
        if event_id is not None:
            payload["event_id"] = event_id
        elif all(attempts):
            # One direct message per control attempt; aggregated questions are
            # a distinct effect of an ordered set of tool attempts. Neither
            # current run/step nor message text defines occurrence identity.
            purpose = (
                "tool-question" if "tool_calls" in outbound_metadata else "tool-message"
            )
            payload["event_id"] = str(
                uuid5(NAMESPACE_URL, json.dumps([purpose, attempts]))
            )
        elif expect_response or message_type == "question":
            payload["event_id"] = str(uuid4())
        if step_id:
            payload["step_id"] = str(step_id)
        self.outbound_messages.append(payload)

        if self.outbound_message_handler is not None:
            committed = self.outbound_message_handler(payload)
            if inspect.isawaitable(committed):
                committed = await committed
            if (event_id is not None or all(attempts)) and isinstance(committed, dict):
                # A replay returns the original committed message, including
                # its source attribution, for waiting-state reconstruction.
                payload.update(committed)
                if event_id is not None:
                    payload["event_id"] = event_id
        elif expect_response or message_type == "question":
            # A dropped question parks the run waiting for a reply that can
            # never arrive, so this is worth a warning.
            logger.warning(
                "Dropping agent outbound message for execution %s: no outbound "
                "message handler is installed (type=%r, expect_response=%s)",
                self.execution_id,
                message_type,
                expect_response,
            )
        else:
            logger.debug(
                "Dropping agent outbound message for execution %s: no outbound "
                "message handler is installed (type=%r, expect_response=%s)",
                self.execution_id,
                message_type,
                expect_response,
            )

        return payload

    async def on_pattern_start(self, *, context: Any, pattern: Any) -> None:
        if not self._cache_pattern_count and self._cache_session.phase == "finished":
            self._cache_session = _new_cache_session()
        self._cache_pattern_count += 1
        if pattern.__class__.__name__ == "ReActPattern":
            self.active_react_step_id = f"react_{uuid4().hex[:8]}"
            self.active_turn_id = self._dag_turn_id(context)
        await self._emit_pattern_trace(context=context, pattern=pattern, action="start")
        if self.tracer is None:
            return
        payload = {
            "name": self._pattern_trace_name(pattern),
            "execution_id": getattr(context, "execution_id", self.execution_id),
            "input": context.to_dict()
            if callable(getattr(context, "to_dict", None))
            else None,
            "metadata": {
                "execution_id": getattr(context, "execution_id", self.execution_id),
                "workspace_id": getattr(context, "workspace_id", None),
                "memory_session_id": getattr(context, "memory_session_id", None),
                "pattern": pattern.__class__.__name__,
            },
        }
        self.trace_runs.append(payload)
        start_trace = getattr(self.tracer, "start_trace", None)
        if callable(start_trace):
            await self._maybe_await(start_trace(**payload))

    async def on_pattern_end(
        self,
        *,
        context: Any,
        pattern: Any,
        result: dict[str, Any],
    ) -> None:
        try:
            await self._emit_pattern_trace(
                context=context,
                pattern=pattern,
                action="end",
                data={"result": result, "status": result.get("status")},
            )
            if pattern.__class__.__name__ == "ReActPattern":
                self.active_react_step_id = None
                self.active_turn_id = None
            if self.tracer is None:
                return
            finish_trace = getattr(self.tracer, "finish_trace", None)
            if callable(finish_trace):
                await self._maybe_await(
                    finish_trace(
                        name=self._pattern_trace_name(pattern),
                        status="success",
                        output=result,
                        metadata={
                            "execution_id": getattr(
                                context, "execution_id", self.execution_id
                            ),
                            "pattern": pattern.__class__.__name__,
                        },
                    )
                )
        finally:
            await self._cache_pattern_finished()

    async def on_pattern_error(
        self,
        *,
        context: Any,
        pattern: Any,
        error: Exception,
    ) -> None:
        try:
            # Set before any I/O below, so a pattern is marked as having
            # reported its own failure even if a later step here raises --
            # the runner's fallback terminal-trace reporting (see its
            # ``CheckpointPersistenceError`` guard) checks this to decide
            # whether it still needs to report the abort itself.
            self.pattern_error_reported = True
            data: dict[str, Any] = {
                "error_type": "agent_pattern_error",
                "error_message": str(error),
                "pattern": pattern.__class__.__name__,
            }
            if isinstance(error, ModelProviderError):
                data["model_error"] = error.structured_fields()
            await self._emit_trace_event(
                TraceEventType(
                    TraceScope.TASK, TraceAction.ERROR, TraceCategory.GENERAL
                ),
                task_id=self._task_id(context),
                step_id=self._step_id(context),
                data=data,
            )
            if pattern.__class__.__name__ == "ReActPattern":
                self.active_react_step_id = None
                self.active_turn_id = None
            if self.tracer is None:
                return
            finish_trace = getattr(self.tracer, "finish_trace", None)
            if callable(finish_trace):
                try:
                    await self._maybe_await(
                        finish_trace(
                            name=self._pattern_trace_name(pattern),
                            status="error",
                            output={"error": str(error)},
                            metadata={
                                "execution_id": getattr(
                                    context, "execution_id", self.execution_id
                                ),
                                "pattern": pattern.__class__.__name__,
                            },
                        )
                    )
                except Exception:
                    # Trace finalization is best-effort here: this method's job
                    # is to report ``error`` (often a CheckpointPersistenceError
                    # durability abort) to the caller. Letting a ``finish_trace``
                    # failure propagate would replace ``error`` with this
                    # unrelated exception, and the runner's typed guard would
                    # then treat the replacement as an ordinary recoverable
                    # pattern exception instead of aborting the run.
                    logger.exception(
                        "finish_trace failed while reporting a pattern error"
                    )
        finally:
            await self._cache_pattern_finished()

    async def load_committed_tool_outcome(
        self, tool_call: dict[str, Any]
    ) -> dict[str, Any] | None:
        if (
            self.tracer is None
            or getattr(self.tracer, "records_execution_events", False) is not True
            or not tool_call.get("tool_attempt_id")
        ):
            return None
        return cast(
            dict[str, Any] | None,
            await self.tracer.load_committed_tool_outcome(tool_call),
        )

    async def on_tool_start(self, *, tool_call: dict[str, Any]) -> None:
        # Count one billable action per tool invocation, at invocation time.
        # Deliberately NOT gated on tool success: success is derived from the
        # tool's own return value, and custom MCP tools are user-controlled, so
        # billing on self-reported success is trivially gamed (wrap real output
        # in {"success": false}). An invocation consumes real resources
        # (the MCP/compute round + the LLM turn that chose it) regardless of
        # outcome, so the non-gameable, resource-aligned signal is "it ran".
        # Fires once per tool, including each tool in a concurrent batch.
        try:
            from ..model.chat.token_context import add_tool_call_usage

            add_tool_call_usage(1)
        except Exception:
            logger.debug("tool-call metering failed", exc_info=True)
        is_visualization = _is_visualization_tool_call(tool_call)
        data = {
            "tool_name": tool_call.get("name"),
            "tool_params": {} if is_visualization else tool_call.get("args", {}),
            "tool_call_id": tool_call.get("id"),
            "write_class": tool_call.get("write_class") or WriteClass.UNKNOWN.value,
            "write_class_version": WRITE_CLASS_VERSION,
            **{
                key: tool_call[key]
                for key in ("assistant_message_id", "tool_attempt_id")
                if key in tool_call
            },
        }
        if tool_call.get("invocation_id"):
            data["invocation_id"] = str(tool_call["invocation_id"])
        if not is_visualization:
            assistant_content = tool_call.get("assistant_content")
            if isinstance(assistant_content, str) and assistant_content.strip():
                data["assistant_content"] = assistant_content.strip()
        turn_id = self._turn_id_from_payload(tool_call)
        if turn_id:
            data["turn_id"] = turn_id

        await self._emit_trace_event(
            TraceEventType(TraceScope.ACTION, TraceAction.START, TraceCategory.TOOL),
            task_id=self._task_id_from_payload(tool_call),
            step_id=self._step_id_from_payload(tool_call),
            data=data,
        )
        if self.tracer is None:
            return
        payload = {
            "name": f"tool.{tool_call['name']}",
            "execution_id": tool_call.get("id"),
            "metadata": {
                "arguments": {} if is_visualization else tool_call.get("args", {})
            },
        }
        self.spans.append(payload)
        start_span = getattr(self.tracer, "start_span", None)
        if callable(start_span):
            await self._maybe_await(start_span(**payload))

    async def on_tool_end(self, *, tool_call: dict[str, Any], result: Any) -> None:
        turn_id = self._turn_id_from_payload(tool_call)
        is_visualization = _is_visualization_tool_call(tool_call)
        if tool_result_waits_for_user(result):
            data = {
                "tool_name": tool_call.get("name"),
                "tool_params": {} if is_visualization else tool_call.get("args", {}),
                "tool_call_id": tool_call.get("id"),
                **{
                    key: tool_call[key]
                    for key in (
                        "assistant_message_id",
                        "tool_attempt_id",
                        "during_stop",
                    )
                    if key in tool_call
                },
                "result": result,
                "success": False,
                "status": WAITING_FOR_USER_STATUS,
                "control_state": WAITING_FOR_USER_STATUS,
            }
            if tool_call.get("invocation_id"):
                data["invocation_id"] = str(tool_call["invocation_id"])
            if turn_id:
                data["turn_id"] = turn_id
            await self._emit_trace_event(
                TraceEventType(
                    TraceScope.ACTION,
                    TraceAction.END,
                    TraceCategory.TOOL,
                ),
                task_id=self._task_id_from_payload(tool_call),
                step_id=self._step_id_from_payload(tool_call),
                data=data,
            )
            await self._finish_tool_span(
                tool_call=tool_call,
                status=WAITING_FOR_USER_STATUS,
                output=result,
            )
            return

        success = self._tool_result_success(result)
        if not success:
            await self.on_tool_error(
                tool_call=tool_call,
                error=self._tool_result_error(result),
                result=result,
            )
            return

        data = {
            "tool_name": tool_call.get("name"),
            "tool_params": {} if is_visualization else tool_call.get("args", {}),
            "tool_call_id": tool_call.get("id"),
            **{
                key: tool_call[key]
                for key in (
                    "assistant_message_id",
                    "tool_attempt_id",
                    "duration_ms",
                )
                if key in tool_call
            },
            "result": result,
            "success": True,
        }
        if tool_call.get("invocation_id"):
            data["invocation_id"] = str(tool_call["invocation_id"])
        if turn_id:
            data["turn_id"] = turn_id
        await self._emit_trace_event(
            TraceEventType(TraceScope.ACTION, TraceAction.END, TraceCategory.TOOL),
            task_id=self._task_id_from_payload(tool_call),
            step_id=self._step_id_from_payload(tool_call),
            data=data,
        )
        await self._finish_tool_span(
            tool_call=tool_call,
            status="success",
            output=result,
        )

    async def on_tool_error(
        self,
        *,
        tool_call: dict[str, Any],
        error: Exception,
        result: Any | None = None,
    ) -> None:
        # One failed invocation, counted beside the per-invocation tool-call
        # counter so a run's usage says how many of its tool calls failed.
        try:
            from ..model.chat.token_context import add_tool_error_usage

            add_tool_error_usage(1)
        except Exception:
            logger.debug("tool error usage counter failed", exc_info=True)
        data = {
            "error_type": "agent_tool_error",
            "error": str(error),
            "error_message": str(error),
            "tool_name": tool_call.get("name"),
            "tool_call_id": tool_call.get("id"),
            **{
                key: tool_call[key]
                for key in (
                    "assistant_message_id",
                    "tool_attempt_id",
                    "duration_ms",
                )
                if key in tool_call
            },
        }
        if tool_call.get("invocation_id"):
            data["invocation_id"] = str(tool_call["invocation_id"])
        if tool_call.get("during_stop"):
            # The next turn names the call by its arguments, as for a cut call.
            data["during_stop"] = True
            data["tool_params"] = tool_call.get("args", {})
        if result is not None:
            data["result"] = result
        failure_code = normalize_tool_failure_code(
            result.get("failure_code") if isinstance(result, dict) else None
        )
        if failure_code is not None:
            data["failure_code"] = failure_code
        turn_id = self._turn_id_from_payload(tool_call)
        if turn_id:
            data["turn_id"] = turn_id

        await self._emit_trace_event(
            TraceEventType(TraceScope.ACTION, TraceAction.ERROR, TraceCategory.TOOL),
            task_id=self._task_id_from_payload(tool_call),
            step_id=self._step_id_from_payload(tool_call),
            data=data,
        )
        await self._finish_tool_span(
            tool_call=tool_call,
            status="error",
            output={"error": str(error)},
        )

    async def on_tool_cancelled(
        self,
        *,
        tool_call: dict[str, Any],
        reason: str | None = None,
        outcome_unknown: bool | None = None,
    ) -> None:
        """Close an in-flight tool trace without reporting a pause as an error.

        ``outcome_unknown`` is given only when a stop cut the call. It is then
        stored with the event, and the reason is stored as its ``error`` too,
        because the step ends there instead of being resumed.
        """

        cancellation_reason = reason or "Tool execution interrupted"
        is_visualization = _is_visualization_tool_call(tool_call)
        data: dict[str, Any] = {
            "tool_name": tool_call.get("name"),
            "tool_params": {} if is_visualization else tool_call.get("args", {}),
            "tool_call_id": tool_call.get("id"),
            **{
                key: tool_call[key]
                for key in ("assistant_message_id", "tool_attempt_id")
                if key in tool_call
            },
            "success": False,
            "interrupted": True,
            "interrupt_reason": cancellation_reason,
        }
        if outcome_unknown is not None:
            data["outcome_unknown"] = outcome_unknown
            data["error"] = cancellation_reason
        if tool_call.get("invocation_id"):
            data["invocation_id"] = str(tool_call["invocation_id"])
        turn_id = self._turn_id_from_payload(tool_call)
        if turn_id:
            data["turn_id"] = turn_id
        await self._emit_trace_event(
            TraceEventType(TraceScope.ACTION, TraceAction.END, TraceCategory.TOOL),
            task_id=self._task_id_from_payload(tool_call),
            step_id=self._step_id_from_payload(tool_call),
            data=data,
        )
        await self._finish_tool_span(
            tool_call=tool_call,
            status="cancelled",
            output={
                "interrupted": True,
                "reason": cancellation_reason,
            },
        )

    async def _finish_tool_span(
        self,
        *,
        tool_call: dict[str, Any],
        status: str,
        output: Any,
    ) -> None:
        """Finish one tool span with the common tracer bookkeeping."""

        if self.tracer is None:
            return
        payload = {
            "name": f"tool.{tool_call['name']}",
            "status": status,
            "output": output,
        }
        self.finished_spans.append(payload)
        finish_span = getattr(self.tracer, "finish_span", None)
        if callable(finish_span):
            await self._maybe_await(finish_span(**payload))

    def _tool_result_success(self, result: Any) -> bool:
        return tool_result_succeeded(result)

    def _tool_result_error(self, result: Any) -> Exception:
        if isinstance(result, dict):
            message = result.get("error") or result.get("message") or str(result)
        else:
            message = str(result)
        return RuntimeError(message)

    async def on_llm_start(
        self,
        *,
        context: Any,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        event_metadata = metadata or {}
        tracing = callable(getattr(self.tracer, "trace_event", None))
        run_id = inference_diagnostics.run_id()
        if tracing or run_id:
            if self._prompt_prefix_observer is None:
                self._prompt_prefix_observer = PromptPrefixObserver()
            observation = self._prompt_prefix_observer.observe(
                messages,
                tools,
                scope=(
                    str(getattr(context, "execution_id", "")),
                    str(event_metadata.get("step_id") or self._step_id(context)),
                    str(event_metadata.get("selected_model") or ""),
                ),
                call_kind=call_kind_from_metadata(event_metadata),
                phase=str(event_metadata.get("phase") or ""),
            )
            if run_id:
                inference_diagnostics.note_prefix(observation)
            if tracing:
                if metadata is not None:
                    metadata[PROMPT_PREFIX_KEY] = observation
                event_metadata = {**event_metadata, PROMPT_PREFIX_KEY: observation}
        if PROMPT_COMPOSITION_KEY not in event_metadata:
            # Call sites without tool-origin knowledge (compaction) still get
            # sizes. Written into the caller's dict so the matching
            # llm_call_end carries it too.
            fallback = build_prompt_composition(
                messages,
                tools,
                call_kind=call_kind_from_metadata(event_metadata),
                iteration=event_metadata.get("iteration"),
            )
            if metadata is not None:
                metadata[PROMPT_COMPOSITION_KEY] = fallback
            event_metadata = {**event_metadata, PROMPT_COMPOSITION_KEY: fallback}
        context_data: dict[str, Any] = {
            "context_messages_count": len(messages),
            "tools_count": len(tools or []),
            "context_preview": messages[-5:],
            **event_metadata,
        }
        if run_id:
            context_data["inference_run_id"] = run_id
        # Surface current context size vs. the compaction threshold so the UI
        # can show final provider-payload usage, including dynamic system content.
        estimate = getattr(context, "estimate_context_tokens", None)
        if callable(estimate):
            try:
                context_data["context_tokens"] = estimate(messages, tools)
            except Exception:  # noqa: BLE001 - gauge metadata must never break the call
                pass
        compact_config = getattr(context, "compact_config", None)
        threshold = getattr(compact_config, "threshold", None)
        if isinstance(threshold, int) and threshold > 0:
            context_data["context_threshold"] = threshold
        composition = event_metadata.get(PROMPT_COMPOSITION_KEY)
        if isinstance(composition, dict):
            logger.info(
                "LLM call prompt composition. execution_id=%s composition=%s",
                getattr(context, "execution_id", None),
                json.dumps(composition, sort_keys=True, separators=(",", ":")),
            )
        await self._emit_trace_event(
            TraceEventType(TraceScope.ACTION, TraceAction.START, TraceCategory.LLM),
            task_id=str(event_metadata.get("task_id") or self._task_id(context)),
            step_id=str(event_metadata.get("step_id") or self._step_id(context)),
            data=context_data,
        )

    async def on_llm_end(
        self,
        *,
        context: Any,
        response: Any,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        event_metadata = metadata or {}
        usage = self._extract_token_usage(response)
        if usage is not None and callable(getattr(context, "record_llm_usage", None)):
            context.record_llm_usage(
                input_tokens=usage[0],
                output_tokens=usage[1],
                prompt_message_count=len(getattr(context, "messages", [])),
            )
        cached_tokens = self._extract_cached_tokens(response)
        finish_reason = self._get_value(response, "finish_reason")
        usage_missing = self._get_value(response, "usage_missing") is True
        stream_fallback = self._get_value(response, "stream_fallback")
        stream_finish_reason = self._get_value(response, "stream_finish_reason")
        stream_aborted = self._get_value(response, STREAM_ABORTED_KEY)
        stream_usage = self._get_value(response, "stream_usage")
        await self._emit_trace_event(
            TraceEventType(TraceScope.ACTION, TraceAction.END, TraceCategory.LLM),
            task_id=str(event_metadata.get("task_id") or self._task_id(context)),
            step_id=str(event_metadata.get("step_id") or self._step_id(context)),
            data={
                "response": self._short_response(response),
                "success": True,
                **(
                    {
                        "input_tokens": usage[0],
                        "output_tokens": usage[1],
                        "total_tokens": usage[0] + usage[1],
                    }
                    if usage is not None
                    else {}
                ),
                **({"cached_input_tokens": cached_tokens} if cached_tokens else {}),
                **(
                    {"finish_reason": finish_reason}
                    if isinstance(finish_reason, str) and finish_reason
                    else {}
                ),
                **({"usage_missing": True} if usage_missing else {}),
                **(
                    {"stream_fallback": stream_fallback}
                    if isinstance(stream_fallback, str) and stream_fallback
                    else {}
                ),
                **(
                    {"stream_finish_reason": stream_finish_reason}
                    if isinstance(stream_finish_reason, str) and stream_finish_reason
                    else {}
                ),
                **(
                    {STREAM_ABORTED_KEY: stream_aborted}
                    if isinstance(stream_aborted, str) and stream_aborted
                    else {}
                ),
                **(
                    {"stream_usage": dict(stream_usage)}
                    if isinstance(stream_usage, dict) and stream_usage
                    else {}
                ),
                **event_metadata,
            },
        )

    def _extract_token_usage(self, response: Any) -> tuple[int, int] | None:
        usage = self._get_value(response, "usage")
        if usage is not None:
            input_tokens = self._first_int(
                usage, ("prompt_tokens", "input_tokens", "prompt_token_count")
            )
            output_tokens = self._first_int(
                usage,
                (
                    "completion_tokens",
                    "output_tokens",
                    "candidates_token_count",
                    "completion_token_count",
                ),
            )
            if input_tokens > 0 or output_tokens > 0:
                return input_tokens, output_tokens

        usage_metadata = self._get_value(response, "usage_metadata")
        if usage_metadata is not None:
            input_tokens = self._first_int(
                usage_metadata, ("prompt_token_count", "prompt_tokens", "input_tokens")
            )
            output_tokens = self._first_int(
                usage_metadata,
                ("candidates_token_count", "completion_tokens", "output_tokens"),
            )
            if input_tokens > 0 or output_tokens > 0:
                return input_tokens, output_tokens

        return None

    def _extract_cached_tokens(self, response: Any) -> int:
        """Prompt-cache-hit tokens from a response's usage payload, 0 if absent."""
        usage = self._get_value(response, "usage")
        if usage is None:
            return 0
        direct = self._first_int(
            usage, ("cached_input_tokens", "cache_read_input_tokens")
        )
        if direct > 0:
            return direct
        return extract_cached_input_tokens(usage)

    def _first_int(self, source: Any, keys: tuple[str, ...]) -> int:
        for key in keys:
            value = self._get_value(source, key)
            if isinstance(value, int):
                return value
            if isinstance(value, float):
                return int(value)
        return 0

    def _get_value(self, source: Any, key: str) -> Any:
        if isinstance(source, dict):
            return source.get(key)
        return getattr(source, key, None)

    async def on_llm_error(
        self,
        *,
        context: Any,
        error: Exception,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        event_metadata = metadata or {}
        protocol_metadata: dict[str, Any] = {}
        if isinstance(error, LLMToolProtocolError):
            protocol_metadata = {
                "protocol_provider": error.provider,
                "protocol_code": error.code,
            }
            if error.details:
                protocol_metadata["protocol_details"] = error.details
        await self._emit_trace_event(
            TraceEventType(TraceScope.ACTION, TraceAction.ERROR, TraceCategory.LLM),
            task_id=str(event_metadata.get("task_id") or self._task_id(context)),
            step_id=str(event_metadata.get("step_id") or self._step_id(context)),
            data={
                "error_type": "agent_llm_error",
                "error": str(error),
                "error_message": str(error),
                "success": False,
                **protocol_metadata,
                **event_metadata,
            },
        )

    async def _run_compact_llm_call(
        self,
        llm: Any,
        *,
        messages: list[dict[str, Any]],
        max_tokens: int,
        metadata: dict[str, Any],
        outcome: dict[str, Any],
    ) -> Any:
        """Ask for a summary, and if the budget was the problem, ask for less.

        The requested budget is derived from the compaction threshold, which
        follows the model's *input* window; providers cap the *output*
        separately and much lower, and nothing in the model config records
        that limit -- the one number stored per model is a default to send,
        not a ceiling the model can produce. So the budget is a guess, and a
        wrong guess previously meant the whole summary was abandoned and
        compaction fell back to dropping messages, which is the outcome this
        whole path exists to avoid.

        Retrying smaller lets the provider answer the question we cannot:
        ``COMPACT_SUMMARY_MIN_TOKENS`` is the floor the code used before the
        budget was raised, so it is a value known to have worked. This also
        keeps a future mis-set ceiling from silently costing the summary.
        """
        try:
            return await self.run_llm_call(
                llm, messages=messages, max_tokens=max_tokens
            )
        except LLMCallInterrupted:
            raise
        except Exception as exc:  # noqa: BLE001
            if is_context_length_error(exc):
                raise
            budgets = [
                budget
                for budget in COMPACT_SUMMARY_FALLBACK_BUDGETS
                if budget < max_tokens
            ]
            if not budgets:
                raise
            if _budget_cannot_help(exc):
                # Transient by class -- the LLM object is already wrapped in
                # backoff retries, so reaching here means those are spent --
                # or a guarded model's failure that is not about the budget.
                # Sending the same request again with a smaller output budget
                # would not address the cause and would double an outage's
                # cost, for a fallback that is free.
                raise
            if self._interrupt_requested:
                raise
            first_exc = exc
            for budget in budgets:
                logger.warning(
                    "Context compaction summary failed at max_tokens=%d; "
                    "retrying at %d. Error: %s",
                    max_tokens,
                    budget,
                    exc,
                )
                try:
                    response = await self.run_llm_call(
                        llm, messages=messages, max_tokens=budget
                    )
                except LLMCallInterrupted:
                    raise
                except Exception as retry_exc:  # noqa: BLE001
                    exc = retry_exc
                    if (
                        is_context_length_error(retry_exc)
                        or _budget_cannot_help(retry_exc)
                        or self._interrupt_requested
                    ):
                        break
                    continue
                metadata["compact_budget_reduced_to"] = budget
                outcome["compact_budget_reduced_to"] = budget
                return response
            # Surface the last failure, chained to the first: the first one is
            # the one that says the budget was suspect.
            raise exc from first_exc

    async def compact_context_if_needed(
        self,
        *,
        context: Any,
        llm: Any = None,
        metadata: dict[str, Any] | None = None,
    ) -> Any:
        llm_compact_request_if_needed = getattr(
            context, "build_llm_compact_request_if_needed", None
        )
        compact_with_llm_response = getattr(context, "compact_with_llm_response", None)
        compact_if_needed = getattr(context, "compact_if_needed", None)
        result = None
        # Set when the summary path ran but produced nothing usable, so the
        # message-dropping fallback below can say why it is running. The error
        # path already records ``llm_compact_error``; without this, a summary
        # that was requested, paid for, and then discarded -- an empty
        # completion, or a reasoning trace the client marked as substituted --
        # is indistinguishable in the trace from compaction that never tried
        # to summarize at all.
        unusable_summary_metadata: dict[str, Any] | None = None
        # Cleared as soon as a usable summary path exists -- a model with a
        # ``chat`` method plus a context that implements the compact protocol.
        # It is deliberately NOT tied to a summary actually being attempted: a
        # context that declines to build a request (nothing visible to
        # summarize) had a summarizer available and must not be reported as
        # lacking one. Reaching the fallback with this still set means no
        # summarizer was reachable at all, which the trace previously could
        # not distinguish from a summary that was attempted and failed.
        summary_unavailable_metadata: dict[str, Any] | None = {
            "llm_summary_unavailable": True,
        }
        # Written by ``_run_compact_llm_call`` when it had to lower the
        # budget, so the compact trace event can say so alongside the other
        # degrade markers.
        compact_outcome: dict[str, Any] = {}
        compaction_blocked = False
        if (
            llm is not None
            and callable(getattr(llm, "chat", None))
            and callable(llm_compact_request_if_needed)
            and callable(compact_with_llm_response)
        ):
            summary_unavailable_metadata = None
            context_window = getattr(llm, "context_window", None)
            request = llm_compact_request_if_needed(context_window=context_window)
            if request is not None:
                request_metadata = request.get("metadata") or {}
                if request.get("blocked"):
                    compaction_blocked = True
                    message_count = len(getattr(context, "messages", ()))
                    result = CompactResult(
                        compacted=False,
                        original_count=message_count,
                        final_count=message_count,
                        strategy="none",
                        metadata={
                            **request_metadata,
                            "fallback_suppressed": True,
                        },
                    )
                    if request_metadata.get(LLM_COMPACT_CONTEXT_WINDOW_UNKNOWN_KEY):
                        # Not a fit problem: the compact model row has no
                        # context_window, so no summary request can be sized
                        # and compaction stays off until the column is set.
                        # Once per model: the context stays over threshold, so
                        # this branch recurs on every iteration otherwise.
                        model_key = compact_model_key(llm)
                        warn_once_per_model(
                            COMPACT_MODEL_WARNING_KEY_PREFIX + model_key,
                            "Compact model %s has no context_window; context "
                            "compaction is disabled until it is set on the "
                            "model. First seen on execution_id=%s",
                            model_key,
                            getattr(context, "execution_id", None),
                        )
                    elif request_metadata.get(LLM_COMPACT_TOKENIZER_UNAVAILABLE_KEY):
                        logger.warning(
                            "Context compaction could not count the compact "
                            "request's tokens (%s); preserving the original "
                            "context. execution_id=%s",
                            request_metadata.get("compact_tokenizer_error_type"),
                            getattr(context, "execution_id", None),
                        )
                    else:
                        logger.warning(
                            "Context compaction request cannot fit the compact "
                            "model window without discarding unrecoverable "
                            "messages; preserving the original context. "
                            "execution_id=%s",
                            getattr(context, "execution_id", None),
                        )
                else:
                    llm_metadata = {
                        **request_metadata,
                        "purpose": "context_compaction",
                    }
                    try:
                        await self.on_llm_start(
                            context=context,
                            messages=request["messages"],
                            metadata=llm_metadata,
                        )
                        response = await self._run_compact_llm_call(
                            llm,
                            messages=request["messages"],
                            max_tokens=request["max_tokens"],
                            metadata=llm_metadata,
                            outcome=compact_outcome,
                        )
                        await self.on_llm_end(
                            context=context,
                            response=response,
                            metadata=llm_metadata,
                        )
                        result = compact_with_llm_response(
                            response,
                            llm=llm,
                            original_tokens=request.get("original_tokens"),
                        )
                        for key, value in request_metadata.items():
                            result.metadata.setdefault(key, value)
                        result.metadata.update(compact_outcome)
                        if not getattr(result, "compacted", False):
                            logger.warning(
                                "Context compaction summary was unusable; falling "
                                "back to dropping messages. execution_id=%s",
                                getattr(context, "execution_id", None),
                            )
                            unusable_summary_metadata = {
                                "llm_summary_unusable": True,
                                **request_metadata,
                            }
                    except (LLMCallInterrupted, ExecutionEventPersistenceError):
                        raise
                    except Exception as exc:  # noqa: BLE001
                        await self.on_llm_error(
                            context=context,
                            error=exc,
                            metadata=llm_metadata,
                        )
                        if not callable(compact_if_needed):
                            raise
                        if is_context_length_error(exc):
                            compaction_blocked = True
                            message_count = len(getattr(context, "messages", ()))
                            result = CompactResult(
                                compacted=False,
                                original_count=message_count,
                                final_count=message_count,
                                strategy="none",
                                metadata={
                                    **request_metadata,
                                    "llm_compact_error": str(exc),
                                    "llm_compact_context_length_error": True,
                                    "fallback_suppressed": True,
                                },
                            )
                        else:
                            result = compact_if_needed()
                            result.metadata["llm_compact_error"] = str(exc)
                            result.metadata["fallback_strategy"] = result.strategy
                            result.metadata.update(request_metadata)

        # Backstop. ``compact_if_needed`` drops the oldest messages outright,
        # so it runs only after summarization was skipped, errored, or came
        # back unusable -- never as an alternative worth choosing.
        if not compaction_blocked and (
            result is None or not getattr(result, "compacted", False)
        ):
            if not callable(compact_if_needed):
                return result
            result = compact_if_needed()
            if inspect.isawaitable(result):
                result = await result
            # ``compacted`` is True even when the tail window already held
            # every message and nothing was removed, so it cannot stand in for
            # "messages were dropped" -- claiming a drop that did not happen
            # would be the same kind of lie this marker exists to prevent.
            removed_count = (getattr(result, "metadata", None) or {}).get(
                "removed_count", 0
            )
            fallback_metadata = unusable_summary_metadata
            if fallback_metadata is None and removed_count > 0:
                fallback_metadata = summary_unavailable_metadata
                if fallback_metadata is not None:
                    logger.warning(
                        "Context compaction found no reachable summary path "
                        "(no compact model, or a context that cannot build a "
                        "compact request); dropping messages instead. "
                        "execution_id=%s",
                        getattr(context, "execution_id", None),
                    )
            if result is not None and fallback_metadata is not None:
                result.metadata.update(fallback_metadata)
                result.metadata["fallback_strategy"] = result.strategy

        if result is None:
            return None
        if inspect.isawaitable(result):
            result = await result
        if not getattr(result, "compacted", False):
            return result

        event_metadata = metadata or {}
        compact_data = {
            "compact_type": "execution_context",
            "strategy": getattr(result, "strategy", None),
            "original_count": getattr(result, "original_count", None),
            "final_count": getattr(result, "final_count", None),
            **(getattr(result, "metadata", None) or {}),
            **event_metadata,
        }
        await self._emit_trace_event(
            TraceEventType(TraceScope.ACTION, TraceAction.START, TraceCategory.COMPACT),
            task_id=str(event_metadata.get("task_id") or self._task_id(context)),
            step_id=str(event_metadata.get("step_id") or self._step_id(context)),
            data=compact_data,
        )
        await self._emit_trace_event(
            TraceEventType(TraceScope.ACTION, TraceAction.END, TraceCategory.COMPACT),
            task_id=str(event_metadata.get("task_id") or self._task_id(context)),
            step_id=str(event_metadata.get("step_id") or self._step_id(context)),
            data={**compact_data, "success": True},
        )
        return result

    def _with_dag_turn_id(
        self, context: Any, data: dict[str, Any] | None
    ) -> dict[str, Any]:
        turn_id = self._dag_turn_id(context)
        if not turn_id:
            return dict(data or {})
        return {"turn_id": turn_id, **(data or {})}

    async def on_dag_step_start(
        self,
        *,
        context: Any,
        step_id: str,
        data: dict[str, Any] | None = None,
    ) -> None:
        await self._emit_trace_event(
            TraceEventType(TraceScope.STEP, TraceAction.START, TraceCategory.DAG),
            task_id=self._task_id(context),
            step_id=step_id,
            data=self._with_dag_turn_id(context, data),
        )

    async def on_dag_step_end(
        self,
        *,
        context: Any,
        step_id: str,
        data: dict[str, Any] | None = None,
    ) -> None:
        await self._emit_trace_event(
            TraceEventType(TraceScope.STEP, TraceAction.END, TraceCategory.DAG),
            task_id=self._task_id(context),
            step_id=step_id,
            data=self._with_dag_turn_id(context, data),
        )

    async def on_dag_execution(
        self,
        *,
        context: Any,
        phase: str,
        data: dict[str, Any] | None = None,
    ) -> None:
        await self._emit_trace_event(
            TraceEventType(TraceScope.TASK, TraceAction.UPDATE, TraceCategory.DAG),
            task_id=self._task_id(context),
            data={"phase": phase, **self._with_dag_turn_id(context, data)},
        )

    def _build_checkpoint_payload(
        self,
        *,
        label: str,
        context: Any,
        pattern: Any,
        status: str | None,
        metadata: dict[str, Any] | None,
    ) -> dict[str, Any]:
        execution_id = getattr(context, "execution_id", None) or self.execution_id
        pattern_state: dict[str, Any] | None = None
        get_state = getattr(pattern, "get_state", None)
        if callable(get_state):
            pattern_state = get_state()

        budget = active_execution_budget.get()
        if budget is not None and isinstance(context, ExecutionContext):
            context.execution_budget = budget.checkpoint_state()
        context_payload = (
            context.to_dict() if callable(getattr(context, "to_dict", None)) else None
        )
        execution_snapshot: dict[str, Any] | None = None
        get_execution_snapshot = getattr(pattern, "get_execution_snapshot", None)
        if callable(get_execution_snapshot):
            execution_snapshot = get_execution_snapshot(context)

        payload = {
            "type": "checkpoint",
            "label": label,
            "execution_id": execution_id,
            "pattern": pattern.__class__.__name__,
            "pattern_state": pattern_state,
            "context": context_payload,
            "status": status or getattr(pattern, "status", None),
            "metadata": metadata or {},
        }
        if execution_snapshot is not None:
            payload["execution_snapshot"] = execution_snapshot
        return payload

    async def _emit_checkpoint(self, payload: dict[str, Any]) -> None:
        if self.tracer is None:
            return

        # Normalize here rather than only in ``TraceCheckpointStore``: that
        # wrapper is applied in exactly one place (``xagent/service.py``), so
        # the fallback ``PatternRuntime`` constructions in ``auto.py``,
        # ``react.py`` and ``dag.py`` talk to a bare tracer and would otherwise
        # surface a raw writer exception. DAG only treats
        # ``CheckpointPersistenceError`` as a durability failure; anything else
        # is swallowed by its generic handler into a permanent step failure.
        #
        # ``CheckpointPersistenceError`` is re-raised untouched so an error the
        # store already normalized is not wrapped twice, and ``BaseException``
        # is not caught at all so cancellation / ``SystemExit`` /
        # ``KeyboardInterrupt`` keep their control-flow semantics.
        try:
            await self._write_checkpoint_to_tracer(payload)
        except CheckpointPersistenceError:
            raise
        except Exception as exc:
            raise CheckpointPersistenceError(
                "Checkpoint writer failed before persistence was confirmed."
            ) from exc

    async def _write_checkpoint_to_tracer(self, payload: dict[str, Any]) -> None:
        checkpoint = getattr(self.tracer, "checkpoint", None)
        if callable(checkpoint):
            await self._maybe_await(checkpoint(**payload))
            return

        write_checkpoint = getattr(self.tracer, "write_checkpoint", None)
        if callable(write_checkpoint):
            await self._maybe_await(write_checkpoint(payload))
            return

        trace_event = getattr(self.tracer, "trace_event", None)
        if callable(trace_event):
            # Write through ``TraceCheckpointStore`` rather than emitting the
            # event here. Asking a plain event tracer for persisted delivery
            # only proves its handlers ran; it does not make a task-scoped
            # event carrying the raw payload a *readable* checkpoint. The
            # checkpoint readers select on the canonical envelope -- system
            # scope, ``checkpoint_type`` in ``READABLE_CHECKPOINT_TYPES``, and
            # a ``snapshot`` dict -- so a raw event is dropped by
            # ``EphemeralCheckpointTraceHandler`` and filtered out of the
            # database checkpoint lookup. A cold resume would then find no
            # checkpoint and could replay non-idempotent work, even though
            # this call reported success.
            #
            # The store also keeps the capability check: it raises
            # ``CheckpointPersistenceError`` when ``trace_event`` cannot
            # accept ``require_persisted``, when a genuine ``Tracer`` has no
            # handler that can answer a checkpoint read (a ``Tracer`` wired
            # with only observational handlers such as
            # ``ConsoleTraceHandler`` would otherwise dispatch cleanly and
            # return an event id without ever being able to survive a cold
            # resume), and when the write returns no event id. Nothing is
            # double-wrapped, because a tracer that is already a
            # ``TraceCheckpointStore`` exposes ``checkpoint`` and returns at
            # the first branch above.
            await TraceCheckpointStore(self.tracer, require_persisted=True).save(
                payload
            )
            return

        # No writer capability at all: the tracer does spans only, which is
        # the same "checkpointing is not configured" mode as ``tracer=None``
        # above, and is treated the same way rather than failing the run.
        # Raising here would break every execution that passes an
        # observability-only tracer (see the span-only tracer in
        # ``test_react.py``), which is a supported shape.
        #
        # The case just above is different and does raise: a tracer that
        # exposes an event writer but cannot be asked for persisted delivery
        # is claiming to record the checkpoint without being able to promise
        # it survives, and that claim must not be reported as durable.
        return

    async def _maybe_await(self, result: Any) -> None:
        if inspect.isawaitable(result):
            await result

    async def _emit_pattern_trace(
        self,
        *,
        context: Any,
        pattern: Any,
        action: str,
        data: dict[str, Any] | None = None,
    ) -> None:
        category = self._pattern_category(pattern)
        if category is None:
            return
        event_action = TraceAction.START if action == "start" else TraceAction.END
        await self._emit_trace_event(
            TraceEventType(TraceScope.TASK, event_action, category),
            task_id=self._task_id(context),
            step_id=self._step_id(context),
            data={
                "pattern": pattern.__class__.__name__,
                **(data or {}),
            },
        )

    async def _emit_trace_event(
        self,
        event_type: Any,
        *,
        task_id: str | None = None,
        step_id: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        if self.tracer is None:
            return
        trace_event = getattr(self.tracer, "trace_event", None)
        if not callable(trace_event):
            return
        if self.output_guardrail is not None:
            # Keep diagnostic and recovery facts server-side; LLM/tool trace
            # bodies can contain the candidate before final delivery approves it.
            data = {**(data or {}), "__audit_only__": True}
        # Cap LLM event payloads at the tracer boundary. The normalizer
        # preserves reserved control / routing / metrics fields and only
        # truncates bulky content (messages, response, tool_calls, ...).
        # Non-LLM categories (TOOL / DAG / REACT / COMPACT / GENERAL)
        # pass through unchanged.
        if (
            data
            and getattr(event_type, "category", None) == TraceCategory.LLM
            and getattr(self.tracer, "records_execution_events", False) is not True
        ):
            data = normalize_llm_trace_payload(data)
        try:
            await self._maybe_await(
                trace_event(
                    event_type,
                    task_id=task_id or self.execution_id,
                    step_id=step_id,
                    data=data or {},
                )
            )
        except ExecutionEventPersistenceError:
            raise
        except Exception:
            # UI trace events are best-effort; checkpoint persistence remains strict.
            return

    def _pattern_category(self, pattern: Any) -> TraceCategory | None:
        name = pattern.__class__.__name__
        if name == "DAGPattern":
            return TraceCategory.DAG
        if name == "ReActPattern":
            return TraceCategory.REACT
        return None

    def _task_id(self, context: Any) -> str | None:
        return str(getattr(context, "execution_id", None) or self.execution_id or "")

    def _dag_turn_id(self, context: Any) -> str | None:
        # Identifies "which turn's DAG execution is this" to consumers (the
        # frontend Progress panel distinguishes one run from the next by
        # this) - reuses the existing turn_id already established on each
        # user Message's own metadata (AgentRunner.inject_user_message's
        # _ensure_user_message_turn_id), which is guaranteed fresh per turn.
        # Deliberately NOT stashed in context.metadata instead: that dict is
        # scoped to the whole execution/task, not one turn - it's carried
        # across every follow-up message in the task (reused from the context
        # cache while a run or injection holds it, otherwise restored from the
        # checkpoint), so a value stored there would persist unchanged into
        # turn 2, 3, etc., never actually distinguishing runs.
        messages = getattr(context, "messages", None) or []
        for message in reversed(messages):
            if getattr(message, "role", None) != "user":
                continue
            metadata = getattr(message, "metadata", None)
            if isinstance(metadata, dict) and metadata.get("turn_id"):
                return str(metadata["turn_id"])
            return None
        return None

    def _step_id(self, context: Any) -> str:
        metadata = getattr(context, "metadata", None)
        if isinstance(metadata, dict) and metadata.get("dag_step_id"):
            return str(metadata["dag_step_id"])
        if self.active_react_step_id:
            return self.active_react_step_id
        return self._task_id(context) or "root"

    def _task_id_from_payload(self, payload: dict[str, Any]) -> str | None:
        return str(payload.get("task_id") or self.execution_id or "")

    def _step_id_from_payload(self, payload: dict[str, Any]) -> str:
        return str(
            payload.get("step_id")
            or payload.get("dag_step_id")
            or self.active_react_step_id
            or payload.get("task_id")
            or self.execution_id
            or "root"
        )

    def _turn_id_from_payload(self, payload: dict[str, Any]) -> str | None:
        # Mirrors _step_id_from_payload's shape: a tool_call dict is stamped
        # with "turn_id" before reaching on_tool_start/on_tool_end/
        # on_tool_error (_with_runtime_step's sibling in react.py, and
        # _DAGStepRuntime.active_turn_id for DAG steps), so the payload is
        # the primary source; self.active_turn_id is the fallback for a
        # payload that predates that stamping.
        turn_id = payload.get("turn_id") or self.active_turn_id
        return str(turn_id) if turn_id else None

    def _short_response(self, response: Any) -> Any:
        if isinstance(response, str):
            return response
        if isinstance(response, dict):
            return {
                key: response.get(key)
                for key in ("content", "answer", "output", "message", "tool_calls")
                if key in response
            }
        return str(response)

    def _pattern_trace_name(self, pattern: Any) -> str:
        del pattern
        return "agent.task"


def load_pattern_checkpoint(pattern: Any, checkpoint: dict[str, Any] | None) -> None:
    """Restore a pattern from a checkpoint when the payload matches it."""
    if not checkpoint:
        return
    if checkpoint.get("pattern") not in {None, pattern.__class__.__name__}:
        return

    load_state = getattr(pattern, "load_state", None)
    state = checkpoint.get("pattern_state")
    if callable(load_state) and isinstance(state, dict):
        load_state(state)
