from __future__ import annotations

import inspect
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, cast

from .trace import TraceAction, TraceCategory, TraceEventType, Tracer, TraceScope

CHECKPOINT_TYPE = "agent_execution_checkpoint"
LEGACY_CHECKPOINT_TYPES = frozenset({"agent_v2_execution_checkpoint"})
READABLE_CHECKPOINT_TYPES = frozenset({CHECKPOINT_TYPE, *LEGACY_CHECKPOINT_TYPES})
CHECKPOINT_SCHEMA_VERSION = 1
CHECKPOINT_READER_METHODS = (
    "load_latest_checkpoint",
    "get_latest_checkpoint",
    "latest_checkpoint",
)


CHECKPOINT_EVENT_TYPE = TraceEventType(
    TraceScope.SYSTEM,
    TraceAction.UPDATE,
    TraceCategory.GENERAL,
)


def checkpoint_execution_id(data: dict[str, Any]) -> str:
    """Canonical execution id of a checkpoint event payload.

    ``_event_payload`` writes ``root_execution_id`` and ``execution_id``
    identically today; this helper is the single place that defines the
    precedence (root first, then the flat field, then the snapshot's own id)
    so readers, pruning, and the storage encoder cannot drift apart.
    """
    snapshot = data.get("snapshot")
    nested = snapshot.get("execution_id") if isinstance(snapshot, dict) else None
    return str(
        data.get("root_execution_id") or data.get("execution_id") or nested or ""
    )


def supports_kwarg(method: Any, name: str) -> bool:
    """Whether ``method`` accepts ``name`` as a keyword argument.

    Used to decide whether a duck-typed tracer can be asked for persisted
    delivery before it is treated as a durable checkpoint writer.
    """
    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        return False
    return name in signature.parameters or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )


class CheckpointPersistenceError(RuntimeError):
    """Raised when a checkpoint cannot be durably persisted."""


class ExecutionEventPersistenceError(CheckpointPersistenceError):
    """An execution fact failed to commit; apply the checkpoint abort policy."""


class CheckpointReadError(RuntimeError):
    """Base for checkpoint read failures that must not collapse to absence.

    ``None`` from a checkpoint reader means "queried successfully, nothing
    found" — an authoritative fact callers may act on (e.g. build a fresh
    context). Anything that prevented that determination raises one of the
    subclasses below instead, so a transient or refused read can never be
    mistaken for a checkpoint that genuinely does not exist.
    """


class CheckpointUnavailableError(CheckpointReadError):
    """Raised when a checkpoint read did not produce an answer the reader
    can vouch for.

    Covers causes including infrastructure failure (session checkout,
    query execution, and generic per-row decode errors such as a failed
    blob prefetch) and a read whose partition decision was invalidated
    before it produced a result (see the root-checkpoint read path's
    re-probe at its own boundary). Rows that decode as permanently
    unreadable are classified by the corrupt error instead, once the
    matching set is exhausted.
    """


class UnknownToolEffectError(CheckpointReadError):
    """A persisted attempt has no confirmed external outcome; do not replay it.

    Unlike a transient read failure, retrying this checkpoint cannot establish
    whether the tool performed its side effect before interruption.

    ``tool_attempt_id`` names the attempt whose effect is unknown, when the
    raiser knows it (an identifier only, for operator signals).
    """

    def __init__(self, *args: object, tool_attempt_id: str | None = None) -> None:
        super().__init__(*args)
        self.tool_attempt_id = tool_attempt_id


class CheckpointCorruptError(CheckpointReadError):
    """Raised when matching checkpoint rows exist but none are usable.

    Distinct from ``CheckpointUnavailableError``: the read completed and
    the candidate set was proven exhausted, but every row is permanently
    undecodable or shaped without a payload. This is a terminal state, not
    a retryable one.
    """


class CheckpointAccessRefusedError(CheckpointReadError):
    """Raised when a reader is not authoritative for the requested partition.

    The checkpoint may exist, but this reader's partition (run binding,
    build scope) is not the one allowed to observe it right now. Distinct
    from absence: callers must not treat a refusal as "no checkpoint" and
    fall back to building fresh state.

    ``reason`` discriminates *why* the read was refused, so consumers can
    report an accurate message instead of one generic sentence for every
    case: ``"lease_mismatch"`` (an active lease exists but is not bound to
    this reader), ``"active_run"`` (a different run is in progress under
    its own lease), or ``"superseded_legacy"`` (a tagged run has already
    superseded the untagged/legacy partition this reader is confined to).
    Defaults to ``"active_run"``, the most common case, so existing call
    sites that do not pass ``reason`` keep working unchanged.
    """

    def __init__(self, message: str, *, reason: str = "active_run") -> None:
        super().__init__(message)
        self.reason = reason


def exposes_checkpoint_reader(reader: Any) -> bool:
    """Whether ``reader`` has a checkpoint read method (it may still read nothing)."""
    return any(
        callable(getattr(reader, name, None)) for name in CHECKPOINT_READER_METHODS
    )


def can_read_checkpoints(reader: Any) -> bool:
    """Whether a read through ``reader`` reaches a backend that can answer.

    ``Tracer`` always exposes ``load_latest_checkpoint`` and returns ``None``
    when no handler reads, so its handlers decide. An empty result from a
    stack without one proves nothing about what was written.
    """
    while isinstance(reader, TraceCheckpointStore):
        reader = reader.tracer
    if isinstance(reader, Tracer):
        return any(
            callable(getattr(handler, "load_latest_checkpoint", None))
            for handler in reader.handlers
        )
    return exposes_checkpoint_reader(reader)


async def read_latest_checkpoint_payload(
    reader: Any,
    execution_id: str,
) -> Any:
    """Read through the first checkpoint capability exposed by ``reader``.

    Method names are compatibility aliases, not independent data sources. Once
    a reader exposes the preferred available method, its result is
    authoritative, including ``None`` for "no checkpoint". Falling through
    after that valid empty result can invoke deprecated aliases or combine
    inconsistent reader implementations.
    """

    for method_name in CHECKPOINT_READER_METHODS:
        method = getattr(reader, method_name, None)
        if not callable(method):
            continue
        payload = method(execution_id)
        if inspect.isawaitable(payload):
            payload = await payload
        return payload
    return None


def _count(value: Any) -> int:
    return len(value) if isinstance(value, (list, dict)) else 0


def _non_negative_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(int(value), 0)


def _message_count(context: Any) -> int:
    return _count(context.get("messages")) if isinstance(context, dict) else 0


def _accumulate_pattern_progress(state: Any, totals: dict[str, int]) -> None:
    """Add one pattern state's progress counters into ``totals``.

    Shapes are read by key rather than by pattern class so nested states
    (an Auto child, a DAG step's ReAct) are walked the same way as top-level
    ones, and a state missing a key simply contributes nothing.
    """
    if not isinstance(state, dict):
        return

    # ReAct: the iteration only advances once a turn's LLM response has been
    # handled, and every executed tool call adds one ledger entry.
    totals["iterations"] += _non_negative_int(state.get("current_iteration"))
    totals["tool_calls"] += _count(state.get("tool_ledger"))

    # DAG: a generated plan, each completed step, and the step-level ReAct
    # states and contexts of steps still in flight.
    plan = state.get("plan")
    steps = plan.get("steps") if isinstance(plan, dict) else None
    if isinstance(steps, list):
        totals["plan_steps"] += len(steps)
        totals["completed_steps"] += sum(
            1
            for step in steps
            if isinstance(step, dict) and step.get("status") == "completed"
        )
    raw_step_states = state.get("active_step_pattern_states")
    step_states = dict(raw_step_states) if isinstance(raw_step_states, dict) else {}
    raw_step_contexts = state.get("active_step_contexts")
    step_contexts = (
        dict(raw_step_contexts) if isinstance(raw_step_contexts, dict) else {}
    )
    # The singular fields are the legacy form of one entry of the dicts above;
    # ``DAGPattern.load_state`` merges them with ``setdefault``, and so does
    # this, so the same step is never counted twice.
    active_step_id = state.get("active_step_id")
    if isinstance(active_step_id, str) and active_step_id:
        if state.get("active_step_pattern_state"):
            step_states.setdefault(
                active_step_id, state.get("active_step_pattern_state")
            )
        if state.get("active_step_context"):
            step_contexts.setdefault(active_step_id, state.get("active_step_context"))
    for step_state in step_states.values():
        _accumulate_pattern_progress(step_state, totals)
    for step_context in step_contexts.values():
        totals["messages"] += _message_count(step_context)

    # Auto: the selected child's state is carried inside the parent's.
    _accumulate_pattern_progress(state.get("react_state"), totals)
    _accumulate_pattern_progress(state.get("dag_state"), totals)


# ReAct writes these immediately before it runs a serial tool call or a
# concurrent batch, and removes the calls from ``pending_tool_calls`` only after
# they return; ``after_tool``/``after_tool_batch`` follows once they have.
_TOOL_START_LABELS = frozenset({"before_tool", "before_tool_batch"})
# A child runtime re-labels its child's checkpoint with one of these prefixes.
_CHILD_LABEL_PREFIXES = ("auto_child_", "dag_")


def _innermost_label(label: Any) -> str | None:
    if not isinstance(label, str):
        return None
    text: str = label
    stripped = True
    while stripped:
        stripped = False
        for prefix in _CHILD_LABEL_PREFIXES:
            if text.startswith(prefix):
                text = text[len(prefix) :]
                stripped = True
    return text


def _react_states_with_pending_calls(
    state: Any, step_id: str | None, found: list[str | None]
) -> None:
    """Append the DAG step id (``None`` outside a step) of every ReAct state
    under ``state`` that still lists pending tool calls."""

    if not isinstance(state, dict):
        return
    if _count(state.get("pending_tool_calls")):
        found.append(step_id)
    raw_step_states = state.get("active_step_pattern_states")
    step_states = dict(raw_step_states) if isinstance(raw_step_states, dict) else {}
    active_step_id = state.get("active_step_id")
    if (
        isinstance(active_step_id, str)
        and active_step_id
        and state.get("active_step_pattern_state")
    ):
        step_states.setdefault(active_step_id, state.get("active_step_pattern_state"))
    for child_step_id, step_state in step_states.items():
        _react_states_with_pending_calls(step_state, str(child_step_id), found)
    _react_states_with_pending_calls(state.get("react_state"), step_id, found)
    _react_states_with_pending_calls(state.get("dag_state"), step_id, found)


def checkpoint_tool_call_in_flight(checkpoint: dict[str, Any] | None) -> bool:
    """Whether a tool call may have started after ``checkpoint`` was written.

    On a run without a per-attempt tool ledger, resuming from such a
    checkpoint runs that call again, so an effect it already had (a message
    sent, a write) would happen twice.

    A ReAct state's pending calls are planned after ``after_llm`` and started
    after ``before_tool``/``before_tool_batch``; nothing in the state itself
    tells the two apart, so the checkpoint label does. Control tools are the
    exception: a control segment (``send_message`` and the other
    ``kind == "control"`` calls) runs with no checkpoint before it, so while
    one is being handled the latest checkpoint is still ``after_llm`` (or the
    previous ``after_tool``) and this returns False. A run stopped after a
    ``send_message`` was delivered but before its status checkpoint is
    therefore resumed and delivers the message again; that window is short,
    and closing it needs a checkpoint before the control segment. The label belongs to
    whichever state wrote the checkpoint: the only ReAct state outside a DAG
    (Auto nests one), or the DAG step named by ``metadata.active_step_id``.
    Another DAG step that still lists pending calls ran concurrently and its
    position is unknown, so it counts as in flight. Missing or malformed
    fields count as no pending calls.
    """

    if not isinstance(checkpoint, dict):
        return False
    pending: list[str | None] = []
    _react_states_with_pending_calls(checkpoint.get("pattern_state"), None, pending)
    if not pending:
        return False
    metadata = checkpoint.get("metadata")
    writer_step_id = (
        metadata.get("active_step_id") if isinstance(metadata, dict) else None
    )
    writer_started_tools = (
        _innermost_label(checkpoint.get("label")) in _TOOL_START_LABELS
    )
    for step_id in pending:
        if step_id is None or step_id == writer_step_id:
            if writer_started_tools:
                return True
        else:
            return True
    return False


def checkpoint_progress_marker(checkpoint: dict[str, Any] | None) -> str:
    """Fingerprint how far a checkpoint's run has actually got.

    Two checkpoints share a marker when they record the same position, even
    if different runs wrote them: a resumed run rewrites ``before_llm`` at the
    iteration it resumed from, and that rewrite must not read as progress. So
    the marker is built only from counters that move when work is done, never
    from labels, statuses, timestamps, ids or metadata:

    * ``m`` -- messages in the root context plus in-flight DAG step contexts;
    * ``i`` -- ReAct ``current_iteration``, summed over every ReAct state;
    * ``t`` -- entries in every ReAct ``tool_ledger``;
    * ``p`` -- steps in the DAG plan (generating a plan is progress);
    * ``s`` -- DAG plan steps with status ``completed``.

    Nested states (Auto's ``react_state``/``dag_state`` and DAG step ReAct
    states) are summed into the same counters. Compare markers for equality
    only: context compaction shrinks ``m``, and it still follows an LLM call.
    Missing or malformed fields count as zero, so a legacy or partial
    checkpoint yields a marker instead of raising.
    """
    totals = {
        "messages": 0,
        "iterations": 0,
        "tool_calls": 0,
        "plan_steps": 0,
        "completed_steps": 0,
    }
    if isinstance(checkpoint, dict):
        totals["messages"] += _message_count(checkpoint.get("context"))
        _accumulate_pattern_progress(checkpoint.get("pattern_state"), totals)
    return (
        f"m{totals['messages']}:i{totals['iterations']}:t{totals['tool_calls']}"
        f":p{totals['plan_steps']}:s{totals['completed_steps']}"
    )


@dataclass
class TraceCheckpointStore:
    """Durable checkpoint adapter backed by the tracer event pipeline.

    This object intentionally exposes the same method names that AgentRunner and
    PatternRuntime already probe for: checkpoint/write_checkpoint for writes and
    load_latest_checkpoint for reads.
    """

    tracer: Any
    require_persisted: bool = True

    @property
    def records_execution_events(self) -> bool:
        return getattr(self.tracer, "records_execution_events", False) is True

    async def load_committed_tool_outcome(
        self, tool_call: dict[str, Any]
    ) -> dict[str, Any] | None:
        return cast(
            dict[str, Any] | None,
            await self.tracer.load_committed_tool_outcome(tool_call),
        )

    async def checkpoint(self, **payload: Any) -> str | None:
        return await self.save(payload)

    async def write_checkpoint(self, payload: dict[str, Any]) -> str | None:
        return await self.save(payload)

    async def trace_event(self, *args: Any, **kwargs: Any) -> Any:
        """Forward non-checkpoint trace events to the wrapped tracer."""
        trace_event = getattr(self.tracer, "trace_event", None)
        if not callable(trace_event):
            return None
        result = trace_event(*args, **kwargs)
        if inspect.isawaitable(result):
            result = await result
        return result

    async def trace_event_pair(self, *args: Any, **kwargs: Any) -> Any:
        """Forward a matched pair; the wrapped tracer decides how to commit it."""
        trace_event_pair = getattr(self.tracer, "trace_event_pair", None)
        if not callable(trace_event_pair):
            return None
        result = trace_event_pair(*args, **kwargs)
        if inspect.isawaitable(result):
            result = await result
        return result

    async def save(self, payload: dict[str, Any]) -> str | None:
        execution_id = self._execution_id(payload)
        event_payload = self._event_payload(payload, execution_id=execution_id)

        # Normalize ordinary writer failures at the persistence boundary so
        # callers can tell "the checkpoint is not durable" apart from "the
        # step itself failed". ``CheckpointPersistenceError`` passes through
        # unchanged, and ``BaseException`` (cancellation, ``SystemExit``,
        # ``KeyboardInterrupt``) is deliberately not caught: those carry
        # control-flow meaning that must not be downgraded to a persistence
        # failure.
        try:
            event_id = await self._call_checkpoint_writer(payload, event_payload)
        except CheckpointPersistenceError:
            raise
        except Exception as exc:
            raise CheckpointPersistenceError(
                "Checkpoint writer failed before persistence was confirmed."
            ) from exc
        if event_id is None:
            raise CheckpointPersistenceError(
                "Tracer does not expose a durable checkpoint write API."
            )
        return str(event_id)

    async def load_latest_checkpoint(
        self,
        execution_id: str,
    ) -> dict[str, Any] | None:
        if not exposes_checkpoint_reader(self.tracer):
            raise CheckpointUnavailableError("Checkpoint store has no readable backend")
        payload = await read_latest_checkpoint_payload(self.tracer, execution_id)
        return self._unwrap_checkpoint_payload(payload)

    def get_latest_checkpoint(self, execution_id: str) -> dict[str, Any] | None:
        raise NotImplementedError("Use async load_latest_checkpoint().")

    def latest_checkpoint(self, execution_id: str) -> dict[str, Any] | None:
        raise NotImplementedError("Use async load_latest_checkpoint().")

    async def _call_checkpoint_writer(
        self,
        payload: dict[str, Any],
        event_payload: dict[str, Any],
    ) -> str | None:
        for method_name in ("save_checkpoint", "checkpoint", "write_checkpoint"):
            method = getattr(self.tracer, method_name, None)
            if not callable(method):
                continue
            result = (
                method(payload)
                if method_name == "write_checkpoint"
                else method(**payload)
            )
            if inspect.isawaitable(result):
                result = await result
            return str(result) if result is not None else None

        trace_event = getattr(self.tracer, "trace_event", None)
        if callable(trace_event):
            if self.require_persisted and not supports_kwarg(
                trace_event,
                "require_persisted",
            ):
                raise CheckpointPersistenceError(
                    "Tracer.trace_event() cannot guarantee checkpoint persistence."
                )
            if self.require_persisted and isinstance(self.tracer, Tracer):
                # ``Tracer.trace_event(require_persisted=True)`` only proves
                # every handler currently attached to this ``Tracer``
                # dispatched without raising, and that at least one handler
                # is registered -- it does not prove any of them can durably
                # store this checkpoint and later answer a read for it. A
                # ``Tracer`` wired with only observational handlers (for
                # example ``ConsoleTraceHandler``) would otherwise "succeed"
                # here and still lose the checkpoint on a cold resume, since
                # no handler is capable of ``load_latest_checkpoint``. This
                # check is scoped to genuine ``Tracer`` instances: a
                # duck-typed writer that implements its own
                # ``trace_event(require_persisted=...)`` (with no
                # ``.handlers`` list to inspect) already made its own
                # persistence promise via the kwarg check above, and is
                # trusted at face value as before.
                if not any(
                    callable(getattr(handler, "load_latest_checkpoint", None))
                    for handler in self.tracer.handlers
                ):
                    raise CheckpointPersistenceError(
                        "Tracer has no checkpoint-reading handler attached; "
                        "its trace_event(require_persisted=True) acknowledgement "
                        "cannot be trusted as a durable checkpoint write."
                    )
            result = trace_event(
                self._checkpoint_trace_event_type(trace_event),
                task_id=event_payload["root_execution_id"],
                data=event_payload,
                require_persisted=self.require_persisted,
            )
            if inspect.isawaitable(result):
                result = await result
            return str(result) if result is not None else None

        return None

    def _event_payload(
        self,
        payload: dict[str, Any],
        *,
        execution_id: str,
    ) -> dict[str, Any]:
        metadata = payload.get("metadata")
        sequence = metadata.get("sequence") if isinstance(metadata, dict) else None
        return {
            "checkpoint_type": CHECKPOINT_TYPE,
            "snapshot_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "root_execution_id": execution_id,
            "execution_id": execution_id,
            "sequence": sequence,
            "status": payload.get("status"),
            "label": payload.get("label"),
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "snapshot": dict(payload),
        }

    def _validate_snapshot(self, container: dict[str, Any]) -> dict[str, Any]:
        """Return the readable checkpoint's snapshot, or raise if absent.

        A container whose ``checkpoint_type`` is readable but that carries no
        ``snapshot`` dict claims to be a checkpoint while holding no payload
        -- corrupt, not absent.
        """
        snapshot = container.get("snapshot")
        if isinstance(snapshot, dict):
            return dict(snapshot)
        raise CheckpointCorruptError(
            "Checkpoint payload has a readable checkpoint_type but no snapshot."
        )

    def _unwrap_checkpoint_payload(self, payload: Any) -> dict[str, Any] | None:
        # ``None`` is the reader's authoritative "no checkpoint" -- pass it
        # through unchanged. Anything else that isn't a recognized shape is
        # corrupt, not absent: a caller must not treat a malformed payload
        # as "build fresh state".
        if payload is None:
            return None
        if not isinstance(payload, dict):
            raise CheckpointCorruptError(
                "Checkpoint reader returned a non-dict, non-None payload."
            )
        if payload.get("checkpoint_type") in READABLE_CHECKPOINT_TYPES:
            return self._validate_snapshot(payload)
        data = payload.get("data")
        if (
            isinstance(data, dict)
            and data.get("checkpoint_type") in READABLE_CHECKPOINT_TYPES
        ):
            return self._validate_snapshot(data)
        if payload.get("type") == "checkpoint" or "context" in payload:
            return dict(payload)
        raise CheckpointCorruptError(
            "Checkpoint payload shape is not recognized by any reader."
        )

    def _execution_id(self, payload: dict[str, Any]) -> str:
        execution_id = payload.get("execution_id")
        if not execution_id:
            raise CheckpointPersistenceError(
                "Checkpoint payload is missing execution_id."
            )
        return str(execution_id)

    def _checkpoint_trace_event_type(self, trace_event: Any) -> Any:
        del trace_event
        return CHECKPOINT_EVENT_TYPE
