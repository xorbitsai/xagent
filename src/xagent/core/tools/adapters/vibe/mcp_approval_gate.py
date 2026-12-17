"""Host-scoped approval boundary for deferred MCP calls.

The module has no web or ORM dependencies. A host registers async hooks for
one exact task source, and the MCP loader wraps both direct and sandboxed tools
at their common host-side boundary.

Scoping contract
----------------
**An unregistered or absent ``task_source`` is not gated.** A call whose source
has no registration dispatches to the wrapped tool exactly as it did before the
wrapper existed, and :attr:`MCPApprovalGateTool.metadata` reports the wrapped
tool's own metadata. Fail-closed behavior applies only to a call whose source
*is* registered: such a call must present a complete execution identity and a
connector ref, or it is refused before dispatch.

Hosts that need gating must therefore bind ``task_source`` at their own entry
point. A host that registers a gate for ``"slack"`` but forgets to bind
``task_source="slack"`` on its executions gets *no* approval prompt; it does
not get a fleet-wide outage. This is deliberate: the wrapper sits on the single
loader boundary shared by every execution entry point in the process, so a
global fail-closed rule would take every other host's MCP traffic - read-only
calls included - down with it the moment any one tenant registered a gate.

The one place the wrapper still fails closed without a matching registration is
:meth:`MCPApprovalGateTool.resume_user_interaction` for an interaction that
*this wrapper itself* gated at pause time. That fact is carried durably in the
issued interaction id (see :func:`_gated_interaction_id`), so an approval that
loses its source binding between pause and resume is refused instead of being
replayed unauthorized. An interaction the gate never gated resumes through the
legacy path untouched.

Host contract
-------------
Two obligations the gate cannot enforce for the host. Both are load-bearing;
neither is checked at runtime, so a host that ignores them gets silent
incorrectness rather than an error.

1. **Persist and acknowledge a dispatch marker before awaiting the executor.**
   The resume hook receives a callable :class:`MCPApprovalReplayExecutor` under
   the existing ``executor`` keyword. After durably recording that this
   interaction has entered dispatch (an ``EXECUTING`` row, an outbox entry -
   whatever its ledger calls it), the host must synchronously call
   :meth:`MCPApprovalReplayExecutor.acknowledge_dispatch` before awaiting the
   executor. From that acknowledgement onward the gate treats the call as
   possibly committed, even if cancellation lands before executor entry. Old
   integrations remain safe and source-compatible: entering the executor
   performs the same acknowledgement automatically. Only the host's own marker
   lets a later replay tell "never dispatched" from "may have landed"; without
   it, a replay can issue a second external write.

2. **Compare the approved argument hash before dispatching.** The gate freezes
   the approved arguments at pause time and exposes
   :attr:`GatedCall.arguments_sha256`; at resume it recomputes the same digest
   over whatever the host passes to the executor and publishes it on
   :class:`MCPApprovalReplayContext`. **The gate does not compare them** - it
   has no durable copy of the pause-time value, by design: the host's approval
   ledger is the single authoritative record of what was approved, and a second
   persisted copy here would be a divergence path, not a safety net. The host
   must therefore compare the replay context's digest against the value its own
   ledger froze at approval time, and refuse on mismatch. Until it does, the
   "approved call == executed call" property is *not* enforced anywhere.

3. **Re-validate the lossless adapter identity on resume when available.** The
   initial :class:`GatedCall` carries optional ``adapter_operation_id`` and
   ``adapter_connection_fingerprint`` evidence. A resume hook whose signature
   accepts either keyword (explicitly or through ``**kwargs``) receives the same
   values under those keyword names, and :class:`MCPApprovalReplayContext`
   publishes them inside the replayed call. Both default to ``None`` and stay
   ``None`` when the wrapped adapter could not prove them (legacy or missing
   evidence). The core binds these values from what the target reports at
   resume time, not from anything captured when the call paused, so a rebuilt
   target presents the identity it would actually dispatch on.

   A host must compare the live values with its frozen row before it invokes
   the replay executor. **A known mismatch is rejected there**: the host must
   not invoke the executor, and must not treat the mismatch as the ordinary
   one-time approval case. The resume hook returns a terminal
   :class:`ToolInteractionSettlement`, not a ``waiting_for_user`` transition,
   and the execution pattern consumes the old response -- so the host cannot
   re-pause the same Core interaction to re-decide it. It must instead refuse
   the old replay before execution (a terminal settlement: ``dispatch_unknown``
   when the earlier attempt may already have landed, or a non-execution
   settlement such as ``failed`` only when it provably did not) and obtain a
   **new approval for the current connection**, as its own fresh decision,
   rather than reusing or substituting the earlier one. Missing proof
   (``None``) is different: the
   adapter could not establish a definite identity, so a live ``None`` cannot
   validate an earlier definite proof either. The one-time approval path
   applies to a *fresh* decision or an explicit legacy policy, not to reuse of
   that earlier approval, and the host must not infer identity from the
   model-facing ``tool_name``. Hooks that accept neither keyword keep the
   previous call shape for backward compatibility.

   The gate also binds the authorized ``adapter_connection_fingerprint`` across
   the dispatch it covers, for the initial allow and for replay, and the MCP
   adapter refuses a connection whose fingerprint differs before it dispatches.
   For stdio the proof covers the command, ordered args, cwd and the
   connector-owned non-secret destination environment (origin, store view,
   tenant, workspace), while explicit credential-shaped env values stay
   excluded. The env values the dispatcher itself wrote for the connection are
   excluded by provenance (``dispatcher_env_keys``), not by name: a
   connector-owned value that happens to share one of those names -- a custom
   row's ``XAGENT_TOOL_MAX_OUTPUT_LENGTH`` kept below the parent budget, or its
   own ``XAGENT_JIRA_FILE_ALLOWED_DIRS`` -- stays bound, so editing it changes
   the identity. A bare ``*_KEY`` env
   name with no trusted role (``DESTINATION_KEY``, ``TARGET_KEY``, ``FOO_KEY``,
   ``SERVICE_KEY``) is ambiguous, so the adapter withholds the proof: the host
   keeps that connection on the one-time approval path instead of hashing an
   unknown credential or reusing an approval across a destination edit. A 401
   retry that refreshes credentials for the *same* transport, launch and
   destination keeps the fingerprint and is allowed; a retry or resume that
   would dispatch on a replacement endpoint is refused instead of succeeding
   on a connection no decision covered. A builtin OAuth connection reports
   ``builtin:<catalog app_id>`` only while the catalog definition is
   code-owned; an admin-defined catalog app can change its launcher under the
   same id, so the fingerprint also binds the resolved launcher
   (``builtin:<app_id>@<launcher digest>``) and editing it refuses the earlier
   approval instead of reusing it. This is the v1 fingerprint introduced
   with this contract;
   a host that persists it must record the version and treat a value from any
   other layout as unknown, falling back to one-time approval rather than
   comparing it as equal. See
   ``connector_runtime.mcp_adapter_connection_fingerprint``.
   That refusal only stops the dispatch; it never grants or renews approval.
   When the adapter cannot prove an identity, the value is ``None`` and the
   host remains responsible for keeping that call on the one-time approval
   path.

Host integration: which ``task_source`` to register
---------------------------------------------------
The ``"slack"`` example above is deliberately a *host-stamped* value, not one
this repository produces. Registering a source that no row carries silently
gates nothing, and registering one that several producers share over-scopes
the gate, so the real taxonomy matters. ``Task.source`` is ``String(20)``,
``default="internal"``, nullable:

=========================================  ====================================
``Task.source``                            produced by
=========================================  ====================================
``"internal"``                             Web UI / WebSocket / REST chat
                                           (``task_command_execution``) **and**
                                           every Slack / Telegram / Feishu task,
                                           direct and shared (``channel_runtime``)
                                           - both construct ``Task(...)`` with no
                                           ``source=`` and fall to the column
                                           default
``"sdk"``                                  SDK (``task_start``, ``api/v1``)
``"a2a"``                                  A2A (``task_start``, ``task_resume``)
``"trigger"``                              scheduled triggers
``"widget"`` / ``"shared_link"``           public chat surfaces
caller-supplied, lower-cased,              workforce runs
``"internal"`` by default
``"external"``                             stamped by the SaaS deployment for
                                           its own session transports; never
                                           written by this repository
=========================================  ====================================

Two consequences a host must plan for.

**The channel bots do not have a source of their own.** There is no string
that selects Slack/Telegram/Feishu without also selecting the web UI, because
both are ``"internal"``. Registering ``"internal"`` gates the entire default
surface of the deployment - every web chat turn as well as every channel turn.
A host that wants to gate one tenant or one channel flow must therefore
**stamp a distinct ``Task.source`` on the tasks it creates** and register that
value. This is the supported way to scope the gate; there is no per-channel
registration key.

**A nested sub-agent run is not covered by the parent's registration.** An
``AgentTool`` delegation builds a fresh execution context with no inherited
``task_source``, and nested interactions are unsupported
(``agent_tool._classify_delegated_child_failure`` turns a paused child into a
failure), so a child cannot pause for approval even in principle. Rather than
let a delegated run dispatch governed connector writes outside the parent's
approval scope, ``AgentTool`` refuses to materialize MCP tools for a child
whose parent source has a registration, and reports them to the model as
unavailable. A parent whose source is unregistered is unaffected.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Event as ThreadEvent
from threading import RLock
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Optional, Type
from uuid import uuid4

from pydantic import BaseModel

from ...user_interaction import WAITING_FOR_USER_STATUS, ToolInteractionSettlement
from .base import AbstractBaseTool, ToolMetadata
from .connector_runtime import (
    MAX_ADAPTER_CONNECTION_FINGERPRINT_LENGTH,
    MAX_ADAPTER_OPERATION_ID_LENGTH,
    ConnectorRef,
    read_adapter_identity_attribute,
)

if TYPE_CHECKING:
    from .mcp_adapter import MCPWriteHint

logger = logging.getLogger(__name__)

GateDecisionValue = Literal["allow", "require_approval", "deny"]
ExecutionPattern = Literal["react", "dag"]

_GATE_FAILURE = {
    "success": False,
    "status": "error",
    "error": "The connector approval gate is unavailable. The call was not sent.",
}
_UNSUPPORTED_PATTERN = {
    "success": False,
    "status": "denied",
    "error": "Deferred MCP approval is not supported for this execution pattern.",
}
# Default for how long the gate will wait to OBSERVE a connector write that
# has already been dispatched - both on the ordinary success path and when
# draining after a cancellation. Deliberately not the registration's
# ``timeout_seconds``: that one bounds approval *policy* latency before
# anything is sent, and is typically small, whereas this bounds a remote call
# that is already in flight and cannot be un-sent. Bounded either way, so a
# hung connector can neither park a resume forever nor block an external
# cancel.
#
# This is a default, not a universal ceiling: no supported MCP transport
# guarantees every call completes within 30s (the direct adapter awaits
# ``session.call_tool`` with no per-call timeout, and streamable-HTTP/SSE
# sessions default their own read timeout to five minutes - see
# ``sessions.py``). A host whose registered task source dispatches to
# connectors that legitimately run longer must override this via
# ``register_mcp_approval_gate(..., dispatch_observe_seconds=...)`` rather
# than have valid in-flight writes settle as ``dispatch_unknown`` at this
# default cutoff.
_DISPATCH_OBSERVE_SECONDS = 30.0
# How long the gate waits for a connector call it has given up observing to
# actually unwind once cancelled. This is a *teardown* budget, not a response
# budget: what it covers is the ``async with create_session(...)`` exit -
# closing the socket and, for stdio, terminating and reaping the child
# process - not the remote's answer, which by this point is never coming.
_DISPATCH_CLEANUP_SECONDS = 5.0

# Cleanup tasks for dispatches the gate stopped observing. Held in a
# module-level set purely so the event loop keeps a strong reference: a bare
# ``ensure_future`` result can be garbage collected mid-flight, which would
# abandon exactly the teardown this set exists to guarantee.
_ORPHANED_DISPATCH_CLEANUPS: set["asyncio.Task[None]"] = set()


@dataclass(frozen=True)
class ToolCallExecutionContext:
    """Stable identity of the execution slot issuing one MCP call."""

    task_source: str | None
    task_id: str | None
    run_id: str | None
    turn_id: str | None
    tool_call_id: str
    pattern: ExecutionPattern
    react_step_id: str | None = None
    dag_step_id: str | None = None

    def __post_init__(self) -> None:
        if not self.tool_call_id:
            raise ValueError("tool_call_id must not be empty")

    def is_complete(self) -> bool:
        """Whether the host has every identity needed for a durable decision."""

        return bool(
            self.task_source
            and self.task_id
            and self.run_id
            and self.turn_id
            and (
                (self.pattern == "react" and self.react_step_id)
                or (self.pattern == "dag" and self.dag_step_id)
            )
        )


def _undeclared_hint() -> MCPWriteHint:
    from .mcp_adapter import MCPWriteHint

    return MCPWriteHint.UNDECLARED


def _optional_adapter_operation_id(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    if len(value) > MAX_ADAPTER_OPERATION_ID_LENGTH:
        return None
    return value


def _optional_adapter_connection_fingerprint(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    if len(value) > MAX_ADAPTER_CONNECTION_FINGERPRINT_LENGTH:
        return None
    return value


@dataclass(frozen=True)
class GatedCall:
    """Canonical, immutable snapshot presented to a host approval hook.

    ``arguments_sha256`` is the approval's identity: the host is expected to
    freeze it alongside whatever it shows the approver, and to compare it again
    at resume. See "Host contract" in the module docstring - the gate publishes
    both digests but deliberately never compares them itself.

    ``adapter_operation_id`` and ``adapter_connection_fingerprint`` are optional,
    backwards-compatible host identity evidence sourced from the wrapped
    adapter: the lossless raw MCP operation it will dispatch and the fingerprint
    of the connection it will actually use. They are ``None`` when that evidence
    is unavailable (including every caller that does not supply them); a host
    that cannot verify them should require one-time approval rather than infer
    identity from the model-facing ``tool_name`` or a fresh database read.
    """

    connector_ref: ConnectorRef
    tool_name: str
    canonical_arguments_json: str
    arguments_sha256: str
    execution_context: ToolCallExecutionContext
    # Not covered by ``arguments_sha256``. Anything but READ_ONLY is a write.
    write_hint: MCPWriteHint = field(default_factory=_undeclared_hint)
    adapter_operation_id: str | None = None
    adapter_connection_fingerprint: str | None = None

    def __post_init__(self) -> None:
        if self.adapter_operation_id is not None and (
            not isinstance(self.adapter_operation_id, str)
            or not self.adapter_operation_id.strip()
            or len(self.adapter_operation_id) > MAX_ADAPTER_OPERATION_ID_LENGTH
        ):
            raise ValueError(
                "adapter_operation_id must be a non-empty string of at most "
                f"{MAX_ADAPTER_OPERATION_ID_LENGTH} characters"
            )
        if self.adapter_connection_fingerprint is not None and (
            not isinstance(self.adapter_connection_fingerprint, str)
            or not self.adapter_connection_fingerprint.strip()
            or len(self.adapter_connection_fingerprint)
            > MAX_ADAPTER_CONNECTION_FINGERPRINT_LENGTH
        ):
            raise ValueError(
                "adapter_connection_fingerprint must be a non-empty string of at most "
                f"{MAX_ADAPTER_CONNECTION_FINGERPRINT_LENGTH} characters"
            )

    @classmethod
    def from_arguments(
        cls,
        *,
        connector_ref: ConnectorRef,
        tool_name: str,
        arguments: Mapping[str, Any],
        execution_context: ToolCallExecutionContext,
        write_hint: MCPWriteHint | None = None,
        adapter_operation_id: str | None = None,
        adapter_connection_fingerprint: str | None = None,
    ) -> GatedCall:
        from .mcp_adapter import MCPWriteHint

        canonical = json.dumps(
            dict(arguments),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        decoded = json.loads(canonical)
        if not isinstance(decoded, dict):
            raise ValueError("MCP tool arguments must encode a JSON object")
        return cls(
            connector_ref=connector_ref,
            tool_name=tool_name,
            canonical_arguments_json=canonical,
            arguments_sha256=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
            execution_context=execution_context,
            write_hint=(MCPWriteHint.UNDECLARED if write_hint is None else write_hint),
            adapter_operation_id=adapter_operation_id,
            adapter_connection_fingerprint=adapter_connection_fingerprint,
        )

    @property
    def arguments(self) -> dict[str, Any]:
        """Return a fresh deep copy of the canonical argument snapshot."""

        decoded: Any = json.loads(self.canonical_arguments_json)
        if not isinstance(decoded, dict):
            raise ValueError("canonical MCP arguments no longer encode an object")
        return decoded


@dataclass(frozen=True)
class GateDecision:
    """Decision returned by the host before connector dispatch."""

    decision: GateDecisionValue
    interaction_id: str | None = None
    message: str = ""

    def __post_init__(self) -> None:
        if self.decision not in {"allow", "require_approval", "deny"}:
            raise ValueError(f"invalid gate decision: {self.decision!r}")
        if self.decision == "require_approval" and not self.interaction_id:
            raise ValueError("require_approval needs an interaction_id")

    @classmethod
    def allow(cls) -> GateDecision:
        return cls(decision="allow")

    @classmethod
    def require_approval(
        cls, interaction_id: str, *, message: str = ""
    ) -> GateDecision:
        return cls(
            decision="require_approval",
            interaction_id=interaction_id,
            message=message,
        )

    @classmethod
    def deny(cls, *, message: str = "") -> GateDecision:
        return cls(decision="deny", message=message)


GateHook = Callable[[GatedCall], Any]
GateResumeHook = Callable[..., Any]
ScopeHook = Callable[[ToolCallExecutionContext | None, str, ConnectorRef | None], bool]


@dataclass(frozen=True)
class MCPApprovalGateRegistration:
    """Opaque handle used to remove one exact scoped registration."""

    task_source: str
    registration_id: str


@dataclass(frozen=True)
class MCPApprovalReplayContext:
    """Identity bound while an approved payload uses the normal connector path.

    Read it with :func:`current_mcp_approval_replay_context` from inside a
    connector call to learn which approval authorized the dispatch in flight.

    ``arguments_sha256`` is recomputed here over the arguments the host is
    actually about to send. **The gate never compares it to the approved
    value** - it keeps no durable copy of that value, because the host's
    approval ledger is the authoritative record (see "Host contract" in the
    module docstring). A host that wants the "approved call == executed call"
    guarantee must compare this digest against the one its ledger froze at
    approval time and refuse on mismatch; nothing in this module does it.
    """

    interaction_id: str
    arguments_sha256: str
    execution_context: ToolCallExecutionContext
    # Optional lossless adapter identity re-published during replay. Both are
    # None for legacy callers or when the wrapped adapter cannot prove them;
    # a host that re-validates a resumed call must fail closed on missing proof.
    adapter_operation_id: str | None = None
    adapter_connection_fingerprint: str | None = None


class MCPApprovalReplayExecutor:
    """One-shot replay callable with an explicit durable-dispatch boundary.

    A durable host calls :meth:`acknowledge_dispatch` synchronously immediately
    after committing its dispatch marker and before awaiting this object. The
    acknowledgement does not dispatch the connector by itself; it tells the
    wrapper that automatic retry authority has ended, so cancellation, timeout,
    or a hook failure in the small marker-to-executor window is classified as
    possibly dispatched rather than definitely not sent.

    Calling the executor directly remains supported for legacy hooks and
    performs the acknowledgement immediately before connector dispatch. The
    capability is created for one resume interaction and becomes unusable when
    that resume finishes, so it cannot opt another interaction into dispatch.
    """

    def __init__(
        self,
        *,
        execute: Callable[[Mapping[str, Any]], Any],
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        self._execute = execute
        self._loop = loop
        self._dispatch_acknowledged = ThreadEvent()
        self._dispatch_notification = asyncio.Event()
        self._lifecycle_lock = RLock()
        self._active = True

    def acknowledge_dispatch(self) -> None:
        """Mark the host's durable transition into non-retryable dispatch.

        The call is idempotent while this capability is active and is safe from
        a host worker thread. The thread event is authoritative for immediate
        classification; the loop notification only wakes an async waiter.
        """

        with self._lifecycle_lock:
            if not self._active:
                raise RuntimeError("approval replay executor is no longer available")
            if self._dispatch_acknowledged.is_set():
                return
            self._dispatch_acknowledged.set()
            self._loop.call_soon_threadsafe(self._dispatch_notification.set)

    @property
    def dispatch_acknowledged(self) -> bool:
        """Whether the host has durably surrendered automatic retry authority."""

        return self._dispatch_acknowledged.is_set()

    async def wait_for_dispatch_acknowledgement(self) -> None:
        if self.dispatch_acknowledged:
            return
        await self._dispatch_notification.wait()

    async def __call__(self, arguments: Mapping[str, Any]) -> Any:
        with self._lifecycle_lock:
            if not self._active:
                raise RuntimeError("approval replay executor is no longer available")
        return await _ensure_awaitable(self._execute(arguments))

    def _deactivate(self) -> None:
        with self._lifecycle_lock:
            self._active = False


@dataclass(frozen=True)
class _RegisteredHooks:
    handle: MCPApprovalGateRegistration
    gate: GateHook
    resume: GateResumeHook
    timeout_seconds: float
    dispatch_observe_seconds: float
    applies_to: ScopeHook | None = None


_REGISTRATIONS: dict[str, _RegisteredHooks] = {}
_REGISTRATIONS_LOCK = RLock()
_CURRENT_TOOL_CALL_CONTEXT: ContextVar[ToolCallExecutionContext | None] = ContextVar(
    "xagent_mcp_gate_tool_call_context", default=None
)
_CURRENT_REPLAY_CONTEXT: ContextVar[MCPApprovalReplayContext | None] = ContextVar(
    "xagent_mcp_gate_replay_context", default=None
)
# The connection identity one decision authorized, bound across the dispatch
# it covers (initial allow and replay alike). The connector adapter refuses a
# dispatch whose own connection fingerprint differs, so an auth retry or a
# resumed call cannot silently run on an endpoint the approval never saw.
_CURRENT_APPROVED_CONNECTION_FINGERPRINT: ContextVar[str | None] = ContextVar(
    "xagent_mcp_gate_approved_connection_fingerprint", default=None
)


def register_mcp_approval_gate(
    *,
    task_source: str,
    gate: GateHook,
    resume: GateResumeHook,
    timeout_seconds: float = 10.0,
    dispatch_observe_seconds: float | None = None,
    applies_to: ScopeHook | None = None,
) -> MCPApprovalGateRegistration:
    """Register async hooks for one task source; duplicate scopes are refused.

    ``applies_to(context, tool_name, connector_ref)`` is an optional
    synchronous scope predicate, evaluated on a call's first dispatch before
    any other check. Exactly ``False`` passes the call through untouched, as
    if the source were unregistered; anything else, including an exception,
    keeps it in scope. Resume is never scoped: a paused interaction is already
    in scope.

    ``dispatch_observe_seconds`` bounds how long the gate will wait to OBSERVE
    a connector write *this registration* has already dispatched, once its
    resume hook enters the one-shot executor (see ``_DISPATCH_OBSERVE_SECONDS``
    and :func:`_call_resume_hook`). It is deliberately independent from
    ``timeout_seconds``, which only bounds pre-dispatch approval *policy*
    latency and is typically small. Leave it unset to use the module default;
    pass an explicit value when this task source's connectors are known to run
    longer (or shorter) than that default - for example to match a connector's
    own configured call timeout - so a valid in-flight write is not discarded
    as ``dispatch_unknown`` at an unrelated cutoff.
    """

    if (
        not isinstance(task_source, str)
        or not task_source
        or task_source.strip() != task_source
    ):
        raise ValueError("task_source must be a non-empty trimmed string")
    if not callable(gate) or not callable(resume):
        raise TypeError("gate and resume hooks must be callable")
    if applies_to is not None and (
        not callable(applies_to) or inspect.iscoroutinefunction(applies_to)
    ):
        raise TypeError("applies_to must be a synchronous callable")
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be finite and positive")
    if dispatch_observe_seconds is not None and (
        not math.isfinite(dispatch_observe_seconds) or dispatch_observe_seconds <= 0
    ):
        raise ValueError("dispatch_observe_seconds must be finite and positive")
    resolved_observe_seconds = (
        float(dispatch_observe_seconds)
        if dispatch_observe_seconds is not None
        else _DISPATCH_OBSERVE_SECONDS
    )
    handle = MCPApprovalGateRegistration(task_source, str(uuid4()))
    with _REGISTRATIONS_LOCK:
        if task_source in _REGISTRATIONS:
            raise RuntimeError(
                f"an MCP approval gate is already registered for {task_source!r}"
            )
        _REGISTRATIONS[task_source] = _RegisteredHooks(
            handle=handle,
            gate=gate,
            resume=resume,
            timeout_seconds=float(timeout_seconds),
            dispatch_observe_seconds=resolved_observe_seconds,
            applies_to=applies_to,
        )
    return handle


def unregister_mcp_approval_gate(handle: MCPApprovalGateRegistration) -> bool:
    """Remove only the registration identified by ``handle``."""

    with _REGISTRATIONS_LOCK:
        current = _REGISTRATIONS.get(handle.task_source)
        if current is None or current.handle != handle:
            return False
        del _REGISTRATIONS[handle.task_source]
        return True


def _registration_for(task_source: str | None) -> _RegisteredHooks | None:
    with _REGISTRATIONS_LOCK:
        return _REGISTRATIONS.get(task_source) if task_source is not None else None


def has_approval_gate_for_source(task_source: str | None) -> bool:
    """Whether calls bound to ``task_source`` are subject to an approval gate.

    Public because the host wiring has to answer one question this module
    cannot answer for it: may a *delegated* run materialize connectors that
    the delegating run would have had to get approved? A nested run builds its
    own execution context and cannot pause for approval, so the wiring uses
    this to refuse those connectors rather than let them dispatch outside the
    parent's scope. ``None`` is never gated, matching dispatch.

    Deliberately ignores ``applies_to``: the delegating call's tool identity
    is unknown here, and a child cannot pause, so a scoped source stays
    refused rather than risk an unapproved dispatch.
    """

    return _registration_for(task_source) is not None


def _has_registrations() -> bool:
    with _REGISTRATIONS_LOCK:
        return bool(_REGISTRATIONS)


# Durable marker prefix for an interaction id this wrapper issued. The id is
# the ONLY gate-owned value that survives a full checkpoint round-trip: ReAct
# copies it verbatim into the pending-response entry, serializes that entry in
# ``pattern_state``, restores it into a rebuilt process, and hands it back to
# ``resume_user_interaction(interaction_id=...)``. Nothing else the gate can
# write at pause time reaches resume (the published request payload projects a
# fixed key set, and process memory does not survive a rebuild), so the source
# this call was gated for rides along inside the id itself.
_GATED_INTERACTION_PREFIX = "xgate"
_GATED_INTERACTION_SEPARATOR = ":"


def _gated_interaction_id(task_source: str, host_interaction_id: str) -> str:
    """Stamp the gating source onto a host-issued interaction id.

    The source is length-prefixed rather than merely delimited: a registered
    ``task_source`` may legitimately contain the separator, and a plain
    three-way split would then recover a *prefix* of the real source and
    silently match a different registration.
    """

    return _GATED_INTERACTION_SEPARATOR.join(
        (
            _GATED_INTERACTION_PREFIX,
            str(len(task_source)),
            task_source + host_interaction_id,
        )
    )


class GatedInteractionSource(NamedTuple):
    """The source and host-issued id a gate-issued interaction id carries."""

    task_source: str
    host_interaction_id: str


def gated_interaction_source(interaction_id: str) -> GatedInteractionSource | None:
    """Recover ``(task_source, host_interaction_id)`` from a gated id.

    Returns ``None`` for any id this wrapper did not issue, which is what
    keeps a never-gated interaction on the legacy resume path. This function
    parses untrusted-shaped input and must never raise: it is called at the top
    of ``resume_user_interaction``, outside any try, and ReAct invokes that
    callback outside its own rollback block, so an exception here would escape
    ``_deliver_pending_tool_interaction_responses`` with the pending entry
    un-popped - i.e. a permanently stuck task.
    """

    parts = interaction_id.split(_GATED_INTERACTION_SEPARATOR, 2)
    if len(parts) != 3 or parts[0] != _GATED_INTERACTION_PREFIX:
        return None
    _, raw_length, payload = parts
    # ``isdecimal`` rather than ``isdigit``: the latter accepts superscripts
    # and other numeric-but-not-decimal code points ("²".isdigit() is True)
    # that int() then rejects with ValueError.
    if not raw_length.isdecimal():
        return None
    try:
        length = int(raw_length)
    except ValueError:  # pragma: no cover - belt and braces behind isdecimal
        return None
    if length <= 0 or length > len(payload):
        return None
    return GatedInteractionSource(payload[:length], payload[length:])


_gated_interaction_source = gated_interaction_source


def is_gate_issued_interaction_id(interaction_id: str) -> bool:
    """Return True when ``interaction_id`` has the shape of a gate-issued id.

    This is a shape check only: there is no MAC and no registry of issued
    ids behind it, so any string built in the gate's format is accepted.
    The prefix and length parsing lives only in
    :func:`gated_interaction_source`; code outside this module that needs
    to recognise a gate-issued id must call this function instead of
    parsing the id itself. Never raises for a ``str`` input: it only
    delegates to :func:`gated_interaction_source`, which never raises for
    one.
    """

    return gated_interaction_source(interaction_id) is not None


@contextmanager
def bind_tool_call_execution_context(
    context: ToolCallExecutionContext,
) -> Iterator[None]:
    """Bind one call identity across async hook and connector tasks."""

    token = _CURRENT_TOOL_CALL_CONTEXT.set(context)
    try:
        yield
    finally:
        _CURRENT_TOOL_CALL_CONTEXT.reset(token)


def current_tool_call_execution_context() -> ToolCallExecutionContext | None:
    return _CURRENT_TOOL_CALL_CONTEXT.get()


def current_mcp_approval_replay_context() -> MCPApprovalReplayContext | None:
    return _CURRENT_REPLAY_CONTEXT.get()


def current_approved_adapter_connection_fingerprint() -> str | None:
    """Fingerprint of the connection the approval in flight authorized.

    ``None`` means either no gate decision covers the current dispatch (the
    unwrapped path, or a host-issued call outside a gated one) or the adapter
    could not prove a definite identity. A connector adapter that dispatches a
    gated call must refuse a connection whose fingerprint differs from the
    value returned here; a same-identity credential refresh keeps the
    fingerprint, so it stays allowed.
    """

    return _CURRENT_APPROVED_CONNECTION_FINGERPRINT.get()


@contextmanager
def _approved_connection_scope(fingerprint: str | None) -> Iterator[None]:
    token = _CURRENT_APPROVED_CONNECTION_FINGERPRINT.set(fingerprint)
    try:
        yield
    finally:
        _CURRENT_APPROVED_CONNECTION_FINGERPRINT.reset(token)


def _ensure_awaitable(returned: Any) -> Any:
    """Reject a hook that is not async, before anything is scheduled."""

    if not inspect.isawaitable(returned):
        raise TypeError("MCP approval gate hooks must be async")
    return returned


def _resume_hook_identity_kwargs(
    hook: GateResumeHook,
    *,
    adapter_operation_id: str | None,
    adapter_connection_fingerprint: str | None,
) -> dict[str, str | None]:
    """Identity keywords to pass to a resume hook without breaking old signatures.

    A hook receives the optional values when it names them explicitly or accepts
    ``**kwargs``. Older hooks that accept neither keep their existing call shape;
    a hook with an uninspectable callable signature is treated as legacy.
    """

    try:
        parameters = tuple(inspect.signature(hook).parameters.values())
    except (TypeError, ValueError):
        return {}
    accepts_kwargs = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters
    )
    accepted_names = {
        parameter.name
        for parameter in parameters
        if parameter.kind
        in {
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        }
    }
    values = {
        "adapter_operation_id": adapter_operation_id,
        "adapter_connection_fingerprint": adapter_connection_fingerprint,
    }
    return {
        name: value
        for name, value in values.items()
        if accepts_kwargs or name in accepted_names
    }


async def _call_async_hook(
    hook: Callable[..., Any], timeout_seconds: float, /, *args: Any, **kwargs: Any
) -> Any:
    returned = _ensure_awaitable(hook(*args, **kwargs))
    return await asyncio.wait_for(returned, timeout=timeout_seconds)


def _target_adapter_operation_id(target: Any) -> str | None:
    # An absent capability is None; an AttributeError from a declared accessor
    # is a fault and must reach the gate's fail-closed handler. The shared
    # probe keeps those cases distinct across sandbox and filter wrappers.
    return _optional_adapter_operation_id(
        read_adapter_identity_attribute(target, "adapter_operation_id")
    )


def _target_adapter_connection_fingerprint(target: Any) -> str | None:
    return _optional_adapter_connection_fingerprint(
        read_adapter_identity_attribute(target, "adapter_connection_fingerprint")
    )


def _target_write_hint(tool: Any) -> MCPWriteHint:
    # Lazy: mcp_adapter imports this module at load time.
    from .mcp_adapter import MCPWriteHint

    # Read through metadata: the sandbox wrapper forwards it but not ``write_hint``.
    try:
        return MCPWriteHint(tool.metadata.mcp_write_hint)
    except (AttributeError, ValueError):
        return MCPWriteHint.UNDECLARED


def _connector_ref(connection: Mapping[str, Any]) -> ConnectorRef | None:
    connector_id = connection.get("id")
    if type(connector_id) is not int or connector_id <= 0:
        return None
    return ConnectorRef("mcp", connector_id)


async def _call_resume_hook(
    hook: Callable[..., Any],
    timeout_seconds: float,
    executor: MCPApprovalReplayExecutor,
    /,
    *,
    dispatch_observe_seconds: float,
    **kwargs: Any,
) -> Any:
    """Bound only pre-dispatch resume policy; never cancel a started write.

    Cancellation semantics, post-dispatch
    -------------------------------------
    Once the host has acknowledged its durable marker (or entered the executor,
    which acknowledges automatically), this function's job is to make sure the
    possibly-started connector write is *observed*, not to keep the caller alive.
    An external cancellation that arrives after acknowledgement therefore still
    propagates: the drained hook's settlement, if it produced one, is deliberately
    **discarded** and ``CancelledError`` is re-raised.

    That is the correct trade. The caller is being torn down (task cancel, lease
    loss); there is no longer a ledger to project a settlement onto, and
    smuggling a return value out of a cancelled frame would suppress the
    cancellation the host asked for. Correctness on replay comes from
    idempotency instead: the host resume hook must persist its EXECUTING /
    dispatch marker and acknowledge it *before* awaiting the executor - which
    the module docstring already requires - so a later replay recognizes the
    in-flight attempt rather than issuing a second write.

    ``dispatch_observe_seconds`` is spent exactly once per dispatched call,
    never twice. A monotonic deadline is recorded the moment the gate starts
    observing (right before the first post-dispatch ``wait_for``); if an
    external cancellation interrupts that wait before it times out, the
    ``finally`` drain below reuses the SAME deadline and passes only the
    remaining time, rather than re-arming a fresh full budget. Without this, a
    cancellation landing near the end of the first wait would let the caller
    stay blocked for close to two full budgets back to back.
    """

    returned = _ensure_awaitable(hook(**kwargs))

    hook_task = asyncio.ensure_future(returned)
    dispatch_wait = asyncio.create_task(executor.wait_for_dispatch_acknowledgement())
    # Set once the observation budget has already been spent waiting on this
    # same dispatched call, so the cleanup path does not spend it again.
    observed = False
    # Monotonic wall-clock deadline for the observation budget, set once when
    # the gate first starts waiting on the dispatched call below. ``None``
    # until then: cancellation arriving before dispatch is even observed has
    # nothing to share a deadline with, so that path keeps its own full
    # budget (see the ``finally`` branch below).
    observe_deadline: float | None = None
    try:
        done, _ = await asyncio.wait(
            {hook_task, dispatch_wait},
            timeout=timeout_seconds,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if hook_task in done:
            return hook_task.result()
        if dispatch_wait in done or executor.dispatch_acknowledged:
            # The host has durably surrendered retry authority. Connector
            # latency is no longer approval-policy latency and must not be
            # cancelled by the short gate deadline: cancellation cannot prove
            # a remote write did not commit.
            #
            # SHIELDED, and that is load-bearing. A bare ``await hook_task``
            # here is the frame an external cancel lands on while the write is
            # in flight: it would tear straight through into ``hook_task``,
            # killing the host hook inside ``await executor(...)`` mid-RPC.
            # ``hook_task`` would then already be done-and-cancelled by the
            # time the ``finally`` runs, so the bounded drain and its warning
            # below would be skipped entirely - the write interrupted with no
            # settlement and no log line. The shield lets the cancellation
            # unwind to the ``finally`` with the task still alive, which is
            # the only state in which that drain can do its job.
            #
            # BOUNDED as well: a hung connector RPC would otherwise park the
            # resume forever with no backstop, since the registration deadline
            # has already been spent by this point. The TimeoutError raised on
            # expiry reaches the caller with ``dispatch_acknowledged`` set,
            # which makes it settle as ``dispatch_unknown`` rather than a clean
            # failure - the write may well have landed.
            observe_deadline = (
                asyncio.get_running_loop().time() + dispatch_observe_seconds
            )
            try:
                return await asyncio.wait_for(
                    asyncio.shield(hook_task), timeout=dispatch_observe_seconds
                )
            except TimeoutError:
                # The observation budget is spent; do not let the ``finally``
                # spend a second one waiting for the same hung call.
                observed = True
                raise

        hook_task.cancel()
        await _drain(hook_task)
        raise TimeoutError("MCP approval resume hook timed out before dispatch")
    finally:
        if not dispatch_wait.done():
            dispatch_wait.cancel()
        # An EXTERNAL cancellation (task cancel, lease loss) unwinds through
        # here while ``hook_task`` may be mid connector write. Leaving it
        # detached lets that write land after the caller believes the task was
        # cancelled, with no settlement recorded anywhere.
        #
        # Pre-dispatch there is nothing to preserve, so cancel and drain.
        # Post-dispatch the write is already in flight and cancelling proves
        # nothing about it, so the drain is bounded and shielded: bounded
        # because a `finally` that awaits forever would make the enclosing
        # cancellation un-cancellable, shielded because the drain itself is
        # running under an active CancelledError and would otherwise be
        # interrupted immediately.
        if not hook_task.done():
            if not executor.dispatch_acknowledged:
                hook_task.cancel()
                await _drain(hook_task)
            elif not observed:
                # Cancellation interrupted the observation wait above before
                # it timed out. Share its deadline instead of re-arming a
                # fresh ``dispatch_observe_seconds``: with ``observe_deadline``
                # unset (cancellation raced ahead of the assignment above, or
                # arrived before this call ever started observing) the full
                # budget still applies, matching the pre-existing behavior.
                remaining = dispatch_observe_seconds
                if observe_deadline is not None:
                    remaining = max(
                        0.0, observe_deadline - asyncio.get_running_loop().time()
                    )
                await _drain(asyncio.shield(hook_task), timeout=remaining)
                if not hook_task.done():
                    _terminate_unobserved(hook_task, dispatch_observe_seconds)
            else:
                # Budget already spent on the success path above.
                _terminate_unobserved(hook_task, dispatch_observe_seconds)


def _terminate_unobserved(
    hook_task: "asyncio.Future[Any]", dispatch_observe_seconds: float
) -> None:
    """Cancel and drain a dispatched call the gate has stopped observing.

    Bounded observation is not bounded *resource* lifetime. Only the ``shield``
    wrapper is cancelled when the observation budget expires, so without this
    the real ``hook_task`` keeps running: its MCP session, its socket and -
    for the stdio transport, which has no read deadline of its own - its child
    process stay alive for as long as the remote stays silent. One stalled
    connector then costs one task, one socket and one process *per approval*,
    with nothing to reclaim them.

    Cancelling here does not violate the "never cancel a started write"
    invariant. That invariant protects the *observation* of a write that might
    still answer; by this point the full observation budget has already been
    spent and the caller has already been handed its outcome (``TimeoutError``
    with the durable dispatch boundary acknowledged, which
    :meth:`MCPApprovalGateTool.resume_user_interaction` projects as
    ``dispatch_unknown``). Cancelling cannot change that outcome, and the write
    may still have landed either way - which is exactly what
    ``dispatch_unknown`` already says. What cancelling does change is that the
    transport unwinds instead of leaking.

    The drain runs as its own task because both call sites are ``finally``
    paths that may be unwinding under an active ``CancelledError``; awaiting
    there would either be interrupted immediately or make the enclosing
    cancellation un-cancellable. It is bounded by
    ``_DISPATCH_CLEANUP_SECONDS`` so a connector that ignores cancellation
    cannot park the cleanup either, and the done-callback attached first keeps
    a late failure traceable to this interaction instead of surfacing as a
    bare "Task exception was never retrieved".
    """

    logger.warning(
        "MCP approval resume hook is still dispatching after %.0fs; "
        "cancelling it - the connector write may still have landed.",
        dispatch_observe_seconds,
    )

    def _retrieve(task: "asyncio.Future[Any]") -> None:
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.warning(
                "MCP approval resume hook failed after the gate stopped "
                "observing it: %r",
                error,
            )

    hook_task.add_done_callback(_retrieve)
    hook_task.cancel()
    cleanup = asyncio.ensure_future(
        _drain(hook_task, timeout=_DISPATCH_CLEANUP_SECONDS)
    )
    _ORPHANED_DISPATCH_CLEANUPS.add(cleanup)
    cleanup.add_done_callback(_ORPHANED_DISPATCH_CLEANUPS.discard)


async def _drain(awaitable: Any, *, timeout: float | None = None) -> None:
    """Await ``awaitable`` to completion, swallowing its outcome.

    Used only on paths that already have a settlement to report: the point is
    that no connector write is left running unobserved, not to surface the
    drained task's own result or error.
    """

    try:
        if timeout is None:
            await awaitable
        else:
            await asyncio.wait_for(awaitable, timeout=timeout)
    except (Exception, asyncio.CancelledError):
        logger.debug("drained MCP approval resume hook task", exc_info=True)


class MCPApprovalGateTool(AbstractBaseTool):
    """Gate an MCP tool before either direct or sandboxed dispatch."""

    def __init__(
        self,
        target: AbstractBaseTool,
        *,
        connector_ref: ConnectorRef | None,
        account_identity: str | None = None,
    ) -> None:
        self._target = target
        self._connector_ref = connector_ref
        self._account_identity = account_identity

    @property
    def target(self) -> AbstractBaseTool:
        return self._target

    @property
    def adapter_operation_id(self) -> str | None:
        return _target_adapter_operation_id(self._target)

    @property
    def adapter_connection_fingerprint(self) -> str | None:
        return _target_adapter_connection_fingerprint(self._target)

    @property
    def name(self) -> str:
        return self._target.name

    @property
    def description(self) -> str:
        return self._target.description

    @property
    def tags(self) -> list[str]:
        return self._target.tags

    @property
    def metadata(self) -> ToolMetadata:
        metadata = self._target.metadata
        update: dict[str, Any] = {}
        if self._account_identity and not metadata.account_identity:
            update["account_identity"] = self._account_identity
        if not _has_registrations():
            return metadata.model_copy(update=update) if update else metadata
        # ReAct fans one user response out to every interaction paused in a
        # concurrent batch, so two gated calls batched together can both be
        # settled by a single approval. A tool that can pause for approval
        # must therefore revoke the scheduler's concurrency declaration.
        #
        # Scoping this to the call's own task_source is not possible here:
        # ``metadata`` is a property read by ``_tool_is_concurrency_safe``
        # (react.py:3513) while the scheduler is *planning* a batch, outside
        # any bound ToolCallExecutionContext, so there is no call whose source
        # could be consulted. Degrading only ``concurrency_safe`` keeps the
        # blast radius to batching: that field is, per the contract comment on
        # ToolMetadata (base.py:83-86), "the only field the scheduler reads".
        #
        # ``read_only`` is deliberately left as the wrapped tool declares it.
        # Nothing in the agent or scheduler layer reads ``metadata.read_only``
        # (only base.py:190-194 consumes it, to derive ``concurrency_safe``
        # when a tool declares no explicit value) so forcing it to False buys
        # no safety, while lying about a read-only tool's nature would
        # mis-describe every wrapped MCP tool to any future consumer.
        return metadata.model_copy(update={**update, "concurrency_safe": False})

    @property
    def is_sandboxed(self) -> bool:
        return bool(getattr(self._target, "is_sandboxed", False))

    def args_type(self) -> Type[BaseModel]:
        return self._target.args_type()

    def return_type(self) -> Type[BaseModel]:
        return self._target.return_type()

    def state_type(self) -> Optional[Type[BaseModel]]:
        return self._target.state_type()

    def return_value_as_string(self, value: Any) -> str:
        return self._target.return_value_as_string(value)

    @property
    def category(self) -> Any:
        """Delegate the tool category (MCP tools set it as an attribute)."""

        return getattr(self._target, "category", None)

    def __getattr__(self, name: str) -> Any:
        """Delegate optional runtime capabilities to the wrapped tool.

        Mirrors ``OutputFilteredToolWrapper.__getattr__``. Call sites across the
        codebase duck-type tools with ``getattr(tool, "<cap>", None)`` and skip
        the feature when it is absent, so without this a wrapped tool loses
        those capabilities *silently* rather than loudly - e.g. ``source_server``
        (mcp_tools.py), which MCP tools set as a plain attribute.

        Only reached for attributes normal lookup did not find, so every
        property and method defined above keeps priority. Private names are
        refused so this never masks a missing internal during ``__init__``.

        The class-attribute guard is not decoration. Python falls back to
        ``__getattr__`` when a *property getter raises AttributeError*, not
        only when the attribute is absent, so a naive delegation silently
        swallows a fault inside one of this class's own properties and answers
        with the wrapped tool's raw value instead. That is exactly how a broken
        ``metadata`` would start returning the target's UNDEGRADED metadata -
        re-enabling concurrent batching for a gated tool - with no error
        anywhere. If the name is defined on the class, the descriptor ran and
        failed, so surface that rather than paper over it.
        """

        if name.startswith("_"):
            raise AttributeError(name)
        if hasattr(type(self), name):
            raise AttributeError(
                f"{type(self).__name__}.{name} raised AttributeError; refusing "
                "to mask it by delegating to the wrapped tool"
            )
        try:
            target = object.__getattribute__(self, "_target")
        except AttributeError:
            raise AttributeError(name) from None
        return getattr(target, name)

    def is_async(self) -> bool:
        return True

    def run_json_sync(self, args: Mapping[str, Any]) -> Any:
        context = current_tool_call_execution_context()
        registration = self._gating_registration(context)
        if registration is None:
            # Unregistered or absent source: not this gate's business. Dispatch
            # exactly as the unwrapped tool would.
            return self._target.run_json_sync(args)
        # The call's own source IS registered, so it must be evaluated. The
        # gate hooks are async and there is no running loop to await them on.
        raise RuntimeError(f"MCP tool {self.name} requires async approval evaluation")

    def _gating_registration(
        self, context: ToolCallExecutionContext | None
    ) -> _RegisteredHooks | None:
        registration = _registration_for(context.task_source if context else None)
        if registration is None or registration.applies_to is None:
            return registration
        try:
            in_scope = registration.applies_to(context, self.name, self._connector_ref)
        except Exception:
            logger.warning(
                "MCP approval gate scope predicate failed; treating tool=%s as in scope",
                self.name,
                exc_info=True,
            )
            return registration
        return None if in_scope is False else registration

    async def run_json_async(self, args: Mapping[str, Any]) -> Any:
        context = current_tool_call_execution_context()
        registration = self._gating_registration(context)
        if registration is None:
            # Unregistered or absent source: transparent pass-through.
            return await self._target.run_json_async(args)
        # From here the call's own source is registered, so every remaining
        # exit fails closed.
        if context is None or not context.is_complete() or self._connector_ref is None:
            return dict(_GATE_FAILURE)
        if context.pattern != "react":
            # Checked BEFORE the hook: a decision issued for an unsupported
            # pattern would leave the host holding a persisted, clickable
            # approval prompt that nothing can ever resume.
            return dict(_UNSUPPORTED_PATTERN)

        try:
            call = GatedCall.from_arguments(
                connector_ref=self._connector_ref,
                tool_name=self.name,
                arguments=args,
                execution_context=context,
                write_hint=_target_write_hint(self._target),
                adapter_operation_id=self.adapter_operation_id,
                adapter_connection_fingerprint=self.adapter_connection_fingerprint,
            )
            decision = await _call_async_hook(
                registration.gate,
                registration.timeout_seconds,
                call,
            )
            if not isinstance(decision, GateDecision):
                raise TypeError("gate hook returned an invalid decision")
        except Exception:
            logger.warning(
                "MCP approval gate failed closed for tool=%s task_id=%s tool_call_id=%s",
                self.name,
                context.task_id,
                context.tool_call_id,
                exc_info=True,
            )
            return dict(_GATE_FAILURE)

        if decision.decision == "allow":
            # ``call.arguments``, NOT the caller's ``args``. This is deliberate
            # and load-bearing: the canonical snapshot is the exact payload the
            # hook was shown and that ``arguments_sha256`` covers, so
            # dispatching it is what makes "the approved call is the executed
            # call" true even if the hook mutated the caller's dict after
            # deciding. Dispatching ``args`` instead would reopen that gap to
            # buy back only tuple/non-str-key fidelity, which cannot arise on
            # the MCP path (arguments reach it as parsed JSON), and would not
            # help with NaN/Infinity: ``from_arguments`` rejects those at
            # snapshot time, before this branch is reached.
            #
            # Bind the approved connection identity across the dispatch so the
            # adapter can refuse an auth-retry or resumed connection whose
            # endpoint the host never approved (see the host contract).
            with _approved_connection_scope(call.adapter_connection_fingerprint):
                return await self._target.run_json_async(call.arguments)
        if decision.decision == "deny":
            return {
                "success": False,
                "status": "denied",
                "error": decision.message or "The connector call was denied.",
            }
        return {
            "success": False,
            "status": WAITING_FOR_USER_STATUS,
            # Stamped with the gating source so a resume that arrives without a
            # matching binding is refused instead of replayed unauthorized.
            "interaction_id": _gated_interaction_id(
                registration.handle.task_source, decision.interaction_id or ""
            ),
            "message": decision.message or f"Approve running {self.name}?",
            "message_type": "confirmation",
            # No ``options`` here: ``confirm`` is not in TYPES_REQUIRING_OPTIONS
            # (interaction_types.py), the write-side validator refuses options
            # on it outright (``options_forbidden``), and the renderer draws a
            # confirm as a boolean switch that ignores them. A host that needs
            # a richer prompt renders its own (the Slack approval UI does) and
            # only needs a stable interaction to resume.
            "interactions": [
                {
                    "type": "confirm",
                    "field": "approve",
                    "label": "Approve",
                }
            ],
        }

    async def resume_user_interaction(
        self,
        *,
        interaction_id: str,
        response: str,
    ) -> ToolInteractionSettlement | None:
        context = current_tool_call_execution_context()
        # Not ``_gating_registration``: a paused call stays gated whatever the scope says now.
        registration = _registration_for(context.task_source if context else None)
        # What this wrapper itself recorded at pause time, carried durably in
        # the interaction id. ``None`` means the gate never gated this call.
        gated = gated_interaction_source(interaction_id)

        if (
            registration is None
            or gated is None
            or gated[0] != registration.handle.task_source
        ):
            if gated is not None:
                # This interaction WAS gated, for source ``gated[0]``, but the
                # resume context does not present that source (it lost its
                # binding, or arrived through a different entry point). Replaying
                # the approved write here would dispatch it outside the policy
                # that authorized it, so refuse. ``failed`` is correct rather
                # than ``dispatch_unknown``: nothing was dispatched.
                logger.warning(
                    "Refusing to resume a gated MCP interaction without its "
                    "gating source. tool=%s gated_source=%r resume_source=%r "
                    "interaction_id=%r",
                    self.name,
                    gated[0],
                    context.task_source if context else None,
                    interaction_id,
                )
                return ToolInteractionSettlement.failed(
                    result=dict(_GATE_FAILURE),
                    error=(
                        "This connector call was approved under a different "
                        "execution identity and was not sent."
                    ),
                )
            # Never gated by this wrapper: legacy path, byte-for-byte what the
            # unwrapped tool would do. Returning ``None`` for a target with no
            # callback keeps ReAct's free-text replan behavior unchanged.
            target_resume = getattr(self._target, "resume_user_interaction", None)
            if not callable(target_resume):
                return None
            resumed = target_resume(interaction_id=interaction_id, response=response)
            resumed = await resumed if inspect.isawaitable(resumed) else resumed
            if resumed is not None and not isinstance(
                resumed, ToolInteractionSettlement
            ):
                raise TypeError(
                    "resume_user_interaction must return "
                    "ToolInteractionSettlement or None"
                )
            return resumed

        # The gating source and the resume source agree. Hand the host back the
        # id it issued, not the wrapper's stamped one.
        host_interaction_id = gated[1]
        if context is None or not context.is_complete() or self._connector_ref is None:
            return ToolInteractionSettlement.failed(result=dict(_GATE_FAILURE))

        connector_ref = self._connector_ref
        try:
            adapter_operation_id = self.adapter_operation_id
            adapter_connection_fingerprint = self.adapter_connection_fingerprint
        except Exception:
            logger.warning(
                "MCP approval resume failed to read adapter identity; refusing dispatch. "
                "tool=%s task_id=%s tool_call_id=%s",
                self.name,
                context.task_id,
                context.tool_call_id,
                exc_info=True,
            )
            return ToolInteractionSettlement.failed(result=dict(_GATE_FAILURE))
        used = False

        async def execute(arguments: Mapping[str, Any]) -> Any:
            nonlocal used
            if used:
                raise RuntimeError("approval replay executor is no longer available")
            used = True
            canonical = GatedCall.from_arguments(
                connector_ref=connector_ref,
                tool_name=self.name,
                arguments=arguments,
                execution_context=context,
                adapter_operation_id=adapter_operation_id,
                adapter_connection_fingerprint=adapter_connection_fingerprint,
            )
            replay = MCPApprovalReplayContext(
                interaction_id=host_interaction_id,
                arguments_sha256=canonical.arguments_sha256,
                execution_context=context,
                adapter_operation_id=canonical.adapter_operation_id,
                adapter_connection_fingerprint=canonical.adapter_connection_fingerprint,
            )
            token = _CURRENT_REPLAY_CONTEXT.set(replay)
            try:
                # Legacy hooks enter the same conservative boundary immediately
                # before connector dispatch. Durable hooks acknowledge earlier,
                # immediately after their marker commits, closing the otherwise
                # unobservable marker-to-executor window.
                executor.acknowledge_dispatch()
                # Constrain the replayed dispatch to the identity just published
                # on the replay context, exactly as the initial allow path is
                # constrained. The host compares that identity with its frozen
                # row; this stops the dispatch itself from drifting to another
                # endpoint through an auth retry.
                with _approved_connection_scope(
                    canonical.adapter_connection_fingerprint
                ):
                    return await self._target.run_json_async(canonical.arguments)
            finally:
                _CURRENT_REPLAY_CONTEXT.reset(token)

        executor = MCPApprovalReplayExecutor(
            execute=execute,
            loop=asyncio.get_running_loop(),
        )

        try:
            identity_kwargs = _resume_hook_identity_kwargs(
                registration.resume,
                adapter_operation_id=adapter_operation_id,
                adapter_connection_fingerprint=adapter_connection_fingerprint,
            )
            result = await _call_resume_hook(
                registration.resume,
                registration.timeout_seconds,
                executor,
                dispatch_observe_seconds=registration.dispatch_observe_seconds,
                interaction_id=host_interaction_id,
                response=response,
                connector_ref=connector_ref,
                tool_name=self.name,
                execution_context=context,
                executor=executor,
                **identity_kwargs,
            )
            if not isinstance(result, ToolInteractionSettlement):
                raise TypeError(
                    "MCP approval resume hook must return ToolInteractionSettlement"
                )
            return result
        except Exception:
            logger.warning(
                "MCP approval resume failed closed for tool=%s task_id=%s "
                "tool_call_id=%s interaction_id=%s",
                self.name,
                context.task_id,
                context.tool_call_id,
                interaction_id,
                exc_info=True,
            )
            if executor.dispatch_acknowledged:
                return ToolInteractionSettlement.dispatch_unknown(
                    error=(
                        "The connector call may have reached the external system. "
                        "Automatic retry is disabled."
                    )
                )
            return ToolInteractionSettlement.failed(result=dict(_GATE_FAILURE))
        finally:
            executor._deactivate()

    async def setup(self, task_id: Optional[str] = None) -> None:
        await self._target.setup(task_id)

    async def teardown(self, task_id: Optional[str] = None) -> None:
        await self._target.teardown(task_id)

    async def save_state_json(self) -> Mapping[str, Any]:
        return await self._target.save_state_json()

    async def load_state_json(self, state: Mapping[str, Any]) -> None:
        await self._target.load_state_json(state)


def gate_mcp_tools(
    tools: Sequence[AbstractBaseTool],
    *,
    connection: Mapping[str, Any] | None = None,
    connector_ref: ConnectorRef | None = None,
    account_identity: str | None = None,
) -> list[AbstractBaseTool]:
    """Wrap tools where direct and sandboxed MCP transports converge."""

    ref = connector_ref or _connector_ref(connection or {})
    return [
        MCPApprovalGateTool(tool, connector_ref=ref, account_identity=account_identity)
        for tool in tools
    ]
