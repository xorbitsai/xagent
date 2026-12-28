"""Host-scoped approval boundary for deferred MCP calls.

The module has no web or ORM dependencies. A host registers async hooks for
one exact task source, and the MCP loader wraps both direct and sandboxed tools
at their common host-side boundary.

Scoping contract
----------------
Dispatch policy and interactive approval are independent. A host can set
``mcp_dispatch_policy`` for one request and reset its token in a finally block.
With no binding, the independent registered action policy still applies. A bound
callback runs even if the task source has no approval registration or the
approval predicate excludes this call. It receives the trusted connector
reference, personal catalog app ID (either may be absent), and write hint.
Return None to allow or a user-facing string to deny. Exceptions deny without
exposing exception text. Synchronous calls run it inline, async calls on a
worker thread. The callback must only check permission, never dispatch: a
worker may finish after the caller has timed out. The initial async check and
post-approval recheck each have a 10-second deadline, even without a registered
approval hook. Async checks use ``run_blocking`` so the host can track workers
in its tracking scopes. The callback must bound its own I/O because cancelling
the wait cannot stop a running worker.

**An unregistered or absent task source skips interactive approval.**
In-scope sync calls raise RuntimeError after any policy denials. In-scope
async calls require a complete execution identity and a connector ref, except
for explicitly trusted catalog reads described below. A paused call that
required dispatch policy also requires a host resolver on replay, even on
a new worker with no request-local binding.
The wrapper reports the target's metadata except for concurrency safety,
which is disabled process-wide while any registration is installed.

Hosts that need gating must therefore bind ``task_source`` at their own entry
point. A host that registers a gate for ``"slack"`` but forgets to bind
``task_source="slack"`` on its executions gets *no* approval prompt; it does
not get a fleet-wide outage. This is deliberate: the wrapper sits on the single
loader boundary shared by every execution entry point in the process, so a
global fail-closed rule would take every other host's MCP traffic - read-only
calls included - down with it the moment any one tenant registered a gate.

The wrapper also fails closed without a matching approval registration in
:meth:`MCPApprovalGateTool.resume_user_interaction` for an interaction that
*this wrapper itself* gated at pause time. That fact is carried durably in the
issued interaction id (see :func:`_gated_interaction_id`), so an approval that
loses its source binding between pause and resume is refused instead of being
replayed unauthorized. An interaction the gate never gated resumes through the
legacy path untouched.

Rollout and rollback
--------------------
Deploy readers that understand both legacy and policy-marked interaction IDs
to every resume worker first. Include the requester resolver and denial
settlement hooks. Only then bind ``mcp_dispatch_policy`` on new calls: older
readers can consume a marked response without settling it. Unmarked approvals
retain their original behavior, regardless of the approver's permissions.

An action policy alone leaves interaction IDs unmarked. Before enabling
it on any caller, deploy resume hooks that revalidate the frozen requester
and operation on every worker, including for outstanding unmarked approvals.
Keep those hooks in place through rollback until affected approvals settle.
Legacy resume workers cannot detect this requirement from the ID.

Before rollback, stop issuing marked approvals. Keep capable readers and the
resolver installed until all outstanding marked calls have settled, or route
those responses exclusively to capable workers. Never strip a marker or
resubmit a write to drain the queue.

Host contract
-------------
An active registration's action_policy runs even outside applies_to, inline
for sync and on a bounded worker for async calls. It runs again after automatic
allow and after successful trusted-read verification. Calls excluded by
applies_to pass through after policy checks without consulting the verifier.
On replay the host resume hook owns revalidation. The host binds the
catalog app ID. The adapter operation ID identifies a raw tool name and the
server write hint is untrusted. Neither proves read safety. For in-scope async calls
without a connector ref, trusted_catalog_read must independently verify the
exact app and operation against host-owned definitions. Only an explicit True
with a matching read hint and successful policy checks skips GatedCall and the
approval hook, in both ReAct and DAG. No interaction is created.
The verifier runs off-loop on a bounded worker with a 10-second deadline.
Timeout, exceptions and non-True results deny dispatch. A timeout cannot stop
a running worker, so the verifier must be fast, thread-safe and bound its I/O.

The host owns the durable ledger and requester identity. In particular, a
host that pauses governed calls must register ``resolve_replay_policy``.
It receives the host interaction ID and execution context on a worker thread.
Use the trusted ledger to verify the original request and return a synchronous
policy for that requester, never the person approving the call. Returning
None or raising refuses dispatch. After awaiting the executor check
``executor.pre_dispatch_denial``. If present, persist and return that exact
settlement before interpreting any connector response. This is a guarded
rejection even if the durable marker was already acknowledged. ReAct may
consume the response immediately and never call the resume hook again.

Denial persistence has its own ``timeout_seconds`` budget. The gate cancels
a stalled hook. Its database work may still complete. If the hook raises,
is cancelled or fails to return the denial, the gate revokes the executor
and tries ``reconcile_denial`` once with a fresh budget. Durable hosts should
register this async hook. Verify the execution identity and idempotently
settle only the matching marker, allowing for a racing original write.
Never dispatch from reconciliation. If storage remains unavailable, retain
the decision in a durable retry queue and retry only that settlement. The
gate cannot guarantee persistence across host outages. Failure to persist
never changes a known rejection into an uncertain write or a retryable error.

1. **Persist and acknowledge a dispatch marker before awaiting the executor.**
   The resume hook receives a callable :class:`MCPApprovalReplayExecutor` under
   the existing ``executor`` keyword. After durably recording that this
   interaction has entered dispatch (an ``EXECUTING`` row, an outbox entry -
   whatever its ledger calls it), the host must synchronously call
   :meth:`MCPApprovalReplayExecutor.acknowledge_dispatch` before awaiting the
   executor. From that acknowledgement onward the gate treats the call as
   possibly committed, even if cancellation lands before executor entry. Old
   integrations remain compatible. The executor acknowledges automatically
   immediately before dispatch. Only the host's own marker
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

3. **Treat missing adapter identity as non-reusable and verify it at resume.**
   When present, :attr:`GatedCall.adapter_operation_id` and
   :attr:`GatedCall.adapter_connection_fingerprint` identify the raw operation
   and connection the adapter will dispatch. The gate forwards only evidence the
   adapter supplies; ``None`` means the host must use one-time approval rather
   than infer identity from the model-facing tool alias or stored configuration.
   At resume, the gate re-observes the selected replay target's adapter identity
   and exposes it on :class:`MCPApprovalReplayExecutor` (before dispatch) and on
   :class:`MCPApprovalReplayContext` (during dispatch), alongside the separate
   read-only :attr:`MCPApprovalReplayExecutor.dispatch_allowed` signal (which
   is ``False`` when reading adapter identity raised). A host must reconcile
   any prior durable outcome first, then verify both
   :attr:`MCPApprovalReplayExecutor.dispatch_allowed` and any frozen identity
   values before persisting or acknowledging a fresh dispatch marker, refusing
   if either check fails.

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
A host that wants to gate one tenant or one channel flow can either **stamp a
distinct ``Task.source`` on the tasks it creates** and register that value, or
(when a source such as ``"external"`` is shared across tenants or kept
installed during a feature-flag rollback) supply a zero-argument ambient
:data:`ActiveHook` via ``is_active`` on :func:`register_mcp_approval_gate`.
Neither ``is_active`` nor ``applies_to`` is consulted by
:meth:`MCPApprovalGateTool.resume_user_interaction`: once a call was paused
under a gating source, its pending interaction stays resumable after a scope or
feature-flag rollback as long as the matching source registration remains
installed. Note that while any registration remains installed (even when
``is_active()`` returns ``False``), :attr:`MCPApprovalGateTool.metadata`
reports ``concurrency_safe=False`` globally for every wrapped MCP tool, so
parallel MCP tool batching stays disabled for hosts with parallel tool
execution enabled.

**A nested sub-agent run is not covered by the parent's registration.** An
``AgentTool`` delegation builds a fresh execution context with no inherited
``task_source``, and nested interactions are unsupported
(``agent_tool._classify_delegated_child_failure`` turns a paused child into a
failure), so a child cannot pause for approval even in principle. Rather than
let a delegated run dispatch governed connector writes outside the parent's
approval scope, ``AgentTool`` refuses to materialize MCP tools for a child
whose parent source has an active registration, and reports them to the model
as unavailable. When the parent's source uses ``is_active``, nested delegation
evaluates that zero-argument ambient predicate (never call-level
``applies_to``), failing closed whenever it raises. A parent with no bound
execution context, an unregistered source, or a source whose ``is_active()``
returns ``False`` is unaffected.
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

from ....utils.blocking import run_blocking
from ...user_interaction import WAITING_FOR_USER_STATUS, ToolInteractionSettlement
from .base import AbstractBaseTool, ToolMetadata
from .connector_runtime import (
    MAX_ADAPTER_CONNECTION_FINGERPRINT_LENGTH,
    MAX_ADAPTER_OPERATION_ID_LENGTH,
    ConnectorRef,
    normalize_adapter_connection_fingerprint,
    normalize_adapter_operation_id,
    read_adapter_identity_attribute,
    validate_adapter_identity_value,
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
    invocation_id: str | None = None
    # The host clock time zone for this call, bridged from the execution
    # context metadata. Only the adapter that owns the trusted built-in
    # calendar tool may forward it, as requester metadata.
    requester_timezone: str | None = None

    def __post_init__(self) -> None:
        if not self.tool_call_id:
            raise ValueError("tool_call_id must not be empty")
        if self.invocation_id is not None and not self.invocation_id.strip():
            raise ValueError("invocation_id must not be blank when provided")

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


def _validate_adapter_identity(
    operation_id: str | None,
    connection_fingerprint: str | None,
) -> None:
    validate_adapter_identity_value(
        operation_id,
        "adapter_operation_id",
        MAX_ADAPTER_OPERATION_ID_LENGTH,
    )
    validate_adapter_identity_value(
        connection_fingerprint,
        "adapter_connection_fingerprint",
        MAX_ADAPTER_CONNECTION_FINGERPRINT_LENGTH,
    )


def _undeclared_hint() -> MCPWriteHint:
    from .mcp_adapter import MCPWriteHint

    return MCPWriteHint.UNDECLARED


@dataclass(frozen=True)
class GatedCall:
    """Canonical, immutable snapshot presented to a host approval hook.

    ``arguments_sha256`` is the approval's identity: the host is expected to
    freeze it alongside whatever it shows the approver, and to compare it again
    at resume. See "Host contract" in the module docstring - the gate publishes
    both digests but deliberately never compares them itself.

    ``adapter_operation_id`` and ``adapter_connection_fingerprint`` are optional
    evidence from the wrapped adapter about the call it will dispatch. They are
    ``None`` when the adapter cannot prove them; a host must then fall back to
    one-time approval. At resume, the gate re-observes these attributes on the
    selected replay target and exposes them on
    :class:`MCPApprovalReplayExecutor` and :class:`MCPApprovalReplayContext`.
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
        _validate_adapter_identity(
            self.adapter_operation_id,
            self.adapter_connection_fingerprint,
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
DenialReconciliationHook = Callable[..., Any]
ScopeHook = Callable[[ToolCallExecutionContext | None, str, ConnectorRef | None], bool]
ActiveHook = Callable[[], bool]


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
    adapter_operation_id: str | None = None
    adapter_connection_fingerprint: str | None = None

    def __post_init__(self) -> None:
        _validate_adapter_identity(
            self.adapter_operation_id,
            self.adapter_connection_fingerprint,
        )


# Host policy is independent of interactive approval. Read at dispatch, never
# at tool creation: cached adapters may serve different requesters.
DispatchPolicy = Callable[[ConnectorRef | None, str | None, "MCPWriteHint"], str | None]
ActionPolicy = Callable[
    [
        ToolCallExecutionContext,
        ConnectorRef | None,
        str | None,
        str | None,
        "MCPWriteHint",
    ],
    str | None,
]
ReplayPolicyResolver = Callable[[str, ToolCallExecutionContext], DispatchPolicy | None]
mcp_dispatch_policy: ContextVar[DispatchPolicy | None] = ContextVar(
    "mcp_dispatch_policy", default=None
)


def _policy_failure(
    message: str = "Unable to verify connector permissions. The call was not sent.",
) -> dict[str, Any]:
    return {"success": False, "status": "denied", "error": message}


_POLICY_TIMEOUT_SECONDS = 10.0


async def _bounded_policy_check(
    check: Callable[[], dict[str, Any] | None], timeout: float
) -> dict[str, Any] | None:
    """The worker only checks permissions. A late answer can never send a call."""
    try:
        return await asyncio.wait_for(run_blocking(check), timeout=timeout)
    except TimeoutError:
        return _policy_failure(
            "Connector permission check timed out. The call was not sent."
        )
    except Exception:
        return _policy_failure()


@dataclass
class _ReplayAuthorization:
    """A single bounded lookup. The worker has no capability to send the call."""

    check: Callable[[], dict[str, Any] | None]
    timeout: float
    started: asyncio.Event = field(default_factory=asyncio.Event)
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    denial: ToolInteractionSettlement | None = None

    async def evaluate(self) -> dict[str, Any] | None:
        self.started.set()
        try:
            refused = await _bounded_policy_check(self.check, self.timeout)
            if refused is not None:
                # ReAct guards the rest of this turn against another write
                # after a rejection. An ordinary failure would invite a retry.
                self.denial = ToolInteractionSettlement.rejected(
                    result=refused, error=refused["error"]
                )
            return refused
        finally:
            self.finished.set()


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
    Check :attr:`dispatch_allowed` before recording a fresh dispatch marker;
    when ``False``, only reconciliation of prior durable outcomes is safe and
    awaiting the executor is refused.
    """

    def __init__(
        self,
        *,
        execute: Callable[[Mapping[str, Any]], Any],
        loop: asyncio.AbstractEventLoop,
        authorization: _ReplayAuthorization | None = None,
        adapter_operation_id: str | None = None,
        adapter_connection_fingerprint: str | None = None,
        dispatch_allowed: bool = True,
    ) -> None:
        _validate_adapter_identity(
            adapter_operation_id,
            adapter_connection_fingerprint,
        )
        self._authorization = authorization
        self._used = False
        self._execute = execute
        self._loop = loop
        self._adapter_operation_id = adapter_operation_id
        self._adapter_connection_fingerprint = adapter_connection_fingerprint
        self._dispatch_allowed = bool(dispatch_allowed)
        self._dispatch_acknowledged = ThreadEvent()
        self._dispatch_notification = asyncio.Event()
        self._lifecycle_lock = RLock()
        self._active = True

    @property
    def adapter_operation_id(self) -> str | None:
        """Raw adapter operation id observed on the selected replay target."""

        return self._adapter_operation_id

    @property
    def adapter_connection_fingerprint(self) -> str | None:
        """Adapter connection fingerprint observed on the selected replay target."""

        return self._adapter_connection_fingerprint

    @property
    def dispatch_allowed(self) -> bool:
        """Whether fresh connector dispatch is permitted on this executor."""

        return self._dispatch_allowed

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

    @property
    def pre_dispatch_denial(self) -> ToolInteractionSettlement | None:
        """Definite policy refusal, independent of the durable dispatch marker."""
        return self._authorization.denial if self._authorization else None

    async def __call__(self, arguments: Mapping[str, Any]) -> Any:
        with self._lifecycle_lock:
            if not self._active or self._used:
                raise RuntimeError("approval replay executor is no longer available")
            if not self._dispatch_allowed:
                raise RuntimeError(
                    "MCP adapter identity is unavailable; fresh dispatch is refused"
                )
            self._used = True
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
    reconcile_denial: DenialReconciliationHook | None = None
    resolve_replay_policy: ReplayPolicyResolver | None = None
    is_active: ActiveHook | None = None
    action_policy: ActionPolicy | None = None
    trusted_catalog_read: Callable[[str, str], bool] | None = None


_REGISTRATIONS: dict[str, _RegisteredHooks] = {}
_REGISTRATIONS_LOCK = RLock()
_CURRENT_TOOL_CALL_CONTEXT: ContextVar[ToolCallExecutionContext | None] = ContextVar(
    "xagent_mcp_gate_tool_call_context", default=None
)
_CURRENT_REPLAY_CONTEXT: ContextVar[MCPApprovalReplayContext | None] = ContextVar(
    "xagent_mcp_gate_replay_context", default=None
)


def register_mcp_approval_gate(
    *,
    task_source: str,
    gate: GateHook,
    resume: GateResumeHook,
    timeout_seconds: float = 10.0,
    dispatch_observe_seconds: float | None = None,
    applies_to: ScopeHook | None = None,
    reconcile_denial: DenialReconciliationHook | None = None,
    resolve_replay_policy: ReplayPolicyResolver | None = None,
    is_active: ActiveHook | None = None,
    action_policy: ActionPolicy | None = None,
    trusted_catalog_read: Callable[[str, str], bool] | None = None,
) -> MCPApprovalGateRegistration:
    """Register async hooks for one task source; duplicate scopes are refused.

    ``action_policy(context, connector_ref, catalog_app_id, operation_id, hint)``
    may restrict first dispatch even for calls outside ``applies_to`` (including
    actor stdio without a persisted server). Return None to continue or a denial
    message. The synchronous check runs off-loop on async calls. The host must
    recheck frozen operations in its resume hook before dispatch. The policy
    runs again after a gate returns allow. The optional synchronous
    ``trusted_catalog_read(app_id, operation_id)`` must authorize the exact
    pair from host-owned data independently of wire annotations. It runs on a
    bounded worker off-loop with a 10-second deadline. Keep it thread-safe
    and fast, with its own I/O timeouts. Exceptions, timeout and any result
    other than True deny dispatch. See the Host contract above.

    ``is_active()`` is an optional zero-argument synchronous predicate
    reflecting stable ambient host scope (such as a process rollout flag or a
    host-bound ``ContextVar`` spanning the entire run, never per-call or
    per-step state). Both first-dispatch gating and nested delegation
    (:func:`has_approval_gate_for_source`) consult it; returning exactly
    ``False`` treats the registration as inactive for new calls and nested
    delegation, while anything else, including an exception, fails closed and
    keeps it active. Resume is never gated by ``is_active``.

    ``resolve_replay_policy(interaction_id, execution_context)`` restores a
    required policy from the original request (see Host contract). The
    resolver and permission lookup share a separate ``timeout_seconds`` budget
    at executor entry, before observing the potentially sent connector call.

    ``reconcile_denial`` receives only keyword arguments ``interaction_id``,
    ``execution_context``, ``connector_ref``, ``tool_name`` and ``denial`` for
    settlement recovery (see Host contract). It has no executor.

    ``applies_to(context, tool_name, connector_ref)`` is an optional
    synchronous scope predicate for interactive approval, evaluated after
    dispatch policy and ``is_active``. Exactly ``False`` skips interactive approval, as
    if the source were unregistered; anything else, including an exception,
    keeps it in scope. Resume is never scoped: a paused interaction is already
    in scope.

    ``dispatch_observe_seconds`` bounds how long the gate will wait to OBSERVE
    a connector write *this registration* has already dispatched, once its
    resume hook enters the one-shot executor (see ``_DISPATCH_OBSERVE_SECONDS``
    and :func:`_call_resume_hook`). It is deliberately independent from
    ``timeout_seconds``, which bounds each host preparation, policy
    and denial settlement phase. Leave it unset to use the module default;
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
    if reconcile_denial is not None and not callable(reconcile_denial):
        raise TypeError("reconcile_denial must be callable")
    if resolve_replay_policy is not None and (
        not callable(resolve_replay_policy)
        or inspect.iscoroutinefunction(resolve_replay_policy)
    ):
        raise TypeError("resolve_replay_policy must be a synchronous callable")
    if action_policy is not None and (
        not callable(action_policy) or inspect.iscoroutinefunction(action_policy)
    ):
        raise TypeError("action_policy must be a synchronous callable")
    if trusted_catalog_read is not None:
        if not callable(trusted_catalog_read) or inspect.iscoroutinefunction(
            trusted_catalog_read
        ):
            raise TypeError("trusted_catalog_read must be a synchronous callable")
        if action_policy is None:
            raise TypeError("trusted_catalog_read requires an action policy")
    if applies_to is not None and (
        not callable(applies_to) or inspect.iscoroutinefunction(applies_to)
    ):
        raise TypeError("applies_to must be a synchronous callable")
    if is_active is not None and (
        not callable(is_active) or inspect.iscoroutinefunction(is_active)
    ):
        raise TypeError("is_active must be a synchronous callable")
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
            reconcile_denial=reconcile_denial,
            resolve_replay_policy=resolve_replay_policy,
            is_active=is_active,
            action_policy=action_policy,
            trusted_catalog_read=trusted_catalog_read,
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


def _registration_is_active(registration: _RegisteredHooks) -> bool:
    if registration.is_active is None:
        return True
    try:
        active = registration.is_active()
    except Exception:
        logger.warning(
            "MCP approval gate is_active predicate failed for source=%r; "
            "treating registration as active",
            registration.handle.task_source,
            exc_info=True,
        )
        return True
    return active is not False


def has_approval_gate_for_source(task_source: str | None) -> bool:
    """Whether calls bound to ``task_source`` are subject to an approval gate.

    Public because the host wiring has to answer one question this module
    cannot answer for it: may a *delegated* run materialize connectors that
    the delegating run would have had to get approved? A nested run builds its
    own execution context and cannot pause for approval, so the wiring uses
    this to refuse those connectors rather than let them dispatch outside the
    parent's scope. ``None`` is never gated, matching dispatch.

    Deliberately ignores ``applies_to``: the delegating call's tool identity
    is unknown here, and a child cannot pause, so a call-scoped source stays
    refused rather than risk an unapproved dispatch. Consults ``is_active``
    when configured, failing closed on any exception.
    """

    registration = _registration_for(task_source)
    if registration is None:
        return False
    return _registration_is_active(registration)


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
# Version the gate-owned length field, leaving arbitrary host IDs untouched.
_POLICY_TAG = "p"


def _gated_interaction_id(
    task_source: str, host_interaction_id: str, *, requires_policy: bool = False
) -> str:
    """Stamp the gating source onto a host-issued interaction id.

    The source is length-prefixed rather than merely delimited: a registered
    ``task_source`` may legitimately contain the separator, and a plain
    three-way split would then recover a *prefix* of the real source and
    silently match a different registration.
    """

    return _GATED_INTERACTION_SEPARATOR.join(
        (
            _GATED_INTERACTION_PREFIX,
            (_POLICY_TAG if requires_policy else "") + str(len(task_source)),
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
    raw_length = raw_length.removeprefix(_POLICY_TAG)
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


def _ensure_awaitable(returned: Any) -> Any:
    """Reject a hook that is not async, before anything is scheduled."""

    if not inspect.isawaitable(returned):
        raise TypeError("MCP approval gate hooks must be async")
    return returned


async def _call_async_hook(
    hook: Callable[..., Any], timeout_seconds: float, /, *args: Any, **kwargs: Any
) -> Any:
    returned = _ensure_awaitable(hook(*args, **kwargs))
    return await asyncio.wait_for(returned, timeout=timeout_seconds)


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


async def _reconcile_denial(
    registration: _RegisteredHooks, *, interaction_id: str, **kwargs: Any
) -> None:
    """Try settlement only, even when the original hook is still unwinding."""
    hook = registration.reconcile_denial
    if hook is not None:
        try:
            task = asyncio.ensure_future(
                _ensure_awaitable(hook(interaction_id=interaction_id, **kwargs))
            )
            try:
                done, _ = await asyncio.wait(
                    {task}, timeout=registration.timeout_seconds
                )
                if task in done and not task.cancelled():
                    task.result()
                    return
            finally:
                if not task.done():
                    _cancel_and_drain_hook(task)
        except Exception:
            # Preserve the original refusal and avoid logging host error details.
            pass
    logger.warning(
        "MCP denial persistence unconfirmed for interaction_id=%r. "
        "Reconcile the host marker without dispatching.",
        interaction_id,
    )


async def _call_resume_hook(
    hook: Callable[..., Any],
    timeout_seconds: float,
    executor: MCPApprovalReplayExecutor,
    /,
    *,
    dispatch_observe_seconds: float,
    **kwargs: Any,
) -> Any:
    """Bound preparation, authorization and denial persistence independently.

    A governed executor can refuse after marker acknowledgement. Before the
    permission check finishes, or on a known denial, there is no connector
    call to shield. The host may need settlement-only reconciliation.

    Cancellation semantics, post-dispatch
    -------------------------------------
    After authorization and acknowledgement (automatic immediately before
    connector dispatch for legacy hooks), this function ensures the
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
    # A durable marker can precede authorization. For a governed replay, wait
    # for executor entry instead. Only the host preparation uses this first
    # deadline; the worker check has its own bound and cannot dispatch.
    authorization = executor._authorization
    dispatch_wait = asyncio.create_task(
        authorization.started.wait()
        if authorization is not None
        else executor.wait_for_dispatch_acknowledgement()
    )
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
        if authorization is not None:
            if not authorization.started.is_set():
                raise TimeoutError(
                    "MCP approval resume hook timed out before authorization"
                )
            await authorization.finished.wait()
            if executor.pre_dispatch_denial is not None:
                # Give the host time to record a known refusal. A failed
                # settlement wrapper cannot turn it into an uncertain write.
                done, _ = await asyncio.wait({hook_task}, timeout=timeout_seconds)
                if hook_task in done:
                    return hook_task.result()
                raise TimeoutError("MCP denial persistence timed out")
        if executor.dispatch_acknowledged:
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
            if executor.pre_dispatch_denial is not None or (
                authorization is not None
                and not authorization.finished.is_set()
                and executor.dispatch_acknowledged
            ):
                # No connector call to shield. Revoke the capability before
                # cancelling: a hook may continue work in its cleanup block.
                executor._deactivate()
                _cancel_and_drain_hook(hook_task)
            elif not executor.dispatch_acknowledged:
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

    _cancel_and_drain_hook(hook_task)


def _cancel_and_drain_hook(hook_task: "asyncio.Future[Any]") -> None:
    """Stop a host hook without blocking the caller on its cancellation cleanup."""

    def _retrieve(task: "asyncio.Future[Any]") -> None:
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.warning(
                "MCP approval resume hook failed after the gate stopped "
                "observing it: %s",
                type(error).__name__,
            )

    hook_task.add_done_callback(_retrieve)
    hook_task.cancel()
    cleanup = asyncio.ensure_future(
        _drain(asyncio.shield(hook_task), timeout=_DISPATCH_CLEANUP_SECONDS)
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
    except (Exception, asyncio.CancelledError) as exc:
        logger.debug("drained MCP approval resume hook task: %s", type(exc).__name__)


class MCPApprovalGateTool(AbstractBaseTool):
    """Gate an MCP tool before either direct or sandboxed dispatch."""

    def __init__(
        self,
        target: AbstractBaseTool,
        *,
        connector_ref: ConnectorRef | None,
        account_identity: str | None = None,
        catalog_app_id: str | None = None,
    ) -> None:
        self._catalog_app_id = catalog_app_id
        self._target = target
        self._connector_ref = connector_ref
        self._account_identity = account_identity

    @property
    def target(self) -> AbstractBaseTool:
        return self._target

    @property
    def connector_ref(self) -> ConnectorRef | None:
        """The connector this gate dispatches to, when the loader knows it."""
        return self._connector_ref

    @property
    def catalog_app_id(self) -> str | None:
        """Trusted actor catalog app id bound to this call, when known."""
        return self._catalog_app_id

    @property
    def adapter_operation_id(self) -> str | None:
        return normalize_adapter_operation_id(
            read_adapter_identity_attribute(self._target, "adapter_operation_id")
        )

    @property
    def adapter_connection_fingerprint(self) -> str | None:
        return normalize_adapter_connection_fingerprint(
            read_adapter_identity_attribute(
                self._target, "adapter_connection_fingerprint"
            )
        )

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

    def _policy_denial(self, policy: DispatchPolicy) -> dict[str, Any] | None:
        try:
            reason = policy(
                self._connector_ref,
                self._catalog_app_id,
                _target_write_hint(self._target),
            )
        except Exception as exc:
            logger.warning(
                "Connector dispatch policy unavailable: %s", type(exc).__name__
            )
            return _policy_failure()
        if reason is None:
            return None
        return (
            _policy_failure(reason)
            if isinstance(reason, str) and reason
            else _policy_failure()
        )

    def _action_check(
        self, context: ToolCallExecutionContext | None
    ) -> Callable[[], dict[str, Any] | None] | None:
        if context is None:
            return None
        registration = _registration_for(context.task_source)
        if (
            registration is None
            or registration.action_policy is None
            or not _registration_is_active(registration)
        ):
            return None
        policy = registration.action_policy

        def check() -> dict[str, Any] | None:
            try:
                reason = policy(
                    context,
                    self._connector_ref,
                    self._catalog_app_id,
                    self.adapter_operation_id,
                    _target_write_hint(self._target),
                )
            except Exception as exc:
                logger.warning("MCP action policy unavailable: %s", type(exc).__name__)
                return _policy_failure()
            if reason is None:
                return None
            return (
                _policy_failure(reason)
                if isinstance(reason, str) and reason
                else _policy_failure()
            )

        return check

    async def _check_policy(self) -> dict[str, Any] | None:
        policy = mcp_dispatch_policy.get()
        return (
            None
            if policy is None
            else await _bounded_policy_check(
                lambda: self._policy_denial(policy), _POLICY_TIMEOUT_SECONDS
            )
        )

    async def _recheck_before_dispatch(
        self, check: Callable[[], dict[str, Any] | None] | None
    ) -> dict[str, Any] | None:
        """A host decision or verifier may have awaited a permission change."""
        denial = await self._check_policy()
        if denial is not None or check is None:
            return denial
        return await _bounded_policy_check(check, _POLICY_TIMEOUT_SECONDS)

    def run_json_sync(self, args: Mapping[str, Any]) -> Any:
        policy = mcp_dispatch_policy.get()
        if policy is not None and (denial := self._policy_denial(policy)) is not None:
            return denial
        context = current_tool_call_execution_context()
        check = self._action_check(context)
        if check is not None and (denial := check()) is not None:
            return denial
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
        if registration is None:
            return None
        if not _registration_is_active(registration):
            return None
        if registration.applies_to is None:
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
        if (denial := await self._check_policy()) is not None:
            return denial
        context = current_tool_call_execution_context()
        check = self._action_check(context)
        if (
            check is not None
            and (denial := await _bounded_policy_check(check, _POLICY_TIMEOUT_SECONDS))
            is not None
        ):
            return denial
        registration = self._gating_registration(context)
        if registration is None:
            # Unregistered or absent source: transparent pass-through.
            return await self._target.run_json_async(args)
        # From here the call's own source is registered, so every remaining
        # exit fails closed.
        if context is None or not context.is_complete():
            return dict(_GATE_FAILURE)
        trusted = registration.trusted_catalog_read
        if self._connector_ref is None and trusted is not None and check is not None:
            from .mcp_adapter import MCPWriteHint

            try:
                app, operation = self._catalog_app_id, self.adapter_operation_id
            except Exception as exc:
                logger.warning(
                    "MCP catalog identity unavailable: %s", type(exc).__name__
                )
                return dict(_GATE_FAILURE)

            if (
                app
                and app.strip()
                and operation
                and _target_write_hint(self._target) is MCPWriteHint.READ_ONLY
            ):

                def verify_read() -> dict[str, Any] | None:
                    try:
                        verified = trusted(app, operation)
                    except Exception as exc:
                        logger.warning(
                            "MCP catalog verifier unavailable: %s", type(exc).__name__
                        )
                        return _policy_failure()
                    if verified is True:
                        return None
                    return _policy_failure("This connector action is not permitted.")

                refusal = await _bounded_policy_check(
                    verify_read, _POLICY_TIMEOUT_SECONDS
                )
                if refusal is not None:
                    return refusal
                if (denial := await self._recheck_before_dispatch(check)) is not None:
                    return denial
                return await self._target.run_json_async(args)

        if context.pattern != "react":
            # Checked BEFORE the hook: a decision issued for an unsupported
            # pattern would leave the host holding a persisted, clickable
            # approval prompt that nothing can ever resume.
            return dict(_UNSUPPORTED_PATTERN)

        if self._connector_ref is None:
            return dict(_GATE_FAILURE)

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
            if (denial := await self._recheck_before_dispatch(check)) is not None:
                return denial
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
                registration.handle.task_source,
                decision.interaction_id or "",
                requires_policy=mcp_dispatch_policy.get() is not None,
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
        requires_policy = interaction_id.startswith(
            f"{_GATED_INTERACTION_PREFIX}:{_POLICY_TAG}"
        )
        refuse = (
            ToolInteractionSettlement.rejected
            if requires_policy
            else ToolInteractionSettlement.failed
        )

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
                # that authorized it, so refuse. Governed calls must
                # also prevent an ungoverned retry on this worker.
                logger.warning(
                    "Refusing to resume a gated MCP interaction without its "
                    "gating source. tool=%s gated_source=%r resume_source=%r "
                    "interaction_id=%r",
                    self.name,
                    gated[0],
                    context.task_source if context else None,
                    interaction_id,
                )
                return refuse(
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
            return refuse(result=dict(_GATE_FAILURE))

        identity_unavailable = False
        replay_operation_id: str | None = None
        replay_connection_fingerprint: str | None = None
        try:
            replay_operation_id = self.adapter_operation_id
            replay_connection_fingerprint = self.adapter_connection_fingerprint
        except Exception:
            identity_unavailable = True
            replay_operation_id = None
            replay_connection_fingerprint = None
            logger.warning(
                "MCP approval resume could not read adapter identity; consulting "
                "host resume in reconcile-only mode for tool=%s task_id=%s "
                "tool_call_id=%s interaction_id=%s",
                self.name,
                context.task_id,
                context.tool_call_id,
                interaction_id,
                exc_info=True,
            )

        connector_ref = self._connector_ref

        def check_policy() -> dict[str, Any] | None:
            # Never substitute the approver's ambient authority for the
            # original requester's policy on a rebuilt worker.
            resolver = registration.resolve_replay_policy
            policy = resolver(host_interaction_id, context) if resolver else None
            if policy is None:
                return _policy_failure()
            return self._policy_denial(policy)

        # Legacy approvals predate requester policy. Never apply the
        # approver's ambient binding to the original user's call.
        authorization = (
            _ReplayAuthorization(check_policy, registration.timeout_seconds)
            if requires_policy
            else None
        )

        async def execute(arguments: Mapping[str, Any]) -> Any:
            canonical = GatedCall.from_arguments(
                connector_ref=connector_ref,
                tool_name=self.name,
                arguments=arguments,
                execution_context=context,
            )
            replay = MCPApprovalReplayContext(
                interaction_id=host_interaction_id,
                arguments_sha256=canonical.arguments_sha256,
                execution_context=context,
                adapter_operation_id=replay_operation_id,
                adapter_connection_fingerprint=replay_connection_fingerprint,
            )
            token = _CURRENT_REPLAY_CONTEXT.set(replay)
            try:
                # Freeze the approved payload above before yielding to the
                # worker. The host may still hold mutable nested arguments.
                if authorization is not None:
                    denial = await authorization.evaluate()
                    if denial is not None:
                        return denial
                # Legacy hooks enter the same conservative boundary immediately
                # before connector dispatch. Durable hooks acknowledge earlier,
                # immediately after their marker commits, closing the otherwise
                # unobservable marker-to-executor window.
                executor.acknowledge_dispatch()
                return await self._target.run_json_async(canonical.arguments)
            finally:
                _CURRENT_REPLAY_CONTEXT.reset(token)

        executor = MCPApprovalReplayExecutor(
            execute=execute,
            loop=asyncio.get_running_loop(),
            authorization=authorization,
            adapter_operation_id=replay_operation_id,
            adapter_connection_fingerprint=replay_connection_fingerprint,
            dispatch_allowed=not identity_unavailable,
        )

        denial_persisted = False
        try:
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
            )
            if executor.pre_dispatch_denial is not None:
                denial_persisted = result is executor.pre_dispatch_denial
                return executor.pre_dispatch_denial
            if not isinstance(result, ToolInteractionSettlement):
                raise TypeError(
                    "MCP approval resume hook must return ToolInteractionSettlement"
                )
            return result
        except Exception:
            if executor.pre_dispatch_denial is not None:
                return executor.pre_dispatch_denial
            logger.warning(
                "MCP approval resume failed closed for tool=%s task_id=%s "
                "tool_call_id=%s interaction_id=%s",
                self.name,
                context.task_id,
                context.tool_call_id,
                interaction_id,
                exc_info=True,
            )
            if executor.dispatch_acknowledged or identity_unavailable:
                return ToolInteractionSettlement.dispatch_unknown(
                    error=(
                        "The connector call may have reached the external system. "
                        "Automatic retry is disabled."
                    )
                )
            return refuse(result=dict(_GATE_FAILURE))
        finally:
            executor._deactivate()
            if executor.pre_dispatch_denial is not None and not denial_persisted:
                await _reconcile_denial(
                    registration,
                    interaction_id=host_interaction_id,
                    execution_context=context,
                    connector_ref=connector_ref,
                    tool_name=self.name,
                    denial=executor.pre_dispatch_denial,
                )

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
    catalog_app_id: str | None = None,
) -> list[AbstractBaseTool]:
    """Wrap tools where direct and sandboxed MCP transports converge."""

    ref = connector_ref or _connector_ref(connection or {})
    return [
        MCPApprovalGateTool(
            tool,
            connector_ref=ref,
            account_identity=account_identity,
            catalog_app_id=catalog_app_id,
        )
        for tool in tools
    ]
