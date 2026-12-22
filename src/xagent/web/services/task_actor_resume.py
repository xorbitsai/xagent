"""Host-supplied authorization for resuming actor-marked tasks.

An actor-marked task stores only the *identity* its policy was created for.
That stored value is a comparison anchor, never an execution grant: the host
may have lost the requester, the workspace, the app authorization or the
stdio switch since CREATE. The engine therefore asks the host, at resume time,
to recompute the policy from its *current* state, and accepts the answer only
if it names the same identity and does not widen stdio.

``load_shared_actor_policy`` and the CREATE path are deliberately untouched.
"""

from __future__ import annotations

import inspect
import threading
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .channel_runtime import ChannelTaskMode
from .mcp_runtime import MCPActorAuthorizationPolicy

if TYPE_CHECKING:
    from ...core.agent.service import AgentService
    from .task_setup_snapshot import TaskSetupSnapshot

ACTOR_POLICY_UNAVAILABLE = "actor_policy_unavailable"
ACTOR_RESUME_SETUP_FAILED = "actor_resume_setup_failed"
ACTOR_POLICY_REFUSED = "actor_policy_refused"
ACTOR_POLICY_MISMATCH = "actor_policy_mismatch"


class ActorResumeRefused(Exception):
    """The host declines to authorize this resume (terminal, not retryable)."""


class ActorResumeUnavailable(Exception):
    """The host cannot answer right now (retryable, bounded by the defer budget).

    Raise it for a transient fault such as a dependency that is still coming
    up after recovery. Any other exception is a terminal rejection.
    """


@dataclass(frozen=True)
class ActorResumeRequest:
    """What the host needs to recompute the policy for one resume."""

    task_id: int
    owner_user_id: int
    run_id: str | None
    persisted_identity: str | None
    persisted_allow_builtin_stdio: bool


# Same shapes the host hands to a CREATE or ACTOR_INTERACTION turn: the
# preparer returns the (possibly narrowed) snapshot the agent is built from,
# the configurator extends the built service. Both run on the event loop.
TaskSetupPreparer = Callable[["TaskSetupSnapshot"], Awaitable["TaskSetupSnapshot"]]
AgentServiceConfigurator = Callable[
    ["AgentService", int, ChannelTaskMode], Awaitable[None]
]

ScopeFactory = Callable[[], AbstractAsyncContextManager[None]]
LeasedAttemptScopeFactory = Callable[
    [int, str, str],
    AbstractAsyncContextManager[Callable[[], bool] | None],
]


@dataclass(frozen=True)
class ActorResumeGrant:
    """What the host lets one actor resume run with.

    The agent a resume runs may be a fresh build or a cached instance that
    was already configured on CREATE or on an interaction turn, so the host
    supplies here what it applies on those turns (a pinned model, excluded
    tool categories, withheld connectors, skills, memory, sharing). Omitting
    a hook means the host has nothing to add for it.

    ``prepare_task_setup`` runs once per resume command, before the agent is
    built or reused. ``configure_agent`` runs in the scheduled run, after the
    execution identity is bound and once the run holds its lease, so it runs
    once per actual run on the agent that executes. It must be idempotent
    (the agent may already carry an earlier configuration, and a durable retry
    runs it again) and should extend the agent through its tool configuration
    or prompt contribution. Both hooks must be coroutine functions.

    build_scope: Async CM wrapping agent lookup only.
    leased_attempt_scope:
        Entered before tool refresh/identity binding/pending message; exits same
        task before lease cleanup (not during). Yields None or a sync predicate
        true iff user stop alone caused cancellation, not concurrent shutdown.
        Host must not suppress or translate cancellation and must undo own state
        on entry failure.
    """

    policy: MCPActorAuthorizationPolicy
    prepare_task_setup: TaskSetupPreparer | None = None
    configure_agent: AgentServiceConfigurator | None = None
    build_scope: ScopeFactory | None = None
    leased_attempt_scope: LeasedAttemptScopeFactory | None = None

    def __post_init__(self) -> None:
        for name in ("prepare_task_setup", "configure_agent"):
            hook = getattr(self, name)
            if hook is not None and not _is_async_callable(hook):
                raise TypeError(f"{name} must be an async callable")
        if self.build_scope is not None and (
            not callable(self.build_scope) or _is_async_callable(self.build_scope)
        ):
            raise TypeError(
                "build_scope must be a synchronous callable returning an async "
                "context manager"
            )
        if self.leased_attempt_scope is not None and (
            not callable(self.leased_attempt_scope)
            or _is_async_callable(self.leased_attempt_scope)
        ):
            raise TypeError(
                "leased_attempt_scope must be a synchronous callable returning "
                "an async context manager"
            )


def _is_async_callable(hook: object) -> bool:
    if inspect.iscoroutinefunction(hook):
        return True
    return callable(hook) and inspect.iscoroutinefunction(
        getattr(hook, "__call__", None)
    )


# The resolver is synchronous and is called on a worker thread, so it must be
# thread-safe. ``async def`` resolvers are rejected at registration. The
# preparer and configurator it returns are awaited on the event loop.
ActorResumeResolver = Callable[[ActorResumeRequest], ActorResumeGrant | None]

_lock = threading.Lock()
_resolver: ActorResumeResolver | None = None


def register_actor_resume_resolver(resolver: ActorResumeResolver) -> None:
    """Install the host resolver.

    Registering the same callable again is a no-op so startup wiring can run
    in every process role; a different callable is a wiring error.
    """

    global _resolver
    if inspect.iscoroutinefunction(resolver):
        raise TypeError("actor resume resolver must be synchronous")
    with _lock:
        if _resolver == resolver:
            return
        if _resolver is not None:
            raise RuntimeError("An actor resume resolver is already registered")
        _resolver = resolver


def get_actor_resume_resolver() -> ActorResumeResolver | None:
    return _resolver


def clear_actor_resume_resolver() -> None:
    """Test and shutdown hook."""

    global _resolver
    with _lock:
        _resolver = None


def policy_within_persisted_authority(
    policy: object,
    *,
    persisted_identity: str | None,
    persisted_allow_builtin_stdio: bool,
) -> bool:
    """Whether a resolved policy may stand in for the persisted one.

    Same credential owner, and stdio never widened beyond what CREATE accepted.
    """

    if type(policy) is not MCPActorAuthorizationPolicy:
        return False
    if not persisted_identity or policy.resource_owner_key != persisted_identity:
        return False
    if policy.allow_builtin_stdio and not persisted_allow_builtin_stdio:
        return False
    return True
