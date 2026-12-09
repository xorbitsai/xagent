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

import threading
from dataclasses import dataclass
from typing import Callable

from .mcp_runtime import MCPActorAuthorizationPolicy

ACTOR_POLICY_UNAVAILABLE = "actor_policy_unavailable"
ACTOR_POLICY_REFUSED = "actor_policy_refused"
ACTOR_POLICY_MISMATCH = "actor_policy_mismatch"


class ActorResumeRefused(Exception):
    """The host declines to authorize this resume (terminal, not retryable)."""


@dataclass(frozen=True)
class ActorResumeRequest:
    """What the host needs to recompute the policy for one resume."""

    task_id: int
    owner_user_id: int
    run_id: str | None
    persisted_identity: str | None
    persisted_allow_builtin_stdio: bool
    purpose: str = "resume"


ActorResumeResolver = Callable[[ActorResumeRequest], MCPActorAuthorizationPolicy | None]

_lock = threading.Lock()
_resolver: ActorResumeResolver | None = None


def register_actor_resume_resolver(resolver: ActorResumeResolver) -> None:
    """Install the host resolver; a second registration is a wiring error."""

    global _resolver
    if not callable(resolver):
        raise TypeError("actor resume resolver must be callable")
    with _lock:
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
    persisted_allow_builtin_stdio: bool | None,
) -> bool:
    """Whether a resolved policy may stand in for the persisted one.

    Same credential owner, and stdio never widened beyond what CREATE accepted.
    """

    if type(policy) is not MCPActorAuthorizationPolicy:
        return False
    if not persisted_identity or policy.resource_owner_key != persisted_identity:
        return False
    if policy.allow_builtin_stdio and persisted_allow_builtin_stdio is not True:
        return False
    return True
