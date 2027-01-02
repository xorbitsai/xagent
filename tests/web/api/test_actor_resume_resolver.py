"""Resuming an actor-marked task goes through the host resume resolver.

These tests drive the real ``resume_task`` handler and the real
``AgentServiceManager.get_agent_for_task`` against an actor-marked, PAUSED
task. Only the external boundaries are replaced: the setup-snapshot loader,
tool construction, the sandbox runtime and the scheduled resumed turn.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import ExitStack, asynccontextmanager
from contextvars import ContextVar
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import exc as sa_exc

from xagent.core.model.chat.basic.base import BaseLLM
from xagent.web.api import websocket as websocket_api
from xagent.web.models.task import TaskStatus
from xagent.web.services import agent_service_manager as agent_runtime_service
from xagent.web.services import task_command_execution as command_execution_service
from xagent.web.services import task_execution as task_execution_service
from xagent.web.services import task_setup_snapshot as snapshot_module
from xagent.web.services.agent_service_manager import AgentServiceManager
from xagent.web.services.channel_runtime import (
    ChannelTaskMode,
    prepare_channel_task_no_commit,
)
from xagent.web.services.mcp_runtime import (
    MCPActorAuthorizationPolicy,
    MCPActorExecutionIdentity,
    MCPBuiltinOAuthActorPolicyMismatchError,
    MCPBuiltinOAuthActorPolicyRequiredError,
)
from xagent.web.services.task_actor_resume import (
    ActorResumeGrant,
    ActorResumeRefused,
    ActorResumeRequest,
    ActorResumeUnavailable,
    clear_actor_resume_resolver,
    register_actor_resume_resolver,
)
from xagent.web.services.task_auto_recovery import auto_recovery_eligibility
from xagent.web.services.task_command_execution import ResumeCommandOutcome
from xagent.web.services.task_lease_service import TaskLease
from xagent.web.services.task_runtime import (
    MCP_RUNTIME_AUTHORIZATION_POLICY_IDENTITY_KEY,
    MCP_RUNTIME_AUTHORIZATION_POLICY_REQUIRED_KEY,
    MCP_RUNTIME_AUTHORIZATION_POLICY_STDIO_KEY,
)
from xagent.web.services.task_setup_snapshot import (
    RuntimeUserFields,
    TaskModelOverride,
    TaskSetupSnapshot,
    _TaskFields,
    apply_task_model_override,
)

TASK_ID = 777
OWNER_ID = 9
IDENTITY = "toby:ws:1"


@pytest.fixture(autouse=True)
def _no_resolver() -> Any:
    clear_actor_resume_resolver()
    yield
    clear_actor_resume_resolver()


def _snapshot(
    *,
    status: TaskStatus = TaskStatus.PAUSED,
    marked: bool = True,
    identity: str | None = IDENTITY,
    stdio: bool = False,
    agent_config: dict[str, Any] | None = None,
    task_llm: Any = None,
) -> TaskSetupSnapshot:
    config: dict[str, Any] = {}
    if marked:
        config[MCP_RUNTIME_AUTHORIZATION_POLICY_REQUIRED_KEY] = True
        if identity is not None:
            config[MCP_RUNTIME_AUTHORIZATION_POLICY_IDENTITY_KEY] = identity
        config[MCP_RUNTIME_AUTHORIZATION_POLICY_STDIO_KEY] = stdio
    return TaskSetupSnapshot(
        task=_TaskFields(
            id=TASK_ID,
            user_id=OWNER_ID,
            status=status,
            agent_id=None,
            agent_config=config,
            model_name=None,
            compact_model_name=None,
            execution_mode="flash",
            agent_type="standard",
            run_id="run-1",
            state_version=1,
            control_state="paused",
        ),
        runtime_user=RuntimeUserFields(id=OWNER_ID, is_admin=False),
        has_reconstructable_history=True,
        task_pattern="single_call",
        task_llm=task_llm,
        task_fast_llm=None,
        task_vision_llm=None,
        task_compact_llm=None,
        agent=None,
        agent_config=agent_config,
        excluded_agent_id=None,
    )


class _Harness:
    def __init__(
        self, snapshot: TaskSetupSnapshot, manager: AgentServiceManager | None = None
    ) -> None:
        self.snapshot = snapshot
        self.manager = manager or AgentServiceManager()
        self.scheduled = asyncio.Event()
        self.replies: list[dict[str, Any]] = []
        self.create_tools = AsyncMock(return_value=([], None))

    async def run(
        self,
        capture: dict[str, Any] | None = None,
        *,
        message_extras: dict[str, Any] | None = None,
    ) -> Any:
        manager = self.manager
        manager._default_llm = MagicMock()
        background_manager = MagicMock()
        background_manager.running_tasks = {}
        background_manager.resume_admission_state.return_value = None
        background_manager.try_reserve_resume.return_value = (
            task_execution_service.ResumeReservationOutcome.RESERVED
        )
        transition = AsyncMock(
            return_value=SimpleNamespace(
                run_id="run-1", status=TaskStatus.PAUSED, state_version=2
            )
        )

        async def _stub_execute(**kwargs: Any) -> None:
            if capture is not None:
                capture.update(kwargs)
            self.scheduled.set()

        async def _reply(payload: dict[str, Any]) -> None:
            self.replies.append(payload)

        with ExitStack() as stack:
            for target in (
                patch.object(
                    snapshot_module,
                    "load_task_setup_snapshot_sync",
                    return_value=self.snapshot,
                ),
                patch.object(
                    agent_runtime_service, "get_agent_manager", lambda: manager
                ),
                patch.object(
                    websocket_api.task_execution_controller,
                    "transition",
                    new=transition,
                ),
                patch.object(
                    task_execution_service,
                    "background_task_manager",
                    background_manager,
                ),
                patch.object(
                    command_execution_service,
                    "task_has_live_foreign_runner",
                    return_value=False,
                ),
                patch.object(
                    task_execution_service,
                    "execute_resume_background",
                    side_effect=_stub_execute,
                ),
                patch(
                    "xagent.web.services.agent_service_manager.create_task_tracer",
                    return_value=MagicMock(),
                ),
                patch(
                    "xagent.web.services.agent_service_manager.create_default_tools",
                    new=self.create_tools,
                ),
                patch(
                    "xagent.web.sandbox_manager.get_sandbox_manager",
                    return_value=None,
                ),
            ):
                stack.enter_context(target)
            result = await command_execution_service.resume_task(
                _reply,
                TASK_ID,
                {
                    "user": SimpleNamespace(id=OWNER_ID, is_admin=False),
                    **(message_extras or {}),
                },
            )
            if result.outcome is ResumeCommandOutcome.SCHEDULED:
                await asyncio.wait_for(self.scheduled.wait(), timeout=1)
        return result


def _policy(identity: str = IDENTITY, stdio: bool = False) -> Any:
    return MCPActorAuthorizationPolicy(
        resource_owner_key=identity, allow_builtin_stdio=stdio
    )


def _grant(policy: Any = None, **hooks: Any) -> ActorResumeGrant:
    return ActorResumeGrant(policy=policy or _policy(), **hooks)


@pytest.mark.asyncio
async def test_actor_resume_forwards_auto_resume_carrier() -> None:
    from xagent.web.services import task_auto_resume

    command_id = task_auto_resume.auto_resume_command_id(1, 1, "run-1")
    auto_resume = {
        "expected_run_id": "run-1",
        "expected_state_version": 1,
        "reason": "lease_expired",
        "attempt": 1,
    }
    register_actor_resume_resolver(lambda request: _grant())
    capture: dict[str, Any] = {}
    harness = _Harness(_snapshot())
    with patch.object(
        task_auto_resume,
        "check_auto_resume_claim_sync",
        return_value=SimpleNamespace(proceed=True),
    ) as check_claim:
        result = await harness.run(
            capture,
            message_extras={
                "auto_resume": auto_resume,
                "_durable_attempt_count": 1,
                "_durable_command_id": command_id,
            },
        )

    assert result.outcome == ResumeCommandOutcome.SCHEDULED
    check_claim.assert_called_once()
    check_args = check_claim.call_args.kwargs
    assert check_args["task_id"] == TASK_ID
    assert check_args["command_id"] == command_id
    assert check_args["auto_resume"] == auto_resume
    assert check_args["status"] == TaskStatus.PAUSED
    assert "control_state" in check_args
    assert check_args["run_id"] == "run-1"
    assert check_args["state_version"] == 1
    assert check_args["attempt_count"] == 1
    assert capture["auto_resume_command_id"] == command_id
    assert capture["auto_resume_payload"] == auto_resume
    assert capture["auto_resume_transition_version"] == 2


@pytest.mark.asyncio
async def test_resolver_policy_resumes_the_marked_task() -> None:
    seen: list[ActorResumeRequest] = []

    def resolver(request: ActorResumeRequest) -> Any:
        seen.append(request)
        return _grant()

    register_actor_resume_resolver(resolver)
    harness = _Harness(_snapshot())

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.SCHEDULED
    assert seen == [
        ActorResumeRequest(
            task_id=TASK_ID,
            owner_user_id=OWNER_ID,
            run_id="run-1",
            persisted_identity=IDENTITY,
            persisted_allow_builtin_stdio=False,
        )
    ]
    assert harness.manager._mcp_actor_policies[TASK_ID] == _policy()
    assert TASK_ID in harness.manager._agents


@pytest.mark.asyncio
async def test_policy_for_another_identity_is_rejected_without_building() -> None:
    register_actor_resume_resolver(lambda request: _grant(_policy("toby:ws:other")))
    harness = _Harness(_snapshot())

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.REJECTED
    assert result.reason_code == "actor_policy_mismatch"
    assert TASK_ID not in harness.manager._agents
    assert not harness.scheduled.is_set()


@pytest.mark.asyncio
async def test_stdio_upgrade_is_rejected_without_building() -> None:
    register_actor_resume_resolver(lambda request: _grant(_policy(stdio=True)))
    harness = _Harness(_snapshot(stdio=False))

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.REJECTED
    assert result.reason_code == "actor_policy_mismatch"
    assert TASK_ID not in harness.manager._agents


@pytest.mark.asyncio
async def test_stdio_downgrade_is_allowed() -> None:
    register_actor_resume_resolver(lambda request: _grant(_policy(stdio=False)))
    harness = _Harness(_snapshot(stdio=True))

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.SCHEDULED
    assert harness.manager._mcp_actor_policies[TASK_ID].allow_builtin_stdio is False


@pytest.mark.asyncio
async def test_no_resolver_rejects_immediately() -> None:
    harness = _Harness(_snapshot())

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.REJECTED
    assert result.reason_code == "actor_policy_unavailable"
    assert TASK_ID not in harness.manager._agents
    assert harness.replies and harness.replies[0]["type"] == "error"


@pytest.mark.asyncio
async def test_resolver_returning_none_rejects_immediately() -> None:
    register_actor_resume_resolver(lambda request: None)
    harness = _Harness(_snapshot())

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.REJECTED
    assert result.reason_code == "actor_policy_unavailable"


@pytest.mark.asyncio
async def test_resolver_error_rejects_immediately() -> None:
    def boom(request: ActorResumeRequest) -> Any:
        raise RuntimeError("workspace lookup failed")

    register_actor_resume_resolver(boom)
    harness = _Harness(_snapshot())

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.REJECTED
    assert result.reason_code == "actor_policy_unavailable"
    assert TASK_ID not in harness.manager._agents
    assert "workspace lookup failed" not in str(harness.replies)


@pytest.mark.asyncio
async def test_host_refusal_rejects_immediately() -> None:
    def refuse(request: ActorResumeRequest) -> Any:
        raise ActorResumeRefused("requester left the workspace")

    register_actor_resume_resolver(refuse)
    harness = _Harness(_snapshot())

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.REJECTED
    assert result.reason_code == "actor_policy_refused"
    assert "requester" not in str(harness.replies)


@pytest.mark.asyncio
async def test_missing_persisted_identity_is_rejected() -> None:
    calls: list[ActorResumeRequest] = []

    def resolver(request: ActorResumeRequest) -> Any:
        calls.append(request)
        return _grant()

    register_actor_resume_resolver(resolver)
    harness = _Harness(_snapshot(identity=None))

    result = await harness.run()

    assert calls == []
    assert result.outcome is ResumeCommandOutcome.REJECTED
    assert result.reason_code == "actor_policy_mismatch"


@pytest.mark.asyncio
async def test_unmarked_task_never_consults_the_resolver() -> None:
    def resolver(request: ActorResumeRequest) -> Any:
        raise AssertionError("resolver must not run for an unmarked task")

    register_actor_resume_resolver(resolver)
    harness = _Harness(_snapshot(marked=False))

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.SCHEDULED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status", [TaskStatus.RUNNING, TaskStatus.COMPLETED, TaskStatus.FAILED]
)
async def test_actor_resume_mode_only_rebuilds_resumable_states(
    status: TaskStatus,
) -> None:
    manager = AgentServiceManager()
    manager._default_llm = MagicMock()
    snapshot = _snapshot(status=status)
    with pytest.raises(MCPBuiltinOAuthActorPolicyRequiredError):
        await manager.get_agent_for_task(
            TASK_ID,
            None,
            user=snapshot.runtime_user,
            task_setup_snapshot=snapshot,
            task_owner_user_id=OWNER_ID,
            mcp_runtime_authorization_policy=_policy(),
            task_mode=ChannelTaskMode.ACTOR_RESUME,
        )


@pytest.mark.asyncio
async def test_default_mode_still_refuses_paused_actor_task_with_policy() -> None:
    manager = AgentServiceManager()
    snapshot = _snapshot()
    with pytest.raises(MCPBuiltinOAuthActorPolicyRequiredError):
        await manager.get_agent_for_task(
            TASK_ID,
            None,
            user=snapshot.runtime_user,
            task_setup_snapshot=snapshot,
            task_owner_user_id=OWNER_ID,
            mcp_runtime_authorization_policy=_policy(),
        )


@pytest.mark.asyncio
async def test_actor_resume_mode_checks_stdio_itself() -> None:
    manager = AgentServiceManager()
    snapshot = _snapshot(stdio=False)
    with pytest.raises(MCPBuiltinOAuthActorPolicyMismatchError):
        await manager.get_agent_for_task(
            TASK_ID,
            None,
            user=snapshot.runtime_user,
            task_setup_snapshot=snapshot,
            task_owner_user_id=OWNER_ID,
            mcp_runtime_authorization_policy=_policy(stdio=True),
            task_mode=ChannelTaskMode.ACTOR_RESUME,
        )


def test_channel_task_selection_refuses_actor_resume_mode() -> None:
    with pytest.raises(ValueError, match="not a channel task selection mode"):
        prepare_channel_task_no_commit(
            MagicMock(),
            channel_id=1,
            external_user_id="u",
            active_task_id=TASK_ID,
            text="hi",
            channel_name=None,
            expected_owner_user_id=OWNER_ID,
            task_mode=ChannelTaskMode.ACTOR_RESUME,
        )


def _marked_channel_task() -> Any:
    return SimpleNamespace(
        source="external",
        channel_id=5,
        is_visible=False,
        agent_config={
            MCP_RUNTIME_AUTHORIZATION_POLICY_REQUIRED_KEY: True,
            "release_handover_delivery": True,
        },
    )


def test_marked_task_is_ineligible_for_auto_resume_without_a_resolver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAGENT_SHARED_TASK_EXECUTION_ENABLED", "true")

    verdict = auto_recovery_eligibility(MagicMock(), _marked_channel_task())

    assert verdict.eligible is False
    assert verdict.detail == "ineligible:actor_policy"


def test_marked_task_stays_eligible_once_a_resolver_is_registered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAGENT_SHARED_TASK_EXECUTION_ENABLED", "true")
    register_actor_resume_resolver(lambda request: _grant())

    verdict = auto_recovery_eligibility(MagicMock(), _marked_channel_task())

    assert verdict.eligible is True


def test_second_resolver_registration_is_a_wiring_error() -> None:
    register_actor_resume_resolver(lambda request: None)
    with pytest.raises(RuntimeError, match="already registered"):
        register_actor_resume_resolver(lambda request: None)


@pytest.mark.asyncio
async def test_re_resume_leaves_the_binding_to_the_scheduled_run() -> None:
    answers = iter([_grant(_policy(stdio=True)), _grant(_policy(stdio=False))])
    register_actor_resume_resolver(lambda request: next(answers))
    first = _Harness(_snapshot(stdio=True))
    assert (await first.run()).outcome is ResumeCommandOutcome.SCHEDULED
    tool_config = MagicMock()
    first.manager._agents[TASK_ID].tool_config = tool_config

    second = _Harness(_snapshot(stdio=True), manager=first.manager)
    result = await second.run()

    # The binding and the cached agent are only touched once the resumed run
    # owns its lease, so a deferred or failed admission changes nothing.
    assert result.outcome is ResumeCommandOutcome.SCHEDULED
    assert first.manager._mcp_actor_policies[TASK_ID] == _policy(stdio=True)
    tool_config.set_mcp_runtime_authorization_policy.assert_not_called()


def test_rebind_replaces_the_policy_then_invalidates_the_cached_tools() -> None:
    manager = AgentServiceManager()
    manager._mcp_actor_policies[TASK_ID] = _policy(stdio=True)
    order: list[str] = []
    tool_config = MagicMock()
    tool_config.set_mcp_runtime_authorization_policy.side_effect = lambda policy: (
        order.append("swap")
    )
    agent = MagicMock()
    agent.tool_config = tool_config
    agent.invalidate_tools.side_effect = lambda: order.append("invalidate")
    manager._agents[TASK_ID] = agent

    manager.rebind_actor_policy(TASK_ID, _policy(stdio=False))

    assert manager._mcp_actor_policies[TASK_ID] == _policy(stdio=False)
    assert order == ["swap", "invalidate"]
    manager.rebind_actor_policy(TASK_ID, _policy(stdio=False))
    assert order == ["swap", "invalidate"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "status"),
    [
        (ChannelTaskMode.DEFAULT, TaskStatus.PENDING),
        (ChannelTaskMode.ACTOR_INTERACTION, TaskStatus.RUNNING),
    ],
)
async def test_other_modes_still_refuse_a_changed_binding(
    mode: ChannelTaskMode, status: TaskStatus
) -> None:
    manager = AgentServiceManager()
    manager._mcp_actor_policies[TASK_ID] = _policy(stdio=True)
    snapshot = _snapshot(status=status, stdio=True)
    with pytest.raises(MCPBuiltinOAuthActorPolicyMismatchError):
        await manager.get_agent_for_task(
            TASK_ID,
            None,
            user=snapshot.runtime_user,
            task_setup_snapshot=snapshot,
            task_owner_user_id=OWNER_ID,
            mcp_runtime_authorization_policy=_policy(stdio=False),
            task_mode=mode,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        sa_exc.OperationalError("SELECT 1", {}, Exception("connection refused")),
        sa_exc.TimeoutError("QueuePool limit reached"),
    ],
    ids=["database-unavailable", "pool-timeout"],
)
async def test_transient_resolver_fault_defers_instead_of_rejecting(
    error: Exception,
) -> None:
    def flaky(request: ActorResumeRequest) -> Any:
        raise error

    register_actor_resume_resolver(flaky)
    harness = _Harness(_snapshot())

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.DEFERRED
    assert harness.replies == []
    assert TASK_ID not in harness.manager._agents


@pytest.mark.asyncio
async def test_resolver_unavailable_signal_defers() -> None:
    def warming_up(request: ActorResumeRequest) -> Any:
        raise ActorResumeUnavailable("auth service is starting")

    register_actor_resume_resolver(warming_up)
    harness = _Harness(_snapshot())

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.DEFERRED
    assert harness.replies == []
    assert TASK_ID not in harness.manager._agents


@pytest.mark.asyncio
async def test_waiting_for_user_actor_task_is_not_resumed_by_command() -> None:
    calls: list[ActorResumeRequest] = []

    def resolver(request: ActorResumeRequest) -> Any:
        calls.append(request)
        return _grant()

    register_actor_resume_resolver(resolver)
    harness = _Harness(_snapshot(status=TaskStatus.WAITING_FOR_USER))

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.REJECTED
    assert calls == []
    assert TASK_ID not in harness.manager._agents
    assert harness.replies[0]["task"]["id"] == TASK_ID


@pytest.mark.asyncio
async def test_actor_resume_mode_refuses_waiting_for_user_directly() -> None:
    manager = AgentServiceManager()
    snapshot = _snapshot(status=TaskStatus.WAITING_FOR_USER)
    with pytest.raises(MCPBuiltinOAuthActorPolicyRequiredError):
        await manager.get_agent_for_task(
            TASK_ID,
            None,
            user=snapshot.runtime_user,
            task_setup_snapshot=snapshot,
            task_owner_user_id=OWNER_ID,
            mcp_runtime_authorization_policy=_policy(),
            task_mode=ChannelTaskMode.ACTOR_RESUME,
        )


@pytest.mark.asyncio
async def test_actor_resume_mode_requires_a_persisted_identity_directly() -> None:
    manager = AgentServiceManager()
    snapshot = _snapshot(identity=None)
    with pytest.raises(MCPBuiltinOAuthActorPolicyRequiredError):
        await manager.get_agent_for_task(
            TASK_ID,
            None,
            user=snapshot.runtime_user,
            task_setup_snapshot=snapshot,
            task_owner_user_id=OWNER_ID,
            mcp_runtime_authorization_policy=_policy(),
            task_mode=ChannelTaskMode.ACTOR_RESUME,
        )


@pytest.mark.asyncio
async def test_engine_policy_refusal_maps_to_a_terminal_rejection() -> None:
    register_actor_resume_resolver(lambda request: _grant())
    harness = _Harness(_snapshot())
    harness.manager.get_agent_for_task = AsyncMock(  # type: ignore[method-assign]
        side_effect=MCPBuiltinOAuthActorPolicyMismatchError("binding")
    )

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.REJECTED
    assert result.reason_code == "actor_policy_mismatch"


def test_async_resolver_is_refused_at_registration() -> None:
    async def resolver(request: ActorResumeRequest) -> Any:
        return None

    with pytest.raises(TypeError, match="synchronous"):
        register_actor_resume_resolver(resolver)  # type: ignore[arg-type]


def test_registering_the_same_resolver_again_is_idempotent() -> None:
    def resolver(request: ActorResumeRequest) -> Any:
        return None

    register_actor_resume_resolver(resolver)
    register_actor_resume_resolver(resolver)


@pytest.mark.asyncio
async def test_resume_hands_the_validated_policy_to_the_scheduled_run() -> None:
    register_actor_resume_resolver(lambda request: _grant())
    harness = _Harness(_snapshot())
    seen: dict[str, Any] = {}

    result = await harness.run(capture=seen)

    assert result.outcome is ResumeCommandOutcome.SCHEDULED
    assert seen["actor_resume_policy"] == _policy()


@pytest.mark.asyncio
async def test_resumed_run_binds_an_identity_from_its_own_lease_and_turn() -> None:
    manager = AgentServiceManager()
    policy = _policy()
    tool_config = MagicMock()
    tool_config.set_mcp_actor_execution_identity.return_value = True
    agent = MagicMock()
    agent.tool_config = tool_config
    lease = TaskLease(
        task_id=TASK_ID, runner_id="r", run_id="run-9", attempt_id="attempt-3"
    )

    with patch.object(agent_runtime_service, "get_agent_manager", lambda: manager):
        task_execution_service._bind_actor_resume_execution_identity(
            agent, task_id=TASK_ID, lease=lease, turn_id="turn-5", policy=policy
        )

    tool_config.set_mcp_actor_execution_identity.assert_called_once_with(
        MCPActorExecutionIdentity(
            task_id=TASK_ID,
            run_id="run-9",
            turn_id="turn-5",
            lease_attempt_id="attempt-3",
        )
    )
    agent.invalidate_tools.assert_called_once_with()
    assert manager._mcp_actor_policies[TASK_ID] == policy


@pytest.mark.asyncio
@pytest.mark.parametrize("turn_id", [None, ""])
async def test_resumed_run_without_an_exact_turn_cannot_bind(
    turn_id: str | None,
) -> None:
    manager = AgentServiceManager()
    agent = MagicMock()
    lease = TaskLease(
        task_id=TASK_ID, runner_id="r", run_id="run-9", attempt_id="attempt-3"
    )

    with patch.object(agent_runtime_service, "get_agent_manager", lambda: manager):
        with pytest.raises(
            task_execution_service.ActorResumeIdentityUnavailable,
            match="exact actor execution identity",
        ):
            task_execution_service._bind_actor_resume_execution_identity(
                agent,
                task_id=TASK_ID,
                lease=lease,
                turn_id=turn_id,
                policy=_policy(),
            )

    agent.tool_config.set_mcp_actor_execution_identity.assert_not_called()
    assert TASK_ID not in manager._mcp_actor_policies


def _seed_external_task(tmp_path: Any, *, with_user_turn: bool) -> None:
    from xagent.web.models.chat_message import TaskChatMessage
    from xagent.web.models.database import get_session_local, init_db
    from xagent.web.models.task import Task
    from xagent.web.models.user import User

    init_db(db_url=f"sqlite:///{tmp_path / 'actor_resume.db'}")
    with get_session_local()() as db:
        user = User(id=1, username="owner", password_hash="x")
        db.add(user)
        db.flush()
        db.add(
            Task(
                id=TASK_ID,
                user_id=1,
                title="t",
                source="external",
                status=TaskStatus.PAUSED,
                run_id="run-9",
            )
        )
        db.flush()
        if with_user_turn:
            db.add(
                TaskChatMessage(
                    task_id=TASK_ID,
                    user_id=1,
                    role="user",
                    content="hi",
                    message_type="message",
                    turn_id="turn-from-db",
                )
            )
        db.commit()


async def _run_unpreacquired_actor_resume(
    agent_service: Any,
    configurator: Any = None,
    attempt_scope: Any = None,
    late_result: bool = False,
    final_status: str = TaskStatus.COMPLETED.value,
    prior_status: TaskStatus = TaskStatus.PAUSED,
    lease_run_id: str | None = "run-9",
    lease_attempt_id: str | None = "attempt-3",
    use_real_acquire: bool = False,
    event_sink: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The real ``execute_resume_background`` on the path ``resume_task`` takes:
    no preacquired lease and no delivery turn, with the real turn lookup."""

    from tests.web.api.test_execution_scope_turn_wiring import (
        _build_db_mock,
        _Patches,
    )

    published: list[str] = []
    if event_sink is not None:
        event_sink.clear()

    async def _publish(event: dict[str, Any], task_id: int) -> None:
        published.append(str(event["type"]))
        if event_sink is not None:
            event_sink.append(dict(event))

    async def _heartbeat(lease: Any, stop_event: Any) -> None:
        return None

    db = _build_db_mock()
    lease = TaskLease(
        task_id=TASK_ID,
        runner_id="r",
        run_id=lease_run_id,
        attempt_id=lease_attempt_id,
    )

    def _acquire(*args: Any, **kwargs: Any) -> TaskLease:
        # What the real claim reports: the status read before it flipped to
        # RUNNING, and no turn for a task that is not a routine trigger.
        kwargs["prior_status_out"].append(prior_status)
        kwargs["history_turn_id_out"].append(None)
        return lease

    patches = [
        patch(
            "xagent.web.models.database.get_db",
            side_effect=lambda: iter([db]),
        ),
        patch(
            "xagent.web.services.task_execution.run_task_lease_heartbeat",
            side_effect=_heartbeat,
        ),
        patch(
            "xagent.web.services.task_execution.stop_task_lease_heartbeat",
            new=AsyncMock(),
        ),
        patch(
            "xagent.web.services.task_execution.publish_task_event",
            side_effect=_publish,
        ),
        patch(
            "xagent.web.services.task_events.publish_task_event",
            side_effect=_publish,
        ),
        patch(
            "xagent.web.services.task_execution._finalize_resumed_task",
            return_value={
                "task_title": "t",
                "task_description": "x",
                "task_execution_mode": "flash",
                "task_agent_id": None,
                "agent_name": None,
                "agent_logo_url": None,
                "final_status": final_status,
                "lease_released": True,
                "report": task_execution_service.SettlementReport(),
                "normalized_outputs": [],
                "output": "ok",
                "late_result": late_result,
            },
        ),
        patch(
            "xagent.web.services.task_event_display.publish_task_result",
            side_effect=_publish,
        ),
        patch(
            "xagent.web.api.websocket.manager",
            MagicMock(broadcast_to_task=AsyncMock()),
        ),
        patch(
            "xagent.web.services.task_execution.background_task_manager."
            "promote_resume_task"
        ),
    ]
    if not use_real_acquire:
        patches.insert(
            1,
            patch(
                "xagent.web.services.task_execution._acquire_resume_task_lease",
                side_effect=_acquire,
            ),
        )
    with _Patches(patches):
        try:
            await task_execution_service.execute_resume_background(
                task_id=TASK_ID,
                agent_service=agent_service,
                task_owner_user_id=1,
                actor_resume_policy=_policy(),
                actor_resume_configurator=configurator,
                actor_resume_attempt_scope=attempt_scope,
            )
        except Exception as exc:  # noqa: BLE001
            return {"error": exc, "published": published}
    return {"error": None, "published": published}


@pytest.mark.asyncio
async def test_unpreacquired_actor_resume_takes_its_turn_from_the_task_history(
    tmp_path: Any,
) -> None:
    _seed_external_task(tmp_path, with_user_turn=True)
    manager = AgentServiceManager()
    agent_service = MagicMock()
    agent_service.tool_config.set_mcp_actor_execution_identity.return_value = True
    agent_service.resume_execution_by_id = AsyncMock(
        return_value={"status": "completed", "success": True, "output": "ok"}
    )

    with patch.object(agent_runtime_service, "get_agent_manager", lambda: manager):
        outcome = await _run_unpreacquired_actor_resume(agent_service)

    assert outcome["error"] is None
    agent_service.tool_config.set_mcp_actor_execution_identity.assert_called_once_with(
        MCPActorExecutionIdentity(
            task_id=TASK_ID,
            run_id="run-9",
            turn_id="turn-from-db",
            lease_attempt_id="attempt-3",
        )
    )
    agent_service.resume_execution_by_id.assert_awaited_once()


@pytest.mark.asyncio
async def test_unpreacquired_actor_resume_without_a_turn_is_not_announced_or_run(
    tmp_path: Any, caplog: pytest.LogCaptureFixture
) -> None:
    _seed_external_task(tmp_path, with_user_turn=False)
    manager = AgentServiceManager()
    agent_service = MagicMock()
    agent_service.resume_execution_by_id = AsyncMock()

    with patch.object(agent_runtime_service, "get_agent_manager", lambda: manager):
        outcome = await _run_unpreacquired_actor_resume(agent_service)

    agent_service.resume_execution_by_id.assert_not_awaited()
    assert "task_resumed" not in outcome["published"]
    # Retryable, not terminal: the failure is handled by the arm that restores
    # the task to the status it had before this attempt.
    assert "restoring prior status paused" in caplog.text.lower()


# --- the host's task setup and agent configuration on resume ---------------


class _NamedLLM(BaseLLM):
    def __init__(self, name: str) -> None:
        self._name = name

    @property
    def abilities(self) -> list[str]:
        return ["chat", "tool_calling"]

    @property
    def model_name(self) -> str:
        return self._name

    @property
    def supports_thinking_mode(self) -> bool:
        return False

    async def chat(self, messages: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"{self._name} must not be called")


_MCP_AND_BASIC = {
    "instructions": "Be helpful.",
    "skills": [],
    "knowledge_bases": [],
    "tool_categories": ["basic", "mcp"],
}


def _pinned_setup(pinned: Any, *, exclude: frozenset[str] = frozenset({"mcp"})) -> Any:
    async def prepare(snapshot: TaskSetupSnapshot) -> TaskSetupSnapshot:
        return apply_task_model_override(
            snapshot,
            TaskModelOverride(
                llm=pinned, vision_llm=pinned, excluded_tool_categories=exclude
            ),
        )

    return prepare


def _tool_build_kwargs(harness: _Harness) -> dict[str, Any]:
    harness.create_tools.assert_awaited_once()
    return harness.create_tools.await_args.kwargs


@pytest.mark.asyncio
async def test_resume_without_host_setup_builds_the_default_agent() -> None:
    default = _NamedLLM("default")
    register_actor_resume_resolver(lambda request: _grant())
    harness = _Harness(_snapshot(agent_config=_MCP_AND_BASIC, task_llm=default))

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.SCHEDULED
    assert harness.manager._agents[TASK_ID].llm is default
    assert _tool_build_kwargs(harness)["force_mcp_tools"] is True


@pytest.mark.asyncio
async def test_host_task_setup_pins_the_model_and_withholds_mcp_on_resume() -> None:
    pinned = _NamedLLM("pinned")
    register_actor_resume_resolver(
        lambda request: _grant(prepare_task_setup=_pinned_setup(pinned))
    )
    harness = _Harness(
        _snapshot(agent_config=_MCP_AND_BASIC, task_llm=_NamedLLM("default"))
    )

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.SCHEDULED
    assert harness.manager._agents[TASK_ID].llm is pinned
    kwargs = _tool_build_kwargs(harness)
    assert kwargs["force_mcp_tools"] is False
    assert kwargs["llm"] is pinned
    assert "mcp" not in kwargs["tool_selection_spec"].categories


@pytest.mark.asyncio
async def test_host_configurator_goes_to_the_scheduled_run() -> None:
    async def configure(agent: Any, task_id: int, mode: ChannelTaskMode) -> None:
        raise AssertionError("must not run before the scheduled run owns the lease")

    register_actor_resume_resolver(lambda request: _grant(configure_agent=configure))
    harness = _Harness(_snapshot())
    seen: dict[str, Any] = {}

    result = await harness.run(capture=seen)

    assert result.outcome is ResumeCommandOutcome.SCHEDULED
    assert seen["actor_resume_configurator"] is configure


@pytest.mark.asyncio
async def test_grant_without_a_configurator_schedules_none() -> None:
    register_actor_resume_resolver(lambda request: _grant())
    harness = _Harness(_snapshot())
    seen: dict[str, Any] = {}

    await harness.run(capture=seen)

    assert seen["actor_resume_configurator"] is None


@pytest.mark.asyncio
async def test_a_cached_default_agent_is_rebuilt_for_the_pinned_model() -> None:
    pinned = _NamedLLM("pinned")
    default = _NamedLLM("default")
    snapshot = _snapshot(agent_config=_MCP_AND_BASIC, task_llm=default)
    register_actor_resume_resolver(lambda request: _grant())
    first = _Harness(snapshot)
    await first.run()
    assert first.manager._agents[TASK_ID].llm is default

    clear_actor_resume_resolver()
    register_actor_resume_resolver(
        lambda request: _grant(prepare_task_setup=_pinned_setup(pinned))
    )
    second = _Harness(snapshot, manager=first.manager)
    second.scheduled = asyncio.Event()
    await second.run()

    assert second.manager._agents[TASK_ID].llm is pinned


@pytest.mark.asyncio
async def test_failing_task_setup_rejects_the_resume_without_building() -> None:
    async def prepare(snapshot: TaskSetupSnapshot) -> TaskSetupSnapshot:
        raise RuntimeError("boom")

    register_actor_resume_resolver(lambda request: _grant(prepare_task_setup=prepare))
    harness = _Harness(_snapshot())

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.REJECTED
    assert result.reason_code == "actor_resume_setup_failed"
    assert TASK_ID not in harness.manager._agents
    assert not harness.scheduled.is_set()


@pytest.mark.asyncio
async def test_unavailable_task_setup_defers_the_resume() -> None:
    async def prepare(snapshot: TaskSetupSnapshot) -> TaskSetupSnapshot:
        raise ActorResumeUnavailable("warming up")

    register_actor_resume_resolver(lambda request: _grant(prepare_task_setup=prepare))
    harness = _Harness(_snapshot())

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.DEFERRED
    assert TASK_ID not in harness.manager._agents


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,cancels,expect_explicit",
    [
        ("stop", 1, True),
        ("shutdown", 1, False),
        ("double", 2, False),
    ],
)
async def test_unpreacquired_actor_resume_cancel(
    tmp_path: Any, mode: str, cancels: int, expect_explicit: bool
) -> None:
    _seed_external_task(tmp_path, with_user_turn=True)
    agent = MagicMock()
    agent.tool_config.set_mcp_actor_execution_identity.return_value = True
    agent.resume_execution_by_id = AsyncMock()
    owner_holder: dict[str, asyncio.Task[Any]] = {}
    gate = asyncio.Event()
    exits: list[bool] = []
    predicate_calls: list[bool] = []

    async def _resume_side_effect(*args: Any, **kwargs: Any) -> Any:
        owner = owner_holder["owner"]
        for _ in range(cancels):
            owner.cancel()
        await asyncio.wait_for(gate.wait(), timeout=1.0)
        return {"status": "ok"}

    agent.resume_execution_by_id = AsyncMock(side_effect=_resume_side_effect)

    @asynccontextmanager
    async def scope(
        task_id: int, run_id: str, attempt_id: str
    ) -> AsyncIterator[Callable[[], bool]]:
        owner = asyncio.current_task()
        assert owner is not None
        owner_holder["owner"] = owner

        def should_cancel() -> bool:
            result = mode in {"stop", "double"} and owner.cancelling() == 1
            predicate_calls.append(result)
            return result

        try:
            yield should_cancel
        except asyncio.CancelledError:
            exits.append(asyncio.current_task() is owner)
            if mode == "shutdown":
                raise RuntimeError("exit failed")
            raise
        finally:
            gate.set()

    with (
        patch.object(
            agent_runtime_service,
            "get_agent_manager",
            return_value=AgentServiceManager(),
        ),
        patch.object(
            task_execution_service,
            "_resume_cancel_settlement_error",
            return_value="cancelled",
        ) as m_err,
        patch.object(
            task_execution_service, "_settle_resumed_task_lease", return_value=False
        ) as m_lease,
        patch.object(
            task_execution_service.background_task_manager,
            "cancel_was_requested",
            return_value=False,
        ) as m_cwr,
    ):
        task = asyncio.create_task(
            _run_unpreacquired_actor_resume(agent, attempt_scope=scope)
        )
        with pytest.raises(asyncio.CancelledError):
            await task

    m_lease.assert_called_once()
    assert m_err.call_args.kwargs.get("explicit_cancel") is expect_explicit
    assert exits == [True]
    assert predicate_calls == [expect_explicit]
    assert m_cwr.call_count == (0 if expect_explicit else 2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("predicate_result", "predicate_error", "expected_host_stopped"),
    [
        (True, None, True),
        (False, None, False),
        (1, None, False),
        (None, RuntimeError("predicate failed"), False),
    ],
)
async def test_actor_resume_cancel_during_turn_lookup_uses_host_stop_scope(
    tmp_path: Any,
    predicate_result: Any,
    predicate_error: BaseException | None,
    expected_host_stopped: bool,
) -> None:
    _seed_external_task(tmp_path, with_user_turn=True)
    agent = MagicMock()
    agent.tool_config.set_mcp_actor_execution_identity.return_value = True
    events: list[str] = []
    scope_active = False
    predicate_calls = 0

    def _cancel_during_lookup(task_id: int) -> str | None:
        assert task_id == TASK_ID
        assert scope_active
        events.append("lookup")
        raise asyncio.CancelledError()

    @asynccontextmanager
    async def scope(
        task_id: int, run_id: str, attempt_id: str
    ) -> AsyncIterator[Callable[[], bool]]:
        nonlocal scope_active, predicate_calls
        assert (task_id, run_id, attempt_id) == (TASK_ID, "run-9", "attempt-3")
        scope_active = True
        events.append("enter")

        def _should_stop() -> bool:
            nonlocal predicate_calls
            predicate_calls += 1
            if predicate_error is not None:
                raise predicate_error
            return cast(bool, predicate_result)

        try:
            yield _should_stop
        finally:
            scope_active = False
            events.append("exit")

    def _settle(*args: Any, **kwargs: Any) -> bool:
        events.append("settle")
        return False

    with (
        patch.object(
            agent_runtime_service,
            "get_agent_manager",
            return_value=AgentServiceManager(),
        ),
        patch.object(
            task_execution_service,
            "_load_actor_resume_turn_id",
            side_effect=_cancel_during_lookup,
        ),
        patch.object(
            task_execution_service,
            "_resume_cancel_settlement_error",
            return_value="cancelled",
        ) as m_error,
        patch.object(
            task_execution_service,
            "_settle_resumed_task_lease",
            side_effect=_settle,
        ) as m_lease,
        patch.object(
            task_execution_service.background_task_manager,
            "cancel_was_requested",
            return_value=False,
        ) as m_cancel_requested,
    ):
        task = asyncio.create_task(
            _run_unpreacquired_actor_resume(agent, attempt_scope=scope)
        )
        with pytest.raises(asyncio.CancelledError):
            await task

    assert events == ["enter", "lookup", "exit", "settle"]
    assert predicate_calls == 1
    assert m_lease.call_args.kwargs.get("host_stopped", False) is expected_host_stopped
    assert m_error.call_args.kwargs["explicit_cancel"] is expected_host_stopped
    assert m_cancel_requested.call_count == (0 if expected_host_stopped else 2)


async def _async_factory(req: Any) -> Any: ...


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("phase", "exc_type", "transient", "lookup_count", "exit_count"),
    [
        ("factory", ActorResumeUnavailable, True, 0, 0),
        ("factory", sa_exc.TimeoutError, True, 0, 0),
        ("factory", TypeError, False, 0, 0),
        ("enter", ActorResumeUnavailable, True, 0, 0),
        ("enter", sa_exc.TimeoutError, True, 0, 0),
        ("enter", TypeError, False, 0, 0),
        ("exit", ActorResumeUnavailable, True, 1, 1),
        ("exit", sa_exc.TimeoutError, True, 1, 1),
        ("exit", TypeError, False, 1, 1),
        ("sync_exit_stack", None, False, 0, 0),
    ],
)
async def test_resume_task_actor_resume_setup_failures(
    phase: str,
    exc_type: type[BaseException] | None,
    transient: bool,
    lookup_count: int,
    exit_count: int,
) -> None:
    exit_mock: AsyncMock | None = None
    if phase == "sync_exit_stack":
        factory: Any = MagicMock(return_value=ExitStack())
    else:
        assert exc_type is not None
        error = exc_type("failure")
        if phase == "factory":
            factory = MagicMock(side_effect=error)
        else:
            cm = MagicMock()
            if phase == "enter":
                cm.__aenter__ = AsyncMock(side_effect=error)
                cm.__aexit__ = AsyncMock()
            else:
                cm.__aenter__ = AsyncMock(return_value=MagicMock())
                cm.__aexit__ = AsyncMock(side_effect=error)
            exit_mock = cm.__aexit__
            factory = MagicMock(return_value=cm)

    register_actor_resume_resolver(lambda _: _grant(build_scope=factory))
    harness = _Harness(_snapshot())
    with patch.object(
        harness.manager,
        "get_agent_for_task",
        new=AsyncMock(return_value=MagicMock()),
    ) as lookup:
        result = await harness.run()

    assert not harness.scheduled.is_set()
    assert lookup.await_count == lookup_count
    if exit_mock is not None:
        assert exit_mock.await_count == exit_count
    else:
        assert exit_count == 0

    if transient:
        assert result.outcome is ResumeCommandOutcome.DEFERRED
        assert harness.replies == []
    else:
        assert result.outcome is ResumeCommandOutcome.REJECTED
        assert result.reason_code == "actor_resume_setup_failed"
        assert harness.replies == [
            {
                "type": "error",
                "message": "This task cannot be resumed. Please send your message again.",
            }
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_behavior", ["suppress", "raise"])
@pytest.mark.parametrize("error_kind", ["policy", "runtime", "cancel"])
async def test_resume_task_lookup_exception_identity(
    error_kind: str,
    exit_behavior: str,
) -> None:
    observed_exits: list[tuple[Any, Any, Any]] = []

    class ContextManager:
        async def __aenter__(self) -> Any:
            return self

        async def __aexit__(
            self,
            exc_type: Any,
            exc: Any,
            tb: Any,
        ) -> bool:
            observed_exits.append((exc_type, exc, tb))
            if exit_behavior == "suppress":
                return True
            raise ActorResumeUnavailable("cleanup")

    factory = ContextManager

    register_actor_resume_resolver(lambda _: _grant(build_scope=factory))
    harness = _Harness(_snapshot())
    if error_kind == "policy":
        original: BaseException = MCPBuiltinOAuthActorPolicyMismatchError("binding")
    elif error_kind == "runtime":
        original = RuntimeError("lookup")
    else:
        original = asyncio.CancelledError()

    with patch.object(
        harness.manager,
        "get_agent_for_task",
        new=AsyncMock(side_effect=original),
    ) as lookup:
        if error_kind == "policy":
            result = await harness.run()
            assert result.outcome is ResumeCommandOutcome.REJECTED
            assert result.reason_code == "actor_policy_mismatch"
        else:
            with pytest.raises(type(original)) as exc_info:
                await harness.run()
            assert exc_info.type is type(original)
            assert exc_info.value is original

    assert not harness.scheduled.is_set()
    lookup.assert_awaited_once()
    assert len(observed_exits) == 1
    exc_type, exc, tb = observed_exits[0]
    assert exc_type is type(original)
    assert exc is original
    assert tb is not None


@pytest.mark.asyncio
async def test_scope_wraps_lookup() -> None:
    scope: ContextVar[bool] = ContextVar("scope", default=False)

    @asynccontextmanager
    async def build_scope() -> AsyncIterator[None]:
        token = scope.set(True)
        try:
            yield None
        finally:
            scope.reset(token)

    @asynccontextmanager
    async def factory(
        task_id: int, run_id: str, attempt_id: str
    ) -> AsyncIterator[None]:
        yield None

    register_actor_resume_resolver(
        lambda req: _grant(build_scope=build_scope, leased_attempt_scope=factory)
    )
    harness = _Harness(_snapshot())
    seen: dict[str, Any] = {}
    original = harness.manager.get_agent_for_task

    async def wrapper(*a: Any, **kw: Any) -> Any:
        seen["in_scope"] = scope.get()
        return await original(*a, **kw)

    with patch.object(
        harness.manager, "get_agent_for_task", new=AsyncMock(side_effect=wrapper)
    ):
        result = await harness.run(capture=seen)
    assert result.outcome is ResumeCommandOutcome.SCHEDULED
    assert seen["in_scope"] is True
    assert scope.get() is False
    assert seen["actor_resume_attempt_scope"] is factory


@pytest.mark.parametrize(
    "name, value",
    [
        ("build_scope", object()),
        ("leased_attempt_scope", object()),
        ("build_scope", _async_factory),
        ("leased_attempt_scope", _async_factory),
    ],
)
def test_rejects_invalid_factory(name: str, value: Any) -> None:
    with pytest.raises(TypeError, match=name):
        _grant(**{name: value})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["normal", "configure_raises", "factory_raises", "enter_raises"]
)
async def test_unpreacquired_actor_resume_scope(
    case: str, tmp_path: Any, caplog: pytest.LogCaptureFixture
) -> None:
    _seed_external_task(tmp_path, with_user_turn=True)
    manager = AgentServiceManager()
    a = MagicMock()
    scope: ContextVar[Any] = ContextVar("scope")
    expected = (TASK_ID, "run-9", "attempt-3")
    seen: list[Any] = []
    inv: list[Any] = []
    cfg: list[Any] = []
    res: list[Any] = []
    exits: list[BaseException | None] = []

    a.tool_config.set_mcp_actor_execution_identity.side_effect = (
        lambda *args, **kwargs: (seen.append(scope.get()), True)[1]
    )

    async def resume(*args: Any, **kwargs: Any) -> dict[str, Any]:
        res.append(scope.get())
        return {"status": "completed", "success": True, "output": "ok"}

    a.resume_execution_by_id = AsyncMock(side_effect=resume)

    @asynccontextmanager
    async def entered(key: tuple[int, str, str]) -> AsyncIterator[None]:
        if case == "enter_raises":
            raise RuntimeError("enter_raises")
        token = scope.set(key)
        exc: BaseException | None = None
        try:
            yield
        except BaseException as e:
            exc = e
            raise
        finally:
            exits.append(exc)
            scope.reset(token)

    def attempt_scope(task_id: int, run_id: str, attempt_id: str) -> Any:
        if case == "factory_raises":
            raise RuntimeError("factory_raises")
        return entered((task_id, run_id, attempt_id))

    a.invalidate_tools.side_effect = lambda: inv.append(scope.get())

    async def configure(agent: Any, task_id: int, mode: ChannelTaskMode) -> None:
        cfg.append(scope.get())
        if case == "configure_raises":
            raise RuntimeError("configure_raises")

    with patch.object(agent_runtime_service, "get_agent_manager", lambda: manager):
        r = await _run_unpreacquired_actor_resume(
            a, configurator=configure, attempt_scope=attempt_scope
        )
    assert scope.get(None) is None
    if case == "normal":
        assert r["error"] is None and exits == [None]
        assert seen == inv == cfg == res == [expected]
    else:
        assert "task_resumed" not in r["published"]
        assert "restoring prior status paused" in caplog.text.lower()
        assert res == []
        if case == "configure_raises":
            assert isinstance(exits[0], task_execution_service.ActorResumeSetupFailed)
        else:
            assert not seen and not inv and not cfg and exits == []


@pytest.mark.asyncio
async def test_leased_attempt_restores_checkpoint_before_first_model_call(
    tmp_path: Any,
) -> None:
    from tests.core.agent.test_runner import (
        FakePattern,
        FakeWorkspaceManager,
        RecordingLLM,
        TracerCheckpointStore,
    )
    from xagent.core.agent.agent import Agent
    from xagent.core.agent.context.execution import ExecutionContext
    from xagent.core.agent.runner import (
        AgentRunner,
        apply_restored_prompt_transform,
        restored_prompt_transform,
    )

    _seed_external_task(tmp_path, with_user_turn=True)

    execution_id = str(TASK_ID)
    context = ExecutionContext(
        execution_id=execution_id, system_prompt="keep old-host tail"
    )
    context.add_user_message("continue")
    tracer = TracerCheckpointStore()
    tracer.by_execution_id[execution_id] = {"context": context.to_dict()}
    llm = RecordingLLM()

    class ModelPattern(FakePattern):
        async def run(self, **kwargs: Any) -> dict[str, Any]:
            await kwargs["llm"].chat(messages=kwargs["context"].get_messages_for_llm())
            return await super().run(**kwargs)

    pattern = ModelPattern(
        {"success": True, "response": "ok", "status": "completed", "output": "ok"}
    )
    runner = AgentRunner(
        agent=Agent(name="a", patterns=[pattern], llm=llm),
        tracer=tracer,
        workspace_manager=FakeWorkspaceManager(tmp_path),
    )

    agent = MagicMock()
    agent.tool_config.set_mcp_actor_execution_identity.return_value = True

    async def resume_execution(execution_id_arg: Any, **kwargs: Any) -> Any:
        return await runner.resume(
            str(execution_id_arg),
            task="continue",
            metadata=kwargs.get("metadata", {}),
        )

    agent.resume_execution_by_id = AsyncMock(side_effect=resume_execution)

    @asynccontextmanager
    async def scope(*args: Any) -> AsyncIterator[None]:
        with restored_prompt_transform(
            lambda value: (
                None if value is None else value.replace("old-host", "new-host")
            )
        ):
            yield

    with patch.object(
        agent_runtime_service, "get_agent_manager", return_value=AgentServiceManager()
    ):
        result = await _run_unpreacquired_actor_resume(agent, attempt_scope=scope)

    assert result["error"] is None
    call = agent.resume_execution_by_id.await_args
    assert call is not None
    assert call.args == (execution_id,)
    assert isinstance(call.kwargs.get("metadata"), dict)
    assert apply_restored_prompt_transform("old-host") == "old-host"
    content = llm.chats[0]["messages"][0]["content"]
    assert "keep new-host tail" in content
    assert "old-host" not in content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prior_status", [TaskStatus.PAUSED, TaskStatus.WAITING_FOR_USER]
)
async def test_prompt_transform_failure_restores_prior_actor_status(
    tmp_path: Any, prior_status: TaskStatus, caplog: Any
) -> None:
    from tests.core.agent.test_runner import (
        FakePattern,
        FakeWorkspaceManager,
        RecordingLLM,
        TracerCheckpointStore,
    )
    from xagent.core.agent.agent import Agent
    from xagent.core.agent.context.execution import ExecutionContext
    from xagent.core.agent.runner import AgentRunner, restored_prompt_transform

    _seed_external_task(tmp_path, with_user_turn=True)
    execution_id = str(TASK_ID)
    context = ExecutionContext(execution_id=execution_id, system_prompt="host-safe")
    context.add_user_message("continue")
    tracer = TracerCheckpointStore()
    tracer.by_execution_id[execution_id] = {"context": context.to_dict()}
    llm = RecordingLLM()
    runner = AgentRunner(
        agent=Agent(name="a", patterns=[FakePattern({"success": True})], llm=llm),
        tracer=tracer,
        workspace_manager=FakeWorkspaceManager(tmp_path),
    )
    events: list[str] = []
    agent = MagicMock()
    agent.tool_config.set_mcp_actor_execution_identity.return_value = True

    async def resume_execution(execution_id_arg: Any, **kwargs: Any) -> Any:
        with restored_prompt_transform(
            lambda _prompt: (_ for _ in ()).throw(
                RuntimeError("sensitive host transform detail")
            )
        ):
            return await runner.resume(
                str(execution_id_arg),
                task="continue",
                metadata=kwargs.get("metadata", {}),
            )

    agent.resume_execution_by_id = AsyncMock(side_effect=resume_execution)

    @asynccontextmanager
    async def observed_scope(*args: Any) -> AsyncIterator[None]:
        try:
            yield
        finally:
            events.append("exit")

    with (
        patch.object(
            agent_runtime_service,
            "get_agent_manager",
            return_value=AgentServiceManager(),
        ),
        patch.object(
            task_execution_service,
            "_restore_resumed_task_lease_to_prior_status",
            side_effect=lambda *args, **kwargs: events.append("restore") or True,
        ) as restore,
        patch.object(task_execution_service, "_settle_resumed_task_lease") as settle,
    ):
        result = await _run_unpreacquired_actor_resume(
            agent, attempt_scope=observed_scope, prior_status=prior_status
        )

    assert result["error"] is None
    assert not llm.chats
    assert "task_failed" not in result["published"]
    assert restore.call_args is not None
    assert restore.call_args.kwargs["status"] is prior_status
    assert events == ["exit", "restore"]
    assert not settle.called
    assert "sensitive host transform detail" not in caplog.text
    assert "restored prompt transform failed" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("late_result", [False, True])
async def test_unpreacquired_actor_resume_scope_exit_failure(
    tmp_path: Any,
    late_result: bool,
) -> None:
    events: list[tuple[str, Any]] = []
    scope_owner_tasks: list[Any] = []

    @asynccontextmanager
    async def scope(*args: Any) -> AsyncIterator[None]:
        scope_owner_tasks.append(asyncio.current_task())
        try:
            yield None
        finally:
            events.append(("exit", asyncio.current_task()))
            raise RuntimeError("exit failed")

    def cleanup_task(*args: Any, **kwargs: Any) -> None:
        events.append(("cleanup", asyncio.current_task()))

    _seed_external_task(tmp_path, with_user_turn=True)
    agent = MagicMock()
    agent.tool_config.set_mcp_actor_execution_identity.return_value = True
    agent.resume_execution_by_id = AsyncMock(
        return_value={"status": "completed", "success": True, "output": "ok"}
    )

    with (
        patch.object(
            agent_runtime_service,
            "get_agent_manager",
            return_value=AgentServiceManager(),
        ),
        patch.object(
            task_execution_service.background_task_manager,
            "cleanup_task",
            side_effect=cleanup_task,
        ),
        patch.object(task_execution_service.logger, "exception") as log_exception,
    ):
        result = await _run_unpreacquired_actor_resume(
            agent,
            attempt_scope=scope,
            late_result=late_result,
        )

    assert [name for name, _ in events] == ["exit", "cleanup"]
    assert events[0][1] is scope_owner_tasks[0]

    if late_result:
        assert isinstance(result["error"], RuntimeError)
        assert str(result["error"]) == "exit failed"
        assert "task_completed" not in result["published"]
        assert not log_exception.called
    else:
        assert result["error"] is None
        assert "task_completed" in result["published"]
        assert log_exception.call_count == 1
        assert (
            log_exception.call_args.args[0]
            == "host __aexit__ failed after committed resume"
        )


@pytest.mark.asyncio
async def test_unpreacquired_resume_restores_lease_on_scope_teardown_failure(tmp_path):
    _seed_external_task(tmp_path, with_user_turn=True)
    agent = MagicMock()
    agent.tool_config.set_mcp_actor_execution_identity.return_value = True
    agent.resume_execution_by_id = AsyncMock()

    @asynccontextmanager
    async def scope(*args: Any) -> AsyncIterator[None]:
        try:
            yield
        finally:
            raise RuntimeError("exit failed")

    async def configure(agent: Any, task_id: int, mode: ChannelTaskMode) -> None:
        raise ValueError("setup failed")

    with (
        patch.object(
            agent_runtime_service,
            "get_agent_manager",
            return_value=AgentServiceManager(),
        ),
        patch.object(
            task_execution_service,
            "_restore_resumed_task_lease_to_prior_status",
            return_value=False,
        ) as restore,
    ):
        result = await _run_unpreacquired_actor_resume(
            agent, configurator=configure, attempt_scope=scope
        )
    restore.assert_called_once()
    agent.resume_execution_by_id.assert_not_awaited()
    assert (
        isinstance(result["error"], RuntimeError)
        and str(result["error"]) == "exit failed"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "final_status", [TaskStatus.PAUSED.value, TaskStatus.WAITING_FOR_USER.value]
)
async def test_committed_pause_scope_exit_failure_is_recorded_not_raised(
    tmp_path: Any, final_status: str
) -> None:
    _seed_external_task(tmp_path, with_user_turn=True)
    agent = MagicMock()
    agent.tool_config.set_mcp_actor_execution_identity.return_value = True
    agent.resume_execution_by_id = AsyncMock(return_value={"status": "paused"})

    @asynccontextmanager
    async def scope(*args: Any) -> AsyncIterator[None]:
        yield
        raise RuntimeError("exit failed")

    result = await _run_unpreacquired_actor_resume(
        agent, attempt_scope=scope, final_status=final_status
    )

    assert result["error"] is None


@pytest.mark.asyncio
async def test_pending_cancelled_base_exception_is_passed_to_scope_exit_and_preserved(
    tmp_path: Any,
) -> None:
    _seed_external_task(tmp_path, with_user_turn=True)
    agent = MagicMock()
    agent.tool_config.set_mcp_actor_execution_identity.return_value = True
    agent.resume_execution_by_id = AsyncMock(
        side_effect=asyncio.CancelledError("primary")
    )
    seen: list[tuple[Any, BaseException | None, Any]] = []

    @asynccontextmanager
    async def scope(*args: Any) -> AsyncIterator[None]:
        try:
            yield
        except BaseException as exc:
            seen.append((type(exc), exc, exc.__traceback__))
            raise RuntimeError("exit failed")

    with pytest.raises(asyncio.CancelledError, match="primary"):
        await _run_unpreacquired_actor_resume(agent, attempt_scope=scope)

    assert len(seen) == 1
    assert seen[0][0] is asyncio.CancelledError
    assert isinstance(seen[0][1], asyncio.CancelledError)


@pytest.mark.asyncio
async def test_non_cancelled_base_exception_is_passed_to_scope_exit_and_preserved(
    tmp_path: Any,
) -> None:
    class ScopeBaseFailure(BaseException):
        pass

    _seed_external_task(tmp_path, with_user_turn=True)
    agent = MagicMock()
    agent.tool_config.set_mcp_actor_execution_identity.return_value = True
    original = ScopeBaseFailure("primary")
    agent.resume_execution_by_id = AsyncMock(side_effect=original)
    seen: list[tuple[Any, BaseException | None, Any]] = []

    @asynccontextmanager
    async def scope(*args: Any) -> AsyncIterator[None]:
        try:
            yield
        except BaseException as exc:
            seen.append((type(exc), exc, exc.__traceback__))
            raise RuntimeError("exit failed")

    with pytest.raises(ScopeBaseFailure) as exc_info:
        await _run_unpreacquired_actor_resume(agent, attempt_scope=scope)

    assert exc_info.value is original
    assert seen == [(ScopeBaseFailure, original, seen[0][2])]
    assert seen[0][2] is not None


@pytest.mark.asyncio
async def test_settlement_error_is_passed_to_scope_exit_as_latest_exception(
    tmp_path: Any, caplog: pytest.LogCaptureFixture
) -> None:
    _seed_external_task(tmp_path, with_user_turn=True)
    agent = MagicMock()
    agent.tool_config.set_mcp_actor_execution_identity.return_value = True
    owner_holder: dict[str, asyncio.Task[Any]] = {}
    gate = asyncio.Event()

    async def _cancel(*args: Any, **kwargs: Any) -> Any:
        owner = owner_holder["owner"]
        owner.cancel()
        await asyncio.wait_for(gate.wait(), timeout=1.0)
        return {"status": "ok"}

    agent.resume_execution_by_id = AsyncMock(side_effect=_cancel)
    seen: list[BaseException] = []

    settlement_error = RuntimeError("settlement failed")

    @asynccontextmanager
    async def owned_scope(*args: Any) -> AsyncIterator[Callable[[], bool]]:
        owner_holder["owner"] = asyncio.current_task()
        assert owner_holder["owner"] is not None
        try:
            yield lambda: True
        except BaseException as exc:
            seen.append(exc)
            raise
        finally:
            gate.set()

    with (
        patch.object(
            agent_runtime_service,
            "get_agent_manager",
            return_value=AgentServiceManager(),
        ),
        patch.object(
            task_execution_service,
            "_resume_cancel_settlement_error",
            side_effect=settlement_error,
        ),
    ):
        task = asyncio.create_task(
            _run_unpreacquired_actor_resume(agent, attempt_scope=owned_scope)
        )
        result = await task

    assert isinstance(result["error"], RuntimeError)
    assert str(result["error"]) == "settlement failed"
    assert seen == [settlement_error]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("lease_run_id", "lease_attempt_id", "scope_value", "message"),
    [
        (None, "attempt-3", None, "missing run_id or attempt_id"),
        ("run-9", None, None, "missing run_id or attempt_id"),
        ("run-9", "attempt-3", object(), "must yield Callable"),
    ],
)
async def test_actor_resume_rejects_invalid_lease_scope_inputs(
    tmp_path: Any,
    caplog: pytest.LogCaptureFixture,
    lease_run_id: str | None,
    lease_attempt_id: str | None,
    scope_value: Any,
    message: str,
) -> None:
    _seed_external_task(tmp_path, with_user_turn=True)
    agent = MagicMock()
    agent.tool_config.set_mcp_actor_execution_identity.return_value = True
    agent.resume_execution_by_id = AsyncMock()
    entered = 0
    exited = 0

    @asynccontextmanager
    async def scope(*args: Any) -> AsyncIterator[Any]:
        nonlocal entered, exited
        entered += 1
        try:
            yield scope_value
        finally:
            exited += 1

    result = await _run_unpreacquired_actor_resume(
        agent,
        attempt_scope=scope,
        lease_run_id=lease_run_id,
        lease_attempt_id=lease_attempt_id,
    )

    assert result["error"] is None
    agent.resume_execution_by_id.assert_not_awaited()
    assert message.lower() in caplog.text.lower()
    if lease_run_id is None or lease_attempt_id is None:
        assert entered == exited == 0
    else:
        assert entered == exited == 1


@pytest.mark.asyncio
async def test_configurator_runs_after_the_identity_bind_on_the_running_agent(
    tmp_path: Any,
) -> None:
    _seed_external_task(tmp_path, with_user_turn=True)
    manager = AgentServiceManager()
    agent_service = MagicMock()
    order: list[str] = []
    agent_service.tool_config.set_mcp_actor_execution_identity.side_effect = (
        lambda identity: order.append("identity") or True
    )
    agent_service.resume_execution_by_id = AsyncMock(
        return_value={"status": "completed", "success": True, "output": "ok"}
    )
    calls: list[tuple[Any, int, ChannelTaskMode]] = []

    async def configure(agent: Any, task_id: int, mode: ChannelTaskMode) -> None:
        order.append("configure")
        calls.append((agent, task_id, mode))

    with patch.object(agent_runtime_service, "get_agent_manager", lambda: manager):
        outcome = await _run_unpreacquired_actor_resume(agent_service, configure)

    assert outcome["error"] is None
    assert order == ["identity", "configure"]
    assert calls == [(agent_service, TASK_ID, ChannelTaskMode.ACTOR_RESUME)]
    agent_service.resume_execution_by_id.assert_awaited_once()


@pytest.mark.asyncio
async def test_failing_configurator_is_not_announced_or_run(
    tmp_path: Any, caplog: pytest.LogCaptureFixture
) -> None:
    _seed_external_task(tmp_path, with_user_turn=True)
    manager = AgentServiceManager()
    agent_service = MagicMock()
    agent_service.tool_config.set_mcp_actor_execution_identity.return_value = True
    agent_service.resume_execution_by_id = AsyncMock()

    async def configure(agent: Any, task_id: int, mode: ChannelTaskMode) -> None:
        raise RuntimeError("boom")

    with patch.object(agent_runtime_service, "get_agent_manager", lambda: manager):
        outcome = await _run_unpreacquired_actor_resume(agent_service, configure)

    agent_service.resume_execution_by_id.assert_not_awaited()
    assert "task_resumed" not in outcome["published"]
    # Restored to the resting status it had, not failed.
    assert "restoring prior status paused" in caplog.text.lower()


@pytest.mark.parametrize(
    "case",
    [
        "operational",
        "checkpoint_db",
        "runtime",
        "timeout",
        "unknown",
        "stale_command",
        "manual_intervention",
        "manual_processing",
        "manual_noop",
        "manual_failed_noop",
        "manual_completed_other",
        "noop_then_cancel",
        "mismatch",
        "own_retry",
        "refence_failed",
        "switch_disabled",
        "exhausted",
    ],
)
@pytest.mark.asyncio
async def test_transient_actor_resume_setup_failure_refences_valid_claim(
    tmp_path: Any, case: str
) -> None:
    from datetime import UTC, datetime, timedelta

    from sqlalchemy.exc import OperationalError
    from sqlalchemy.exc import TimeoutError as SATimeoutError

    from xagent.core.agent.checkpoint import CheckpointUnavailableError
    from xagent.web.models.database import get_session_local
    from xagent.web.models.task import Task
    from xagent.web.models.task_auto_recovery import (
        TaskAutoRecovery,
        TaskAutoRecoveryState,
    )
    from xagent.web.models.task_command import TaskExecutionCommand
    from xagent.web.services import task_auto_resume
    from xagent.web.services.task_execution_controller import (
        TaskControlState,
        task_execution_controller,
    )

    _seed_external_task(tmp_path, with_user_turn=True)
    run_id = "run-9"
    auto_command_id = task_auto_resume.auto_resume_command_id(1, 1, run_id)
    forwarded_command_id = auto_command_id
    row_command_id = auto_command_id
    payload: dict[str, Any] = {
        "expected_run_id": run_id,
        "expected_state_version": 1,
        "reason": "lease_expired",
        "attempt": 1,
    }
    if case == "unknown":
        forwarded_command_id = "unknown-command-id"
        row_command_id = forwarded_command_id
    elif case == "stale_command":
        forwarded_command_id = f"{auto_command_id}-stale"
    elif case == "mismatch":
        payload["expected_state_version"] = 2

    now = datetime.now(UTC)
    with get_session_local()() as db:
        task = db.get(Task, TASK_ID)
        assert task is not None
        task.run_id = run_id
        task.status = TaskStatus.PAUSED
        task.control_state = "paused"
        task.state_version = 1
        task.runner_id = None
        task.lease_attempt_id = None
        db.add(
            TaskExecutionCommand(
                task_id=TASK_ID,
                actor_user_id=task.user_id,
                command_id=auto_command_id,
                kind="resume",
                payload={"type": "resume_task", "auto_resume": payload},
                status="completed",
                result={"resume_outcome": "scheduled"},
            )
        )
        db.add(
            TaskAutoRecovery(
                task_id=TASK_ID,
                run_id=run_id,
                reason="lease_expired",
                state=TaskAutoRecoveryState.DISPATCHED.value,
                paused_state_version=1,
                interrupted_at=now - timedelta(seconds=5),
                episode_started_at=now - timedelta(seconds=5),
                no_progress_resumes=0,
                total_resumes=1,
                next_attempt_at=now - timedelta(seconds=1),
                last_command_id=row_command_id,
            )
        )
        db.commit()

    with get_session_local()() as db:
        seeded_row = db.get(TaskAutoRecovery, TASK_ID)
        assert seeded_row is not None
        seeded_next_attempt_at = seeded_row.next_attempt_at

    evidence: dict[str, Any] = {}
    if case == "own_retry":
        earlier_snapshot = await task_execution_controller.transition(
            TASK_ID,
            TaskControlState.RESUME_REQUESTED,
            expected_run_id=run_id,
            expected_state_version=1,
        )
        assert earlier_snapshot.state_version == 2
        resume_snapshot = await task_execution_controller.transition(
            TASK_ID,
            TaskControlState.RESUME_REQUESTED,
            expected_run_id=run_id,
            expected_state_version=earlier_snapshot.state_version,
        )
    else:
        resume_snapshot = await task_execution_controller.transition(
            TASK_ID,
            TaskControlState.RESUME_REQUESTED,
            expected_run_id=run_id,
            expected_state_version=1,
        )
    claim_version = 3 if case == "own_retry" else 2
    with get_session_local()() as db:
        task = db.get(Task, TASK_ID)
        assert task is not None
        assert task.status == TaskStatus.PAUSED
        assert task.control_state == TaskControlState.RESUME_REQUESTED.value
        assert task.state_version == claim_version
        assert task.runner_id is None
        assert task.lease_attempt_id is None
        evidence["after_transition"] = (
            task.status.value,
            task.control_state,
            task.state_version,
            task.runner_id,
            task.lease_attempt_id,
        )

    actual_runner_id: str | None = None
    actual_lease_attempt_id: str | None = None
    auto_resume_enabled = True

    async def configure(agent: Any, task_id: int, mode: Any) -> None:
        nonlocal actual_runner_id, actual_lease_attempt_id, auto_resume_enabled
        with get_session_local()() as db:
            task = db.get(Task, TASK_ID)
            assert task is not None
            assert task.run_id == run_id
            assert task.status == TaskStatus.RUNNING
            assert task.control_state == "running"
            assert task.state_version == resume_snapshot.state_version + 1
            assert task.runner_id is not None
            assert task.lease_attempt_id is not None
            actual_runner_id = task.runner_id
            actual_lease_attempt_id = task.lease_attempt_id
            evidence["during_configure"] = (
                task.status.value,
                task.control_state,
                task.state_version,
                task.runner_id,
                task.lease_attempt_id,
            )
            if case == "manual_intervention":
                db.add(
                    TaskExecutionCommand(
                        task_id=TASK_ID,
                        actor_user_id=task.user_id,
                        command_id="manual-intervention",
                        kind="resume",
                        payload={"type": "resume_task"},
                        status="pending",
                    )
                )
            elif case == "manual_processing":
                db.add(
                    TaskExecutionCommand(
                        task_id=TASK_ID,
                        actor_user_id=task.user_id,
                        command_id="manual-processing",
                        kind="resume",
                        payload={"type": "resume_task"},
                        status="processing",
                    )
                )
            elif case == "manual_noop":
                db.add(
                    TaskExecutionCommand(
                        task_id=TASK_ID,
                        actor_user_id=task.user_id,
                        command_id="manual-noop",
                        kind="resume",
                        payload={"type": "resume_task"},
                        status="completed",
                        result={"resume_outcome": "already_in_progress"},
                    )
                )
            elif case == "manual_failed_noop":
                db.add(
                    TaskExecutionCommand(
                        task_id=TASK_ID,
                        actor_user_id=task.user_id,
                        command_id="manual-failed-noop",
                        kind="resume",
                        payload={"type": "resume_task"},
                        status="failed",
                        result=None,
                    )
                )
            elif case == "manual_completed_other":
                db.add(
                    TaskExecutionCommand(
                        task_id=TASK_ID,
                        actor_user_id=task.user_id,
                        command_id="manual-completed-other",
                        kind="resume",
                        payload={"type": "resume_task"},
                        status="completed",
                        result={"resume_outcome": "scheduled"},
                    )
                )
            elif case == "noop_then_cancel":
                db.add(
                    TaskExecutionCommand(
                        task_id=TASK_ID,
                        actor_user_id=task.user_id,
                        command_id="manual-noop-before-cancel",
                        kind="resume",
                        payload={"type": "resume_task"},
                        status="completed",
                        result={"resume_outcome": "already_in_progress"},
                    )
                )
                db.flush()
                db.add(
                    TaskExecutionCommand(
                        task_id=TASK_ID,
                        actor_user_id=task.user_id,
                        command_id="manual-cancel-after-noop",
                        kind="cancel",
                        payload={"type": "cancel_task"},
                        status="pending",
                    )
                )
            if case.startswith("manual_") or case == "noop_then_cancel":
                db.commit()
        if case == "runtime":
            raise RuntimeError("unknown configure failure")
        if case == "checkpoint_db":
            return
        if case == "timeout":
            raise SATimeoutError("pool timeout")
        if case == "switch_disabled":
            auto_resume_enabled = False
        cause = ConnectionRefusedError("connection refused")
        raise OperationalError("SELECT 1", {}, cause) from cause

    manager = AgentServiceManager()
    agent_service = MagicMock()
    agent_service.tool_config.set_mcp_actor_execution_identity.return_value = True
    agent_service.resume_execution_by_id = AsyncMock()
    if case == "checkpoint_db":

        async def _raise_checkpoint_unavailable(*args: Any, **kwargs: Any) -> Any:
            try:
                raise OperationalError(
                    "SELECT 1", {}, ConnectionRefusedError("connection refused")
                )
            except OperationalError as cause:
                raise CheckpointUnavailableError("checkpoint unavailable") from cause

        agent_service.resume_execution_by_id.side_effect = _raise_checkpoint_unavailable
    events: list[dict[str, Any]] = []
    original_execute = task_execution_service.execute_resume_background

    async def execute_with_carrier(**kwargs: Any) -> Any:
        return await original_execute(
            auto_resume_command_id=forwarded_command_id,
            auto_resume_payload=payload,
            auto_resume_transition_version=resume_snapshot.state_version,
            expected_run_id=resume_snapshot.run_id,
            **kwargs,
        )

    async def run_case() -> None:
        await _run_unpreacquired_actor_resume(
            agent_service, configure, use_real_acquire=True, event_sink=events
        )
        if case == "checkpoint_db":
            agent_service.resume_execution_by_id.assert_awaited_once()
        else:
            agent_service.resume_execution_by_id.assert_not_awaited()

    original_refence = task_auto_resume._refence_rolled_back_claim_no_commit

    def refence_with_failure(*args: Any, **kwargs: Any) -> Any:
        result = original_refence(*args, **kwargs)
        if case == "refence_failed":
            raise RuntimeError("secondary write failed")
        return result

    with (
        patch.object(agent_runtime_service, "get_agent_manager", lambda: manager),
        patch.object(
            task_auto_resume,
            "get_task_auto_resume_enabled",
            side_effect=lambda: auto_resume_enabled,
        ),
        patch.object(
            task_execution_service,
            "execute_resume_background",
            new=execute_with_carrier,
        ),
        patch.object(
            task_auto_resume,
            "_refence_rolled_back_claim_no_commit",
            side_effect=refence_with_failure,
        ) as refence_mock,
    ):
        if case == "exhausted":
            with patch(
                "xagent.web.services.task_auto_recovery_policy."
                "get_task_auto_resume_max_total_per_run",
                return_value=1,
            ):
                await run_case()
        else:
            await run_case()

    if case == "refence_failed":
        refence_mock.assert_called_once()

    expected_reschedule_cases = {
        "operational",
        "own_retry",
        "checkpoint_db",
        "manual_noop",
        "manual_failed_noop",
    }
    if case in expected_reschedule_cases:
        tick_report = task_auto_resume.AutoResumeTickReport()
        task_auto_resume.housekeep_dispatched(now, tick_report, limit=10)
        assert tick_report.confirmed == 0

    with get_session_local()() as db:
        task = db.get(Task, TASK_ID)
        row = db.get(TaskAutoRecovery, TASK_ID)
        command = (
            db.query(TaskExecutionCommand).filter_by(command_id=auto_command_id).one()
        )
        assert task is not None and row is not None, evidence
        assert task.run_id == run_id, evidence
        assert command.result == {"resume_outcome": "scheduled"}, evidence
        assert command.status == "completed", evidence
        assert actual_runner_id is not None and actual_lease_attempt_id is not None, (
            evidence
        )
        if case in expected_reschedule_cases:
            expected_version = 5 if case == "own_retry" else 4
            assert row.state == TaskAutoRecoveryState.SCHEDULED.value, evidence
            assert row.paused_state_version == expected_version, evidence
            assert row.next_attempt_at is not None, evidence
            assert row.next_attempt_at > seeded_next_attempt_at, evidence
            deadline = row.next_attempt_at
            if deadline.tzinfo is None:
                deadline = deadline.replace(tzinfo=UTC)
            assert deadline > now, evidence
            assert row.total_resumes == 1, evidence
            assert task.status == TaskStatus.PAUSED, evidence
            assert task.control_state == "paused", evidence
            assert task.state_version == expected_version, evidence
            assert row.paused_state_version == task.state_version, evidence
            assert task.runner_id is None, evidence
            assert task.lease_attempt_id is None, evidence
        elif case in {"switch_disabled", "exhausted"}:
            expected_state = (
                TaskAutoRecoveryState.MANUAL.value
                if case == "switch_disabled"
                else TaskAutoRecoveryState.EXHAUSTED.value
            )
            assert row.state == expected_state, evidence
            if case == "switch_disabled":
                assert (
                    row.state_detail == task_auto_resume.AUTO_RESUME_DISABLED_DETAIL
                ), evidence
            assert row.paused_state_version == 4, evidence
            assert row.next_attempt_at is None, evidence
            assert row.total_resumes == 1, evidence
            assert row.no_progress_resumes == 0, evidence
            assert task.status == TaskStatus.PAUSED, evidence
            assert task.control_state == "paused", evidence
            assert task.state_version == 4, evidence
            assert task.runner_id is None, evidence
            assert task.lease_attempt_id is None, evidence
        else:
            assert row.state == TaskAutoRecoveryState.DISPATCHED.value, evidence
            assert row.paused_state_version == 1, evidence
            assert row.total_resumes == 1, evidence
            assert row.next_attempt_at is not None, evidence
            assert row.next_attempt_at == seeded_next_attempt_at, evidence
            if case == "timeout":
                assert task.status == TaskStatus.RUNNING, evidence
                assert task.control_state == "running", evidence
                assert task.state_version == 3, evidence
                assert task.runner_id == actual_runner_id, evidence
                assert task.lease_attempt_id == actual_lease_attempt_id, evidence
            else:
                assert task.status == TaskStatus.PAUSED, evidence
                assert task.control_state == "paused", evidence
                assert task.state_version == 4, evidence
                assert task.runner_id is None, evidence
                assert task.lease_attempt_id is None, evidence

    notices = [event for event in events if event.get("type") == "task_recovery_update"]
    paused_events = [event for event in events if event.get("type") == "task_paused"]
    if case in (expected_reschedule_cases | {"switch_disabled", "exhausted"}):
        assert paused_events and len(notices) == 1, events
        pause = paused_events[-1]
        notice = notices[0]
        assert events.index(pause) < events.index(notice), events
        expected_version = 5 if case == "own_retry" else 4
        assert pause["run_id"] == run_id, pause
        assert pause["state_version"] == expected_version, pause
        assert notice["task_id"] == TASK_ID, notice
        assert notice["run_id"] == run_id, notice
        assert notice["state_version"] == expected_version, notice
        auto_resume = notice["auto_resume"]
        if case in expected_reschedule_cases:
            assert auto_resume["status"] == "scheduled", notice
            assert auto_resume["stop_reason"] is None, notice
        elif case == "switch_disabled":
            assert auto_resume["status"] == "stopped", notice
            assert auto_resume["stop_reason"] == "disabled", notice
        else:
            assert auto_resume["status"] == "stopped", notice
            assert auto_resume["stop_reason"] == "limit_reached", notice
    else:
        assert notices == [], events


@pytest.mark.asyncio
async def test_unavailable_task_setup_defers_with_a_database_fault() -> None:
    async def prepare(snapshot: TaskSetupSnapshot) -> TaskSetupSnapshot:
        raise sa_exc.OperationalError("select 1", {}, Exception("connection refused"))

    register_actor_resume_resolver(lambda request: _grant(prepare_task_setup=prepare))
    harness = _Harness(_snapshot())

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.DEFERRED
    assert TASK_ID not in harness.manager._agents


@pytest.mark.asyncio
async def test_rejected_task_setup_tells_the_client_with_the_fixed_wording() -> None:
    async def prepare(snapshot: TaskSetupSnapshot) -> TaskSetupSnapshot:
        raise RuntimeError("secret detail")

    register_actor_resume_resolver(lambda request: _grant(prepare_task_setup=prepare))
    harness = _Harness(_snapshot())

    await harness.run()

    assert harness.replies == [
        {
            "type": "error",
            "message": "This task cannot be resumed. Please send your message again.",
        }
    ]


@pytest.mark.parametrize("field", ["user_id", "run_id", "status"])
@pytest.mark.asyncio
async def test_task_setup_may_not_change_the_task_it_resumes(field: str) -> None:
    base = _snapshot()
    changed = {"user_id": OWNER_ID, "run_id": "run-other", "status": TaskStatus.RUNNING}
    if field == "user_id":
        changed["user_id"] = OWNER_ID + 1
    other = TaskSetupSnapshot(
        **{
            **base.__dict__,
            "task": _TaskFields(**{**base.task.__dict__, field: changed[field]}),
        }
    )

    async def prepare(snapshot: TaskSetupSnapshot) -> TaskSetupSnapshot:
        return other

    register_actor_resume_resolver(lambda request: _grant(prepare_task_setup=prepare))
    harness = _Harness(base)

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.REJECTED
    assert result.reason_code == "actor_resume_setup_failed"
    assert TASK_ID not in harness.manager._agents


def test_a_synchronous_hook_is_not_accepted_in_a_grant() -> None:
    def sync_hook(*args: Any) -> None:
        return None

    with pytest.raises(TypeError, match="configure_agent must be an async callable"):
        _grant(configure_agent=sync_hook)
    with pytest.raises(TypeError, match="prepare_task_setup must be an async callable"):
        _grant(prepare_task_setup=sync_hook)


@pytest.mark.asyncio
async def test_a_bare_policy_is_not_a_grant() -> None:
    register_actor_resume_resolver(lambda request: _policy())
    harness = _Harness(_snapshot())

    result = await harness.run()

    assert result.outcome is ResumeCommandOutcome.REJECTED
    assert result.reason_code == "actor_policy_unavailable"
    assert TASK_ID not in harness.manager._agents
