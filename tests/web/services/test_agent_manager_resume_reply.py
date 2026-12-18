"""``execute_task(resume_reply=...)`` resumes through the shared reply-resume path."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tests.web.api.test_durable_message_resume_contention import _live_task, _user
from xagent.core.agent.runner import (
    UserMessageInjectionOutcome,
    UserMessageInjectionRejectedError,
)
from xagent.web.models.chat_message import TaskChatMessage
from xagent.web.models.database import Base, get_db, get_engine, init_db
from xagent.web.models.task import Task, TaskStatus
from xagent.web.services import task_execution as task_execution_service
from xagent.web.services.agent_service_manager import (
    AgentServiceManager,
    ResumeCheckpointMissingError,
    ResumeReply,
    ResumeReplyNotAcceptedError,
)
from xagent.web.services.chat_history_service import (
    DELIVERY_COMPLETED,
    DELIVERY_PENDING,
)
from xagent.web.services.mcp_runtime import MCPActorAuthorizationPolicy
from xagent.web.services.task_interaction_close import ActiveInteractionFound
from xagent.web.services.task_lease_service import (
    TaskLeaseHeartbeatOutcome,
    TaskLeaseLostError,
    acquire_task_lease_no_commit,
)
from xagent.web.services.task_resume import restore_reply_prelease_sync
from xagent.web.services.task_runtime import (
    MCP_RUNTIME_AUTHORIZATION_POLICY_IDENTITY_KEY,
    MCP_RUNTIME_AUTHORIZATION_POLICY_STDIO_KEY,
)

FRESH = UserMessageInjectionOutcome.POSTED_FRESH
REPLAY = UserMessageInjectionOutcome.POSTED_REPLAY
TURN_ID = "reply-turn"
REPLY = ResumeReply(
    execution_message="approve", display_message="Approve", turn_id=TURN_ID
)
_ACTOR_CONFIG = {MCP_RUNTIME_AUTHORIZATION_POLICY_IDENTITY_KEY: "owner"}
_POLICY = MCPActorAuthorizationPolicy(
    resource_owner_key="owner", allow_builtin_stdio=False
)
EXPECTED_DELIVERY = {"not_posted": "failed", "no_resume": "dispatched"}
DONE = {"success": True, "status": "completed", "output": "done", "metadata": {}}


@pytest.fixture()
def db_session(tmp_path):
    init_db(db_url=f"sqlite:///{tmp_path / 'resume_reply.db'}")
    db = next(get_db())
    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=get_engine())


def _waiting_task(
    db,
    status: TaskStatus = TaskStatus.WAITING_FOR_USER,
    agent_config: dict[str, Any] | None = None,
) -> int:
    owner = _user(db, f"reply-owner-{status.value}")
    task = _live_task(db, int(owner.id))
    if agent_config is not None:
        task.agent_config = agent_config
    task.status = status
    task.control_state = status.value
    task.runner_id = None
    task.lease_expires_at = None
    db.add(
        TaskChatMessage(
            task_id=int(task.id),
            user_id=int(owner.id),
            role="user",
            message_type="user_message",
            content="approve",
            turn_id=TURN_ID,
            delivery_status=DELIVERY_PENDING,
        )
    )
    db.commit()
    return int(task.id)


def _agent(posted: Any = FRESH, resumed: Any = DONE) -> MagicMock:
    agent = MagicMock()
    agent.post_user_message = AsyncMock(return_value=posted)
    agent.resume_execution_by_id = AsyncMock(return_value=resumed)
    return agent


class _Env:
    def __init__(self) -> None:
        self.events = AsyncMock()
        self.close = MagicMock()


async def _resume(
    db,
    task_id: int,
    agent: MagicMock,
    env: _Env | None = None,
    reply: ResumeReply = REPLY,
    background: Any = None,
    interaction_read: Any = None,
) -> Any:
    env = env or _Env()
    manager = AgentServiceManager()
    with (
        patch.object(
            task_execution_service,
            "background_task_manager",
            background or task_execution_service.BackgroundTaskManager(),
        ),
        patch.object(task_execution_service, "publish_task_event", env.events),
        patch.object(
            task_execution_service,
            "active_interaction_id_sync",
            **(
                {"side_effect": interaction_read}
                if interaction_read is not None
                else {"return_value": ActiveInteractionFound(interaction_id=7)}
            ),
        ),
        patch.object(
            task_execution_service, "close_legacy_resume_interaction_sync", env.close
        ),
        patch(
            "xagent.web.services.task_event_display.publish_task_result",
            AsyncMock(),
        ),
        patch.object(manager, "_acquire_sandbox_task", new=AsyncMock()),
        patch.object(manager, "_release_sandbox_task", new=AsyncMock()),
    ):
        return await manager.execute_task(
            agent_service=agent,
            task="unused",
            task_id=str(task_id),
            db_session=None,
            resume_reply=reply,
        )


def _row(db, task_id: int) -> Task:
    db.expire_all()
    return db.get(Task, task_id)


def _delivery(db, task_id: int) -> str:
    db.expire_all()
    row = db.query(TaskChatMessage).filter_by(task_id=task_id, turn_id=TURN_ID).one()
    return str(row.delivery_status)


@pytest.mark.asyncio
async def test_fresh_reply_resumes_closes_the_interaction_and_marks_delivery(
    db_session,
):
    task_id = _waiting_task(db_session)
    agent = _agent()
    env = _Env()

    result = await _resume(db_session, task_id, agent, env)

    assert result["status"] == "completed"
    assert agent.post_user_message.await_args.kwargs["request_interrupt"] is False
    assert agent.resume_execution_by_id.await_args.kwargs["metadata"]["run_id"] == (
        "live-run"
    )
    env.close.assert_called_once_with(
        task_id=task_id, run_id="live-run", interaction_id=7
    )
    assert "task_resumed" in [c.args[0].get("type") for c in env.events.await_args_list]
    assert _delivery(db_session, task_id) == DELIVERY_COMPLETED
    assert _row(db_session, task_id).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_a_replay_on_a_waiting_task_resumes_without_closing(db_session):
    task_id = _waiting_task(db_session)
    env = _Env()

    await _resume(db_session, task_id, _agent(posted=REPLAY), env)

    env.close.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("ended", [TaskStatus.COMPLETED, TaskStatus.FAILED])
async def test_a_replay_on_an_ended_task_is_refused_and_runs_nothing(db_session, ended):
    task_id = _waiting_task(db_session, ended)
    agent = _agent(posted=REPLAY)

    with pytest.raises(ResumeReplyNotAcceptedError):
        await _resume(db_session, task_id, agent)

    agent.post_user_message.assert_not_awaited()
    agent.resume_execution_by_id.assert_not_awaited()
    assert _row(db_session, task_id).status == ended


@pytest.mark.asyncio
@pytest.mark.parametrize("prior", [TaskStatus.WAITING_FOR_USER, TaskStatus.PAUSED])
async def test_a_reply_proven_not_written_restores_the_prior_status(db_session, prior):
    task_id = _waiting_task(db_session, prior)
    agent = _agent()
    agent.post_user_message.side_effect = UserMessageInjectionRejectedError(
        "not written"
    )

    with pytest.raises(ResumeReplyNotAcceptedError):
        await _resume(db_session, task_id, agent)

    agent.resume_execution_by_id.assert_not_awaited()
    assert _row(db_session, task_id).status == prior


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "posted",
    [
        UserMessageInjectionOutcome.REJECTED_RETRYABLE,
        UserMessageInjectionOutcome.OUTCOME_UNKNOWN,
    ],
)
async def test_a_fenced_or_unknown_reply_pauses_the_task_without_failing_it(
    db_session, posted
):
    task_id = _waiting_task(db_session)
    agent = _agent(posted=posted)

    expected = (
        ResumeReplyNotAcceptedError
        if posted is UserMessageInjectionOutcome.REJECTED_RETRYABLE
        else RuntimeError
    )
    with pytest.raises(expected):
        await _resume(db_session, task_id, agent)

    agent.resume_execution_by_id.assert_not_awaited()
    assert _row(db_session, task_id).status == TaskStatus.PAUSED


@pytest.mark.asyncio
@pytest.mark.parametrize("prior", [TaskStatus.WAITING_FOR_USER, TaskStatus.PAUSED])
@pytest.mark.parametrize("missing", ["not_posted", "no_resume"])
async def test_a_missing_checkpoint_restores_the_task_and_never_starts_over(
    db_session, prior, missing
):
    task_id = _waiting_task(db_session, prior)
    agent = (
        _agent(posted=UserMessageInjectionOutcome.NOT_POSTED)
        if missing == "not_posted"
        else _agent(resumed=None)
    )

    with pytest.raises(ResumeCheckpointMissingError):
        await _resume(db_session, task_id, agent)

    assert _delivery(db_session, task_id) == EXPECTED_DELIVERY[missing]
    assert _row(db_session, task_id).status == prior


@pytest.mark.asyncio
async def test_a_reply_with_a_policy_binds_the_new_attempts_actor_identity(db_session):
    task_id = _waiting_task(db_session, agent_config=_ACTOR_CONFIG)
    policy = _POLICY
    agent = _agent()
    agent.tool_config.set_mcp_actor_execution_identity.return_value = True
    held: dict[str, Any] = {}

    async def resumed(*args: Any, **kwargs: Any) -> Any:
        held["attempt"] = _row(db_session, task_id).lease_attempt_id
        return DONE

    agent.resume_execution_by_id.side_effect = resumed
    reply = ResumeReply(
        execution_message="approve",
        turn_id=TURN_ID,
        actor_resume_policy=policy,
    )

    with patch(
        "xagent.web.services.agent_service_manager.get_agent_manager"
    ) as manager:
        await _resume(db_session, task_id, agent, reply=reply)

    identity = agent.tool_config.set_mcp_actor_execution_identity.call_args.args[0]
    assert held["attempt"] is not None
    assert identity.lease_attempt_id == held["attempt"]
    assert (identity.task_id, identity.run_id) == (task_id, "live-run")
    assert identity.turn_id == TURN_ID
    manager.return_value.rebind_actor_policy.assert_called_once_with(task_id, policy)


@pytest.mark.asyncio
async def test_a_reply_without_a_policy_binds_no_identity(db_session):
    task_id = _waiting_task(db_session)
    agent = _agent()

    await _resume(db_session, task_id, agent)

    agent.tool_config.set_mcp_actor_execution_identity.assert_not_called()


@pytest.mark.asyncio
async def test_a_reply_for_another_run_is_refused_without_touching_the_task(
    db_session,
):
    task_id = _waiting_task(db_session)
    agent = _agent()
    reply = ResumeReply(execution_message="approve", turn_id=TURN_ID, run_id="old-run")

    with pytest.raises(ResumeReplyNotAcceptedError):
        await _resume(db_session, task_id, agent, reply=reply)

    agent.post_user_message.assert_not_awaited()
    row = _row(db_session, task_id)
    assert row.status == TaskStatus.WAITING_FOR_USER
    assert row.lease_attempt_id is None
    assert _delivery(db_session, task_id) == DELIVERY_PENDING


@pytest.mark.asyncio
async def test_a_reply_for_the_current_run_resumes(db_session):
    task_id = _waiting_task(db_session)
    reply = ResumeReply(execution_message="approve", turn_id=TURN_ID, run_id="live-run")

    result = await _resume(db_session, task_id, _agent(), reply=reply)

    assert result["status"] == "completed"


@pytest.mark.asyncio
async def test_the_reply_needs_a_task_id():
    with pytest.raises(ValueError, match="task_id"):
        await AgentServiceManager().execute_task(
            agent_service=MagicMock(), task="x", resume_reply=REPLY
        )


@pytest.mark.asyncio
async def test_without_a_reply_the_shared_path_is_not_used():
    agent = MagicMock()
    agent.execute_task = AsyncMock(return_value={"success": True})
    shared = AsyncMock()
    with patch.object(task_execution_service, "resume_task_with_reply", shared):
        result = await AgentServiceManager().execute_task(
            agent_service=agent, task="hello", context={}
        )

    assert result == {"success": True}
    shared.assert_not_awaited()
    agent.execute_task.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("loss", ["heartbeat", "late_result"])
async def test_ownership_lost_after_the_reply_was_accepted_is_not_a_not_accepted(
    db_session, loss
):
    task_id = _waiting_task(db_session)
    patches = {
        "heartbeat": patch.object(
            task_execution_service,
            "stop_task_lease_heartbeat",
            AsyncMock(return_value=TaskLeaseHeartbeatOutcome(lease_lost=True)),
        ),
        "late_result": patch.object(
            task_execution_service,
            "_finalize_resumed_task",
            MagicMock(return_value={"late_result": True}),
        ),
    }

    with patches[loss], pytest.raises(TaskLeaseLostError):
        await _resume(db_session, task_id, _agent())


@pytest.mark.asyncio
@pytest.mark.parametrize("prior", [TaskStatus.PENDING, TaskStatus.RUNNING])
async def test_a_missing_checkpoint_on_a_non_resting_task_is_not_called_restored(
    db_session, prior
):
    task_id = _waiting_task(db_session, prior)
    task = _row(db_session, task_id)
    task.lease_expires_at = datetime.now(timezone.utc) - timedelta(minutes=5)
    db_session.commit()

    with pytest.raises(RuntimeError) as raised:
        await _resume(db_session, task_id, _agent(resumed=None))

    assert not isinstance(raised.value, ResumeCheckpointMissingError)


@pytest.mark.asyncio
async def test_cancelling_the_caller_leaves_the_resume_running(db_session):
    task_id = _waiting_task(db_session)
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_resume(*args: Any, **kwargs: Any) -> Any:
        started.set()
        await release.wait()
        return DONE

    agent = _agent()
    agent.resume_execution_by_id = AsyncMock(side_effect=slow_resume)
    caller = asyncio.create_task(_resume(db_session, task_id, agent))
    await asyncio.wait_for(started.wait(), 5)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    release.set()
    for _ in range(100):
        if _row(db_session, task_id).status == TaskStatus.COMPLETED:
            break
        await asyncio.sleep(0.05)

    assert _row(db_session, task_id).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_a_caller_running_as_the_previous_task_does_not_deadlock(db_session):
    task_id = _waiting_task(db_session)
    background = task_execution_service.BackgroundTaskManager()

    async def as_previous() -> Any:
        return await _resume(db_session, task_id, _agent(), background=background)

    caller = asyncio.create_task(as_previous())
    background.running_tasks[task_id] = caller

    result = await asyncio.wait_for(caller, 10)

    assert result["status"] == "completed"


@pytest.mark.asyncio
async def test_a_fresh_claim_that_loses_the_lease_race_is_not_marked_unknown(
    db_session,
):
    task_id = _waiting_task(db_session)
    task = _row(db_session, task_id)
    task.runner_id = "other-runner"
    task.status = TaskStatus.RUNNING
    task.lease_expires_at = datetime.now(timezone.utc) + timedelta(minutes=5)
    db_session.commit()
    fresh = ResumeReply(
        execution_message="approve",
        turn_id=TURN_ID,
        delivery_claimed_fresh=True,
    )

    with pytest.raises(ResumeReplyNotAcceptedError) as raised:
        await _resume(db_session, task_id, _agent(), reply=fresh)

    assert raised.value.delivery_left_pending is False
    assert _delivery(db_session, task_id) == "failed"


@pytest.mark.asyncio
async def test_a_fenced_reply_that_loses_the_claim_to_the_same_run_settles_its_row(
    db_session,
):
    task_id = _waiting_task(db_session)
    task = _row(db_session, task_id)
    task.runner_id = "other-runner"
    task.status = TaskStatus.RUNNING
    task.lease_expires_at = datetime.now(timezone.utc) + timedelta(minutes=5)
    run_id = task.run_id
    db_session.commit()
    reply = ResumeReply(
        execution_message="approve",
        turn_id=TURN_ID,
        run_id=run_id,
        delivery_claimed_fresh=True,
    )

    with pytest.raises(ResumeReplyNotAcceptedError) as raised:
        await _resume(db_session, task_id, _agent(), reply=reply)

    assert raised.value.delivery_left_pending is False
    assert _delivery(db_session, task_id) == "failed"


@pytest.mark.asyncio
@pytest.mark.parametrize("fresh", [True, False])
@pytest.mark.parametrize("replacement", [TaskStatus.RUNNING, TaskStatus.COMPLETED])
async def test_a_run_replaced_before_the_claim_leaves_the_delivery_untouched(
    db_session, fresh, replacement
):
    task_id = _waiting_task(db_session)
    reply = ResumeReply(
        execution_message="approve",
        turn_id=TURN_ID,
        run_id="live-run",
        delivery_claimed_fresh=fresh,
    )

    def replace_run(_task_id: int) -> ActiveInteractionFound:
        task = _row(db_session, task_id)
        task.run_id = "new-run"
        task.status = replacement
        task.runner_id = "other-runner"
        task.lease_expires_at = datetime.now(timezone.utc) + timedelta(minutes=5)
        db_session.commit()
        return ActiveInteractionFound(interaction_id=7)

    agent = _agent()
    with pytest.raises(ResumeReplyNotAcceptedError):
        await _resume(
            db_session, task_id, agent, reply=reply, interaction_read=replace_run
        )

    agent.post_user_message.assert_not_awaited()
    assert _delivery(db_session, task_id) == DELIVERY_PENDING
    assert _row(db_session, task_id).run_id == "new-run"


async def _resume_missing_checkpoint(db_session, task_id: int) -> BaseException:
    with pytest.raises(RuntimeError) as raised:
        await _resume(db_session, task_id, _agent(resumed=None))
    return raised.value


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["false", "error", "deferred"])
async def test_a_checkpoint_restore_that_did_not_commit_is_not_called_restored(
    db_session, failure
):
    task_id = _waiting_task(db_session)
    patches = {
        "false": patch.object(
            task_execution_service,
            "_restore_resumed_task_lease_to_prior_status",
            return_value=False,
        ),
        "error": patch.object(
            task_execution_service,
            "_restore_resumed_task_lease_to_prior_status",
            side_effect=RuntimeError("db down"),
        ),
        "deferred": patch.object(
            task_execution_service,
            "stop_task_lease_heartbeat",
            AsyncMock(
                return_value=TaskLeaseHeartbeatOutcome(pool_timeout=RuntimeError())
            ),
        ),
    }

    with patches[failure]:
        error = await _resume_missing_checkpoint(db_session, task_id)

    assert type(error) is task_execution_service._ResumeCheckpointMissingError
    row = _row(db_session, task_id)
    assert row.status == TaskStatus.RUNNING
    assert row.lease_attempt_id is not None


def _replace_run_during_read(db_session, task_id: int):
    def replace_run(_task_id: int) -> ActiveInteractionFound:
        task = _row(db_session, task_id)
        task.run_id = "new-run"
        task.status = TaskStatus.RUNNING
        task.runner_id = "other-runner"
        task.lease_expires_at = datetime.now(timezone.utc) + timedelta(minutes=5)
        db_session.commit()
        return ActiveInteractionFound(interaction_id=7)

    return replace_run


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fresh", "settled"), [(True, "failed"), (False, "outcome_unknown")]
)
async def test_an_unfenced_reply_settles_its_delivery_when_the_run_is_replaced(
    db_session, fresh, settled
):
    task_id = _waiting_task(db_session)
    reply = ResumeReply(
        execution_message="approve", turn_id=TURN_ID, delivery_claimed_fresh=fresh
    )

    with pytest.raises(ResumeReplyNotAcceptedError, match="not resumable"):
        await _resume(
            db_session,
            task_id,
            _agent(),
            reply=reply,
            interaction_read=_replace_run_during_read(db_session, task_id),
        )

    assert _delivery(db_session, task_id) == settled


@pytest.mark.asyncio
async def test_a_fenced_reply_whose_run_is_replaced_says_its_delivery_is_pending(
    db_session,
):
    task_id = _waiting_task(db_session, agent_config=_ACTOR_CONFIG)
    reply = ResumeReply(
        execution_message="approve",
        turn_id=TURN_ID,
        run_id="live-run",
        actor_resume_policy=_POLICY,
    )

    with (
        patch("xagent.web.services.agent_service_manager.get_agent_manager") as manager,
        pytest.raises(ResumeReplyNotAcceptedError, match="left pending") as raised,
    ):
        await _resume(
            db_session,
            task_id,
            _agent(),
            reply=reply,
            interaction_read=_replace_run_during_read(db_session, task_id),
        )

    manager.return_value.rebind_actor_policy.assert_not_called()
    assert raised.value.delivery_left_pending is True
    assert _delivery(db_session, task_id) == DELIVERY_PENDING


@pytest.mark.asyncio
async def test_a_policy_for_another_run_is_refused_before_any_rebind(db_session):
    task_id = _waiting_task(db_session, agent_config=_ACTOR_CONFIG)
    reply = ResumeReply(
        execution_message="approve",
        turn_id=TURN_ID,
        run_id="old-run",
        actor_resume_policy=_POLICY,
    )

    with (
        patch("xagent.web.services.agent_service_manager.get_agent_manager") as manager,
        pytest.raises(
            ResumeReplyNotAcceptedError, match="no longer this one"
        ) as raised,
    ):
        await _resume(db_session, task_id, _agent(), reply=reply)

    manager.return_value.rebind_actor_policy.assert_not_called()
    assert raised.value.delivery_left_pending is True
    row = _row(db_session, task_id)
    assert row.status == TaskStatus.WAITING_FOR_USER
    assert row.lease_attempt_id is None
    assert _delivery(db_session, task_id) == DELIVERY_PENDING


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config", "policy"),
    [
        (
            _ACTOR_CONFIG,
            MCPActorAuthorizationPolicy(
                resource_owner_key="someone-else", allow_builtin_stdio=False
            ),
        ),
        (
            _ACTOR_CONFIG,
            MCPActorAuthorizationPolicy(
                resource_owner_key="owner", allow_builtin_stdio=True
            ),
        ),
        ({}, _POLICY),
    ],
    ids=["other-owner", "widened-stdio", "no-persisted-identity"],
)
async def test_a_policy_outside_the_persisted_authority_is_refused_untouched(
    db_session, config, policy
):
    task_id = _waiting_task(db_session, agent_config=config)
    agent = _agent()
    reply = ResumeReply(
        execution_message="approve", turn_id=TURN_ID, actor_resume_policy=policy
    )

    with (
        patch("xagent.web.services.agent_service_manager.get_agent_manager") as manager,
        pytest.raises(
            ResumeReplyNotAcceptedError, match="persisted authority"
        ) as raised,
    ):
        await _resume(db_session, task_id, agent, reply=reply)

    assert raised.value.delivery_left_pending is True
    manager.return_value.rebind_actor_policy.assert_not_called()
    agent.post_user_message.assert_not_awaited()
    row = _row(db_session, task_id)
    assert row.status == TaskStatus.WAITING_FOR_USER
    assert row.lease_attempt_id is None
    assert _delivery(db_session, task_id) == DELIVERY_PENDING


@pytest.mark.asyncio
async def test_a_stdio_policy_is_accepted_when_the_task_persisted_stdio(db_session):
    task_id = _waiting_task(
        db_session,
        agent_config={
            **_ACTOR_CONFIG,
            MCP_RUNTIME_AUTHORIZATION_POLICY_STDIO_KEY: True,
        },
    )
    agent = _agent()
    agent.tool_config.set_mcp_actor_execution_identity.return_value = True
    reply = ResumeReply(
        execution_message="approve",
        turn_id=TURN_ID,
        actor_resume_policy=MCPActorAuthorizationPolicy(
            resource_owner_key="owner", allow_builtin_stdio=True
        ),
    )

    with patch("xagent.web.services.agent_service_manager.get_agent_manager"):
        result = await _resume(db_session, task_id, agent, reply=reply)

    assert result["status"] == "completed"


@pytest.mark.asyncio
async def test_an_unavailable_actor_identity_is_not_accepted_and_restores_the_task(
    db_session,
):
    task_id = _waiting_task(db_session, agent_config=_ACTOR_CONFIG)
    reply = ResumeReply(
        execution_message="approve", turn_id=TURN_ID, actor_resume_policy=_POLICY
    )

    with (
        patch.object(
            task_execution_service,
            "_bind_actor_resume_execution_identity",
            side_effect=task_execution_service.ActorResumeIdentityUnavailable("none"),
        ),
        pytest.raises(ResumeReplyNotAcceptedError, match="none") as raised,
    ):
        await _resume(db_session, task_id, _agent(), reply=reply)

    assert raised.value.delivery_left_pending is False
    row = _row(db_session, task_id)
    assert row.status == TaskStatus.WAITING_FOR_USER
    assert row.lease_attempt_id is None
    assert _delivery(db_session, task_id) == "failed"


@pytest.mark.asyncio
async def test_a_released_prelease_hands_over_to_the_reply_resume(db_session):
    task_id = _waiting_task(db_session, agent_config=_ACTOR_CONFIG)
    prelease = acquire_task_lease_no_commit(
        db_session, task_id, expected_run_id="live-run"
    )
    db_session.commit()
    assert prelease is not None
    assert restore_reply_prelease_sync(prelease)
    assert _row(db_session, task_id).status == TaskStatus.WAITING_FOR_USER

    agent = _agent()
    agent.tool_config.set_mcp_actor_execution_identity.return_value = True
    held: dict[str, Any] = {}

    async def resumed(*args: Any, **kwargs: Any) -> Any:
        held["attempt"] = _row(db_session, task_id).lease_attempt_id
        return DONE

    agent.resume_execution_by_id.side_effect = resumed
    reply = ResumeReply(
        execution_message="approve",
        turn_id=TURN_ID,
        run_id="live-run",
        delivery_claimed_fresh=True,
        actor_resume_policy=_POLICY,
    )

    with patch(
        "xagent.web.services.agent_service_manager.get_agent_manager"
    ) as manager:
        result = await _resume(db_session, task_id, agent, reply=reply)

    identity = agent.tool_config.set_mcp_actor_execution_identity.call_args.args[0]
    assert result["status"] == "completed"
    assert held["attempt"] not in (None, prelease.attempt_id)
    assert identity.lease_attempt_id == held["attempt"]
    manager.return_value.rebind_actor_policy.assert_called_once_with(task_id, _POLICY)
    assert _delivery(db_session, task_id) == DELIVERY_COMPLETED
    assert _row(db_session, task_id).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_an_unavailable_identity_whose_restore_failed_is_not_called_not_accepted(
    db_session,
):
    task_id = _waiting_task(db_session, agent_config=_ACTOR_CONFIG)
    reply = ResumeReply(
        execution_message="approve", turn_id=TURN_ID, actor_resume_policy=_POLICY
    )

    with (
        patch.object(
            task_execution_service,
            "_bind_actor_resume_execution_identity",
            side_effect=task_execution_service.ActorResumeIdentityUnavailable("none"),
        ),
        patch.object(
            task_execution_service,
            "_restore_resumed_task_lease_to_prior_status",
            return_value=False,
        ),
        pytest.raises(task_execution_service.ActorResumeIdentityUnavailable),
    ):
        await _resume(db_session, task_id, _agent(), reply=reply)
