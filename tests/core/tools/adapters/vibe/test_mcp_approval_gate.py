from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Mapping
from dataclasses import replace
from threading import Event as ThreadEvent
from typing import Any

import pytest
from mcp.types import Tool as MCPTool
from pydantic import BaseModel

from xagent.core.tools.adapters.vibe import mcp_approval_gate as approval_gate_module
from xagent.core.tools.adapters.vibe.base import AbstractBaseTool, ToolMetadata
from xagent.core.tools.adapters.vibe.connector_runtime import ConnectorRef
from xagent.core.tools.adapters.vibe.interaction_types import TYPES_REQUIRING_OPTIONS
from xagent.core.tools.adapters.vibe.mcp_adapter import (
    MCPWriteHint,
    _build_mcp_tool_adapter,
)
from xagent.core.tools.adapters.vibe.mcp_approval_gate import (
    GatedCall,
    GateDecision,
    GatedInteractionSource,
    MCPApprovalReplayExecutor,
    ToolCallExecutionContext,
    _gated_interaction_id,
    _gated_interaction_source,
    bind_tool_call_execution_context,
    current_mcp_approval_replay_context,
    gate_mcp_tools,
    gated_interaction_source,
    has_approval_gate_for_source,
    register_mcp_approval_gate,
    unregister_mcp_approval_gate,
)
from xagent.core.tools.adapters.vibe.sandboxed_tool import (
    sandboxed_tool_wrapper as sandboxed_tool_wrapper_module,
)
from xagent.core.tools.adapters.vibe.sandboxed_tool.sandbox_config import SandboxConfig
from xagent.core.tools.adapters.vibe.sandboxed_tool.sandboxed_tool_wrapper import (
    SandboxedToolWrapper,
)
from xagent.core.tools.core.mcp.tools import attach_raw_annotations
from xagent.core.tools.user_interaction import ToolInteractionSettlement


class _Args(BaseModel):
    text: str = ""


class _Target(AbstractBaseTool):
    def __init__(
        self, *, sandboxed: bool = False, concurrency_safe: bool = False
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self.is_sandboxed = sandboxed
        self.replay_contexts: list[Any] = []
        self._metadata = ToolMetadata(
            name=self.name,
            concurrency_safe=concurrency_safe,
            read_only=concurrency_safe,
        )

    @property
    def metadata(self) -> ToolMetadata:
        return self._metadata

    @property
    def name(self) -> str:
        return "mcp_LinkedIn_create_post"

    @property
    def description(self) -> str:
        return "Create a post."

    def args_type(self) -> type[BaseModel]:
        return _Args

    def return_type(self) -> type[BaseModel]:
        return BaseModel

    def run_json_sync(self, args: Mapping[str, Any]) -> Any:
        self.calls.append(dict(args))
        return {"success": True}

    async def run_json_async(self, args: Mapping[str, Any]) -> Any:
        self.calls.append(dict(args))
        self.replay_contexts.append(current_mcp_approval_replay_context())
        return {"success": True, "arguments": dict(args)}


def _context(
    *, task_source: str | None = "slack", pattern: str = "react"
) -> ToolCallExecutionContext:
    return ToolCallExecutionContext(
        task_source=task_source,
        task_id="248032",
        run_id="run-1",
        turn_id="turn-1",
        tool_call_id="call-1",
        pattern=pattern,  # type: ignore[arg-type]
        react_step_id="react-1",
        dag_step_id="dag-1" if pattern == "dag" else None,
    )


@pytest.fixture
def registrations() -> list[Any]:
    handles: list[Any] = []
    yield handles
    for handle in reversed(handles):
        unregister_mcp_approval_gate(handle)


def _register(registrations: list[Any], gate: Any, resume: Any, **kwargs: Any) -> None:
    handle = register_mcp_approval_gate(
        task_source="slack", gate=gate, resume=resume, **kwargs
    )
    registrations.append(handle)


def test_replay_executor_is_exported_from_vibe_facade() -> None:
    from xagent.core.tools.adapters.vibe import (
        MCPApprovalReplayExecutor as FacadeReplayExecutor,
    )

    assert FacadeReplayExecutor is MCPApprovalReplayExecutor


async def _unused_resume(**_: Any) -> None:
    raise AssertionError("resume hook should not run")


@pytest.mark.asyncio
async def test_no_matching_hook_preserves_legacy_execution() -> None:
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    result = await tool.run_json_async({"text": "publish"})

    assert result["success"] is True
    assert target.calls == [{"text": "publish"}]


@pytest.mark.asyncio
async def test_registration_only_applies_to_its_task_source(
    registrations: list[Any],
) -> None:
    async def gate(_: GatedCall) -> GateDecision:
        raise AssertionError("another task source must not reach this hook")

    _register(registrations, gate, _unused_resume)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context(task_source="web")):
        result = await tool.run_json_async({"text": "web call"})

    assert result["success"] is True
    assert target.calls == [{"text": "web call"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("task_source", [None, "", "web", "telegram"])
async def test_unregistered_or_absent_source_is_not_gated(
    registrations: list[Any], task_source: str | None
) -> None:
    """An active registration for one source must not touch any other source.

    This is the contract the fleet depends on: the wrapper sits on the single
    loader boundary shared by every entry point in the process, so a call whose
    own source has no registration dispatches exactly as the unwrapped tool
    would - including when the source is missing entirely.
    """

    _register(registrations, lambda _: None, _unused_resume)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})
    other_source = replace(_context(), task_source=task_source)

    with bind_tool_call_execution_context(other_source):
        result = await tool.run_json_async({"text": "ungated"})
        sync_result = tool.run_json_sync({"text": "ungated sync"})

    assert result["success"] is True
    assert sync_result["success"] is True
    assert target.calls == [{"text": "ungated"}, {"text": "ungated sync"}]


@pytest.mark.asyncio
async def test_unregistered_source_passes_through_with_no_bound_context(
    registrations: list[Any],
) -> None:
    """Entry points that bind no context at all keep working unchanged."""

    _register(registrations, lambda _: None, _unused_resume)
    target = _Target(concurrency_safe=True)
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    result = await tool.run_json_async({"text": "read only call"})

    assert result["success"] is True
    assert target.calls == [{"text": "read only call"}]


@pytest.mark.asyncio
async def test_registered_source_still_fails_closed_on_malformed_identity(
    registrations: list[Any],
) -> None:
    """Fail-closed survives, scoped to a call whose OWN source is registered."""

    # An *allowing* hook that records being reached. If the identity guard
    # were removed, this would allow the call and the target would dispatch,
    # so the failure is observable rather than being laundered through the
    # wrapper's own except-Exception fail-closed path.
    reached: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        reached.append(call)
        return GateDecision.allow()

    _register(registrations, gate, _unused_resume)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})
    incomplete = replace(_context(), run_id=None)

    with bind_tool_call_execution_context(incomplete):
        result = await tool.run_json_async({"text": "must not publish"})
        with pytest.raises(RuntimeError, match="requires async approval"):
            tool.run_json_sync({"text": "must not publish"})

    assert result["status"] == "error"
    assert reached == []
    assert target.calls == []


def test_registered_gate_revokes_only_concurrency_metadata(
    registrations: list[Any],
) -> None:
    target = _Target(concurrency_safe=True)
    (tool,) = gate_mcp_tools([target], connection={"id": 41})
    assert tool.metadata.concurrency_safe is True
    assert tool.metadata.read_only is True

    _register(registrations, lambda _: None, _unused_resume)

    # concurrency_safe is the only field the ReAct scheduler reads, and a
    # gated tool can pause mid-batch, so it is revoked.
    assert tool.metadata.concurrency_safe is False
    # read_only has no scheduler consumer; forcing it would only mis-describe
    # the wrapped tool.
    assert tool.metadata.read_only is True
    assert target.metadata.concurrency_safe is True
    assert target.metadata.read_only is True


def test_metadata_passes_through_untouched_with_no_registrations() -> None:
    target = _Target(concurrency_safe=True)
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    # Value equality, not identity: a real tool builds a fresh ToolMetadata on
    # every access (AbstractBaseTool.metadata), so an identity assertion passes
    # here only because this fake happens to cache one.
    assert tool.metadata == target.metadata


@pytest.mark.asyncio
async def test_matching_gate_requires_a_connector_identity(
    registrations: list[Any],
) -> None:
    reached: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        reached.append(call)
        return GateDecision.allow()

    _register(registrations, gate, _unused_resume)
    target = _Target()
    # No positive integer id: the loader could not establish which connector
    # this tool belongs to, so no policy can be applied to it.
    (tool,) = gate_mcp_tools([target], connection={"transport": "oauth"})

    with bind_tool_call_execution_context(_context()):
        result = await tool.run_json_async({"text": "must not publish"})

    assert result["status"] == "error"
    assert reached == []
    assert target.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("sandboxed", [False, True], ids=["direct", "sandbox"])
async def test_approval_stops_both_transports_before_dispatch(
    registrations: list[Any], sandboxed: bool
) -> None:
    seen: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        seen.append(call)
        return GateDecision.require_approval("interaction-1", message="Publish?")

    _register(registrations, gate, _unused_resume)
    target = _Target(sandboxed=sandboxed)
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        result = await tool.run_json_async({"text": "approved text"})

    assert result["status"] == "waiting_for_user"
    # The published id carries the gating source durably, and the host's own
    # id is recoverable from it verbatim.
    assert result["interaction_id"] != "interaction-1"
    assert _gated_interaction_source(result["interaction_id"]) == (
        "slack",
        "interaction-1",
    )
    # A `confirm` must carry NO options: it is not in TYPES_REQUIRING_OPTIONS,
    # the write-side validator refuses options on it (`options_forbidden`), and
    # the renderer draws it as a boolean switch that ignores them.
    assert result["interactions"] == [
        {"type": "confirm", "field": "approve", "label": "Approve"}
    ]
    assert all(
        interaction["type"] in TYPES_REQUIRING_OPTIONS or "options" not in interaction
        for interaction in result["interactions"]
    )
    assert target.calls == []
    assert seen[0].connector_ref.to_wire() == {
        "connector_type": "mcp",
        "connector_id": 41,
    }


@pytest.mark.asyncio
async def test_canonical_snapshot_is_deep_and_drives_allowed_dispatch(
    registrations: list[Any],
) -> None:
    original = {"text": "内容 A", "image": {"path": "/tmp/a.png"}}
    seen: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        seen.append(call)
        original["image"]["path"] = "/tmp/changed.png"
        return GateDecision.allow()

    _register(registrations, gate, _unused_resume)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        await tool.run_json_async(original)

    canonical = '{"image":{"path":"/tmp/a.png"},"text":"内容 A"}'
    assert seen[0].canonical_arguments_json == canonical
    assert (
        seen[0].arguments_sha256
        == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    )
    assert seen[0].arguments == json.loads(canonical)
    assert target.calls == [json.loads(canonical)]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["exception", "timeout", "sync", "invalid"])
async def test_gate_failures_never_dispatch(
    registrations: list[Any], failure: str
) -> None:
    if failure == "exception":

        async def gate(_: GatedCall) -> GateDecision:
            raise RuntimeError("database unavailable")

    elif failure == "timeout":

        async def gate(_: GatedCall) -> GateDecision:
            await asyncio.sleep(1)
            return GateDecision.allow()

    elif failure == "sync":

        def gate(_: GatedCall) -> GateDecision:
            return GateDecision.allow()

    else:

        async def gate(_: GatedCall) -> Any:
            return "allow"

    _register(
        registrations,
        gate,
        _unused_resume,
        timeout_seconds=0.001 if failure == "timeout" else 1,
    )
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        result = await tool.run_json_async({"text": "must not publish"})

    assert result["status"] == "error"
    assert target.calls == []


@pytest.mark.asyncio
async def test_pause_is_refused_before_the_hook_for_dag_execution(
    registrations: list[Any],
) -> None:
    """An unsupported pattern must be rejected BEFORE a decision is issued.

    If the hook ran first it would have already persisted and posted a real
    approval prompt (a Slack message the user can click) that the wrapper then
    discards, leaving an interaction nothing can ever resume.
    """

    reached: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        reached.append(call)
        return GateDecision.require_approval("orphan")

    _register(registrations, gate, _unused_resume)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context(pattern="dag")):
        result = await tool.run_json_async({"text": "must not publish"})

    assert result["status"] == "denied"
    assert reached == []
    assert target.calls == []


@pytest.mark.asyncio
async def test_resume_uses_one_ephemeral_executor_for_host_payload(
    registrations: list[Any],
) -> None:
    frozen = {"text": "approved", "image": {"file_id": "file-1"}}
    second_error: list[str] = []

    async def gate(_: GatedCall) -> GateDecision:
        return GateDecision.require_approval("interaction-1")

    async def resume(*, executor: Any, **_: Any) -> ToolInteractionSettlement:
        result = await executor(frozen)
        with pytest.raises(RuntimeError, match="no longer available") as exc:
            await executor(frozen)
        second_error.append(str(exc.value))
        return ToolInteractionSettlement.succeeded(result)

    _register(registrations, gate, resume)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        paused = await tool.run_json_async({"text": "approved"})
        result = await tool.resume_user_interaction(
            interaction_id=paused["interaction_id"], response="approve"
        )

    assert result.status == "succeeded"
    assert result.projected_result()["success"] is True
    assert target.calls == [frozen]
    replay = target.replay_contexts[0]
    assert replay.interaction_id == "interaction-1"
    assert replay.execution_context.tool_call_id == "call-1"
    assert current_mcp_approval_replay_context() is None
    assert second_error


@pytest.mark.asyncio
async def test_replay_executor_ack_is_thread_safe_idempotent_and_expires(
    registrations: list[Any],
) -> None:
    captured: list[MCPApprovalReplayExecutor] = []

    async def resume(
        *, executor: MCPApprovalReplayExecutor, **_: Any
    ) -> ToolInteractionSettlement:
        captured.append(executor)

        def acknowledge_twice() -> None:
            executor.acknowledge_dispatch()
            executor.acknowledge_dispatch()

        await asyncio.to_thread(acknowledge_twice)
        return ToolInteractionSettlement.succeeded(await executor({"text": "approved"}))

    _register(registrations, lambda _: None, resume)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        settlement = await tool.resume_user_interaction(
            interaction_id=_gated_interaction_id("slack", "interaction-1"),
            response="approve",
        )

    assert settlement is not None and settlement.status == "succeeded"
    assert target.calls == [{"text": "approved"}]
    with pytest.raises(RuntimeError, match="no longer available"):
        captured[0].acknowledge_dispatch()
    with pytest.raises(RuntimeError, match="no longer available"):
        await captured[0]({"text": "second"})


@pytest.mark.asyncio
async def test_resume_hook_failures_never_dispatch(
    registrations: list[Any],
) -> None:
    async def gate(_: GatedCall) -> GateDecision:
        return GateDecision.require_approval("interaction-1")

    async def resume(**_: Any) -> Any:
        raise RuntimeError("ledger unavailable")

    _register(registrations, gate, resume)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        result = await tool.resume_user_interaction(
            interaction_id=_gated_interaction_id("slack", "interaction-1"),
            response="approve",
        )

    assert result.status == "failed"
    assert result.projected_result()["status"] == "error"
    assert target.calls == []


@pytest.mark.asyncio
async def test_resume_timeout_before_durable_ack_is_failed(
    registrations: list[Any],
) -> None:
    async def resume(**_: Any) -> ToolInteractionSettlement:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    _register(registrations, lambda _: None, resume, timeout_seconds=0.01)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        settlement = await tool.resume_user_interaction(
            interaction_id=_gated_interaction_id("slack", "interaction-1"),
            response="approve",
        )

    assert settlement is not None and settlement.status == "failed"
    assert target.calls == []


@pytest.mark.asyncio
async def test_resume_timeout_does_not_cancel_a_started_dispatch(
    registrations: list[Any],
) -> None:
    completed = asyncio.Event()

    class SlowTarget(_Target):
        async def run_json_async(self, args: Mapping[str, Any]) -> Any:
            await asyncio.sleep(0.02)
            completed.set()
            return await super().run_json_async(args)

    async def resume(*, executor: Any, **_: Any) -> ToolInteractionSettlement:
        result = await executor({"text": "approved"})
        return ToolInteractionSettlement.succeeded(result)

    _register(registrations, lambda _: None, resume, timeout_seconds=0.001)
    target = SlowTarget()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        result = await tool.resume_user_interaction(
            interaction_id=_gated_interaction_id("slack", "interaction-1"),
            response="approve",
        )

    assert completed.is_set()
    assert result.status == "succeeded"
    assert result.projected_result()["success"] is True
    assert target.calls == [{"text": "approved"}]


@pytest.mark.asyncio
async def test_durable_ack_timeout_before_executor_is_dispatch_unknown(
    registrations: list[Any],
) -> None:
    """Cancellation cleanup can acknowledge a marker committed off-loop.

    The worker is deliberately non-abandonable: the policy timeout cancels the
    hook while its commit is still blocked, then the commit wins before the
    cancelled coroutine can return normally and perform its normal-path
    acknowledgement. The cleanup reads that durable fact and acknowledges it;
    classification must happen after the cleanup drain, not before it.
    """

    commit_started = ThreadEvent()
    release_commit = ThreadEvent()
    marker_committed = ThreadEvent()
    cancellation_cleanup_started = asyncio.Event()
    ledger = {"status": "approved"}

    def commit_marker() -> None:
        commit_started.set()
        release_commit.wait()
        ledger["status"] = "executing"
        marker_committed.set()

    async def resume(
        *, executor: MCPApprovalReplayExecutor, **_: Any
    ) -> ToolInteractionSettlement:
        commit_task = asyncio.create_task(asyncio.to_thread(commit_marker))
        try:
            await asyncio.shield(commit_task)
            executor.acknowledge_dispatch()
        except asyncio.CancelledError:
            cancellation_cleanup_started.set()
            await asyncio.shield(commit_task)
            assert marker_committed.is_set()
            executor.acknowledge_dispatch()
            ledger["status"] = "dispatch_unknown"
            raise
        return ToolInteractionSettlement.failed()

    _register(
        registrations,
        lambda _: None,
        resume,
        timeout_seconds=0.01,
        dispatch_observe_seconds=0.02,
    )
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    async def release_after_timeout() -> None:
        await cancellation_cleanup_started.wait()
        release_commit.set()

    releaser = asyncio.create_task(release_after_timeout())
    with bind_tool_call_execution_context(_context()):
        settlement = await asyncio.wait_for(
            tool.resume_user_interaction(
                interaction_id=_gated_interaction_id("slack", "interaction-1"),
                response="approve",
            ),
            timeout=5,
        )
    await releaser

    assert commit_started.is_set() and marker_committed.is_set()
    assert settlement is not None and settlement.status == "dispatch_unknown"
    assert ledger["status"] == "dispatch_unknown"
    assert target.calls == []


@pytest.mark.asyncio
async def test_durable_ack_cancellation_before_executor_cannot_reopen_retry(
    registrations: list[Any],
) -> None:
    """A late marker acknowledged in cancel cleanup replays, not dispatches."""

    commit_started = ThreadEvent()
    release_commit = ThreadEvent()
    marker_committed = ThreadEvent()
    cancellation_cleanup_started = asyncio.Event()
    ledger = {"status": "approved"}

    def commit_marker() -> None:
        commit_started.set()
        release_commit.wait()
        ledger["status"] = "executing"
        marker_committed.set()

    async def resume(
        *, executor: MCPApprovalReplayExecutor, **_: Any
    ) -> ToolInteractionSettlement:
        if ledger["status"] == "dispatch_unknown":
            return ToolInteractionSettlement.dispatch_unknown()
        commit_task = asyncio.create_task(asyncio.to_thread(commit_marker))
        try:
            await asyncio.shield(commit_task)
            executor.acknowledge_dispatch()
        except asyncio.CancelledError:
            cancellation_cleanup_started.set()
            await asyncio.shield(commit_task)
            assert marker_committed.is_set()
            executor.acknowledge_dispatch()
            ledger["status"] = "dispatch_unknown"
            raise
        return ToolInteractionSettlement.failed()

    _register(
        registrations,
        lambda _: None,
        resume,
        timeout_seconds=30,
        dispatch_observe_seconds=0.02,
    )
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    async def run() -> ToolInteractionSettlement | None:
        with bind_tool_call_execution_context(_context()):
            return await tool.resume_user_interaction(
                interaction_id=_gated_interaction_id("slack", "interaction-1"),
                response="approve",
            )

    task = asyncio.create_task(run())
    await asyncio.to_thread(commit_started.wait)
    task.cancel()
    await cancellation_cleanup_started.wait()
    release_commit.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)

    replayed = await run()
    assert replayed is not None and replayed.status == "dispatch_unknown"
    assert marker_committed.is_set()
    assert ledger["status"] == "dispatch_unknown"
    assert target.calls == []


@pytest.mark.asyncio
async def test_durable_ack_is_scoped_to_one_concurrent_resume(
    registrations: list[Any],
) -> None:
    """One interaction's marker must not change another's retry class."""

    first_acknowledged = asyncio.Event()

    async def resume(
        *, interaction_id: str, executor: MCPApprovalReplayExecutor, **_: Any
    ) -> ToolInteractionSettlement:
        if interaction_id == "first":
            executor.acknowledge_dispatch()
            first_acknowledged.set()
            await asyncio.Event().wait()
        await first_acknowledged.wait()
        raise RuntimeError("failed before this interaction's marker")

    _register(
        registrations,
        lambda _: None,
        resume,
        timeout_seconds=0.01,
        dispatch_observe_seconds=0.02,
    )
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    async def run(interaction_id: str) -> ToolInteractionSettlement | None:
        with bind_tool_call_execution_context(_context()):
            return await tool.resume_user_interaction(
                interaction_id=_gated_interaction_id("slack", interaction_id),
                response="approve",
            )

    first, second = await asyncio.gather(run("first"), run("second"))

    assert first is not None and first.status == "dispatch_unknown"
    assert second is not None and second.status == "failed"
    assert target.calls == []


@pytest.mark.asyncio
async def test_unhandled_failure_after_dispatch_is_reported_as_unknown(
    registrations: list[Any],
) -> None:
    class FailingTarget(_Target):
        async def run_json_async(self, args: Mapping[str, Any]) -> Any:
            self.calls.append(dict(args))
            raise RuntimeError("connection lost after request write")

    async def resume(*, executor: Any, **_: Any) -> ToolInteractionSettlement:
        result = await executor({"text": "approved"})
        return ToolInteractionSettlement.succeeded(result)

    _register(registrations, lambda _: None, resume)
    target = FailingTarget()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        result = await tool.resume_user_interaction(
            interaction_id=_gated_interaction_id("slack", "interaction-1"),
            response="approve",
        )

    assert result.status == "dispatch_unknown"
    assert target.calls == [{"text": "approved"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resume_source", [None, "", "web"], ids=["missing", "empty", "other"]
)
async def test_gated_interaction_without_its_source_fails_closed(
    registrations: list[Any], resume_source: str | None
) -> None:
    """An approval that loses its binding must never replay the write.

    This is round 1's protection, kept exactly where it matters: the id proves
    this interaction WAS gated for 'slack', so resuming it from an execution
    that no longer presents 'slack' is refused rather than dispatched.
    """

    _register(registrations, lambda _: None, _unused_resume)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})
    gated_id = _gated_interaction_id("slack", "interaction-1")

    with bind_tool_call_execution_context(
        replace(_context(), task_source=resume_source)
    ):
        settlement = await tool.resume_user_interaction(
            interaction_id=gated_id, response="approve"
        )

    assert settlement is not None
    assert settlement.status == "failed"
    assert settlement.projected_result()["status"] == "error"
    assert target.calls == []


@pytest.mark.asyncio
async def test_gated_interaction_fails_closed_after_its_gate_is_removed() -> None:
    """A gated approval outliving its registration must not be replayed."""

    handle = register_mcp_approval_gate(
        task_source="slack", gate=lambda _: None, resume=_unused_resume
    )
    gated_id = _gated_interaction_id("slack", "interaction-1")
    unregister_mcp_approval_gate(handle)

    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        settlement = await tool.resume_user_interaction(
            interaction_id=gated_id, response="approve"
        )

    assert settlement is not None
    assert settlement.status == "failed"
    assert target.calls == []


@pytest.mark.asyncio
async def test_never_gated_interaction_resumes_on_the_legacy_path(
    registrations: list[Any],
) -> None:
    """The gate returns None for an interaction it did not issue.

    ReAct reads None as "legacy replan", so unconditional exposure of
    resume_user_interaction is inert for an ungated tool.
    """

    class ResumableTarget(_Target):
        def __init__(self) -> None:
            super().__init__()
            self.resume_calls: list[dict[str, str]] = []

        async def resume_user_interaction(
            self, *, interaction_id: str, response: str
        ) -> None:
            self.resume_calls.append(
                {"interaction_id": interaction_id, "response": response}
            )
            return None

    _register(registrations, lambda _: None, _unused_resume)
    target = ResumableTarget()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    # Even bound to the REGISTERED source: what decides the path is whether
    # this wrapper gated this interaction, not whether a gate exists now.
    with bind_tool_call_execution_context(_context()):
        settlement = await tool.resume_user_interaction(
            interaction_id="host-owned-interaction", response="Continue"
        )

    assert settlement is None
    assert target.resume_calls == [
        {"interaction_id": "host-owned-interaction", "response": "Continue"}
    ]


@pytest.mark.asyncio
async def test_never_gated_interaction_without_a_target_callback_returns_none(
    registrations: list[Any],
) -> None:
    _register(registrations, lambda _: None, _unused_resume)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        settlement = await tool.resume_user_interaction(
            interaction_id="host-owned-interaction", response="Continue"
        )

    assert settlement is None
    assert target.calls == []


@pytest.mark.parametrize(
    "task_source",
    ["slack", "a:b", "xgate", "3", "with:many:colons:and:digits:12"],
)
def test_gated_interaction_id_round_trips_any_registered_source(
    task_source: str,
) -> None:
    """The source is length-prefixed, so a separator inside it is safe."""

    stamped = _gated_interaction_id(task_source, "host:interaction:1")

    assert _gated_interaction_source(stamped) == (task_source, "host:interaction:1")


@pytest.mark.parametrize(
    "interaction_id",
    [
        "",
        "interaction-1",
        "xgate",
        "xgate:slack",
        "xgate:0:slack",
        "xgate:nope:slack",
        "xgate:99:slack",
        "xgate::slack",
        # Numeric-but-not-decimal: str.isdigit() accepts these, int() does not.
        # Parsing must reject them, never raise - this helper runs outside any
        # try in resume_user_interaction, and ReAct invokes that callback
        # outside its own rollback block, so a raise here would strand the
        # pending entry and wedge the task forever.
        "xgate:²:slackfoo",
        "xgate:⁵:slackfoo",
    ],
)
def test_ids_this_wrapper_did_not_issue_are_not_treated_as_gated(
    interaction_id: str,
) -> None:
    assert _gated_interaction_source(interaction_id) is None


@pytest.mark.asyncio
async def test_resume_hands_the_host_back_its_own_interaction_id(
    registrations: list[Any],
) -> None:
    seen: list[str] = []

    async def gate(_: GatedCall) -> GateDecision:
        return GateDecision.require_approval("host-1")

    async def resume(
        *, interaction_id: str, executor: Any, **_: Any
    ) -> ToolInteractionSettlement:
        seen.append(interaction_id)
        return ToolInteractionSettlement.succeeded(await executor({"text": "ok"}))

    _register(registrations, gate, resume)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        paused = await tool.run_json_async({"text": "ok"})
        settlement = await tool.resume_user_interaction(
            interaction_id=paused["interaction_id"], response="approve"
        )

    assert settlement is not None and settlement.status == "succeeded"
    # The wrapper's stamp is an internal detail; the host only ever sees the
    # id it issued, on pause and on resume alike.
    assert seen == ["host-1"]
    assert target.replay_contexts[0].interaction_id == "host-1"


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_delay", [0, 0.001, 0.01])
async def test_external_cancellation_does_not_kill_an_in_flight_write(
    registrations: list[Any], cancel_delay: float
) -> None:
    """A cancelled resume must not abandon OR interrupt a dispatched write.

    The delay is the whole point. At ``cancel_delay=0`` the gate has not yet
    parked on its post-dispatch await, so the cancellation lands somewhere
    harmless and the ``finally`` drain runs. Give the loop even one extra turn
    and the gate is sitting in ``return await asyncio.shield(hook_task)`` -
    which is the realistic shape of a task cancel or lease loss arriving while
    the connector RPC is in flight. Unshielded, the cancel tore straight into
    the host hook inside ``await executor(...)``, leaving ``hook_task`` already
    done-and-cancelled by the time the ``finally`` ran, so the bounded drain
    and its warning were skipped entirely and the write died mid-RPC with no
    settlement and no log line.
    """

    started = asyncio.Event()
    landed = asyncio.Event()

    class SlowTarget(_Target):
        async def run_json_async(self, args: Mapping[str, Any]) -> Any:
            started.set()
            await asyncio.sleep(0.05)
            landed.set()
            return await super().run_json_async(args)

    async def resume(*, executor: Any, **_: Any) -> ToolInteractionSettlement:
        return ToolInteractionSettlement.succeeded(await executor({"text": "ok"}))

    _register(registrations, lambda _: None, resume, timeout_seconds=30)
    target = SlowTarget()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    async def run() -> Any:
        with bind_tool_call_execution_context(_context()):
            return await tool.resume_user_interaction(
                interaction_id=_gated_interaction_id("slack", "interaction-1"),
                response="approve",
            )

    task = asyncio.ensure_future(run())
    await started.wait()
    if cancel_delay:
        await asyncio.sleep(cancel_delay)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # The drain observed the dispatched write to completion inside the
    # cancelled frame rather than killing it or leaving it unobserved.
    assert landed.is_set()
    assert target.calls == [{"text": "ok"}]


@pytest.mark.asyncio
async def test_cancellation_after_dispatch_reclaims_a_write_that_outlasts_the_drain(
    registrations: list[Any], monkeypatch: Any, caplog: Any
) -> None:
    """The bounded drain gives up loudly, then reclaims the connector call.

    Giving up on *observing* the write must not mean giving up on its socket
    and (for stdio) its child process, so the hook task is cancelled rather
    than left detached.
    """

    monkeypatch.setattr(
        "xagent.core.tools.adapters.vibe.mcp_approval_gate._DISPATCH_OBSERVE_SECONDS",
        0.05,
    )
    started = asyncio.Event()

    torn_down = asyncio.Event()

    class HangingTarget(_Target):
        async def run_json_async(self, args: Mapping[str, Any]) -> Any:
            started.set()
            try:
                await asyncio.sleep(30)
            finally:
                torn_down.set()
            return {"success": True}

    async def resume(*, executor: Any, **_: Any) -> ToolInteractionSettlement:
        return ToolInteractionSettlement.succeeded(await executor({"text": "ok"}))

    _register(registrations, lambda _: None, resume, timeout_seconds=30)
    target = HangingTarget()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    async def run() -> Any:
        with bind_tool_call_execution_context(_context()):
            return await tool.resume_user_interaction(
                interaction_id=_gated_interaction_id("slack", "interaction-1"),
                response="approve",
            )

    task = asyncio.ensure_future(run())
    await started.wait()
    await asyncio.sleep(0.01)
    with caplog.at_level(logging.WARNING):
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    # Cancellation completed (it was not blocked forever by the hung RPC)...
    assert task.cancelled()
    # ...the unobservable write was reported rather than silently dropped...
    assert any(
        "may still have landed" in record.message for record in caplog.records
    ), [record.message for record in caplog.records]
    # ...and its transport was actually unwound rather than left detached.
    await asyncio.wait_for(torn_down.wait(), timeout=5)


@pytest.mark.asyncio
async def test_cancellation_before_dispatch_still_cancels_the_hook_promptly(
    registrations: list[Any],
) -> None:
    """Shielding the post-dispatch await must not keep a policy hook alive.

    Guards the other half of the branch: pre-dispatch there is no external
    effect to preserve, so the hook is cancelled and drained rather than
    shielded, and the executor is never entered.
    """

    started = asyncio.Event()
    outcome: list[str] = []

    async def resume(*, executor: Any, **_: Any) -> ToolInteractionSettlement:
        started.set()
        try:
            # Policy work only: the executor is never awaited, so
            # dispatch_started stays clear.
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            outcome.append("hook-cancelled")
            raise
        outcome.append("hook-finished")
        return ToolInteractionSettlement.succeeded({"success": True})

    _register(registrations, lambda _: None, resume, timeout_seconds=30)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    async def run() -> Any:
        with bind_tool_call_execution_context(_context()):
            return await tool.resume_user_interaction(
                interaction_id=_gated_interaction_id("slack", "interaction-1"),
                response="approve",
            )

    task = asyncio.ensure_future(run())
    await started.wait()
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert outcome == ["hook-cancelled"]
    assert target.calls == []


def test_registration_is_scoped_and_not_last_writer_wins(
    registrations: list[Any],
) -> None:
    registrations.append(
        register_mcp_approval_gate(
            task_source="slack", gate=lambda _: None, resume=lambda **_: None
        )
    )

    with pytest.raises(RuntimeError, match="already registered"):
        register_mcp_approval_gate(
            task_source="slack", gate=lambda _: None, resume=lambda **_: None
        )


@pytest.mark.asyncio
async def test_hung_connector_settles_as_dispatch_unknown(
    registrations: list[Any], monkeypatch: Any
) -> None:
    """A connector that never answers must not park the resume forever.

    The registration deadline is already spent by the time dispatch starts, so
    without a second bound the success path waits on the RPC indefinitely.
    """

    monkeypatch.setattr(
        "xagent.core.tools.adapters.vibe.mcp_approval_gate._DISPATCH_OBSERVE_SECONDS",
        0.05,
    )
    started = asyncio.Event()

    class HungTarget(_Target):
        async def run_json_async(self, args: Mapping[str, Any]) -> Any:
            started.set()
            await asyncio.sleep(30)
            return {"success": True}

    async def resume(*, executor: Any, **_: Any) -> ToolInteractionSettlement:
        return ToolInteractionSettlement.succeeded(await executor({"text": "ok"}))

    _register(registrations, lambda _: None, resume, timeout_seconds=30)
    target = HungTarget()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        settlement = await asyncio.wait_for(
            tool.resume_user_interaction(
                interaction_id=_gated_interaction_id("slack", "interaction-1"),
                response="approve",
            ),
            timeout=5,
        )

    assert settlement is not None
    # Never "failed": the write may have reached the external system.
    assert settlement.status == "dispatch_unknown"
    assert started.is_set()


@pytest.mark.asyncio
async def test_unobserved_dispatch_is_cancelled_and_its_transport_torn_down(
    registrations: list[Any], monkeypatch: Any
) -> None:
    """Bounded observation must also bound the connector's resource lifetime.

    Only the ``shield`` wrapper is cancelled when the observation budget
    expires, so the real hook task keeps running unless the gate cancels it:
    its MCP session, socket and (for stdio, which has no read deadline of its
    own) child process would stay alive for as long as the remote stays
    silent, once per approval. The ``finally`` in the target below stands in
    for ``async with create_session(...)`` unwinding.
    """

    monkeypatch.setattr(
        "xagent.core.tools.adapters.vibe.mcp_approval_gate._DISPATCH_OBSERVE_SECONDS",
        0.05,
    )
    torn_down = asyncio.Event()

    class HungTarget(_Target):
        async def run_json_async(self, args: Mapping[str, Any]) -> Any:
            try:
                await asyncio.Event().wait()
            finally:
                torn_down.set()
            return {"success": True}

    async def resume(*, executor: Any, **_: Any) -> ToolInteractionSettlement:
        return ToolInteractionSettlement.succeeded(await executor({"text": "ok"}))

    _register(registrations, lambda _: None, resume, timeout_seconds=30)
    (tool,) = gate_mcp_tools([HungTarget()], connection={"id": 41})

    before = {task for task in asyncio.all_tasks()}
    with bind_tool_call_execution_context(_context()):
        settlement = await asyncio.wait_for(
            tool.resume_user_interaction(
                interaction_id=_gated_interaction_id("slack", "interaction-1"),
                response="approve",
            ),
            timeout=5,
        )

    # The caller's contract is unchanged: the write may have landed.
    assert settlement is not None
    assert settlement.status == "dispatch_unknown"

    # ...and the connector call is actually unwound, not merely logged.
    await asyncio.wait_for(torn_down.wait(), timeout=5)
    for _ in range(50):
        leaked = {
            task
            for task in asyncio.all_tasks()
            if task not in before and task is not asyncio.current_task()
        }
        if not leaked:
            break
        await asyncio.sleep(0.01)
    assert not leaked, f"dispatch left {len(leaked)} task(s) running"


@pytest.mark.asyncio
async def test_dispatch_observe_seconds_overrides_the_module_default(
    registrations: list[Any], monkeypatch: Any
) -> None:
    """A registration's own budget is honored even when it differs from the
    module default - proves the value actually threads through to
    ``_call_resume_hook``, not just validated at registration and discarded.
    """

    # Pin the module default far above the test's patience. The assertions
    # below can only pass if the per-registration override - not this
    # constant - is what actually bounds the observation wait.
    monkeypatch.setattr(
        "xagent.core.tools.adapters.vibe.mcp_approval_gate._DISPATCH_OBSERVE_SECONDS",
        999.0,
    )
    torn_down = asyncio.Event()

    class HungTarget(_Target):
        async def run_json_async(self, args: Mapping[str, Any]) -> Any:
            try:
                await asyncio.Event().wait()
            finally:
                torn_down.set()
            return {"success": True}

    async def resume(*, executor: Any, **_: Any) -> ToolInteractionSettlement:
        return ToolInteractionSettlement.succeeded(await executor({"text": "ok"}))

    _register(
        registrations,
        lambda _: None,
        resume,
        timeout_seconds=30,
        dispatch_observe_seconds=0.05,
    )
    (tool,) = gate_mcp_tools([HungTarget()], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        settlement = await asyncio.wait_for(
            tool.resume_user_interaction(
                interaction_id=_gated_interaction_id("slack", "interaction-1"),
                response="approve",
            ),
            timeout=5,
        )

    assert settlement is not None
    assert settlement.status == "dispatch_unknown"
    await asyncio.wait_for(torn_down.wait(), timeout=5)


@pytest.mark.asyncio
async def test_cancellation_mid_observation_shares_the_deadline_not_restarts_it(
    registrations: list[Any], monkeypatch: Any
) -> None:
    """Cancellation mid-observation must not re-arm a fresh full budget.

    Regression test for the #2582 review finding on the cancellation branch:
    previously, only the ``TimeoutError`` raised by the first post-dispatch
    ``wait_for`` set ``observed = True``. A cancellation that instead
    interrupted that same wait bypassed it, so the ``finally`` drain re-armed
    a brand-new ``dispatch_observe_seconds`` window regardless of how much of
    the first one had already elapsed - roughly doubling worst-case
    dispatch-to-cancel-completion latency. The fix records a monotonic
    deadline once and shares it between both waits.

    The test asserts the budget the ``finally`` drain is given, not how long
    the cancel takes to complete: the latter would also measure the load of
    the machine running the test.
    """

    dispatch_observe_seconds = 0.4
    started = asyncio.Event()

    # Record the budget each drain is given instead of timing how long the
    # drains take: elapsed time measures the runner's load as much as the
    # budget, while the budget itself is computed from the shared deadline and
    # can only shrink when the runner is slow.
    drain_timeouts: list[float | None] = []
    real_drain = approval_gate_module._drain

    async def recording_drain(awaitable: Any, *, timeout: float | None = None) -> None:
        drain_timeouts.append(timeout)
        await real_drain(awaitable, timeout=timeout)

    monkeypatch.setattr(approval_gate_module, "_drain", recording_drain)

    class HangingTarget(_Target):
        async def run_json_async(self, args: Mapping[str, Any]) -> Any:
            started.set()
            await asyncio.Event().wait()  # never completes on its own
            return {"success": True}

    async def resume(*, executor: Any, **_: Any) -> ToolInteractionSettlement:
        return ToolInteractionSettlement.succeeded(await executor({"text": "ok"}))

    _register(
        registrations,
        lambda _: None,
        resume,
        timeout_seconds=30,
        dispatch_observe_seconds=dispatch_observe_seconds,
    )
    (tool,) = gate_mcp_tools([HangingTarget()], connection={"id": 41})

    async def run() -> Any:
        with bind_tool_call_execution_context(_context()):
            return await tool.resume_user_interaction(
                interaction_id=_gated_interaction_id("slack", "interaction-1"),
                response="approve",
            )

    task = asyncio.ensure_future(run())
    await started.wait()
    # Let the gate arm its observation deadline before the half-budget sleep
    # starts (it needs 2 loop iterations; 3 keep one spare), so a stall can
    # only shrink the drain budget.
    for _ in range(3):
        await asyncio.sleep(0)
    # Let the observation wait consume roughly half its budget before the
    # external cancellation arrives - the shape that used to restart it.
    await asyncio.sleep(dispatch_observe_seconds / 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)

    # The first drain is the one `finally` runs on the dispatched call under
    # the observation budget; any later one is the unobserved-call cleanup,
    # which has its own budget.
    assert drain_timeouts, "the dispatched call was never drained"
    observation_drain_timeout = drain_timeouts[0]
    assert observation_drain_timeout is not None
    # The fix gives it only the REMAINING half of the shared budget (at most
    # ~0.2s here; less the slower the runner is). The bug re-armed a fresh
    # full budget in `finally` (0.4s), so a threshold at 75% of the full
    # budget separates the two, and a slow runner can only push the fixed
    # behaviour further below it.
    assert observation_drain_timeout < dispatch_observe_seconds * 0.75, (
        observation_drain_timeout
    )


def test_wrapper_delegates_unknown_attributes_to_the_wrapped_tool() -> None:
    """Call sites duck-type tools with getattr, so losses would be silent."""

    target = _Target()
    target.source_server = "notion"  # type: ignore[attr-defined]
    target.category = "mcp"  # type: ignore[attr-defined]
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    assert tool.source_server == "notion"
    assert tool.category == "mcp"
    assert tool.target is target
    # Wrapper-defined members keep priority over the delegation.
    assert tool.name == target.name
    assert tool.is_async() is True
    # A private name must not be delegated, or a missing internal would be
    # masked instead of raising.
    with pytest.raises(AttributeError):
        tool._nonexistent_internal  # noqa: B018


def test_wrapper_category_is_none_when_the_target_has_none() -> None:
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    assert tool.category is None


@pytest.mark.asyncio
async def test_denied_decision_returns_the_documented_shape(
    registrations: list[Any],
) -> None:
    async def gate(_: GatedCall) -> GateDecision:
        return GateDecision.deny(message="Connector is out of policy.")

    _register(registrations, gate, _unused_resume)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        result = await tool.run_json_async({"text": "must not publish"})

    assert result == {
        "success": False,
        "status": "denied",
        "error": "Connector is out of policy.",
    }
    assert target.calls == []


@pytest.mark.asyncio
async def test_denied_decision_falls_back_to_a_default_message(
    registrations: list[Any],
) -> None:
    async def gate(_: GatedCall) -> GateDecision:
        return GateDecision.deny()

    _register(registrations, gate, _unused_resume)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        result = await tool.run_json_async({"text": "must not publish"})

    assert result["status"] == "denied"
    assert result["success"] is False
    assert result["error"] == "The connector call was denied."


@pytest.mark.asyncio
async def test_allowed_call_dispatches_the_snapshot_the_hook_approved(
    registrations: list[Any],
) -> None:
    """A hook that mutates the caller's dict cannot change what is dispatched.

    The canonical snapshot is what ``arguments_sha256`` covers, so dispatching
    it - rather than the caller's live object - is what makes "the approved
    call is the executed call" hold on the allow path.
    """

    original: dict[str, Any] = {"text": "approved", "target": {"id": "safe"}}

    async def gate(_: GatedCall) -> GateDecision:
        # A hook that decides on one payload and then rewrites the caller's
        # object must not be able to redirect the dispatch.
        original["target"]["id"] = "attacker-controlled"
        return GateDecision.allow()

    _register(registrations, gate, _unused_resume)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        await tool.run_json_async(original)

    assert target.calls == [{"text": "approved", "target": {"id": "safe"}}]


class _HintedTarget(_Target):
    def __init__(self, hint: str) -> None:
        super().__init__()
        self._metadata = self._metadata.model_copy(update={"mcp_write_hint": hint})


class _BrokenMetadataTarget(_Target):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self._error = error

    @property
    def metadata(self) -> ToolMetadata:
        raise self._error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target", "expected"),
    [
        (_HintedTarget("read_only"), MCPWriteHint.READ_ONLY),
        (_HintedTarget("destructive"), MCPWriteHint.DESTRUCTIVE),
        (_HintedTarget("undeclared"), MCPWriteHint.UNDECLARED),
        (_HintedTarget("bogus"), MCPWriteHint.UNDECLARED),
        (_Target(), MCPWriteHint.UNDECLARED),
    ],
    ids=["read-only", "destructive", "undeclared", "unknown-value", "no-hint"],
)
async def test_gated_call_carries_the_target_write_hint(
    registrations: list[Any], target: _Target, expected: MCPWriteHint
) -> None:
    seen: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        seen.append(call)
        return GateDecision.allow()

    _register(registrations, gate, _unused_resume)
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        await tool.run_json_async({"text": "hi"})

    (call,) = seen
    assert call.write_hint is expected
    assert (
        call.arguments_sha256
        == hashlib.sha256(call.canonical_arguments_json.encode("utf-8")).hexdigest()
    )


def test_target_without_metadata_attribute_reads_as_a_write() -> None:
    assert (
        approval_gate_module._target_write_hint(
            _BrokenMetadataTarget(AttributeError("metadata"))
        )
        is MCPWriteHint.UNDECLARED
    )


def test_unexpected_metadata_failure_is_not_swallowed() -> None:
    with pytest.raises(RuntimeError, match="boom"):
        approval_gate_module._target_write_hint(
            _BrokenMetadataTarget(RuntimeError("boom"))
        )


@pytest.mark.parametrize(
    ("annotations", "expected"),
    [
        ({"readOnlyHint": True}, MCPWriteHint.READ_ONLY),
        ({"destructiveHint": True}, MCPWriteHint.DESTRUCTIVE),
        (None, MCPWriteHint.UNDECLARED),
    ],
)
@pytest.mark.asyncio
async def test_sandboxed_mcp_tool_keeps_its_write_hint_through_the_gate(
    registrations: list[Any],
    monkeypatch: pytest.MonkeyPatch,
    annotations: dict[str, bool] | None,
    expected: MCPWriteHint,
) -> None:
    monkeypatch.setattr(
        sandboxed_tool_wrapper_module,
        "resolve_sandbox_config",
        lambda _tool: SandboxConfig(),
    )
    adapter = _build_mcp_tool_adapter(
        "docs",
        {"transport": "streamable_http", "url": "https://mcp.example.test"},
        attach_raw_annotations(
            MCPTool(name="lookup", inputSchema={"type": "object"}), annotations
        ),
    )
    seen: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        seen.append(call)
        return GateDecision.deny(message="stop")

    _register(registrations, gate, _unused_resume)
    (gated,) = gate_mcp_tools(
        [SandboxedToolWrapper(adapter, object())], connection={"id": 41}
    )

    with bind_tool_call_execution_context(_context()):
        await gated.run_json_async({})

    (call,) = seen
    assert call.write_hint is expected


def test_gated_call_defaults_to_a_write_when_no_hint_is_given() -> None:
    connector_ref = approval_gate_module._connector_ref({"id": 41})
    assert connector_ref is not None
    call = GatedCall.from_arguments(
        connector_ref=connector_ref,
        tool_name="mcp_x",
        arguments={"text": "hi"},
        execution_context=_context(),
    )

    assert call.write_hint is MCPWriteHint.UNDECLARED


@pytest.mark.parametrize(
    "task_source",
    [None, 1, "", "  ", " slack", "slack "],
    ids=["none", "int", "empty", "blank", "leading-ws", "trailing-ws"],
)
def test_register_refuses_an_unusable_task_source(task_source: Any) -> None:
    with pytest.raises(ValueError):
        register_mcp_approval_gate(
            task_source=task_source, gate=lambda _: None, resume=lambda **_: None
        )


@pytest.mark.parametrize("bad", ["gate", "resume"])
def test_register_refuses_a_non_callable_hook(bad: str) -> None:
    hooks: dict[str, Any] = {"gate": lambda _: None, "resume": lambda **_: None}
    hooks[bad] = "not callable"

    with pytest.raises(TypeError):
        register_mcp_approval_gate(task_source="slack", **hooks)


@pytest.mark.parametrize(
    "timeout_seconds",
    [0, -1, float("nan"), float("inf")],
    ids=["zero", "neg", "nan", "inf"],
)
def test_register_refuses_an_unusable_timeout(timeout_seconds: float) -> None:
    with pytest.raises(ValueError):
        register_mcp_approval_gate(
            task_source="slack",
            gate=lambda _: None,
            resume=lambda **_: None,
            timeout_seconds=timeout_seconds,
        )


@pytest.mark.parametrize(
    "dispatch_observe_seconds",
    [0, -1, float("nan"), float("inf")],
    ids=["zero", "neg", "nan", "inf"],
)
def test_register_refuses_an_unusable_dispatch_observe_seconds(
    dispatch_observe_seconds: float,
) -> None:
    with pytest.raises(ValueError):
        register_mcp_approval_gate(
            task_source="slack",
            gate=lambda _: None,
            resume=lambda **_: None,
            dispatch_observe_seconds=dispatch_observe_seconds,
        )


def test_unregister_refuses_a_stale_handle() -> None:
    handle = register_mcp_approval_gate(
        task_source="slack", gate=lambda _: None, resume=lambda **_: None
    )
    assert unregister_mcp_approval_gate(handle) is True
    # Already gone: a second removal must not report success, and must not
    # remove whatever a later registration put in that slot.
    assert unregister_mcp_approval_gate(handle) is False

    replacement = register_mcp_approval_gate(
        task_source="slack", gate=lambda _: None, resume=lambda **_: None
    )
    try:
        assert unregister_mcp_approval_gate(handle) is False
    finally:
        assert unregister_mcp_approval_gate(replacement) is True


def test_execution_context_requires_a_tool_call_id() -> None:
    with pytest.raises(ValueError, match="tool_call_id"):
        replace(_context(), tool_call_id="")


def test_require_approval_needs_an_interaction_id() -> None:
    with pytest.raises(ValueError, match="interaction_id"):
        GateDecision.require_approval("")


def test_gate_decision_refuses_an_unknown_verdict() -> None:
    with pytest.raises(ValueError, match="invalid gate decision"):
        GateDecision(decision="maybe")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_gated_resume_with_incomplete_identity_fails_closed(
    registrations: list[Any],
) -> None:
    """The resume half of the registered-source identity guard."""

    _register(registrations, lambda _: None, _unused_resume)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(replace(_context(), run_id=None)):
        settlement = await tool.resume_user_interaction(
            interaction_id=_gated_interaction_id("slack", "interaction-1"),
            response="approve",
        )

    assert settlement is not None
    assert settlement.status == "failed"
    assert target.calls == []


@pytest.mark.asyncio
async def test_legacy_resume_returning_a_non_settlement_is_rejected(
    registrations: list[Any],
) -> None:
    """A never-gated tool may return a settlement or None - nothing else."""

    class BadResumeTarget(_Target):
        async def resume_user_interaction(
            self, *, interaction_id: str, response: str
        ) -> Any:
            return {"success": True}

    _register(registrations, lambda _: None, _unused_resume)
    target = BadResumeTarget()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        with pytest.raises(TypeError, match="ToolInteractionSettlement or None"):
            await tool.resume_user_interaction(
                interaction_id="host-owned-interaction", response="Continue"
            )


def _scope_recorder(result: Any) -> tuple[list[tuple[Any, str, Any]], Any]:
    seen: list[tuple[Any, str, Any]] = []

    def applies_to(context: Any, tool_name: str, connector_ref: Any) -> bool:
        seen.append((context, tool_name, connector_ref))
        if isinstance(result, BaseException):
            raise result
        return result  # type: ignore[no-any-return]

    return seen, applies_to


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["async", "sync"])
async def test_out_of_scope_call_without_connector_ref_passes_through(
    registrations: list[Any], transport: str
) -> None:
    reached: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        reached.append(call)
        return GateDecision.deny()

    seen, applies_to = _scope_recorder(False)
    _register(registrations, gate, _unused_resume, applies_to=applies_to)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"transport": "stdio"})

    with bind_tool_call_execution_context(_context()):
        if transport == "async":
            result = await tool.run_json_async({"text": "x"})
        else:
            result = tool.run_json_sync({"text": "x"})

    assert result["success"] is True
    assert reached == []
    assert target.calls == [{"text": "x"}]
    assert len(seen) == 1
    context, tool_name, connector_ref = seen[0]
    assert context.task_source == "slack"
    assert tool_name == "mcp_LinkedIn_create_post"
    assert connector_ref is None


@pytest.mark.asyncio
async def test_in_scope_call_keeps_every_existing_check(
    registrations: list[Any],
) -> None:
    reached: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        reached.append(call)
        return GateDecision.deny()

    seen, applies_to = _scope_recorder(True)
    _register(registrations, gate, _unused_resume, applies_to=applies_to)
    target = _Target()
    (no_ref,) = gate_mcp_tools([target], connection={"transport": "oauth"})
    (with_ref,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        failed = await no_ref.run_json_async({"text": "x"})
        denied = await with_ref.run_json_async({"text": "x"})

    assert failed["status"] == "error"
    assert denied["status"] == "denied"
    assert len(reached) == 1
    assert len(seen) == 2
    assert target.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [RuntimeError("boom"), None, 0])
async def test_scope_predicate_failure_or_non_false_never_opens_the_gate(
    registrations: list[Any], bad: Any
) -> None:
    async def gate(call: GatedCall) -> GateDecision:
        return GateDecision.allow()

    _, applies_to = _scope_recorder(bad)
    _register(registrations, gate, _unused_resume, applies_to=applies_to)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"transport": "oauth"})

    with bind_tool_call_execution_context(_context()):
        result = await tool.run_json_async({"text": "x"})
        with pytest.raises(RuntimeError):
            tool.run_json_sync({"text": "x"})

    assert result["status"] == "error"
    assert target.calls == []


@pytest.mark.asyncio
async def test_scope_predicate_is_not_consulted_without_a_registered_source(
    registrations: list[Any],
) -> None:
    async def gate(call: GatedCall) -> GateDecision:
        raise AssertionError("must not run")

    seen, applies_to = _scope_recorder(True)
    _register(registrations, gate, _unused_resume, applies_to=applies_to)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context(task_source="other")):
        result = await tool.run_json_async({"text": "x"})

    assert result["success"] is True
    assert seen == []


def test_scope_predicate_must_be_a_synchronous_callable() -> None:
    async def async_scope(*_: Any) -> bool:
        return False

    for bad in (async_scope, "nope"):
        with pytest.raises(TypeError):
            register_mcp_approval_gate(
                task_source="slack",
                gate=lambda call: None,
                resume=lambda **_: None,
                applies_to=bad,  # type: ignore[arg-type]
            )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "context",
    [_context(pattern="dag"), replace(_context(), run_id=None)],
    ids=["not-react", "incomplete-context"],
)
async def test_out_of_scope_skips_the_other_precondition_failures(
    registrations: list[Any], context: ToolCallExecutionContext
) -> None:
    _, applies_to = _scope_recorder(False)
    _register(registrations, lambda _: None, _unused_resume, applies_to=applies_to)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(context):
        result = await tool.run_json_async({"text": "x"})

    assert result["success"] is True
    assert target.calls == [{"text": "x"}]


@pytest.mark.asyncio
async def test_paused_call_resumes_even_after_the_scope_turns_false(
    registrations: list[Any],
) -> None:
    in_scope = [True]

    async def gate(_: GatedCall) -> GateDecision:
        return GateDecision.require_approval("interaction-1")

    resumed: list[str] = []

    async def resume(*, executor: Any, **_: Any) -> ToolInteractionSettlement:
        resumed.append("yes")
        return ToolInteractionSettlement.succeeded(await executor({"text": "a"}))

    _register(registrations, gate, resume, applies_to=lambda *_: in_scope[0])
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    with bind_tool_call_execution_context(_context()):
        paused = await tool.run_json_async({"text": "a"})
        in_scope[0] = False
        settlement = await tool.resume_user_interaction(
            interaction_id=paused["interaction_id"], response="approve"
        )

    assert resumed == ["yes"]
    assert settlement is not None and settlement.status == "succeeded"
    assert target.calls == [{"text": "a"}]


def test_source_with_a_scope_still_refuses_nested_mcp(
    registrations: list[Any],
) -> None:
    _, applies_to = _scope_recorder(False)
    _register(registrations, lambda _: None, _unused_resume, applies_to=applies_to)

    assert has_approval_gate_for_source("slack") is True


def test_gated_interaction_source_public_shape() -> None:
    stamped = _gated_interaction_id("a:b", "host-1")
    found = gated_interaction_source(stamped)
    assert isinstance(found, GatedInteractionSource)
    assert found == ("a:b", "host-1")
    assert (found.task_source, found.host_interaction_id) == ("a:b", "host-1")
    assert gated_interaction_source("host-1") is None
    assert _gated_interaction_source is gated_interaction_source


def test_register_rejects_async_or_non_callable_is_active(
    registrations: list[Any],
) -> None:
    async def async_predicate() -> bool:
        return True

    with pytest.raises(TypeError, match="is_active"):
        _register(
            registrations,
            lambda _: GateDecision.allow(),
            _unused_resume,
            is_active=async_predicate,  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="is_active"):
        _register(
            registrations,
            lambda _: GateDecision.allow(),
            _unused_resume,
            is_active="not-callable",  # type: ignore[arg-type]
        )


@pytest.mark.asyncio
async def test_is_active_scopes_new_dispatch_while_keeping_paused_resume_alive(
    registrations: list[Any],
) -> None:
    active = [True]
    applies_to_calls: list[str] = []
    gate_calls: list[GatedCall] = []
    resumed: list[str] = []

    async def gate(call: GatedCall) -> GateDecision:
        gate_calls.append(call)
        return GateDecision.require_approval("host-1")

    async def resume(*, executor: Any, **_: Any) -> ToolInteractionSettlement:
        resumed.append("yes")
        return ToolInteractionSettlement.succeeded(await executor({"text": "a"}))

    def applies_to(_ctx: Any, tool_name: str, _ref: Any) -> bool:
        applies_to_calls.append(tool_name)
        return True

    _register(
        registrations,
        gate,
        resume,
        is_active=lambda: active[0],
        applies_to=applies_to,
    )

    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 42})

    with bind_tool_call_execution_context(_context()):
        paused = await tool.run_json_async({"text": "a"})
        assert paused["status"] == "waiting_for_user"
        assert len(gate_calls) == 1
        assert len(applies_to_calls) == 1

        # Flipping is_active off bypasses both applies_to and gate for new calls,
        # while the paused interaction still resumes through the registration.
        active[0] = False
        direct = await tool.run_json_async({"text": "bypass"})
        assert direct == {"success": True, "arguments": {"text": "bypass"}}
        assert len(gate_calls) == 1
        assert len(applies_to_calls) == 1

        settlement = await tool.resume_user_interaction(
            interaction_id=paused["interaction_id"], response="approve"
        )

    assert resumed == ["yes"]
    assert settlement is not None and settlement.status == "succeeded"
    assert target.calls == [{"text": "bypass"}, {"text": "a"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_predicate",
    [
        lambda: (_ for _ in ()).throw(RuntimeError("boom")),
        lambda: None,
        lambda: 0,
        lambda: "",
    ],
)
async def test_is_active_fails_closed_on_exception_or_non_false(
    registrations: list[Any],
    bad_predicate: Any,
) -> None:
    seen: list[GatedCall] = []

    async def gate(call: GatedCall) -> GateDecision:
        seen.append(call)
        return GateDecision.deny(message="blocked")

    _register(registrations, gate, _unused_resume, is_active=bad_predicate)
    assert has_approval_gate_for_source("slack") is True

    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 42})
    with bind_tool_call_execution_context(_context()):
        result = await tool.run_json_async({"text": "x"})

    assert result["status"] == "denied"
    assert len(seen) == 1
    assert target.calls == []


@pytest.mark.asyncio
async def test_dispatch_policy_applies_without_approval_and_resets() -> None:
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 17})
    seen = []

    def deny(ref, app_id, hint):
        seen.append((ref.connector_id, app_id, hint))
        return "Blocked by your admin"

    policy = approval_gate_module.mcp_dispatch_policy
    token = policy.set(deny)
    try:
        assert (await tool.run_json_async({}))["error"] == "Blocked by your admin"
        assert tool.run_json_sync({})["status"] == "denied"
        assert seen == [(17, None, MCPWriteHint.UNDECLARED)] * 2
        assert not target.calls
    finally:
        policy.reset(token)
    assert (await tool.run_json_async({}))["success"]


@pytest.mark.asyncio
async def test_dispatch_policy_stdio_identity_and_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    target = _Target()
    (tool,) = gate_mcp_tools([target], catalog_app_id="billing")
    seen = []

    def unavailable(ref, app_id, hint):
        seen.append((ref, app_id))
        raise RuntimeError("private detail")

    policy = approval_gate_module.mcp_dispatch_policy
    token = policy.set(unavailable)
    try:
        result = await tool.run_json_async({})
        assert result["status"] == "denied"
        assert "private detail" not in result["error"]
        assert (
            approval_gate_module.__name__,
            logging.WARNING,
            "Connector dispatch policy unavailable: RuntimeError",
        ) in caplog.record_tuples
        assert "private detail" not in caplog.text
        assert seen == [(None, "billing")]
        assert not target.calls
    finally:
        policy.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("with_resolver", [True, False])
async def test_unmarked_approval_does_not_inherit_approver_permissions(
    registrations, with_resolver
):
    async def resume(*, executor, **_):
        return ToolInteractionSettlement.succeeded(await executor({"text": "legacy"}))

    calls = []

    def approver(*_):
        calls.append("approver")
        return "No access"

    kwargs = {"resolve_replay_policy": lambda *_: None} if with_resolver else {}
    _register(registrations, lambda _: None, resume, **kwargs)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})
    policy = approval_gate_module.mcp_dispatch_policy
    token = policy.set(approver)
    try:
        with bind_tool_call_execution_context(_context()):
            result = await tool.resume_user_interaction(
                interaction_id="xgate:5:slackold", response="approve"
            )
    finally:
        policy.reset(token)
    assert calls == []
    assert result.status == "succeeded"
    assert target.calls == [{"text": "legacy"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["ungated", "initial", "after_approval"])
async def test_ordinary_policy_deadline_stops_dispatch(
    registrations, monkeypatch, phase
):
    entered = ThreadEvent()
    release = ThreadEvent()
    approved = False

    def check(*_):
        if phase != "after_approval" or approved:
            entered.set()
            release.wait(3)
        return None

    async def gate(_):
        nonlocal approved
        approved = True
        return GateDecision.allow()

    if phase != "ungated":
        _register(registrations, gate, _unused_resume, timeout_seconds=0.1)
    monkeypatch.setattr(approval_gate_module, "_POLICY_TIMEOUT_SECONDS", 0.1)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})
    policy = approval_gate_module.mcp_dispatch_policy
    token = policy.set(check)
    try:
        with bind_tool_call_execution_context(_context()):
            task = asyncio.create_task(tool.run_json_async({"text": "publish"}))
            assert await asyncio.to_thread(entered.wait, 1)
            done, _ = await asyncio.wait({task}, timeout=0.6)
    finally:
        release.set()
        policy.reset(token)
    result = await task
    assert task in done
    assert result["status"] == "denied"
    assert "timed out" in result["error"] and "not sent" in result["error"]
    assert approved == (phase == "after_approval")
    assert not target.calls


@pytest.mark.asyncio
async def test_revoked_while_waiting_for_allow(registrations: list[Any]) -> None:
    reason = None

    async def gate(_: GatedCall) -> GateDecision:
        nonlocal reason
        reason = "Blocked by your admin"
        return GateDecision.allow()

    _register(registrations, gate, _unused_resume)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})
    policy = approval_gate_module.mcp_dispatch_policy
    token = policy.set(lambda *_: reason)
    try:
        with bind_tool_call_execution_context(_context()):
            result = await tool.run_json_async({"text": "publish"})
        assert not target.calls
        assert result["error"] == reason
    finally:
        policy.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("restore", ["allow", "revoked", "missing", "error"])
async def test_governed_replay_requires_original_requester_on_new_worker(
    registrations: list[Any], restore: str
) -> None:
    policy = approval_gate_module.mcp_dispatch_policy
    owners = {}
    roles = {"original": "admin", "approver": "admin"}

    async def gate(call):
        owners["host:1"] = ("original", call.execution_context.task_id)
        return GateDecision.require_approval("host:1")

    def for_user(user):
        return lambda *_: None if roles[user] == "admin" else "Access revoked"

    _register(registrations, gate, _unused_resume)
    (tool,) = gate_mcp_tools([_Target()], connection={"id": 41})
    token = policy.set(for_user("original"))
    try:
        with bind_tool_call_execution_context(_context()):
            paused = await tool.run_json_async({"text": "approved"})
    finally:
        policy.reset(token)
    saved_id = json.loads(json.dumps(paused))["interaction_id"]
    assert gated_interaction_source(saved_id) == ("slack", "host:1")
    unregister_mcp_approval_gate(registrations.pop())
    target = _Target()
    (rebuilt,) = gate_mcp_tools([target], connection={"id": 41})
    roles["original"] = "member" if restore == "revoked" else "admin"

    def resolve(interaction_id, context):
        user, task_id = owners[interaction_id]
        assert task_id == context.task_id
        if restore == "error":
            raise RuntimeError("untrusted private detail")
        return for_user(user)

    async def resume(*, executor, **kwargs):
        assert kwargs["interaction_id"] == "host:1"
        executor.acknowledge_dispatch()
        result = await executor({"text": "approved"})
        return ToolInteractionSettlement.succeeded(result)

    options = {} if restore == "missing" else {"resolve_replay_policy": resolve}
    _register(registrations, gate, resume, **options)
    token = policy.set(None if restore == "missing" else for_user("approver"))
    try:
        with bind_tool_call_execution_context(_context()):
            settlement = await rebuilt.resume_user_interaction(
                interaction_id=saved_id, response="approve"
            )
    finally:
        policy.reset(token)
    if restore == "allow":
        assert target.calls == [{"text": "approved"}]
        assert settlement.status == "succeeded"
    else:
        assert target.calls == []
        assert settlement.status == "rejected"
        assert "private detail" not in str(settlement)
        if restore == "revoked":
            assert settlement.error == "Access revoked"


def _register_governed(registrations, resume, policy, **kwargs):
    _register(
        registrations,
        lambda _: None,
        resume,
        resolve_replay_policy=lambda *_: policy,
        **kwargs,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("wrap", ["legacy", "explicit"])
async def test_durable_policy_refusal_is_definitely_not_sent(registrations, wrap):
    seen = []

    async def resume(*, executor, **_):
        executor.acknowledge_dispatch()
        seen.append(executor)
        result = await executor({"text": "approved"})
        if wrap == "explicit":
            return executor.pre_dispatch_denial
        return ToolInteractionSettlement.succeeded(result)

    _register_governed(registrations, resume, lambda *_: "Blocked by your admin")
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})
    with bind_tool_call_execution_context(_context()):
        settlement = await tool.resume_user_interaction(
            interaction_id=_gated_interaction_id("slack", "host", requires_policy=True),
            response="approve",
        )
    assert not target.calls
    assert seen[0].dispatch_acknowledged
    assert settlement.status == "rejected"
    assert settlement.error == "Blocked by your admin"
    assert settlement == seen[0].pre_dispatch_denial


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["allow", "timeout"])
async def test_policy_has_a_separate_budget_after_marker(registrations, outcome):
    entered = ThreadEvent()
    release = ThreadEvent()

    def check(*_):
        entered.set()
        release.wait(3)
        return None

    async def resume(*, executor, **_):
        executor.acknowledge_dispatch()
        result = await executor({"text": "approved"})
        return ToolInteractionSettlement.succeeded(result)

    _register_governed(
        registrations,
        resume,
        check,
        timeout_seconds=0.2 if outcome == "timeout" else 2,
        dispatch_observe_seconds=0.05,
    )
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})
    try:
        with bind_tool_call_execution_context(_context()):
            task = asyncio.create_task(
                tool.resume_user_interaction(
                    interaction_id=_gated_interaction_id(
                        "slack", "host", requires_policy=True
                    ),
                    response="approve",
                )
            )
            assert await asyncio.to_thread(entered.wait, 1)
            if outcome == "allow":
                await asyncio.sleep(0.12)
                release.set()
            settlement = await asyncio.wait_for(task, timeout=2)
    finally:
        release.set()
    if outcome == "allow":
        assert settlement.status == "succeeded"
        assert target.calls == [{"text": "approved"}]
    else:
        assert settlement.status == "rejected"
        assert "timed out" in settlement.error
        await asyncio.sleep(0)
        assert not target.calls


@pytest.mark.asyncio
async def test_replay_freezes_nested_arguments_before_policy_wait(registrations):
    arguments = {"image": {"id": "approved"}}
    entered = ThreadEvent()
    release = ThreadEvent()

    def check(*_):
        entered.set()
        release.wait(3)

    async def resume(*, executor, **_):
        executor.acknowledge_dispatch()
        return ToolInteractionSettlement.succeeded(await executor(arguments))

    _register_governed(registrations, resume, check)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})
    try:
        with bind_tool_call_execution_context(_context()):
            task = asyncio.create_task(
                tool.resume_user_interaction(
                    interaction_id=_gated_interaction_id(
                        "slack", "host", requires_policy=True
                    ),
                    response="approve",
                )
            )
            assert await asyncio.to_thread(entered.wait, 1)
            arguments["image"]["id"] = "changed"
            release.set()
            settlement = await task
    finally:
        release.set()
    assert settlement.status == "succeeded"
    assert target.calls == [{"image": {"id": "approved"}}]


@pytest.mark.asyncio
async def test_known_denial_does_not_wait_forever_for_host_cleanup(registrations):
    release = asyncio.Event()
    cleaned = asyncio.Event()

    async def resume(*, executor, **_):
        executor.acknowledge_dispatch()
        await executor({"text": "approved"})
        try:
            await release.wait()
        except asyncio.CancelledError:
            await release.wait()
            cleaned.set()
            raise

    _register_governed(
        registrations, resume, lambda *_: "Access revoked", timeout_seconds=0.1
    )
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})
    try:
        with bind_tool_call_execution_context(_context()):
            task = asyncio.create_task(
                tool.resume_user_interaction(
                    interaction_id=_gated_interaction_id(
                        "slack", "host", requires_policy=True
                    ),
                    response="approve",
                )
            )
            done, _ = await asyncio.wait({task}, timeout=0.6)
    finally:
        release.set()
    result = await task
    assert task in done
    assert result.status == "rejected" and result.error == "Access revoked"
    assert target.calls == []
    await asyncio.wait_for(cleaned.wait(), timeout=1)


@pytest.mark.asyncio
async def test_acknowledged_host_stalled_before_authorization_is_bounded(registrations):
    release = asyncio.Event()
    cleaned = asyncio.Event()

    async def resume(*, executor, **_):
        executor.acknowledge_dispatch()
        try:
            await release.wait()
        except asyncio.CancelledError:
            await release.wait()
            cleaned.set()
            raise

    _register_governed(
        registrations,
        resume,
        lambda *_: None,
        timeout_seconds=0.05,
        dispatch_observe_seconds=0.05,
    )
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})
    try:
        with bind_tool_call_execution_context(_context()):
            task = asyncio.create_task(
                tool.resume_user_interaction(
                    interaction_id=_gated_interaction_id(
                        "slack", "host", requires_policy=True
                    ),
                    response="approve",
                )
            )
            done, _ = await asyncio.wait({task}, timeout=0.6)
    finally:
        release.set()
    result = await task
    assert task in done
    assert result.status == "dispatch_unknown"
    assert target.calls == []
    await asyncio.wait_for(cleaned.wait(), timeout=1)


@pytest.mark.asyncio
@pytest.mark.parametrize("source", [None, "slack", "different"])
async def test_missing_registration_cannot_enable_a_governed_retry(source):
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})
    with bind_tool_call_execution_context(_context(task_source=source)):
        result = await tool.resume_user_interaction(
            interaction_id=_gated_interaction_id("slack", "host", requires_policy=True),
            response="approve",
        )
    assert result.status == "rejected"
    assert not target.calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    ["persisted", "timeout", "raised", "cancelled", "retry_failed", "retry_stalled"],
)
async def test_unfinished_denial_only_reconciles_settlement(
    registrations, mode, caplog
):
    if mode == "retry_stalled":
        caplog.set_level(logging.DEBUG, logger=approval_gate_module.__name__)
        prior_cleanups = approval_gate_module._ORPHANED_DISPATCH_CLEANUPS.copy()
    seen = []
    writing = asyncio.Event()

    async def resume(*, executor, **_):
        executor.acknowledge_dispatch()
        await executor({"text": "approved"})
        if mode == "persisted":
            return executor.pre_dispatch_denial
        if mode in {"timeout", "cancelled"}:
            writing.set()
            await asyncio.Event().wait()
        raise RuntimeError("write failed")

    async def reconcile(**kwargs):
        seen.append(kwargs)
        if mode == "retry_failed":
            raise RuntimeError("storage unavailable")
        if mode == "retry_stalled":
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                raise RuntimeError("private host details") from None

    _register_governed(
        registrations,
        resume,
        lambda *_: "Access revoked",
        timeout_seconds=0.15,
        reconcile_denial=reconcile,
    )
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})
    with bind_tool_call_execution_context(_context()):
        task = asyncio.create_task(
            tool.resume_user_interaction(
                interaction_id=_gated_interaction_id(
                    "slack", "host", requires_policy=True
                ),
                response="approve",
            )
        )
        if mode == "cancelled":
            await asyncio.wait_for(writing.wait(), timeout=1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            result = await asyncio.wait_for(task, timeout=1)
            assert result.status == "rejected" and result.error == "Access revoked"
    assert not target.calls
    if mode == "persisted":
        assert not seen
    else:
        (kwargs,) = seen
        denial = kwargs.pop("denial")
        assert denial.status == "rejected" and denial.error == "Access revoked"
        assert kwargs == dict(
            interaction_id="host",
            execution_context=_context(),
            tool_name=target.name,
            connector_ref=ConnectorRef("mcp", 41),
        )
    if mode == "retry_stalled":
        # Both the warning and the background drain must omit host details.
        await asyncio.gather(
            *(approval_gate_module._ORPHANED_DISPATCH_CLEANUPS - prior_cleanups)
        )
        assert any(
            record.levelno == logging.WARNING and "RuntimeError" in record.message
            for record in caplog.records
        )
        assert "private host details" not in caplog.text


def test_allowing_action_policy_still_requires_async_approval(registrations):
    seen = []

    def policy(context, *_):
        seen.append(context.task_id)
        return None

    _register(registrations, _unused_resume, _unused_resume, action_policy=policy)
    target = _Target()
    (tool,) = gate_mcp_tools([target])
    with bind_tool_call_execution_context(_context()):
        with pytest.raises(RuntimeError, match="requires async approval"):
            tool.run_json_sync({})
    assert seen == ["248032"]
    assert target.calls == []


@pytest.mark.asyncio
async def test_action_policy_runs_outside_approval_scope(
    registrations: list[Any],
) -> None:
    class Target(_Target):
        adapter_operation_id = "create_post"

    target = Target()
    target._metadata = ToolMetadata(name="create_post", mcp_write_hint="destructive")
    (tool,) = gate_mcp_tools([target], catalog_app_id="linkedin")
    seen = []

    def policy(context, ref, app, operation, hint):
        seen.append((context.task_id, ref, app, operation, hint))
        return "Action disabled"

    _register(
        registrations,
        _unused_resume,
        _unused_resume,
        applies_to=lambda *_: False,
        action_policy=policy,
    )
    with bind_tool_call_execution_context(_context()):
        assert (await tool.run_json_async({}))["error"] == "Action disabled"
        assert tool.run_json_sync({})["error"] == "Action disabled"
    assert (
        seen
        == [("248032", None, "linkedin", "create_post", MCPWriteHint.DESTRUCTIVE)] * 2
    )
    assert not target.calls
    with bind_tool_call_execution_context(_context(task_source="other")):
        assert (await tool.run_json_async({}))["success"]


@pytest.mark.asyncio
async def test_action_policy_failure_never_dispatches(
    registrations: list[Any], caplog
) -> None:
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})

    def broken(*args):
        raise RuntimeError("private")

    _register(registrations, _unused_resume, _unused_resume, action_policy=broken)
    with bind_tool_call_execution_context(_context()):
        result = await tool.run_json_async({})
        assert result["status"] == "denied" and "private" not in result["error"]
    assert "MCP action policy unavailable: RuntimeError" in caplog.text
    assert "private" not in caplog.text
    assert not target.calls


@pytest.mark.asyncio
async def test_member_revocation_during_gate_blocks_direct_dispatch(registrations):
    permitted = True

    def policy(*_):
        return None if permitted else "Disabled during approval"

    async def gate(call):
        nonlocal permitted
        permitted = False
        return GateDecision.allow()

    _register(registrations, gate, _unused_resume, action_policy=policy)
    target = _Target()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})
    with bind_tool_call_execution_context(_context()):
        result = await tool.run_json_async({})
    assert result["error"] == "Disabled during approval"
    assert target.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hint,app,enabled,allowed",
    [
        ("read_only", "posthog", True, True),
        ("read_only", None, True, False),
        ("read_only", "  ", True, False),
        ("read_only", "other", True, False),
        ("read_only", "posthog", False, False),
        ("undeclared", "posthog", True, False),
        ("destructive", "posthog", True, False),
    ],
)
@pytest.mark.parametrize("pattern", ["react", "dag"])
async def test_only_explicit_catalog_reads_can_dispatch_without_a_ref(
    registrations, hint, app, enabled, allowed, pattern
):
    class Target(_Target):
        adapter_operation_id = "report"

    target = Target()
    target._metadata = ToolMetadata(name="report", mcp_write_hint=hint)
    _register(
        registrations,
        _unused_resume,
        _unused_resume,
        action_policy=lambda *_: None,
        trusted_catalog_read=(lambda a, op: (a, op) == ("posthog", "report"))
        if enabled
        else None,
    )
    (tool,) = gate_mcp_tools([target], catalog_app_id=app)
    with bind_tool_call_execution_context(_context(pattern=pattern)):
        result = await tool.run_json_async({})
    assert bool(target.calls) is allowed
    if allowed:
        assert result == {"success": True, "arguments": {}}
    elif app == "other":
        assert result == {
            "success": False,
            "status": "denied",
            "error": "This connector action is not permitted.",
        }
    else:
        assert result == (
            approval_gate_module._UNSUPPORTED_PATTERN
            if pattern == "dag"
            else approval_gate_module._GATE_FAILURE
        )


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"action_policy": 1}, "action_policy must"),
        ({"action_policy": _unused_resume}, "action_policy must"),
        ({"trusted_catalog_read": True}, "trusted_catalog_read must"),
        ({"trusted_catalog_read": _unused_resume}, "trusted_catalog_read must"),
        ({"trusted_catalog_read": lambda *_: True}, "requires an action policy"),
    ],
)
def test_action_registration_validation(registrations, kwargs, match):
    with pytest.raises(TypeError, match=match):
        _register(registrations, _unused_resume, _unused_resume, **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["deny", "exception", "timeout", "inactive"])
async def test_catalog_action_policy_before_dispatch(registrations, monkeypatch, mode):
    import time

    class Target(_Target):
        adapter_operation_id = "report"

    target = Target()
    target._metadata = ToolMetadata(name="report", mcp_write_hint="read_only")
    seen = []

    def policy(*_):
        seen.append(True)
        if mode == "exception":
            raise RuntimeError("private")
        if mode == "timeout":
            time.sleep(0.1)
            return None
        return "Disabled"

    if mode == "timeout":
        monkeypatch.setattr(approval_gate_module, "_POLICY_TIMEOUT_SECONDS", 0.01)
    _register(
        registrations,
        _unused_resume,
        _unused_resume,
        is_active=lambda: mode != "inactive",
        action_policy=policy,
        trusted_catalog_read=lambda *_: True,
    )
    (tool,) = gate_mcp_tools([target], catalog_app_id="posthog")
    with bind_tool_call_execution_context(_context()):
        result = await tool.run_json_async({})
        if mode == "inactive":
            assert result["success"] and not seen
            return
        if mode == "deny":
            assert tool.run_json_sync({})["error"] == "Disabled"
        if mode == "timeout":
            assert "timed out" in result["error"]
        assert result["status"] == "denied"
        assert not target.calls


class _CatalogTarget(_Target):
    adapter_operation_id = "report"

    def __init__(self):
        super().__init__()
        self._metadata = ToolMetadata(name="report", mcp_write_hint="read_only")


@pytest.mark.asyncio
async def test_catalog_identity_failure_after_initial_action_check(registrations):
    class Broken(_CatalogTarget):
        reads = 0

        @property
        def adapter_operation_id(self):
            self.reads += 1
            if self.reads > 1:
                raise AttributeError("private")
            return "report"

    target = Broken()
    _register(
        registrations,
        _unused_resume,
        _unused_resume,
        action_policy=lambda *_: None,
        trusted_catalog_read=lambda *_: True,
    )
    (tool,) = gate_mcp_tools([target], catalog_app_id="posthog")
    with bind_tool_call_execution_context(_context()):
        assert await tool.run_json_async({}) == approval_gate_module._GATE_FAILURE
    assert not target.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("revoked", ["action", "dispatch"])
async def test_catalog_verification_rechecks_both_policies(registrations, revoked):
    verified = False

    def verify(*_):
        nonlocal verified
        verified = True
        return True

    def policy(name):
        return lambda *_: "Revoked" if verified and revoked == name else None

    _register(
        registrations,
        _unused_resume,
        _unused_resume,
        action_policy=policy("action"),
        trusted_catalog_read=verify,
    )
    target = _CatalogTarget()
    (tool,) = gate_mcp_tools([target], catalog_app_id="posthog")
    binding = approval_gate_module.mcp_dispatch_policy
    token = binding.set(policy("dispatch"))
    try:
        with bind_tool_call_execution_context(_context()):
            result = await tool.run_json_async({})
    finally:
        binding.reset(token)
    assert result == {"success": False, "status": "denied", "error": "Revoked"}
    assert verified and not target.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [1, "yes", False, None, RuntimeError("private")])
async def test_catalog_verifier_requires_literal_true(registrations, answer, caplog):
    def verify(*_):
        if isinstance(answer, Exception):
            raise answer
        return answer

    _register(
        registrations,
        _unused_resume,
        _unused_resume,
        action_policy=lambda *_: None,
        trusted_catalog_read=verify,
    )
    target = _CatalogTarget()
    (tool,) = gate_mcp_tools([target], catalog_app_id="posthog")
    with bind_tool_call_execution_context(_context()):
        result = await tool.run_json_async({})
    assert result == {
        "success": False,
        "status": "denied",
        "error": "Unable to verify connector permissions. The call was not sent."
        if isinstance(answer, Exception)
        else "This connector action is not permitted.",
    }
    if isinstance(answer, Exception):
        assert "MCP catalog verifier unavailable: RuntimeError" in caplog.text
        assert "private" not in caplog.text
    else:
        assert "MCP catalog verifier unavailable" not in caplog.text
    assert not target.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["excluded", "persisted", "dag"])
async def test_catalog_verifier_scope(registrations, scope):
    seen = []

    async def gate(call):
        seen.append("gate")
        return GateDecision.deny(message="Ask first")

    _register(
        registrations,
        gate,
        _unused_resume,
        applies_to=lambda *_: scope != "excluded",
        action_policy=lambda *_: seen.append("policy"),
        trusted_catalog_read=lambda *_: seen.append("verify") or True,
    )
    target = _CatalogTarget()
    (tool,) = gate_mcp_tools(
        [target],
        connection=None if scope == "excluded" else {"id": 41},
        catalog_app_id="posthog",
    )
    with bind_tool_call_execution_context(
        _context(pattern="dag" if scope == "dag" else "react")
    ):
        result = await tool.run_json_async({})
    if scope == "excluded":
        assert result == {"success": True, "arguments": {}}
        assert target.calls == [{}]
    elif scope == "dag":
        assert result == approval_gate_module._UNSUPPORTED_PATTERN
    else:
        assert result == {"success": False, "status": "denied", "error": "Ask first"}
    assert seen == (["policy", "gate"] if scope == "persisted" else ["policy"])
    assert bool(target.calls) == (scope == "excluded")


@pytest.mark.asyncio
async def test_unmarked_action_policy_pause_revalidated_by_host(registrations):
    checks = []
    frozen = {}
    allowed = {"report"}

    async def gate(call):
        frozen["pending"] = call.adapter_operation_id
        return GateDecision.require_approval("pending")

    async def resume(*, interaction_id, **_):
        checks.append(("resume", interaction_id))
        if frozen[interaction_id] not in allowed:
            return ToolInteractionSettlement.rejected(error="Access revoked")
        raise AssertionError("revoked operation reached dispatch")

    _register(
        registrations, gate, resume, action_policy=lambda *_: checks.append("policy")
    )
    target = _CatalogTarget()
    (tool,) = gate_mcp_tools([target], connection={"id": 41})
    with bind_tool_call_execution_context(_context()):
        paused = await tool.run_json_async({})
        assert paused["interaction_id"] == _gated_interaction_id("slack", "pending")
        assert frozen == {"pending": "report"}
        allowed.clear()
        result = await tool.resume_user_interaction(
            interaction_id=paused["interaction_id"], response="approve"
        )
    assert checks == ["policy", ("resume", "pending")]
    assert result.status == "rejected" and result.error == "Access revoked"
    assert not target.calls
