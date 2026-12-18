"""How the tool duration prune loop is started and stopped by the application."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import Mock

import pytest
from fastapi import FastAPI

from tests.web.test_dormant_loop_inventory import _calls
from xagent.web import app as app_module
from xagent.web.models import database
from xagent.web.services import tool_durations


@pytest.mark.asyncio
async def test_start_runs_one_loop_and_stop_ends_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def loop(_factory: Any, *, stop_event: asyncio.Event) -> None:
        await stop_event.wait()

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(tool_durations, "run_tool_duration_prune_loop", loop)
    monkeypatch.setattr(database, "get_session_local", lambda: None)
    app = FastAPI()

    task = app_module.start_tool_duration_prune_task(app)

    assert task is not None
    assert app.state.tool_duration_prune_task is task
    stop_event = app.state.tool_duration_prune_stop
    assert isinstance(stop_event, asyncio.Event)
    assert app_module.start_tool_duration_prune_task(app) is task

    await app_module.stop_tool_duration_prune_task(app)

    # The signal ends a batch in its worker thread; the cancel ends the task.
    assert stop_event.is_set()
    assert task.done()
    assert app.state.tool_duration_prune_task is None
    assert app.state.tool_duration_prune_stop is None


def test_startup_starts_the_loop() -> None:
    assert "start_tool_duration_prune_task" in _calls(
        app_module._start_local_runtime_loops
    )


def test_the_loop_stays_off_under_pytest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "test (call)")
    app = FastAPI()

    assert app_module.start_tool_duration_prune_task(app) is None
    assert getattr(app.state, "tool_duration_prune_task", None) is None


@pytest.mark.asyncio
async def test_stop_cancels_the_loop_without_waiting_for_it() -> None:
    app = FastAPI()
    app.state.tool_duration_prune_stop = asyncio.Event()
    # Stands for a batch blocked in the database: it ignores the signal.
    task = asyncio.create_task(asyncio.sleep(60))
    app.state.tool_duration_prune_task = task

    await asyncio.wait_for(app_module.stop_tool_duration_prune_task(app), timeout=1)

    assert task.cancelled()


@pytest.mark.asyncio
async def test_a_caller_cancelled_while_stopping_sees_the_cancellation() -> None:
    cleaning_up = asyncio.Event()

    async def slow_to_cancel() -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cleaning_up.set()
            await asyncio.sleep(60)
            raise

    app = FastAPI()
    app.state.tool_duration_prune_stop = asyncio.Event()
    app.state.tool_duration_prune_task = asyncio.create_task(slow_to_cancel())
    await asyncio.sleep(0)  # the loop starts waiting before it is cancelled
    caller = asyncio.create_task(app_module.stop_tool_duration_prune_task(app))
    await asyncio.wait_for(cleaning_up.wait(), timeout=5)

    caller.cancel()
    await asyncio.wait({caller}, timeout=5)

    assert caller.cancelled()


async def _failed() -> None:
    raise RuntimeError("prune loop failed")


async def _cancelled_elsewhere() -> None:
    raise asyncio.CancelledError


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", [_failed, _cancelled_elsewhere])
async def test_stopping_a_loop_that_already_ended_returns_normally(ending: Any) -> None:
    app = FastAPI()
    app.state.tool_duration_prune_stop = asyncio.Event()
    task = asyncio.create_task(ending())
    await asyncio.wait({task})
    app.state.tool_duration_prune_task = task

    await app_module.stop_tool_duration_prune_task(app)

    assert app.state.tool_duration_prune_task is None


@pytest.mark.asyncio
async def test_stopping_is_safe_when_nothing_was_started() -> None:
    await app_module.stop_tool_duration_prune_task(FastAPI())


@pytest.mark.asyncio
async def test_shutdown_signals_the_loop_before_any_step_that_can_hang(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class StepReached(Exception):
        pass

    stop = asyncio.Event()
    monkeypatch.setattr(
        app_module.app.state, "tool_duration_prune_stop", stop, raising=False
    )
    monkeypatch.setattr(app_module, "flush_langfuse", Mock(side_effect=StepReached))

    with pytest.raises(StepReached):
        await app_module.shutdown_event()

    assert stop.is_set()
