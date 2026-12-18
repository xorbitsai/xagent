"""How the tool duration prune loop is started and stopped by the application."""

from __future__ import annotations

import asyncio
import time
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
    ended: list[bool] = []

    async def loop(_factory: Any, *, stop_event: asyncio.Event) -> None:
        await stop_event.wait()
        ended.append(True)

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(tool_durations, "run_tool_duration_prune_loop", loop)
    monkeypatch.setattr(database, "get_session_local", lambda: None)
    app = FastAPI()

    task = app_module.start_tool_duration_prune_task(app)

    assert task is not None
    assert app.state.tool_duration_prune_task is task
    assert isinstance(app.state.tool_duration_prune_stop, asyncio.Event)
    assert app_module.start_tool_duration_prune_task(app) is task

    await app_module.stop_tool_duration_prune_task(app)

    assert ended == [True]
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
async def test_a_loop_that_ignores_the_stop_is_cancelled_after_the_grace_period(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_module, "TOOL_DURATION_PRUNE_STOP_GRACE_SECONDS", 0.05)
    app = FastAPI()
    app.state.tool_duration_prune_stop = asyncio.Event()
    task = asyncio.create_task(asyncio.Event().wait())
    app.state.tool_duration_prune_task = task

    started = time.monotonic()
    await asyncio.wait_for(app_module.stop_tool_duration_prune_task(app), timeout=5)

    assert task.cancelled()
    # The stop cancelled the loop itself, not the outer timeout.
    assert time.monotonic() - started < 2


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
