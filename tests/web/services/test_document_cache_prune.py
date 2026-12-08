"""The in-app loop that bounds how long parsed document text stays on disk.

The sweep itself is covered next to the cache (``tests/core/tools/
test_document_cache.py``); what is pinned here is the loop around it: it
sweeps once before its first wait, respects the singleton tick guard, keeps
going after a failed sweep, stays off under pytest, and stops when cancelled.
"""

from __future__ import annotations

import asyncio

import pytest
from fastapi import FastAPI

from xagent.core.tools.core import document_cache
from xagent.web import app as app_module


@pytest.mark.asyncio
async def test_the_loop_sweeps_once_at_start_then_waits_the_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The loop under test calls the real sweep: the stub below only counts
    # passes, and would hide a loop that stopped calling anything.
    assert app_module.prune_expired_documents is document_cache.prune_expired_documents
    scans: list[str] = []
    sleeps: list[float] = []
    monkeypatch.setattr(
        app_module, "prune_expired_documents", lambda: scans.append("scan")
    )

    async def stop_after_one_wait(seconds: float) -> None:
        sleeps.append(seconds)
        raise asyncio.CancelledError

    monkeypatch.setattr(app_module.asyncio, "sleep", stop_after_one_wait)

    with pytest.raises(asyncio.CancelledError):
        await app_module.run_document_cache_prune_loop(3600)

    assert scans == ["scan"]
    assert sleeps == [3600]


@pytest.mark.asyncio
async def test_a_tick_this_generation_may_not_serve_scans_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scans: list[str] = []
    waits: list[float] = []
    monkeypatch.setattr(
        app_module, "prune_expired_documents", lambda: scans.append("scan")
    )

    async def not_serving(component: str) -> bool:
        assert component == "document-cache-prune"
        return False

    async def stop_after_one_wait(component: str, seconds: float) -> None:
        waits.append(seconds)
        raise asyncio.CancelledError

    monkeypatch.setattr(app_module, "tick_allowed", not_serving)
    monkeypatch.setattr(app_module, "wait_tick", stop_after_one_wait)

    with pytest.raises(asyncio.CancelledError):
        await app_module.run_document_cache_prune_loop(3600)

    assert scans == []
    assert waits == [3600]


@pytest.mark.asyncio
async def test_a_failed_sweep_is_logged_and_the_next_one_still_runs(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    attempts: list[str] = []
    sleeps: list[float] = []

    def sweep() -> None:
        attempts.append("sweep")
        if len(attempts) == 1:
            raise PermissionError("cache volume is read-only")

    async def stop_after_two_waits(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) == 2:
            raise asyncio.CancelledError

    monkeypatch.setattr(app_module, "prune_expired_documents", sweep)
    monkeypatch.setattr(app_module.asyncio, "sleep", stop_after_two_waits)

    with pytest.raises(asyncio.CancelledError):
        await app_module.run_document_cache_prune_loop(3600)

    assert attempts == ["sweep", "sweep"]
    assert sleeps == [3600, 3600]
    assert "Document cache prune failed" in caplog.text


@pytest.mark.asyncio
async def test_a_cancelled_sweep_is_not_swallowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def cancelled() -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr(app_module, "prune_expired_documents", cancelled)

    with pytest.raises(asyncio.CancelledError):
        await app_module.run_document_cache_prune_loop(3600)


@pytest.mark.asyncio
async def test_the_start_function_starts_nothing_under_pytest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instance = FastAPI()
    intervals: list[float] = []

    async def loop(interval_seconds: float) -> None:
        intervals.append(interval_seconds)

    monkeypatch.setattr(app_module, "run_document_cache_prune_loop", loop)

    assert app_module.start_document_cache_prune_task(instance) is None
    assert getattr(instance.state, "document_cache_prune_task", None) is None
    assert intervals == []


@pytest.mark.asyncio
async def test_the_start_function_reuses_a_live_loop_and_starts_one_otherwise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instance = FastAPI()
    running = asyncio.create_task(asyncio.sleep(60))
    instance.state.document_cache_prune_task = running
    try:
        assert app_module.start_document_cache_prune_task(instance) is running
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        instance.state.document_cache_prune_task = None

    intervals: list[float] = []
    started = asyncio.Event()

    async def loop(interval_seconds: float) -> None:
        intervals.append(interval_seconds)
        started.set()
        await asyncio.Event().wait()

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(app_module, "run_document_cache_prune_loop", loop)

    task = app_module.start_document_cache_prune_task(instance)

    assert task is not None
    await asyncio.wait_for(started.wait(), timeout=10)
    assert intervals == [app_module.DOCUMENT_CACHE_PRUNE_INTERVAL_SECONDS]
    assert instance.state.document_cache_prune_task is task
    await app_module.stop_document_cache_prune_task(instance)
    assert task.done()
    assert instance.state.document_cache_prune_task is None


@pytest.mark.asyncio
async def test_stop_cancels_and_drains_the_loop() -> None:
    instance = FastAPI()
    task = asyncio.create_task(asyncio.sleep(60))
    instance.state.document_cache_prune_task = task

    await app_module.stop_document_cache_prune_task(instance)

    assert task.cancelled()
    assert instance.state.document_cache_prune_task is None


@pytest.mark.asyncio
async def test_stop_reports_a_loop_that_died_and_is_a_no_op_without_one(
    caplog: pytest.LogCaptureFixture,
) -> None:
    instance = FastAPI()

    await app_module.stop_document_cache_prune_task(instance)
    assert instance.state.document_cache_prune_task is None

    async def die() -> None:
        raise RuntimeError("sweep blew up")

    dead = asyncio.create_task(die())
    await asyncio.gather(dead, return_exceptions=True)
    instance.state.document_cache_prune_task = dead

    await app_module.stop_document_cache_prune_task(instance)

    assert "Document cache prune loop stopped after failure" in caplog.text
    assert instance.state.document_cache_prune_task is None
