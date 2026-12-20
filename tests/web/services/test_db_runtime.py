"""Tests for the shared synchronous database worker boundary."""

from __future__ import annotations

import asyncio
import contextvars
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import TimeoutError as SQLAlchemyTimeoutError
from sqlalchemy.orm import Session

from xagent.web.services.db_runtime import (
    await_task_settlement,
    drain_async_task_cancellation_safe,
    is_database_pool_timeout,
    propagate_deferred_cancellation,
    regain_db_connection,
    run_db_io_cancellation_safe,
)


async def _wait_for_thread_event(event: threading.Event) -> None:
    async with asyncio.timeout(1):
        while not event.is_set():
            await asyncio.sleep(0.001)


def test_propagate_deferred_cancellation_without_capture_preserves_flow() -> None:
    with propagate_deferred_cancellation(None):
        pass


def test_propagate_deferred_cancellation_without_capture_preserves_error() -> None:
    late_error = RuntimeError("late durable work failed")

    with pytest.raises(RuntimeError) as exc_info:
        with propagate_deferred_cancellation(None):
            raise late_error

    assert exc_info.value is late_error


def test_propagate_deferred_cancellation_restores_capture_on_normal_exit() -> None:
    cancellation = asyncio.CancelledError("caller cancelled")

    with pytest.raises(asyncio.CancelledError) as exc_info:
        with propagate_deferred_cancellation(cancellation):
            pass

    assert exc_info.value is cancellation


def test_propagate_deferred_cancellation_preserves_late_error_as_cause() -> None:
    cancellation = asyncio.CancelledError("caller cancelled")
    late_error = RuntimeError("late durable work failed")

    with pytest.raises(asyncio.CancelledError) as exc_info:
        with propagate_deferred_cancellation(cancellation):
            raise late_error

    assert exc_info.value is cancellation
    assert exc_info.value.__cause__ is late_error


def test_propagate_deferred_cancellation_preserves_later_cancellation_as_cause() -> (
    None
):
    cancellation = asyncio.CancelledError("caller cancelled")
    later_cancellation = asyncio.CancelledError("cancelled again")

    with pytest.raises(asyncio.CancelledError) as exc_info:
        with propagate_deferred_cancellation(cancellation):
            raise later_cancellation

    assert exc_info.value is cancellation
    assert exc_info.value.__cause__ is later_cancellation


@pytest.mark.parametrize(
    "process_control_error",
    [
        SystemExit("shutdown"),
        KeyboardInterrupt("interrupt"),
        GeneratorExit("generator closed"),
    ],
)
def test_propagate_deferred_cancellation_does_not_mask_process_control_error(
    process_control_error: BaseException,
) -> None:
    cancellation = asyncio.CancelledError("caller cancelled")

    with pytest.raises(type(process_control_error)) as exc_info:
        with propagate_deferred_cancellation(cancellation):
            raise process_control_error

    assert exc_info.value is process_control_error


@pytest.mark.asyncio
async def test_run_db_io_offloads_operation_from_event_loop() -> None:
    loop_thread_id = threading.get_ident()
    operation_thread_ids: list[int] = []

    def operation() -> str:
        operation_thread_ids.append(threading.get_ident())
        return "done"

    result = await run_db_io_cancellation_safe(operation)

    assert result == "done"
    assert len(operation_thread_ids) == 1
    assert operation_thread_ids[0] != loop_thread_id


_CALLER_VALUE: contextvars.ContextVar[str] = contextvars.ContextVar(
    "caller_value", default="unset"
)


@pytest.mark.asyncio
async def test_run_db_io_on_a_given_executor_sees_the_callers_context() -> None:
    """As on the default executor, the work sees the caller's context variables."""
    _CALLER_VALUE.set("caller")
    with ThreadPoolExecutor(1, thread_name_prefix="given") as executor:
        seen = await run_db_io_cancellation_safe(
            lambda: (threading.current_thread().name, _CALLER_VALUE.get()),
            executor=executor,
        )

    assert seen[0].startswith("given")
    assert seen[1] == "caller"


@pytest.mark.asyncio
async def test_run_db_io_drains_worker_before_propagating_cancellation() -> None:
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def operation() -> str:
        started.set()
        assert release.wait(timeout=2)
        finished.set()
        return "done"

    caller = asyncio.create_task(run_db_io_cancellation_safe(operation))
    await _wait_for_thread_event(started)

    caller.cancel()
    await asyncio.sleep(0.02)

    assert not caller.done()
    assert not finished.is_set()

    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(caller, timeout=1)
    assert finished.is_set()


@pytest.mark.asyncio
async def test_run_db_io_preserves_worker_error_as_cancellation_cause() -> None:
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    worker_error = RuntimeError("worker failed after caller cancellation")

    def operation() -> None:
        started.set()
        assert release.wait(timeout=2)
        finished.set()
        raise worker_error

    caller = asyncio.create_task(run_db_io_cancellation_safe(operation))
    await _wait_for_thread_event(started)

    caller.cancel()
    await asyncio.sleep(0.02)
    assert not caller.done()

    release.set()
    with pytest.raises(asyncio.CancelledError) as exc_info:
        await asyncio.wait_for(caller, timeout=1)

    assert finished.is_set()
    assert exc_info.value.__cause__ is worker_error


@pytest.mark.asyncio
async def test_await_task_settlement_returns_late_result_and_cancellation() -> None:
    release = asyncio.Event()

    async def operation() -> str:
        await release.wait()
        return "settled"

    child = asyncio.create_task(operation())
    waiter = asyncio.create_task(await_task_settlement(child))
    await asyncio.sleep(0)
    waiter.cancel()
    await asyncio.sleep(0)
    assert not waiter.done()

    release.set()
    result, cancellation = await asyncio.wait_for(waiter, timeout=1)

    assert result == "settled"
    assert isinstance(cancellation, asyncio.CancelledError)


@pytest.mark.asyncio
async def test_await_task_settlement_preserves_child_process_control_after_caller_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A raw child control signal must not be rewritten as caller cancellation."""

    class WorkerShutdown(BaseException):
        pass

    entered = asyncio.Event()
    cancellation_processed = asyncio.Event()
    shield = asyncio.shield

    def observe_shield(task):
        if task is child:
            if entered.is_set():
                cancellation_processed.set()
            else:
                entered.set()
        return shield(task)

    monkeypatch.setattr(asyncio, "shield", observe_shield)
    child: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    waiter = asyncio.create_task(await_task_settlement(child))  # type: ignore[arg-type]
    try:
        await asyncio.wait_for(entered.wait(), timeout=30)
        waiter.cancel()
        await asyncio.wait_for(cancellation_processed.wait(), timeout=30)
        shutdown = WorkerShutdown("controlled test shutdown")
        child.set_exception(shutdown)
        with pytest.raises(WorkerShutdown) as exc_info:
            await asyncio.wait_for(waiter, timeout=30)
        assert exc_info.value is shutdown
    finally:
        if not child.done():
            child.cancel()
        await asyncio.gather(waiter, return_exceptions=True)


@pytest.mark.asyncio
async def test_drain_async_task_propagates_cancellation_after_child_settles() -> None:
    release = asyncio.Event()
    finished = asyncio.Event()

    async def operation() -> str:
        await release.wait()
        finished.set()
        return "settled"

    child = asyncio.create_task(operation())
    waiter = asyncio.create_task(drain_async_task_cancellation_safe(child))
    await asyncio.sleep(0)
    waiter.cancel()
    await asyncio.sleep(0)
    assert not waiter.done()

    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(waiter, timeout=1)
    assert finished.is_set()


@pytest.mark.asyncio
async def test_drain_async_task_preserves_late_child_error_as_cancellation_cause() -> (
    None
):
    release = asyncio.Event()
    child_error = RuntimeError("cleanup failed after caller cancellation")

    async def operation() -> None:
        await release.wait()
        raise child_error

    child = asyncio.create_task(operation())
    waiter = asyncio.create_task(drain_async_task_cancellation_safe(child))
    await asyncio.sleep(0)
    waiter.cancel()
    await asyncio.sleep(0)
    assert not waiter.done()

    release.set()
    with pytest.raises(asyncio.CancelledError) as exc_info:
        await asyncio.wait_for(waiter, timeout=1)

    assert exc_info.value.__cause__ is child_error


@pytest.mark.asyncio
async def test_drain_async_task_drains_after_repeated_cancellation() -> None:
    release = asyncio.Event()
    finished = asyncio.Event()

    async def operation() -> None:
        await release.wait()
        finished.set()

    child = asyncio.create_task(operation())
    waiter = asyncio.create_task(drain_async_task_cancellation_safe(child))
    await asyncio.sleep(0)

    waiter.cancel()
    await asyncio.sleep(0)
    assert not waiter.done()

    waiter.cancel()
    await asyncio.sleep(0)
    assert not waiter.done()

    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(waiter, timeout=1)
    assert finished.is_set()


@pytest.mark.asyncio
async def test_regain_cancelled_while_its_thread_waits_ends_after_the_thread(
    tmp_path: Path,
) -> None:
    """A cancelled regain does not leave its thread waiting for a connection."""
    engine = create_engine(
        f"sqlite:///{tmp_path / 'regain.db'}",
        connect_args={"check_same_thread": False},
        pool_size=1,
        max_overflow=0,
        pool_timeout=5,
    )
    holder = Session(engine)
    waiting = Session(engine)
    waiting_for_pool = threading.Event()
    # Held by the checkout thread while it uses ``waiting``. Cleanup takes it
    # before closing anything, and a thread that starts after that finds
    # ``closed`` set and leaves the session alone.
    in_use = threading.Lock()
    closed = False
    checkout = waiting.connection

    def announce_then_check_out() -> object:
        with in_use:
            if closed:
                raise RuntimeError("checkout started after cleanup")
            waiting_for_pool.set()
            return checkout()

    waiting.connection = announce_then_check_out  # type: ignore[method-assign]
    regain: asyncio.Task[None] | None = None
    try:
        holder.connection()
        regain = asyncio.create_task(regain_db_connection(waiting))
        await _wait_for_thread_event(waiting_for_pool)
        regain.cancel()
        done, _ = await asyncio.wait({regain}, timeout=0.3)
        assert done == set()
        holder.close()
        async with asyncio.timeout(5):
            with pytest.raises(asyncio.CancelledError):
                await regain
        assert engine.pool.checkedout() == 1
        waiting.close()
        assert engine.pool.checkedout() == 0
    finally:
        # On a failure the checkout may still be running: free the connection
        # it waits for, drain the task, then wait for the thread, so that a
        # cleanup error never replaces the failure being reported.
        holder.close()
        if regain is not None:
            regain.cancel()
            await asyncio.wait({regain}, timeout=6)
        if await asyncio.to_thread(in_use.acquire, timeout=6):
            closed = True
            in_use.release()
            waiting.close()
            engine.dispose()


def test_pool_timeout_classifier_walks_exception_chain() -> None:
    timeout = SQLAlchemyTimeoutError("pool checkout timed out")
    wrapped = RuntimeError("database operation failed")
    wrapped.__cause__ = timeout

    assert is_database_pool_timeout(wrapped) is True
    assert is_database_pool_timeout(RuntimeError("different failure")) is False


def test_pool_timeout_classifier_walks_context_only_chain() -> None:
    timeout = SQLAlchemyTimeoutError("pool checkout timed out")
    wrapped = RuntimeError("database operation failed")
    wrapped.__context__ = timeout

    assert is_database_pool_timeout(wrapped) is True


def test_pool_timeout_classifier_stops_at_cause_context_cycle_without_timeout() -> None:
    first = RuntimeError("first failure")
    second = RuntimeError("second failure")
    first.__cause__ = second
    second.__context__ = first

    assert is_database_pool_timeout(first) is False
