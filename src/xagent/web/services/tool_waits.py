"""Read-only, incremental tool latency summaries for cache lifecycle hints."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone

from sqlalchemy import Integer, case, cast, func, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from ...core.model.chat.cache_lifecycle import WaitWindows, install_tool_waits, tool_key
from ...core.model.chat.xinference_compat import cache_lifecycle_hosts_configured
from ..models.tool_call_duration import ToolCallDuration
from .generation import tick_allowed, wait_tick

logger = logging.getLogger(__name__)
REFRESH_SECONDS = 300
MAX_AGE_SECONDS = 3 * REFRESH_SECONDS
_HOUR = 3600
_HORIZON = 7 * 24 * _HOUR
_MIN_SAMPLES = 20
_BIN_MS = 50
_OVERFLOW = 300_000
# Bound memory even if a connector emits a new tool name for every call.
_MAX_BINS_PER_READ = 100_000
_MAX_HISTORY_BINS = 1_000_000
Histogram = Counter[tuple[str, int]]
Refresh = Callable[[], Awaitable[WaitWindows]]
Coordinator = Callable[[Refresh], Awaitable[tuple[WaitWindows, float] | None]]


class _BinLimitExceeded(ValueError):
    """A complete histogram cannot fit in a single read."""


def _read(session: Session, start: int, end: int) -> dict[int, Histogram]:
    """Group in SQL, using the existing finished_at index and UTC hour buckets."""
    row = ToolCallDuration
    if session.get_bind().dialect.name == "sqlite":
        hour = cast(
            func.strftime("%s", func.substr(row.finished_at, 1, 19)) / _HOUR, Integer
        )
    else:
        hour = cast(func.floor(func.extract("epoch", row.finished_at) / _HOUR), Integer)
    # Keep long calls in the denominator. If the tail exceeds the protocol
    # limit, omit the estimate rather than biasing it towards faster calls.
    bucket = case(
        (row.duration_ms >= _OVERFLOW, _OVERFLOW),
        else_=row.duration_ms - row.duration_ms % _BIN_MS,
    )
    stmt = (
        select(hour, row.tool_name, bucket, func.count())
        .where(
            row.finished_at >= datetime.fromtimestamp(start, timezone.utc),
            row.finished_at < datetime.fromtimestamp(end, timezone.utc),
            row.success.is_(True),
        )
        .group_by(hour, row.tool_name, bucket)
        .limit(_MAX_BINS_PER_READ + 1)
    )
    hours: dict[int, Histogram] = defaultdict(Counter)
    keys: dict[str, str] = {}
    for i, (h, name, duration, count) in enumerate(session.execute(stmt)):
        if i >= _MAX_BINS_PER_READ:
            raise _BinLimitExceeded("Tool wait summary exceeds its size limit")
        if name not in keys:
            keys[name] = tool_key(name)
        hours[int(h) * _HOUR][keys[name], duration] += count
    return hours


def _windows(total: Histogram) -> WaitWindows:
    by_tool: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for (key, duration), count in total.items():
        by_tool[key].append((duration, count))
    result: WaitWindows = {}
    for key, bins in by_tool.items():
        samples = sum(n for _, n in bins)
        if samples < _MIN_SAMPLES:
            continue
        bins.sort()

        def percentile(p: int) -> int:
            seen = 0
            for low, count in bins:
                seen += count
                if 100 * seen >= samples * p:
                    return low
            raise AssertionError("empty histogram")

        lo, median, hi = (
            percentile(10),
            percentile(50) + _BIN_MS // 2,
            percentile(95) + _BIN_MS,
        )
        if median <= 299_000 and hi <= _OVERFLOW:
            result[key] = (lo, median, hi)
    return result


class ToolWaitHistory:
    """Only this process's elected refresher owns the rolling histogram.

    Rows are not checked again after they are read. A row deleted later, with its
    task or by the prune loop, can therefore keep counting until it is seven days
    old. Only a digest of the tool name and the durations are kept, not the task.
    """

    def __init__(self, sessions: Callable[[], Session]) -> None:
        self.sessions = sessions
        self.stopped = threading.Event()
        self.hours: dict[int, Histogram] = {}
        self.total: Histogram = Counter()
        # Share the same (tool digest, bin) tuple across every hourly counter.
        self._keys: dict[tuple[str, int], tuple[str, int]] = {}
        self.start = self.end = 0
        self.windows: WaitWindows = {}

    def _load(self, start: int, end: int) -> dict[int, Histogram]:
        # A cancelled to_thread waiter cannot interrupt an in-flight query.
        # Bound each transaction and check cancellation again before the scan.
        if self.stopped.is_set():
            return {}
        with self.sessions() as session:
            if session.get_bind().dialect.name == "postgresql":
                session.execute(
                    text(
                        "SELECT set_config('lock_timeout', '1s', true), "
                        "set_config('statement_timeout', '5s', true)"
                    )
                )
            if self.stopped.is_set():
                return {}
            return _read(session, start, end)

    def refresh(self, now: float) -> WaitWindows:
        # Allow finishing trace transactions to commit before closing a slice.
        end = int(now - 30) // REFRESH_SECONDS * REFRESH_SECONDS
        if end <= self.end or self.stopped.is_set():
            return self.windows
        floor = (end - _HORIZON + _HOUR - 1) // _HOUR * _HOUR
        reset = end - self.end > _HOUR
        since = end - REFRESH_SECONDS if reset else self.end
        # Advance the live cursor independently. A dense historical slice or
        # failed backfill transaction must never strand recent measurements.
        self._ingest_live(since, end)

        if self.start > floor and not self.stopped.is_set():
            start = max(floor, self.start - 6 * _HOUR)
            try:
                historical = self._load(start, self.start)
            except Exception as exc:  # noqa: BLE001 - skip this optional slice
                logger.warning(
                    "Skipping tool wait history slice (%s)", type(exc).__name__
                )
            else:
                self._add(historical)
            self.start = start

        self._expire(floor)
        self.windows = _windows(self.total)
        return self.windows

    def _ingest_live(self, start: int, end: int) -> None:
        try:
            fresh = self._load(start, end)
        except (DBAPIError, _BinLimitExceeded) as exc:
            if end - start > REFRESH_SECONDS:
                fresh = None
            elif isinstance(exc, _BinLimitExceeded):
                logger.warning("Skipping oversized five-minute tool wait slice")
                fresh = {}
            else:
                raise
        if fresh is None:
            # A backlog can time out even when each tick fits. Retry in new
            # transactions, advancing only past successfully handled slices.
            for since in range(start, end, REFRESH_SECONDS):
                self._ingest_live(since, since + REFRESH_SECONDS)
            return
        if start != self.end:  # Reset after a gap of more than an hour.
            self.hours.clear()
            self.total.clear()
            self._keys.clear()
            self.start = start
        self._add(fresh)
        self.end = end

    def _add(self, additions: dict[int, Histogram]) -> None:
        for hour, counts in additions.items():
            history = self.hours.setdefault(hour, Counter())
            for key, count in counts.items():
                canonical = self._keys.setdefault(key, key)
                history[canonical] += count
                self.total[canonical] += count

    def _expire(self, floor: int) -> None:
        size = sum(map(len, self.hours.values()))
        for hour in sorted(self.hours):
            if hour >= floor and size <= _MAX_HISTORY_BINS:
                break
            oldest = self.hours.pop(hour)
            size -= len(oldest)
            self.total -= oldest
            for key in oldest:
                if key not in self.total:
                    del self._keys[key]


def start_tool_wait_refresh(
    coordinator: Coordinator | None = None,
) -> asyncio.Task[None] | None:
    from ..models.database import get_session_local

    if os.getenv("PYTEST_CURRENT_TEST"):
        return None
    # Session resolution is part of the best-effort refresh. No database
    # access or failure here should delay or prevent worker startup.
    return asyncio.create_task(
        run_tool_wait_refresh_loop(
            lambda: get_session_local()(), coordinator=coordinator
        )
    )


async def run_tool_wait_refresh_loop(
    sessions: Callable[[], Session], *, coordinator: Coordinator | None = None
) -> None:
    history = ToolWaitHistory(sessions)

    async def refresh() -> WaitWindows:
        try:
            return await asyncio.to_thread(history.refresh, time.time())
        except asyncio.CancelledError:
            history.stopped.set()
            raise

    while True:
        if coordinator is None and not cache_lifecycle_hosts_configured():
            await asyncio.sleep(REFRESH_SECONDS)
            continue
        if not await tick_allowed("tool-waits"):
            await wait_tick("tool-waits", REFRESH_SECONDS)
            continue
        try:
            if coordinator is None:
                install_tool_waits(await refresh(), MAX_AGE_SECONDS)
            else:
                shared = await coordinator(refresh)
                if shared is not None:
                    install_tool_waits(*shared)
        except Exception as exc:  # noqa: BLE001 - keep last good snapshot until expiry
            logger.warning("Tool wait refresh failed (%s)", type(exc).__name__)
        await asyncio.sleep(REFRESH_SECONDS)
