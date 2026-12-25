"""Pure window, interval and slot math for google_calendar_find_free_slots.

Nothing here reads the provider. The tool validates every FreeBusy value first
and passes only real, offset-bearing instants, so these helpers just resolve
the requested local window, merge busy ranges and place the earliest slots.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from dateutil import tz as _date_tz

_DATE = r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
_CLOCK = r"(?:[01][0-9]|2[0-3]):[0-5][0-9]"
_SECONDS = r":[0-5][0-9](?:\.[0-9]{1,6})?"
_OFFSET = rf"(?:Z|[+-]{_CLOCK})"
_LOCAL_DATETIME = re.compile(rf"{_DATE}[T ]{_CLOCK}(?:{_SECONDS})?(?:{_OFFSET})?")
_PROVIDER_INSTANT = re.compile(rf"{_DATE}T{_CLOCK}{_SECONDS}{_OFFSET}")

_DATE_TIME_HINT = "an ISO 8601 local date-time such as 2026-12-22T09:00"


def window_bounds(
    window_start: str, window_end: str, zone: ZoneInfo
) -> tuple[datetime, datetime]:
    """The two requested local boundaries as UTC instants.

    Both must be explicit local ISO date-times with a full date and time of
    day: a bare date, a year or a month has no clock time and is rejected
    rather than widened to midnight. A naive value is read in `zone` and must
    exist and be unambiguous there, so a spring-forward gap or a fall-back
    fold is an error instead of a silently chosen side. An explicit offset is
    accepted only when it belongs to `zone` at that local time, which is how
    a caller picks one side of a fold. The ordering and every later
    comparison are done on UTC instants: two rules of the same zone around a
    fold would otherwise compare as wall-clock times.
    """
    start = local_instant(window_start, "window_start", zone).astimezone(UTC)
    end = local_instant(window_end, "window_end", zone).astimezone(UTC)
    if end <= start:
        raise ValueError(
            f"window_end ({window_end!r}) must be after window_start "
            f"({window_start!r})."
        )
    return start, end


def local_instant(value: str, field_name: str, zone: ZoneInfo) -> datetime:
    """`value` as an instant in `zone`, or a ValueError saying what to pass."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be {_DATE_TIME_HINT}.")
    text = value.strip()
    if _LOCAL_DATETIME.fullmatch(text) is None:
        raise ValueError(
            f"{field_name} ({value!r}) must include a full date and clock time; "
            f"pass {_DATE_TIME_HINT}."
        )
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{field_name} ({value!r}) is not {_DATE_TIME_HINT}.") from exc
    if parsed.tzinfo is None:
        localized = parsed.replace(tzinfo=zone)
        if not _date_tz.datetime_exists(localized):
            raise ValueError(
                f"{field_name} ({value!r}) does not exist in timezone "
                f"{zone.key!r} because of a daylight-saving change; pass a "
                "time that exists."
            )
        if _date_tz.datetime_ambiguous(localized):
            raise ValueError(
                f"{field_name} ({value!r}) occurs twice in timezone "
                f"{zone.key!r} because of a daylight-saving change; pass the "
                "matching UTC offset to choose one."
            )
        return localized
    local = parsed.astimezone(zone)
    if local.replace(tzinfo=None) != parsed.replace(tzinfo=None):
        raise ValueError(
            f"{field_name} ({value!r}) carries a UTC offset that does not "
            f"match timezone {zone.key!r} at that local time; pass the local "
            "time without an offset, or the offset that time zone has then."
        )
    return local


def parse_instant(value: Any) -> datetime | None:
    """An offset-bearing instant from a provider string, or None when the
    value is missing, malformed or naive."""
    if not isinstance(value, str) or _PROVIDER_INSTANT.fullmatch(value) is None:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def merge_busy(
    busy: list[tuple[datetime, datetime]],
    start: datetime,
    end: datetime,
) -> list[tuple[datetime, datetime]]:
    """`busy` clipped to [start, end), sorted, overlapping or adjacent ranges
    merged. Back-to-back meetings therefore leave no phantom gap. A range
    that touches the window only at an endpoint occupies no time inside it.
    Everything is converted to UTC first, so ranges written in one zone on
    either side of a fold still compare as instants.
    """
    start = start.astimezone(UTC)
    end = end.astimezone(UTC)
    clipped: list[tuple[datetime, datetime]] = []
    for busy_start, busy_end in busy:
        busy_start = busy_start.astimezone(UTC)
        busy_end = busy_end.astimezone(UTC)
        if busy_end <= start or busy_start >= end:
            continue
        clipped.append((max(busy_start, start), min(busy_end, end)))
    clipped.sort()
    merged: list[tuple[datetime, datetime]] = []
    for busy_start, busy_end in clipped:
        if merged and busy_start <= merged[-1][1]:
            if busy_end > merged[-1][1]:
                merged[-1] = (merged[-1][0], busy_end)
            continue
        merged.append((busy_start, busy_end))
    return merged


def free_slots(
    start: datetime,
    end: datetime,
    busy: list[tuple[datetime, datetime]],
    duration_minutes: int,
    limit: int,
) -> list[tuple[datetime, datetime]]:
    """The earliest `limit` slots of `duration_minutes` that fit entirely in
    [start, end) without touching a busy range.

    Slots are laid out back to back from the start of the window or the end
    of a busy range, may end exactly at `end`, and may start exactly where a
    busy range ends. Instants are compared in UTC, so a slot's real length is
    its number of minutes, not its wall-clock difference.
    """
    start = start.astimezone(UTC)
    end = end.astimezone(UTC)
    # Bound the duration before constructing a timedelta or subtracting it
    # from a date near datetime.min. Either operation can overflow.
    if duration_minutes > (end - start) // timedelta(minutes=1):
        return []
    duration = timedelta(minutes=duration_minutes)
    last_start = end - duration
    merged = merge_busy(busy, start, end)
    slots: list[tuple[datetime, datetime]] = []
    cursor = start
    index = 0
    while len(slots) < limit and cursor <= last_start:
        while index < len(merged) and merged[index][1] <= cursor:
            index += 1
        if index < len(merged) and merged[index][0] < cursor + duration:
            cursor = merged[index][1]
            continue
        slots.append((cursor, cursor + duration))
        cursor += duration
    return slots
