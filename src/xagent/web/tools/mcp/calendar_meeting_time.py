"""The fixed rules for counting meeting time on one primary Google Calendar.

Counted, over the whole days of the requested period: a timed event that the
user organized or answered ``COUNTED_RESPONSES``, with at least one other
participant, and that ``EXCLUSIONS`` does not name. An organizer counts even
when their own entry still says ``needsAction``, and an event someone else
organized counts as having another participant, even when its guest list is
hidden and shows only the user.

``EXCLUSIONS`` is an ordered table and its first match is the single reason an
event is left out, so the reasons are mutually exclusive. ``basis_line`` spells
that same table out for the answer, so its "Not counted" part cannot drift apart
from it; the responses whose events are counted are named by
``COUNTED_PHRASE``, which must be changed together with ``COUNTED_RESPONSES``.

The total is the length of the union of the counted events: overlapping time
counts once, while each counted event still counts as a meeting. All instants
are compared in UTC, because subtracting two wall-clock times of one zone
ignores a daylight-saving transition between them.
"""

from collections.abc import Iterable
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Callable, NamedTuple
from zoneinfo import ZoneInfo

from ....core.utils.timezones import weekday_name

COUNTED_RESPONSES = frozenset({"accepted", "tentative"})
# Change together with COUNTED_RESPONSES: this phrase tells the user which
# answers were counted.
COUNTED_PHRASE = "you organized, accepted or tentatively accepted"


def _own_attendee(event: dict[str, Any]) -> dict[str, Any] | None:
    """The user's own entry in ``attendees``, or None when it has none."""
    attendees: Iterable[dict[str, Any]] = event.get("attendees", ())
    for attendee in attendees:
        if attendee.get("self"):
            return attendee
    return None


def is_organizer(event: dict[str, Any]) -> bool:
    """Whether the user organized the event.

    Google marks either ``organizer.self`` or the user's own attendee entry
    with ``organizer``, not always both, so either one decides it.
    """
    if event.get("organizer", {}).get("self"):
        return True
    own = _own_attendee(event)
    return bool(own and own.get("organizer"))


def own_response(event: dict[str, Any]) -> str | None:
    """The user's answer to the invitation, or None when they have no entry."""
    own = _own_attendee(event)
    return own.get("responseStatus") if own else None


def has_other_participant(event: dict[str, Any]) -> bool:
    """Whether anyone besides the user is on the event.

    Rooms and other resources are not other participants. An event someone
    else organized is one, even when its guest list is hidden and shows only
    the user's own entry.
    """
    for attendee in event.get("attendees", ()):
        if not attendee.get("self") and not attendee.get("resource"):
            return True
    return bool(event.get("organizer")) and not is_organizer(event)


def _is_focus_time(event: dict[str, Any]) -> bool:
    return event.get("eventType") == "focusTime"


def _is_out_of_office(event: dict[str, Any]) -> bool:
    return event.get("eventType") == "outOfOffice"


def _is_working_location(event: dict[str, Any]) -> bool:
    return event.get("eventType") == "workingLocation"


def _is_from_gmail(event: dict[str, Any]) -> bool:
    return event.get("eventType") == "fromGmail"


def _is_all_day(event: dict[str, Any]) -> bool:
    return "dateTime" not in event["start"]


def _is_declined(event: dict[str, Any]) -> bool:
    return own_response(event) == "declined"


def _has_no_other_attendees(event: dict[str, Any]) -> bool:
    return not has_other_participant(event)


def _has_not_responded(event: dict[str, Any]) -> bool:
    return not is_organizer(event) and own_response(event) not in COUNTED_RESPONSES


class Exclusion(NamedTuple):
    """One row of the ordered rules: the ``excluded`` key, the phrase
    ``basis_line`` uses for it, and the test that leaves an event out."""

    key: str
    phrase: str
    matches: Callable[[dict[str, Any]], bool]


# Ordered: exclusion_reason takes the first match. Google's own event types
# come before the shape of the event because a focus block can be all-day;
# a declined invitation comes before "no other attendees" so that an event
# whose guest list the user only sees themselves on is still reported as
# declined rather than as a personal block.
EXCLUSIONS: tuple[Exclusion, ...] = (
    Exclusion("focus_time", "focus time", _is_focus_time),
    Exclusion("out_of_office", "out-of-office entries", _is_out_of_office),
    Exclusion("working_location", "working-location entries", _is_working_location),
    Exclusion("from_gmail", "events Gmail added from your email", _is_from_gmail),
    Exclusion("all_day", "all-day events", _is_all_day),
    Exclusion("declined", "events you declined", _is_declined),
    Exclusion(
        "no_other_attendees",
        "events with no other attendees",
        _has_no_other_attendees,
    ),
    Exclusion(
        "not_responded",
        "invitations you have not responded to",
        _has_not_responded,
    ),
)


def exclusion_reason(event: dict[str, Any]) -> str | None:
    """The first ``EXCLUSIONS`` key the event matches, or None when it counts."""
    for exclusion in EXCLUSIONS:
        if exclusion.matches(event):
            return exclusion.key
    return None


def _now() -> datetime:
    return datetime.now(UTC)


def today_in(zone: ZoneInfo) -> date:
    """The date it is now in ``zone``, which is the same instant's local day."""
    return _now().astimezone(zone).date()


def last_week(today: date) -> tuple[date, date]:
    """The Monday and Sunday of the week before ``today``'s (Monday-started)."""
    monday = today - timedelta(days=today.weekday(), weeks=1)
    return monday, monday + timedelta(days=6)


def basis_line(first: date, last: date, time_zone: str) -> str:
    """The two sentences that say what the reported total does and does not
    include, built from ``COUNTED_PHRASE`` and ``EXCLUSIONS``."""
    phrases = [exclusion.phrase for exclusion in EXCLUSIONS]
    return (
        "Counted: meeting time on your primary Google Calendar from "
        f"{weekday_name(first)} {first.isoformat()} to {weekday_name(last)} "
        f"{last.isoformat()} ({time_zone} time) in events {COUNTED_PHRASE}; "
        "overlapping time is counted once. Not counted: "
        f"{', '.join(phrases[:-1])} and {phrases[-1]}."
    )


def _merged(
    intervals: list[tuple[datetime, datetime]],
) -> list[tuple[datetime, datetime]]:
    """The union of ``intervals`` as sorted, disjoint and non-touching pairs."""
    merged: list[tuple[datetime, datetime]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _overlap(
    start: datetime, end: datetime, low: datetime, high: datetime
) -> timedelta:
    """How much of ``start``..``end`` falls inside ``low``..``high``."""
    return max(timedelta(), min(end, high) - max(start, low))


def summarize(
    intervals: list[tuple[datetime, datetime]],
    first: date,
    last: date,
    zone: ZoneInfo,
) -> dict[str, Any]:
    """Count and time the counted events that fall in the whole local days
    ``first``..``last`` of ``zone``.

    ``intervals`` are the counted events' aware start and end. The window and
    every day boundary are the zone's local midnight moved to UTC, and each
    interval is clipped to the window, so an event crossing either end
    contributes only its inside part and one ending at the window's start
    contributes nothing. ``meeting_count`` counts the events left with a
    length (overlapping ones each count), while the total is the length of
    their union.

    ``by_day`` gives the union's length inside each local day, in minutes. Each
    day's own length is rounded down on its own, so over a period of N days the
    days can add up to at most N-1 minutes less than the total.
    """
    first_midnight = datetime.combine(first, time.min, tzinfo=zone).astimezone(UTC)
    end_midnight = datetime.combine(
        first + timedelta(days=(last - first).days + 1), time.min, tzinfo=zone
    ).astimezone(UTC)
    clipped: list[tuple[datetime, datetime]] = []
    for start, end in intervals:
        low = max(start.astimezone(UTC), first_midnight)
        high = min(end.astimezone(UTC), end_midnight)
        if high > low:
            clipped.append((low, high))
    merged = _merged(clipped)

    total_minutes = sum(
        (end - start for start, end in merged), timedelta()
    ) // timedelta(minutes=1)
    by_day: list[dict[str, Any]] = []
    for offset in range((last - first).days + 1):
        day = first + timedelta(days=offset)
        day_start = datetime.combine(day, time.min, tzinfo=zone).astimezone(UTC)
        day_end = datetime.combine(
            day + timedelta(days=1), time.min, tzinfo=zone
        ).astimezone(UTC)
        length = sum(
            (_overlap(start, end, day_start, day_end) for start, end in merged),
            timedelta(),
        )
        by_day.append(
            {
                "date": day.isoformat(),
                "weekday": weekday_name(day),
                "minutes": length // timedelta(minutes=1),
            }
        )

    return {
        "meeting_count": len(clipped),
        "total_minutes": total_minutes,
        "total": f"{total_minutes // 60}h {total_minutes % 60}m",
        "by_day": by_day,
    }
