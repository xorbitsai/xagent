import copy
import json
import logging
import os
import urllib.parse
import uuid
from datetime import UTC, date, datetime
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any, cast
from zoneinfo import TZPATH, ZoneInfo, available_timezones

from dateutil import parser as _date_parser
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build  # type: ignore
from googleapiclient.errors import HttpError  # type: ignore
from mcp.server.fastmcp import Context, FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import StrictInt

from .annotations import ADDITIVE_WRITE, MOVING_WRITE, OVERWRITING_WRITE, READ_ONLY
from .calendar_free_slots import free_slots as _free_slots
from .calendar_free_slots import parse_instant as _parse_instant
from .calendar_free_slots import window_bounds as _free_slots_window
from .calendar_meeting_time import (
    EXCLUSIONS,
    basis_line,
    exclusion_reason,
    last_week,
    summarize,
    today_in,
)
from .utils import (
    InsufficientScopeError,
)
from .utils import attendees_to_add as _attendees_to_add
from .utils import calendar_day_bounds as _calendar_day_bounds
from .utils import conflict_response as _conflict_response
from .utils import datetime_key_for_comparison as _datetime_key_for_comparison
from .utils import (
    ensure_rrule_prefix,
)
from .utils import incomplete_check_response as _incomplete_check_response
from .utils import (
    is_bare_date,
)
from .utils import merge_scope_error as _merge_scope_error
from .utils import normalize_addresses as _normalize_addresses
from .utils import offset_datetime_string as _offset_datetime_string
from .utils import (
    parse_rrule,
)
from .utils import reject_reversed_window as _reject_reversed_window
from .utils import require_offset_datetime as _require_offset_datetime
from .utils import (
    resolve_zoneinfo,
    setup_proxy_env,
    success_with_capped_dict,
)
from .utils import window_delta_segments as _window_delta_segments

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("calendar-mcp")

# Ensure standard proxy environment variables are set to prevent hanging requests
setup_proxy_env()

mcp = FastMCP("calendar-mcp")

# freebusy.query accepts at most this many calendars per call
# (Google's calendarExpansionMax).
_MAX_ATTENDEES_PER_FREEBUSY_QUERY = 50

# Join URLs from Zoom, Teams, Webex and similar providers are well under this.
# The cap only rejects a value that is clearly not a single link (e.g. a whole
# pasted invitation) before it is written into an attendee-visible event.
_MAX_MEETING_LINK_CHARS = 2048
_MEETING_LINK_LABEL = "Join the meeting: "
# Characters that can sit right before or after a URL in prose or markup
# ("(url)", "<url>", '"url"', "<a href=...>url</a>") without being part of it.
_LINK_OPENING_CHARS = frozenset("([{<>\"'")
_LINK_CLOSING_CHARS = frozenset(")]}<>\"'")
# Sentence punctuation that may follow a URL, when it ends the text or is
# itself followed by whitespace ("Join at <url>.").
_LINK_TRAILING_PUNCTUATION = frozenset(".,;:!?")

# The reply values this connector can set on the caller's own attendee entry
# (Events.attendees[].responseStatus). "needsAction" is the absence of a reply,
# not a reply. A tuple, not a set, so error messages list the values in a fixed
# order.
_RSVP_RESPONSES = ("accepted", "declined", "tentative")


def _is_insufficient_scope_error(exc: Any) -> bool:
    """Whether `exc` is specifically "the access token doesn't have the
    scope this call needs", not just any 403.

    Google's error body can carry this reason on either of two fields,
    and both show up in practice: the legacy `error.errors[].reason ==
    "insufficientPermissions"`, and a newer `error.details[].reason ==
    "ACCESS_TOKEN_SCOPE_INSUFFICIENT"` (an ErrorInfo entry) that a real
    Calendar API 403 for this exact case carries ALONGSIDE the legacy
    one, not instead of it. `HttpError._get_reason` picks one field per
    a fixed priority order (`detail` > `details` > `errors` > `message`)
    to build `exc.error_details`/`str(exc)` - when both are present,
    `details` wins and the legacy reason string is dropped entirely from
    the formatted message. So a plain substring check on `str(exc)` can
    silently stop matching real scope errors the moment Google's backend
    starts including both. Check the parsed body directly instead of
    trusting which one HttpError's own formatting happens to surface.
    """
    try:
        data = json.loads(exc.content.decode("utf-8"))
    except (ValueError, AttributeError):
        return False
    error = data.get("error") if isinstance(data, dict) else None
    if not isinstance(error, dict):
        return False
    for field, reason in (
        ("errors", "insufficientPermissions"),
        ("details", "ACCESS_TOKEN_SCOPE_INSUFFICIENT"),
    ):
        entries = error.get(field)
        if not isinstance(entries, list):
            # A real Google error body always shapes these as arrays -
            # this is defensive against a malformed/unexpected body,
            # which is exactly the "can't tell" case this function
            # already treats as False elsewhere (e.g. non-JSON content).
            continue
        for entry in entries:
            if isinstance(entry, dict) and entry.get("reason") == reason:
                return True
    return False


def _find_conflicts(
    service: Any,
    time_min: str,
    time_max: str,
    attendees: list[str],
    *,
    exclude_event_id: str | None = None,
    check_primary_calendar: bool = True,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Check the caller's primary calendar (when requested) plus each
    attendee's free/busy for anything overlapping [time_min, time_max).

    Delegates the actual interval-overlap comparison to the Google Calendar
    API's timeMin/timeMax semantics rather than parsing/normalizing the
    timestamps locally, so this can't reproduce a timezone-comparison bug.

    Free/busy has no concept of "exclude this event": it only returns raw
    busy time ranges, so a query against a window an attendee is *already*
    busy for (because that's the very event being updated) can't be told
    apart from a genuine conflict here. Callers that aren't moving the event
    to a new window must restrict `attendees` to only the newly-added ones
    (see google_calendar_update_events) rather than relying on this function
    to exclude the event's own footprint on attendee calendars.

    Returns (conflicts, unchecked_attendees). A missing-scope 403 covering
    the whole call raises `InsufficientScopeError` (carrying whatever was
    already confirmed in `conflicts`/`unchecked_attendees` before the
    error) instead of degrading to unchecked and returning normally -
    that's OUR OWN credential's problem, not a per-attendee visibility
    gap, and writing an event whose availability was never actually
    checked would defeat the point of this feature. Every entry that
    does end up in `unchecked_attendees` on a normal return is the
    self-explanatory kind (absent from the response, or its own
    per-attendee error).
    """
    conflicts: list[dict[str, Any]] = []
    unchecked_attendees: list[str] = []

    if check_primary_calendar:
        page_token: str | None = None
        while True:
            try:
                page = (
                    service.events()
                    .list(
                        calendarId="primary",
                        timeMin=time_min,
                        timeMax=time_max,
                        singleEvents=True,
                        orderBy="startTime",
                        pageToken=page_token,
                    )
                    .execute()
                )
            except HttpError as exc:
                if exc.resp.status == 403 and _is_insufficient_scope_error(exc):
                    raise InsufficientScopeError(
                        "Missing the calendar.events permission needed to "
                        "check organizer availability - reconnect the Google "
                        "Calendar connector to grant it. This is a missing "
                        "permission on our own credential, not a real "
                        "scheduling conflict to route around.",
                        conflicts,
                        unchecked_attendees + attendees,
                    ) from exc
                raise

            for item in page.get("items") or []:
                if item.get("status") == "cancelled":
                    continue
                if item.get("transparency") == "transparent":
                    continue
                # A recurring event's instances (from singleEvents=True
                # expansion) carry their OWN id, never the master's - e.g.
                # "<masterId>_<recurrenceStamp>" - so excluding only by `id`
                # never matches when `exclude_event_id` names the master
                # itself (the normal way to address a recurring series).
                # `recurringEventId` is the field Google's own Events
                # resource documents as reporting the master's id on each
                # instance; without also checking it, rescheduling or adding
                # an attendee to a recurring event's master would report the
                # event as conflicting with its own instances.
                if exclude_event_id and exclude_event_id in (
                    item.get("id"),
                    item.get("recurringEventId"),
                ):
                    continue
                # NOTE: declining an invite (attendees[].responseStatus ==
                # "declined" for the organizer's own self entry) is NOT used
                # as a busy/free signal here - Google's own Events docs treat
                # responseStatus and transparency as independent fields, with
                # no documented guarantee that declining clears transparency
                # to "transparent". An earlier version of this check skipped
                # declined events outright, which silently treated a
                # still-opaque declined event as free and permitted a real
                # double booking. `transparency` above is the one field
                # Google actually documents as the busy/free predicate.
                start = item.get("start") or {}
                end = item.get("end") or {}
                conflicts.append(
                    {
                        "calendar": "organizer",
                        "summary": item.get("summary") or "(no title)",
                        "start": start.get("dateTime") or start.get("date"),
                        "end": end.get("dateTime") or end.get("date"),
                    }
                )

            page_token = page.get("nextPageToken")
            if not page_token:
                break

    # freebusy.query caps the number of calendars per call
    # (Google's calendarExpansionMax) - chunk rather than giving up on the
    # whole batch, so a large invite list still gets everyone it can check
    # only. `range(0, 0, N)` is empty, so this is also just a no-op loop
    # when `attendees` is empty.
    for offset in range(0, len(attendees), _MAX_ATTENDEES_PER_FREEBUSY_QUERY):
        batch = attendees[offset : offset + _MAX_ATTENDEES_PER_FREEBUSY_QUERY]
        try:
            freebusy = (
                service.freebusy()
                .query(
                    body={
                        "timeMin": time_min,
                        "timeMax": time_max,
                        "items": [{"id": email} for email in batch],
                    }
                )
                .execute()
            )
        except HttpError as exc:
            if exc.resp.status == 403 and _is_insufficient_scope_error(exc):
                # This connection's OAuth token predates the
                # calendar.freebusy scope (see the
                # 20260907_add_calendar_freebusy_scope migration) and
                # hasn't been reconnected yet. This is OUR OWN
                # credential's problem, not a per-attendee visibility gap
                # (e.g. a specific attendee's calendar being unreadable,
                # which genuinely can't be fixed and still degrades to
                # unchecked below) - proceeding to write an event whose
                # availability was never actually checked would defeat
                # the entire point of this feature, so reject instead of
                # silently booking over a possible conflict. Carrying
                # `conflicts` (e.g. an organizer conflict already found
                # above, before this batch ever ran) lets a caller still
                # report it rather than silently discarding a known
                # problem just because this later, unrelated check also
                # failed.
                raise InsufficientScopeError(
                    "Missing the calendar.freebusy permission needed to "
                    "check attendee availability - reconnect the Google "
                    "Calendar connector to grant it. This is a missing "
                    "permission on our own credential, not a real "
                    "scheduling conflict to route around.",
                    conflicts,
                    # Every attendee from this failed batch onward is
                    # unchecked - every remaining batch would hit this
                    # same scope error too, so there's nothing left to
                    # gain by attempting them.
                    unchecked_attendees + attendees[offset:],
                ) from exc
            raise

        # Google's own calendarList entries are case-normalized; be
        # defensive in case freebusy echoes calendar ids back
        # differently from how the caller supplied them, rather than
        # silently dropping a real conflict/error for that attendee.
        calendars = {
            key.lower(): value
            for key, value in (freebusy.get("calendars") or {}).items()
        }
        for email in batch:
            if email.lower() not in calendars:
                # Not even present in the response - can't tell
                # whether they're free, so don't silently report them
                # as clear.
                unchecked_attendees.append(email)
                continue
            info = calendars[email.lower()] or {}
            if info.get("errors"):
                unchecked_attendees.append(email)
                continue
            for busy in info.get("busy") or []:
                conflicts.append(
                    {
                        "calendar": email,
                        "summary": None,
                        "start": busy.get("start"),
                        "end": busy.get("end"),
                    }
                )

    return conflicts, unchecked_attendees


def _primary_calendar_info(service: Any) -> tuple[str, str]:
    """The connected account's own (email, timezone) for its primary
    calendar - a single calendars().get(calendarId="primary") call serves
    both needs: `id` is the connected account's own address (used to tell
    whether the authenticated caller is actually a given event's
    organizer, since "primary" always means the caller's own calendar,
    never an arbitrary other attendee's or organizer's), and `timeZone`
    is the calendar's configured IANA zone, falling back to UTC if
    somehow absent (Google's Calendar resource always carries a
    timeZone, so this is a defensive last resort, not the expected path).

    Needs the calendar.calendars.readonly scope (see the
    20260909_add_calendar_calendars_readonly_scope migration) - neither
    calendar.events nor calendar.freebusy authorizes calendars.get, per
    Google's own scope reference for that endpoint.
    """
    try:
        calendar = service.calendars().get(calendarId="primary").execute()
    except HttpError as exc:
        if exc.resp.status == 403 and _is_insufficient_scope_error(exc):
            # This connection's OAuth token predates the
            # calendar.calendars.readonly scope. Without the calendar's
            # own identity/timezone, neither an all-day boundary nor a
            # different-organizer conflict check can be safely resolved -
            # reject rather than silently guessing (e.g. defaulting to
            # UTC, or assuming the caller is the organizer), either of
            # which could misjudge the query window or silently skip a
            # real conflict.
            # Raised as InsufficientScopeError rather than a validation
            # ValueError so broad input-validation handlers cannot
            # accidentally swallow a credential failure. Nothing has been
            # confirmed by this helper itself, so both accumulator args
            # are empty.
            raise InsufficientScopeError(
                "Missing the calendar.calendars.readonly permission "
                "needed to look up the calendar's own identity/timezone "
                "for this update - reconnect the Google Calendar "
                "connector to grant it. This is a missing permission on "
                "our own credential, not a real scheduling conflict to "
                "route around.",
                [],
                [],
            ) from exc
        raise
    return calendar.get("id") or "", calendar.get("timeZone") or "UTC"


def _event_boundary(field: Any, tz_name: str) -> str | None:
    """Return a RFC3339 timestamp usable as a freebusy/events.list time
    bound for one side (start or end) of an event.

    Google represents a timed event's boundary as {"dateTime": ...} and an
    all-day event's as {"date": "YYYY-MM-DD"} - timeMin/timeMax require a
    full RFC3339 timestamp with a zone offset, so a bare date needs
    widening.

    A timed boundary's `dateTime` USUALLY already carries its own zone
    offset, but Google's own EventDateTime docs are explicit that this
    isn't guaranteed: "A time zone offset is required unless a time zone
    is explicitly specified in timeZone" - a client (including one that
    isn't this tool) can legally write an offsetless `dateTime` paired
    with a sibling `timeZone` field instead. Comparing that offsetless
    string as if it were self-describing would compare naive against
    aware for what could be the same instant, defeating the overlap math
    this whole module exists to get right - so it must be resolved
    against its own `timeZone` (falling back to the calendar's default,
    `tz_name`, only if this specific field is missing one).

    An all-day event's date is a day on the *calendar's own* calendar, not
    a UTC day - `tz_name` must be that calendar's configured timezone, not
    a hardcoded UTC, or the widened boundary is off by the calendar's own
    UTC offset. All-day events already store both start.date and end.date
    as the correct (exclusive-end) calendar-day range, so no day-arithmetic
    is needed here - just giving each date its own midnight in tz_name.
    """
    if not isinstance(field, dict):
        return None
    date_time = field.get("dateTime")
    if isinstance(date_time, str) and date_time:
        try:
            is_naive = _date_parser.isoparse(date_time).tzinfo is None
        except ValueError:
            return date_time  # malformed - pass through unchanged, as before
        if not is_naive:
            return date_time
        return _offset_datetime_string(date_time, field.get("timeZone") or tz_name)
    date_value = field.get("date")
    if isinstance(date_value, str) and date_value:
        start, _ = _calendar_day_bounds(date_value, tz_name)
        return start
    return None


_GOOGLE_SUPPORTED_RRULE_FREQUENCIES = frozenset(
    {"DAILY", "WEEKLY", "MONTHLY", "YEARLY"}
)


def _normalize_rrule(recurrence: str, dtstart: str, timezone: str | None = None) -> str:
    """Validate `recurrence` and return it as a single RRULE line, with
    the "RRULE:" prefix added if the caller omitted it.

    `timezone`, when given, localizes a naive `dtstart` (e.g. an RFC3339
    dateTime with no UTC offset) before validation, so it can be compared
    against a "Z"-suffixed UNTIL without dateutil rejecting the mismatch.
    """
    parts = parse_rrule(recurrence, dtstart, timezone)
    if parts["FREQ"] not in _GOOGLE_SUPPORTED_RRULE_FREQUENCIES:
        supported = ", ".join(sorted(_GOOGLE_SUPPORTED_RRULE_FREQUENCIES))
        raise ValueError(
            f"Google Calendar does not support FREQ={parts['FREQ']}; "
            f"use one of {supported}"
        )
    return ensure_rrule_prefix(recurrence)


def _classify_event_time(value: str, field_name: str) -> bool:
    """Validate an event time and return whether it is an all-day date."""
    if is_bare_date(value):
        return True
    try:
        _date_parser.isoparse(value)
    except ValueError as exc:
        raise ValueError(
            f"{field_name} must be a valid YYYY-MM-DD date or RFC3339 dateTime"
        ) from exc
    if (
        len(value) < 11
        or value[4] != "-"
        or value[7] != "-"
        or value[10] not in {"T", "t"}
    ):
        raise ValueError(
            f"{field_name} must be a valid YYYY-MM-DD date or RFC3339 dateTime"
        )
    return False


def _merge_recurrence(
    existing_recurrence: list[str] | None, new_rrule: str
) -> list[str]:
    """Build the `recurrence` list for an update: replace the RRULE line(s)
    with `new_rrule`, but keep any EXDATE/RDATE/EXRULE lines already on the
    event (e.g. a previously-cancelled single occurrence) intact.

    Google's `recurrence` field is a flat list of RRULE/EXRULE/RDATE/EXDATE
    lines, not just the RRULE - overwriting the whole list with only the
    new RRULE would silently resurrect any occurrence the user had already
    cancelled.

    The caller validates the fetched recurrence list before this helper is
    reached, so only supported string property lines can be preserved.
    """
    preserved = [
        line
        for line in existing_recurrence or []
        if _recurrence_property_name(line) != "RRULE"
    ]
    return [new_rrule, *preserved]


def _property_header(line: str) -> str:
    """Return the RFC 5545 property header before the first unquoted colon."""
    quoted = False
    for index, character in enumerate(line):
        if character == '"':
            quoted = not quoted
        elif character == ":" and not quoted:
            return line[:index]
    return line


def _property_value(line: str) -> str:
    """Return the content after an RFC 5545 property's first unquoted colon."""
    header = _property_header(line)
    return "" if header == line else line[len(header) + 1 :]


def _property_parameters(header: str) -> list[str]:
    """Split an RFC 5545 property header on unquoted semicolons."""
    parameters: list[str] = []
    current: list[str] = []
    quoted = False
    for character in header:
        if character == '"':
            quoted = not quoted
        if character == ";" and not quoted:
            parameters.append("".join(current))
            current = []
        else:
            current.append(character)
    parameters.append("".join(current))
    return parameters


def _recurrence_property_name(line: str) -> str:
    header = _property_header(line)
    if header == line:
        return ""
    return header.split(";", 1)[0].strip().upper()


def _validated_recurrence_lines(value: Any) -> list[str]:
    """Validate recurrence data fetched from Google before forwarding it."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("the existing event recurrence must be a list")
    allowed = {"RRULE", "EXRULE", "RDATE", "EXDATE"}
    for line in value:
        if not isinstance(line, str):
            raise ValueError(
                "the existing event recurrence contains an unsupported property; "
                "all recurrence lines must be strings"
            )
        if "\r" in line or "\n" in line:
            raise ValueError(
                "the existing event recurrence contains an embedded line break"
            )
        property_name = _recurrence_property_name(line)
        if not property_name:
            raise ValueError(
                "the existing event recurrence contains a malformed property "
                "without a ':' separator"
            )
        if property_name not in allowed:
            raise ValueError(
                "the existing event recurrence contains an unsupported property; "
                "expected RRULE, EXRULE, RDATE, or EXDATE"
            )
    _recurrence_tzids(value)
    return value


def _recurrence_tzids(recurrence_lines: list[Any]) -> set[str]:
    """Return TZID parameter values used by recurrence property lines."""
    tzids: set[str] = set()
    for line in recurrence_lines:
        if not isinstance(line, str):
            continue
        property_header = _property_header(line)
        for parameter in _property_parameters(property_header)[1:]:
            name, separator, value = parameter.partition("=")
            normalized_value = value.strip().strip('"')
            if separator and name.strip().upper() == "TZID":
                if not normalized_value:
                    raise ValueError("recurrence TZID parameter must not be empty")
                tzids.add(normalized_value)
    return tzids


def _validated_stored_boundary(
    side: Any, field_name: str
) -> tuple[str, bool, str | None]:
    """Return a stored EventDateTime value, kind, and optional timezone."""
    if not isinstance(side, dict):
        raise ValueError(
            f"the existing event must contain a valid {field_name} boundary "
            "before its schedule or recurrence can be updated"
        )
    has_date = "date" in side
    has_datetime = "dateTime" in side
    if has_date == has_datetime:
        raise ValueError(
            f"the existing event {field_name} must contain exactly one of "
            "date or dateTime before its schedule or recurrence can be updated"
        )
    key = "date" if has_date else "dateTime"
    value = side.get(key)
    if not isinstance(value, str):
        raise ValueError(
            f"the existing event must contain a valid {field_name} boundary "
            "before its schedule or recurrence can be updated"
        )
    is_all_day = _classify_event_time(value, f"existing event {field_name}")
    if is_all_day != has_date:
        raise ValueError(
            f"the existing event {field_name}.{key} has the wrong value kind"
        )
    timezone = side.get("timeZone")
    if timezone is not None and not isinstance(timezone, str):
        raise ValueError(f"the existing event {field_name}.timeZone must be a string")
    return value, is_all_day, timezone


def _event_time_changed(
    old_value: str | None,
    new_value: str | None,
    *,
    old_timezone: str | None,
    new_timezone: str | None,
) -> bool:
    """Compare event boundaries by value, including their separate timeZones."""
    if old_value is None or new_value is None:
        return old_value != new_value
    try:
        old_key = _date_parser.isoparse(old_value)
        new_key = _date_parser.isoparse(new_value)
    except ValueError:
        return old_value != new_value
    if old_key.tzinfo is None and old_timezone:
        old_key = _date_parser.isoparse(
            _offset_datetime_string(old_value, old_timezone)
        )
    if new_key.tzinfo is None and new_timezone:
        new_key = _date_parser.isoparse(
            _offset_datetime_string(new_value, new_timezone)
        )
    if (old_key.tzinfo is None) != (new_key.tzinfo is None):
        return True
    return bool(old_key != new_key)


@cache
def _iana_timezone_link_targets() -> dict[str, str]:
    """Load canonical IANA link targets from the active tzdata installation."""
    targets: dict[str, str] = {}
    sources: list[str] = []
    for root in TZPATH:
        try:
            sources = (
                (Path(root) / "tzdata.zi").read_text(encoding="utf-8").splitlines()
            )
        except OSError:
            continue
        if sources:
            break
    if not sources:
        try:
            sources = (
                resources.files("tzdata.zoneinfo")
                .joinpath("tzdata.zi")
                .read_text(encoding="utf-8")
                .splitlines()
            )
        except (ModuleNotFoundError, OSError):
            return targets
    for line in sources:
        parts = line.split()
        if len(parts) >= 3 and parts[0] in {"L", "Link"}:
            target, alias = parts[1:3]
            targets[alias.casefold()] = target.casefold()
    return targets


def _canonical_timezone_name(name: str) -> str | None:
    """Return a canonical IANA key without conflating equal rule tables."""
    current = name.casefold()
    if current not in _iana_timezone_names():
        return None
    targets = _iana_timezone_link_targets()
    seen: set[str] = set()
    while current in targets and current not in seen:
        seen.add(current)
        current = targets[current]
    return current


@cache
def _iana_timezone_names() -> frozenset[str]:
    """Return case-normalized names loadable by the active IANA database."""
    return frozenset(name.casefold() for name in available_timezones())


def _timezone_names_equal(left: str | None, right: str | None) -> bool:
    """Compare RFC 5545 timezone names, including true IANA links."""
    if left is None or right is None:
        return left is right
    if left.casefold() == right.casefold():
        return True
    left_name = _canonical_timezone_name(left)
    right_name = _canonical_timezone_name(right)
    return left_name is not None and left_name == right_name


def _require_datetime_matches_timezone(
    value: str, timezone: str, field_name: str
) -> None:
    """Reject an explicit offset whose wall clock contradicts ``timezone``."""
    parsed = _date_parser.isoparse(value)
    if parsed.tzinfo is None:
        return
    zoned = parsed.astimezone(resolve_zoneinfo(timezone))
    if zoned.replace(tzinfo=None) != parsed.replace(tzinfo=None):
        raise ValueError(
            f"{field_name} offset conflicts with timeZone "
            f"{timezone!r}; use a timeZone whose local wall time matches the "
            "dateTime value"
        )


def _reject_nonpositive_event_window(
    start_value: str,
    end_value: str,
    *,
    is_all_day: bool,
    start_timezone: str | None = None,
    end_timezone: str | None = None,
) -> None:
    """Reject an event end that is not after its start.

    Naive dateTimes are localized with their EventDateTime timeZone before
    comparison. This keeps Google-valid naive values comparable with values
    that carry an explicit offset instead of silently allowing a mixed
    aware/naive window through.
    """
    if is_all_day:
        if date.fromisoformat(end_value) <= date.fromisoformat(start_value):
            raise ValueError(
                "the all-day event end must be later than its start; end_time is "
                "exclusive, so use the following date for a one-day event"
            )
        return

    try:
        start_key = _date_parser.isoparse(start_value)
        end_key = _date_parser.isoparse(end_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "start_time and end_time must be valid ISO 8601 dateTimes"
        ) from exc
    if start_key.tzinfo is None and start_timezone:
        start_key = _date_parser.isoparse(
            _offset_datetime_string(start_value, start_timezone)
        )
    if end_key.tzinfo is None and end_timezone:
        end_key = _date_parser.isoparse(
            _offset_datetime_string(end_value, end_timezone)
        )
    try:
        reversed_window = end_key <= start_key
    except TypeError as exc:
        raise ValueError(
            "start_time and end_time must either both include UTC offsets or "
            "have a timezone available for values without an offset"
        ) from exc
    if reversed_window:
        raise ValueError(f"end ({end_value!r}) must be after start ({start_value!r}).")


def _series_has_exceptions(
    service: Any, event_id: str, ical_uid: str | None = None
) -> bool:
    """Return whether Google stores an edited/cancelled instance for a series.

    With ``singleEvents=False``, ``events.list`` returns recurring masters and
    exception resources, without expanding every ordinary generated instance.
    Google does not expose a ``recurringEventId`` server-side list filter, so
    inspect every page client-side and include cancelled resources explicitly.
    """
    page_token: str | None = None
    seen_page_tokens: set[str] = set()
    saw_master = False
    use_ical_uid = (
        ical_uid
        if ical_uid
        and ical_uid.strip()
        and "\r" not in ical_uid
        and "\n" not in ical_uid
        else None
    )
    while True:
        kwargs: dict[str, Any] = {
            "calendarId": "primary",
            "singleEvents": False,
            "showDeleted": True,
            "showHiddenInvitations": True,
            "maxResults": 2500,
            "fields": "items(id,recurringEventId),nextPageToken",
        }
        if use_ical_uid:
            # Every occurrence in one recurring series shares its iCalUID,
            # while each has a distinct Event id. This supported server-side
            # filter avoids walking an unrelated large calendar merely to find
            # the exception resources belonging to this master.
            kwargs["iCalUID"] = use_ical_uid
        if page_token:
            kwargs["pageToken"] = page_token
        page = service.events().list(**kwargs).execute()
        if not isinstance(page, dict):
            raise ValueError("Google Calendar returned an invalid event list")
        items = page.get("items", [])
        if not isinstance(items, list):
            raise ValueError("Google Calendar returned an invalid event list")
        for item in items:
            if not isinstance(item, dict):
                raise ValueError("Google Calendar returned an invalid event list")
            recurring_event_id = item.get("recurringEventId")
            if recurring_event_id is not None and not isinstance(
                recurring_event_id, str
            ):
                raise ValueError("Google Calendar returned an invalid event list")
            if item.get("id") == event_id:
                saw_master = True
            if recurring_event_id == event_id:
                return True
        next_page_token = page.get("nextPageToken")
        if next_page_token is None or next_page_token == "":
            if not saw_master:
                raise ValueError(
                    "Google Calendar's exception scan did not return the recurring "
                    "master event; refusing to change its recurrence schedule"
                )
            return False
        if not isinstance(next_page_token, str):
            raise ValueError("Google Calendar returned an invalid event list")
        if next_page_token in seen_page_tokens:
            raise ValueError(
                "Google Calendar returned a repeated event-list page token"
            )
        seen_page_tokens.add(next_page_token)
        page_token = next_page_token


def _has_own_utc_offset(dt_string: str) -> bool:
    """Whether an RFC3339 dateTime string carries its own explicit UTC
    offset or "Z" suffix, as opposed to a naive local time meant to be
    paired with a separate timeZone field. Used to avoid stamping a
    possibly-different reused timeZone onto a value that's already
    fully self-describing.
    """
    try:
        return _date_parser.isoparse(dt_string).tzinfo is not None
    except ValueError:
        return False


def _event_side(event: dict[str, Any], side: str) -> dict[str, Any]:
    """Return `event[side]` as a dict, or {} if it's absent or not
    actually a dict (a malformed fetched event could carry a truthy
    non-dict value there, e.g. a list) - `event.get(side) or {}` alone
    only guards the absent/falsy case, not a truthy non-dict one, and a
    subsequent `.get(...)` on it would crash with an unhelpful raw
    AttributeError.
    """
    value = event.get(side)
    return value if isinstance(value, dict) else {}


def _stamp_timezone(
    event: dict[str, Any],
    side: str,
    current_value: str | None,
    timezone: str,
    *,
    force: bool,
) -> None:
    """Write `timezone` onto ``event[side]["timeZone"]``, skipping only
    when doing so would be malformed or, for a non-recurring event,
    redundant.

    Skipped entirely when `current_value` is None or a bare date: the
    former has no usable EventDateTime value, while an all-day date must
    not carry a timeZone. Stamping either would create a malformed payload.

    Otherwise skipped only when `force` is False and `current_value`
    already carries its own UTC offset, to avoid a possibly-disagreeing
    zone on a field Google only requires unconditionally for a
    *recurring* event (`force=True`, passed by the recurrence branch) -
    Google's own EventDateTime reference states timeZone is required for
    a recurring event regardless of any offset already in dateTime, since
    the offset fixes this occurrence's instant while timeZone governs how
    the recurrence itself expands (e.g. across DST transitions); they are
    not redundant. For a plain reschedule timeZone is merely optional, so
    it's skipped there instead when the value is already self-describing.
    """
    if current_value is None or is_bare_date(current_value):
        return
    if not force and _has_own_utc_offset(current_value):
        return
    event[side] = _event_side(event, side)
    event[side]["timeZone"] = timezone


def _resolve_side(
    event: dict[str, Any], side: str, new_value: str | None
) -> tuple[str | None, bool]:
    """Apply `new_value` (a start_time/end_time argument) to
    ``event[side]`` if given, writing it under "date" or "dateTime"
    depending on its shape, then return `(current_value, is_all_day)` for
    that side as it now stands: `current_value` is the actual "dateTime"/
    "date" string on the event (whether just written or already there),
    and `is_all_day` is whether that value is a bare date.

    Applying this once per side (rather than separate near-identical
    start/end blocks) means a fix to this logic - e.g. the bare-date
    whitespace-stripping fix - only has to be made once to cover both.
    """
    if new_value is not None:
        normalized = new_value.strip()
        is_all_day = _classify_event_time(normalized, f"{side}_time")
        if is_all_day:
            event[side] = {"date": normalized}
        else:
            event[side] = {"dateTime": normalized}
    side_data = _event_side(event, side)
    current_value = side_data.get("dateTime") or side_data.get("date")
    return current_value, current_value is not None and is_bare_date(current_value)


def _validate_retained_rrules_for_kind_conversion(
    recurrence_lines: list[str], start_value: str, timezone: str | None
) -> None:
    """Validate retained RRULE bodies when DTSTART changes value type.

    Auxiliary recurrence properties are rejected before this helper runs.
    ``parse_rrule`` owns the DTSTART value-type and time-part validation.
    """
    for line in recurrence_lines:
        parse_rrule(_property_value(line), start_value, timezone)


def get_calendar_service() -> Any:
    token = os.environ.get("GOOGLE_ACCESS_TOKEN")
    refresh_token = os.environ.get("GOOGLE_REFRESH_TOKEN")
    client_id = os.environ.get("GOOGLE_CLIENT_ID")
    client_secret = os.environ.get("GOOGLE_CLIENT_SECRET")

    if not token:
        raise ValueError("GOOGLE_ACCESS_TOKEN environment variable is missing")

    creds_kwargs = {"token": token}
    if refresh_token and client_id and client_secret:
        creds_kwargs.update(
            {
                "refresh_token": refresh_token,
                "client_id": client_id,
                "client_secret": client_secret,
                "token_uri": "https://oauth2.googleapis.com/token",
            }
        )

    credentials = Credentials(**creds_kwargs)
    return build("calendar", "v3", credentials=credentials)


def _search_boundary_kind(field: Any) -> tuple[str, str | None] | None:
    """Classify one event boundary by the shape of its own value.

    Returns ("all_day", date_string) for a valid bare date, ("timed", None)
    for a non-empty `dateTime`, and None when the side is missing, is not a
    dict, or carries neither a valid date nor a `dateTime`. The shape alone
    decides only the kind; it does not validate a timed value. An all-day date
    has no instant to resolve without inventing one, so callers compare two
    all-day instances as dates and treat a date against a timed boundary as a
    kind change instead of collapsing the date into a time zone's midnight;
    timed sides are resolved separately with `_event_boundary_key`, and an
    unresolvable result is treated as unknown, never as a usable instant.
    """
    if not isinstance(field, dict):
        return None
    date_time = field.get("dateTime")
    if isinstance(date_time, str) and date_time:
        return ("timed", None)
    date_value = field.get("date")
    if isinstance(date_value, str) and is_bare_date(date_value):
        return ("all_day", date_value)
    return None


def _event_boundary_key(field: Any, tz_name: str) -> datetime | None:
    """Resolve a timed event boundary (start or originalStartTime) to the
    instant it denotes.

    Reuses `_event_boundary` so the existing resolution rules stay in one
    place: a `dateTime` that carries its own offset keeps it (even when the
    same object's `timeZone` names a different, organizer-owned zone), an
    offsetless `dateTime` is read in its sibling `timeZone`, and only when that
    sibling is absent does it fall back to `tz_name`, the zone the search
    response reports for the calendar. All-day dates never reach this helper;
    `_search_boundary_kind` keeps them as dates.
    `datetime_key_for_comparison` then treats equivalent spellings ("Z" vs
    "+00:00", differing offsets, fractional seconds) as the same instant.
    Returns None, rather than a guessed instant, when the value cannot be
    resolved - malformed data, an unknown zone, or a wall time skipped by a
    daylight-saving transition - so callers never report a rescheduling from a
    value they could not read.
    """
    try:
        boundary = _event_boundary(field, tz_name)
    except (TypeError, ValueError):
        return None
    if boundary is None:
        return None
    key = _datetime_key_for_comparison(boundary)
    return key if isinstance(key, datetime) else None


def _search_event_local_time(field: Any, tz_name: str) -> str | None:
    """Render one event boundary as the wall-clock time a person in the
    calendar's `tz_name` would read: an ISO 8601 string with that zone's offset
    for a timed boundary, or the untouched YYYY-MM-DD date for an all-day one
    (which has no clock time to convert). None when the boundary cannot be
    resolved instead of an invented time.
    """
    kind = _search_boundary_kind(field)
    if kind is None:
        return None
    if kind[0] == "all_day":
        return kind[1]
    point = _event_boundary_key(field, tz_name)
    if point is None:
        return None
    try:
        zone = resolve_zoneinfo(tz_name)
    except ValueError:
        return None
    return point.astimezone(zone).isoformat()


def _search_event_was_rescheduled(event: dict[str, Any], tz_name: str) -> bool:
    """Whether a recurring instance's current start differs from the start it
    was originally scheduled for.

    Google adds `originalStartTime` only to a recurring series' instances, so
    an event without a usable one has nothing to compare and is not treated as
    moved. Each side is classified by its own shape first: two all-day dates
    compare as calendar dates (never as widened midnights, which can collapse
    around a zone's skipped day), and two timed boundaries compare as the
    instants they denote via `_event_boundary_key` (never as raw strings). A
    date against a timed boundary is a kind change and counts as rescheduled
    only when the timed side resolves to a real instant; an unresolvable timed
    value keeps this False instead of turning "can't tell" into a positive
    answer. A side that cannot be classified at all also keeps this False.
    """
    original_start = event.get("originalStartTime")
    current_start = event.get("start")
    original_kind = _search_boundary_kind(original_start)
    current_kind = _search_boundary_kind(current_start)
    if original_kind is None or current_kind is None:
        return False
    if original_kind[0] != current_kind[0]:
        timed_field = original_start if original_kind[0] == "timed" else current_start
        return _event_boundary_key(timed_field, tz_name) is not None
    if original_kind[0] == "all_day":
        return original_kind[1] != current_kind[1]
    original_key = _event_boundary_key(original_start, tz_name)
    current_key = _event_boundary_key(current_start, tz_name)
    if original_key is None or current_key is None:
        return False
    return original_key != current_key


def _normalize_search_event(event: Any, tz_name: str) -> Any:
    """Return one events.list item with four small fields added and every
    original field/value kept exactly as Google sent it.

    `local_start`/`local_end` are wall-clock renderings in `tz_name` (the zone
    the search response reports for the calendar), `local_timezone` is that
    zone, and `rescheduled` is whether this recurring instance actually moved.
    The copy is shallow and per event, so no full event is duplicated and the
    provider response is not mutated in place.
    """
    if not isinstance(event, dict):
        return event
    normalized = dict(event)
    normalized["local_start"] = _search_event_local_time(event.get("start"), tz_name)
    normalized["local_end"] = _search_event_local_time(event.get("end"), tz_name)
    normalized["local_timezone"] = tz_name
    normalized["rescheduled"] = _search_event_was_rescheduled(event, tz_name)
    return normalized


@mcp.tool(annotations=READ_ONLY)
def google_calendar_search_events(
    query: str | None = None,
    time_min: str | None = None,
    time_max: str | None = None,
    max_results: int = 10,
) -> str:
    """
    Search and list Google Calendar events with optional query and label filters.
    For total meeting time or the number of meetings over whole days, call google_calendar_meeting_time instead of adding up events from this tool.
    Optionally filter by time_min and time_max (RFC3339 formatted, e.g., '2024-01-01T00:00:00Z').
    Every returned event keeps Google's original fields and adds local_start,
    local_end, local_timezone and rescheduled. local_start/local_end are the
    event's start and end as wall-clock times in local_timezone, the time zone
    the calendar reports for the search: timed events use an ISO 8601 string
    with its offset, all-day events keep their YYYY-MM-DD date. If a local time
    cannot be resolved, its local field is null; fall back to the event's own
    start or end instead of inventing a time. Report event times to the user in
    local_timezone.
    rescheduled is true only when a recurring instance's original start differs
    from its current start; describe an occurrence as moved or rescheduled only
    when rescheduled is true.
    An event is cancelled only when its status is "cancelled"; rescheduled being
    true does not mean the occurrence was cancelled.
    """
    try:
        service = get_calendar_service()
        # events.list already defaults to the calendar's own time zone and reports
        # it on the response, so no calendars().get() metadata read (and its
        # permission) is needed before listing events.
        kwargs = {
            "calendarId": "primary",
            "maxResults": max_results,
            "singleEvents": True,
            "orderBy": "startTime",
        }

        if time_min:
            kwargs["timeMin"] = time_min
        if time_max:
            kwargs["timeMax"] = time_max
        if query:
            kwargs["q"] = query

        events_result = service.events().list(**kwargs).execute()
        calendar_timezone = events_result.get("timeZone") or "UTC"
        events = [
            _normalize_search_event(event, calendar_timezone)
            for event in events_result.get("items", [])
        ]

        return json.dumps({"status": "success", "events": events})

    except Exception as e:
        logger.error(f"Error listing events: {e}")
        return json.dumps({"status": "error", "message": str(e)})


_MEETING_TIME_MAX_DAYS = 92

# The only fields counting needs: the start and end to clip and time, the type,
# the attendee fields that say who else is on the event and how the user
# answered, and the whole organizer. Google leaves out a boolean at its default
# value and an object it empties; self, resource and organizer all default to
# false, which is the value this code reads as "not that", and organizer.email
# is optional ("if available") even for an outside organizer, so asking for
# organizer(email,self) can answer with no organizer at all, and a dropped
# false self would read as "not the user". Only the organizer object itself
# says there is one; whether it is the user comes from its own self and the
# user's own attendee entry.
_MEETING_TIME_FIELDS = (
    "nextPageToken,items(start,end,eventType,"
    "attendees(email,self,resource,responseStatus,organizer),"
    "organizer)"
)


def _meeting_time_date(name: str, value: str) -> date:
    """One YYYY-MM-DD argument as a date, or a ValueError saying what to pass."""
    if not is_bare_date(value):
        raise ValueError(
            f"{name} must be a YYYY-MM-DD date such as 2026-12-07. "
            "Pass both start_date and end_date, or neither for last week."
        )
    return date.fromisoformat(value.strip())


def _meeting_time_period(
    start_date: str | None, end_date: str | None
) -> tuple[date, date] | None:
    """The inclusive period to count, or None to count last week.

    Both dates or neither, end on or after start, and at most 92 days counting
    both ends. Each rejection says what to pass instead.
    """
    if start_date is None and end_date is None:
        return None
    if start_date is None or end_date is None:
        raise ValueError(
            "Pass both start_date and end_date as YYYY-MM-DD, or neither for last week."
        )
    first = _meeting_time_date("start_date", start_date)
    last = _meeting_time_date("end_date", end_date)
    if last < first:
        raise ValueError(
            f"end_date {last.isoformat()} is before start_date "
            f"{first.isoformat()}; pass an end_date on or after start_date."
        )
    days = (last - first).days + 1
    if days > _MEETING_TIME_MAX_DAYS:
        raise ValueError(
            f"{first.isoformat()} to {last.isoformat()} is {days} days; pass at "
            f"most {_MEETING_TIME_MAX_DAYS} days, both ends included. For a "
            "longer period, tell the user it counts at most "
            f"{_MEETING_TIME_MAX_DAYS} days at a time; do not shorten the "
            "period or add up several calls."
        )
    return first, last


def _meeting_time_events(
    service: Any, time_min: str, time_max: str
) -> list[dict[str, Any]]:
    """Every expanded event instance that overlaps [time_min, time_max).

    The loop follows `nextPageToken` until a response has none, including from
    an empty page, so no event of the period is left out. `pageToken` starts as
    None, which googleapiclient drops from the request.
    """
    events: list[dict[str, Any]] = []
    page_token: str | None = None
    while True:
        page = (
            service.events()
            .list(
                calendarId="primary",
                timeMin=time_min,
                timeMax=time_max,
                singleEvents=True,
                maxResults=2500,
                fields=_MEETING_TIME_FIELDS,
                pageToken=page_token,
            )
            .execute()
        )
        events.extend(page.get("items", []))
        page_token = page.get("nextPageToken")
        if not page_token:
            return events


@mcp.tool(annotations=READ_ONLY)
def google_calendar_meeting_time(
    start_date: str | None = None,
    end_date: str | None = None,
) -> str:
    """
    How many hours of meetings and how many meetings the user had (or has) over whole days on their primary Google Calendar, computed with fixed rules. For "last week", call it with no dates: it uses Monday to Sunday of the previous week in the calendar's time zone.

    Use this instead of google_calendar_search_events when the user asks for total meeting time, the number of meetings, or which day had the most meeting time over a period. For any period other than last week, pass start_date and end_date as YYYY-MM-DD days in the calendar's time zone, both included, at most 92 days. It applies only its fixed rules (see basis) and cannot filter by person, title or response; use google_calendar_search_events for those questions.

    Answer with total and meeting_count exactly as returned and include basis so the user knows what was counted. Do not add up, recount or adjust events yourself; by_day and excluded are there to explain the total. When it returns an error about a date argument, fix that argument as the message says and call it again, unless the message says to tell the user; any other error, such as one Google returns or a time it cannot read on an event, means the total could not be worked out and is for the user to hear. Either way, do not add the total up from the events google_calendar_search_events returns.
    """
    try:
        period = _meeting_time_period(start_date, end_date)
        service = get_calendar_service()
        # events.list already reports the calendar's own time zone on the
        # response, so no calendars().get() metadata read (and its permission)
        # is needed to find out which "last week" the user means.
        time_zone = (
            service.events()
            .list(calendarId="primary", maxResults=1, fields="timeZone")
            .execute()["timeZone"]
        )
        zone = resolve_zoneinfo(time_zone)
        first, last = period or last_week(today_in(zone))
        time_min, time_max = _calendar_day_bounds(
            first.isoformat(), time_zone, days=(last - first).days + 1
        )

        excluded = {exclusion.key: 0 for exclusion in EXCLUSIONS}
        intervals: list[tuple[datetime, datetime]] = []
        for event in _meeting_time_events(service, time_min, time_max):
            reason = exclusion_reason(event)
            if reason is not None:
                excluded[reason] += 1
                continue
            start = _event_boundary_key(event["start"], time_zone)
            end = _event_boundary_key(event["end"], time_zone)
            if start is None or end is None:
                raise ValueError(
                    "Could not read the start or end time of an event on the calendar."
                )
            intervals.append((start, end))

        return json.dumps(
            {
                "status": "success",
                "period": {
                    "start_date": first.isoformat(),
                    "end_date": last.isoformat(),
                    "time_zone": time_zone,
                },
                **summarize(intervals, first, last, zone),
                "excluded": excluded,
                "basis": basis_line(first, last, time_zone),
            }
        )

    except HttpError as e:
        message = f"Google Calendar returned HTTP {e.status_code}: {e.reason}"
        logger.error(f"Error computing meeting time: {message}")
        return json.dumps({"status": "error", "message": message})

    except Exception as e:
        logger.error(f"Error computing meeting time: {e}")
        return json.dumps({"status": "error", "message": str(e)})


_FREE_SLOTS_DEFAULT_DURATION_MINUTES = 30
_FREE_SLOTS_DEFAULT_SLOT_COUNT = 3
_FREE_SLOTS_MAX_SLOT_COUNT = 20


class _FreeSlotsUnverified(Exception):
    """Google Calendar did not return complete free/busy evidence."""


class _FreeSlotsInsufficientScope(_FreeSlotsUnverified):
    """Google confirmed that the connector's access token lacks a scope."""


def _free_slots_read_error(
    exc: Exception, fallback: str, permission: str
) -> _FreeSlotsUnverified:
    if (
        isinstance(exc, HttpError)
        and exc.resp.status == 403
        and _is_insufficient_scope_error(exc)
    ):
        return _FreeSlotsInsufficientScope(
            f"Google Calendar is missing permission to {permission}. "
            "Reconnect the Google Calendar connector, then try again."
        )
    return _FreeSlotsUnverified(fallback)


def _free_slots_request(duration_minutes: Any, slot_count: Any) -> tuple[int, int]:
    """The two numeric limits, or a ValueError naming the wrong one."""
    if (
        not isinstance(duration_minutes, int)
        or isinstance(duration_minutes, bool)
        or duration_minutes <= 0
    ):
        raise ValueError(
            "duration_minutes must be a whole number of minutes greater than 0."
        )
    if (
        not isinstance(slot_count, int)
        or isinstance(slot_count, bool)
        or not 1 <= slot_count <= _FREE_SLOTS_MAX_SLOT_COUNT
    ):
        raise ValueError(
            f"slot_count must be a whole number from 1 to {_FREE_SLOTS_MAX_SLOT_COUNT}."
        )
    return duration_minutes, slot_count


def _free_slots_meta_timezone(ctx: Any) -> str | None:
    """The host-trusted `toby_requester_timezone` of this request, if any.

    Read from `ctx.request_context.meta`, which only the MCP host fills in;
    the model cannot write it. Absent when the tool runs without a request
    context (as the standalone calendar server does), or when the host sends
    no such metadata, so the calendar's own time zone stays the fallback.
    """
    if ctx is None:
        return None
    try:
        meta = ctx.request_context.meta
    except Exception:
        return None
    if meta is None:
        return None
    if isinstance(meta, dict):
        value = meta.get("toby_requester_timezone")
    else:
        value = getattr(meta, "toby_requester_timezone", None)
        if value is None:
            extra = getattr(meta, "model_extra", None)
            if isinstance(extra, dict):
                value = extra.get("toby_requester_timezone")
    if not isinstance(value, str):
        return None
    name = value.strip()
    return name or None


def _free_slots_zone(timezone: str | None, ctx: Any) -> tuple[str, ZoneInfo] | None:
    """The explicit argument, else the trusted requester time zone.

    An empty string means the caller did not name one; None is tolerated
    for direct Python callers. Anything else that cannot be resolved is a
    ValueError (the caller named it); an unresolvable trusted value is
    logged and skipped rather than reported as the user's time zone.
    """
    if timezone not in (None, ""):
        if not isinstance(timezone, str) or not timezone.strip():
            raise ValueError(
                "timezone must be an IANA time zone name such as Europe/Berlin."
            )
        name = timezone.strip()
        return name, resolve_zoneinfo(name)
    requester_zone = _free_slots_meta_timezone(ctx)
    if requester_zone is None:
        return None
    try:
        return requester_zone, resolve_zoneinfo(requester_zone)
    except ValueError:
        logger.warning(
            "Ignoring an unrecognized requester timezone: %r", requester_zone
        )
        return None


def _free_slots_calendar_zone(service: Any) -> tuple[str, ZoneInfo]:
    """The calendar's own time zone from the events.list response.

    This is the same read google_calendar_meeting_time uses; it reports the
    zone the calendar itself runs in. A missing or unusable value is
    unverified, never a made-up UTC.
    """
    try:
        response = (
            service.events()
            .list(calendarId="primary", maxResults=1, fields="timeZone")
            .execute()
        )
    except Exception as exc:
        raise _free_slots_read_error(
            exc, "Could not read the calendar's time zone.", "read calendar events"
        ) from exc
    name = response.get("timeZone") if isinstance(response, dict) else None
    if not isinstance(name, str) or not name.strip():
        raise _FreeSlotsUnverified(
            "No time zone is available for this calendar; pass the user's time "
            "zone to find free slots."
        )
    name = name.strip()
    try:
        return name, resolve_zoneinfo(name)
    except ValueError as exc:
        raise _FreeSlotsUnverified(
            "The calendar reports a time zone that cannot be used; pass the "
            "user's time zone to find free slots."
        ) from exc


def _free_slots_primary_id(service: Any) -> str:
    """The connected account's actual primary calendar id.

    FreeBusy is queried with this id and its response is read under the same
    id, so an alias ("primary") or another calendar can never be mistaken for
    the user's own calendar. A read failure, an empty id or only the alias is
    unverified.
    """
    try:
        info = service.calendars().get(calendarId="primary").execute()
    except Exception as exc:
        raise _free_slots_read_error(
            exc,
            "Could not read the primary calendar id.",
            "read primary calendar details",
        ) from exc
    calendar_id = info.get("id") if isinstance(info, dict) else None
    if (
        not isinstance(calendar_id, str)
        or not calendar_id.strip()
        or calendar_id.strip().lower() == "primary"
    ):
        raise _FreeSlotsUnverified(
            "The connected account has no readable primary calendar id."
        )
    return calendar_id.strip()


def _free_slots_busy(
    service: Any, calendar_id: str, start: datetime, end: datetime
) -> list[tuple[datetime, datetime]]:
    """The primary calendar's busy ranges, only from a complete response.

    Every piece of evidence is checked before any slot is computed: the
    response must cover [start, end), must name `calendar_id` itself rather
    than the "primary" alias or another calendar, must have no per-calendar
    error, must carry a `busy` list, and every busy range must be an
    offset-bearing range of positive length. Anything less is unverified, so
    missing data can never read as a free calendar.
    """
    try:
        response = (
            service.freebusy()
            .query(
                body={
                    "timeMin": start.isoformat(),
                    "timeMax": end.isoformat(),
                    "items": [{"id": calendar_id}],
                }
            )
            .execute()
        )
    except Exception as exc:
        raise _free_slots_read_error(
            exc,
            "The Google Calendar free/busy query failed.",
            "read calendar availability",
        ) from exc

    if not isinstance(response, dict):
        raise _FreeSlotsUnverified("The free/busy response could not be read.")
    response_min = _parse_instant(response.get("timeMin"))
    response_max = _parse_instant(response.get("timeMax"))
    if response_min is None or response_max is None:
        raise _FreeSlotsUnverified(
            "The free/busy response did not cover the whole requested window."
        )
    response_min = response_min.astimezone(UTC)
    response_max = response_max.astimezone(UTC)
    if response_min > start or response_max < end:
        raise _FreeSlotsUnverified(
            "The free/busy response did not cover the whole requested window."
        )

    calendars = response.get("calendars")
    if not isinstance(calendars, dict):
        raise _FreeSlotsUnverified("The free/busy response has no calendars.")
    if calendar_id not in calendars:
        raise _FreeSlotsUnverified(
            "The free/busy response does not include the primary calendar."
        )
    entry = calendars[calendar_id]
    if not isinstance(entry, dict):
        raise _FreeSlotsUnverified(
            "The primary calendar's free/busy data could not be read."
        )
    if entry.get("errors", []) != []:
        raise _FreeSlotsUnverified(
            "Google Calendar reported an error for the primary calendar."
        )
    busy = entry.get("busy")
    if not isinstance(busy, list):
        raise _FreeSlotsUnverified(
            "The free/busy response has no busy list for the primary calendar."
        )

    intervals: list[tuple[datetime, datetime]] = []
    for item in busy:
        item_start = _parse_instant(
            item.get("start") if isinstance(item, dict) else None
        )
        item_end = _parse_instant(item.get("end") if isinstance(item, dict) else None)
        if item_start is None or item_end is None:
            raise _FreeSlotsUnverified(
                "The free/busy response contains a busy interval that could not "
                "be read."
            )
        item_start = item_start.astimezone(UTC)
        item_end = item_end.astimezone(UTC)
        if item_end <= item_start:
            raise _FreeSlotsUnverified(
                "The free/busy response contains a busy interval that could not "
                "be read."
            )
        intervals.append((item_start, item_end))
    return intervals


@mcp.tool(annotations=READ_ONLY)
def google_calendar_find_free_slots(
    window_start: str,
    window_end: str,
    duration_minutes: StrictInt = _FREE_SLOTS_DEFAULT_DURATION_MINUTES,
    slot_count: StrictInt = _FREE_SLOTS_DEFAULT_SLOT_COUNT,
    timezone: str = "",
    ctx: Context | None = None,
) -> dict[str, Any]:
    """
    Find free appointment slots on the user's primary Google Calendar inside a named window. Use this tool for a standalone request to find free time.

    Pass window_start and window_end as explicit local ISO 8601 date-times with a time of day, such as 2026-12-22T09:00, in the user's time zone. Resolve a weekday the user names (such as Thursday) to its explicit date using the trusted current date of this conversation. Ask when the request has no date or clock time, or when the day it means is ambiguous; never guess a missing day or time. When the window crosses a daylight-saving fold, pass the matching UTC offset to say which side of the fold is meant; a bare local time that is skipped or repeated is rejected.

    timezone is only for a time zone the user states in this conversation. Otherwise the host's trusted requester time zone is used, then the calendar's own time zone; the returned timezone says which one was used. duration_minutes is how long each slot must be (default 30) and slot_count the most slots to return (default 3, at most 20).

    Returns status "success" with slots as local start/end pairs, earliest first, plus timezone, window_start, window_end, duration_minutes and slot_count. A window with fewer free slots than requested is still success with the slots that fit, so tell the user how many were actually found. status "unverified" means Google Calendar did not return complete free/busy data or could not be read: tell the user availability could not be verified, and never say the user is free. If reason is "insufficient_scope", ask the user to reconnect the Google Calendar connector. status "invalid" means an argument is wrong: fix what the message names and call again.
    """
    unverified = {"status": "unverified", "slots": []}
    try:
        duration_minutes, slot_count = _free_slots_request(duration_minutes, slot_count)
        zone_choice = _free_slots_zone(timezone, ctx)
    except ValueError as exc:
        return {"status": "invalid", "message": str(exc), "slots": []}

    try:
        service = get_calendar_service()
        if zone_choice is None:
            zone_name, zone = _free_slots_calendar_zone(service)
        else:
            zone_name, zone = zone_choice
        try:
            start, end = _free_slots_window(window_start, window_end, zone)
        except ValueError as exc:
            return {"status": "invalid", "message": str(exc), "slots": []}
        calendar_id = _free_slots_primary_id(service)
        busy = _free_slots_busy(service, calendar_id, start, end)
        found = _free_slots(start, end, busy, duration_minutes, slot_count)
        return {
            "status": "success",
            "timezone": zone_name,
            "window_start": start.astimezone(zone).isoformat(),
            "window_end": end.astimezone(zone).isoformat(),
            "duration_minutes": duration_minutes,
            "slot_count": slot_count,
            "slots": [
                {
                    "start": slot_start.astimezone(zone).isoformat(),
                    "end": slot_end.astimezone(zone).isoformat(),
                }
                for slot_start, slot_end in found
            ],
        }

    except _FreeSlotsInsufficientScope as exc:
        return {**unverified, "message": str(exc), "reason": "insufficient_scope"}
    except _FreeSlotsUnverified as exc:
        logger.warning("Free/busy evidence is incomplete: %s", exc)
        return {**unverified, "message": str(exc)}

    except Exception as exc:
        logger.error(f"Error finding free slots: {exc}")
        return {
            "status": "unverified",
            "message": "Google Calendar could not be read for free slots.",
            "slots": [],
        }


def _add_conference_request(event: dict[str, Any]) -> None:
    event["conferenceData"] = {
        "createRequest": {
            "requestId": uuid.uuid4().hex,
            "conferenceSolutionKey": {"type": "hangoutsMeet"},
        }
    }


def _create_request_status_code(conference_data: dict[str, Any]) -> str | None:
    """Safely read conferenceData.createRequest.status.statusCode, or None
    if any part of that path is absent or explicitly null.

    Shared by _needs_conference_request (decides whether to retry) and
    _event_response (decides what to tell the caller): this exact chain has
    already needed two separate null-safety fixes (a missing conferenceData,
    then a missing conferenceSolution.key -- an unrelated field, but caught
    by the same class of review), each landing in only one of the two
    call sites at a time because the logic lived in two places. Keeping one
    copy means a future defensive-parsing fix only has to land once.
    """
    create_request = conference_data.get("createRequest") or {}
    return (create_request.get("status") or {}).get("statusCode")


def _needs_conference_request(event: dict[str, Any]) -> bool:
    """True if add_google_meet should (re)send a createRequest.

    Checks two signals, in order. First, a legacy `hangoutLink` with no
    `conferenceData` at all (predates the conferenceData API) counts as
    already resolved -- False, so it isn't clobbered by a duplicate
    conference. Otherwise: True when the event has no conferenceData at
    all, or when the only conferenceData present is a createRequest whose
    status.statusCode is "failure". Everything else returns False, so it's
    left untouched: a still-*pending* createRequest (status.statusCode ==
    "pending" -- which, like a failed one, has no entryPoints/
    conferenceSolution yet, so those fields alone can't be used to tell
    "safe to retry" apart from "do not clobber the in-flight request"); an
    already-resolved conference (its createRequest, if it went through one
    at all, carries status.statusCode == "success", or there's no
    createRequest key at all for a conference attached some other way --
    e.g. a Zoom add-on).
    """
    if event.get("hangoutLink"):
        return False
    conference_data = event.get("conferenceData") or {}
    if not conference_data:
        return True
    return _create_request_status_code(conference_data) == "failure"


def _apply_conference_request(event: dict[str, Any], add_google_meet: bool) -> bool:
    """Mutates event in place: attaches a fresh Meet createRequest when
    add_google_meet=True and _needs_conference_request(event) says one isn't
    already in flight or resolved. A no-op (no error, no signal in the
    response) if the event already has a *non*-Meet conference (e.g. Zoom) --
    see the add_google_meet docstring on the public tools.

    Returns whether a createRequest was actually added to `event` this call
    -- the caller's raw add_google_meet argument isn't enough on its own to
    tell whether this specific request's body ended up carrying one (it may
    have been a no-op), which matters for _error_message: blaming a Meet
    conference request for a failure is only accurate when this call's body
    actually contained one.
    """
    if add_google_meet and _needs_conference_request(event):
        _add_conference_request(event)
        return True
    return False


def _api_call_kwargs(event: dict[str, Any], notify_attendees: bool) -> dict[str, Any]:
    """Build the conferenceDataVersion/sendUpdates kwargs for insert()/update().

    conferenceDataVersion is always sent as 1: it only declares that the caller
    understands conference data, it does not request or remove a conference by
    itself (that's driven by whether `body` carries a createRequest). Omitting it
    (or sending 0) makes Google ignore any conferenceData already in the body,
    which would silently drop an event's existing Meet link on every update that
    doesn't also pass add_google_meet=True.
    """
    return {
        "conferenceDataVersion": 1,
        "sendUpdates": "all" if notify_attendees and event.get("attendees") else "none",
    }


def _validated_meeting_link(
    meeting_link: str | None, add_google_meet: bool
) -> str | None:
    """Validate an external meeting link before any Calendar API call.

    Returns the stripped link, or None when no link was given. Raising here
    (rather than after the conflict check) keeps a malformed value from ever
    reaching an attendee's invitation, and keeps a rejected call from making
    any request at all.
    """
    if meeting_link is None:
        return None
    link = meeting_link.strip()
    if not link:
        return None
    if add_google_meet:
        raise ValueError(
            "meeting_link cannot be combined with add_google_meet=True: the "
            "event already gets its video link from meeting_link, and adding a "
            "Google Meet conference would give attendees two different places "
            "to join. Nothing was written; retry with add_google_meet=False."
        )
    if len(link) > _MAX_MEETING_LINK_CHARS:
        raise ValueError(
            f"meeting_link is longer than {_MAX_MEETING_LINK_CHARS} characters; "
            "pass only the join URL returned by the meeting provider"
        )
    if any(char.isspace() or not char.isprintable() for char in link):
        raise ValueError(
            "meeting_link must be a single URL without spaces or line breaks; "
            "pass only the join URL returned by the meeting provider"
        )
    try:
        parsed = urllib.parse.urlsplit(link)
        valid = parsed.scheme.lower() in ("http", "https") and bool(parsed.hostname)
    except ValueError:
        # urlsplit raises on e.g. an unbalanced IPv6 bracket in the host.
        valid = False
    if not valid:
        raise ValueError(
            "meeting_link must be an http(s) URL with a host, such as the "
            "join_url returned when the meeting was created"
        )
    return link


def _text_contains_link(text: str, link: str) -> bool:
    """Whether text already carries link as a whole URL.

    A plain substring test is not enough: the link can be the prefix of a
    different URL already in the text, such as a join URL without its
    ``?pwd=`` part, or a meeting id that is the start of a longer one. Only
    an occurrence with a URL boundary on both sides counts.
    """
    start = text.find(link)
    while start != -1:
        end = start + len(link)
        before = text[start - 1] if start else ""
        after = text[end : end + 2]
        bounded_before = not before or before.isspace() or before in _LINK_OPENING_CHARS
        bounded_after = (
            not after
            or after[0].isspace()
            or after[0] in _LINK_CLOSING_CHARS
            or (
                after[0] in _LINK_TRAILING_PUNCTUATION
                and (len(after) == 1 or after[1].isspace())
            )
        )
        if bounded_before and bounded_after:
            return True
        start = text.find(link, start + 1)
    return False


def _attach_meeting_link(event: dict[str, Any], meeting_link: str) -> None:
    """Put an external meeting's join link where attendees will see it.

    The link is always present in the description afterwards: it is appended
    to the existing text (never replacing it) unless that text already
    contains it as a whole URL. It also fills the location, but only when
    the event has no location yet, so a room or address the caller set is
    never overwritten.
    """
    location = event.get("location")
    if not isinstance(location, str) or not location.strip():
        event["location"] = meeting_link
    link_line = f"{_MEETING_LINK_LABEL}{meeting_link}"
    description = event.get("description")
    if not isinstance(description, str) or not description.strip():
        event["description"] = link_line
    elif not _text_contains_link(description, meeting_link):
        event["description"] = f"{description}\n\n{link_line}"


def _error_message(exc: Exception, requested_conference: bool) -> str:
    """Append an actionable hint when a request whose body actually included
    a Google Meet createRequest fails outright (as opposed to the conference
    itself merely failing to provision -- see
    _needs_conference_request/conference_status for that path). If the
    account/domain can't create Meet conferences at all, Google can reject
    the whole insert()/update() call, taking the entire event create/update
    down with it; that's indistinguishable here from any other request-level
    failure, so at least point the caller at the one thing in this request
    that's most likely to be the cause.

    requested_conference must be whether THIS call's body actually carried a
    createRequest (_apply_conference_request's return value), not the raw
    add_google_meet argument: add_google_meet=True is a no-op whenever the
    event already has a conference, and a failure can also happen before
    _apply_conference_request ever runs (auth setup, or update()'s
    preliminary event fetch) -- in both cases blaming a Meet conference
    request that was never actually part of this call would misdirect the
    caller at an unrelated failure's real cause.
    """
    message = str(exc)
    if requested_conference:
        message += (
            " (this request included a Google Meet conference request; if this"
            " Google account/domain cannot create Meet conferences, retry with"
            " add_google_meet=False)"
        )
    return message


def _rsvp_error_message(exc: Exception) -> str:
    """Return an actionable RSVP failure without exposing request URLs.

    ``HttpError.__str__`` includes the full provider request URI. Keep the
    useful status and Google-provided message, but parse them from the response
    instead so query parameters and other request details never reach the
    agent. Unexpected exceptions are intentionally described by type only.
    """
    if isinstance(exc, HttpError):
        status = getattr(exc.resp, "status", None)
        provider_message = ""
        try:
            payload = json.loads(exc.content.decode("utf-8"))
            error = payload.get("error") if isinstance(payload, dict) else None
            if isinstance(error, dict) and isinstance(error.get("message"), str):
                provider_message = " ".join(error["message"].split())[:500]
        except (AttributeError, UnicodeDecodeError, ValueError):
            pass
        status_text = f" (HTTP {status})" if status is not None else ""
        detail = f": {provider_message}" if provider_message else ""
        return (
            f"Google Calendar could not apply the RSVP{status_text}{detail}. "
            "Check the event in Google Calendar before retrying."
        )
    return (
        "Google Calendar could not apply the RSVP because an unexpected "
        f"{type(exc).__name__} occurred. Check the event and connector before "
        "retrying."
    )


def _event_response(event: dict[str, Any]) -> str:
    conference_data = event.get("conferenceData") or {}

    hangout_link = event.get("hangoutLink")
    if not hangout_link:
        # hangoutLink is a legacy convenience field that's only reliably
        # populated for Meet conferences. Only fall back to entryPoints when
        # the conference actually IS a Meet conference -- entryPoints with
        # entryPointType "video" is solution-agnostic, so a Zoom/Teams/other
        # third-party conference would otherwise get mislabeled as a
        # "hangout_link" (a name callers reasonably read as "this is Meet").
        solution_type = (
            (conference_data.get("conferenceSolution") or {}).get("key") or {}
        ).get("type")
        if solution_type == "hangoutsMeet":
            for entry_point in conference_data.get("entryPoints") or []:
                if entry_point.get("entryPointType") == "video" and entry_point.get(
                    "uri"
                ):
                    hangout_link = entry_point["uri"]
                    break

    extra: dict[str, Any] = {}
    if hangout_link:
        extra["hangout_link"] = hangout_link
    else:
        status_code = _create_request_status_code(conference_data)
        if status_code:
            # Meet link creation is asynchronous; surface the status instead of
            # implying failure when hangoutLink isn't populated yet. A status
            # other than "pending" (e.g. "failure") won't resolve on its own --
            # call create/update again with add_google_meet=True to retry,
            # rather than polling google_calendar_get_event for it to change.
            extra["conference_status"] = status_code

    # The event itself (description, attendees, recurrence rules, ...) can be
    # large enough to blow past the platform's output-length budget. Include
    # the convenience fields in the fixed portion of that budget so adding a
    # Meet link/status cannot push an otherwise-capped response back over it.
    return success_with_capped_dict("event", event, extra_fields=extra)


@mcp.tool(annotations=ADDITIVE_WRITE)
def google_calendar_create_events(
    summary: str,
    start_time: str,
    end_time: str,
    description: str | None = None,
    location: str | None = None,
    attendees: list[str] | str | None = None,
    notify_attendees: bool = False,
    add_google_meet: bool = False,
    timezone: str | None = None,
    recurrence: str | None = None,
    ignore_conflicts: bool = False,
    meeting_link: str | None = None,
) -> str:
    """
    Create a new event in Google Calendar.
    start_time and end_time must be RFC3339 formatted (e.g., '2024-01-01T10:00:00Z' or '2024-01-01T10:00:00-07:00'),
    or both a bare date (e.g. '2024-01-01') to create an all-day event.
    For an all-day event, end_time is exclusive and must be later than
    start_time: use the following date for a one-day event. Both values
    must be the same kind, never a mix.
    recurrence, if given, is one RFC 5545 RRULE with DAILY, WEEKLY,
    MONTHLY, or YEARLY frequency; the "RRULE:" prefix is optional and
    embedded newlines are rejected. For example,
    'FREQ=WEEKLY;BYDAY=MO,TU,WE,TH,FR;UNTIL=20260911T235959Z'. An all-day
    event must use a bare-date UNTIL such as UNTIL=20260911; a timed event
    with timezone must use a UTC UNTIL ending in Z.
    timezone is an IANA name such as 'America/Los_Angeles' and is required
    for timed recurring events, including when start_time/end_time carry
    their own offsets. For all-day events, it is validated when supplied
    but is not written to the event boundaries.
    google_calendar_update_events can reschedule an event while preserving
    its existing all-day or timed kind, and can update recurrence rules.
    attendees is a list of email addresses to add to the event. Adding attendees does not, by
    itself, email them; set notify_attendees=True to have Google Calendar send them a native
    invite immediately. Confirm the recipient list with the user before setting notify_attendees=True.
    The organizer and attendees are checked for scheduling conflicts before the write. If a
    required calendar cannot be checked, the tool returns status="conflict_check_incomplete".
    The availability check and Calendar write are separate API calls, so another writer can
    still change availability in the brief interval between them.
    A recurring rule cannot be fully checked from its first occurrence alone, so recurrence also
    requires ignore_conflicts=True after the user confirms the whole series is safe. For other
    events, pass ignore_conflicts=True only after the user accepts proceeding without complete
    availability checks.
    Set add_google_meet=True to attach a real Google Meet video-conference link to the event. The
    link is returned as hangout_link once Google finishes provisioning it; if it isn't ready yet the
    response includes conference_status instead (e.g. "pending") — call google_calendar_get_event
    shortly after to fetch the link. A conference_status other than "pending" (e.g. "failure") won't
    resolve on its own; call this tool again with add_google_meet=True to retry, rather than polling
    google_calendar_get_event for it to change. A plain "Google Meet" string in location does not
    create a link, and if the account/domain can't create Meet conferences at all, this whole call
    can fail outright rather than just skipping the link.
    For a meeting on another provider (Zoom, Microsoft Teams, Webex, ...), create that meeting
    first with the provider's own connector, then pass the join URL it returned as meeting_link.
    When the user gave a time, check that window with google_calendar_search_events before
    creating the external meeting: it may not be possible to move that meeting afterwards.
    The link fills location when no location is given and is appended to description unless
    already there, so attendees see it in the invite. Never invent or guess a link. If the
    external meeting could not be created, do not create an event without its link on your own:
    tell the user what failed and let them decide. When retrying this call, reuse the same
    meeting_link instead of creating another meeting. That includes retrying at a different time
    (for example after a conflict): keep the link, and tell the user the external meeting itself
    still shows the time it was created with. meeting_link cannot be combined with
    add_google_meet=True.
    """
    requested_conference = False
    try:
        meeting_link = _validated_meeting_link(meeting_link, add_google_meet)
        # Normalize both accepted input shapes before classifying or validating
        # them. Google expects exact RFC3339/date values and rejects otherwise
        # valid values that carry incidental surrounding whitespace.
        start_time = start_time.strip()
        end_time = end_time.strip()
        if timezone is not None:
            timezone = timezone.strip() or None
        start_is_all_day = _classify_event_time(start_time, "start_time")
        end_is_all_day = _classify_event_time(end_time, "end_time")
        if start_is_all_day != end_is_all_day:
            raise ValueError(
                "start_time and end_time must both be a bare date or both "
                "a dateTime, never a mix - a Google Calendar event's start "
                "and end must be the same kind"
            )
        if not start_is_all_day and not timezone:
            _require_offset_datetime(start_time, "start_time")
            _require_offset_datetime(end_time, "end_time")
        _reject_nonpositive_event_window(
            start_time,
            end_time,
            is_all_day=start_is_all_day,
            start_timezone=timezone,
            end_timezone=timezone,
        )
        if recurrence is not None and not start_is_all_day and not timezone:
            raise ValueError(
                "timezone is required when recurrence is set (Google expands "
                "a recurring event's occurrences in this timezone)"
            )
        if timezone:
            # Validate eagerly with a clean, actionable message - the only
            # other path that would otherwise catch a bad IANA name is
            # parse_rrule, which only runs when recurrence is also set,
            # leaving an invalid timezone on a non-recurring event to
            # surface as Google's own opaque server-side error instead.
            resolve_zoneinfo(timezone)

        check_start = start_time
        check_end = end_time
        if not start_is_all_day and timezone:
            if recurrence is not None:
                _require_datetime_matches_timezone(start_time, timezone, "start_time")
                _require_datetime_matches_timezone(end_time, timezone, "end_time")
            if not _has_own_utc_offset(start_time):
                check_start = _offset_datetime_string(start_time, timezone)
            if not _has_own_utc_offset(end_time):
                check_end = _offset_datetime_string(end_time, timezone)
        if not start_is_all_day:
            _reject_reversed_window(check_start, check_end)

        normalized_recurrence = (
            _normalize_rrule(recurrence, start_time, timezone)
            if recurrence is not None
            else None
        )
        service = get_calendar_service()
        normalized_attendees = _normalize_addresses(attendees or [])

        if normalized_recurrence is not None and not ignore_conflicts:
            raise ValueError(
                "A recurring series cannot be fully conflict-checked from its first "
                "occurrence. Pass ignore_conflicts=True only after the user confirms "
                "they have verified every occurrence in the series."
            )

        unchecked_attendees: list[str] = []
        scope_error_message: str | None = None
        if not ignore_conflicts:
            if start_is_all_day:
                calendar_timezone = _primary_calendar_info(service)[1]
                check_start = _calendar_day_bounds(start_time, calendar_timezone)[0]
                check_end = _calendar_day_bounds(end_time, calendar_timezone)[0]
            try:
                conflicts, unchecked_attendees = _find_conflicts(
                    service, check_start, check_end, normalized_attendees
                )
            except InsufficientScopeError as exc:
                scope_error_message = str(exc)
                conflicts, unchecked_attendees = _merge_scope_error(exc, [], [])
            if conflicts:
                return _conflict_response(
                    conflicts,
                    unchecked_attendees,
                    check_start,
                    check_end,
                    check_error=scope_error_message,
                )
            if unchecked_attendees:
                return _incomplete_check_response(
                    unchecked_attendees, check_start, check_end
                )

        event: dict[str, Any] = {
            "summary": summary,
            "start": (
                {"date": start_time} if start_is_all_day else {"dateTime": start_time}
            ),
            "end": {"date": end_time} if end_is_all_day else {"dateTime": end_time},
        }
        if timezone and not start_is_all_day:
            force = recurrence is not None
            _stamp_timezone(event, "start", start_time, timezone, force=force)
            _stamp_timezone(event, "end", end_time, timezone, force=force)

        if description:
            event["description"] = description
        if location:
            event["location"] = location
        if meeting_link:
            _attach_meeting_link(event, meeting_link)
        if normalized_recurrence is not None:
            event["recurrence"] = [normalized_recurrence]
        if normalized_attendees:
            event["attendees"] = [
                {"email": address} for address in normalized_attendees
            ]
        requested_conference = _apply_conference_request(event, add_google_meet)

        request = service.events().insert(
            calendarId="primary",
            body=event,
            **_api_call_kwargs(event, notify_attendees),
        )
        created_event = request.execute()
        return _event_response(created_event)

    except Exception as e:
        logger.error(f"Error creating event: {e}")
        return json.dumps(
            {"status": "error", "message": _error_message(e, requested_conference)}
        )


@mcp.tool(annotations=READ_ONLY)
def google_calendar_get_event(event_id: str) -> str:
    """
    Get a specific event from Google Calendar. If the event has a Google Meet
    link, it's returned as hangout_link (or as conference_status if it's
    still being provisioned) -- this is the tool to call to pick up a link
    that wasn't ready yet right after create/update.
    """
    try:
        service = get_calendar_service()
        event = service.events().get(calendarId="primary", eventId=event_id).execute()
        return _event_response(event)
    except Exception as e:
        logger.error(f"Error getting event: {e}")
        return json.dumps({"status": "error", "message": str(e)})


@mcp.tool(annotations=MOVING_WRITE)
def google_calendar_update_events(
    event_id: str,
    summary: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
    description: str | None = None,
    location: str | None = None,
    attendees: list[str] | str | None = None,
    notify_attendees: bool = False,
    add_google_meet: bool = False,
    timezone: str | None = None,
    recurrence: str | None = None,
    ignore_conflicts: bool = False,
    acknowledge_recurring_exception_risk: bool = False,
    meeting_link: str | None = None,
) -> str:
    """
    Update an existing event in Google Calendar.
    start_time and end_time must be RFC3339 formatted if provided, or
    both a bare date (e.g. '2024-01-01') to convert the event to/from
    all-day - if only one of the two is given, it must match the kind
    (dateTime vs. bare date) the event already has on its other side.
    recurrence works like it does in google_calendar_create_events: a
    single RFC 5545 RRULE string turns this event into a repeating series,
    or replaces its existing one. Any EXDATE/RDATE/EXRULE lines already on
    the event (e.g. a previously-cancelled single occurrence) are kept verbatim -
    there is no way to clear an existing recurrence back to a single
    event through this parameter. Because those auxiliary lines can change
    the meaning of a replacement rule, an event that has them requires
    recurrence, start_time, and timezone together when its rule, series start,
    or timezone changes (an all-day event does not require timezone). Converting
    between all-day and timed requires both start_time and end_time and is not
    supported when the event has existing EXDATE/RDATE/EXRULE lines. Any retained
    RRULE is revalidated against the new start; pass a compatible replacement
    recurrence in the same call when needed. The caller must ensure the retained
    absolute EXDATE/RDATE values still identify the intended occurrences after a
    fully-specified change. Google does not offer an atomic operation that checks
    separately stored instance exceptions and updates their recurring master
    together. Therefore, changing an existing series' rule, start time, or
    expansion timezone also requires:
    - acknowledge_recurring_exception_risk=True after the user verifies that
      retained EXDATE/RDATE/EXRULE values still identify the intended occurrences;
    - acceptance that another client could create, edit, or cancel an exception
      in the brief interval between the check and update.
    event_id must be the series' own id,
    not one of its individual occurrences - google_calendar_search_events
    lists occurrences (each carrying a recurringEventId pointing at the
    actual series), and passing one of those here with recurrence set is
    rejected with a clear error rather than silently targeting the wrong
    resource.
    timezone is an IANA timezone name; Google requires one for a
    non-all-day recurring event - and does so unconditionally, even when
    start_time/end_time (or the event's existing values) already carry
    their own UTC offset. On recurring events, if timezone is omitted, each
    boundary keeps its own existing timeZone; a missing side falls back to the
    other boundary's zone.
    If neither side has one, this call is rejected with a
    clear error rather than sending an incomplete request to Google. Passing
    timezone without also passing start_time/end_time reinterprets the
    event's existing wall-clock time under the new zone rather than
    converting the underlying instant - e.g. an event stored as
    07:00/Asia/Manila becomes 07:00/America/New_York, a ~12h shift in
    absolute time, not a same-instant re-labeling; pass start_time/
    end_time as well to actually convert the instant. For a recurring event
    whose stored value already carries its own UTC offset, that offset must
    agree with an explicitly supplied timezone; otherwise the update is
    rejected rather than sending a contradictory EventDateTime. timezone is
    otherwise optional. When changing a non-recurring event, do not combine timezone
    with offset-bearing start/end values, whether newly supplied or already
    stored, because the two zone representations may disagree. For an all-day
    event, timezone is validated when supplied but is not written to its boundaries.
    If the update moves the event to a new time, or adds attendees, that change is checked for
    conflicts the same way google_calendar_create_events is; pass ignore_conflicts=True to skip the
    check once the user has explicitly confirmed a conflict is fine. If an individual required
    calendar cannot be checked, the tool returns status="conflict_check_incomplete" and does not
    update the event. A missing OAuth scope for the whole check returns status="error" instead.
    The availability check and Calendar write are separate API calls, so another writer can
    still change availability in the brief interval between them.
    ignore_conflicts also skips the whole check outright; only pass it after the user confirms they
    want to proceed without complete availability checks. Editing other
    fields (summary, description, location) without moving the event is never blocked.
    Moving the time or adding an attendee on a recurring event's own master (not a single occurrence)
    is refused outright rather than checked, since only that one occurrence's window can be verified
    here, not every occurrence the series will generate. Update a single occurrence directly by its
    own event id instead, or pass ignore_conflicts=True once the user has confirmed they've verified
    every occurrence themselves.
    Adding or replacing recurrence likewise requires ignore_conflicts=True after the caller has
    verified the resulting series, because checking only its first occurrence cannot establish that
    all newly generated occurrences are free.
    attendees is a list of email addresses to add to the event; attendees already on the event are
    kept, and there is no way to remove an attendee through this parameter. Adding attendees does
    not, by itself, email anyone; set notify_attendees=True to have Google Calendar send a native
    invite/update immediately to every attendee on the event (existing and newly added). Confirm the
    recipient list with the user before setting notify_attendees=True.
    Set add_google_meet=True to attach a real Google Meet video-conference link to the event if it
    doesn't already have a conference (an existing conference is left untouched, whether it's a Meet
    conference or a non-Google one such as Zoom -- in the latter case this is a silent no-op, with no
    hangout_link/conference_status in the response, since the event already has a conference). The
    link is returned as hangout_link once Google finishes provisioning it; if it isn't ready yet the
    response includes conference_status instead (e.g. "pending") — call google_calendar_get_event
    shortly after to fetch the link. A conference_status other than "pending" (e.g. "failure") won't
    resolve on its own; call this tool again with add_google_meet=True to retry, rather than polling
    google_calendar_get_event for it to change. A plain "Google Meet" string in location does not
    create a link, and if the account/domain can't create Meet conferences at all, this whole call
    can fail outright rather than just skipping the link.
    meeting_link works as in google_calendar_create_events: pass the join URL returned by the
    connector that created a meeting on another provider (Zoom, Microsoft Teams, ...). It is
    appended to the description (the one passed in this call, otherwise the event's existing
    one) unless already there, and fills location only when neither this call nor the event has
    one. It never removes anything. To replace an older link, also pass a description without
    the old link and, when the event's location holds the old link, pass the new link as
    location too (an empty location is ignored, not cleared). An existing conference on the
    event, such as Google Meet, is left as is and is not removed. Never invent a link;
    if the external meeting could not be created, tell the user instead of updating the event
    without it. meeting_link cannot be combined with add_google_meet=True.
    """
    requested_conference = False
    try:
        meeting_link = _validated_meeting_link(meeting_link, add_google_meet)
        if recurrence is not None and not recurrence.strip():
            raise ValueError("recurrence rule must not be empty")
        start_input_is_all_day = None
        end_input_is_all_day = None
        if start_time is not None:
            start_time = start_time.strip()
            start_input_is_all_day = _classify_event_time(start_time, "start_time")
        if end_time is not None:
            end_time = end_time.strip()
            end_input_is_all_day = _classify_event_time(end_time, "end_time")
        if (
            start_input_is_all_day is not None
            and end_input_is_all_day is not None
            and start_input_is_all_day != end_input_is_all_day
        ):
            raise ValueError(
                "start_time and end_time must both be a bare date or both "
                "a dateTime, never a mix - a Google Calendar event's start "
                "and end must be the same kind"
            )
        if timezone is not None:
            timezone = timezone.strip() or None
        if timezone:
            # Validate eagerly with a clean, actionable message - the
            # only other path that would otherwise catch a bad IANA name
            # is parse_rrule, which only runs when recurrence is also
            # set, leaving an invalid timezone on a plain reschedule to
            # surface as Google's own opaque server-side error instead.
            resolve_zoneinfo(timezone)
        service = get_calendar_service()

        # Lazily fetched and cached - this
        # single calendars().get(calendarId="primary") call resolves both
        # the connected account's own identity (needed below to tell
        # whether the caller is actually this event's organizer) and its
        # timezone (needed further down only for an all-day boundary),
        # so a call site that only needs one doesn't force a redundant
        # second round-trip when the other site already fetched it.
        @cache
        def primary_calendar_info() -> tuple[str, str]:
            return _primary_calendar_info(service)

        # First get the existing event
        event = service.events().get(calendarId="primary", eventId=event_id).execute()
        fetched_event = copy.deepcopy(event)
        if recurrence is not None and event.get("recurringEventId"):
            # A single occurrence of a recurring series (e.g. one row
            # from google_calendar_search_events, which lists occurrences
            # with singleEvents=True) carries recurringEventId pointing
            # at the master event - it isn't itself a series, so setting
            # recurrence here targets the wrong resource rather than
            # actually changing the series. Reject rather than send
            # Google a request whose effect wouldn't match the caller's
            # intent.
            raise ValueError(
                f"event {event_id!r} is a single occurrence of a recurring "
                f"series (recurringEventId={event['recurringEventId']!r}), not "
                "the series itself - call this on the series' master event id "
                "to change its recurrence"
            )
        # Captured before any of the reassignments below can overwrite
        # event["start"]/["end"] - events().update() replaces the whole
        # resource, so wholesale-replacing "start"/"end" with a bare
        # {"dateTime": ...} below would otherwise silently strip the
        # event's existing timeZone (not just for the recurrence fallback
        # further down, but for a plain reschedule with no recurrence
        # involved at all).
        existing_start_side = _event_side(event, "start")
        existing_end_side = _event_side(event, "end")
        existing_start_timezone = existing_start_side.get("timeZone")
        existing_end_timezone = existing_end_side.get("timeZone")
        original_start_value = existing_start_side.get(
            "dateTime"
        ) or existing_start_side.get("date")
        original_end_value = existing_end_side.get("dateTime") or existing_end_side.get(
            "date"
        )
        raw_existing_recurrence = event.get("recurrence")
        schedule_update_requested = (
            start_time is not None or end_time is not None or timezone is not None
        )
        timing_update_requested = schedule_update_requested or recurrence is not None
        for field_name, value in (
            ("start", original_start_value),
            ("end", original_end_value),
        ):
            if value is not None and not isinstance(value, str):
                raise ValueError(
                    f"the existing event {field_name} boundary must be a string"
                )
        for field_name, value in (
            ("start.timeZone", existing_start_timezone),
            ("end.timeZone", existing_end_timezone),
        ):
            if value is not None and not isinstance(value, str):
                raise ValueError(f"the existing event {field_name} must be a string")
        existing_recurrence = (
            _validated_recurrence_lines(raw_existing_recurrence)
            if timing_update_requested
            else raw_existing_recurrence
        )
        if timing_update_requested and start_time is None:
            (
                original_start_value,
                original_is_all_day,
                existing_start_timezone,
            ) = _validated_stored_boundary(existing_start_side, "start")
        if timing_update_requested and end_time is None:
            (
                original_end_value,
                original_end_is_all_day,
                existing_end_timezone,
            ) = _validated_stored_boundary(existing_end_side, "end")
        existing_rrules = (
            [
                line
                for line in existing_recurrence
                if _recurrence_property_name(line) == "RRULE"
            ]
            if timing_update_requested and isinstance(existing_recurrence, list)
            else []
        )
        if recurrence is not None and len(existing_rrules) > 1:
            raise ValueError(
                "the existing series has multiple RRULE lines that cannot be "
                "safely collapsed by an update"
            )
        # Also captured before any reassignment - whether the event was
        # all-day or timed *before* this call, so a value-type change can
        # be detected below even though _resolve_side below overwrites
        # event["start"] in place.
        original_is_all_day = original_start_value is not None and is_bare_date(
            original_start_value
        )
        original_end_is_all_day = original_end_value is not None and is_bare_date(
            original_end_value
        )
        resulting_start_is_all_day = (
            start_input_is_all_day
            if start_input_is_all_day is not None
            else original_is_all_day
        )
        resulting_end_is_all_day = (
            end_input_is_all_day
            if end_input_is_all_day is not None
            else original_end_is_all_day
        )
        kind_conversion_requested = bool(
            (
                original_start_value is not None
                and original_is_all_day != resulting_start_is_all_day
            )
            or (
                original_end_value is not None
                and original_end_is_all_day != resulting_end_is_all_day
            )
        )
        if timing_update_requested and (
            (start_time is None and original_start_value is None)
            or (end_time is None and original_end_value is None)
        ):
            raise ValueError(
                "the existing event must contain both a valid start and end before "
                "its schedule or recurrence can be updated; a one-sided time update "
                "requires a valid stored counterpart boundary"
            )
        if (
            timing_update_requested
            and resulting_start_is_all_day != resulting_end_is_all_day
        ):
            message = (
                "a Google Calendar event's start and end must use the same kind: "
                "both bare dates for an all-day event or both dateTimes for a "
                "timed event"
            )
            if kind_conversion_requested:
                message += (
                    "; supply both start_time and end_time together to convert "
                    "between all-day and timed"
                )
            raise ValueError(message)
        if start_input_is_all_day and end_input_is_all_day:
            _reject_nonpositive_event_window(
                cast(str, start_time), cast(str, end_time), is_all_day=True
            )
        # Whether this event is (or, after this call, remains) a
        # recurring series - Google requires timeZone unconditionally for
        # one, regardless of this call's own recurrence argument: leaving
        # recurrence unset on an update doesn't clear it, so a plain
        # reschedule of an already-recurring event still needs a
        # correct timeZone on both sides.
        event_is_recurring = recurrence is not None or bool(raw_existing_recurrence)

        own_start_timezone = timezone or existing_start_timezone
        own_end_timezone = timezone or existing_end_timezone
        if event_is_recurring:
            # Each EventDateTime has its own timeZone. Preserve both stored
            # boundary zones on an existing cross-zone series unless the caller
            # explicitly requests one replacement zone for both sides.
            recurrence_timezone = (
                timezone or existing_start_timezone or existing_end_timezone
            )
            if (
                recurrence is not None
                and not raw_existing_recurrence
                and not resulting_start_is_all_day
                and timezone is None
            ):
                if (
                    existing_start_timezone
                    and existing_end_timezone
                    and not _timezone_names_equal(
                        existing_start_timezone, existing_end_timezone
                    )
                ):
                    raise ValueError(
                        "the existing event uses different start and end timeZones; "
                        "pass timezone explicitly when adding recurrence"
                    )
                missing_start_zone = (
                    not existing_start_timezone
                    and original_start_value is not None
                    and not _has_own_utc_offset(original_start_value)
                )
                missing_end_zone = (
                    not existing_end_timezone
                    and original_end_value is not None
                    and not _has_own_utc_offset(original_end_value)
                )
                if missing_start_zone != missing_end_zone:
                    raise ValueError(
                        "the existing event has a timeZone on only one offsetless "
                        "boundary; pass timezone explicitly when adding recurrence"
                    )
                if missing_start_zone and missing_end_zone:
                    recurrence_timezone = primary_calendar_info()[1]
            effective_start_timezone = (
                timezone or existing_start_timezone or recurrence_timezone
            )
            effective_end_timezone = (
                timezone or existing_end_timezone or recurrence_timezone
            )
        else:
            effective_start_timezone = own_start_timezone
            effective_end_timezone = own_end_timezone
        recurrence_timezone_changed = bool(
            event_is_recurring
            and not resulting_start_is_all_day
            and timezone
            and (
                not _timezone_names_equal(timezone, existing_start_timezone)
                or not _timezone_names_equal(timezone, existing_end_timezone)
            )
        )

        prospective_start_value = start_time or original_start_value
        prospective_end_value = end_time or original_end_value
        preserve_stored_schedule = bool(
            recurrence is not None
            and raw_existing_recurrence
            and not schedule_update_requested
        )

        if event_is_recurring and not resulting_start_is_all_day:
            adding_first_recurrence = bool(
                recurrence is not None and not raw_existing_recurrence
            )
            if (timezone or start_time is not None or adding_first_recurrence) and (
                effective_start_timezone
            ):
                _require_datetime_matches_timezone(
                    cast(str, prospective_start_value),
                    effective_start_timezone,
                    "start_time",
                )
            if (timezone or end_time is not None or adding_first_recurrence) and (
                effective_end_timezone
            ):
                _require_datetime_matches_timezone(
                    cast(str, prospective_end_value),
                    effective_end_timezone,
                    "end_time",
                )

        # Validate the prospective window before any availability lookup. A
        # malformed or mixed aware/naive pair is an input error, not an
        # incomplete conflict check, and must never trigger Calendar reads.
        # This uses the stored counterpart for one-sided updates, matching the
        # final payload that will be validated again after _resolve_side.
        if (
            timing_update_requested
            and prospective_start_value is not None
            and prospective_end_value is not None
        ):
            _reject_nonpositive_event_window(
                prospective_start_value,
                prospective_end_value,
                is_all_day=resulting_start_is_all_day,
                start_timezone=(
                    existing_start_timezone
                    if preserve_stored_schedule
                    else effective_start_timezone
                    if event_is_recurring
                    else own_start_timezone
                ),
                end_timezone=(
                    existing_end_timezone
                    if preserve_stored_schedule
                    else effective_end_timezone
                    if event_is_recurring
                    else own_end_timezone
                ),
            )

        start_changed = bool(
            timing_update_requested
            and _event_time_changed(
                original_start_value,
                prospective_start_value,
                old_timezone=(None if original_is_all_day else existing_start_timezone),
                new_timezone=(
                    None if resulting_start_is_all_day else own_start_timezone
                ),
            )
        )
        timezone_changes_schedule_zone = False
        if timing_update_requested and isinstance(existing_recurrence, list):
            auxiliary_recurrence = [
                line
                for line in existing_recurrence
                if _recurrence_property_name(line) != "RRULE"
            ]
            if auxiliary_recurrence and kind_conversion_requested:
                raise ValueError(
                    "cannot convert this event between all-day and timed while it "
                    "has EXDATE/RDATE/EXRULE lines; their conversion is not supported"
                )
            timezone_changes_schedule_zone = bool(
                not resulting_start_is_all_day
                and timezone
                and any(
                    not _timezone_names_equal(timezone, existing_timezone)
                    for existing_timezone in (
                        existing_start_timezone,
                        existing_end_timezone,
                    )
                )
            )
            timezone_conflicts_with_line_tzid = bool(
                not resulting_start_is_all_day
                and timezone
                and any(
                    not _timezone_names_equal(recurrence_tzid, timezone)
                    for recurrence_tzid in _recurrence_tzids(auxiliary_recurrence)
                )
            )
            recurrence_exceptions_may_shift = (
                (start_time is not None and start_changed)
                or timezone_changes_schedule_zone
                or timezone_conflicts_with_line_tzid
            )
            fully_specified_recurrence_change = bool(
                recurrence is not None
                and start_time is not None
                and (resulting_start_is_all_day or timezone is not None)
            )
            recurrence_replacement_is_ambiguous = bool(
                auxiliary_recurrence
                and recurrence is not None
                and not fully_specified_recurrence_change
            )
            if auxiliary_recurrence and timezone_conflicts_with_line_tzid:
                raise ValueError(
                    "timezone conflicts with a TZID stored on an existing EXDATE, "
                    "RDATE, or EXRULE line"
                )
            if auxiliary_recurrence and (
                recurrence_replacement_is_ambiguous
                or (
                    recurrence_exceptions_may_shift
                    and not fully_specified_recurrence_change
                )
            ):
                raise ValueError(
                    "cannot replace recurrence or change start_time/timezone while "
                    "the event has EXDATE, RDATE, or EXRULE lines unless recurrence, "
                    "start_time, and timezone are supplied together; their intended "
                    "new occurrence times cannot be safely inferred"
                )

        normalized_conversion_rrule: str | None = None
        if kind_conversion_requested:
            if recurrence is not None:
                normalized_conversion_rrule = _normalize_rrule(
                    recurrence,
                    cast(str, prospective_start_value),
                    effective_start_timezone,
                )
            elif isinstance(existing_recurrence, list):
                _validate_retained_rrules_for_kind_conversion(
                    existing_recurrence,
                    cast(str, prospective_start_value),
                    effective_start_timezone,
                )

        if not event_is_recurring and not resulting_start_is_all_day:
            if start_time is not None and not own_start_timezone:
                _require_offset_datetime(start_time, "start_time")
            if end_time is not None and not own_end_timezone:
                _require_offset_datetime(end_time, "end_time")
            if timezone and (
                _has_own_utc_offset(cast(str, prospective_start_value))
                or _has_own_utc_offset(cast(str, prospective_end_value))
            ):
                raise ValueError(
                    "timezone cannot be combined with an offset-bearing start_time "
                    "or end_time on a non-recurring event; omit timezone or pass "
                    "local dateTimes without offsets"
                )

        existing_attendees_raw = [
            a["email"]
            for a in (event.get("attendees") or [])
            if isinstance(a, dict) and a.get("email")
        ]
        existing_attendee_emails = {
            address.lower() for address in existing_attendees_raw
        }
        # attendees only ever ADDS: there's no way to remove an existing
        # attendee through this parameter (matching this tool's own
        # docstring). `added_attendees` (genuinely new) and
        # `existing_attendees_raw` (retained) are checked separately
        # below - a retained attendee only needs checking against the
        # portion of a moved window that's actually new territory, while
        # a newly-added one needs the whole effective window checked.
        # Computed this early (rather than right before its first use)
        # specifically so the all-day timezone-lookup gate below can key
        # off whether anything is *actually* new, not just whether
        # `attendees` was given at all.
        added_attendees = _attendees_to_add(attendees, existing_attendee_emails)

        # The organizer's own calendar is checked separately, via
        # check_primary_calendar (events.list, excluded by id/recurringEventId) -
        # freebusy.query has no concept of "exclude this event", so if the
        # organizer's own email also shows up among the attendees being
        # freebusy-checked (just added now, or already on the event from
        # an earlier call), that query would always find this very
        # event's own busy block on their calendar and report a false
        # self-conflict. Excluded only from the freebusy-checked copies
        # below, never from `added_attendees` itself - a caller that
        # explicitly asked to add the organizer as an attendee must still
        # have them actually written to the event. Computed this early
        # (alongside added_attendees, rather than right before use) so
        # both the timezone-lookup gate and the organizer-check gate
        # below can key off the POST-filter attendee sets, not the raw
        # ones - gating off the raw sets would trigger an unnecessary
        # timezone lookup, or (worse) skip checking the organizer's
        # calendar entirely, in the specific case where the organizer's
        # own email was the only thing making a raw set non-empty.
        organizer = event.get("organizer") or {}
        # The organizer's REAL, event-provided email only - never
        # backfilled. Used later for the identity-fallback comparison
        # and for naming the organizer in `unchecked_attendees`; a
        # backfilled guess has no business appearing in either (the
        # identity question is already answered directly by
        # organizer_self whenever a backfill would apply, and reporting
        # a *guessed* address to the caller as "the organizer" would be
        # actively misleading).
        organizer_email = organizer.get("email")
        # Google's own documented signal for "is the organizer this
        # connected account" (per the Events resource: "Whether the
        # organizer corresponds to the calendar on which this copy of
        # the event appears") - reading it directly here is more
        # reliable than comparing email strings (no case-folding to get
        # wrong) and, in the common case where it's present, needs no
        # extra API call at all for identity purposes. None only when
        # the whole `organizer` object is absent or lacks this field -
        # not actually documented to happen for a self-organized event,
        # but handled the same as "assume self" purely as a defensive
        # fallback, not because it's expected in practice.
        organizer_self = organizer.get("self")
        # The address actually excluded from the freebusy-checked
        # attendee lists below - separate from organizer_email because
        # this one MAY fall back to the caller's own resolved address
        # when the real organizer email is missing. Conflating the two
        # would make the later identity-fallback comparison compare a
        # backfilled value against itself (always trivially True,
        # answering nothing) instead of a real, independent check.
        exclude_email = organizer_email
        if exclude_email is None and organizer_self is not False and added_attendees:
            # Whether via organizer.self=True or a wholly-missing
            # organizer object/field, the caller is (or is assumed to
            # be) the organizer here - but neither case gives us an
            # actual email to exclude from the freebusy batch below.
            # Resolved via the same calendars().get(calendarId="primary")
            # already used for caller_is_organizer/all-day widening
            # below (the closure caches it, so this never fetches
            # twice). Only resolved when there's a newly-added attendee
            # to check this against - a retained attendee's delta-
            # segment query never re-scans the event's OLD window
            # (where their own footprint would live), so it can't
            # self-conflict regardless of this exclusion, and a
            # metadata-only edit has no attendee to need it for at all.
            # Without this, adding the caller's OWN address as a "new"
            # attendee on such an event would never be excluded from
            # the freebusy batch and would always find this very
            # event's own busy block on their calendar - the exact
            # self-conflict class this exclusion exists to prevent for
            # the known-organizer-email case already.
            try:
                exclude_email = primary_calendar_info()[0]
            except (InsufficientScopeError, HttpError):
                # Not just the recognized missing-scope case -
                # _primary_calendar_info re-raises any OTHER HttpError
                # from calendars().get() unchanged (rate limiting, a
                # transient 5xx, an unrelated 403), and that's still
                # "this lookup couldn't run" every bit as much as a
                # missing scope is.
                if not ignore_conflicts:
                    raise
                # ignore_conflicts=True means the caller has already
                # decided the conflict check doesn't need to run - this
                # lookup failing for ANY reason here would only ever be
                # surfaced by that check (which is skipped entirely
                # below when ignore_conflicts is set), so leaving
                # exclude_email unresolved is safe: nothing downstream
                # that consults it runs in that case either. Without
                # this, any failure of this lookup - not just a missing
                # scope - would hard-fail a call the caller explicitly
                # opted out of the check the docstring says this
                # guards.
        # None never equals a real address's lowercased form, so this
        # filter is a no-op (keeps everything) when there's no address
        # to exclude - same effect as branching on `exclude_email`
        # explicitly, without a duplicated ternary.
        exclude_email_lower = exclude_email.lower() if exclude_email else None
        attendees_to_check = [
            a for a in added_attendees if a.lower() != exclude_email_lower
        ]
        existing_attendees_to_check = [
            a for a in existing_attendees_raw if a.lower() != exclude_email_lower
        ]
        # None never equals a real address's lowercased form either -
        # used below only for the identity-fallback comparison and for
        # naming the organizer in unchecked_attendees, both of which
        # need the REAL email, not exclude_email's backfilled guess.
        organizer_email_lower = organizer_email.lower() if organizer_email else None
        # Whether the organizer's own email was itself one of the
        # genuinely-new additions (filtered out of attendees_to_check
        # above) - if so, their availability still needs verifying, just
        # via the organizer-calendar path (which can actually exclude
        # this event) rather than freebusy (which can't). Without this,
        # adding ONLY the organizer as a new attendee - with the window
        # otherwise unchanged - would skip checking their calendar
        # entirely: `attendees_to_check` ends up empty (organizer
        # filtered out) and `check_primary_calendar` alone wouldn't have been
        # true for an unmoved window, so no conflict check would run for
        # them at all, silently missing a real conflict on their calendar.
        # Recovered as a length comparison rather than a separate scan -
        # `added_attendees` is already case-insensitively deduplicated
        # (via normalize_addresses), so at most one entry can match
        # `exclude_email_lower` - which also keeps this fact and
        # `attendees_to_check`'s own filtering from drifting apart (both
        # the timezone-lookup gate below and the organizer-check gate
        # further down must account for this consistently).
        organizer_newly_added = len(attendees_to_check) != len(added_attendees)

        existing_is_all_day = "date" in (event.get("start") or {}) or "date" in (
            event.get("end") or {}
        )

        # The calendar's own timezone is only needed to widen an all-day
        # boundary (see _event_boundary) so a moved window, a genuinely
        # new attendee, or the organizer-calendar check gets checked
        # against the right absolute instant - fetch it lazily so a
        # plain timed-event update, or a summary/location/description-
        # only edit of an all-day event that never touches its window or
        # attendees, doesn't pay for an extra API call (or a scope-403
        # that would otherwise block an edit that never needed timezone
        # precision at all) it has no use for. `organizer_newly_added`
        # is included alongside `attendees_to_check` (genuinely new,
        # organizer excluded) since it independently triggers
        # `check_primary_calendar` below, which also needs a correctly-widened
        # window - omitting it here would run that check against a
        # wrong-timezone (UTC-defaulted) boundary instead of failing
        # loudly or skipping it. A resubmission that never moves the
        # window makes any retained attendee's delta segment trivially
        # empty regardless of timezone precision (both sides of that
        # comparison fall back to the same assumption consistently), so
        # that case alone still doesn't need the real zone.
        needs_real_calendar_timezone = (
            existing_is_all_day
            or resulting_start_is_all_day
            or resulting_end_is_all_day
        ) and (
            bool(start_time)
            or bool(end_time)
            or bool(attendees_to_check)
            or organizer_newly_added
        )
        conflict_window_needed = bool(schedule_update_requested or added_attendees)

        def _normalized_boundary(
            value: str | None, is_all_day: bool, side_timezone: str | None
        ) -> str | None:
            if not conflict_window_needed or value is None:
                return None
            field = {"date" if is_all_day else "dateTime": value}
            if side_timezone and not is_all_day:
                field["timeZone"] = side_timezone
            return _event_boundary(field, calendar_timezone)

        try:
            calendar_timezone = (
                primary_calendar_info()[1] if needs_real_calendar_timezone else "UTC"
            )
            # _event_boundary can itself raise ValueError (via
            # resolve_zoneinfo) when a stored event's own dateTime is
            # offsetless and its sibling timeZone field is unresolvable -
            # kept inside this same try so that case is governed by
            # ignore_conflicts too, not just a bad calendar_timezone
            # lookup. Otherwise a malformed event would hard-fail this
            # call even when the caller explicitly opted out of the
            # check the docstring says this guards.
            existing_start = _normalized_boundary(
                original_start_value,
                original_is_all_day,
                (
                    existing_start_timezone or existing_end_timezone
                    if event_is_recurring
                    else existing_start_timezone
                ),
            )
            existing_end = _normalized_boundary(
                original_end_value,
                original_end_is_all_day,
                (
                    existing_end_timezone or existing_start_timezone
                    if event_is_recurring
                    else existing_end_timezone
                ),
            )
        except (InsufficientScopeError, ValueError, HttpError):
            # Besides a recognized missing-scope error or malformed-event
            # ValueError from _event_boundary, a bare HttpError here means
            # _primary_calendar_info hit some OTHER failure (rate limiting,
            # a transient 5xx, an unrelated 403) that it re-raises unchanged.
            # All three mean this conflict-only lookup could not run.
            if not ignore_conflicts or bool(start_time) != bool(end_time):
                raise
            # ignore_conflicts=True means the caller has already decided
            # the availability check does not need to run. Leaving the
            # existing boundaries unresolved is safe only when neither
            # boundary is being changed, or when both replacements were
            # supplied and can be ordered without the stored values. A
            # one-sided time change still needs the unresolved counterpart
            # for the non-optional reversed-window invariant, so it is
            # re-raised above even with the conflict bypass enabled.
            calendar_timezone = "UTC"
            existing_start = None
            existing_end = None
        conflict_start = (
            _normalized_boundary(
                cast(str, prospective_start_value),
                resulting_start_is_all_day,
                effective_start_timezone if event_is_recurring else own_start_timezone,
            )
            if start_time is not None or timezone is not None
            else existing_start
        )
        conflict_end = (
            _normalized_boundary(
                cast(str, prospective_end_value),
                resulting_end_is_all_day,
                effective_end_timezone if event_is_recurring else own_end_timezone,
            )
            if end_time is not None or timezone is not None
            else existing_end
        )
        if bool(start_time) != bool(end_time):
            stored_counterpart = existing_end if start_time else existing_start
            if stored_counterpart is None:
                raise ValueError(
                    "A one-sided time update requires a valid stored counterpart "
                    "boundary so the resulting event window can be validated."
                )
        effective_start = conflict_start or existing_start
        effective_end = conflict_end or existing_end
        if (start_time or end_time) and effective_start and effective_end:
            # Only worth checking when this call is actually about to
            # write a (possibly partly-existing) window - an
            # attendees/summary-only edit that never moves either
            # boundary would otherwise re-validate the event's
            # already-stored, unchanged start/end and could reject an
            # unrelated field edit over pre-existing data this call
            # never touches.
            _reject_reversed_window(effective_start, effective_end)
        existing_start_key = _datetime_key_for_comparison(existing_start)
        existing_end_key = _datetime_key_for_comparison(existing_end)
        effective_start_key = _datetime_key_for_comparison(effective_start)
        effective_end_key = _datetime_key_for_comparison(effective_end)
        window_changed = (effective_start_key, effective_end_key) != (
            existing_start_key,
            existing_end_key,
        )

        if recurrence is not None and not ignore_conflicts:
            raise ValueError(
                "A recurring series cannot be fully conflict-checked from its first "
                "occurrence. Pass ignore_conflicts=True only after the user confirms "
                "they have verified every occurrence in the resulting series."
            )

        if (
            not ignore_conflicts
            and (start_time or end_time or timezone or added_attendees)
            and (effective_start is None or effective_end is None)
        ):
            return _incomplete_check_response(
                ["event window"],
                effective_start or "(missing start)",
                effective_end or "(missing end)",
                message=(
                    "Availability could not be checked because the event does not "
                    "have a complete start/end window. No event was written."
                ),
            )

        if (
            event.get("recurrence")
            and not ignore_conflicts
            and (window_changed or recurrence_timezone_changed or added_attendees)
        ):
            # A recurring MASTER event's `recurrence` field (its RRULE/
            # EXRULE/RDATE/EXDATE lines) is only present on the master itself;
            # an occurrence carries `recurringEventId` instead. A real time
            # move or attendee addition affects every generated occurrence,
            # while this call can check only one computed window. Equivalent
            # RFC3339 spellings of an unchanged instant are allowed because
            # window_changed is based on normalized datetime keys above.
            raise ValueError(
                "This event is part of a recurring series (it has its "
                "own recurrence rule) - moving it, changing its timezone, "
                "or adding an attendee "
                "can only be conflict-checked against the single "
                "occurrence this call computes, not every occurrence the "
                "series will generate, so this write was refused rather "
                "than risk missing a real conflict on a later date. "
                "Update a single occurrence directly using its own event "
                "id instead of the series' id, make a metadata-only edit "
                "(summary/description/location) instead, or pass "
                "ignore_conflicts=True only once the user has explicitly "
                "confirmed they've verified every occurrence themselves."
            )

        unchecked_attendees: list[str] = []
        if not ignore_conflicts and effective_start and effective_end:
            # check_primary_calendar queries calendarId="primary", which is
            # always the AUTHENTICATED CALLER's own calendar - not
            # necessarily this event's organizer. Google copies an event
            # onto every attendee's own calendar too, and a guest with
            # edit permission (guestsCanModify) can call this tool on an
            # event they didn't organize; event["organizer"]["email"]
            # would then differ from the caller's own address. Comparing
            # against the calendar's own resolved identity (rather than
            # assuming caller==organizer, as an earlier version did)
            # catches that case rather than silently checking - and
            # excluding from freebusy - the wrong person's calendar.
            # A newly-added organizer is checked via the organizer path
            # (events.list, which can actually exclude this event by id/
            # recurringEventId) rather than freebusy - without also
            # triggering it here, adding ONLY the organizer as a new
            # attendee on an otherwise-unmoved event would leave
            # `attendees_to_check` empty (organizer filtered out above)
            # and `window_changed` false, skipping their calendar
            # entirely instead of just skipping the self-conflicting
            # freebusy path for them. Independent of whether the
            # organizer's own identity is resolvable at all - even an
            # event with no organizer info whatsoever must still trigger
            # this the same as before this identity fix.
            organizer_needs_verification = window_changed or organizer_newly_added
            # Gated on organizer_needs_verification too - caller_is_organizer
            # is only ever consulted below when the organizer needs
            # (re)verifying at all, so a metadata-only edit (summary/
            # description/location, no window or attendee change) on an
            # event with an explicit organizer field must not pay for
            # an API call when nothing downstream would use its result.
            caller_is_organizer = True
            if organizer_needs_verification:
                if organizer_self is not None:
                    # The documented, direct signal - no email
                    # comparison (and its case-folding risk) or extra
                    # API call needed when Google already told us.
                    caller_is_organizer = organizer_self
                elif organizer_email_lower is not None:
                    caller_is_organizer = (
                        primary_calendar_info()[0].lower() == organizer_email_lower
                    )
            # Only actually query "primary" for the organizer's own
            # conflicts when the caller genuinely IS the organizer -
            # otherwise "primary" is someone else's calendar entirely,
            # and mislabeling their busy blocks as the organizer's would
            # be actively wrong, not just incomplete.
            check_primary_calendar = (
                organizer_needs_verification and caller_is_organizer
            )
            if (
                organizer_needs_verification
                and not caller_is_organizer
                and not organizer_email
            ):
                # events.get documents organizer.email as always present,
                # using a generated value when no real address is available.
                # Still fail closed if an unexpected provider response omits it:
                # the caller's primary calendar belongs to somebody else, and
                # there is no organizer calendar id available for free/busy.
                unchecked_attendees.append("organizer (email unavailable)")
            if (
                organizer_email
                and organizer_needs_verification
                and not caller_is_organizer
            ):
                if window_changed:
                    # freebusy.query accepts any calendar/email id, not
                    # just "primary" - the real organizer's calendar CAN
                    # be checked this way, same as any other attendee.
                    # Their own copy of this event already occupies the
                    # OLD window regardless of whether they're also
                    # listed as an attendee (they've always been the
                    # organizer), so - exactly like a retained attendee -
                    # only the delta segments beyond that old window are
                    # safe to check without self-conflicting on their own
                    # unrelated busy block for this same event.
                    existing_attendees_to_check = existing_attendees_to_check + [
                        organizer_email
                    ]
                else:
                    # window_changed is False here only because
                    # organizer_newly_added forced organizer_needs_
                    # verification - the window itself never moved, so
                    # window_delta_segments would find no new territory
                    # at all to check them against. Unlike the
                    # caller_is_organizer path (which excludes by event
                    # id via events.list and so can safely re-scan the
                    # whole unchanged window), freebusy has no id-based
                    # exclusion - there is genuinely no way to verify an
                    # unchanged window for them without risking a
                    # self-conflict. Report as unchecked rather than
                    # silently treating them as clear.
                    unchecked_attendees.append(organizer_email)
            all_conflicts: list[dict[str, Any]] = []
            # Tracks the most recent InsufficientScopeError seen across
            # EITHER block below, re-raised only once both blocks have
            # had their chance to run and nothing was confirmed by
            # either. The two blocks check disjoint attendee sets (newly
            # added vs. retained), so one block hitting a scope error
            # must not skip the other - otherwise a retained attendee's
            # delta-segment check would silently never run at all
            # (neither confirmed as conflicting nor reported as
            # unchecked) whenever the first block happens to fail with
            # an already-confirmed conflict in hand (which is exactly
            # the case that stops `_merge_scope_error` from re-raising).
            pending_scope_error: InsufficientScopeError | None = None

            def _run_and_accumulate(
                time_min: str,
                time_max: str,
                attendees: list[str],
                *,
                check_primary_calendar: bool,
            ) -> bool:
                """Runs one _find_conflicts call, folding its result (or,
                on a scope error, whatever it had already confirmed) into
                the shared all_conflicts/unchecked_attendees accumulators.
                Returns True on a scope error, so a segment loop can stop
                attempting further segments (every remaining one would
                hit the same error) - a `for/break`, not a re-raise,
                since the OTHER accumulation block below must still get
                its own chance to run regardless.
                """
                nonlocal pending_scope_error
                try:
                    conflicts, unchecked = _find_conflicts(
                        service,
                        time_min,
                        time_max,
                        attendees,
                        exclude_event_id=event_id,
                        check_primary_calendar=check_primary_calendar,
                    )
                    all_conflicts.extend(conflicts)
                    unchecked_attendees.extend(unchecked)
                    return False
                except InsufficientScopeError as exc:
                    all_conflicts.extend(exc.conflicts)
                    unchecked_attendees.extend(exc.unchecked_attendees)
                    pending_scope_error = exc
                    return True

            # A newly-added attendee has no footprint on this event
            # at all, so the FULL effective window is safe (and
            # necessary) to check for them - same call also covers
            # the organizer, who's excluded by event id rather than
            # by window, so `window_changed` alone (not a
            # disjoint-move test) decides whether to re-check them.
            if check_primary_calendar or attendees_to_check:
                _run_and_accumulate(
                    effective_start,
                    effective_end,
                    attendees_to_check,
                    check_primary_calendar=check_primary_calendar,
                )

            # A retained attendee's own busy block for THIS event
            # covers the entire OLD window - querying that overlap
            # can't tell "busy because of this event" from a real
            # conflict. Only the portion of the new window that's
            # genuinely new territory (window_delta_segments - empty
            # for an unchanged/shrunk window, up to two segments for
            # a partial nudge that extends past the old window on one
            # or both sides, or the whole new window for a fully
            # disjoint move) can hide a real conflict for them.
            if existing_attendees_to_check:
                for seg_start, seg_end in _window_delta_segments(
                    existing_start_key,
                    existing_end_key,
                    effective_start_key,
                    effective_end_key,
                ):
                    hit_scope_error = _run_and_accumulate(
                        seg_start.isoformat(),
                        seg_end.isoformat(),
                        existing_attendees_to_check,
                        check_primary_calendar=False,
                    )
                    # Every remaining segment would hit this same scope
                    # error too - nothing left to gain by attempting them.
                    if hit_scope_error:
                        break

            # A both-sides-widened window produces two delta segments
            # (the new territory on each side), both checked against the
            # SAME existing_attendees_to_check list - an attendee who's
            # unverifiable for a reason unrelated to which segment ran
            # (absent from every freebusy response, or their own
            # per-attendee error) would otherwise land in
            # unchecked_attendees once per segment. Dedup both
            # accumulators once, after every block above has had its
            # chance to contribute, rather than per-block (which would
            # miss a duplicate straddling the organizer/attendee split).
            unchecked_attendees = list(dict.fromkeys(unchecked_attendees))
            all_conflicts = list(
                {
                    (
                        conflict.get("calendar"),
                        conflict.get("summary"),
                        conflict.get("start"),
                        conflict.get("end"),
                    ): conflict
                    for conflict in all_conflicts
                }.values()
            )

            if pending_scope_error is not None and not all_conflicts:
                raise pending_scope_error

            if all_conflicts:
                return _conflict_response(
                    all_conflicts,
                    unchecked_attendees,
                    effective_start,
                    effective_end,
                    check_error=(
                        str(pending_scope_error)
                        if pending_scope_error is not None
                        else None
                    ),
                )
            if unchecked_attendees:
                return _incomplete_check_response(
                    unchecked_attendees, effective_start, effective_end
                )

        if summary:
            event["summary"] = summary
        # An all-day event's start is a bare "date" (no "T"), never a
        # "dateTime" - Google doesn't attach (or require) a timeZone to a
        # whole-day occurrence. Determined from the CURRENT value (after
        # any start_time/end_time reassignment, which now correctly
        # writes "date" for a bare-date value), so moving an all-day
        # event to a specific dateTime in this same call correctly stops
        # treating it as all-day.
        current_start_value, is_all_day = _resolve_side(event, "start", start_time)
        # Google requires start and end to be the SAME kind (both a bare
        # "date" or both a "dateTime") - never a mix. Passing only one of
        # start_time/end_time to convert an all-day event to a timed one
        # (or vice versa) would otherwise silently leave the other side in
        # its old shape, producing a payload Google's API would reject.
        current_end_value, end_is_all_day = _resolve_side(event, "end", end_time)
        if (
            timing_update_requested
            and current_start_value is not None
            and current_end_value is not None
            and is_all_day != end_is_all_day
        ):
            raise ValueError(
                "a Google Calendar event's start and end must use the same kind: "
                "both bare dates for an all-day event or both dateTimes for a "
                "timed event"
            )
        if timing_update_requested and (
            current_start_value is None or current_end_value is None
        ):
            raise ValueError(
                "the existing event must contain both a valid start and end before "
                "its schedule or recurrence can be updated"
            )
        if schedule_update_requested:
            _reject_nonpositive_event_window(
                cast(str, current_start_value),
                cast(str, current_end_value),
                is_all_day=is_all_day,
                start_timezone=(
                    effective_start_timezone
                    if event_is_recurring
                    else own_start_timezone
                ),
                end_timezone=(
                    effective_end_timezone if event_is_recurring else own_end_timezone
                ),
            )
        # Single source of truth for what timeZone (if any) belongs on
        # each side of this event. Previously computed independently in
        # three separate places (a per-field "reuse existing" fallback on
        # start_time/end_time reassignment, an explicit-timezone stamp,
        # and the recurrence branch's own fallback) - between them they
        # missed real combinations (a plain reschedule of an
        # already-recurring event with no existing zone at all sent no
        # timeZone whatsoever). Computed per side, not one shared value:
        # start and end can legitimately have different timeZones (e.g. a
        # flight), so falling back to *start's* zone for *end* too would
        # silently clobber a genuinely-different existing end zone - each
        # side's own zone (explicit override, else its own existing
        # timeZone) only falls back to the *other* side's own zone as a
        # last resort, when it has none of its own at all (symmetric:
        # applies in both directions).
        if (
            event_is_recurring
            and not is_all_day
            and (recurrence is not None or start_time or end_time or timezone)
        ):
            # Google requires timeZone unconditionally for a recurring
            # event, regardless of any offset already in
            # current_start_value/current_end_value - the offset fixes
            # this occurrence's instant, timeZone governs how the
            # recurrence itself expands (e.g. across DST transitions).
            # This applies whenever the event already has a recurrence,
            # not just when this call's own recurrence argument sets one
            # - leaving recurrence unset on an update doesn't clear it.
            # Gated on this call actually touching recurrence, start/end,
            # or timezone, not on every update to an already-recurring
            # event. A metadata-only change (summary, attendees, ...) does
            # not rewrite start/end, so it should not be blocked by a zone
            # the *existing* (untouched) data happens to be missing.
            if not effective_start_timezone:
                raise ValueError(
                    "timezone is required when setting recurrence or rescheduling "
                    "a timed recurring event (Google expands its occurrences in "
                    "this timezone, and the event doesn't already have one)"
                )
            if (
                not timezone
                and not own_start_timezone
                and current_start_value is not None
                and _has_own_utc_offset(current_start_value)
            ):
                raise ValueError(
                    "the recurring event's start has a UTC offset but no "
                    "timeZone; the end's timeZone cannot be safely applied to "
                    "it, so pass timezone explicitly"
                )
            if (
                not timezone
                and not own_end_timezone
                and current_end_value is not None
                and _has_own_utc_offset(current_end_value)
            ):
                raise ValueError(
                    "the recurring event's end has a UTC offset but no "
                    "timeZone; the start's timeZone cannot be safely applied to "
                    "it, so pass timezone explicitly"
                )
            # cast(), not a runtime check: the raise above already
            # guarantees effective_start_timezone is set here, and
            # effective_end_timezone always falls back to it.
            rule_only_replacement = bool(
                recurrence is not None
                and raw_existing_recurrence
                and not schedule_update_requested
            )
            if not rule_only_replacement:
                _stamp_timezone(
                    event,
                    "start",
                    current_start_value,
                    cast(str, effective_start_timezone),
                    force=True,
                )
                _stamp_timezone(
                    event,
                    "end",
                    current_end_value,
                    cast(str, effective_end_timezone),
                    force=True,
                )
        elif (
            not is_all_day
            and timezone
            and (
                _has_own_utc_offset(cast(str, current_start_value))
                or _has_own_utc_offset(cast(str, current_end_value))
            )
        ):
            raise ValueError(
                "timezone cannot be combined with an offset-bearing start_time or "
                "end_time on a non-recurring event; omit timezone or pass local "
                "dateTimes without offsets"
            )
        elif not is_all_day and (own_start_timezone or own_end_timezone):
            # For a non-recurring event, timeZone is optional. Apply an explicit
            # zone to naive values, or reuse each side's stored zone when safe.
            if own_start_timezone:
                _stamp_timezone(
                    event,
                    "start",
                    current_start_value,
                    own_start_timezone,
                    force=False,
                )
            if own_end_timezone:
                _stamp_timezone(
                    event, "end", current_end_value, own_end_timezone, force=False
                )

        if (
            recurrence is None
            and start_changed
            and not kind_conversion_requested
            and isinstance(existing_recurrence, list)
        ):
            for retained_rrule in existing_recurrence:
                if _recurrence_property_name(retained_rrule) == "RRULE":
                    _normalize_rrule(
                        _property_value(retained_rrule),
                        cast(str, current_start_value),
                        effective_start_timezone,
                    )

        stored_exceptions_may_shift = bool(
            raw_existing_recurrence
            and (
                recurrence is not None
                or (start_time is not None and start_changed)
                or timezone_changes_schedule_zone
                or kind_conversion_requested
            )
        )
        if stored_exceptions_may_shift:
            if not acknowledge_recurring_exception_risk:
                raise ValueError(
                    "Google Calendar cannot atomically check instance exceptions "
                    "and update their recurring master; pass "
                    "acknowledge_recurring_exception_risk=True only after the user "
                    "accepts that retained EXDATE/RDATE/EXRULE values may need "
                    "separate adjustment and that another client could create, "
                    "edit, or cancel an exception between the check and update"
                )
            if _series_has_exceptions(
                service,
                event_id,
                (
                    event.get("iCalUID")
                    if isinstance(event.get("iCalUID"), str)
                    else None
                ),
            ):
                raise ValueError(
                    "the existing recurring series has edited or cancelled "
                    "instances whose meaning cannot be safely preserved after "
                    "changing its recurrence rule, start time, or expansion timezone"
                )

        if description:
            event["description"] = description
        if location:
            event["location"] = location
        if meeting_link:
            _attach_meeting_link(event, meeting_link)
        if recurrence is not None:
            # cast(): the earlier "could not determine the event's start
            # time" check already guarantees current_start_value is set
            # whenever recurrence is not None.
            new_rrule = normalized_conversion_rrule or _normalize_rrule(
                recurrence,
                cast(str, current_start_value),
                effective_start_timezone,
            )
            event["recurrence"] = _merge_recurrence(existing_recurrence, new_rrule)
        if added_attendees:
            # Only append the newly-added attendees - existing entries are
            # left completely untouched (dict identity and all), so their
            # RSVP state (responseStatus, optional, comment, ...) is never
            # at risk of being clobbered by a re-submission.
            event["attendees"] = (event.get("attendees") or []) + [
                {"email": address} for address in added_attendees
            ]
        requested_conference = _apply_conference_request(event, add_google_meet)

        # `timezone` is validated but never belongs on an all-day boundary.
        # Base the no-op decision on the effective body so syntactic attendee
        # arguments and notification flags cannot re-enable an unchanged PUT.
        if timezone and is_all_day and event == fetched_event:
            return _event_response(event)

        request = service.events().update(
            calendarId="primary",
            eventId=event_id,
            body=event,
            **_api_call_kwargs(event, notify_attendees),
        )
        if event.get("etag"):
            # events.update replaces the full resource. Guard the snapshot
            # fetched before conflict preflight so a concurrent Calendar edit
            # cannot be silently overwritten by this stale body.
            request.headers["If-Match"] = event["etag"]
        try:
            updated_event = request.execute()
        except HttpError as exc:
            if exc.resp.status == 412:
                raise RuntimeError(
                    "The event changed while its availability was being checked. "
                    "No update was applied; fetch the latest event and retry."
                ) from exc
            raise
        return _event_response(updated_event)

    except Exception as e:
        logger.error(f"Error updating event: {e}")
        return json.dumps(
            {"status": "error", "message": _error_message(e, requested_conference)}
        )


@mcp.tool(annotations=OVERWRITING_WRITE)
def google_calendar_delete_events(event_id: str) -> str:
    """
    Delete an existing event in Google Calendar.
    """
    try:
        service = get_calendar_service()
        service.events().delete(calendarId="primary", eventId=event_id).execute()
        return json.dumps(
            {"status": "success", "message": "Event deleted successfully"}
        )
    except Exception as e:
        logger.error(f"Error deleting event: {e}")
        return json.dumps({"status": "error", "message": str(e)})


@mcp.tool(annotations=OVERWRITING_WRITE)
def google_calendar_respond_to_event(
    event_id: str,
    response: str,
    comment: str = "",
    notify_organizer: bool = True,
) -> str:
    """
    Accept, decline or tentatively accept a Google Calendar invitation on the
    user's primary calendar. Only call this when the user has explicitly asked
    to respond to this event (for example "accept the 3pm invite"); never pick a
    response on the user's behalf.
    response must be one of "accepted", "declined" or "tentative" (case and
    surrounding whitespace are ignored); "needsAction" is not a reply and is
    rejected. The tool changes only the caller's own attendee entry (the one
    Google marks with self=true): it sets that entry's responseStatus and, when
    comment is not empty, that entry's comment. If the response changes and no
    new comment is given, an existing comment on that entry is cleared, so an
    old note cannot stay attached to a different reply; a non-empty comment is
    written as the new note. No other attendee entry is ever sent or modified.
    If the caller's own attendee entry already has the requested responseStatus
    and the comment is omitted or unchanged, the tool writes nothing and returns
    the current event with "changed": false in the result, so a retry cannot send
    the organizer a duplicate reply.
    notify_organizer=True (the default) lets Google send its notification for
    this reply; pass False to send none.
    A reply only applies to an invitation someone else organized. When the user
    is the organizer of the event - including when only the caller's own
    attendee entry carries organizer=true - the tool returns an error without
    writing, because declining one's own meeting would only change the
    organizer's own responseStatus and leave the meeting in place. To cancel a
    meeting the user organized, use google_calendar_delete_events.
    This tool never adds the user as an attendee, so an invitation that is not
    on the primary calendar as the caller's own attendee entry (for example one
    delivered through a Google group) returns an error instead; respond in
    Google Calendar itself in that case. It also returns an error, without
    writing, when the event is not found on the primary calendar or when it is
    cancelled.
    google_calendar_search_events lists occurrences of a recurring series (each
    carrying a recurringEventId pointing at the actual series), so passing an
    occurrence's id answers only that occurrence. Pass the series' own id
    (recurringEventId) to answer the whole series; occurrences that were edited
    separately before may keep their own response, because Google does not
    document how a series-wide reply interacts with existing exceptions.
    Declining an invitation is not the same as deleting the event: use this
    tool to decline it, and google_calendar_delete_events only to actually
    remove an event. Like the other Calendar tools, this only works on the
    primary calendar.
    """
    try:
        if not isinstance(event_id, str) or not event_id.strip():
            raise ValueError(
                "event_id is required: pass the id of the event on the user's "
                "primary calendar, for example the id returned by "
                "google_calendar_search_events. Nothing was written."
            )
        normalized_response = (
            response.strip().lower() if isinstance(response, str) else ""
        )
        if normalized_response not in _RSVP_RESPONSES:
            raise ValueError(
                f"response must be one of {', '.join(_RSVP_RESPONSES)}; "
                f"got {response!r}. Nothing was written."
            )
        comment_text = comment.strip() if isinstance(comment, str) else ""

        service = get_calendar_service()
        try:
            event = (
                service.events().get(calendarId="primary", eventId=event_id).execute()
            )
        except HttpError as exc:
            if exc.resp.status in (404, 410):
                raise ToolError(
                    f"Event {event_id!r} was not found on the user's primary "
                    "calendar. Nothing was written; use "
                    "google_calendar_search_events to find its id."
                ) from exc
            raise

        if event.get("status") == "cancelled":
            raise ValueError(
                f"Event {event_id!r} is cancelled, so there is no invitation "
                "to respond to. Nothing was written."
            )

        attendees = event.get("attendees") or []
        own_entry = next(
            (
                attendee
                for attendee in attendees
                if isinstance(attendee, dict) and attendee.get("self") is True
            ),
            None,
        )
        organizer = event.get("organizer") or {}
        caller_is_organizer = organizer.get("self") is True or (
            own_entry is not None and own_entry.get("organizer") is True
        )

        if caller_is_organizer:
            # A reply only applies to an invitation someone else organized.
            # Declining one's own meeting would only change the organizer's own
            # responseStatus and leave the meeting exactly as it is for every
            # guest, so point at deleting it instead of writing a reply that
            # does not cancel anything.
            raise ValueError(
                "The user is the organizer of this event, so there is no "
                "invitation to respond to: a reply only applies to an "
                "invitation someone else organized. Nothing was written; to "
                "cancel a meeting the user organized, use "
                "google_calendar_delete_events."
            )
        if own_entry is None:
            raise ValueError(
                "The user is not an attendee of this event (the invitation may "
                "have arrived through a Google group, a forward or a shared "
                "calendar), so there is no reply to set. Nothing was written; "
                "respond in Google Calendar itself. This tool never adds the "
                "user as an attendee."
            )

        existing_comment = own_entry.get("comment") or ""
        response_unchanged = own_entry.get("responseStatus") == normalized_response
        comment_unchanged = not comment_text or comment_text == existing_comment
        if response_unchanged and comment_unchanged:
            # Patching the same reply again would send the organizer another
            # notification for a reply they already have. Reuse the normal
            # success envelope and mark the result as not written.
            response_payload = json.loads(_event_response(event))
            response_payload["changed"] = False
            response_payload["message"] = (
                "No reply was sent: the caller's attendee entry already has "
                "this response and no comment change was requested. Nothing was "
                "written."
            )
            return json.dumps(response_payload)

        # Google's documented way to change only the caller's reply is a body
        # with just that attendee entry plus attendeesOmitted=true, not the
        # full attendee list: a list read back from get() can be incomplete
        # (guestsCanSeeOtherGuests=false, maxAttendees) and another guest can
        # answer between get() and patch(), so re-sending the whole list could
        # drop or revert someone else's reply.
        own = copy.deepcopy(own_entry)
        own["responseStatus"] = normalized_response
        if comment_text:
            own["comment"] = comment_text
        elif existing_comment:
            # The response changed and no replacement note was given, so clear
            # the old note explicitly: under attendeesOmitted an omitted
            # comment key has no documented meaning, while "" clears the note
            # under either interpretation.
            own["comment"] = ""
        body = {"attendees": [own], "attendeesOmitted": True}

        send_updates = "all" if notify_organizer else "none"
        updated_event = (
            service.events()
            .patch(
                calendarId="primary",
                eventId=event_id,
                body=body,
                sendUpdates=send_updates,
            )
            .execute()
        )
        return _event_response(updated_event)

    except ToolError:
        raise
    except ValueError as e:
        logger.error("Invalid calendar RSVP request: %s", e)
        return json.dumps({"status": "error", "message": str(e)})
    except Exception as e:
        logger.error("Error responding to event: %s", type(e).__name__)
        raise ToolError(_rsvp_error_message(e)) from e


if __name__ == "__main__":
    mcp.run()
