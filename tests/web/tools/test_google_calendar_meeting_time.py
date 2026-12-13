"""The fixed counting rules of google_calendar_meeting_time.

Every event fixture is a complete Google events.list item, with the fields this
tool never reads and with the booleans written out, and the fake service trims
each page through the `fields` string the tool asked for before it answers. A
test therefore sees what Google would really return for that request: a boolean
at its default value is gone at every depth, an object with nothing left is gone
with it, and an organizer who is not the user has no `self` field. Each rule
test changes one thing about the same plain counted meeting, so a fixture that
stops being excluded shows up as a wrong count rather than as a coincidence.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from typing import Any

import httplib2
import pytest
from googleapiclient.errors import HttpError

from xagent.web.tools.mcp import calendar
from xagent.web.tools.mcp import calendar_meeting_time as meeting_time
from xagent.web.tools.mcp.calendar_meeting_time import (
    last_week,
    own_response,
    today_in,
)

SYDNEY = "Australia/Sydney"
# 2026-12-13T21:00:00Z is Monday 2026-12-14 08:00 in Sydney and still Sunday
# 2026-12-13 13:00 in Los Angeles.
FROZEN_NOW = "2026-12-13T21:00:00+00:00"
DATA_FIELDS = (
    "nextPageToken,items(start,end,eventType,"
    "attendees(email,self,resource,responseStatus,organizer),"
    "organizer)"
)


def _attendee(
    email: str,
    response_status: str | None = "accepted",
    *,
    me: bool = False,
    resource: bool = False,
    organizer: bool = False,
) -> dict[str, Any]:
    """A complete Google attendee, its false booleans written out."""
    attendee: dict[str, Any] = {
        "email": email,
        "displayName": email.split("@")[0],
        "self": me,
        "resource": resource,
        "organizer": organizer,
        "optional": False,
        "responseStatus": response_status,
    }
    if response_status is None:
        del attendee["responseStatus"]
    return attendee


def _organizer(email: str, *, me: bool = False) -> dict[str, Any]:
    """A complete Google organizer, its false booleans written out."""
    return {"email": email, "displayName": email.split("@")[0], "self": me}


_ME_ACCEPTED = _attendee("me@example.com", "accepted", me=True)
_OTHER_ATTENDEE = _attendee("teammate@example.com")
_ME_ORGANIZER = _organizer("me@example.com", me=True)


def _event(
    start: dict[str, Any] | str = "2026-12-07T10:00:00+11:00",
    end: dict[str, Any] | str = "2026-12-07T11:00:00+11:00",
    **fields: Any,
) -> dict[str, Any]:
    """A complete events.list item for a counted one-hour meeting in the Sydney
    week of 2026-12-07..13: the user organized and accepted it and one other
    person is on it. Every field Google sends is here, including the ones this
    tool never reads, because the fake service is what trims an event."""
    event: dict[str, Any] = {
        "kind": "calendar#event",
        "etag": '"3460000000000000"',
        "id": "event-id-1",
        "status": "confirmed",
        "htmlLink": "https://www.google.com/calendar/event?eid=event-id-1",
        "created": "2026-11-01T00:00:00.000Z",
        "updated": "2026-11-02T00:00:00.000Z",
        "summary": "Weekly sync",
        "description": "Agenda is in the shared doc.",
        "location": "Google Meet",
        "creator": {"email": "me@example.com", "self": True},
        "organizer": _ME_ORGANIZER,
        "start": start if isinstance(start, dict) else {"dateTime": start},
        "end": end if isinstance(end, dict) else {"dateTime": end},
        "attendees": [_ME_ACCEPTED, _OTHER_ATTENDEE],
        "reminders": {"useDefault": True},
        "eventType": "default",
        "transparency": "opaque",
        "visibility": "default",
        "guestsCanModify": False,
        "iCalUID": "event-id-1@google.com",
        "sequence": 0,
    }
    event.update(fields)
    return event


def _event_without_summary() -> dict[str, Any]:
    event = _event()
    del event["summary"]
    return event


def _event_without_attendees(**fields: Any) -> dict[str, Any]:
    event = _event(**fields)
    del event["attendees"]
    return event


def _fields_parts(fields_spec: str) -> dict[str, str | None]:
    """The names a `fields` string asks for, each with its own parenthesised
    part or None: "a,b(c,d)" reads {"a": None, "b": "c,d"}.

    Only the "a,b(c,d)" spelling this tool sends is supported: names separated
    by commas, and a name's fields in parentheses right after it.
    """
    pieces: list[str] = []
    depth = 0
    start = 0
    for index, character in enumerate(fields_spec):
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
        elif character == "," and depth == 0:
            pieces.append(fields_spec[start:index])
            start = index + 1
    pieces.append(fields_spec[start:])

    parts: dict[str, str | None] = {}
    for piece in pieces:
        name, bracket, sub_spec = piece.partition("(")
        parts[name] = sub_spec[:-1] if bracket else None
    return parts


def _strip_empty(value: Any) -> Any:
    """`value` as Google returns it, at every depth: a boolean at its default
    value and an object it emptied are left out."""
    if isinstance(value, list):
        return [element for element in map(_strip_empty, value) if element != {}]
    if not isinstance(value, dict):
        return value
    stripped: dict[str, Any] = {}
    for name, element in value.items():
        kept = _strip_empty(element)
        if kept is False or (isinstance(kept, dict) and not kept):
            continue
        stripped[name] = kept
    return stripped


def _project(value: Any, fields_spec: str) -> Any:
    """`value` as Google answers a request that asked for `fields_spec`.

    Only the names the string asks for survive at each level, and each element
    of a list is projected the same way. A boolean at its default value and an
    object left with nothing are left out at every depth, inside a wholly
    requested value too, so the organizer of an event someone else organized
    keeps its names but not its default `self`, and an event with no attendees
    field has no attendees key.
    """
    if isinstance(value, list):
        return [
            element
            for element in (_project(item, fields_spec) for item in value)
            if element != {}
        ]
    if not isinstance(value, dict):
        return value

    projected: dict[str, Any] = {}
    for name, sub_spec in _fields_parts(fields_spec).items():
        if name not in value:
            continue
        kept = (
            _project(value[name], sub_spec) if sub_spec else _strip_empty(value[name])
        )
        if kept is False or (isinstance(kept, dict) and not kept):
            continue
        projected[name] = kept
    return projected


def test_the_projection_keeps_only_the_requested_nested_keys():
    page = _project(
        {"nextPageToken": "page-2", "timeZone": SYDNEY, "items": [_event()]},
        "nextPageToken,items(start,attendees(email,self))",
    )

    assert page["nextPageToken"] == "page-2"
    assert "timeZone" not in page
    (event,) = page["items"]
    assert set(event) == {"start", "attendees"}
    assert event["start"] == {"dateTime": "2026-12-07T10:00:00+11:00"}
    assert event["attendees"] == [
        {"email": "me@example.com", "self": True},
        {"email": "teammate@example.com"},
    ]


def test_the_projection_leaves_out_a_false_boolean():
    projected = _project(
        {"attendees": [_OTHER_ATTENDEE, _ME_ACCEPTED]},
        "attendees(email,self,resource,organizer,responseStatus)",
    )

    assert projected == {
        "attendees": [
            {"email": "teammate@example.com", "responseStatus": "accepted"},
            {"email": "me@example.com", "self": True, "responseStatus": "accepted"},
        ]
    }


def test_the_projection_leaves_out_an_object_it_emptied():
    organizer = _organizer("boss@example.com")

    assert _project({"organizer": organizer}, "organizer(self)") == {}
    assert _project({"attendees": [_OTHER_ATTENDEE]}, "attendees(self)") == {
        "attendees": []
    }


def test_the_projection_strips_a_wholly_requested_value_at_every_depth():
    page = _project({"items": [_event()]}, "items(organizer,attendees)")

    (event,) = page["items"]
    assert event["organizer"] == {
        "email": "me@example.com",
        "displayName": "me",
        "self": True,
    }
    assert event["attendees"] == [
        {
            "email": "me@example.com",
            "displayName": "me",
            "self": True,
            "responseStatus": "accepted",
        },
        {
            "email": "teammate@example.com",
            "displayName": "teammate",
            "responseStatus": "accepted",
        },
    ]
    assert _project({"organizer": {"self": False}}, "organizer") == {}


class _Request:
    def __init__(self, result: dict[str, Any]):
        self._result = result

    def execute(self) -> dict[str, Any]:
        return self._result


class _FakeService:
    """The Calendar service as events.list alone is used here.

    A call whose `fields` is "timeZone" is the time-zone read and answers with
    `time_zone`; every other call is a page read and answers with the page
    registered under its `pageToken`, where None is the first page, with its
    complete events projected through the `fields` string that call asked for,
    the way Google trims a response. The projection drops a boolean at its
    default value; that matches Google for the booleans this tool asks for
    (`self`, `resource` and `organizer` all default to false) but not for one
    that defaults to true, which Google answers with when it is false and which
    no rule here reads. A call for the `pageToken` in `error_page` raises its
    error instead of answering. Every call's kwargs is recorded in `calls`, in
    order.
    """

    def __init__(
        self,
        time_zone: str = SYDNEY,
        pages: dict[str | None, dict[str, Any]] | None = None,
        error_page: tuple[str, Exception] | None = None,
    ):
        self.time_zone = time_zone
        self.pages = pages if pages is not None else {None: {"items": []}}
        self.error_page = error_page
        self.calls: list[dict[str, Any]] = []

    def events(self) -> "_FakeService":
        return self

    def list(self, **kwargs: Any) -> _Request:
        self.calls.append(kwargs)
        if self.error_page and kwargs.get("pageToken") == self.error_page[0]:
            raise self.error_page[1]
        if kwargs.get("fields") == "timeZone":
            return _Request({"timeZone": self.time_zone})
        return _Request(_project(self.pages[kwargs.get("pageToken")], kwargs["fields"]))

    @property
    def data_calls(self) -> list[dict[str, Any]]:
        return [call for call in self.calls if call.get("fields") != "timeZone"]


def _run(
    monkeypatch: pytest.MonkeyPatch,
    service: _FakeService,
    now: str = FROZEN_NOW,
    **arguments: Any,
) -> tuple[dict[str, Any], _FakeService]:
    frozen = datetime.fromisoformat(now)
    monkeypatch.setattr(calendar, "get_calendar_service", lambda: service)
    monkeypatch.setattr(meeting_time, "_now", lambda: frozen)
    return json.loads(calendar.google_calendar_meeting_time(**arguments)), service


def _excluded(**counts: int) -> dict[str, int]:
    empty = {exclusion.key: 0 for exclusion in meeting_time.EXCLUSIONS}
    empty.update(counts)
    return empty


# -- The period: last week means the calendar's own week -----------------------


def test_no_dates_counts_last_week_of_the_sydney_calendar(monkeypatch):
    result, service = _run(monkeypatch, _FakeService(time_zone=SYDNEY))

    assert result["status"] == "success"
    assert result["period"] == {
        "start_date": "2026-12-07",
        "end_date": "2026-12-13",
        "time_zone": SYDNEY,
    }
    assert service.data_calls[0]["timeMin"] == "2026-12-07T00:00:00+11:00"
    assert service.data_calls[0]["timeMax"] == "2026-12-14T00:00:00+11:00"


def test_no_dates_counts_last_week_of_the_los_angeles_calendar(monkeypatch):
    result, service = _run(monkeypatch, _FakeService(time_zone="America/Los_Angeles"))

    assert result["period"] == {
        "start_date": "2026-11-30",
        "end_date": "2026-12-06",
        "time_zone": "America/Los_Angeles",
    }
    assert service.data_calls[0]["timeMin"] == "2026-11-30T00:00:00-08:00"
    assert service.data_calls[0]["timeMax"] == "2026-12-07T00:00:00-08:00"


@pytest.mark.parametrize(
    ("today", "expected"),
    [
        (date(2026, 12, 14), (date(2026, 12, 7), date(2026, 12, 13))),
        (date(2026, 12, 9), (date(2026, 11, 30), date(2026, 12, 6))),
        (date(2026, 12, 13), (date(2026, 11, 30), date(2026, 12, 6))),
        (date(2026, 12, 7), (date(2026, 11, 30), date(2026, 12, 6))),
    ],
    ids=["monday", "wednesday", "sunday", "monday-a-week-earlier"],
)
def test_last_week_runs_monday_to_sunday(today, expected):
    assert last_week(today) == expected


def test_now_is_an_aware_utc_instant():
    assert meeting_time._now().tzinfo is UTC


def test_today_in_uses_the_zone_of_the_instant(monkeypatch):
    from zoneinfo import ZoneInfo

    frozen = datetime.fromisoformat(FROZEN_NOW)
    monkeypatch.setattr(meeting_time, "_now", lambda: frozen)

    assert today_in(ZoneInfo(SYDNEY)) == date(2026, 12, 14)
    assert today_in(ZoneInfo("America/Los_Angeles")) == date(2026, 12, 13)


# -- What counts ---------------------------------------------------------------


_COUNTED_CASES = [
    pytest.param(_event(), id="organizer-with-another-attendee"),
    pytest.param(
        _event(
            attendees=[
                _attendee("me@example.com", "needsAction", me=True),
                _OTHER_ATTENDEE,
            ]
        ),
        id="organizer-own-entry-still-needs-action",
    ),
    pytest.param(
        _event(
            attendees=[
                _attendee("me@example.com", "needsAction", me=True, organizer=True),
                _OTHER_ATTENDEE,
            ],
            organizer=_organizer("me@example.com"),
        ),
        id="own-entry-marked-organizer",
    ),
    pytest.param(
        _event(
            attendees=[_ME_ACCEPTED],
            organizer={"id": "organizer-id", "displayName": "Outside organizer"},
        ),
        id="organizer-without-an-email",
    ),
    pytest.param(
        _event(organizer=_organizer("teammate@example.com")),
        id="accepted",
    ),
    pytest.param(
        _event(
            attendees=[
                _attendee("me@example.com", "tentative", me=True),
                _OTHER_ATTENDEE,
            ],
            organizer=_organizer("teammate@example.com"),
        ),
        id="tentative",
    ),
    pytest.param(
        _event(attendees=[_ME_ACCEPTED], organizer=_organizer("boss@example.com")),
        id="hidden-guest-list-organized-by-someone-else",
    ),
    pytest.param(_event(transparency="transparent"), id="transparent"),
    pytest.param(_event_without_summary(), id="without-summary"),
]


@pytest.mark.parametrize("event", _COUNTED_CASES)
def test_a_counted_meeting_counts(monkeypatch, event):
    result, _ = _run(monkeypatch, _FakeService(pages={None: {"items": [event]}}))

    assert result["meeting_count"] == 1
    assert result["total_minutes"] == 60
    assert result["excluded"] == _excluded()


def test_own_response_is_the_users_own_entry_only():
    assert own_response(_event()) == "accepted"
    assert own_response(_event(attendees=[_OTHER_ATTENDEE])) is None


# -- Answers the rules do not know ---------------------------------------------


_UNKNOWN_RESPONSE_OWN_ENTRIES = [
    pytest.param(_attendee("me@example.com", None, me=True), id="no-response-status"),
    pytest.param(
        _attendee("me@example.com", "maybe", me=True), id="not-a-google-answer"
    ),
]


@pytest.mark.parametrize("own_entry", _UNKNOWN_RESPONSE_OWN_ENTRIES)
def test_an_invitation_whose_answer_is_unknown_is_not_answered(monkeypatch, own_entry):
    event = _event(
        attendees=[own_entry, _OTHER_ATTENDEE],
        organizer=_organizer("boss@example.com"),
    )

    result, _ = _run(monkeypatch, _FakeService(pages={None: {"items": [event]}}))

    assert result["meeting_count"] == 0
    assert result["total_minutes"] == 0
    assert result["excluded"] == _excluded(not_responded=1)


@pytest.mark.parametrize("own_entry", _UNKNOWN_RESPONSE_OWN_ENTRIES)
def test_an_organizers_unknown_answer_still_counts(monkeypatch, own_entry):
    event = _event(attendees=[own_entry, _OTHER_ATTENDEE])

    result, _ = _run(monkeypatch, _FakeService(pages={None: {"items": [event]}}))

    assert result["meeting_count"] == 1
    assert result["total_minutes"] == 60
    assert result["excluded"] == _excluded()


# -- What does not count -------------------------------------------------------


_EXCLUDED_CASES = [
    pytest.param(
        _event(
            attendees=[
                _attendee("me@example.com", "declined", me=True),
                _OTHER_ATTENDEE,
            ]
        ),
        "declined",
        id="declined",
    ),
    pytest.param(
        _event(start={"date": "2026-12-08"}, end={"date": "2026-12-09"}),
        "all_day",
        id="all-day",
    ),
    pytest.param(
        _event(
            start={"date": "2026-12-09"},
            end={"date": "2026-12-10"},
            eventType="outOfOffice",
        ),
        "out_of_office",
        id="all-day-out-of-office",
    ),
    pytest.param(
        _event(
            start={"date": "2026-12-10"},
            end={"date": "2026-12-11"},
            eventType="birthday",
        ),
        "all_day",
        id="birthday",
    ),
    pytest.param(_event(eventType="focusTime"), "focus_time", id="focus-time"),
    pytest.param(
        _event(
            start={"date": "2026-12-10"},
            end={"date": "2026-12-11"},
            eventType="focusTime",
        ),
        "focus_time",
        id="all-day-focus-time",
    ),
    pytest.param(
        _event(
            start={"date": "2026-12-11"},
            end={"date": "2026-12-12"},
            eventType="workingLocation",
        ),
        "working_location",
        id="working-location",
    ),
    pytest.param(
        _event_without_attendees(
            eventType="fromGmail",
            organizer=_organizer("unknownorganizer@calendar.google.com"),
        ),
        "from_gmail",
        id="from-gmail-without-the-users-entry",
    ),
    pytest.param(
        _event(
            attendees=[_ME_ACCEPTED],
            eventType="fromGmail",
            organizer=_organizer("bookings@airline.example"),
        ),
        "from_gmail",
        id="from-gmail-accepted",
    ),
    pytest.param(
        _event(
            start={"date": "2026-12-08"},
            end={"date": "2026-12-09"},
            eventType="fromGmail",
            organizer=_organizer("unknownorganizer@calendar.google.com"),
        ),
        "from_gmail",
        id="all-day-from-gmail",
    ),
]


@pytest.mark.parametrize(("event", "reason"), _EXCLUDED_CASES)
def test_an_excluded_event_is_counted_under_its_reason(monkeypatch, event, reason):
    result, _ = _run(monkeypatch, _FakeService(pages={None: {"items": [event]}}))

    assert result["meeting_count"] == 0
    assert result["total_minutes"] == 0
    assert result["excluded"] == _excluded(**{reason: 1})


def test_the_gmail_rule_goes_by_the_event_type_not_the_organizer(monkeypatch):
    # The same placeholder organizer the two fromGmail cases above carry, on
    # an ordinary event: only eventType decides, so this one counts.
    event = _event(organizer=_organizer("unknownorganizer@calendar.google.com"))

    result, _ = _run(monkeypatch, _FakeService(pages={None: {"items": [event]}}))

    assert result["meeting_count"] == 1
    assert result["total_minutes"] == 60
    assert result["excluded"] == _excluded()


_NO_OTHER_PARTICIPANT_CASES = [
    pytest.param(_event(attendees=[_ME_ACCEPTED]), id="only-the-user"),
    pytest.param(
        _event(
            attendees=[
                _ME_ACCEPTED,
                _attendee("room@resource.calendar.google.com", None, resource=True),
            ]
        ),
        id="the-user-and-a-room",
    ),
    pytest.param(_event_without_attendees(), id="no-attendee-list"),
    pytest.param(
        _event(
            attendees=[
                _attendee("me@example.com", "accepted", me=True, organizer=True),
            ],
            organizer=_organizer("me@example.com"),
        ),
        id="own-entry-marked-organizer-alone",
    ),
]


@pytest.mark.parametrize("event", _NO_OTHER_PARTICIPANT_CASES)
def test_an_event_without_another_participant_is_excluded(monkeypatch, event):
    result, _ = _run(monkeypatch, _FakeService(pages={None: {"items": [event]}}))

    assert result["meeting_count"] == 0
    assert result["excluded"] == _excluded(no_other_attendees=1)


def test_a_declined_invitation_seen_alone_is_declined_not_a_personal_block(
    monkeypatch,
):
    event = _event(
        attendees=[_attendee("me@example.com", "declined", me=True)],
        organizer=_organizer("boss@example.com"),
    )

    result, _ = _run(monkeypatch, _FakeService(pages={None: {"items": [event]}}))

    assert result["excluded"] == _excluded(declined=1)


def test_declined_comes_before_no_other_attendees(monkeypatch):
    # The user organized their own meeting and declined it with nobody else
    # on it, so both the declined rule and the no-other-attendees rule match;
    # the event is reported as declined because that rule comes first.
    event = _event(attendees=[_attendee("me@example.com", "declined", me=True)])

    result, _ = _run(monkeypatch, _FakeService(pages={None: {"items": [event]}}))

    assert result["excluded"] == _excluded(declined=1)


@pytest.mark.parametrize(
    "event",
    [
        pytest.param(
            _event(
                attendees=[
                    _attendee("me@example.com", "needsAction", me=True),
                    _OTHER_ATTENDEE,
                ],
                organizer=_organizer("boss@example.com"),
            ),
            id="invited-needs-action",
        ),
        pytest.param(
            _event(
                attendees=[_attendee("team@example.com", None)],
                organizer=_organizer("boss@example.com"),
            ),
            id="group-invitation-without-the-users-entry",
        ),
    ],
)
def test_an_invitation_the_user_has_not_answered_is_excluded(monkeypatch, event):
    result, _ = _run(monkeypatch, _FakeService(pages={None: {"items": [event]}}))

    assert result["meeting_count"] == 0
    assert result["excluded"] == _excluded(not_responded=1)


# -- Overlap and touching ------------------------------------------------------


@pytest.mark.parametrize(
    ("events", "meeting_count", "total_minutes"),
    [
        (
            [
                _event("2026-12-07T10:00:00+11:00", "2026-12-07T11:00:00+11:00"),
                _event("2026-12-07T10:30:00+11:00", "2026-12-07T11:30:00+11:00"),
            ],
            2,
            90,
        ),
        (
            [
                _event("2026-12-07T10:00:00+11:00", "2026-12-07T12:00:00+11:00"),
                _event("2026-12-07T10:30:00+11:00", "2026-12-07T11:00:00+11:00"),
            ],
            2,
            120,
        ),
        (
            [
                _event("2026-12-07T10:00:00+11:00", "2026-12-07T11:00:00+11:00"),
                _event("2026-12-07T10:30:00+11:00", "2026-12-07T11:30:00+11:00"),
                _event("2026-12-07T11:00:00+11:00", "2026-12-07T12:00:00+11:00"),
            ],
            3,
            120,
        ),
        (
            [
                _event("2026-12-07T10:00:00+11:00", "2026-12-07T11:00:00+11:00"),
                _event("2026-12-07T11:00:00+11:00", "2026-12-07T12:00:00+11:00"),
            ],
            2,
            120,
        ),
    ],
    ids=["overlap", "containment", "chain", "touching"],
)
def test_overlapping_time_counts_once_but_every_meeting_counts(
    monkeypatch, events, meeting_count, total_minutes
):
    result, _ = _run(monkeypatch, _FakeService(pages={None: {"items": events}}))

    assert result["meeting_count"] == meeting_count
    assert result["total_minutes"] == total_minutes


def test_each_instance_of_a_recurring_series_counts(monkeypatch):
    # singleEvents has already split the series into instances, and each
    # instance is one meeting of the week.
    monday = _event(
        "2026-12-07T10:00:00+11:00",
        "2026-12-07T11:00:00+11:00",
        id="series_20261207T100000+11:00",
        iCalUID="series@google.com",
        recurringEventId="series",
        originalStartTime={"dateTime": "2026-12-07T10:00:00+11:00"},
    )
    thursday = _event(
        "2026-12-10T10:00:00+11:00",
        "2026-12-10T11:00:00+11:00",
        id="series_20261210T100000+11:00",
        iCalUID="series@google.com",
        recurringEventId="series",
        originalStartTime={"dateTime": "2026-12-10T10:00:00+11:00"},
    )

    result, _ = _run(
        monkeypatch, _FakeService(pages={None: {"items": [monday, thursday]}})
    )

    assert result["meeting_count"] == 2
    assert result["total_minutes"] == 120
    minutes = {day["date"]: day["minutes"] for day in result["by_day"]}
    assert minutes["2026-12-07"] == 60
    assert minutes["2026-12-10"] == 60


# -- The answer's own words ----------------------------------------------------

EXPECTED_BASIS = (
    "Counted: meeting time on your primary Google Calendar from Monday "
    "2026-12-07 to Sunday 2026-12-13 (Australia/Sydney time) in events you "
    "organized, accepted or tentatively accepted; overlapping time is counted "
    "once. Not counted: focus time, out-of-office entries, working-location "
    "entries, events Gmail added from your email, all-day events, events you "
    "declined, events with no other attendees and invitations you have not "
    "responded to."
)


def test_basis_says_exactly_what_was_counted(monkeypatch):
    result, _ = _run(monkeypatch, _FakeService())

    assert result["basis"] == EXPECTED_BASIS


def test_an_empty_period_reports_zero_and_every_day(monkeypatch):
    result, _ = _run(monkeypatch, _FakeService())

    assert result["meeting_count"] == 0
    assert result["total_minutes"] == 0
    assert result["total"] == "0h 0m"
    assert [day["minutes"] for day in result["by_day"]] == [0] * 7
    assert result["by_day"][0] == {
        "date": "2026-12-07",
        "weekday": "Monday",
        "minutes": 0,
    }
    assert result["excluded"] == _excluded()


def test_total_is_reported_in_hours_and_minutes(monkeypatch):
    events = [
        _event("2026-12-07T10:00:00+11:00", "2026-12-07T11:00:00+11:00"),
        _event("2026-12-08T10:00:00+11:00", "2026-12-08T11:00:00+11:00"),
    ]

    result, _ = _run(monkeypatch, _FakeService(pages={None: {"items": events}}))

    assert result["total_minutes"] == 120
    assert result["total"] == "2h 0m"


def test_durations_with_milliseconds_add_up_to_the_whole_minute(monkeypatch):
    # 600.002 + 2700.019 + 299.979 seconds is exactly one hour, but added up
    # as floating-point seconds they come to 3599.9999999999995, one minute
    # short after rounding down.
    events = [
        _event("2026-12-07T10:00:00.000+11:00", "2026-12-07T10:10:00.002+11:00"),
        _event("2026-12-07T11:00:00.000+11:00", "2026-12-07T11:45:00.019+11:00"),
        _event("2026-12-07T13:00:00.000+11:00", "2026-12-07T13:04:59.979+11:00"),
    ]

    result, _ = _run(monkeypatch, _FakeService(pages={None: {"items": events}}))

    assert result["meeting_count"] == 3
    assert result["total_minutes"] == 60
    minutes = {day["date"]: day["minutes"] for day in result["by_day"]}
    assert minutes["2026-12-07"] == 60


# -- Pages ---------------------------------------------------------------------


def test_every_page_is_read_and_follows_the_token(monkeypatch):
    first = _event("2026-12-07T10:00:00+11:00", "2026-12-07T11:00:00+11:00")
    second = _event("2026-12-07T10:30:00+11:00", "2026-12-07T11:30:00+11:00")
    service = _FakeService(
        pages={
            None: {"items": [first], "nextPageToken": "page-2"},
            "page-2": {"items": [second]},
        }
    )

    result, _ = _run(monkeypatch, service)

    assert len(service.calls) == 3
    assert service.calls[0] == {
        "calendarId": "primary",
        "maxResults": 1,
        "fields": "timeZone",
    }
    assert service.calls[1] == {
        "calendarId": "primary",
        "timeMin": "2026-12-07T00:00:00+11:00",
        "timeMax": "2026-12-14T00:00:00+11:00",
        "singleEvents": True,
        "maxResults": 2500,
        "fields": DATA_FIELDS,
        "pageToken": None,
    }
    assert service.calls[2] == {**service.calls[1], "pageToken": "page-2"}
    # The two events overlap across the page boundary, so both are meetings
    # and the shared half hour is counted once.
    assert result["meeting_count"] == 2
    assert result["total_minutes"] == 90


def test_an_empty_page_with_a_token_still_leads_to_the_next_page(monkeypatch):
    event = _event()
    service = _FakeService(
        pages={
            None: {"items": [], "nextPageToken": "page-2"},
            "page-2": {"items": [event]},
        }
    )

    result, _ = _run(monkeypatch, service)

    assert len(service.calls) == 3
    assert service.calls[2]["pageToken"] == "page-2"
    assert result["meeting_count"] == 1
    assert result["total_minutes"] == 60


def _forbidden_page_error() -> HttpError:
    """A 403 whose own text carries the request URI, as googleapiclient's does."""
    return HttpError(
        httplib2.Response({"status": 403, "reason": "Forbidden"}),
        b'{"error": {"code": 403, "message": "Rate Limit Exceeded"}}',
        uri=(
            "https://www.googleapis.com/calendar/v3/calendars/primary/events"
            "?timeMin=2026-12-07T00%3A00%3A00%2B11%3A00&pageToken=secret-token"
            "&fields=nextPageToken%2Citems(start%2Cend)"
        ),
    )


def test_a_google_error_keeps_the_request_uri_out(monkeypatch, caplog):
    service = _FakeService(
        pages={None: {"items": [], "nextPageToken": "page-2"}},
        error_page=("page-2", _forbidden_page_error()),
    )

    result, _ = _run(monkeypatch, service)

    assert result["status"] == "error"
    assert result["message"] == "Google Calendar returned HTTP 403: Rate Limit Exceeded"
    for leaked in ("googleapis.com", "pageToken", "secret-token", "timeMin"):
        assert leaked not in result["message"]
        assert leaked not in caplog.text


# -- The window's edges --------------------------------------------------------


@pytest.mark.parametrize(
    ("start", "end", "meeting_count", "total_minutes"),
    [
        ("2026-12-06T23:00:00+11:00", "2026-12-07T01:00:00+11:00", 1, 60),
        ("2026-12-13T23:00:00+11:00", "2026-12-14T01:00:00+11:00", 1, 60),
        ("2026-12-06T22:00:00+11:00", "2026-12-07T00:00:00+11:00", 0, 0),
        ("2026-12-07T00:00:00+11:00", "2026-12-14T00:00:00+11:00", 1, 10080),
    ],
    ids=["crosses-the-start", "crosses-the-end", "ends-at-the-start", "covers-all"],
)
def test_a_meeting_is_clipped_to_the_window(
    monkeypatch, start, end, meeting_count, total_minutes
):
    result, _ = _run(
        monkeypatch,
        _FakeService(pages={None: {"items": [_event(start, end)]}}),
        start_date="2026-12-07",
        end_date="2026-12-13",
    )

    assert result["meeting_count"] == meeting_count
    assert result["total_minutes"] == total_minutes


def test_a_meeting_across_a_local_midnight_is_split_between_the_days(monkeypatch):
    event = _event("2026-12-08T23:30:00+11:00", "2026-12-09T00:30:00+11:00")

    result, _ = _run(monkeypatch, _FakeService(pages={None: {"items": [event]}}))

    minutes = {day["date"]: day["minutes"] for day in result["by_day"]}
    assert minutes == {
        "2026-12-07": 0,
        "2026-12-08": 30,
        "2026-12-09": 30,
        "2026-12-10": 0,
        "2026-12-11": 0,
        "2026-12-12": 0,
        "2026-12-13": 0,
    }
    assert result["total_minutes"] == 60


# -- Daylight saving -----------------------------------------------------------


def test_a_new_york_week_keeps_its_real_hours_across_spring_forward(monkeypatch):
    event = _event("2026-03-08T01:30:00-05:00", "2026-03-08T03:30:00-04:00")
    service = _FakeService(
        time_zone="America/New_York", pages={None: {"items": [event]}}
    )

    result, _ = _run(
        monkeypatch,
        service,
        start_date="2026-03-02",
        end_date="2026-03-08",
    )

    assert service.data_calls[0]["timeMin"] == "2026-03-02T00:00:00-05:00"
    assert service.data_calls[0]["timeMax"] == "2026-03-09T00:00:00-04:00"
    assert result["total_minutes"] == 60
    minutes = {day["date"]: day["minutes"] for day in result["by_day"]}
    assert minutes["2026-03-08"] == 60


def test_a_new_york_meeting_past_the_end_of_the_week_is_clipped(monkeypatch):
    # That week's window ends at Monday 2026-03-09 00:00 -04:00, so a meeting
    # running to 02:00 keeps its first two hours and no more.
    event = _event("2026-03-08T22:00:00-04:00", "2026-03-09T02:00:00-04:00")

    result, _ = _run(
        monkeypatch,
        _FakeService(time_zone="America/New_York", pages={None: {"items": [event]}}),
        start_date="2026-03-02",
        end_date="2026-03-08",
    )

    assert result["total_minutes"] == 120
    minutes = {day["date"]: day["minutes"] for day in result["by_day"]}
    assert minutes["2026-03-08"] == 120


def test_a_sydney_meeting_input_to_a_repeated_hour_is_thirty_minutes(monkeypatch):
    # DST ends at 02:00 on 2026-04-05: 02:15 +10:00 comes after 02:45 +11:00.
    event = _event("2026-04-05T02:45:00+11:00", "2026-04-05T02:15:00+10:00")

    result, _ = _run(
        monkeypatch,
        _FakeService(time_zone=SYDNEY, pages={None: {"items": [event]}}),
        start_date="2026-04-05",
        end_date="2026-04-05",
    )

    assert result["total_minutes"] == 30
    assert result["by_day"] == [
        {"date": "2026-04-05", "weekday": "Sunday", "minutes": 30}
    ]


def test_a_sydney_meeting_across_the_end_of_daylight_saving_is_two_hours(
    monkeypatch,
):
    event = _event("2026-04-05T01:30:00+11:00", "2026-04-05T02:30:00+10:00")

    result, _ = _run(
        monkeypatch,
        _FakeService(time_zone=SYDNEY, pages={None: {"items": [event]}}),
        start_date="2026-04-05",
        end_date="2026-04-05",
    )

    assert result["total_minutes"] == 120
    assert result["by_day"] == [
        {"date": "2026-04-05", "weekday": "Sunday", "minutes": 120}
    ]


def test_a_day_whose_local_midnight_is_skipped_is_twenty_three_hours(monkeypatch):
    # DST starts at 00:00 on 2026-09-06 in Santiago, where that wall time
    # never happens; the day is 23 hours long. The meeting runs two hours past
    # the day's end, so a window that added 24 hours would keep one hour too
    # many.
    event = _event("2026-09-05T22:00:00-04:00", "2026-09-07T02:00:00-03:00")
    service = _FakeService(
        time_zone="America/Santiago", pages={None: {"items": [event]}}
    )

    result, _ = _run(
        monkeypatch,
        service,
        start_date="2026-09-06",
        end_date="2026-09-06",
    )

    assert result["status"] == "success"
    assert service.data_calls[0]["timeMin"] == "2026-09-06T00:00:00-04:00"
    assert service.data_calls[0]["timeMax"] == "2026-09-07T00:00:00-03:00"
    assert result["total_minutes"] == 1380
    assert result["by_day"] == [
        {"date": "2026-09-06", "weekday": "Sunday", "minutes": 1380}
    ]


def test_a_second_day_after_the_skipped_midnight_keeps_its_two_hours(monkeypatch):
    # The window opens at the first instant of 2026-09-06, which drops the
    # meeting's first two hours before it, and its 23-hour first day ends where
    # the second begins, so the last two hours belong to 2026-09-07.
    event = _event("2026-09-05T22:00:00-04:00", "2026-09-07T02:00:00-03:00")
    service = _FakeService(
        time_zone="America/Santiago", pages={None: {"items": [event]}}
    )

    result, _ = _run(
        monkeypatch,
        service,
        start_date="2026-09-06",
        end_date="2026-09-07",
    )

    assert result["status"] == "success"
    assert result["total_minutes"] == 1500
    assert result["by_day"] == [
        {"date": "2026-09-06", "weekday": "Sunday", "minutes": 1380},
        {"date": "2026-09-07", "weekday": "Monday", "minutes": 120},
    ]


# -- Reading an event's time ---------------------------------------------------


def test_an_offsetless_time_is_read_in_the_events_own_zone(monkeypatch):
    # 23:30 in Los Angeles on 12-13 is 18:30 on 12-14 in Sydney, outside the
    # counted week; read as Sydney wall time it would land inside it.
    event = _event(
        {"dateTime": "2026-12-13T23:30:00", "timeZone": "America/Los_Angeles"},
        {"dateTime": "2026-12-14T00:30:00", "timeZone": "America/Los_Angeles"},
    )

    result, _ = _run(monkeypatch, _FakeService(pages={None: {"items": [event]}}))

    assert result["meeting_count"] == 0
    assert result["total_minutes"] == 0
    # Counted, then clipped away: not excluded, so the zone is what moved it.
    assert result["excluded"] == _excluded()


def test_an_event_carrying_another_zones_offset_is_read_at_that_offset(monkeypatch):
    # 20:00 at -05:00 is noon the next day in Sydney, so the first event is in
    # the counted week and the second, a week later by that offset, falls on
    # the Monday after it. Read as Sydney wall times both would be inside.
    in_the_week = _event("2026-12-06T20:00:00-05:00", "2026-12-06T21:00:00-05:00")
    after_the_week = _event("2026-12-13T20:00:00-05:00", "2026-12-13T21:00:00-05:00")

    result, _ = _run(
        monkeypatch,
        _FakeService(pages={None: {"items": [in_the_week, after_the_week]}}),
    )

    assert result["meeting_count"] == 1
    assert result["total_minutes"] == 60
    assert result["by_day"][0] == {
        "date": "2026-12-07",
        "weekday": "Monday",
        "minutes": 60,
    }


def test_an_unreadable_time_is_an_error(monkeypatch):
    event = _event(
        {"dateTime": "not-a-time"},
        {"dateTime": "2026-12-07T11:00:00+11:00"},
    )

    result, _ = _run(monkeypatch, _FakeService(pages={None: {"items": [event]}}))

    assert result["status"] == "error"
    assert "start or end time" in result["message"]


# -- Arguments -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("start_date", "end_date"),
    [
        ("2026-12-07", None),
        (None, "2026-12-07"),
        ("2026/12/07", "2026-12-08"),
        ("2026-12-07T00:00:00Z", "2026-12-08"),
        ("2026-12-08", "2026-12-07"),
        ("2026-12-01", "2027-03-03"),
    ],
    ids=["only-start", "only-end", "slashes", "datetime", "reversed", "93-days"],
)
def test_a_bad_period_is_an_error_before_the_calendar_is_read(
    monkeypatch, start_date, end_date
):
    requested = []
    monkeypatch.setattr(calendar, "get_calendar_service", lambda: requested.append(1))

    result = json.loads(
        calendar.google_calendar_meeting_time(start_date=start_date, end_date=end_date)
    )

    assert result["status"] == "error"
    assert result["message"]
    assert requested == []


def test_two_empty_dates_are_an_error(monkeypatch):
    requested = []
    monkeypatch.setattr(calendar, "get_calendar_service", lambda: requested.append(1))

    result = json.loads(
        calendar.google_calendar_meeting_time(start_date="", end_date="")
    )

    assert result["status"] == "error"
    assert "or neither for last week" in result["message"]
    assert requested == []


def test_an_empty_start_date_is_a_format_error(monkeypatch):
    requested = []
    monkeypatch.setattr(calendar, "get_calendar_service", lambda: requested.append(1))

    result = json.loads(
        calendar.google_calendar_meeting_time(start_date="", end_date="2026-12-07")
    )

    assert result["status"] == "error"
    assert "start_date must be a YYYY-MM-DD date" in result["message"]
    assert requested == []


def test_a_long_bad_date_is_not_echoed(monkeypatch):
    requested = []
    monkeypatch.setattr(calendar, "get_calendar_service", lambda: requested.append(1))

    result = json.loads(
        calendar.google_calendar_meeting_time(
            start_date="a" * 17000, end_date="2026-12-07"
        )
    )

    assert result["status"] == "error"
    assert "a" * 17000 not in result["message"]
    assert len(result["message"]) < 300
    assert requested == []


def test_a_ninety_two_day_period_is_accepted(monkeypatch):
    result, _ = _run(
        monkeypatch,
        _FakeService(),
        start_date="2026-12-01",
        end_date="2027-03-02",
    )

    assert result["status"] == "success"
    assert result["period"]["start_date"] == "2026-12-01"
    assert result["period"]["end_date"] == "2027-03-02"
    assert len(result["by_day"]) == 92


def test_a_longer_period_is_an_error_that_forbids_shortening_it(monkeypatch):
    requested = []
    monkeypatch.setattr(calendar, "get_calendar_service", lambda: requested.append(1))

    result = json.loads(
        calendar.google_calendar_meeting_time(
            start_date="2026-12-01", end_date="2027-03-03"
        )
    )

    assert result["status"] == "error"
    assert (
        "tell the user it counts at most 92 days at a time; do not shorten the "
        "period or add up several calls" in result["message"]
    )
    assert requested == []


# -- Registration and description ----------------------------------------------


async def test_the_tool_is_registered_with_two_optional_dates():
    tools = await calendar.mcp.list_tools()
    tool = next(tool for tool in tools if tool.name == "google_calendar_meeting_time")

    assert set(tool.inputSchema["properties"]) == {"start_date", "end_date"}
    assert tool.inputSchema.get("required", []) == []


async def _call_meeting_time_over_mcp(arguments: dict[str, Any]) -> Any:
    from mcp.shared.memory import create_connected_server_and_client_session

    async with create_connected_server_and_client_session(
        calendar.mcp._mcp_server
    ) as session:
        return await session.call_tool("google_calendar_meeting_time", arguments)


async def test_the_tool_answers_a_call_without_arguments(monkeypatch):
    service = _FakeService()
    frozen = datetime.fromisoformat(FROZEN_NOW)
    monkeypatch.setattr(calendar, "get_calendar_service", lambda: service)
    monkeypatch.setattr(meeting_time, "_now", lambda: frozen)

    result = await _call_meeting_time_over_mcp({})

    payload = json.loads(result.content[0].text)
    assert payload["status"] == "success"
    assert payload["period"]["start_date"] == "2026-12-07"
    assert result.structuredContent == {"result": result.content[0].text}


async def test_the_tool_answers_explicit_dates_over_mcp(monkeypatch):
    service = _FakeService()
    monkeypatch.setattr(calendar, "get_calendar_service", lambda: service)

    result = await _call_meeting_time_over_mcp(
        {"start_date": "2026-12-01", "end_date": "2026-12-03"}
    )

    payload = json.loads(result.content[0].text)
    assert payload["status"] == "success"
    assert payload["period"] == {
        "start_date": "2026-12-01",
        "end_date": "2026-12-03",
        "time_zone": SYDNEY,
    }


async def test_a_null_string_beside_an_empty_date_is_an_error_over_mcp(monkeypatch):
    # The protocol layer turns the string "null" into no date before the tool
    # runs, so the empty string is the only date left and must be rejected.
    requested = []
    monkeypatch.setattr(calendar, "get_calendar_service", lambda: requested.append(1))

    result = await _call_meeting_time_over_mcp({"start_date": "null", "end_date": ""})

    payload = json.loads(result.content[0].text)
    assert payload["status"] == "error"
    assert "or neither for last week" in payload["message"]
    assert requested == []


def _description(tool_name: str) -> str:
    tool = calendar.mcp._tool_manager.get_tool(tool_name)
    return " ".join(tool.description.split())


def test_the_new_tool_description_points_at_its_uses():
    description = _description("google_calendar_meeting_time")

    assert "no dates" in description
    assert "basis" in description
    assert "google_calendar_search_events" in description
    assert (
        "do not add the total up from the events google_calendar_search_events "
        "returns" in description
    )
    assert (
        "When it returns an error about a date argument, fix that argument as "
        "the message says and call it again, unless the message says to tell "
        "the user" in description
    )
    assert "means the total could not be worked out" in description


def test_search_events_points_at_the_meeting_time_tool():
    description = _description("google_calendar_search_events")

    assert (
        "For total meeting time or the number of meetings over whole days, call "
        "google_calendar_meeting_time instead of adding up events from this tool."
        in description
    )


# -- Everything at once --------------------------------------------------------


def test_a_mixed_two_page_week_adds_up(monkeypatch):
    monday = _event("2026-12-07T09:00:00+11:00", "2026-12-07T10:00:00+11:00")
    wednesday = _event("2026-12-09T14:00:00+11:00", "2026-12-09T15:00:00+11:00")
    wednesday_overlap = _event("2026-12-09T14:30:00+11:00", "2026-12-09T15:30:00+11:00")
    wednesday_again = _event("2026-12-09T14:00:00+11:00", "2026-12-09T15:00:00+11:00")
    all_day = _event(start={"date": "2026-12-08"}, end={"date": "2026-12-09"})
    focus_time = _event("2026-12-08T10:00:00+11:00", "2026-12-08T11:00:00+11:00")
    focus_time["eventType"] = "focusTime"
    declined = _event(
        "2026-12-10T10:00:00+11:00",
        "2026-12-10T11:00:00+11:00",
        attendees=[
            _attendee("me@example.com", "declined", me=True),
            _OTHER_ATTENDEE,
        ],
    )
    alone = _event(
        "2026-12-10T12:00:00+11:00",
        "2026-12-10T13:00:00+11:00",
        attendees=[_ME_ACCEPTED],
    )
    across_midnight = _event("2026-12-11T23:30:00+11:00", "2026-12-12T00:30:00+11:00")
    out_of_office = _event(
        start={"date": "2026-12-11"},
        end={"date": "2026-12-12"},
        eventType="outOfOffice",
    )
    working_location = _event(
        start={"date": "2026-12-12"},
        end={"date": "2026-12-13"},
        eventType="workingLocation",
    )
    not_answered = _event(
        "2026-12-13T09:00:00+11:00",
        "2026-12-13T10:00:00+11:00",
        attendees=[
            _attendee("me@example.com", "needsAction", me=True),
            _OTHER_ATTENDEE,
        ],
        organizer=_organizer("boss@example.com"),
    )
    past_the_end = _event("2026-12-13T23:00:00+11:00", "2026-12-14T01:00:00+11:00")
    service = _FakeService(
        pages={
            None: {
                "items": [
                    across_midnight,
                    all_day,
                    wednesday,
                    focus_time,
                    monday,
                    declined,
                    alone,
                ],
                "nextPageToken": "page-2",
            },
            "page-2": {
                "items": [
                    not_answered,
                    wednesday_overlap,
                    working_location,
                    wednesday_again,
                    past_the_end,
                    out_of_office,
                ]
            },
        }
    )

    result, _ = _run(monkeypatch, service)

    # Monday 09:00, Wednesday 14:00-15:30 (two overlapping meetings plus a
    # repeated instance), Friday 23:30 to Saturday 00:30, and the last hour of
    # Sunday's 23:00 meeting.
    assert result["meeting_count"] == 6
    assert result["total_minutes"] == 270
    assert result["total"] == "4h 30m"
    assert {day["date"]: day["minutes"] for day in result["by_day"]} == {
        "2026-12-07": 60,
        "2026-12-08": 0,
        "2026-12-09": 90,
        "2026-12-10": 0,
        "2026-12-11": 30,
        "2026-12-12": 30,
        "2026-12-13": 60,
    }
    assert result["excluded"] == _excluded(
        all_day=1,
        focus_time=1,
        out_of_office=1,
        working_location=1,
        declined=1,
        no_other_attendees=1,
        not_responded=1,
    )
