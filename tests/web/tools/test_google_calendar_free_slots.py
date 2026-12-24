"""google_calendar_find_free_slots: evidence, time-zone order and DST.

Every provider call is mocked. The fake service answers calendars().get()
with the connected account's own id, events().list(fields="timeZone") with
the calendar's zone, and freebusy().query() with a response built from the
request, so a test that removes one piece of evidence shows up as unverified
instead of as a plausible-looking set of slots.
"""

from __future__ import annotations

import copy
import json
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from googleapiclient.errors import HttpError
from httplib2 import Response

from xagent.web.tools.mcp import calendar, calendar_free_slots

ACCOUNT = "me@example.test"
WINDOW_START = "2026-12-22T09:00"
WINDOW_END = "2026-12-22T11:00"
NEW_YORK = "America/New_York"


class _Request:
    def __init__(self, result: Any = None, error: Exception | None = None):
        self._result = result
        self._error = error

    def execute(self) -> Any:
        if self._error is not None:
            raise self._error
        return self._result


class _FakeService:
    """The three Calendar calls this tool makes, each call recorded.

    `response` overrides the free/busy answer; the default is built from the
    request with `busy` and full coverage, so one test can break exactly one
    piece of evidence. `errors` maps "calendar", "time_zone" or "freebusy" to
    the exception that call raises.
    """

    def __init__(
        self,
        *,
        calendar_id: Any = ACCOUNT,
        calendar_response: Any = None,
        time_zone: Any = "UTC",
        busy: list[dict[str, Any]] | None = None,
        response: Any = None,
        errors: dict[str, Exception] | None = None,
    ):
        self.calendar_id = calendar_id
        self.calendar_response = calendar_response
        self.time_zone = time_zone
        self.busy = [] if busy is None else busy
        self.response = response
        self.errors = errors or {}
        self.calendar_calls: list[dict[str, Any]] = []
        self.events_calls: list[dict[str, Any]] = []
        self.freebusy_bodies: list[dict[str, Any]] = []

    def calendars(self) -> "_FakeService":
        return self

    def get(self, **kwargs: Any) -> _Request:
        self.calendar_calls.append(kwargs)
        if "calendar" in self.errors:
            raise self.errors["calendar"]
        if self.calendar_response is not None:
            return _Request(copy.deepcopy(self.calendar_response))
        return _Request({"id": self.calendar_id})

    def events(self) -> "_FakeService":
        return self

    def list(self, **kwargs: Any) -> _Request:
        self.events_calls.append(kwargs)
        if "time_zone" in self.errors:
            raise self.errors["time_zone"]
        return _Request({"timeZone": copy.deepcopy(self.time_zone)})

    def freebusy(self) -> "_FakeService":
        return self

    def query(self, **kwargs: Any) -> _Request:
        body = kwargs["body"]
        self.freebusy_bodies.append(body)
        if "freebusy" in self.errors:
            raise self.errors["freebusy"]
        if self.response is not None:
            answer = self.response(body) if callable(self.response) else self.response
            return _Request(copy.deepcopy(answer))
        return _Request(
            {
                "kind": "calendar#freeBusy",
                "timeMin": body["timeMin"],
                "timeMax": body["timeMax"],
                "calendars": {self.calendar_id: {"busy": copy.deepcopy(self.busy)}},
            }
        )


def _run(
    monkeypatch: pytest.MonkeyPatch, service: _FakeService, **arguments: Any
) -> dict[str, Any]:
    monkeypatch.setattr(calendar, "get_calendar_service", lambda: service)
    return calendar.google_calendar_find_free_slots(**arguments)


def _arguments(**overrides: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "window_start": WINDOW_START,
        "window_end": WINDOW_END,
        "timezone": "UTC",
    }
    arguments.update(overrides)
    return arguments


def _meta_ctx(time_zone: Any) -> Any:
    return SimpleNamespace(
        request_context=SimpleNamespace(meta={"toby_requester_timezone": time_zone})
    )


def _meta_object_ctx(time_zone: Any) -> Any:
    return SimpleNamespace(
        request_context=SimpleNamespace(
            meta=SimpleNamespace(toby_requester_timezone=time_zone)
        )
    )


def _covered(body: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    response: dict[str, Any] = {
        "kind": "calendar#freeBusy",
        "timeMin": body["timeMin"],
        "timeMax": body["timeMax"],
        "calendars": {ACCOUNT: {"busy": []}},
    }
    response.update(overrides)
    return response


def test_a_meeting_splits_the_window_into_the_earliest_slots(monkeypatch):
    service = _FakeService(
        busy=[{"start": "2026-12-22T09:30:00Z", "end": "2026-12-22T10:00:00Z"}]
    )

    result = _run(monkeypatch, service, **_arguments())

    assert result == {
        "status": "success",
        "timezone": "UTC",
        "window_start": "2026-12-22T09:00:00+00:00",
        "window_end": "2026-12-22T11:00:00+00:00",
        "duration_minutes": 30,
        "slot_count": 3,
        "slots": [
            {
                "start": "2026-12-22T09:00:00+00:00",
                "end": "2026-12-22T09:30:00+00:00",
            },
            {
                "start": "2026-12-22T10:00:00+00:00",
                "end": "2026-12-22T10:30:00+00:00",
            },
            {
                "start": "2026-12-22T10:30:00+00:00",
                "end": "2026-12-22T11:00:00+00:00",
            },
        ],
    }
    (body,) = service.freebusy_bodies
    assert body == {
        "timeMin": "2026-12-22T09:00:00+00:00",
        "timeMax": "2026-12-22T11:00:00+00:00",
        "items": [{"id": ACCOUNT}],
    }
    assert service.calendar_calls == [{"calendarId": "primary"}]
    assert service.events_calls == []


def test_free_busy_is_queried_with_the_actual_primary_id(monkeypatch):
    service = _FakeService(calendar_id="owner@example.test")

    result = _run(monkeypatch, service, **_arguments())

    assert result["status"] == "success"
    assert service.freebusy_bodies[0]["items"] == [{"id": "owner@example.test"}]


def test_a_fully_booked_window_is_success_with_no_slots(monkeypatch):
    service = _FakeService(
        busy=[{"start": "2026-12-22T08:00:00Z", "end": "2026-12-22T12:00:00Z"}]
    )

    result = _run(monkeypatch, service, **_arguments())

    assert result["status"] == "success"
    assert result["slots"] == []
    assert result["slot_count"] == 3


def test_fewer_slots_than_requested_is_still_success(monkeypatch):
    service = _FakeService(
        busy=[{"start": "2026-12-22T09:00:00Z", "end": "2026-12-22T10:30:00Z"}]
    )

    result = _run(monkeypatch, service, **_arguments())

    assert result["status"] == "success"
    assert result["slot_count"] == 3
    assert result["slots"] == [
        {"start": "2026-12-22T10:30:00+00:00", "end": "2026-12-22T11:00:00+00:00"}
    ]


def test_adjacent_meetings_leave_no_phantom_slot(monkeypatch):
    service = _FakeService(
        busy=[
            {"start": "2026-12-22T09:30:00Z", "end": "2026-12-22T10:00:00Z"},
            {"start": "2026-12-22T10:00:00Z", "end": "2026-12-22T10:30:00Z"},
        ]
    )

    result = _run(monkeypatch, service, **_arguments())

    assert result["slots"] == [
        {"start": "2026-12-22T09:00:00+00:00", "end": "2026-12-22T09:30:00+00:00"},
        {"start": "2026-12-22T10:30:00+00:00", "end": "2026-12-22T11:00:00+00:00"},
    ]


def test_overlapping_busy_ranges_are_merged(monkeypatch):
    service = _FakeService(
        busy=[
            {"start": "2026-12-22T09:40:00Z", "end": "2026-12-22T10:20:00Z"},
            {"start": "2026-12-22T10:00:00Z", "end": "2026-12-22T10:10:00Z"},
        ]
    )

    result = _run(monkeypatch, service, **_arguments())

    assert result["slots"] == [
        {"start": "2026-12-22T09:00:00+00:00", "end": "2026-12-22T09:30:00+00:00"},
        {"start": "2026-12-22T10:20:00+00:00", "end": "2026-12-22T10:50:00+00:00"},
    ]


def test_busy_ranges_touching_the_window_edges_take_no_slot(monkeypatch):
    service = _FakeService(
        busy=[
            {"start": "2026-12-22T07:00:00Z", "end": "2026-12-22T09:00:00Z"},
            {"start": "2026-12-22T11:00:00Z", "end": "2026-12-22T12:00:00Z"},
        ]
    )

    result = _run(monkeypatch, service, **_arguments())

    assert result["slots"] == [
        {"start": "2026-12-22T09:00:00+00:00", "end": "2026-12-22T09:30:00+00:00"},
        {"start": "2026-12-22T09:30:00+00:00", "end": "2026-12-22T10:00:00+00:00"},
        {"start": "2026-12-22T10:00:00+00:00", "end": "2026-12-22T10:30:00+00:00"},
    ]


def test_the_explicit_time_zone_beats_the_requester_and_calendar_zones(
    monkeypatch,
):
    service = _FakeService(time_zone="UTC")

    result = _run(
        monkeypatch,
        service,
        **_arguments(timezone="Asia/Shanghai", ctx=_meta_ctx(NEW_YORK)),
    )

    assert result["status"] == "success"
    assert result["timezone"] == "Asia/Shanghai"
    assert result["window_start"] == "2026-12-22T09:00:00+08:00"
    assert service.freebusy_bodies[0]["timeMin"] == "2026-12-22T01:00:00+00:00"
    assert service.events_calls == []


def test_the_trusted_requester_time_zone_beats_the_calendar(monkeypatch):
    service = _FakeService(time_zone="UTC")

    result = _run(
        monkeypatch,
        service,
        **_arguments(timezone=None, ctx=_meta_ctx(NEW_YORK)),
    )

    assert result["status"] == "success"
    assert result["timezone"] == NEW_YORK
    assert result["window_start"] == "2026-12-22T09:00:00-05:00"
    assert service.freebusy_bodies[0]["timeMin"] == "2026-12-22T14:00:00+00:00"
    assert service.events_calls == []


def test_the_requester_time_zone_is_read_from_meta_attributes(monkeypatch):
    service = _FakeService()

    result = _run(
        monkeypatch,
        service,
        **_arguments(timezone=None, ctx=_meta_object_ctx(NEW_YORK)),
    )

    assert result["timezone"] == NEW_YORK
    assert service.freebusy_bodies[0]["timeMin"] == "2026-12-22T14:00:00+00:00"


def test_the_calendar_time_zone_is_the_last_fallback(monkeypatch):
    service = _FakeService(time_zone="Europe/Berlin")

    result = _run(monkeypatch, service, **_arguments(timezone=None))

    assert result["status"] == "success"
    assert result["timezone"] == "Europe/Berlin"
    assert service.freebusy_bodies[0]["timeMin"] == "2026-12-22T08:00:00+00:00"
    assert service.events_calls == [
        {"calendarId": "primary", "maxResults": 1, "fields": "timeZone"}
    ]


def test_a_context_without_request_metadata_falls_back_to_the_calendar(
    monkeypatch,
):
    service = _FakeService(time_zone="UTC")

    result = _run(
        monkeypatch, service, **_arguments(timezone=None, ctx=SimpleNamespace())
    )

    assert result["status"] == "success"
    assert result["timezone"] == "UTC"


def test_an_unrecognized_requester_time_zone_falls_back_to_the_calendar(
    monkeypatch,
):
    service = _FakeService(time_zone="UTC")

    result = _run(
        monkeypatch,
        service,
        **_arguments(timezone=None, ctx=_meta_ctx("Not/AZone")),
    )

    assert result["status"] == "success"
    assert result["timezone"] == "UTC"


def test_no_time_zone_anywhere_is_unverified(monkeypatch):
    service = _FakeService(time_zone=None)

    result = _run(monkeypatch, service, **_arguments(timezone=None))

    assert result["status"] == "unverified"
    assert result["slots"] == []
    assert "time zone" in result["message"]
    assert service.freebusy_bodies == []


def test_an_unusable_calendar_time_zone_is_unverified(monkeypatch):
    service = _FakeService(time_zone="Not/AZone")

    result = _run(monkeypatch, service, **_arguments(timezone=None))

    assert result["status"] == "unverified"
    assert result["slots"] == []
    assert service.freebusy_bodies == []


def test_an_unrecognized_explicit_time_zone_is_invalid(monkeypatch):
    service = _FakeService()

    result = _run(monkeypatch, service, **_arguments(timezone="Mars/Olympus"))

    assert result["status"] == "invalid"
    assert "Mars/Olympus" in result["message"]
    assert result["slots"] == []
    assert service.calendar_calls == []
    assert service.freebusy_bodies == []


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"duration_minutes": 0}, id="zero-duration"),
        pytest.param({"duration_minutes": -30}, id="negative-duration"),
        pytest.param({"duration_minutes": 30.5}, id="fractional-duration"),
        pytest.param({"duration_minutes": True}, id="boolean-duration"),
        pytest.param({"slot_count": 0}, id="zero-slots"),
        pytest.param({"slot_count": True}, id="boolean-slots"),
        pytest.param({"slot_count": 21}, id="too-many-slots"),
        pytest.param({"slot_count": 2.5}, id="fractional-slots"),
    ],
)
def test_a_bad_limit_is_invalid(monkeypatch, overrides):
    service = _FakeService()

    result = _run(monkeypatch, service, **_arguments(**overrides))

    assert result["status"] == "invalid"
    assert result["slots"] == []
    assert service.freebusy_bodies == []


def test_the_allowed_limits_bound_the_number_of_slots(monkeypatch):
    service = _FakeService()

    one = _run(
        monkeypatch,
        service,
        **_arguments(window_end="2026-12-22T13:00", duration_minutes=120, slot_count=1),
    )
    many = _run(
        monkeypatch,
        service,
        **_arguments(duration_minutes=1, slot_count=20),
    )

    assert one["slots"] == [
        {"start": "2026-12-22T09:00:00+00:00", "end": "2026-12-22T11:00:00+00:00"}
    ]
    assert len(many["slots"]) == 20


@pytest.mark.parametrize(
    ("start", "end", "minutes"),
    [
        (WINDOW_START, WINDOW_END, 121),
        (WINDOW_START, WINDOW_END, 5_000_000_000_000),
        ("0001-01-01T00:00", "0001-01-01T00:01", 30),
    ],
    ids=["short-window", "timedelta-overflow", "date-underflow"],
)
def test_a_duration_longer_than_the_window_fits_no_slot(
    monkeypatch, start, end, minutes
):
    service = _FakeService()

    result = _run(
        monkeypatch,
        service,
        **_arguments(window_start=start, window_end=end, duration_minutes=minutes),
    )

    assert result["status"] == "success"
    assert result["slots"] == []


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"window_end": "2026-12-22T09:00"}, id="same-instant"),
        pytest.param({"window_end": "2026-12-22T08:00"}, id="reversed"),
        pytest.param({"window_start": "2026-12-22"}, id="date-only"),
        pytest.param(
            {"window_start": "2026", "window_end": "2027"},
            id="abbreviated-date",
        ),
        pytest.param({"window_start": "2026-12-22T09"}, id="hour-without-minutes"),
        pytest.param(
            {"window_start": "2026-12-22T09:00:00.0000009"},
            id="high-precision",
        ),
        pytest.param({"window_start": ""}, id="empty"),
        pytest.param({"window_start": "tomorrow at 9"}, id="not-iso"),
        pytest.param({"window_start": "2026-02-30T09:00"}, id="invalid-calendar-date"),
        pytest.param({"window_start": "2026-12-22T09:00+00:60"}, id="invalid-offset"),
    ],
)
def test_a_bad_window_is_invalid(monkeypatch, overrides):
    service = _FakeService()

    result = _run(monkeypatch, service, **_arguments(**overrides))

    assert result["status"] == "invalid"
    assert result["slots"] == []
    assert service.freebusy_bodies == []


def test_an_offset_that_does_not_match_the_time_zone_is_invalid(monkeypatch):
    service = _FakeService()

    result = _run(
        monkeypatch,
        service,
        **_arguments(
            timezone=NEW_YORK,
            window_start="2026-12-22T09:00+09:00",
            window_end="2026-12-22T11:00+09:00",
        ),
    )

    assert result["status"] == "invalid"
    assert "does not match" in result["message"]
    assert service.freebusy_bodies == []


def test_a_spring_forward_gap_is_invalid(monkeypatch):
    service = _FakeService()

    result = _run(
        monkeypatch,
        service,
        window_start="2026-03-08T02:30",
        window_end="2026-03-08T04:30",
        timezone=NEW_YORK,
    )

    assert result["status"] == "invalid"
    assert "does not exist" in result["message"]
    assert service.freebusy_bodies == []


def test_a_spring_forward_window_uses_the_real_minutes(monkeypatch):
    service = _FakeService()

    result = _run(
        monkeypatch,
        service,
        window_start="2026-03-08T01:30",
        window_end="2026-03-08T03:30",
        timezone=NEW_YORK,
        duration_minutes=60,
        slot_count=1,
    )

    assert result["status"] == "success"
    assert result["window_start"] == "2026-03-08T01:30:00-05:00"
    assert result["window_end"] == "2026-03-08T03:30:00-04:00"
    assert result["slots"] == [
        {"start": "2026-03-08T01:30:00-05:00", "end": "2026-03-08T03:30:00-04:00"}
    ]


def test_a_spring_forward_window_one_minute_short_fits_nothing(monkeypatch):
    service = _FakeService()

    result = _run(
        monkeypatch,
        service,
        window_start="2026-03-08T01:30",
        window_end="2026-03-08T03:30",
        timezone=NEW_YORK,
        duration_minutes=61,
        slot_count=1,
    )

    assert result["status"] == "success"
    assert result["slots"] == []


def test_a_fall_back_repeated_local_time_is_invalid(monkeypatch):
    service = _FakeService()

    result = _run(
        monkeypatch,
        service,
        window_start="2026-11-01T01:30",
        window_end="2026-11-01T03:30",
        timezone=NEW_YORK,
    )

    assert result["status"] == "invalid"
    assert "occurs twice" in result["message"]
    assert service.freebusy_bodies == []


def test_a_fall_back_window_with_offsets_uses_the_real_minutes(monkeypatch):
    service = _FakeService()

    result = _run(
        monkeypatch,
        service,
        window_start="2026-11-01T01:45-04:00",
        window_end="2026-11-01T01:15-05:00",
        timezone=NEW_YORK,
        duration_minutes=30,
        slot_count=1,
    )

    assert result["status"] == "success"
    assert result["window_start"] == "2026-11-01T01:45:00-04:00"
    assert result["window_end"] == "2026-11-01T01:15:00-05:00"
    assert result["slots"] == [
        {"start": "2026-11-01T01:45:00-04:00", "end": "2026-11-01T01:15:00-05:00"}
    ]


def test_a_window_across_midnight_returns_the_next_day_slot(monkeypatch):
    service = _FakeService()

    result = _run(
        monkeypatch,
        service,
        window_start="2026-12-22T23:45",
        window_end="2026-12-23T00:15",
        timezone=NEW_YORK,
        duration_minutes=30,
        slot_count=1,
    )

    assert result["slots"] == [
        {"start": "2026-12-22T23:45:00-05:00", "end": "2026-12-23T00:15:00-05:00"}
    ]


@pytest.mark.parametrize(
    "response",
    [
        pytest.param({}, id="empty-object"),
        pytest.param([], id="not-an-object"),
        pytest.param(
            lambda body: {"calendars": _covered(body)["calendars"]},
            id="no-coverage",
        ),
        pytest.param(
            lambda body: _covered(body, timeMin="2026-12-22T09:00:01Z"),
            id="starts-late",
        ),
        pytest.param(
            lambda body: _covered(body, timeMax="2026-12-22T10:59:59Z"),
            id="ends-early",
        ),
        pytest.param(lambda body: _covered(body, calendars={}), id="no-calendars"),
        pytest.param(
            lambda body: _covered(body, calendars={"primary": {"busy": []}}),
            id="primary-alias-only",
        ),
        pytest.param(
            lambda body: _covered(body, calendars={"other@example.test": {"busy": []}}),
            id="other-calendar-only",
        ),
        pytest.param(
            lambda body: _covered(body, calendars={ACCOUNT: {}}),
            id="no-busy-field",
        ),
        pytest.param(
            lambda body: _covered(body, calendars={ACCOUNT: {"busy": None}}),
            id="null-busy",
        ),
        pytest.param(
            lambda body: _covered(body, calendars={ACCOUNT: {"busy": "none"}}),
            id="busy-not-a-list",
        ),
        pytest.param(
            lambda body: _covered(
                body,
                calendars={ACCOUNT: {"busy": [], "errors": [{"reason": "notFound"}]}},
            ),
            id="per-calendar-error",
        ),
        pytest.param(
            lambda body: _covered(
                body, calendars={ACCOUNT: {"busy": [], "errors": {}}}
            ),
            id="empty-errors-object",
        ),
        pytest.param(
            lambda body: _covered(
                body, calendars={ACCOUNT: {"busy": [], "errors": None}}
            ),
            id="null-errors",
        ),
        pytest.param(
            lambda body: _covered(
                body,
                calendars={
                    ACCOUNT: {
                        "busy": [
                            {
                                "start": "2026-12-22T09:30:00Z",
                                "end": "2026-12-22T10:00:00+00:3",
                            }
                        ]
                    }
                },
            ),
            id="partial-busy-offset",
        ),
        pytest.param(
            lambda body: _covered(
                body,
                calendars={
                    ACCOUNT: {
                        "busy": [
                            {
                                "start": "2026-12-22T09:30:00Z",
                                "end": "2026-12-22T10:00:00.0000009Z",
                            }
                        ]
                    }
                },
            ),
            id="busy-high-precision",
        ),
        pytest.param(
            lambda body: _covered(
                body,
                calendars={
                    ACCOUNT: {
                        "busy": [
                            {
                                "start": "2026-12-22T10:00:00Z",
                                "end": "2026-12-22T09:30:00Z",
                            }
                        ]
                    }
                },
            ),
            id="reversed-busy",
        ),
        pytest.param(
            lambda body: _covered(
                body,
                calendars={
                    ACCOUNT: {
                        "busy": [
                            {
                                "start": "2026-12-22T09:30:00Z",
                                "end": "2026-12-22T09:30:00Z",
                            }
                        ]
                    }
                },
            ),
            id="empty-busy-range",
        ),
        pytest.param(
            lambda body: _covered(
                body,
                calendars={
                    ACCOUNT: {
                        "busy": [
                            {
                                "start": "2026-12-22T09:30:00",
                                "end": "2026-12-22T10:00:00",
                            }
                        ]
                    }
                },
            ),
            id="naive-busy",
        ),
        pytest.param(
            lambda body: _covered(
                body,
                calendars={ACCOUNT: {"busy": [{"start": "soon", "end": "later"}]}},
            ),
            id="unreadable-busy",
        ),
        pytest.param(
            lambda body: _covered(body, calendars={ACCOUNT: {"busy": ["09:30-10:00"]}}),
            id="busy-not-an-object",
        ),
        pytest.param(
            lambda body: _covered(body, calendars=[]), id="calendars-not-an-object"
        ),
        pytest.param(
            lambda body: _covered(body, calendars={ACCOUNT: []}),
            id="entry-not-an-object",
        ),
    ],
)
def test_incomplete_free_busy_evidence_is_unverified(monkeypatch, response):
    service = _FakeService(response=response)

    result = _run(monkeypatch, service, **_arguments())

    assert result["status"] == "unverified"
    assert result["slots"] == []
    assert result["message"]
    assert ACCOUNT not in result["message"]
    assert "notFound" not in result["message"]


def test_an_empty_error_list_is_not_a_problem(monkeypatch):
    service = _FakeService(
        response=lambda body: _covered(
            body, calendars={ACCOUNT: {"busy": [], "errors": []}}
        )
    )

    result = _run(monkeypatch, service, **_arguments())

    assert result["status"] == "success"
    assert len(result["slots"]) == 3


def test_only_the_primary_calendar_entry_is_read(monkeypatch):
    service = _FakeService(
        response=lambda body: _covered(
            body,
            calendars={
                "primary": {
                    "busy": [{"start": body["timeMin"], "end": body["timeMax"]}]
                },
                ACCOUNT: {
                    "busy": [
                        {
                            "start": "2026-12-22T09:30:00Z",
                            "end": "2026-12-22T10:00:00Z",
                        }
                    ]
                },
            },
        )
    )

    result = _run(monkeypatch, service, **_arguments())

    assert result["status"] == "success"
    assert result["slots"] == [
        {"start": "2026-12-22T09:00:00+00:00", "end": "2026-12-22T09:30:00+00:00"},
        {"start": "2026-12-22T10:00:00+00:00", "end": "2026-12-22T10:30:00+00:00"},
        {"start": "2026-12-22T10:30:00+00:00", "end": "2026-12-22T11:00:00+00:00"},
    ]


@pytest.mark.parametrize(
    ("operation", "permission"),
    [
        ("calendar", "read primary calendar details"),
        ("time_zone", "read calendar events"),
        ("freebusy", "read calendar availability"),
    ],
)
@pytest.mark.parametrize(
    ("status", "field", "reason", "reconnect"),
    [
        (403, "errors", "insufficientPermissions", True),
        (403, "details", "ACCESS_TOKEN_SCOPE_INSUFFICIENT", True),
        (403, "errors", "forbidden", False),
        (401, "errors", "insufficientPermissions", False),
    ],
    ids=["legacy-scope", "scope-error-info", "ordinary-forbidden", "not-403"],
)
def test_only_confirmed_scope_403_asks_to_reconnect(
    monkeypatch, caplog, operation, permission, status, field, reason, reconnect
):
    private = "synthetic-provider-diagnostic"
    error = HttpError(
        Response({"status": str(status)}),
        json.dumps(
            {"error": {"message": private, field: [{"reason": reason}]}}
        ).encode(),
    )
    service = _FakeService(errors={operation: error})

    result = _run(monkeypatch, service, **_arguments(timezone=""))

    assert result["status"] == "unverified"
    assert result["slots"] == []
    assert result.get("reason") == ("insufficient_scope" if reconnect else None)
    assert ("Reconnect the Google Calendar connector" in result["message"]) == reconnect
    if reconnect:
        assert permission in result["message"]
    assert private not in str(result)
    assert private not in caplog.text


def test_a_free_busy_failure_is_unverified(monkeypatch):
    service = _FakeService(errors={"freebusy": RuntimeError("backend said no")})

    result = _run(monkeypatch, service, **_arguments())

    assert result["status"] == "unverified"
    assert result["slots"] == []
    assert "backend said no" not in result["message"]


def test_an_unreadable_primary_id_is_unverified(monkeypatch):
    service = _FakeService(errors={"calendar": RuntimeError("boom")})

    result = _run(monkeypatch, service, **_arguments())

    assert result["status"] == "unverified"
    assert result["slots"] == []
    assert service.freebusy_bodies == []


def test_an_unreadable_calendar_time_zone_is_unverified(monkeypatch):
    service = _FakeService(errors={"time_zone": RuntimeError("boom")})

    result = _run(monkeypatch, service, **_arguments(timezone=None))

    assert result["status"] == "unverified"
    assert result["slots"] == []
    assert service.freebusy_bodies == []


def test_a_credential_failure_is_unverified(monkeypatch):
    def no_service() -> Any:
        raise ValueError("GOOGLE_ACCESS_TOKEN environment variable is missing")

    monkeypatch.setattr(calendar, "get_calendar_service", no_service)

    result = calendar.google_calendar_find_free_slots(**_arguments())

    assert result["status"] == "unverified"
    assert result["slots"] == []
    assert "GOOGLE_ACCESS_TOKEN" not in result["message"]


@pytest.mark.parametrize(
    "calendar_response",
    [
        pytest.param({"id": ""}, id="empty-id"),
        pytest.param({"id": "   "}, id="blank-id"),
        pytest.param({"id": "primary"}, id="alias-id"),
        pytest.param({}, id="missing-id"),
        pytest.param({"id": None}, id="null-id"),
        pytest.param({"id": 42}, id="non-string-id"),
        pytest.param([], id="not-an-object"),
    ],
)
def test_an_unusable_primary_calendar_id_is_unverified(monkeypatch, calendar_response):
    service = _FakeService(calendar_response=calendar_response)

    result = _run(monkeypatch, service, **_arguments())

    assert result["status"] == "unverified"
    assert result["slots"] == []
    assert service.freebusy_bodies == []


def _at(hour: int, minute: int = 0, day: int = 22) -> datetime:
    return datetime(2026, 12, day, hour, minute, tzinfo=UTC)


def test_merge_busy_clips_to_the_window_and_joins_ranges():
    merged = calendar_free_slots.merge_busy(
        [
            (_at(9, 30), _at(10)),
            (_at(9, 45), _at(10, 15)),
            (_at(11), _at(12)),
        ],
        _at(9),
        _at(11, 30),
    )

    assert merged == [(_at(9, 30), _at(10, 15)), (_at(11), _at(11, 30))]


def test_free_slots_allows_shared_endpoints_and_stops_at_the_limit():
    assert calendar_free_slots.free_slots(_at(9), _at(10), [], 60, 1) == [
        (_at(9), _at(10))
    ]
    assert calendar_free_slots.free_slots(_at(9), _at(11), [], 30, 2) == [
        (_at(9), _at(9, 30)),
        (_at(9, 30), _at(10)),
    ]


def test_free_slots_starts_after_a_busy_range_inside_the_window():
    slots = calendar_free_slots.free_slots(
        _at(9), _at(10), [(_at(9), _at(9, 15))], 30, 5
    )

    assert slots == [(_at(9, 15), _at(9, 45))]


def test_parse_instant_requires_an_offset():
    assert calendar_free_slots.parse_instant("2026-12-22T09:00:00Z") == _at(9)
    assert calendar_free_slots.parse_instant("2026-12-22T09:00:00") is None
    assert calendar_free_slots.parse_instant(None) is None


def test_parse_instant_is_strict_about_precision_and_offsets():
    assert (
        calendar_free_slots.parse_instant("2026-12-22T09:00:00.123456+09:00")
        is not None
    )
    assert calendar_free_slots.parse_instant("2026-12-22T09:00:00+00:3") is None
    assert calendar_free_slots.parse_instant("2026-12-22T09:00:00.0000009Z") is None


async def test_the_mcp_boundary_rejects_coerced_limits_and_a_string_null_timezone(
    monkeypatch,
):
    from mcp.shared.memory import create_connected_server_and_client_session

    service = _FakeService()
    monkeypatch.setattr(calendar, "get_calendar_service", lambda: service)

    async with create_connected_server_and_client_session(
        calendar.mcp._mcp_server
    ) as session:
        for overrides in (
            {"duration_minutes": True},
            {"slot_count": True},
            {"timezone": "null"},
        ):
            result = await session.call_tool(
                "google_calendar_find_free_slots",
                {**_arguments(), **overrides},
            )
            payload = result.structuredContent or {}
            assert result.isError or (
                payload.get("status") == "invalid" and not payload.get("slots")
            ), overrides
            assert service.freebusy_bodies == []


def test_free_slot_duration_bounds_use_instants_for_local_dst_inputs():
    new_york = ZoneInfo("America/New_York")
    spring_start = datetime(2026, 3, 8, 1, 30, tzinfo=new_york)
    spring_end = datetime(2026, 3, 8, 3, 30, tzinfo=new_york)
    assert calendar_free_slots.free_slots(spring_start, spring_end, [], 90, 3) == []

    fall_start = datetime(2026, 11, 1, 1, 45, tzinfo=new_york)
    fall_end = datetime(2026, 11, 1, 1, 15, tzinfo=new_york, fold=1)
    assert calendar_free_slots.free_slots(fall_start, fall_end, [], 30, 3) == [
        (
            datetime(2026, 11, 1, 5, 45, tzinfo=UTC),
            datetime(2026, 11, 1, 6, 15, tzinfo=UTC),
        )
    ]
