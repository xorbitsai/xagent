import json
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock

import pytest
import requests

from xagent.config import get_tool_max_output_length
from xagent.web.tools.mcp import google_analytics


class MockResponse:
    def __init__(self, json_data=None, text="", status_code=200):
        self._json_data = json_data if json_data is not None else {}
        self.text = text or (json.dumps(self._json_data) if json_data else "")
        self.status_code = status_code
        self.content = self.text.encode()

    def json(self):
        return self._json_data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Client Error", response=self)


# A non-empty report, for tests about notes that must not be confused with
# the empty-result note.
_ONE_ROW_REPORT = {
    "metricHeaders": [{"name": "sessions", "type": "TYPE_INTEGER"}],
    "rows": [{"metricValues": [{"value": "5"}]}],
    "totals": [{"metricValues": [{"value": "5"}]}],
    "rowCount": 1,
}

_EARLY_PROPERTY = {"createTime": "2020-01-01T00:00:00Z", "timeZone": "UTC"}


@pytest.fixture(autouse=True)
def _credentials(monkeypatch):
    monkeypatch.setenv("GOOGLE_ACCESS_TOKEN", "access-token")


@pytest.fixture(autouse=True)
def _clear_property_cache():
    google_analytics._property_cache.clear()
    yield
    google_analytics._property_cache.clear()


def test_headers_require_access_token(monkeypatch):
    monkeypatch.delenv("GOOGLE_ACCESS_TOKEN")

    with pytest.raises(ValueError, match="GOOGLE_ACCESS_TOKEN"):
        google_analytics._headers()


def test_headers_include_bearer_token():
    headers = google_analytics._headers()

    assert headers["Authorization"] == "Bearer access-token"


def test_normalize_property_id_accepts_bare_numeric():
    assert google_analytics._normalize_property_id("123456") == "123456"


def test_normalize_property_id_strips_resource_prefix():
    assert google_analytics._normalize_property_id("properties/123456") == "123456"


def test_normalize_property_id_rejects_non_numeric():
    with pytest.raises(ValueError, match="property_id"):
        google_analytics._normalize_property_id("123/../456")


def test_normalize_property_id_rejects_empty_after_prefix():
    with pytest.raises(ValueError, match="property_id"):
        google_analytics._normalize_property_id("properties/")


def test_request_wraps_http_error_with_google_error_message(monkeypatch):
    monkeypatch.setattr(
        google_analytics.requests,
        "request",
        Mock(
            return_value=MockResponse(
                status_code=400,
                json_data={
                    "error": {
                        "code": 400,
                        "message": "Field sessions is not a valid metric.",
                        "status": "INVALID_ARGUMENT",
                    }
                },
            )
        ),
    )

    with pytest.raises(RuntimeError, match="not a valid metric"):
        google_analytics._request(
            "POST", f"{google_analytics.DATA_API_BASE_URL}/properties/1:runReport"
        )


def test_request_falls_back_to_raw_text_for_unstructured_error_body(monkeypatch):
    monkeypatch.setattr(
        google_analytics.requests,
        "request",
        Mock(return_value=MockResponse(status_code=500, text="upstream 500")),
    )

    with pytest.raises(RuntimeError, match="upstream 500"):
        google_analytics._request(
            "GET", f"{google_analytics.ADMIN_API_BASE_URL}/accountSummaries"
        )


def test_list_properties_flattens_account_summaries(monkeypatch):
    monkeypatch.setattr(
        google_analytics.requests,
        "request",
        Mock(
            return_value=MockResponse(
                json_data={
                    "accountSummaries": [
                        {
                            "displayName": "Acme Inc",
                            "propertySummaries": [
                                {
                                    "property": "properties/111",
                                    "displayName": "Acme Website",
                                },
                                {
                                    "property": "properties/222",
                                    "displayName": "Acme App",
                                },
                            ],
                        }
                    ]
                }
            )
        ),
    )

    result = json.loads(google_analytics.google_analytics_list_properties())

    assert result["status"] == "success"
    assert result["properties"] == [
        {
            "account_name": "Acme Inc",
            "property_id": "111",
            "property_display_name": "Acme Website",
        },
        {
            "account_name": "Acme Inc",
            "property_id": "222",
            "property_display_name": "Acme App",
        },
    ]


def test_list_properties_follows_pagination(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(
                json_data={
                    "accountSummaries": [
                        {
                            "displayName": "Acme Inc",
                            "propertySummaries": [
                                {"property": "properties/111", "displayName": "Site A"}
                            ],
                        }
                    ],
                    "nextPageToken": "page-2",
                }
            ),
            MockResponse(
                json_data={
                    "accountSummaries": [
                        {
                            "displayName": "Acme Inc",
                            "propertySummaries": [
                                {"property": "properties/222", "displayName": "Site B"}
                            ],
                        }
                    ]
                }
            ),
        ]
    )
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(google_analytics.google_analytics_list_properties())

    assert result["status"] == "success"
    assert [p["property_id"] for p in result["properties"]] == ["111", "222"]
    assert mock_request.call_count == 2
    second_call = mock_request.call_args_list[1]
    assert second_call.kwargs["params"]["pageToken"] == "page-2"


def test_list_properties_handles_account_without_properties(monkeypatch):
    monkeypatch.setattr(
        google_analytics.requests,
        "request",
        Mock(
            return_value=MockResponse(
                json_data={"accountSummaries": [{"displayName": "Empty Account"}]}
            )
        ),
    )

    result = json.loads(google_analytics.google_analytics_list_properties())

    assert result["status"] == "success"
    assert result["properties"] == []


def test_list_properties_tolerates_null_values_in_response(monkeypatch):
    """Keys present with an explicit null (accountSummaries, property) must not
    crash iteration/rsplit; entries without a usable property resource name are
    skipped rather than emitted with an empty property_id."""
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data={"accountSummaries": None}),
            MockResponse(
                json_data={
                    "accountSummaries": [
                        {
                            "displayName": "Acme Inc",
                            "propertySummaries": [
                                {"property": None, "displayName": "broken"},
                                {"property": "properties/111", "displayName": "ok"},
                            ],
                        }
                    ]
                }
            ),
        ]
    )
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    first = json.loads(google_analytics.google_analytics_list_properties())
    second = json.loads(google_analytics.google_analytics_list_properties())

    assert first["status"] == "success"
    assert first["properties"] == []
    assert second["status"] == "success"
    assert [p["property_id"] for p in second["properties"]] == ["111"]


def test_list_properties_returns_error_payload_on_failure(monkeypatch):
    monkeypatch.setattr(
        google_analytics.requests,
        "request",
        Mock(
            return_value=MockResponse(
                status_code=403,
                json_data={"error": {"message": "insufficient permissions"}},
            )
        ),
    )

    result = json.loads(google_analytics.google_analytics_list_properties())

    assert result["status"] == "error"
    assert "insufficient permissions" in result["message"]


def test_get_metadata_projects_entries_to_name_fields(monkeypatch):
    """The full GA4 metadata document (with descriptions) can exceed the
    platform output filter's truncation threshold; only the name-picking
    fields survive the projection."""
    mock_request = Mock(
        return_value=MockResponse(
            json_data={
                "dimensions": [
                    {
                        "apiName": "country",
                        "uiName": "Country",
                        "category": "Geography",
                        "description": "x" * 500,
                        "customDefinition": False,
                    }
                ],
                "metrics": [
                    {
                        "apiName": "sessions",
                        "uiName": "Sessions",
                        "category": "Session",
                        "description": "y" * 500,
                    }
                ],
            }
        )
    )
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(google_analytics.google_analytics_get_metadata("properties/42"))

    assert result["status"] == "success"
    assert result["dimensions"] == [
        {"apiName": "country", "uiName": "Country", "category": "Geography"}
    ]
    assert result["metrics"] == [
        {"apiName": "sessions", "uiName": "Sessions", "category": "Session"}
    ]
    assert mock_request.call_args.kwargs["url"].endswith("/properties/42/metadata")


def test_get_metadata_skips_entries_without_usable_api_name(monkeypatch):
    """An entry with no apiName (or a non-string one) can't be passed back into
    run_report's metrics/dimensions, so it must be dropped rather than
    projected with an empty name."""
    mock_request = Mock(
        return_value=MockResponse(
            json_data={
                "dimensions": [
                    {"apiName": None, "uiName": "broken"},
                    {"uiName": "also broken"},
                    {"apiName": "country", "uiName": "Country"},
                ],
                "metrics": [],
            }
        )
    )
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(google_analytics.google_analytics_get_metadata("42"))

    assert result["status"] == "success"
    assert [d["apiName"] for d in result["dimensions"]] == ["country"]


def test_get_metadata_search_filters_by_name(monkeypatch):
    mock_request = Mock(
        return_value=MockResponse(
            json_data={
                "dimensions": [
                    {"apiName": "country", "uiName": "Country"},
                    {"apiName": "sessionSource", "uiName": "Session source"},
                ],
                "metrics": [
                    {"apiName": "sessions", "uiName": "Sessions"},
                    {"apiName": "totalRevenue", "uiName": "Total revenue"},
                ],
            }
        )
    )
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(
        google_analytics.google_analytics_get_metadata("42", search="SESSION")
    )

    assert result["status"] == "success"
    assert [d["apiName"] for d in result["dimensions"]] == ["sessionSource"]
    assert [m["apiName"] for m in result["metrics"]] == ["sessions"]


def test_get_metadata_rejects_invalid_property_id(monkeypatch):
    mock_request = Mock()
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(google_analytics.google_analytics_get_metadata("not-a-number"))

    assert result["status"] == "error"
    assert "property_id" in result["message"]
    mock_request.assert_not_called()


def test_run_report_builds_body_and_returns_rows(monkeypatch):
    mock_request = Mock(
        return_value=MockResponse(
            json_data={
                "createTime": "2020-01-01T00:00:00Z",
                "dimensionHeaders": [
                    {"name": "sessionDefaultChannelGroup"},
                    {"name": "dateRange"},
                ],
                "metricHeaders": [
                    {"name": "sessions", "type": "TYPE_INTEGER"},
                    {"name": "conversions", "type": "TYPE_FLOAT"},
                ],
                "rows": [
                    {
                        "dimensionValues": [
                            {"value": "Organic Search"},
                            {"value": "current"},
                        ],
                        "metricValues": [
                            {"value": "1200"},
                            {"value": "120"},
                        ],
                    },
                    {
                        "dimensionValues": [
                            {"value": "Organic Search"},
                            {"value": "previous"},
                        ],
                        "metricValues": [
                            {"value": "1000"},
                            {"value": "100"},
                        ],
                    },
                ],
                "totals": [
                    {
                        "dimensionValues": [
                            {"value": "RESERVED_TOTAL"},
                            {"value": "current"},
                        ],
                        "metricValues": [
                            {"value": "1200"},
                            {"value": "120"},
                        ],
                    },
                    {
                        "dimensionValues": [
                            {"value": "RESERVED_TOTAL"},
                            {"value": "previous"},
                        ],
                        "metricValues": [
                            {"value": "1000"},
                            {"value": "100"},
                        ],
                    },
                ],
                "rowCount": 2,
            }
        )
    )
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "properties/42",
            metrics=["sessions", "conversions"],
            date_ranges=[
                {
                    "start_date": "2026-07-01",
                    "end_date": "2026-07-28",
                    "name": "current",
                },
                {
                    "start_date": "2026-06-03",
                    "end_date": "2026-06-30",
                    "name": "previous",
                },
            ],
            dimensions=["sessionDefaultChannelGroup"],
            limit=50,
        )
    )

    assert result["status"] == "success"
    assert result["row_count"] == 2
    assert result["returned_count"] == 2
    assert result["has_more"] is False
    assert result["truncated"] is False
    assert [total["dimensionValues"][1]["value"] for total in result["totals"]] == [
        "current",
        "previous",
    ]
    assert result["rows"][0]["metricValues"] == [
        {"value": "1200"},
        {"value": "120"},
    ]
    assert result["query"] == {
        "property_id": "42",
        "metrics": ["sessions", "conversions"],
        "date_ranges": [
            {
                "start_date": "2026-07-01",
                "end_date": "2026-07-28",
                "name": "current",
            },
            {
                "start_date": "2026-06-03",
                "end_date": "2026-06-30",
                "name": "previous",
            },
        ],
        "limit": 50,
        "offset": 0,
        "dimensions": ["sessionDefaultChannelGroup"],
    }
    assert "Use totals for headline totals" in result["aggregation_note"]
    assert "one totals row per range" in result["aggregation_note"]
    assert "do not treat totals[0] as a grand total" in result["aggregation_note"]

    call_kwargs = mock_request.call_args.kwargs
    assert call_kwargs["url"].endswith("/properties/42:runReport")
    body = call_kwargs["json"]
    assert body["metrics"] == [{"name": "sessions"}, {"name": "conversions"}]
    assert body["metricAggregations"] == ["TOTAL"]
    assert body["dateRanges"] == [
        {"startDate": "2026-07-01", "endDate": "2026-07-28", "name": "current"},
        {"startDate": "2026-06-03", "endDate": "2026-06-30", "name": "previous"},
    ]
    assert body["dimensions"] == [{"name": "sessionDefaultChannelGroup"}]
    assert body["limit"] == "50"
    assert "dimensionFilter" not in body
    assert "orderBys" not in body
    assert "note" not in result


def test_run_report_flags_note_when_a_date_range_ends_today(monkeypatch):
    """A date_range ending at "today" includes a partial, still-processing
    day that a GA UI report for the same nominal period excludes (e.g.
    "7daysAgo"/"today" spans 8 inclusive days, not 7) — the response must
    call this out so the caller doesn't read the numbers as an exact match
    to GA UI's "Last N days"."""
    mock_request = Mock(return_value=MockResponse(json_data={"rowCount": 0}))
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["sessions"],
            date_ranges=[{"start_date": "7daysAgo", "end_date": "today"}],
        )
    )

    assert result["status"] == "success"
    # A substring specific to the actual warning text, not just the word
    # "today" -- which would also pass if the message were garbled.
    assert "still-processing" in result["note"]


def test_run_report_omits_note_when_no_date_range_ends_today(monkeypatch):
    mock_request = _route_requests(
        property_resource=_EARLY_PROPERTY, report=_ONE_ROW_REPORT
    )
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["sessions"],
            date_ranges=[{"start_date": "7daysAgo", "end_date": "yesterday"}],
        )
    )

    assert result["status"] == "success"
    assert "note" not in result
    assert "baseline_status" not in result


def test_run_report_flags_note_when_compared_date_ranges_have_unequal_length(
    monkeypatch,
):
    """Regression for a real incident: comparing "7daysAgo"/"today" (8
    inclusive days) against "14daysAgo"/"8daysAgo" (7 days) silently compares
    unequal-length periods, making any percentage change between them
    meaningless regardless of whether "today" is complete. The response
    must call this out."""
    mock_request = Mock(return_value=MockResponse(json_data={"rowCount": 0}))
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["activeUsers"],
            date_ranges=[
                {"start_date": "7daysAgo", "end_date": "today", "name": "this_week"},
                {
                    "start_date": "14daysAgo",
                    "end_date": "8daysAgo",
                    "name": "last_week",
                },
            ],
        )
    )

    assert result["status"] == "success"
    assert "different numbers of days" in result["note"]
    assert "this_week=8d" in result["note"]
    assert "last_week=7d" in result["note"]
    # Both gotchas apply here (this_week also ends at "today") -- both notes
    # must surface, not just whichever check runs last.
    assert "still-processing" in result["note"]


def test_run_report_flags_length_note_without_touching_today_or_overlap(monkeypatch):
    """Isolates the length-mismatch note from the other two checks: neither
    range here ends at "today", and the ranges are far enough apart not to
    overlap -- only the length note should fire."""
    mock_request = Mock(return_value=MockResponse(json_data={"rowCount": 0}))
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["activeUsers"],
            date_ranges=[
                {"start_date": "7daysAgo", "end_date": "yesterday", "name": "current"},
                {
                    "start_date": "60daysAgo",
                    "end_date": "40daysAgo",
                    "name": "baseline",
                },
            ],
        )
    )

    assert result["status"] == "success"
    assert "different numbers of days" in result["note"]
    assert "current=7d" in result["note"]
    assert "baseline=21d" in result["note"]
    assert "still-processing" not in result["note"]
    assert "overlap" not in result["note"]


def test_run_report_flags_note_when_date_ranges_overlap(monkeypatch):
    """Regression for a gap the length check alone misses: "7daysAgo"/
    "today" (8 days) and "14daysAgo"/"7daysAgo" (8 days) are equal length
    but share day -7 -- a period comparison needs both, not just equal
    lengths."""
    mock_request = Mock(return_value=MockResponse(json_data={"rowCount": 0}))
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["activeUsers"],
            date_ranges=[
                {"start_date": "7daysAgo", "end_date": "today", "name": "this_week"},
                {
                    "start_date": "14daysAgo",
                    "end_date": "7daysAgo",
                    "name": "last_week",
                },
            ],
        )
    )

    assert result["status"] == "success"
    assert "different numbers of days" not in result["note"]
    assert "overlap" in result["note"]
    assert '"this_week" and "last_week"' in result["note"]


def test_run_report_omits_length_note_when_compared_date_ranges_match(monkeypatch):
    """Also covers the overlap check via the same fixture: "yesterday" and
    "8daysAgo" are adjacent, distinct days, so this correct back-to-back
    pairing must not false-positive into an overlap note either."""
    mock_request = _route_requests(
        property_resource=_EARLY_PROPERTY, report=_ONE_ROW_REPORT
    )
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["activeUsers"],
            date_ranges=[
                {
                    "start_date": "7daysAgo",
                    "end_date": "yesterday",
                    "name": "current",
                },
                {
                    "start_date": "14daysAgo",
                    "end_date": "8daysAgo",
                    "name": "previous",
                },
            ],
        )
    )

    assert result["status"] == "success"
    assert "note" not in result
    assert "baseline_status" not in result


def test_run_report_omits_length_note_when_a_bound_is_unrecognized(monkeypatch):
    """The second date_range genuinely mixes a relative term (start_date)
    with an explicit date (end_date), so its span can't be computed without
    knowing "today"'s actual date -- it must not be false-compared against
    the first range's real 7-day span (which, if it were, would report a
    mismatch here since the two clearly differ in practice)."""
    mock_request = _route_requests(
        property_resource=_EARLY_PROPERTY, report=_ONE_ROW_REPORT
    )
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["activeUsers"],
            date_ranges=[
                {"start_date": "7daysAgo", "end_date": "yesterday"},
                {"start_date": "60daysAgo", "end_date": "2026-08-01"},
            ],
        )
    )

    assert result["status"] == "success"
    assert "note" not in result
    assert "baseline_status" not in result


@pytest.mark.parametrize(
    ("date_range", "expected"),
    [
        ({"start_date": "yesterday", "end_date": "today"}, 2),
        ({"start_date": "7daysAgo", "end_date": "yesterday"}, 7),
        ({"start_date": "7daysAgo", "end_date": "today"}, 8),
        ({"start_date": "2026-08-01", "end_date": "2026-08-07"}, 7),
        ({"start_date": "2026-08-01", "end_date": "2026-08-01"}, 1),
        ({"start_date": "today", "end_date": "7daysAgo"}, None),  # reversed
        ({"start_date": "7daysAgo", "end_date": "2026-08-07"}, None),  # mixed
        ({"start_date": "not-a-date", "end_date": "today"}, None),
    ],
)
def test_date_range_day_count(date_range, expected):
    assert google_analytics._date_range_day_count(date_range) == expected


def test_run_report_passes_through_filter_and_order(monkeypatch):
    mock_request = Mock(return_value=MockResponse(json_data={"rowCount": 0}))
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    dimension_filter = {
        "filter": {
            "fieldName": "sessionCampaignName",
            "stringFilter": {"value": "summer-sale"},
        }
    }
    order_bys = [{"metric": {"metricName": "sessions"}, "desc": True}]

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["sessions"],
            date_ranges=[{"start_date": "7daysAgo", "end_date": "yesterday"}],
            dimension_filter=dimension_filter,
            order_bys=order_bys,
        )
    )

    assert result["status"] == "success"
    assert result["rows"] == []
    body = mock_request.call_args.kwargs["json"]
    assert body["dimensionFilter"] == dimension_filter
    assert body["orderBys"] == order_bys
    assert body["dateRanges"] == [{"startDate": "7daysAgo", "endDate": "yesterday"}]


def test_run_report_sends_default_limit_and_omits_zero_offset(monkeypatch):
    """GA4's own default returns up to 10k rows; the tool must always send an
    explicit limit, and the default itself must stay small enough that a wide
    report's serialized response doesn't cross the MCP output truncation
    threshold."""
    mock_request = Mock(return_value=MockResponse(json_data={"rowCount": 0}))
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    google_analytics.google_analytics_run_report(
        "42",
        metrics=["sessions"],
        date_ranges=[{"start_date": "7daysAgo", "end_date": "yesterday"}],
    )

    body = mock_request.call_args.kwargs["json"]
    assert body["limit"] == str(google_analytics.RUN_REPORT_DEFAULT_LIMIT)
    assert body["metricAggregations"] == ["TOTAL"]
    assert "offset" not in body


def test_run_report_surfaces_pagination_without_skipping_rows(monkeypatch):
    rows = [
        {
            "dimensionValues": [{"value": f"page-{i + 40}"}],
            "metricValues": [{"value": str(i + 40)}],
        }
        for i in range(100)
    ]
    mock_request = Mock(
        return_value=MockResponse(json_data={"rows": rows, "rowCount": 250})
    )
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["sessions"],
            date_ranges=[{"start_date": "30daysAgo", "end_date": "yesterday"}],
            dimensions=["landingPage"],
            limit=100,
            offset=40,
        )
    )

    assert result["row_count"] == 250
    assert result["returned_count"] == 100
    assert result["api_returned_count"] == 100
    assert result["has_more"] is True
    assert result["next_offset"] == 140
    assert result["output_truncated"] is False
    assert result["truncated"] is True
    assert "offset=140" in result["pagination_hint"]


def test_run_report_keeps_ga_total_when_dimension_rows_do_not_add_up(monkeypatch):
    values = [16852, 5193, 47, 31, 16, 12, 1]
    mock_request = Mock(
        return_value=MockResponse(
            json_data={
                "rows": [
                    {
                        "dimensionValues": [{"value": f"channel-{i}"}],
                        "metricValues": [{"value": str(value)}],
                    }
                    for i, value in enumerate(values)
                ],
                "totals": [{"metricValues": [{"value": "22129"}]}],
                "metadata": {
                    "subjectToThresholding": True,
                    "dataLossFromOtherRow": True,
                    "samplingMetadatas": [
                        {"samplesReadCount": "900", "samplingSpaceSize": "1000"}
                    ],
                },
                "rowCount": len(values),
            }
        )
    )
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "properties/282735824",
            metrics=["sessions"],
            date_ranges=[{"start_date": "30daysAgo", "end_date": "yesterday"}],
            dimensions=["sessionDefaultChannelGroup"],
        )
    )

    assert result["query"]["property_id"] == "282735824"
    assert result["totals"] == [{"metricValues": [{"value": "22129"}]}]
    row_sum = sum(int(row["metricValues"][0]["value"]) for row in result["rows"])
    ga_total = int(result["totals"][0]["metricValues"][0]["value"])
    assert row_sum != ga_total
    assert result["metadata"] == {
        "subjectToThresholding": True,
        "dataLossFromOtherRow": True,
        "samplingMetadatas": [{"samplesReadCount": "900", "samplingSpaceSize": "1000"}],
    }
    assert "do not replace totals by summing rows" in result["aggregation_note"]
    assert "use metadata for GA4-reported" in result["aggregation_note"]
    assert result["truncated"] is False


def test_run_report_rejects_empty_metrics(monkeypatch):
    mock_request = Mock()
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=[],
            date_ranges=[{"start_date": "7daysAgo", "end_date": "yesterday"}],
        )
    )

    assert result["status"] == "error"
    assert "metrics" in result["message"]
    mock_request.assert_not_called()


@pytest.mark.parametrize(
    "bad_limit",
    [0, google_analytics.RUN_REPORT_MAX_LIMIT + 1],
)
def test_run_report_rejects_out_of_range_limit(monkeypatch, bad_limit):
    mock_request = Mock()
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["sessions"],
            date_ranges=[{"start_date": "7daysAgo", "end_date": "yesterday"}],
            limit=bad_limit,
        )
    )

    assert result["status"] == "error"
    assert "limit" in result["message"]
    mock_request.assert_not_called()


def test_run_report_rejects_negative_offset(monkeypatch):
    mock_request = Mock()
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["sessions"],
            date_ranges=[{"start_date": "7daysAgo", "end_date": "yesterday"}],
            offset=-1,
        )
    )

    assert result["status"] == "error"
    assert "offset" in result["message"]
    mock_request.assert_not_called()


@pytest.mark.parametrize(
    "limit",
    [google_analytics.RUN_REPORT_DEFAULT_LIMIT, google_analytics.RUN_REPORT_MAX_LIMIT],
)
def test_run_report_keeps_serialized_response_under_truncation_threshold(
    monkeypatch, limit
):
    """Regression for the sizing bug: a report at both the tool's default and
    max row limit must serialize to under the MCP output truncation threshold
    enforced by src/xagent/core/tools/adapters/vibe/output_filter.py, even
    with dimension values wide enough (~30-40 chars, e.g. a landing-page path)
    to actually stress the boundary — not just the narrow 11-char case."""
    row = {
        "dimensionValues": [
            {"value": f"dim-value-{i:02d}".ljust(35, "x")} for i in range(5)
        ],
        "metricValues": [{"value": str(1000 + i)} for i in range(5)],
    }
    rows = [row] * limit
    mock_request = Mock(
        return_value=MockResponse(
            json_data={
                "dimensionHeaders": [{"name": f"dim{i}"} for i in range(5)],
                "metricHeaders": [{"name": f"metric{i}"} for i in range(5)],
                "rows": rows,
                "rowCount": len(rows),
            }
        )
    )
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    response = google_analytics.google_analytics_run_report(
        "42",
        metrics=[f"metric{i}" for i in range(5)],
        date_ranges=[{"start_date": "7daysAgo", "end_date": "yesterday"}],
        dimensions=[f"dim{i}" for i in range(5)],
        limit=limit,
    )

    result = json.loads(response)
    assert result["status"] == "success"
    assert len(response) < get_tool_max_output_length()


def test_run_report_trims_rows_and_flags_truncated_when_still_over_budget(monkeypatch):
    """Several long-valued dimensions at once (all 5 padded to 35 chars) at
    RUN_REPORT_MAX_LIMIT rows crosses the output threshold even after the
    default/max regression test's mix stays under it. The tool must trim
    rows and set truncated=True rather than return an oversized payload that
    the platform would hard-truncate into invalid JSON. Also uses an
    "end_date": "today" range so the note survives the trim loop's repeated
    re-serialization (google_analytics.py's `while` loop rebuilds `response`
    from `extra_kwargs` on every iteration) -- otherwise that path stays
    uncovered for a non-empty note."""
    row = {
        "dimensionValues": [
            {"value": f"dim-value-{i:02d}".ljust(35, "x")} for i in range(5)
        ],
        "metricValues": [{"value": str(1000 + i)} for i in range(5)],
    }
    rows = [row] * google_analytics.RUN_REPORT_MAX_LIMIT
    mock_request = Mock(
        return_value=MockResponse(
            json_data={
                "dimensionHeaders": [{"name": f"dim{i}"} for i in range(5)],
                "metricHeaders": [{"name": f"metric{i}"} for i in range(5)],
                "rows": rows,
                # More matches exist after this API page as well as rows that
                # will be trimmed locally. The retained prefix can advance the
                # offset without re-fetching rows already delivered.
                "rowCount": len(rows) * 2,
            }
        )
    )
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    response = google_analytics.google_analytics_run_report(
        "42",
        metrics=[f"metric{i}" for i in range(5)],
        date_ranges=[{"start_date": "7daysAgo", "end_date": "today"}],
        dimensions=[f"dim{i}" for i in range(5)],
        limit=google_analytics.RUN_REPORT_MAX_LIMIT,
        offset=25,
    )

    result = json.loads(response)
    assert result["status"] == "success"
    assert result["truncated"] is True
    assert result["has_more"] is True
    assert result["output_truncated"] is True
    assert result["next_offset"] == 25 + len(result["rows"])
    assert f"offset={result['next_offset']}" in result["pagination_hint"]
    assert len(result["rows"]) < google_analytics.RUN_REPORT_MAX_LIMIT
    assert len(response) < get_tool_max_output_length()
    assert "still-processing" in result["note"]


def test_run_report_warns_when_ga_returns_no_totals(monkeypatch):
    mock_request = Mock(return_value=MockResponse(json_data={"rowCount": 0}))
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["sessions"],
            date_ranges=[{"start_date": "7daysAgo", "end_date": "yesterday"}],
            dimensions=["pagePath"],
        )
    )

    assert result["status"] == "success"
    assert result["totals"] == []
    assert "returned no totals" in result["aggregation_note"]
    assert "Do not invent a total by summing rows" in result["aggregation_note"]


def test_run_report_keeps_same_offset_when_no_row_fits_but_envelope_does(
    monkeypatch,
):
    mock_request = Mock(
        return_value=MockResponse(
            json_data={
                "rows": [
                    {
                        "dimensionValues": [{"value": "x" * 5000}],
                        "metricValues": [{"value": "1"}],
                    }
                ],
                "totals": [{"metricValues": [{"value": "1"}]}],
                "rowCount": 100,
            }
        )
    )
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)
    monkeypatch.setattr(google_analytics, "get_tool_max_output_length", lambda: 1500)

    response = google_analytics.google_analytics_run_report(
        "42",
        metrics=["sessions"],
        date_ranges=[{"start_date": "7daysAgo", "end_date": "yesterday"}],
        dimensions=["pagePath"],
        offset=75,
    )

    result = json.loads(response)
    assert result["status"] == "success"
    assert result["rows"] == []
    assert result["output_truncated"] is True
    assert result["next_offset"] is None
    assert "same offset=75" in result["pagination_hint"]
    assert len(response) <= 1500


@pytest.mark.parametrize(
    "api_rows",
    [
        [],
        [
            {
                "dimensionValues": [{"value": "page"}],
                "metricValues": [{"value": "0"}],
            }
        ],
    ],
)
def test_run_report_returns_bounded_error_when_query_envelope_exceeds_budget(
    monkeypatch, api_rows
):
    """A large but valid filter can make the required query echo exceed the
    output cap with no rows, or remain too large after every row is trimmed.
    The query and totals identify the report and must not be silently
    truncated, so return a compact error rather than an oversized success
    payload that the platform would cut into invalid JSON."""
    mock_request = Mock(
        return_value=MockResponse(
            json_data={
                "rows": api_rows,
                "totals": [{"metricValues": [{"value": "0"}]}],
                "rowCount": len(api_rows),
            }
        )
    )
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)
    monkeypatch.setattr(google_analytics, "get_tool_max_output_length", lambda: 4096)
    dimension_filter = {
        "filter": {
            "fieldName": "pagePath",
            "inListFilter": {"values": [f"/{i:02d}-" + "x" * 124 for i in range(40)]},
        }
    }

    response = google_analytics.google_analytics_run_report(
        "42",
        metrics=["sessions"],
        date_ranges=[{"start_date": "7daysAgo", "end_date": "yesterday"}],
        dimensions=["pagePath"],
        dimension_filter=dimension_filter,
    )

    result = json.loads(response)
    assert result["status"] == "error"
    assert "cannot fit the configured output limit" in result["message"]
    assert len(response) <= 4096
    body = mock_request.call_args.kwargs["json"]
    assert body["dimensionFilter"] == dimension_filter
    assert body["metricAggregations"] == ["TOTAL"]


def test_run_report_passes_metric_filter_and_offset(monkeypatch):
    mock_request = Mock(return_value=MockResponse(json_data={"rowCount": 0}))
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    metric_filter = {
        "filter": {
            "fieldName": "sessions",
            "numericFilter": {
                "operation": "GREATER_THAN",
                "value": {"int64Value": "100"},
            },
        }
    }

    google_analytics.google_analytics_run_report(
        "42",
        metrics=["sessions"],
        date_ranges=[{"start_date": "7daysAgo", "end_date": "yesterday"}],
        metric_filter=metric_filter,
        offset=1000,
    )

    body = mock_request.call_args.kwargs["json"]
    assert body["metricFilter"] == metric_filter
    assert body["offset"] == "1000"


@pytest.mark.parametrize(
    ("bad_ranges", "expected_fragment"),
    [
        ([], "at least one"),
        (
            [{"start_date": "7daysAgo", "end_date": "yesterday"}] * 5,
            "at most 4",
        ),
    ],
)
def test_run_report_rejects_bad_date_range_counts(
    monkeypatch, bad_ranges, expected_fragment
):
    mock_request = Mock()
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42", metrics=["sessions"], date_ranges=bad_ranges
        )
    )

    assert result["status"] == "error"
    assert expected_fragment in result["message"]
    mock_request.assert_not_called()


def test_list_properties_flags_truncation_when_pages_run_out(monkeypatch):
    monkeypatch.setattr(google_analytics, "MAX_ACCOUNT_SUMMARY_PAGES", 1)
    monkeypatch.setattr(
        google_analytics.requests,
        "request",
        Mock(
            return_value=MockResponse(
                json_data={
                    "accountSummaries": [
                        {
                            "displayName": "Acme Inc",
                            "propertySummaries": [
                                {"property": "properties/111", "displayName": "Site A"}
                            ],
                        }
                    ],
                    "nextPageToken": "page-2",
                }
            )
        ),
    )

    result = json.loads(google_analytics.google_analytics_list_properties())

    assert result["status"] == "success"
    assert result["truncated"] is True


def test_request_caps_unstructured_error_body(monkeypatch):
    monkeypatch.setattr(
        google_analytics.requests,
        "request",
        Mock(return_value=MockResponse(status_code=502, text="x" * 5000)),
    )

    with pytest.raises(RuntimeError) as excinfo:
        google_analytics._request(
            "GET", f"{google_analytics.ADMIN_API_BASE_URL}/accountSummaries"
        )
    assert len(str(excinfo.value)) < 1200


def test_run_report_rejects_date_range_missing_required_keys(monkeypatch):
    """An empty dict or misnamed keys (e.g. camelCase "startDate") pass the
    tool-signature validation but must fail here with an actionable message
    instead of sending nulls to the API."""
    mock_request = Mock()
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    for bad_range in [{}, {"startDate": "7daysAgo", "endDate": "yesterday"}]:
        result = json.loads(
            google_analytics.google_analytics_run_report(
                "42", metrics=["sessions"], date_ranges=[bad_range]
            )
        )
        assert result["status"] == "error"
        assert "start_date" in result["message"]
    mock_request.assert_not_called()


def test_run_report_rejects_invalid_property_id(monkeypatch):
    mock_request = Mock()
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42; DROP TABLE",
            metrics=["sessions"],
            date_ranges=[{"start_date": "7daysAgo", "end_date": "yesterday"}],
        )
    )

    assert result["status"] == "error"
    assert "property_id" in result["message"]
    mock_request.assert_not_called()


def test_run_report_returns_error_payload_on_api_failure(monkeypatch):
    monkeypatch.setattr(
        google_analytics.requests,
        "request",
        Mock(
            return_value=MockResponse(
                status_code=400,
                json_data={"error": {"message": "bad metric name"}},
            )
        ),
    )

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["not-real"],
            date_ranges=[{"start_date": "7daysAgo", "end_date": "yesterday"}],
        )
    )

    assert result["status"] == "error"
    assert "bad metric name" in result["message"]


def _route_requests(property_resource=None, report=None, property_status=200):
    """A requests.request stand-in that answers the Admin API properties.get
    call with `property_resource` and the Data API runReport with `report`."""

    def _request(method, url, **kwargs):
        if method == "GET" and "/properties/" in url and ":runReport" not in url:
            return MockResponse(
                json_data=property_resource or {}, status_code=property_status
            )
        return MockResponse(json_data=report or _ONE_ROW_REPORT)

    return Mock(side_effect=_request)


def test_run_report_flags_range_that_starts_before_property_creation(monkeypatch):
    mock_request = _route_requests(
        property_resource={
            # 15:30 UTC on 1 June is 2 June in Sydney, the reporting zone.
            "createTime": "2026-06-01T15:30:00.123Z",
            "timeZone": "Australia/Sydney",
        }
    )
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["sessions"],
            date_ranges=[
                {"start_date": "2026-07-01", "end_date": "2026-09-30", "name": "Q3"},
                {"start_date": "2026-04-01", "end_date": "2026-06-30", "name": "Q2"},
            ],
        )
    )

    assert result["status"] == "success"
    assert result["property_create_date"] == "2026-06-02"
    assert result["baseline_status"] == [None, "partial"]
    assert 'date_range "Q2" starts on 2026-04-01' in result["note"]
    assert "created on 2026-06-02" in result["note"]
    assert "partly covered" in result["note"]
    assert '"Q3"' not in result["note"]
    get_call = mock_request.call_args_list[0]
    assert get_call.kwargs["method"] == "GET"
    assert get_call.kwargs["url"] == (
        f"{google_analytics.ADMIN_API_BASE_URL}/properties/42"
    )
    assert mock_request.call_args.kwargs["url"].endswith("/properties/42:runReport")


def test_run_report_skips_creation_note_from_the_creation_day_on(monkeypatch):
    mock_request = _route_requests(
        property_resource={
            "createTime": "2026-06-01T15:30:00Z",
            "timeZone": "Australia/Sydney",
        }
    )
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["sessions"],
            date_ranges=[{"start_date": "2026-06-02", "end_date": "2026-06-30"}],
        )
    )

    assert result["status"] == "success"
    assert result["property_create_date"] == "2026-06-02"
    assert "note" not in result
    assert "baseline_status" not in result


def test_run_report_flags_range_that_ends_before_property_creation(monkeypatch):
    monkeypatch.setattr(
        google_analytics.requests,
        "request",
        _route_requests(
            property_resource={"createTime": "2026-06-02T00:00:00Z", "timeZone": "UTC"}
        ),
    )

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["sessions"],
            date_ranges=[{"start_date": "2026-05-01", "end_date": "2026-05-31"}],
        )
    )

    assert (
        'date_range "range 1" ends before this property was created' in (result["note"])
    )
    assert result["baseline_status"] == ["before_creation"]


def test_run_report_reports_baseline_status_per_range_in_input_order(monkeypatch):
    monkeypatch.setattr(
        google_analytics.requests,
        "request",
        _route_requests(
            property_resource={"createTime": "2026-06-01T00:00:00Z", "timeZone": "UTC"},
            report=_two_range_report(["Q3", "Q2", "Q1"]),
        ),
    )

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["sessions"],
            date_ranges=[
                {"start_date": "2026-07-01", "end_date": "2026-09-30", "name": "Q3"},
                {"start_date": "2026-04-01", "end_date": "2026-06-30", "name": "Q2"},
                {"start_date": "2026-03-01", "end_date": "2026-05-31", "name": "Q1"},
            ],
        )
    )

    assert result["baseline_status"] == [None, "partial", "before_creation"]
    assert 'date_range "Q2" starts on 2026-04-01' in result["note"]
    assert 'date_range "Q1" ends before this property was created' in result["note"]


def test_run_report_resolves_relative_dates_for_creation_note(monkeypatch):
    created = datetime.now(timezone.utc) - timedelta(days=3)
    monkeypatch.setattr(
        google_analytics.requests,
        "request",
        _route_requests(
            property_resource={
                "createTime": created.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "timeZone": "UTC",
            }
        ),
    )

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["sessions"],
            date_ranges=[{"start_date": "7daysAgo", "end_date": "yesterday"}],
        )
    )

    assert "partly covered" in result["note"]


def test_run_report_still_succeeds_when_property_lookup_fails(monkeypatch):
    monkeypatch.setattr(
        google_analytics.requests,
        "request",
        _route_requests(property_status=403),
    )

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["sessions"],
            date_ranges=[{"start_date": "2026-04-01", "end_date": "2026-06-30"}],
        )
    )

    assert result["status"] == "success"
    assert result["rows"] == _ONE_ROW_REPORT["rows"]
    assert "property_create_date" not in result
    assert result["baseline_status"] == ["unknown"]
    assert "property creation date unavailable" in result["note"]
    assert "coverage unverified" in result["note"]
    assert "like-for-like" in result["note"]


@pytest.mark.parametrize(
    "property_resource",
    [{}, {"createTime": "not-a-timestamp"}, {"createTime": ""}],
)
def test_run_report_marks_baseline_unknown_without_creation_date(
    monkeypatch, property_resource
):
    monkeypatch.setattr(
        google_analytics.requests,
        "request",
        _route_requests(property_resource=property_resource),
    )

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["sessions"],
            date_ranges=[{"start_date": "2026-04-01", "end_date": "2026-06-30"}],
        )
    )

    assert result["status"] == "success"
    assert result["baseline_status"] == ["unknown"]
    assert "property creation date unavailable" in result["note"]


def test_run_report_marks_baseline_unknown_when_property_lookup_times_out(
    monkeypatch,
):
    def _request(method, url, **kwargs):
        if method == "GET":
            raise requests.Timeout("timed out")
        return MockResponse(json_data=_ONE_ROW_REPORT)

    mock_request = Mock(side_effect=_request)
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["sessions"],
            date_ranges=[{"start_date": "2026-04-01", "end_date": "2026-06-30"}],
        )
    )

    assert result["status"] == "success"
    assert result["rows"] == _ONE_ROW_REPORT["rows"]
    assert result["baseline_status"] == ["unknown"]
    assert "property creation date unavailable" in result["note"]
    assert len(_property_calls(mock_request)) == 1


def test_run_report_flags_empty_result_as_no_data_not_zero(monkeypatch):
    monkeypatch.setattr(
        google_analytics.requests,
        "request",
        _route_requests(
            property_resource=_EARLY_PROPERTY,
            report={"metricHeaders": [{"name": "totalRevenue"}]},
        ),
    )

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["totalRevenue"],
            date_ranges=[{"start_date": "2026-11-01", "end_date": "2026-11-30"}],
        )
    )

    assert result["status"] == "success"
    assert result["rows"] == []
    assert result["data_status"] == "no_data"
    assert result["tracking_verified"] is False
    assert "cannot tell a real zero from missing tracking" in result["note"]
    assert "tracking may be missing" in result["note"]
    assert "tracking is unverified, not necessarily disabled" in result["note"]
    assert "baseline_status" not in result


def test_run_report_does_not_label_zero_metric_rows_as_no_data(monkeypatch):
    report = {
        "metricHeaders": [{"name": "sessions"}],
        "rows": [{"metricValues": [{"value": "0"}]}],
        "rowCount": 1,
    }
    monkeypatch.setattr(
        google_analytics.requests,
        "request",
        _route_requests(property_resource=_EARLY_PROPERTY, report=report),
    )

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["sessions"],
            date_ranges=[{"start_date": "2026-11-01", "end_date": "2026-11-30"}],
        )
    )

    assert result["rows"] == report["rows"]
    assert "data_status" not in result
    assert "tracking_verified" not in result


def test_run_report_does_not_label_paginated_empty_page_as_fully_empty(monkeypatch):
    monkeypatch.setattr(
        google_analytics.requests,
        "request",
        _route_requests(property_resource=_EARLY_PROPERTY, report={"rowCount": 120}),
    )

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["sessions"],
            date_ranges=[{"start_date": "2026-11-01", "end_date": "2026-11-30"}],
        )
    )

    assert result["has_more"] is True
    assert "note" not in result
    assert "data_status" not in result
    assert "tracking_verified" not in result


def test_run_report_omits_empty_result_note_past_the_last_page(monkeypatch):
    monkeypatch.setattr(
        google_analytics.requests,
        "request",
        _route_requests(report={"rowCount": 120}),
    )

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["sessions"],
            date_ranges=[{"start_date": "2026-11-01", "end_date": "2026-11-30"}],
            dimensions=["landingPage"],
            offset=150,
        )
    )

    assert result["status"] == "success"
    assert "note" not in result
    assert "data_status" not in result
    assert "tracking_verified" not in result


@pytest.mark.parametrize(
    ("dimension", "replacement"),
    [
        ("landingPagePlusQueryString", "landingPage"),
        ("pagePathPlusQueryString", "pagePath"),
        ("unifiedPageScreen", "unifiedPagePathScreen"),
        ("pageLocation", "hostName + pagePath"),
        ("fullPageUrl", "hostName + pagePath"),
    ],
)
def test_run_report_flags_query_string_page_dimensions(
    monkeypatch, dimension, replacement
):
    mock_request = _route_requests(property_resource=_EARLY_PROPERTY)
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["sessions"],
            date_ranges=[{"start_date": "2026-11-01", "end_date": "2026-11-30"}],
            dimensions=[dimension],
        )
    )

    assert f"{dimension} -> {replacement}" in result["note"]
    assert "gclid" in result["note"]
    assert "rerun with the path-only dimension" in result["note"]
    assert f"({dimension} -> {replacement})" in result["note"]
    assert result["query"]["dimensions"] == [dimension]
    assert _report_calls(mock_request)[-1].kwargs["json"]["dimensions"] == [
        {"name": dimension}
    ]


def test_run_report_omits_query_string_note_for_path_only_dimension(monkeypatch):
    mock_request = _route_requests(property_resource=_EARLY_PROPERTY)
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["sessions"],
            date_ranges=[{"start_date": "2026-11-01", "end_date": "2026-11-30"}],
            dimensions=["landingPage"],
        )
    )

    assert "note" not in result
    assert result["query"]["dimensions"] == ["landingPage"]
    assert _report_calls(mock_request)[-1].kwargs["json"]["dimensions"] == [
        {"name": "landingPage"}
    ]


def test_run_report_docstring_documents_baseline_and_empty_fields():
    doc = google_analytics.google_analytics_run_report.__doc__
    assert "baseline_status" in doc
    assert "data_status" in doc
    assert "tracking_verified" in doc


def test_run_report_docstring_does_not_suggest_query_string_dimension():
    doc = google_analytics.google_analytics_run_report.__doc__
    assert '"landingPage"]' in doc
    assert '"landingPagePlusQueryString"]' not in doc


def test_resolve_date_bound_ignores_out_of_range_relative_term():
    today = datetime(2026, 12, 10).date()
    assert google_analytics._resolve_date_bound("99999999daysAgo", today) is None
    assert (
        google_analytics._resolve_date_bound("2daysAgo", today)
        == datetime(2026, 12, 8).date()
    )


def _report_calls(mock_request):
    return [c for c in mock_request.call_args_list if c.kwargs["method"] == "POST"]


def _property_calls(mock_request):
    return [c for c in mock_request.call_args_list if c.kwargs["method"] == "GET"]


def test_run_report_caches_property_lookup_with_short_timeout(monkeypatch):
    mock_request = _route_requests(
        property_resource={"createTime": "2026-06-02T00:00:00Z", "timeZone": "UTC"}
    )
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)
    kwargs = {
        "metrics": ["sessions"],
        "date_ranges": [{"start_date": "2026-11-01", "end_date": "2026-11-30"}],
    }

    first = json.loads(google_analytics.google_analytics_run_report("42", **kwargs))
    second = json.loads(google_analytics.google_analytics_run_report("42", **kwargs))

    assert first["property_create_date"] == second["property_create_date"]
    property_calls = _property_calls(mock_request)
    assert len(property_calls) == 1
    assert property_calls[0].kwargs["timeout"] == (
        google_analytics.PROPERTY_LOOKUP_TIMEOUT_SECONDS
    )
    assert len(_report_calls(mock_request)) == 2


def test_run_report_caches_a_failed_property_lookup_briefly(monkeypatch):
    mock_request = _route_requests(property_status=403)
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)
    clock = [1000.0]
    monkeypatch.setattr(google_analytics.time, "monotonic", lambda: clock[0])
    kwargs = {
        "metrics": ["sessions"],
        "date_ranges": [{"start_date": "2026-11-01", "end_date": "2026-11-30"}],
    }

    google_analytics.google_analytics_run_report("42", **kwargs)
    google_analytics.google_analytics_run_report("42", **kwargs)
    assert len(_property_calls(mock_request)) == 1

    clock[0] += google_analytics.PROPERTY_LOOKUP_FAILURE_TTL_SECONDS + 1
    google_analytics.google_analytics_run_report("42", **kwargs)
    assert len(_property_calls(mock_request)) == 2


def test_run_report_skips_property_lookup_for_later_pages(monkeypatch):
    mock_request = _route_requests()
    monkeypatch.setattr(google_analytics.requests, "request", mock_request)

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["sessions"],
            date_ranges=[{"start_date": "2026-11-01", "end_date": "2026-11-30"}],
            offset=100,
        )
    )

    assert result["status"] == "success"
    assert "baseline_status" not in result
    assert "note" not in result
    assert _property_calls(mock_request) == []


def _two_range_report(range_names, row_count=None):
    rows = [
        {
            "dimensionValues": [{"value": name}],
            "metricValues": [{"value": "10"}],
        }
        for name in range_names
    ]
    return {
        "dimensionHeaders": [{"name": "dateRange"}],
        "metricHeaders": [{"name": "totalRevenue", "type": "TYPE_CURRENCY"}],
        "rows": rows,
        "totals": rows,
        "rowCount": len(rows) if row_count is None else row_count,
    }


def test_run_report_flags_a_date_range_with_no_rows(monkeypatch):
    monkeypatch.setattr(
        google_analytics.requests,
        "request",
        _route_requests(
            property_resource=_EARLY_PROPERTY, report=_two_range_report(["Q3"])
        ),
    )

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["totalRevenue"],
            date_ranges=[
                {"start_date": "2026-07-01", "end_date": "2026-09-30", "name": "Q3"},
                {"start_date": "2026-04-01", "end_date": "2026-06-30", "name": "Q2"},
            ],
        )
    )

    assert "no rows for date_range(s) Q2." in result["note"]
    assert "cannot tell a real zero from missing tracking" in result["note"]
    assert "data_status" not in result
    assert "tracking_verified" not in result


def test_run_report_names_unnamed_missing_range_by_zero_based_index(monkeypatch):
    monkeypatch.setattr(
        google_analytics.requests,
        "request",
        _route_requests(report=_two_range_report(["date_range_0"])),
    )

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["totalRevenue"],
            date_ranges=[
                {"start_date": "2026-07-01", "end_date": "2026-09-30"},
                {"start_date": "2026-04-01", "end_date": "2026-06-30"},
            ],
        )
    )

    assert "no rows for date_range(s) date_range_1." in result["note"]


def test_run_report_omits_missing_range_note_when_every_range_has_rows(
    monkeypatch,
):
    monkeypatch.setattr(
        google_analytics.requests,
        "request",
        _route_requests(report=_two_range_report(["Q3", "Q2"])),
    )

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["totalRevenue"],
            date_ranges=[
                {"start_date": "2026-07-01", "end_date": "2026-09-30", "name": "Q3"},
                {"start_date": "2026-04-01", "end_date": "2026-06-30", "name": "Q2"},
            ],
        )
    )

    assert "no rows for date_range" not in result.get("note", "")


def test_run_report_omits_missing_range_note_when_more_rows_remain(monkeypatch):
    monkeypatch.setattr(
        google_analytics.requests,
        "request",
        _route_requests(report=_two_range_report(["Q3"], row_count=40)),
    )

    result = json.loads(
        google_analytics.google_analytics_run_report(
            "42",
            metrics=["totalRevenue"],
            date_ranges=[
                {"start_date": "2026-07-01", "end_date": "2026-09-30", "name": "Q3"},
                {"start_date": "2026-04-01", "end_date": "2026-06-30", "name": "Q2"},
            ],
        )
    )

    assert result["has_more"] is True
    assert "no rows for date_range" not in result.get("note", "")
