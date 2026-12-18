import json
import logging
from unittest.mock import Mock

import pytest
import requests

from xagent.web.tools.mcp import jira, jira_delete
from xagent.web.tools.mcp import utils as jira_mcp_utils


class MockResponse:
    def __init__(
        self,
        json_data=None,
        status_code: int = 200,
        text: str = "",
        url: str = "",
        headers: dict | None = None,
    ):
        self._json_data = json_data if json_data is not None else {}
        self.status_code = status_code
        self.text = text or (
            json.dumps(self._json_data) if json_data is not None else ""
        )
        self.content = self.text.encode()
        self.url = url
        self.headers = headers or {}

    def json(self):
        return self._json_data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(
                f"{self.status_code} Client Error for url: {self.url}", response=self
            )


_SITE_A = {"id": "site-a", "name": "Acme", "url": "https://acme.atlassian.net"}
_SITE_B = {"id": "site-b", "name": "Beta", "url": "https://beta.atlassian.net"}


@pytest.fixture(autouse=True)
def _credentials(monkeypatch):
    monkeypatch.setenv("JIRA_ACCESS_TOKEN", "access-token")


def test_headers_require_access_token(monkeypatch):
    monkeypatch.delenv("JIRA_ACCESS_TOKEN")

    with pytest.raises(ValueError, match="JIRA_ACCESS_TOKEN"):
        jira._headers()


def test_headers_include_bearer_token():
    headers = jira._headers()
    assert headers["Authorization"] == "Bearer access-token"
    assert headers["Accept"] == "application/json"


def test_request_absolute_raises_with_structured_error_messages(monkeypatch):
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            return_value=MockResponse(
                status_code=400,
                json_data={
                    "errorMessages": ["The issue no longer exists."],
                    "errors": {"assignee": "User does not exist"},
                },
            )
        ),
    )

    with pytest.raises(RuntimeError) as excinfo:
        jira._request_absolute("GET", "https://api.atlassian.com/me")

    assert "no longer exists" in str(excinfo.value)
    assert "assignee: User does not exist" in str(excinfo.value)


def test_request_absolute_truncates_unstructured_error_body(monkeypatch):
    long_body = "x" * 5000
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(return_value=MockResponse(status_code=500, text=long_body)),
    )

    with pytest.raises(RuntimeError) as excinfo:
        jira._request_absolute("GET", "https://api.atlassian.com/me")

    message = str(excinfo.value)
    assert "[truncated]" in message
    assert len(message) < len(long_body)
    # Pins the exact bound this file now depends on implicitly:
    # jira.py's own local MAX_ERROR_RESPONSE_TEXT_CHARS/_truncate were
    # removed in favor of the shared truncate_error_text's `limit=1000`
    # default -- without asserting the exact length here, a future
    # change to that shared default would silently change this file's
    # truncation length with no test catching the coupling.
    expected_detail = jira.truncate_error_text(long_body)
    assert len(expected_detail) == 1000 + len("... [truncated]")
    assert message.endswith(expected_detail)


def test_request_absolute_truncates_large_structured_error_body(monkeypatch):
    long_messages = [f"error {i}" for i in range(500)]
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            return_value=MockResponse(
                status_code=400, json_data={"errorMessages": long_messages}
            )
        ),
    )

    with pytest.raises(RuntimeError) as excinfo:
        jira._request_absolute("GET", "https://api.atlassian.com/me")

    message = str(excinfo.value)
    assert "[truncated]" in message
    assert len(message) < len("; ".join(long_messages))
    # See test_request_absolute_truncates_unstructured_error_body: pins
    # the same implicit shared-default coupling for the structured
    # (errorMessages-joined) error body path.
    expected_detail = jira.truncate_error_text("; ".join(long_messages))
    assert len(expected_detail) == 1000 + len("... [truncated]")
    assert message.endswith(expected_detail)


def test_request_absolute_retries_once_on_429_with_retry_after(monkeypatch):
    sleep_calls = []
    monkeypatch.setattr(jira.time, "sleep", lambda s: sleep_calls.append(s))
    mock_request = Mock(
        side_effect=[
            MockResponse(status_code=429, headers={"Retry-After": "2"}),
            MockResponse(json_data={"ok": True}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = jira._request_absolute("GET", "https://api.atlassian.com/me")

    assert result == {"ok": True}
    assert sleep_calls == [2]
    assert mock_request.call_count == 2


def test_request_absolute_does_not_retry_429_twice(monkeypatch):
    monkeypatch.setattr(jira.time, "sleep", lambda s: None)
    mock_request = Mock(
        return_value=MockResponse(status_code=429, headers={"Retry-After": "1"})
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    with pytest.raises(RuntimeError):
        jira._request_absolute("GET", "https://api.atlassian.com/me")

    assert mock_request.call_count == 2


def test_resolve_cloud_id_passes_through_explicit_value(monkeypatch):
    mock_request = Mock()
    monkeypatch.setattr(jira.requests, "request", mock_request)

    assert jira._resolve_cloud_id("explicit-id") == "explicit-id"
    mock_request.assert_not_called()


def test_resolve_cloud_id_auto_resolves_single_site(monkeypatch):
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(return_value=MockResponse(json_data=[_SITE_A])),
    )

    assert jira._resolve_cloud_id("") == "site-a"


def test_resolve_cloud_id_raises_when_multiple_sites(monkeypatch):
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(return_value=MockResponse(json_data=[_SITE_A, _SITE_B])),
    )

    with pytest.raises(ValueError, match="Multiple Jira sites"):
        jira._resolve_cloud_id("")


def test_resolve_cloud_id_raises_when_no_sites(monkeypatch):
    monkeypatch.setattr(
        jira.requests, "request", Mock(return_value=MockResponse(json_data=[]))
    )

    with pytest.raises(ValueError, match="No accessible Jira sites"):
        jira._resolve_cloud_id("")


def test_accessible_resources_raises_on_non_list_response(monkeypatch):
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(return_value=MockResponse(json_data={"unexpected": "shape"})),
    )

    with pytest.raises(ValueError, match="Unexpected response format"):
        jira._accessible_resources()


def test_resolve_cloud_id_multiple_sites_message_handles_non_dict_entries(monkeypatch):
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(return_value=MockResponse(json_data=["not-a-dict", "also-not-a-dict"])),
    )

    with pytest.raises(ValueError, match="details unavailable"):
        jira._resolve_cloud_id("")


def test_resolve_cloud_id_multiple_sites_message_reports_a_falsy_zero_id(monkeypatch):
    site_zero = {"id": 0, "name": "Zero", "url": "https://zero.atlassian.net"}
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(return_value=MockResponse(json_data=[site_zero, _SITE_B])),
    )

    with pytest.raises(ValueError, match=r"Zero \(0\)"):
        jira._resolve_cloud_id("")


def test_resolve_cloud_id_single_site_accepts_a_falsy_zero_id(monkeypatch):
    site_zero = {"id": 0, "name": "Zero", "url": "https://zero.atlassian.net"}
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(return_value=MockResponse(json_data=[site_zero])),
    )

    assert jira._resolve_cloud_id("") == "0"


def test_resolve_cloud_id_single_site_rejects_a_blank_id(monkeypatch):
    # The id==0 fix (is None, not truthiness) has a side effect: a blank
    # string id would otherwise silently pass through to a much more
    # generic error several calls downstream (_path_segment's "must not
    # be blank or padded"). Rejected here explicitly, with this
    # function's own specific, actionable message.
    blank_site = {"id": "  ", "name": "Blank", "url": "https://blank.atlassian.net"}
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(return_value=MockResponse(json_data=[blank_site])),
    )

    with pytest.raises(ValueError, match="missing a valid 'id'"):
        jira._resolve_cloud_id("")


def test_resolve_cloud_id_single_site_rejects_a_padded_id(monkeypatch):
    # A blank check alone (`not value.strip()`) only catches an
    # all-whitespace string -- a value padded AROUND real content (e.g.
    # " abc-123 ") has a non-empty strip() result and would silently
    # pass through unmodified unless the stricter `strip() != value`
    # form (matching _path_segment's own check) is used instead.
    padded_site = {
        "id": " abc-123 ",
        "name": "Padded",
        "url": "https://padded.atlassian.net",
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(return_value=MockResponse(json_data=[padded_site])),
    )

    with pytest.raises(ValueError, match="missing a valid 'id'"):
        jira._resolve_cloud_id("")


def test_request_builds_url_with_resolved_cloud_id(monkeypatch):
    mock_request = Mock(
        return_value=MockResponse(json_data={"id": "10001", "key": "ENG-1"})
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    jira._request("GET", "site-a", "/rest/api/2/issue/ENG-1")

    assert mock_request.call_args.kwargs["url"] == (
        "https://api.atlassian.com/ex/jira/site-a/rest/api/2/issue/ENG-1"
    )


def test_request_percent_encodes_cloud_id_in_url(monkeypatch):
    mock_request = Mock(return_value=MockResponse(json_data={}))
    monkeypatch.setattr(jira.requests, "request", mock_request)

    jira._request("GET", "site/../a", "/rest/api/2/issue/ENG-1")

    assert mock_request.call_args.kwargs["url"] == (
        "https://api.atlassian.com/ex/jira/site%2F..%2Fa/rest/api/2/issue/ENG-1"
    )


def test_get_issue_percent_encodes_issue_key_in_path(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"key": "ENG-1"}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    jira.jira_get_issue("ENG-1/../secrets?x=1")

    issue_call = mock_request.call_args_list[1]
    assert issue_call.kwargs["url"] == (
        "https://api.atlassian.com/ex/jira/site-a/rest/api/2/issue/"
        "ENG-1%2F..%2Fsecrets%3Fx%3D1"
    )


def test_path_segment_rejects_blank_or_padded_values():
    # An empty issue_key (e.g. an unresolved templated variable from an
    # LLM caller) would otherwise silently build /rest/api/2/issue/,
    # hitting the issue-collection endpoint instead of a clear local
    # error naming the actual mistake.
    with pytest.raises(ValueError):
        jira._path_segment("")
    with pytest.raises(ValueError):
        jira._path_segment(" ENG-1")
    with pytest.raises(ValueError):
        jira._path_segment("ENG-1 ")
    assert jira._path_segment("ENG-1") == "ENG-1"


def test_path_segment_rejects_none_instead_of_stringifying_it():
    # str(None) is "None" -- non-blank, non-padded, and not "." or ".."
    # -- so without an explicit None check it would sail through every
    # other guard and become a literal "None" path segment instead of
    # raising.
    with pytest.raises(ValueError, match="None"):
        jira._path_segment(None)


def test_get_issue_rejects_a_blank_issue_key(monkeypatch):
    # _path_segment raises before _request ever makes a network call --
    # no site-resolution call happens either.
    mock_request = Mock()
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_get_issue(""))

    assert result["status"] == "error"
    mock_request.assert_not_called()


def test_get_issue_blank_issue_key_does_not_log_an_error(monkeypatch, caplog):
    # A blank issue_key is routine caller-input validation (the same
    # class _clean_text_error handles for other fields), not a
    # connector/API failure -- it must not reach the tool's broad
    # except block and get logged at ERROR, which is reserved for
    # genuine backend/request failures.
    monkeypatch.setattr(jira.requests, "request", Mock())

    with caplog.at_level("ERROR", logger="jira-mcp"):
        result = json.loads(jira.jira_get_issue(""))

    assert result["status"] == "error"
    assert caplog.records == []


def test_path_segment_rejects_bare_dot_and_dot_dot():
    # "." and ".." are always-unreserved per RFC 3986, so quote() never
    # touches them, and requests/urllib3 normalize dot-segments out of
    # the final URL before sending -- percent-encoding alone can't close
    # this off, so the value must be rejected outright instead.
    with pytest.raises(ValueError, match=r"\.\."):
        jira._path_segment("..")
    with pytest.raises(ValueError, match=r"\."):
        jira._path_segment(".")
    # A value that merely CONTAINS ".." (not equal to it) is a normal,
    # legitimately encodable value -- only an exact match is rejected.
    assert jira._path_segment("ENG-1/../secrets") == "ENG-1%2F..%2Fsecrets"


def test_get_issue_rejects_bare_dot_dot_issue_key(monkeypatch):
    mock_request = Mock(side_effect=[MockResponse(json_data=[_SITE_A])])
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_get_issue(".."))

    assert result["status"] == "error"
    # _issue_path(issue_key) is built (and raises) before _request is
    # ever called, so no network request -- not even the
    # accessible-resources lookup used to resolve cloud_id -- goes out
    # at all.
    mock_request.assert_not_called()


def test_list_accessible_sites_returns_sites(monkeypatch):
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(return_value=MockResponse(json_data=[_SITE_A, _SITE_B])),
    )

    result = json.loads(jira.jira_list_accessible_sites())

    assert result["status"] == "success"
    assert result["sites"] == [_SITE_A, _SITE_B]


def test_get_current_user_returns_profile(monkeypatch):
    mock_request = Mock(
        return_value=MockResponse(
            json_data={
                "account_id": "u1",
                "email": "ada@example.com",
                "name": "Ada",
                "picture": "https://example.com/ada.png",
            }
        )
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_get_current_user())

    assert result["status"] == "success"
    assert result["user"]["email"] == "ada@example.com"
    assert mock_request.call_args.kwargs["url"] == "https://api.atlassian.com/me"


def test_get_current_user_returns_error_payload_on_failure(monkeypatch):
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            return_value=MockResponse(
                status_code=401, json_data={"errorMessages": ["Unauthorized"]}
            )
        ),
    )

    result = json.loads(jira.jira_get_current_user())

    assert result["status"] == "error"
    assert "Unauthorized" in result["message"]


def test_list_projects_uses_resolved_cloud_id(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(
                json_data={
                    "values": [{"id": "1", "key": "ENG", "name": "Engineering"}],
                    "isLast": True,
                }
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_list_projects())

    assert result["status"] == "success"
    assert result["projects"] == [
        {"id": "1", "key": "ENG", "name": "Engineering", "project_type_key": None}
    ]
    assert result["truncated"] is False
    assert result["next_start_at"] is None
    project_call = mock_request.call_args_list[1]
    assert project_call.kwargs["url"] == (
        "https://api.atlassian.com/ex/jira/site-a/rest/api/2/project/search"
    )
    assert project_call.kwargs["params"]["startAt"] == 0


def test_list_projects_reports_next_start_at_when_truncated(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(
                json_data={
                    "values": [{"id": "1", "key": "ENG", "name": "Engineering"}],
                    "isLast": False,
                }
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_list_projects(start_at=5))

    assert result["truncated"] is True
    assert result["next_start_at"] == 6
    project_call = mock_request.call_args_list[1]
    assert project_call.kwargs["params"]["startAt"] == 5


def test_list_projects_clamps_limit_and_offset(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"values": [], "isLast": True}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    json.loads(jira.jira_list_projects(limit=9999, start_at=-5))

    project_call = mock_request.call_args_list[1]
    assert project_call.kwargs["params"]["maxResults"] == jira.MAX_LIMIT
    assert project_call.kwargs["params"]["startAt"] == 0


def test_list_projects_empty_page_never_repeats_offset(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"values": [], "isLast": False}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_list_projects(start_at=5))

    assert result["truncated"] is False
    assert result["next_start_at"] is None


def test_list_projects_drops_avatar_urls(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(
                json_data={
                    "values": [
                        {
                            "id": "10033",
                            "key": "DW",
                            "name": "Datapel WMS",
                            "projectTypeKey": "software",
                            "avatarUrls": {
                                "48x48": "https://api.atlassian.com/.../avatar"
                            },
                        }
                    ],
                    "isLast": True,
                }
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_list_projects())

    assert result["projects"] == [
        {
            "id": "10033",
            "key": "DW",
            "name": "Datapel WMS",
            "project_type_key": "software",
        }
    ]
    assert "avatarUrls" not in json.dumps(result)


def test_list_projects_raw_fields_returns_the_unsummarized_jira_shape(monkeypatch):
    raw_project = {
        "id": "10033",
        "key": "DW",
        "name": "Datapel WMS",
        "projectTypeKey": "software",
        "avatarUrls": {"48x48": "https://api.atlassian.com/.../avatar"},
        "lead": {"accountId": "abc123", "displayName": "Alice"},
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"values": [raw_project], "isLast": True}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_list_projects(raw_fields=True))

    assert result["projects"] == [raw_project]
    assert result["truncated"] is False
    assert result["next_start_at"] is None


def test_list_projects_raw_fields_shrinks_page_to_fit_and_advances_correctly(
    monkeypatch,
):
    # Unlike the summarized path (small enough per-project that this has
    # never been a practical concern), raw project objects can be large
    # enough that even a page smaller than `limit` needs to shrink to
    # fit -- next_start_at must then point at the first DROPPED project
    # (offset + kept count), not wherever Jira's own isLast/page-size
    # signal said, so a caller resuming from it neither skips nor
    # repeats a project.
    big_projects = [
        {"id": str(i), "key": f"P{i}", "name": "x" * 300, "extra": "y" * 300}
        for i in range(20)
    ]
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"values": big_projects, "isLast": True}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 3000)

    raw_response = jira.jira_list_projects(raw_fields=True)
    result = json.loads(raw_response)

    assert len(raw_response) <= 3000
    assert result["status"] == "success"
    assert 0 < len(result["projects"]) < 20
    assert result["truncated"] is True
    assert result["next_start_at"] == len(result["projects"])


def test_list_projects_raw_fields_skips_a_project_too_big_to_fit_even_alone(
    monkeypatch,
):
    # A single raw project too large to fit at all: the shrink loop
    # bottoms out at count=0, which must still advance next_start_at
    # past the unfittable project (never equal to the caller's own
    # start_at=0), or a caller mechanically following it would refetch
    # start_at=0 forever.
    huge_project = {"id": "1", "key": "P1", "blob": "x" * 5000}
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"values": [huge_project], "isLast": True}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 500)

    result = json.loads(jira.jira_list_projects(raw_fields=True))

    assert result["status"] == "success"
    assert result["projects"] == []
    assert result["truncated"] is True
    assert result["next_start_at"] == 1
    assert result["next_start_at"] != 0


def test_list_projects_raw_fields_shrink_advances_from_the_raw_index(monkeypatch):
    # A malformed entry precedes two real projects, and the page must
    # shrink to fit -- next_start_at must be computed from the KEPT
    # project's actual raw position (2, after the malformed entry at
    # raw index 0 and the kept project at raw index 1), not from the
    # filtered count (1), which would point at the kept project's own
    # position and make a caller refetch (duplicate) it.
    projects = [
        "not-a-dict",
        {"id": "1", "key": "P1", "name": "x" * 300},
        {"id": "2", "key": "P2", "name": "y" * 300},
    ]
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"values": projects, "isLast": True}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 500)

    result = json.loads(jira.jira_list_projects(raw_fields=True))

    assert result["status"] == "success"
    assert len(result["projects"]) == 1
    assert result["projects"][0]["id"] == "1"
    assert result["next_start_at"] == 2
    assert result["next_start_at"] != 1


def test_list_projects_next_start_at_counts_raw_page_not_filtered(monkeypatch):
    # One malformed (non-dict) entry alongside two real projects. If
    # next_start_at were computed from the filtered `projects` list (2)
    # instead of the raw page (3), the next call would re-fetch an
    # already-seen project instead of skipping past it.
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(
                json_data={
                    "values": [
                        {"id": "1", "key": "ENG", "name": "Engineering"},
                        "not-a-dict",
                        {"id": "2", "key": "DW", "name": "Datapel WMS"},
                    ],
                    "isLast": False,
                }
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_list_projects())

    assert len(result["projects"]) == 2
    assert result["truncated"] is True
    assert result["next_start_at"] == 3


def test_search_issues_sends_jql_and_reports_next_page_token(monkeypatch):
    # No isLast in the mock on purpose: the enhanced-search endpoint's
    # pagination signal is nextPageToken presence, and isLast is not
    # guaranteed to appear in the response.
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(
                json_data={
                    "issues": [{"key": "ENG-1", "fields": {"summary": "Bug"}}],
                    "nextPageToken": "token-2",
                }
            ),
            MockResponse(json_data={"count": 42}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    # raw_fields=False here since this test is about JQL/pagination
    # mechanics, not response shape -- decoupled from whichever shape
    # is the tool's current default.
    result = json.loads(jira.jira_search_issues("project = ENG", raw_fields=False))

    assert result["status"] == "success"
    assert result["issues"][0]["key"] == "ENG-1"
    assert result["issues"][0]["summary"] == "Bug"
    assert result["returned_count"] == 1
    assert result["total_count"] is None
    assert result["approximate_total_count"] == 42
    assert result["truncated"] is True
    assert result["next_page_token"] == "token-2"
    search_call = mock_request.call_args_list[1]
    assert search_call.kwargs["url"] == (
        "https://api.atlassian.com/ex/jira/site-a/rest/api/3/search/jql"
    )
    assert search_call.kwargs["params"]["jql"] == "project = ENG"
    assert search_call.kwargs["params"]["maxResults"] == 50
    count_call = mock_request.call_args_list[2]
    assert count_call.kwargs["url"] == (
        "https://api.atlassian.com/ex/jira/site-a/rest/api/3/search/approximate-count"
    )
    assert count_call.kwargs["json"] == {"jql": "project = ENG"}


def test_search_issues_passes_next_page_token_when_provided(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(
                json_data={
                    "issues": [{"key": "ENG-2", "fields": {"summary": "Bug 2"}}],
                    "isLast": True,
                }
            ),
            MockResponse(json_data={"count": 1}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_search_issues("project = ENG", next_page_token="token-2")
    )

    assert result["status"] == "success"
    assert result["truncated"] is False
    assert result["next_page_token"] is None
    search_call = mock_request.call_args_list[1]
    assert search_call.kwargs["params"]["nextPageToken"] == "token-2"


def test_search_issues_clamps_limit(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"issues": []}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    json.loads(jira.jira_search_issues("project = ENG", limit=0))

    search_call = mock_request.call_args_list[1]
    assert search_call.kwargs["params"]["maxResults"] == 1


def test_search_issues_summarizes_issue_fields(monkeypatch):
    raw_issue = {
        "expand": "renderedFields,names,schema,operations,editmeta,changelog",
        "id": "34280",
        "self": "https://api.atlassian.com/ex/jira/site-a/rest/api/3/issue/34280",
        "key": "DW-782",
        "fields": {
            "summary": "[Connectify][6thman] Persist customer configuration",
            "status": {
                "name": "待办",
                "id": "10004",
                "iconUrl": "https://api.atlassian.com/.../10004",
                "statusCategory": {"id": 2, "name": "To Do", "key": "new"},
            },
            "assignee": {
                "accountId": "712020:98fdf2ea-b760-410a-ac9e-43b4f4d5038a",
                "displayName": "jiarongling",
                "emailAddress": "jiarongling@example.com",
                "avatarUrls": {"48x48": "https://secure.gravatar.com/avatar/..."},
            },
            "priority": {
                "name": "P2 - High",
                "iconUrl": "https://api.atlassian.com/.../priority",
            },
            "issuetype": {"name": "任务", "avatarId": 10318, "subtask": False},
            "project": {
                "id": "10033",
                "key": "DW",
                "name": "Datapel WMS",
                "avatarUrls": {"48x48": "https://api.atlassian.com/.../avatar"},
            },
            "parent": {"key": "DW-746", "fields": {"summary": "Epic"}},
            "resolution": None,
            "labels": ["connectify", "connectify-uplift"],
            "created": "2026-09-09T10:00:00.000+0000",
            "updated": "2026-09-11T19:57:00.000+0000",
        },
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"issues": [raw_issue], "isLast": True}),
            MockResponse(json_data={"count": 1}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_search_issues("project = DW", raw_fields=False))

    assert result["issues"] == [
        {
            "key": "DW-782",
            "summary": "[Connectify][6thman] Persist customer configuration",
            "status": "待办",
            "status_category": "To Do",
            "assignee": {
                "account_id": "712020:98fdf2ea-b760-410a-ac9e-43b4f4d5038a",
                "display_name": "jiarongling",
            },
            "priority": "P2 - High",
            "issue_type": "任务",
            "project_key": "DW",
            "labels": ["connectify", "connectify-uplift"],
            "parent_key": "DW-746",
            "resolution": None,
            "created": "2026-09-09T10:00:00.000+0000",
            "updated": "2026-09-11T19:57:00.000+0000",
        }
    ]
    # None of the URL/avatar/icon clutter that bloats a raw issue to
    # ~3-4 KB should survive into the summarized shape.
    assert "avatarUrls" not in json.dumps(result)
    assert "self" not in result["issues"][0]
    assert "expand" not in result["issues"][0]


def test_search_issues_summarizes_resolved_issue(monkeypatch):
    # The comprehensive fixture above only exercises resolution=None
    # (unresolved). _summarize_issue reads resolution.get("name") for the
    # resolved case, which a null-only fixture can never catch a
    # regression in (e.g. reading the wrong key, or always emitting null).
    raw_issue = {
        "key": "DW-785",
        "fields": {
            "summary": "Identify /api/dev consumers",
            "status": {"name": "Done", "statusCategory": {"name": "Done"}},
            "resolution": {"id": "10000", "name": "Fixed"},
        },
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"issues": [raw_issue], "isLast": True}),
            MockResponse(json_data={"count": 1}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_search_issues("project = DW", raw_fields=False))

    assert result["issues"][0]["resolution"] == "Fixed"


def test_search_issues_total_count_is_none_when_count_endpoint_fails(monkeypatch):
    # Approximate-count is only called when the first page has more
    # results beyond it (a nextPageToken) -- a final page's count is
    # exact for free, so this needs a page with one to actually reach
    # the count endpoint at all.
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(
                json_data={
                    "issues": [{"key": "ENG-1", "fields": {"summary": "ok"}}],
                    "nextPageToken": "next-token",
                }
            ),
            MockResponse(json_data={"errorMessages": ["bad jql"]}, status_code=400),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_search_issues("text ~ Connectify"))

    assert result["status"] == "success"
    assert result["total_count"] is None
    assert "approximate_total_count" not in result
    assert result["returned_count"] == 1


def _raw_issue_with_summary(key: str, summary_length: int):
    return {
        "key": key,
        "fields": {"summary": "x" * summary_length, "status": {"name": "To Do"}},
    }


def test_search_issues_retries_with_smaller_page_when_over_output_budget(monkeypatch):
    # 20 issues is the projected page at the default limit (50); 3 issues
    # is what the _RETRY_PAGE_SIZE (10) retry happens to return here.
    large_page = {
        "issues": [_raw_issue_with_summary(f"ENG-{i}", 200) for i in range(20)],
        "nextPageToken": "orig-next-token",
    }
    small_page = {
        "issues": [_raw_issue_with_summary(f"ENG-{i}", 200) for i in range(3)],
        "nextPageToken": "retry-next-token",
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=large_page),
            MockResponse(json_data=small_page),
            MockResponse(json_data={"count": 500}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    # Small enough that the 20-issue page overflows but the 3-issue retry
    # page fits.
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 1500)

    result = json.loads(jira.jira_search_issues("project = ENG"))

    assert result["status"] == "success"
    assert result["returned_count"] == 3
    assert result["total_count"] is None
    assert result["approximate_total_count"] == 500
    assert result["next_page_token"] == "retry-next-token"
    first_search_call = mock_request.call_args_list[1]
    retry_search_call = mock_request.call_args_list[2]
    assert retry_search_call.kwargs["params"]["maxResults"] == jira._RETRY_PAGE_SIZE
    # Both requests must use the SAME incoming next_page_token (absent
    # here -- the caller passed none), not Jira's nextPageToken from the
    # oversized first page: that token points past all 20 originally
    # fetched issues, so retrying with it would skip the ones dropped
    # here rather than actually returning a smaller, complete page.
    assert "nextPageToken" not in first_search_call.kwargs["params"]
    assert "nextPageToken" not in retry_search_call.kwargs["params"]


def test_search_issues_returns_bounded_error_when_minimal_page_still_too_big(
    monkeypatch,
):
    # One issue whose summary alone is bigger than the budget -- every
    # candidate size in _page_size_candidates (default limit=50 -> 50,
    # 10, 1) gets a page this oversized, so all three attempts must be
    # exhausted (no count call: fit is never reached). The budget (100)
    # is small enough to force the error message itself to be truncated,
    # but big enough to still hold a real (shortened) message -- the
    # fallback error response must itself respect the configured cap,
    # not just the search page it's reporting on.
    page = {
        "issues": [_raw_issue_with_summary("ENG-1", 50)],
        "nextPageToken": "token",
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=page),
            MockResponse(json_data=page),
            MockResponse(json_data=page),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 100)

    raw_response = jira.jira_search_issues("project = ENG")
    result = json.loads(raw_response)

    assert len(raw_response) <= 100
    assert result["status"] == "error"
    assert "output limit" in result["message"]
    assert mock_request.call_count == 4


def test_search_issues_bounded_error_degrades_to_minimal_envelope_below_overhead(
    monkeypatch,
):
    # A configured cap smaller than even the shortest possible error
    # envelope ({"status": "error"}, 19 chars) can't hold a "message"
    # key at all -- there's no valid JSON this tool could return that's
    # both under budget and carries explanatory text, so the best it can
    # do is the smallest valid envelope rather than crash or emit
    # invalid JSON.
    page = {
        "issues": [_raw_issue_with_summary("ENG-1", 50)],
        "nextPageToken": "token",
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=page),
            MockResponse(json_data=page),
            MockResponse(json_data=page),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 5)

    raw_response = jira.jira_search_issues("project = ENG")
    result = json.loads(raw_response)

    assert result == {"status": "error"}


def test_bounded_search_error_shrinks_further_when_escaping_inflates_the_slice():
    # A message containing a JSON-escapable character (a quote, here)
    # costs more than one output character per source character, so a
    # single budget-sized slice can land just past max_output_length --
    # this must retry with a smaller slice instead of giving up on any
    # message content the moment the first attempt overflows.
    message = 'bad query near "login bug" here'

    response = jira._bounded_search_error(message, 50)

    assert len(response) <= 50
    result = json.loads(response)
    assert result["status"] == "error"
    assert result["message"] == "bad query near "


def test_bounded_search_error_finds_the_largest_fitting_slice_under_heavy_escaping():
    # A message that's ALL JSON-escapable characters (each " costs 2
    # output chars) breaks a linear "shrink by exactly the overshoot"
    # correction: a single over-budget attempt's overshoot, subtracted
    # straight from the budget, overshoots past a smaller slice that
    # would actually have fit -- landing on budget<=0 and discarding
    # the message entirely even though e.g. a 5-quote slice fits
    # exactly. The response must still carry as much message content
    # as structurally fits, not degrade to the bare no-message envelope
    # just because the escape ratio isn't 1:1.
    message = '"' * 10

    response = jira._bounded_search_error(message, 44)

    assert len(response) <= 44
    result = json.loads(response)
    assert result["status"] == "error"
    assert result["message"] == '"' * 5


def test_search_issues_cursor_stuck_error_is_also_bounded(monkeypatch):
    # The pagination-cursor-stuck error is a second, independent _error
    # call site with the same unmeasured-against-the-cap gap the
    # minimal-page-overflow error had -- must be fixed the same way, not
    # just at the one call site a review happened to point at. The page is
    # stubbed to 129 chars so it fits the 130-char budget (the "does the
    # page fit" check passes and this error path is actually reached),
    # while the full cursor-stuck message (136 chars) doesn't, so the
    # response must be the truncated form instead. A real page with a
    # next token carries the continuation note and is always longer than
    # that message, so a real page cannot sit in the window between "the
    # page fits" and "the message fits".
    page = {"issues": [], "nextPageToken": "same-token"}
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=page),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 130)
    monkeypatch.setattr(jira, "_build_search_response", lambda *a, **k: "x" * 129)

    raw_response = jira.jira_search_issues(
        "project = ENG", next_page_token="same-token"
    )
    result = json.loads(raw_response)

    assert len(raw_response) <= 130
    assert result["status"] == "error"
    assert "did not advance" in result["message"]


def test_page_size_candidates_include_a_floor_below_a_small_limit():
    # A caller-requested limit at or below _RETRY_PAGE_SIZE must still
    # get a chance at an even smaller page instead of skipping straight
    # to "even at a minimal page size" without ever trying one.
    assert jira._page_size_candidates(3) == (3, 1)
    assert jira._page_size_candidates(jira._RETRY_PAGE_SIZE) == (
        jira._RETRY_PAGE_SIZE,
        1,
    )
    assert jira._page_size_candidates(50) == (50, jira._RETRY_PAGE_SIZE, 1)
    assert jira._page_size_candidates(1) == (1,)


def test_search_issues_tries_a_size_of_one_when_small_limit_overflows(monkeypatch):
    # limit=3 (below _RETRY_PAGE_SIZE) must still fall back to size=1
    # rather than erroring out after only the size-3 attempt.
    oversized_page = {
        "issues": [_raw_issue_with_summary("ENG-1", 200)],
        "nextPageToken": None,
    }
    fitting_page = {"issues": [{"key": "ENG-2", "fields": {"summary": "ok"}}]}
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=oversized_page),
            MockResponse(json_data=fitting_page),
            MockResponse(json_data={"count": 1}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 400)

    # raw_fields=False here: this test is about the size-1 fallback
    # path, not response shape, and the fixture below was sized to
    # overflow specifically under the compact projection's byte count.
    result = json.loads(
        jira.jira_search_issues("project = ENG", limit=3, raw_fields=False)
    )

    assert result["status"] == "success"
    assert result["returned_count"] == 1
    second_search_call = mock_request.call_args_list[2]
    assert second_search_call.kwargs["params"]["maxResults"] == 1


def test_search_issues_fails_on_non_advancing_pagination_cursor(monkeypatch):
    page = {
        "issues": [{"key": "ENG-1", "fields": {"summary": "ok"}}],
        "nextPageToken": "same-token",
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=page),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_search_issues("project = ENG", next_page_token="same-token")
    )

    assert result["status"] == "error"
    assert "did not advance" in result["message"]


def test_search_issues_skips_approximate_count_on_later_pages(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"issues": [], "isLast": True}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_search_issues("project = ENG", next_page_token="page-2-token")
    )

    assert result["status"] == "success"
    assert result["total_count"] is None
    assert "approximate_total_count" not in result
    # Only 2 calls total (sites + search) -- no approximate-count call.
    assert mock_request.call_count == 2


def test_search_issues_final_first_page_uses_exact_count_without_a_network_call(
    monkeypatch,
):
    # A first page with no nextPageToken is the complete result set --
    # len(issues) is already the exact count, so calling the advisory
    # approximate-count endpoint for it would be a pure wasted request.
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(
                json_data={
                    "issues": [
                        {"key": "ENG-1", "fields": {"summary": "a"}},
                        {"key": "ENG-2", "fields": {"summary": "b"}},
                    ]
                }
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_search_issues("project = ENG"))

    assert result["status"] == "success"
    assert result["total_count"] == 2
    assert "approximate_total_count" not in result
    assert result["returned_count"] == 2
    # Only 2 calls total (sites + search) -- no approximate-count call.
    assert mock_request.call_count == 2


def test_search_issues_exact_and_approximate_total_count_are_mutually_exclusive():
    # total_count and approximate_total_count must never both carry a
    # value on the same response -- an exact count and an estimate are
    # different precision guarantees, and collapsing them into one
    # field (or emitting both) would let a consumer read one value as
    # if it had the other's precision. Exercised directly against
    # _build_search_response rather than the full tool, since the tool
    # itself never has both a final-page exact count AND an
    # approximate-count result to pass in at the same time -- this
    # pins the contract at the one function that assembles the wire
    # payload, independent of which caller path reaches it.
    issues = [jira._summarize_issue({"key": "ENG-1", "fields": {"summary": "a"}})]

    exact_only = json.loads(
        jira._build_search_response(
            issues, total_count=1, next_token=None, limit=50, page_size=50
        )
    )
    assert exact_only["total_count"] == 1
    assert "approximate_total_count" not in exact_only

    approximate_only = json.loads(
        jira._build_search_response(
            issues,
            approximate_total_count=50,
            next_token="next-token",
            limit=50,
            page_size=50,
        )
    )
    assert approximate_only["total_count"] is None
    assert approximate_only["approximate_total_count"] == 50

    neither = json.loads(
        jira._build_search_response(
            issues, next_token="next-token", limit=50, page_size=50
        )
    )
    assert neither["total_count"] is None
    assert "approximate_total_count" not in neither


def test_search_issues_first_page_with_more_results_still_calls_approximate_count(
    monkeypatch,
):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(
                json_data={
                    "issues": [{"key": "ENG-1", "fields": {"summary": "a"}}],
                    "nextPageToken": "next-token",
                }
            ),
            MockResponse(json_data={"count": 42}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_search_issues("project = ENG"))

    assert result["total_count"] is None
    assert result["approximate_total_count"] == 42
    assert mock_request.call_count == 3


def test_search_issues_skips_approximate_count_when_no_headroom_left(monkeypatch):
    # The already-fitting page (without a count) is close enough to the
    # budget that even the smallest plausible total_count addition
    # wouldn't fit -- the count endpoint must not be called at all for
    # a result that's certain to be discarded.
    page = {
        "issues": [{"key": "ENG-1", "fields": {"summary": "a"}}],
        "nextPageToken": "next-token",
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=page),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    fitting_length = len(
        jira._build_search_response(
            [jira._summarize_issue(page["issues"][0])],
            next_token="next-token",
            limit=50,
            page_size=50,
        )
    )
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: fitting_length + 5)

    result = json.loads(jira.jira_search_issues("project = ENG", raw_fields=False))

    assert result["total_count"] is None
    assert "approximate_total_count" not in result
    # Only 2 calls total (sites + search) -- no approximate-count call.
    assert mock_request.call_count == 2


def test_search_issues_drops_total_count_and_reuses_fitting_response_on_overflow(
    monkeypatch, caplog
):
    # If the actual count value (an unusually large number of digits)
    # ends up bigger than the reserved headroom estimate, the response
    # actually returned must drop total_count -- and the log line must
    # report the same thing that was actually returned, not the value
    # that got discarded.
    page = {
        "issues": [{"key": "ENG-1", "fields": {"summary": "a"}}],
        "nextPageToken": "next-token",
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=page),
            MockResponse(json_data={"count": 10**29}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    fitting_length = len(
        jira._build_search_response(
            [jira._summarize_issue(page["issues"][0])],
            next_token="next-token",
            limit=50,
            page_size=50,
        )
    )
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: fitting_length + 25)

    with caplog.at_level(logging.INFO, logger="jira-mcp"):
        raw_result = jira.jira_search_issues("project = ENG", raw_fields=False)
    result = json.loads(raw_result)

    assert result["total_count"] is None
    assert "approximate_total_count" not in result
    assert mock_request.call_count == 3
    assert "exact_total=None" in caplog.text
    assert "approximate_total=None" in caplog.text
    # Dropping the count must not drop the continuation note: the note is
    # the signal that more pages exist, the count is only advisory.
    assert result["note"] == jira._continuation_note(
        returned_count=1, limit=50, page_size=50
    )
    assert len(raw_result) <= fitting_length + 25


# Wording fragments of the continuation note's structural sentences. The
# positive and the negative assertions share them, so rewording the note
# fails a test instead of silently turning a "not in" check into a vacuous
# one. Everything else is asserted through numbers and field names only,
# except one regression literal in the later-page test, which pins the old
# "this page is enough" sentence because that sentence is the regression.
_NOTE_SHRUNK = "shrunk from"
_NOTE_CAME_BACK = "Fewer issues came back"
_NOTE_STOP_EARLY = "stop early only if the issues fetched so far"


def _search_page(count: int, *, next_token: str | None, summary_length: int = 1):
    page: dict = {
        "issues": [
            _raw_issue_with_summary(f"ENG-{i}", summary_length) for i in range(count)
        ]
    }
    if next_token:
        page["nextPageToken"] = next_token
    return page


def test_continuation_note_for_a_full_page_says_how_much_was_returned():
    note = jira._continuation_note(
        returned_count=30, limit=30, page_size=30, approximate_total_count=177
    )

    assert "30 of ~177" in note
    assert "next_page_token" in note
    assert "truncated" in note
    # The page holds everything that was asked for, so stopping can be right,
    # but only if what has been fetched so far already answers the question.
    assert _NOTE_STOP_EARLY in note
    assert _NOTE_SHRUNK not in note
    assert _NOTE_CAME_BACK not in note


@pytest.mark.parametrize("approximate_total_count", [None, 0, 12, 30])
def test_continuation_note_ignores_an_estimate_not_above_the_returned_count(
    approximate_total_count,
):
    # The estimate can lag live data. One that is not above what this page
    # already returned, while a next page exists, contradicts itself, so
    # the note falls back to the count-free wording instead of printing
    # "30 of ~12".
    note = jira._continuation_note(
        returned_count=30,
        limit=30,
        page_size=30,
        approximate_total_count=approximate_total_count,
    )

    assert "~" not in note
    assert note == jira._continuation_note(returned_count=30, limit=30, page_size=30)


def test_continuation_note_says_the_tool_shrank_the_page_and_is_never_enough():
    note = jira._continuation_note(
        returned_count=10, limit=100, page_size=10, approximate_total_count=177
    )

    assert f"{_NOTE_SHRUNK} 100 to 10" in note
    assert _NOTE_CAME_BACK not in note
    # 10 of the 100 requested: stopping here is the failure #2829 is about.
    assert _NOTE_STOP_EARLY not in note
    assert "next_page_token" in note


def test_continuation_note_says_fewer_came_back_and_is_never_enough():
    note = jira._continuation_note(
        returned_count=3, limit=50, page_size=50, approximate_total_count=177
    )

    assert _NOTE_CAME_BACK in note
    assert "(3 of 50)" in note
    assert _NOTE_SHRUNK not in note
    assert _NOTE_STOP_EARLY not in note


def test_continuation_note_gives_both_reasons_when_both_apply():
    note = jira._continuation_note(
        returned_count=7, limit=100, page_size=10, approximate_total_count=177
    )

    assert f"{_NOTE_SHRUNK} 100 to 10" in note
    assert _NOTE_CAME_BACK in note
    assert "(7 of 10)" in note
    assert _NOTE_STOP_EARLY not in note


def test_continuation_note_for_an_empty_page_with_a_token_is_never_enough():
    note = jira._continuation_note(returned_count=0, limit=50, page_size=50)

    assert "(0 of 50)" in note
    assert _NOTE_STOP_EARLY not in note


def test_build_search_response_builds_the_note_from_the_count_it_carries():
    issues = [jira._summarize_issue({"key": "ENG-1", "fields": {"summary": "a"}})]

    response = json.loads(
        jira._build_search_response(
            issues,
            approximate_total_count=50,
            next_token="next-token",
            limit=50,
            page_size=50,
        )
    )

    assert response["approximate_total_count"] == 50
    assert response["note"] == jira._continuation_note(
        returned_count=1, limit=50, page_size=50, approximate_total_count=50
    )


def test_search_issues_first_page_carries_the_continuation_note(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=_search_page(30, next_token="next-token")),
            MockResponse(json_data={"count": 177}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_search_issues("project = ENG", limit=30, raw_fields=False)
    )

    assert result["note"] == jira._continuation_note(
        returned_count=30, limit=30, page_size=30, approximate_total_count=177
    )
    # The note sits ahead of the issues array, so a downstream length cut
    # takes issues first and the continuation signal survives.
    keys = list(result)
    assert keys.index("note") < keys.index("issues")


def test_search_issues_later_page_carries_a_count_free_note(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=_search_page(30, next_token="page-3-token")),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_search_issues(
            "project = ENG", limit=30, next_page_token="page-2-token", raw_fields=False
        )
    )

    note = result["note"]
    assert note == jira._continuation_note(returned_count=30, limit=30, page_size=30)
    # A later page holds results past the first ones, so the note must not
    # tell the model that this page alone is enough (review of #2841). The
    # old wording is pinned literally on purpose: it is the regression.
    assert _NOTE_STOP_EARLY in note
    assert "this page is enough" not in note


def test_search_issues_note_says_when_the_page_was_shrunk_to_fit_the_output_limit(
    monkeypatch,
):
    large_page = _search_page(20, next_token="orig-token", summary_length=200)
    small_page = _search_page(10, next_token="retry-token", summary_length=200)
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=large_page),
            MockResponse(json_data=small_page),
            MockResponse(json_data={"count": 500}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    # Calibrated against the page that is expected to be returned, so the
    # 20-issue page overflows while the 10-issue page (note and count
    # included) fits.
    small_length = len(
        jira._build_search_response(
            [jira._summarize_issue(i) for i in small_page["issues"]],
            approximate_total_count=500,
            next_token="retry-token",
            limit=50,
            page_size=10,
        )
    )
    budget = small_length + 20
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: budget)

    raw_result = jira.jira_search_issues("project = ENG", raw_fields=False)
    result = json.loads(raw_result)

    assert result["returned_count"] == 10
    assert result["note"] == jira._continuation_note(
        returned_count=10, limit=50, page_size=10, approximate_total_count=500
    )
    assert len(raw_result) <= budget


def test_search_issues_counts_the_note_against_the_output_budget(monkeypatch):
    page = _search_page(5, next_token="orig-token")
    retry_page = _search_page(2, next_token="retry-token")
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=page),
            MockResponse(json_data=retry_page),
            MockResponse(json_data={"count": 99}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    with_note = jira._build_search_response(
        [jira._summarize_issue(i) for i in page["issues"]],
        next_token="orig-token",
        limit=50,
        page_size=50,
    )
    without_note = json.loads(with_note)
    without_note.pop("note")
    budget = len(with_note) - 1
    # The premise of this test: the 5-issue page fits the budget only if the
    # note is left out of the measurement.
    assert len(json.dumps(without_note, ensure_ascii=False)) <= budget
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: budget)

    raw_result = jira.jira_search_issues("project = ENG", raw_fields=False)
    result = json.loads(raw_result)

    # The note is what tipped the 5-issue page over the budget, so the
    # search was refetched at the next smaller size.
    assert result["returned_count"] == 2
    assert result["next_page_token"] == "retry-token"
    retry_call = mock_request.call_args_list[2]
    assert retry_call.kwargs["params"]["maxResults"] == jira._RETRY_PAGE_SIZE
    assert len(raw_result) <= budget


def test_search_issues_note_says_when_fewer_issues_came_back_than_requested(
    monkeypatch,
):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=_search_page(3, next_token="next-token")),
            MockResponse(json_data={"count": 177}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_search_issues("project = ENG", raw_fields=False))

    # Nothing was shrunk by the tool here (page_size == limit), so the note
    # must not say it was.
    assert result["note"] == jira._continuation_note(
        returned_count=3, limit=50, page_size=50, approximate_total_count=177
    )


@pytest.mark.parametrize("next_page_token", ["", "page-2-token"])
def test_search_issues_final_page_has_no_note(monkeypatch, next_page_token):
    # A first page that is also the last, and a later page that is the
    # last: neither has anything left to continue to.
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=_search_page(2, next_token=None)),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_search_issues(
            "project = ENG", next_page_token=next_page_token, raw_fields=False
        )
    )

    assert result["truncated"] is False
    assert "note" not in result


def test_search_issues_raw_fields_returns_the_unslimmed_jira_shape(monkeypatch):
    # An existing integration written against the pre-projection schema
    # (issue["fields"]["status"]["id"], etc.) can opt back into it
    # instead of the compact projection.
    raw_issue = {
        "key": "ENG-1",
        "fields": {
            "summary": "ok",
            "status": {"id": "3", "name": "In Progress"},
            "assignee": {"accountId": "u1", "emailAddress": "a@example.com"},
            "project": {"id": "10", "name": "Engineering"},
        },
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"issues": [raw_issue]}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_search_issues("project = ENG", raw_fields=True))

    assert result["issues"] == [raw_issue]
    assert result["issues"][0]["fields"]["status"]["id"] == "3"
    assert result["issues"][0]["fields"]["assignee"]["emailAddress"] == "a@example.com"


def test_search_issues_default_now_returns_the_raw_jira_shape(monkeypatch):
    # raw_fields defaults to True: an existing caller that never passes
    # this parameter must keep getting the same nested shape this tool
    # has always returned (Finding B -- flipping the default to the
    # compact projection would have silently broken every unchanged
    # caller reading issue["fields"][...]).
    raw_issue = {
        "key": "ENG-1",
        "fields": {
            "summary": "ok",
            "status": {"id": "3", "name": "In Progress"},
        },
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"issues": [raw_issue]}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_search_issues("project = ENG"))

    assert result["issues"] == [raw_issue]


def test_search_issues_raw_fields_false_returns_the_compact_projection(monkeypatch):
    # Explicitly opting into the smaller projection recommended for new
    # integrations still works the same way it did when it was the
    # default.
    raw_issue = {
        "key": "ENG-1",
        "fields": {
            "summary": "ok",
            "status": {"id": "3", "name": "In Progress"},
        },
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"issues": [raw_issue]}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_search_issues("project = ENG", raw_fields=False))

    assert result["issues"] == [
        {
            "key": "ENG-1",
            "summary": "ok",
            "status": "In Progress",
            "status_category": None,
            "assignee": None,
            "priority": None,
            "issue_type": None,
            "project_key": None,
            "labels": [],
            "parent_key": None,
            "resolution": None,
            "created": None,
            "updated": None,
        }
    ]


def test_approximate_count_warns_on_non_integer_count(monkeypatch, caplog):
    mock_request = Mock(
        side_effect=[MockResponse(json_data={"count": "12"})],
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    with caplog.at_level(logging.WARNING, logger="jira-mcp"):
        result = jira._approximate_count("site-a", "project = ENG")

    assert result is None
    assert "non-integer" in caplog.text


def test_approximate_count_treats_bool_count_as_non_integer(monkeypatch, caplog):
    # bool is a subclass of int in Python -- a "count": true shape
    # anomaly must not be silently accepted as if it were a real count.
    mock_request = Mock(side_effect=[MockResponse(json_data={"count": True})])
    monkeypatch.setattr(jira.requests, "request", mock_request)

    with caplog.at_level(logging.WARNING, logger="jira-mcp"):
        result = jira._approximate_count("site-a", "project = ENG")

    assert result is None
    assert "non-integer" in caplog.text


def test_fetch_and_summarize_page_raises_on_non_list_issues(monkeypatch):
    mock_request = Mock(side_effect=[MockResponse(json_data={"issues": "not-a-list"})])
    monkeypatch.setattr(jira.requests, "request", mock_request)

    with pytest.raises(RuntimeError, match="Unexpected 'issues' shape"):
        jira._fetch_and_summarize_page("site-a", "project = ENG", 50, "")


def test_summarize_issue_tolerates_malformed_nested_fields():
    # A single issue with a malformed nested field (e.g. a misconfigured
    # custom field reshaping "assignee" to a string) must degrade
    # gracefully instead of raising AttributeError and failing the
    # entire page over one bad issue.
    raw_issue = {
        "key": "ENG-1",
        "fields": {
            "summary": "ok",
            "assignee": "not-a-dict",
            "status": ["not", "a", "dict"],
            "priority": 42,
        },
    }
    result = jira._summarize_issue(raw_issue)
    assert result["key"] == "ENG-1"
    assert result["assignee"] is None
    assert result["status"] is None
    assert result["priority"] is None


def test_summarize_issue_tolerates_a_non_list_labels_field():
    # Every other nested field goes through an _as_dict-style guard;
    # labels must degrade the same way instead of propagating a
    # malformed non-list value straight through.
    raw_issue = {"key": "ENG-1", "fields": {"summary": "ok", "labels": "not-a-list"}}
    result = jira._summarize_issue(raw_issue)
    assert result["labels"] == []


def test_summarize_issue_reports_present_for_a_redacted_assignee():
    # A permission-redacted assignee comes back from Jira as a present-
    # but-empty {}, not absent -- _summarize_issue (jira_search_issues)
    # must report that the same way _summarize_full_issue
    # (jira_get_issue) already does via _summarize_person, not collapse
    # it into the same None used for a genuinely unassigned issue.
    raw_issue = {"key": "ENG-1", "fields": {"summary": "ok", "assignee": {}}}
    result = jira._summarize_issue(raw_issue)
    assert result["assignee"] == {"account_id": None, "display_name": None}


def test_summarize_full_issue_tolerates_a_non_list_labels_field():
    # _summarize_full_issue's labels used to be `fields.get("labels") or
    # []`, which only substitutes [] for a FALSY value -- a truthy
    # non-list value (e.g. a malformed/proxied "labels": "urgent")
    # would pass straight through unfiltered instead of degrading the
    # same way the pre-existing _summarize_issue already does.
    raw_issue = {
        "id": "1",
        "key": "ENG-1",
        "fields": {"summary": "ok", "labels": "not-a-list"},
    }
    result = jira._summarize_full_issue(raw_issue)
    assert result["labels"] == []


def test_summarize_person_degrades_to_none_for_a_non_dict_value():
    # A non-dict, non-None value (e.g. a misconfigured custom field
    # reshaping this to a string) is neither "genuinely absent" nor a
    # real (if redacted) person object -- must degrade to None like
    # every other malformed nested field in this module, not fabricate
    # a {account_id: None, display_name: None} shape for data that was
    # never a person object at all.
    assert jira._summarize_person("not-a-dict") is None
    assert jira._summarize_person(None) is None
    assert jira._summarize_person({}) == {"account_id": None, "display_name": None}


def test_approximate_count_warns_on_non_dict_response(monkeypatch, caplog):
    # A proxy/gateway reshaping the WHOLE response body (not just the
    # count field) to a non-dict must not degrade to total_count=None
    # with zero log signal.
    mock_request = Mock(side_effect=[MockResponse(json_data=["not", "a", "dict"])])
    monkeypatch.setattr(jira.requests, "request", mock_request)

    with caplog.at_level(logging.WARNING, logger="jira-mcp"):
        result = jira._approximate_count("site-a", "project = ENG")

    assert result is None
    assert "unexpected" in caplog.text.lower()


def test_search_issues_fallback_attempts_use_a_shorter_bounded_timeout(monkeypatch):
    # The first attempt (at the caller's requested size) should keep the
    # normal timeout/retry settings; only later fallback attempts get
    # the shorter, no-retry budget, so a rate-limited Jira endpoint can't
    # stack a full 429 retry-sleep across every one of up to 3 attempts.
    large_page = {
        "issues": [_raw_issue_with_summary(f"ENG-{i}", 200) for i in range(20)],
        "nextPageToken": "orig-next-token",
    }
    small_page = {"issues": [{"key": "ENG-1", "fields": {"summary": "ok"}}]}
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=large_page),
            MockResponse(json_data=small_page),
            MockResponse(json_data={"count": 1}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 1500)

    jira.jira_search_issues("project = ENG")

    first_search_call = mock_request.call_args_list[1]
    fallback_search_call = mock_request.call_args_list[2]
    assert first_search_call.kwargs["timeout"] == jira.DEFAULT_TIMEOUT_SECONDS
    assert fallback_search_call.kwargs["timeout"] == (
        jira._FALLBACK_ATTEMPT_TIMEOUT_SECONDS
    )


_SENTINEL_JQL = 'text ~ "super-secret-customer-name@example.com"'


def test_search_issues_success_log_omits_raw_jql(monkeypatch, caplog):
    # A final first page (no nextPageToken) has an exact count for free
    # (len(issues)) and never calls the approximate-count endpoint.
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"issues": [], "isLast": True}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    with caplog.at_level(logging.INFO, logger="jira-mcp"):
        jira.jira_search_issues(_SENTINEL_JQL)

    assert "super-secret-customer-name" not in caplog.text


def test_search_issues_count_failure_warning_omits_raw_jql(monkeypatch, caplog):
    # Approximate-count is only called for a first page that has MORE
    # results beyond it (a nextPageToken) -- a final first page's count
    # is exact for free and never calls the endpoint at all.
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(
                json_data={
                    "issues": [{"key": "ENG-1", "fields": {"summary": "ok"}}],
                    "nextPageToken": "next-token",
                }
            ),
            MockResponse(json_data={"errorMessages": [_SENTINEL_JQL]}, status_code=400),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    with caplog.at_level(logging.WARNING, logger="jira-mcp"):
        jira.jira_search_issues(_SENTINEL_JQL)

    assert "super-secret-customer-name" not in caplog.text


def test_search_issues_error_log_omits_raw_jql(monkeypatch, caplog):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"errorMessages": [_SENTINEL_JQL]}, status_code=400),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    with caplog.at_level(logging.ERROR, logger="jira-mcp"):
        jira.jira_search_issues(_SENTINEL_JQL)

    assert "super-secret-customer-name" not in caplog.text


def test_search_issues_bounded_error_redacts_credential_shaped_text_once(
    monkeypatch,
):
    # _bounded_search_error's binary search calls _error() on many
    # different slices of the same message; redaction must happen
    # exactly once, before the search starts, not per-slice (which
    # would keep re-masking an already-masked substring shorter on
    # every attempt and break the search's fitting logic). A tiny
    # max_output_length forces the search to actually slice the
    # (already redacted) message rather than returning it whole.
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            requests.exceptions.ConnectionError(
                "Authorization: Bearer sk-abc123XYZ while searching"
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 60)

    result = json.loads(jira.jira_search_issues("project = ENG"))

    assert result["status"] == "error"
    assert "sk-abc123XYZ" not in result["message"]
    assert len(json.dumps(result)) <= 60


def test_search_issues_setup_error_logs_full_detail(monkeypatch, caplog):
    # A failure before the search ever touches jql (no accessible Jira
    # sites here) carries no caller-controlled JQL content, so unlike
    # the search-phase error path above, it must log the full exception
    # detail -- the same way every other tool in this file does -- not
    # be reduced to just the exception type name.
    monkeypatch.setattr(
        jira.requests, "request", Mock(return_value=MockResponse(json_data=[]))
    )

    with caplog.at_level(logging.ERROR, logger="jira-mcp"):
        jira.jira_search_issues("project = ENG")

    assert "No accessible Jira sites" in caplog.text


def test_approximate_count_uses_a_short_no_retry_timeout(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data={"count": 3}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = jira._approximate_count("site-a", "project = ENG")

    assert result == 3
    count_call = mock_request.call_args_list[0]
    assert count_call.kwargs["timeout"] == jira._APPROXIMATE_COUNT_TIMEOUT_SECONDS


def test_approximate_count_does_not_retry_on_429(monkeypatch):
    sleep_calls = []
    monkeypatch.setattr(jira.time, "sleep", lambda s: sleep_calls.append(s))
    mock_request = Mock(
        return_value=MockResponse(status_code=429, headers={"Retry-After": "1"})
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = jira._approximate_count("site-a", "project = ENG")

    assert result is None
    assert sleep_calls == []
    assert mock_request.call_count == 1


def test_get_issue_returns_issue(monkeypatch):
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data={"key": "ENG-1", "fields": {"summary": "Bug"}}),
            ]
        ),
    )

    result = json.loads(jira.jira_get_issue("ENG-1"))

    assert result["status"] == "success"
    assert result["issue"]["key"] == "ENG-1"


def test_get_issue_redacts_credential_shaped_text_from_a_connection_error(
    monkeypatch, caplog
):
    # A low-level connection error's str() isn't under this module's
    # control and can embed request details (the Authorization header
    # _headers() sets on every request) -- both the returned message
    # and the log line must have that redacted, not just avoid logging
    # it outright the way the JQL-content redaction on the search path
    # does.
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            requests.exceptions.ConnectionError(
                "Failed to establish a new connection: "
                "Authorization: Bearer sk-abc123XYZ"
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    with caplog.at_level(logging.ERROR, logger="jira-mcp"):
        result = json.loads(jira.jira_get_issue("ENG-1"))

    assert result["status"] == "error"
    assert "sk-abc123XYZ" not in result["message"]
    assert "sk-abc123XYZ" not in caplog.text
    assert "***3XYZ" in result["message"]


def test_get_issue_raw_fields_returns_the_unflattened_jira_shape(monkeypatch):
    # raw_fields restores access to the pre-summarization "issue.fields"
    # nesting (e.g. status.id, not just the summary's flattened
    # status_category name) for an existing integration written against
    # the old raw shape, or a nested sub-field the summary never exposed.
    raw_issue = {
        "id": "1",
        "key": "ENG-1",
        "fields": {
            "summary": "Bug",
            "status": {"id": "10004", "name": "In Progress"},
        },
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    result = json.loads(jira.jira_get_issue("ENG-1", raw_fields=True))

    assert result["status"] == "success"
    assert result["issue"]["fields"]["status"]["id"] == "10004"
    assert result["issue"]["fields"]["summary"] == "Bug"
    # The summarized-mode-only extras don't apply in raw mode.
    assert "extra_field_values" not in result
    assert "description_truncated" not in result


def test_get_issue_raw_fields_still_fetches_requested_extra_fields(monkeypatch):
    # extra_fields still controls which fields Jira is asked for in raw
    # mode -- it just skips the summarized path's separate
    # extra_field_values envelope, since the raw "fields" object already
    # contains everything requested.
    raw_issue = {
        "id": "1",
        "key": "ENG-1",
        "fields": {"summary": "Bug", "customfield_10099": "custom value"},
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=raw_issue),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_get_issue("ENG-1", extra_fields="customfield_10099", raw_fields=True)
    )

    assert result["issue"]["fields"]["customfield_10099"] == "custom value"
    issue_call = mock_request.call_args_list[1]
    assert "customfield_10099" in issue_call.kwargs["params"]["fields"]


def test_get_issue_raw_fields_bounds_an_oversized_response(monkeypatch):
    # Same output-cap guarantee as the summarized path, just via
    # success_with_capped_dict directly on the raw payload instead of
    # the summary's own bounding machinery.
    raw_issue = {
        "id": "1",
        "key": "ENG-1",
        "fields": {
            "summary": "Bug",
            "issuelinks": [{"outwardIssue": {"key": f"ENG-{i}"}} for i in range(500)],
        },
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 2000)
    monkeypatch.setattr(jira_mcp_utils, "get_tool_max_output_length", lambda: 2000)

    raw_response = jira.jira_get_issue("ENG-1", raw_fields=True)
    result = json.loads(raw_response)

    assert len(raw_response) <= 2000
    assert result["status"] == "success"
    assert result["truncated"] is True


def test_get_issue_flattens_description_and_surfaces_dependencies(monkeypatch):
    # This fixture's ADF-shaped description is a defensive-path test,
    # not a claim about what this tool's actual v2 request returns in
    # production: _issue_path hardcodes /rest/api/2/..., and per
    # Atlassian's own migration docs, only v3 returns ADF objects by
    # default -- v2 returns wiki-markup strings (the plain-string branch
    # _flatten_adf already handles). Kept as a real self URL, not a v3
    # one, so this fixture doesn't contradict which endpoint is called.
    raw_issue = {
        "expand": "renderedFields,names,schema,operations,editmeta,changelog",
        "id": "34280",
        "self": "https://api.atlassian.com/ex/jira/site-a/rest/api/2/issue/34280",
        "key": "DW-782",
        "fields": {
            "summary": "[Connectify][6thman] Persist customer configuration",
            "description": {
                "type": "doc",
                "version": 1,
                "content": [
                    {
                        "type": "paragraph",
                        "content": [
                            {"type": "text", "text": "ECS task replacement wipes"},
                            {"type": "hardBreak"},
                            {"type": "text", "text": "the persisted config."},
                        ],
                    }
                ],
            },
            "status": {"name": "待办", "statusCategory": {"name": "To Do"}},
            "assignee": {
                "accountId": "712020:98fdf2ea",
                "displayName": "jiarongling",
                "avatarUrls": {"48x48": "https://secure.gravatar.com/avatar/..."},
            },
            "reporter": {"accountId": "u2", "displayName": "Pete Rocke"},
            "creator": {"accountId": "u2", "displayName": "Pete Rocke"},
            "priority": {"name": "P2 - High"},
            "issuetype": {"name": "任务"},
            "project": {"key": "DW", "name": "Datapel WMS"},
            "parent": {"key": "DW-746"},
            "resolution": None,
            "labels": ["connectify"],
            "components": [{"name": "Connectify"}],
            "fixVersions": [{"name": "2026.09"}],
            "duedate": "2026-11-27",
            "created": "2026-09-09T10:00:00.000+0000",
            "updated": "2026-09-11T19:57:00.000+0000",
            "issuelinks": [
                {
                    "type": {"inward": "is blocked by", "outward": "blocks"},
                    "outwardIssue": {
                        "key": "DW-747",
                        "fields": {
                            "summary": "Confirm config API auth",
                            "status": {"name": "In Progress"},
                        },
                    },
                }
            ],
            "subtasks": [
                {
                    "key": "DW-786",
                    "fields": {
                        "summary": "Secure /api/dev",
                        "status": {"name": "In Progress"},
                    },
                }
            ],
        },
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    result = json.loads(jira.jira_get_issue("DW-782"))

    issue = result["issue"]
    assert issue["id"] == "34280"
    assert issue["description"] == "ECS task replacement wipes\nthe persisted config."
    assert issue["assignee"] == {
        "account_id": "712020:98fdf2ea",
        "display_name": "jiarongling",
    }
    assert issue["components"] == ["Connectify"]
    assert issue["fix_versions"] == ["2026.09"]
    assert issue["due_date"] == "2026-11-27"
    assert issue["issue_links"] == [
        {
            "relationship": "blocks",
            "issue_key": "DW-747",
            "summary": "Confirm config API auth",
            "status": "In Progress",
        }
    ]
    assert issue["subtasks"] == [
        {
            "issue_key": "DW-786",
            "summary": "Secure /api/dev",
            "status": "In Progress",
        }
    ]
    assert "avatarUrls" not in json.dumps(result)
    assert "self" not in issue
    assert "expand" not in issue


def test_get_issue_truncates_an_oversized_description(monkeypatch):
    long_description = {
        "type": "doc",
        "version": 1,
        "content": [
            {
                "type": "paragraph",
                "content": [
                    {
                        "type": "text",
                        "text": "x" * (jira._ISSUE_DESCRIPTION_MAX_CHARS + 500),
                    }
                ],
            }
        ],
    }
    raw_issue = {
        "key": "ENG-1",
        "fields": {"summary": "big", "description": long_description},
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    result = json.loads(jira.jira_get_issue("ENG-1"))

    assert result["description_truncated"] is True
    assert len(
        result["issue"]["description"]
    ) <= jira._ISSUE_DESCRIPTION_MAX_CHARS + len("... [truncated]")
    # The response as a whole must still be valid, parseable JSON --
    # json.loads above already proves that, but assert it isn't merely
    # accidentally small enough to dodge the real framework cap too.
    assert len(json.dumps(result)) < jira._ISSUE_DESCRIPTION_MAX_CHARS + 1000


def test_get_issue_falls_back_to_capped_dict_when_still_too_big(monkeypatch):
    # Even with description capped, an issue with many dependencies can
    # still overflow a sufficiently small configured budget -- this must
    # degrade to success_with_capped_dict's shrink-until-bounded output
    # rather than return invalid (cut-mid-JSON) text.
    raw_issue = {
        "key": "ENG-1",
        "fields": {
            "summary": "many deps",
            "issuelinks": [
                {
                    "type": {"outward": "blocks"},
                    "outwardIssue": {
                        "key": f"ENG-{i}",
                        "fields": {"summary": "x" * 200, "status": {"name": "Open"}},
                    },
                }
                for i in range(50)
            ],
        },
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )
    # jira.py's own budget check (which decides whether to fall back to
    # success_with_capped_dict at all) and success_with_capped_dict's
    # internal budget check are two independent `from ... import
    # get_tool_max_output_length` bindings (one in jira.py, one in
    # mcp/utils.py) -- both read the same real env var in production, so
    # both must be patched together here to reproduce that.
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 2000)
    monkeypatch.setattr(jira_mcp_utils, "get_tool_max_output_length", lambda: 2000)

    raw_response = jira.jira_get_issue("ENG-1")
    result = json.loads(raw_response)

    assert len(raw_response) <= 2000
    assert result["status"] == "success"
    assert result.get("truncated") is True


def test_get_issue_extra_fields_returns_raw_custom_field_values(monkeypatch):
    raw_issue = {
        "key": "ENG-1",
        "fields": {
            "summary": "ok",
            "customfield_10010": "Sprint 42",
            "customfield_10020": 8,
        },
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=raw_issue),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_get_issue("ENG-1", extra_fields="customfield_10010,customfield_10020")
    )

    assert result["extra_field_values"] == {
        "customfield_10010": "Sprint 42",
        "customfield_10020": 8,
    }
    assert "extra_field_values" not in result["issue"]
    issue_call = mock_request.call_args_list[1]
    assert issue_call.kwargs["params"]["fields"] == (
        f"{jira._GET_ISSUE_FIELDS},customfield_10010,customfield_10020,"
        f"{jira._GET_ISSUE_CUSTOM_FIELDS_SELECTOR}"
    )


def test_get_issue_extra_fields_ignores_a_name_already_in_the_default_set(monkeypatch):
    # duedate is already fetched/summarized by default -- naming it in
    # extra_fields must not re-fetch, re-cap, or duplicate it under
    # extra_field_values.
    raw_issue = {
        "key": "ENG-1",
        "fields": {"summary": "ok", "duedate": "2026-01-01"},
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=raw_issue),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_get_issue("ENG-1", extra_fields="duedate"))

    assert result["issue"]["due_date"] == "2026-01-01"
    assert "extra_field_values" not in result
    issue_call = mock_request.call_args_list[1]
    assert issue_call.kwargs["params"]["fields"] == (
        f"{jira._GET_ISSUE_FIELDS},{jira._GET_ISSUE_CUSTOM_FIELDS_SELECTOR}"
    )


def test_get_issue_extra_fields_ignores_a_default_name_regardless_of_case(
    monkeypatch,
):
    # "Summary" (capitalized) names the same field as the default
    # "summary" -- case-insensitively recognizing it as already-visible
    # matters twice over: it must not be re-fetched from Jira (wasting
    # part of the extra-fields budget), and it must not show up in
    # extra_field_values as a spurious null just because Jira's own
    # response doesn't echo back that exact casing.
    raw_issue = {"key": "ENG-1", "fields": {"summary": "ok"}}
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=raw_issue),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_get_issue("ENG-1", extra_fields="Summary"))

    assert "extra_field_values" not in result
    issue_call = mock_request.call_args_list[1]
    assert issue_call.kwargs["params"]["fields"] == (
        f"{jira._GET_ISSUE_FIELDS},{jira._GET_ISSUE_CUSTOM_FIELDS_SELECTOR}"
    )


def test_get_issue_extra_fields_ignores_fixversions_default_field(monkeypatch):
    # _GET_ISSUE_FIELDS' one mixed-case default field id ("fixVersions")
    # is a regression-prone special case for the case-insensitive dedup:
    # comparing an always-lowercased caller name against a NOT-
    # lowercased default set would never match this field regardless of
    # the caller's own casing, silently re-fetching and duplicating it
    # under extra_field_values.
    raw_issue = {
        "key": "ENG-1",
        "fields": {"summary": "ok", "fixVersions": [{"name": "v1.0"}]},
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=raw_issue),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_get_issue("ENG-1", extra_fields="fixVersions"))

    assert result["issue"]["fix_versions"] == ["v1.0"]
    assert "extra_field_values" not in result
    issue_call = mock_request.call_args_list[1]
    assert issue_call.kwargs["params"]["fields"] == (
        f"{jira._GET_ISSUE_FIELDS},{jira._GET_ISSUE_CUSTOM_FIELDS_SELECTOR}"
    )


def test_get_issue_extra_fields_deduplicates_repeated_names(monkeypatch):
    # "a,a,b" must not charge the aggregate budget for "a" twice --
    # doing so could starve a later distinct field's share for no
    # reason, since the caller only ever gets one "a" entry back
    # regardless of how many times it was named.
    raw_issue = {
        "key": "ENG-1",
        "fields": {"summary": "ok", "customfield_a": "value-a"},
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=raw_issue),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_get_issue("ENG-1", extra_fields="customfield_a,customfield_a")
    )

    assert result["extra_field_values"] == {"customfield_a": "value-a"}
    issue_call = mock_request.call_args_list[1]
    assert issue_call.kwargs["params"]["fields"] == (
        f"{jira._GET_ISSUE_FIELDS},customfield_a,"
        f"{jira._GET_ISSUE_CUSTOM_FIELDS_SELECTOR}"
    )


def test_get_issue_bounds_the_aggregate_extra_field_values_size(monkeypatch):
    # Two custom fields each individually under _ISSUE_DESCRIPTION_MAX_
    # CHARS can still combine to exceed the output budget -- an entirely
    # ordinary multi-field request, not a pathological one. Without an
    # aggregate cap, extra_field_values (passed as a protected top-level
    # extra, immune to success_with_capped_dict's gradual shrinking)
    # would push the whole response past budget and get dropped
    # entirely by the extreme fallback -- reporting success with no
    # sign the requested fields were ever there.
    #
    # Pinned to a specific max_output_length (both bindings -- jira.py's
    # own and the one success_with_capped_dict reads from utils.py --
    # since they're separate imports) rather than relying on whatever
    # get_tool_max_output_length() resolves to from the ambient
    # environment: this test's assertion bound is calibrated against
    # remaining_budget's exact value (max_output_length // 2), so an
    # unpinned/differently-configured cap could silently make it
    # exercise a different code path (or fail outright) without
    # actually catching a regression. 60_000 keeps remaining_budget at
    # exactly _ISSUE_DESCRIPTION_MAX_CHARS (30_000), matching this
    # test's existing assertion bound.
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 60_000)
    monkeypatch.setattr(jira_mcp_utils, "get_tool_max_output_length", lambda: 60_000)
    near_cap_value = "x" * (jira._ISSUE_DESCRIPTION_MAX_CHARS - 100)
    raw_issue = {
        "key": "ENG-1",
        "fields": {
            "summary": "ok",
            "customfield_a": near_cap_value,
            "customfield_b": near_cap_value,
        },
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    raw_response = jira.jira_get_issue(
        "ENG-1", extra_fields="customfield_a,customfield_b"
    )
    result = json.loads(raw_response)

    assert result["status"] == "success"
    assert "extra_field_values" in result
    assert result["extra_field_values_truncated"] is True
    total_extra_size = len(json.dumps(result["extra_field_values"]))
    assert total_extra_size <= jira._ISSUE_DESCRIPTION_MAX_CHARS + 1000


def test_get_issue_extra_field_values_stays_within_a_small_configured_cap(
    monkeypatch,
):
    # A configured max_output_length well under 60_000 (the point below
    # which an earlier version's aggregate-budget floor exceeded the
    # ENTIRE cap) must not make extra_field_values -- or
    # description_truncated alongside it -- vanish. Since
    # extra_field_values is a protected top-level extra that
    # success_with_capped_dict can't gradually shrink, an oversized
    # aggregate budget here forces that helper's last-resort
    # with_extras=False fallback, which drops every extra at once and
    # reports a plain "success" with no sign any of them were ever
    # requested -- the regression this test guards against.
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 2000)
    monkeypatch.setattr(jira_mcp_utils, "get_tool_max_output_length", lambda: 2000)
    raw_issue = {
        "id": "1",
        "key": "ENG-1",
        "fields": {"summary": "ok", "customfield_big": "x" * 25000},
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    result = json.loads(jira.jira_get_issue("ENG-1", extra_fields="customfield_big"))

    assert result["status"] == "success"
    assert len(json.dumps(result)) <= 2000
    assert "extra_field_values" in result
    assert "description_truncated" in result
    assert result["extra_field_values_truncated"] is True


def test_get_issue_description_truncated_reflects_the_field_being_dropped(
    monkeypatch,
):
    # description_truncated is set from the fixed _ISSUE_DESCRIPTION_MAX_
    # CHARS cap BEFORE success_with_capped_dict runs its own shrink
    # phases on `issue` -- phase-2 key-dropping (or the last-resort
    # fallback) can remove "description" from `issue` entirely to make
    # room for a large protected extra_field_values, while that earlier
    # flag still says false. A caller trusting description_truncated
    # would wrongly conclude the (actually missing) description was
    # short enough to return in full.
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 500)
    monkeypatch.setattr(jira_mcp_utils, "get_tool_max_output_length", lambda: 500)
    raw_issue = {
        "id": "1",
        "key": "ENG-1",
        "fields": {
            "summary": "ok",
            "description": "short desc, well under the cap on its own",
            "customfield_big": "x" * 2000,
        },
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    result = json.loads(jira.jira_get_issue("ENG-1", extra_fields="customfield_big"))

    assert result["status"] == "success"
    assert "description" not in result["issue"]
    assert result["description_truncated"] is True


def test_get_issue_extra_field_values_truncated_survives_the_last_resort_fallback(
    monkeypatch,
):
    # At a configured cap small enough that extra_field_values ALONE
    # (already sized to roughly half the budget) still doesn't leave
    # room for even a fully-collapsed `issue`, success_with_capped_dict
    # falls into its last-resort with_extras=False path, which drops
    # the WHOLE extras dict -- extra_field_values and its own
    # _truncated flag included, not just `issue` -- reporting a plain
    # "success" with no sign the field was ever requested. Unlike
    # description_truncated (already re-checked below), nothing
    # previously restored this flag when that happened.
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 150)
    monkeypatch.setattr(jira_mcp_utils, "get_tool_max_output_length", lambda: 150)
    raw_issue = {
        "id": "1",
        "key": "ENG-1",
        "fields": {
            "summary": "ok",
            "description": "short",
            "customfield_a": "x" * 500,
            "customfield_b": "y" * 500,
        },
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    result = json.loads(
        jira.jira_get_issue("ENG-1", extra_fields="customfield_a,customfield_b")
    )

    assert result["status"] == "success"
    assert len(json.dumps(result)) <= 150
    assert "extra_field_values" not in result
    assert result["extra_field_values_truncated"] is True


def test_get_issue_truncated_flag_patch_never_exceeds_the_output_cap(monkeypatch):
    # The patch that restores description_truncated/extra_field_values_
    # truncated after success_with_capped_dict's fallback drops them
    # must never itself push the response back over max_output_length:
    # success_with_capped_dict already measured `response` to fit, and
    # adding keys during the patch step without re-checking could
    # silently produce invalid, over-budget output. A cap this close to
    # the internal _MIN_OUTPUT_LENGTH floor (64) leaves success_with_
    # capped_dict's own fallback candidate with no slack for the patch
    # to add anything to.
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 64)
    monkeypatch.setattr(jira_mcp_utils, "get_tool_max_output_length", lambda: 64)
    raw_issue = {
        "id": "1",
        "key": "ENG-1",
        "fields": {
            "summary": "ok",
            "description": "short",
            "customfield_a": "x" * 500,
            "customfield_b": "y" * 500,
        },
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    raw_response = jira.jira_get_issue(
        "ENG-1", extra_fields="customfield_a,customfield_b"
    )

    assert len(raw_response) <= 64
    result = json.loads(raw_response)
    assert result["status"] == "success"


def test_get_issue_rejects_jira_field_selector_syntax_in_extra_fields(monkeypatch):
    # Jira's `fields` query param treats a leading "-" as "exclude this
    # field" and "*" as a wildcard, not a literal field id -- passed
    # through unfiltered, "-description" could suppress the very field
    # this tool's docstring promises is always returned.
    raw_issue = {
        "key": "ENG-1",
        "fields": {"summary": "ok", "description": "the real description"},
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=raw_issue),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_get_issue("ENG-1", extra_fields="-description,*all"))

    assert result["issue"]["description"] == "the real description"
    assert "extra_field_values" not in result
    issue_call = mock_request.call_args_list[1]
    assert issue_call.kwargs["params"]["fields"] == (
        f"{jira._GET_ISSUE_FIELDS},{jira._GET_ISSUE_CUSTOM_FIELDS_SELECTOR}"
    )


def test_cap_text_field_marks_truncation():
    payload = {"body": "x" * 20}
    assert jira._cap_text_field(payload, "body", 10) is True
    assert payload["body"].startswith("xxxxxxxxxx")
    assert payload["body"].endswith("[truncated]")

    short_payload = {"body": "short"}
    assert jira._cap_text_field(short_payload, "body", 10) is False
    assert short_payload["body"] == "short"


def test_flatten_adf_returns_plain_strings_unchanged():
    # Jira Server/Data Center can still return wiki-markup strings for a
    # description/comment body; that must pass through untouched instead
    # of being mistaken for "not ADF, so drop it".
    assert jira._flatten_adf("plain text") == "plain text"
    assert jira._flatten_adf("") is None
    assert jira._flatten_adf(None) is None
    assert jira._flatten_adf(123) is None


def test_flatten_adf_renders_mentions_emojis_and_inline_cards():
    # mention/emoji/inlineCard are leaf inline nodes with no "text" and no
    # "content" -- without explicit handling they silently render as ""
    # and the @-mention/emoji/link vanishes from the flattened text.
    adf = {
        "type": "doc",
        "version": 1,
        "content": [
            {
                "type": "paragraph",
                "content": [
                    {"type": "text", "text": "Hello "},
                    {
                        "type": "mention",
                        "attrs": {"id": "u1", "text": "@Bruce"},
                    },
                    {"type": "text", "text": " "},
                    {
                        "type": "emoji",
                        "attrs": {"shortName": ":smile:", "text": "😃"},
                    },
                    {"type": "text", "text": " see "},
                    {
                        "type": "inlineCard",
                        "attrs": {"url": "https://example.com/DW-782"},
                    },
                ],
            }
        ],
    }
    assert jira._flatten_adf(adf) == "Hello @Bruce 😃 see https://example.com/DW-782"


def test_flatten_adf_emoji_falls_back_to_short_name_without_text():
    adf = {
        "type": "doc",
        "version": 1,
        "content": [
            {
                "type": "paragraph",
                "content": [{"type": "emoji", "attrs": {"shortName": ":+1:"}}],
            }
        ],
    }
    assert jira._flatten_adf(adf) == ":+1:"


def test_flatten_adf_renders_status_and_date_nodes():
    # status/date are inline leaf nodes with no "text" and no "content"
    # to recurse into, the same shape problem mention/emoji/inlineCard
    # exist to fix -- without explicit handling they silently vanish.
    adf = {
        "type": "doc",
        "version": 1,
        "content": [
            {
                "type": "paragraph",
                "content": [
                    {"type": "text", "text": "Blocked: "},
                    {
                        "type": "status",
                        "attrs": {"text": "TO DO", "color": "neutral"},
                    },
                    {"type": "text", "text": " due "},
                    {
                        "type": "date",
                        "attrs": {"timestamp": "1700000000000"},
                    },
                ],
            }
        ],
    }
    assert jira._flatten_adf(adf) == "Blocked: TO DO due 2023-11-14"


def test_flatten_adf_date_node_tolerates_a_missing_or_malformed_timestamp():
    adf = {
        "type": "doc",
        "version": 1,
        "content": [
            {
                "type": "paragraph",
                "content": [
                    {"type": "text", "text": "a"},
                    {"type": "date", "attrs": {}},
                    {"type": "text", "text": "b"},
                    {"type": "date", "attrs": {"timestamp": "not-a-number"}},
                    {"type": "text", "text": "c"},
                ],
            }
        ],
    }
    assert jira._flatten_adf(adf) == "abc"


def test_flatten_adf_list_items_have_no_blank_line_between_them():
    adf = {
        "type": "doc",
        "version": 1,
        "content": [
            {
                "type": "bulletList",
                "content": [
                    {
                        "type": "listItem",
                        "content": [
                            {
                                "type": "paragraph",
                                "content": [{"type": "text", "text": "first"}],
                            }
                        ],
                    },
                    {
                        "type": "listItem",
                        "content": [
                            {
                                "type": "paragraph",
                                "content": [{"type": "text", "text": "second"}],
                            }
                        ],
                    },
                ],
            }
        ],
    }
    assert jira._flatten_adf(adf) == "first\nsecond"


def test_flatten_adf_blockquote_has_no_trailing_blank_line():
    adf = {
        "type": "doc",
        "version": 1,
        "content": [
            {
                "type": "blockquote",
                "content": [
                    {
                        "type": "paragraph",
                        "content": [{"type": "text", "text": "quoted"}],
                    }
                ],
            },
            {
                "type": "paragraph",
                "content": [{"type": "text", "text": "after"}],
            },
        ],
    }
    assert jira._flatten_adf(adf) == "quoted\nafter"


def test_create_issue_sends_expected_fields(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"issues": []}),
            MockResponse(json_data={"key": "ENG-2", "id": "10002"}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="New bug",
            description="Steps to reproduce",
            assignee_account_id="u1",
            priority="High",
        )
    )

    assert result["status"] == "success"
    assert result["issue"]["key"] == "ENG-2"
    create_call = mock_request.call_args_list[2]
    assert create_call.kwargs["json"] == {
        "fields": {
            "project": {"key": "ENG"},
            "summary": "New bug",
            "issuetype": {"name": "Task"},
            "description": "Steps to reproduce",
            "assignee": {"accountId": "u1"},
            "priority": {"name": "High"},
        }
    }


def test_create_issue_sends_labels(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"issues": []}),
            MockResponse(json_data={"key": "ENG-2", "id": "10002"}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="New bug",
            description="Steps",
            labels=["MVP", "backend"],
        )
    )

    assert result["status"] == "success"
    assert mock_request.call_args_list[2].kwargs["json"]["fields"]["labels"] == [
        "MVP",
        "backend",
    ]


def test_create_issue_rejects_label_with_space(monkeypatch):
    mock_request = Mock()
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description="d", labels=["a b"]
        )
    )

    assert result["status"] == "error"
    assert "labels" in result["message"]
    mock_request.assert_not_called()


def test_update_issue_requires_at_least_one_field(monkeypatch):
    mock_request = Mock()
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_update_issue("ENG-1"))

    assert result["status"] == "error"
    assert "No fields" in result["message"]
    mock_request.assert_not_called()


def test_update_issue_unassigns_on_explicit_empty_assignee_id(monkeypatch):
    mock_request = Mock(
        side_effect=[MockResponse(json_data=[_SITE_A]), MockResponse(json_data={})]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_update_issue("ENG-1", assignee_account_id=""))

    assert result["status"] == "success"
    update_call = mock_request.call_args_list[1]
    assert update_call.kwargs["json"] == {"fields": {"assignee": None}}


def test_update_issue_adds_and_removes_labels_incrementally(monkeypatch):
    mock_request = Mock(
        side_effect=[MockResponse(json_data=[_SITE_A]), MockResponse(json_data={})]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_update_issue(
            "ENG-1", add_labels=["MVP", "backend"], remove_labels=["draft"]
        )
    )

    assert result["status"] == "success"
    update_call = mock_request.call_args_list[1]
    assert update_call.kwargs["method"] == "PUT"
    # Labels use Jira's add/remove verbs, never `fields`, so the issue's other
    # labels are not overwritten; no empty `fields` key is sent either.
    assert update_call.kwargs["json"] == {
        "update": {"labels": [{"add": "MVP"}, {"add": "backend"}, {"remove": "draft"}]}
    }


def test_update_issue_combines_labels_with_fields(monkeypatch):
    mock_request = Mock(
        side_effect=[MockResponse(json_data=[_SITE_A]), MockResponse(json_data={})]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_update_issue("ENG-1", priority="High", add_labels=["MVP"])
    )

    assert result["status"] == "success"
    assert mock_request.call_args_list[1].kwargs["json"] == {
        "fields": {"priority": {"name": "High"}},
        "update": {"labels": [{"add": "MVP"}]},
    }


@pytest.mark.parametrize(
    ("kwargs", "field_name"),
    [
        ({"add_labels": ["needs review"]}, "add_labels"),
        ({"remove_labels": ["tab\there"]}, "remove_labels"),
        ({"add_labels": ["ok", ""]}, "add_labels"),
    ],
)
def test_update_issue_rejects_invalid_labels(monkeypatch, kwargs, field_name):
    mock_request = Mock()
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_update_issue("ENG-1", **kwargs))

    assert result["status"] == "error"
    assert field_name in result["message"]
    assert "single words" in result["message"]
    mock_request.assert_not_called()


def test_update_issue_empty_label_lists_count_as_nothing_provided(monkeypatch):
    mock_request = Mock()
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_update_issue("ENG-1", add_labels=[], remove_labels=[])
    )

    assert result["status"] == "error"
    assert "No fields" in result["message"]
    mock_request.assert_not_called()


def test_create_issue_rejects_empty_summary(monkeypatch):
    mock_request = Mock()
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(project_key="ENG", summary="", description="d")
    )

    assert result["status"] == "error"
    assert "summary" in result["message"]
    mock_request.assert_not_called()


def test_create_issue_rejects_whitespace_only_summary(monkeypatch):
    mock_request = Mock()
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(project_key="ENG", summary="   ", description="d")
    )

    assert result["status"] == "error"
    assert "summary" in result["message"]
    mock_request.assert_not_called()


def test_update_issue_rejects_empty_summary(monkeypatch):
    mock_request = Mock()
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_update_issue("ENG-1", summary=""))

    assert result["status"] == "error"
    assert "summary" in result["message"]
    mock_request.assert_not_called()


def test_update_issue_rejects_padded_summary(monkeypatch):
    mock_request = Mock()
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_update_issue("ENG-1", summary="  padded  "))

    assert result["status"] == "error"
    assert "summary" in result["message"]
    mock_request.assert_not_called()


def test_update_issue_rejects_empty_priority(monkeypatch):
    mock_request = Mock()
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_update_issue("ENG-1", priority=""))

    assert result["status"] == "error"
    assert "priority" in result["message"]
    assert "omit the parameter instead" in result["message"]
    mock_request.assert_not_called()


def test_update_issue_rejects_padded_priority(monkeypatch):
    mock_request = Mock()
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_update_issue("ENG-1", priority=" High "))

    assert result["status"] == "error"
    assert "priority" in result["message"]
    assert "omit the parameter instead" in result["message"]
    mock_request.assert_not_called()


def test_summary_and_priority_rejection_does_not_log_an_error(monkeypatch, caplog):
    # A caller-input validation rejection is a routine, expected outcome
    # (not a connector/API failure) -- it must not surface as an ERROR log
    # for either field, consistently.
    mock_request = Mock()
    monkeypatch.setattr(jira.requests, "request", mock_request)

    with caplog.at_level("ERROR", logger="jira-mcp"):
        create_result = json.loads(
            jira.jira_create_issue(project_key="ENG", summary="", description="d")
        )
        update_summary_result = json.loads(jira.jira_update_issue("ENG-1", summary=""))
        update_priority_result = json.loads(
            jira.jira_update_issue("ENG-1", priority="")
        )

    assert create_result["status"] == "error"
    assert update_summary_result["status"] == "error"
    assert update_priority_result["status"] == "error"
    assert caplog.records == []


def test_list_transitions_returns_id_and_name(monkeypatch):
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(
                    json_data={
                        "transitions": [
                            {"id": "11", "name": "In Progress", "extra": "dropped"},
                            {"id": "21", "name": "Done"},
                        ]
                    }
                ),
            ]
        ),
    )

    result = json.loads(jira.jira_list_transitions("ENG-1"))

    assert result["status"] == "success"
    assert result["transitions"] == [
        {"id": "11", "name": "In Progress"},
        {"id": "21", "name": "Done"},
    ]


def test_status_history_reads_latest_page_and_pages_backward(monkeypatch):
    history = [
        {"created": f"2026-10-{day:02d}T10:00:00.000+0000", "items": items}
        for day, items in [
            (1, [{"field": "status", "fromString": "Open", "toString": "In Progress"}]),
            (2, [{"field": "labels", "fromString": None, "toString": "urgent"}]),
            (
                3,
                [
                    {
                        "field": "status",
                        "fromString": "In Progress",
                        "toString": "Blocked",
                    }
                ],
            ),
            (4, [{"field": "summary", "fromString": "old", "toString": "new"}]),
        ]
    ]

    def request(method, cloud_id, path, *, params):
        assert method == "GET"
        assert path == "/rest/api/2/issue/ENG-1/changelog"
        offset = params["startAt"]
        return {
            "total": len(history),
            "values": history[offset : offset + params["maxResults"]],
        }

    monkeypatch.setattr(jira, "_request", request)
    latest = json.loads(jira.jira_list_status_changes("ENG-1", limit=2))
    older = json.loads(
        jira.jira_list_status_changes(
            "ENG-1", limit=2, start_at=latest["previous_start_at"]
        )
    )

    assert latest["status_changes"] == [
        {"at": "2026-10-03T10:00:00.000+0000", "from": "In Progress", "to": "Blocked"}
    ]
    assert latest["previous_start_at"] == 0
    assert latest["oldest_history_at"] == "2026-10-03T10:00:00.000+0000"
    assert latest["newest_history_at"] == "2026-10-04T10:00:00.000+0000"
    assert older["status_changes"] == [
        {"at": "2026-10-01T10:00:00.000+0000", "from": "Open", "to": "In Progress"}
    ]
    assert older["previous_start_at"] is None


def test_status_history_relocates_after_new_event_arrives(monkeypatch):
    pages = [
        {"total": 4, "values": [{}]},
        {"total": 5, "values": [{"items": []}, {"items": []}]},
        {
            "total": 5,
            "values": [
                {"items": []},
                {
                    "created": "2026-10-21T10:00:00.000+0000",
                    "items": [
                        {"field": "status", "fromString": "Open", "toString": "Blocked"}
                    ],
                },
            ],
        },
    ]
    request = Mock(side_effect=pages)
    monkeypatch.setattr(jira, "_request", request)

    result = json.loads(jira.jira_list_status_changes("ENG-1", limit=2))

    assert [call.kwargs["params"]["startAt"] for call in request.call_args_list] == [
        0,
        2,
        3,
    ]
    assert result["status_changes"][0]["to"] == "Blocked"
    assert result["latest_page_complete"] is True
    assert result["previous_start_at"] == 1


def test_status_history_exposes_forward_cursor_when_tail_keeps_moving(monkeypatch):
    request = Mock(
        side_effect=[
            {"total": 4, "values": [{}]},
            {"total": 5, "values": [{}, {}]},
            {"total": 6, "values": [{}, {}]},
            {"total": 7, "values": [{}, {}]},
            {"total": 9, "values": [{}, {}]},
            {
                "total": 9,
                "values": [
                    {
                        "created": "2026-10-22T10:00:00.000+0000",
                        "items": [
                            {
                                "field": "status",
                                "fromString": "Open",
                                "toString": "Blocked",
                            }
                        ],
                    }
                ],
            },
        ]
    )
    monkeypatch.setattr(jira, "_request", request)

    result = json.loads(jira.jira_list_status_changes("ENG-1", limit=2))

    assert request.call_count == 4
    assert result["latest_page_complete"] is False
    assert result["next_start_at"] == 6

    catch_up = json.loads(
        jira.jira_list_status_changes(
            "ENG-1", limit=2, start_at=result["next_start_at"]
        )
    )
    assert catch_up["latest_page_complete"] is False
    assert catch_up["next_start_at"] == 8

    final_page = json.loads(
        jira.jira_list_status_changes(
            "ENG-1", limit=2, start_at=catch_up["next_start_at"]
        )
    )
    assert final_page["latest_page_complete"] is True
    assert final_page["next_start_at"] is None
    assert final_page["status_changes"][0]["to"] == "Blocked"


def test_status_history_returns_bounded_json_when_page_exceeds_output_cap(monkeypatch):
    history = [
        {
            "created": "2026-10-22T10:00:00.000+0000",
            "items": [
                {"field": "status", "fromString": "A" * 100, "toString": "B" * 100}
            ],
        }
        for _ in range(50)
    ]

    def request(method, cloud_id, path, *, params):
        offset = params["startAt"]
        return {
            "total": len(history),
            "values": history[offset : offset + params["maxResults"]],
        }

    monkeypatch.setattr(jira, "_request", request)
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 4096)

    response = jira.jira_list_status_changes("ENG-1")

    assert len(response) <= 4096
    result = json.loads(response)
    assert result["status"] == "error"
    assert "smaller limit" in result["message"]


def _changelog_request(history):
    def request(method, cloud_id, path, *, params):
        assert method == "GET"
        assert path == "/rest/api/2/issue/ENG-1/changelog"
        offset = params["startAt"]
        return {
            "total": len(history),
            "values": history[offset : offset + params["maxResults"]],
        }

    return request


_MICHELLE = {
    "accountId": "acc-m",
    "displayName": "Michelle",
    "emailAddress": "michelle@example.com",
}


def test_issue_changes_report_every_field_with_author_and_time(monkeypatch):
    history = [
        {
            "id": "101",
            "created": "2026-12-01T10:00:00.000+0000",
            "author": _MICHELLE,
            "items": [
                {
                    "field": "description",
                    "fieldId": "description",
                    "fromString": "old text",
                    "toString": "new text",
                },
                {
                    "field": "Attachment",
                    "fieldId": "attachment",
                    "from": None,
                    "fromString": None,
                    "to": "10001",
                    "toString": "mock.png",
                },
            ],
        },
        {
            "id": "102",
            "created": "2026-12-02T10:00:00.000+0000",
            "author": {"accountId": "acc-z", "displayName": "Zhaoxin"},
            "items": [
                {
                    "field": "duedate",
                    "fieldId": "duedate",
                    "from": None,
                    "fromString": None,
                    "to": "2026-12-11",
                    "toString": "2026-12-11 00:00:00.0",
                },
                {
                    "field": "assignee",
                    "fieldId": "assignee",
                    "from": "acc-a",
                    "fromString": "Ann",
                    "to": "acc-b",
                    "toString": "Bob",
                },
                {
                    "field": "Component",
                    "fieldId": "components",
                    "fromString": None,
                    "toString": "Toby",
                },
                {
                    "field": "status",
                    "fieldId": "status",
                    "fromString": "Backlog",
                    "toString": "Scheduled",
                },
            ],
        },
    ]
    monkeypatch.setattr(jira, "_request", _changelog_request(history))

    result = json.loads(jira.jira_list_issue_changes("ENG-1"))

    assert result["status"] == "success"
    michelle = {"account_id": "acc-m", "display_name": "Michelle"}
    zhaoxin = {"account_id": "acc-z", "display_name": "Zhaoxin"}
    at_1, at_2 = "2026-12-01T10:00:00Z", "2026-12-02T10:00:00Z"
    assert result["changes"] == [
        {
            "history_id": "101",
            "at": at_1,
            "author": michelle,
            "field": "description",
            "from": "old text",
            "to": "new text",
        },
        {
            "history_id": "101",
            "at": at_1,
            "author": michelle,
            "field": "Attachment",
            "from": None,
            "to": "mock.png",
        },
        {
            "history_id": "102",
            "at": at_2,
            "author": zhaoxin,
            "field": "duedate",
            "from": None,
            "to": "2026-12-11 00:00:00.0",
        },
        {
            "history_id": "102",
            "at": at_2,
            "author": zhaoxin,
            "field": "assignee",
            "from": "Ann",
            "to": "Bob",
        },
        {
            "history_id": "102",
            "at": at_2,
            "author": zhaoxin,
            "field": "Component",
            "from": None,
            "to": "Toby",
        },
        {
            "history_id": "102",
            "at": at_2,
            "author": zhaoxin,
            "field": "status",
            "from": "Backlog",
            "to": "Scheduled",
        },
    ]
    assert "michelle@example.com" not in json.dumps(result)
    assert result["latest_page_complete"] is True
    assert result["previous_start_at"] is None


def test_issue_changes_filter_by_field_name_or_id_ignoring_case(monkeypatch):
    history = [
        {
            "created": "2026-12-01T10:00:00.000+0000",
            "author": _MICHELLE,
            "items": [
                {"field": "Component", "fieldId": "components", "toString": "Toby"},
                {"field": "labels", "fieldId": "labels", "toString": "urgent"},
                {"field": "duedate", "fieldId": "duedate", "toString": "2026-12-11"},
                {"field": "Fix Version", "fieldId": "fixVersions", "toString": "v2"},
            ],
        }
    ]
    monkeypatch.setattr(jira, "_request", _changelog_request(history))

    result = json.loads(
        jira.jira_list_issue_changes(
            "ENG-1", fields=["components", "Due date", "fixversions"]
        )
    )

    assert [change["field"] for change in result["changes"]] == [
        "Component",
        "duedate",
        "Fix Version",
    ]
    assert "fields_on_page" not in result


def test_issue_changes_cut_long_values_and_flag_them(monkeypatch):
    limit = jira.CHANGE_VALUE_MAX_CHARS
    history = [
        {
            "created": "2026-12-01T10:00:00.000+0000",
            "author": _MICHELLE,
            "items": [
                {
                    "field": "description",
                    "fromString": "a" * (limit + 50),
                    "toString": "short",
                }
            ],
        }
    ]
    monkeypatch.setattr(jira, "_request", _changelog_request(history))

    [change] = json.loads(jira.jira_list_issue_changes("ENG-1"))["changes"]

    assert change["from"] == "a" * limit
    assert change["from_truncated"] is True
    assert change["from_length"] == limit + 50
    assert change["to"] == "short"
    assert "to_truncated" not in change


def test_issue_changes_show_an_edit_near_the_end_of_long_text(monkeypatch):
    opening = "x" * 1000
    history = [
        {
            "created": "2026-12-01T10:00:00.000+0000",
            "author": _MICHELLE,
            "items": [
                {
                    "field": "description",
                    "fromString": opening + " old ending",
                    "toString": opening + " new ending",
                }
            ],
        }
    ]
    monkeypatch.setattr(jira, "_request", _changelog_request(history))

    [change] = json.loads(jira.jira_list_issue_changes("ENG-1"))["changes"]

    assert change["from"].endswith(" old ending")
    assert change["to"].endswith(" new ending")
    assert len(change["from"]) == jira.CHANGE_VALUE_MAX_CHARS
    assert change["from_truncated"] is True and change["to_truncated"] is True
    assert change["from_offset"] == change["to_offset"] > 0


def test_issue_changes_open_the_window_just_before_the_first_difference(monkeypatch):
    old = "a" * 500 + "old middle" + "z" * 500
    new = "a" * 500 + "new middle, longer" + "z" * 700
    history = [
        {
            "created": "2026-12-01T10:00:00.000+0000",
            "author": _MICHELLE,
            "items": [{"field": "description", "fromString": old, "toString": new}],
        }
    ]
    monkeypatch.setattr(jira, "_request", _changelog_request(history))

    [change] = json.loads(jira.jira_list_issue_changes("ENG-1"))["changes"]

    offset = change["from_offset"]
    assert change["to_offset"] == offset
    assert 0 < offset < 500  # some unchanged text before the edit, for context
    lead_in = "a" * (500 - offset)
    assert change["from"].startswith(lead_in + "old middle")
    assert change["to"].startswith(lead_in + "new middle")


@pytest.mark.parametrize(
    ("author", "expected"),
    [
        ({}, {"account_id": None, "display_name": None}),
        (None, None),
    ],
    ids=["restricted", "automation"],
)
def test_issue_changes_keep_entries_whose_author_is_hidden_or_absent(
    monkeypatch, author, expected
):
    history = {"created": "2026-12-01T10:00:00.000+0000", "items": []}
    if author is not None:
        history["author"] = author
    history["items"] = [{"field": "Link", "toString": "blocks ENG-2"}]
    monkeypatch.setattr(jira, "_request", _changelog_request([history]))

    [change] = json.loads(jira.jira_list_issue_changes("ENG-1", fields=["link"]))[
        "changes"
    ]

    assert change["author"] == expected
    assert change["to"] == "blocks ENG-2"


def test_issue_changes_pass_non_text_values_through(monkeypatch):
    history = [
        {
            "created": "2026-12-01T10:00:00.000+0000",
            "author": _MICHELLE,
            "items": [{"field": "Story Points", "from": 3, "to": 5}],
        }
    ]
    monkeypatch.setattr(jira, "_request", _changelog_request(history))

    [change] = json.loads(jira.jira_list_issue_changes("ENG-1"))["changes"]

    assert (change["from"], change["to"]) == (3, 5)


def test_issue_changes_fall_back_to_raw_values_without_display_strings(monkeypatch):
    history = [
        {
            "created": "2026-12-01T10:00:00.000+0000",
            "author": _MICHELLE,
            "items": [{"field": "customfield_10050", "from": "1", "to": "2"}],
        }
    ]
    monkeypatch.setattr(jira, "_request", _changelog_request(history))

    [change] = json.loads(jira.jira_list_issue_changes("ENG-1"))["changes"]

    assert (change["from"], change["to"]) == ("1", "2")


def test_issue_changes_report_the_page_span_when_the_filter_drops_everything(
    monkeypatch,
):
    history = [
        {
            "created": f"2026-12-0{day}T10:00:00.000+0000",
            "author": _MICHELLE,
            "items": [{"field": "summary", "toString": f"v{day}"}],
        }
        for day in (1, 2)
    ]
    monkeypatch.setattr(jira, "_request", _changelog_request(history))

    result = json.loads(jira.jira_list_issue_changes("ENG-1", fields=["duedate"]))

    assert result["changes"] == []
    assert result["fields_on_page"] == ["summary"]
    assert result["oldest_history_at"] == "2026-12-01T10:00:00Z"
    assert result["newest_history_at"] == "2026-12-02T10:00:00Z"


def test_issue_changes_window_starts_at_zero_when_one_side_is_not_text(monkeypatch):
    long_text = "b" * (jira.CHANGE_VALUE_MAX_CHARS + 100)
    history = [
        {
            "created": "2026-12-01T10:00:00.000+0000",
            "author": _MICHELLE,
            "items": [
                {"field": "description", "fromString": None, "toString": long_text}
            ],
        }
    ]
    monkeypatch.setattr(jira, "_request", _changelog_request(history))

    [change] = json.loads(jira.jira_list_issue_changes("ENG-1"))["changes"]

    assert change["from"] is None
    assert change["to"] == long_text[: jira.CHANGE_VALUE_MAX_CHARS]
    assert change["to_truncated"] is True
    assert change["to_length"] == len(long_text)
    assert "to_offset" not in change
    assert "from_truncated" not in change


def test_issue_changes_offsets_differ_when_one_side_is_shorter(monkeypatch):
    shared = "c" * 390
    old = shared + "o" * 10  # 400 characters
    new = shared + "n" * 610  # 1000 characters
    history = [
        {
            "created": "2026-12-01T10:00:00.000+0000",
            "author": _MICHELLE,
            "items": [{"field": "description", "fromString": old, "toString": new}],
        }
    ]
    monkeypatch.setattr(jira, "_request", _changelog_request(history))

    [change] = json.loads(jira.jira_list_issue_changes("ENG-1"))["changes"]

    # The shorter side keeps a full window, so it starts earlier than the other.
    assert change["from_offset"] == len(old) - jira.CHANGE_VALUE_MAX_CHARS
    assert change["from"].endswith("o" * 10)
    assert 0 < change["to_offset"] < 390
    assert change["to_offset"] > change["from_offset"]
    assert "n" in change["to"]


def test_issue_changes_page_backward_from_the_latest_page(monkeypatch):
    history = [
        {
            "created": f"2026-12-{day:02d}T10:00:00.000+0000",
            "author": _MICHELLE,
            "items": [{"field": "summary", "toString": f"v{day}"}],
        }
        for day in (1, 2, 3)
    ]
    monkeypatch.setattr(jira, "_request", _changelog_request(history))

    latest = json.loads(jira.jira_list_issue_changes("ENG-1", limit=2))
    older = json.loads(
        jira.jira_list_issue_changes(
            "ENG-1", limit=2, start_at=latest["previous_start_at"]
        )
    )

    assert [change["to"] for change in latest["changes"]] == ["v2", "v3"]
    assert latest["previous_start_at"] == 0
    assert [change["to"] for change in older["changes"]] == ["v1", "v2"]
    assert older["previous_start_at"] is None


def _edit(created, to):
    return {
        "id": to,
        "created": created,
        "author": _MICHELLE,
        "items": [{"field": "duedate", "fieldId": "duedate", "toString": to}],
    }


def test_issue_changes_report_times_in_utc(monkeypatch):
    # Jira sends times in the site's zone (here Sydney, +11:00). A caller
    # comparing them with a window in another zone misread them, so every
    # time leaves the tool in UTC.
    history = [
        _edit("2026-12-04T18:13:48.855+1100", "a"),
        _edit("2026-12-11T14:54:11.741+1100", "b"),
    ]
    monkeypatch.setattr(jira, "_request", _changelog_request(history))

    result = json.loads(jira.jira_list_issue_changes("ENG-1"))

    assert [c["at"] for c in result["changes"]] == [
        "2026-12-04T07:13:48Z",
        "2026-12-11T03:54:11Z",
    ]
    assert result["oldest_history_at"] == "2026-12-04T07:13:48Z"
    assert result["newest_history_at"] == "2026-12-11T03:54:11Z"
    assert result["change_count"] == 2


def test_issue_changes_keep_a_time_jira_sends_in_an_unknown_format(monkeypatch):
    monkeypatch.setattr(jira, "_request", _changelog_request([_edit("yesterday", "a")]))

    [change] = json.loads(jira.jira_list_issue_changes("ENG-1"))["changes"]

    assert change["at"] == "yesterday"


def test_issue_changes_keep_only_changes_inside_since_and_until(monkeypatch):
    # The UAT case: a window in UTC+8, history in Sydney time. 18:13 Sydney
    # on 4 Dec is 15:13 UTC+8, inside a window that opens at 11:50 UTC+8.
    history = [
        _edit("2026-12-04T14:00:00.000+1100", "before"),  # 11:00 UTC+8
        _edit("2026-12-04T18:13:48.855+1100", "inside"),  # 15:13 UTC+8
        _edit("2026-12-11T14:54:11.741+1100", "after"),  # 11:54 UTC+8
    ]
    monkeypatch.setattr(jira, "_request", _changelog_request(history))

    result = json.loads(
        jira.jira_list_issue_changes(
            "ENG-1",
            since="2026-12-04T11:50:00+08:00",
            until="2026-12-11T11:50:00+08:00",
        )
    )

    assert result["status"] == "success"
    assert [c["to"] for c in result["changes"]] == ["inside"]
    assert result["change_count"] == 1
    assert result["window"] == {
        "since": "2026-12-04T03:50:00Z",
        "until": "2026-12-11T03:50:00Z",
    }
    assert result["window_start_reached"] is True


def test_issue_changes_say_when_older_pages_may_hold_the_window_start(monkeypatch):
    history = [
        _edit("2026-12-01T10:00:00.000+0000", "old"),
        _edit("2026-12-05T10:00:00.000+0000", "mid"),
        _edit("2026-12-06T10:00:00.000+0000", "new"),
    ]
    monkeypatch.setattr(jira, "_request", _changelog_request(history))

    latest = json.loads(
        jira.jira_list_issue_changes("ENG-1", limit=2, since="2026-12-02T00:00:00Z")
    )
    older = json.loads(
        jira.jira_list_issue_changes(
            "ENG-1",
            limit=2,
            start_at=latest["previous_start_at"],
            since="2026-12-02T00:00:00Z",
        )
    )

    assert [c["to"] for c in latest["changes"]] == ["mid", "new"]
    assert latest["window_start_reached"] is False
    assert [c["to"] for c in older["changes"]] == ["mid"]
    assert older["window_start_reached"] is True


def test_issue_changes_window_start_is_reached_on_the_oldest_page(monkeypatch):
    monkeypatch.setattr(
        jira, "_request", _changelog_request([_edit("2026-12-05T10:00:00Z", "a")])
    )

    result = json.loads(
        jira.jira_list_issue_changes("ENG-1", since="2026-12-01T00:00:00Z")
    )

    assert [c["to"] for c in result["changes"]] == ["a"]
    assert result["window_start_reached"] is True


def test_issue_changes_keep_changes_on_either_end_of_the_window(monkeypatch):
    history = [
        _edit("2026-12-04T03:49:59Z", "just before"),
        _edit("2026-12-04T03:50:00.400Z", "at since"),
        _edit("2026-12-11T03:50:00.400Z", "at until"),
        _edit("2026-12-11T03:50:01Z", "just after"),
    ]
    monkeypatch.setattr(jira, "_request", _changelog_request(history))

    result = json.loads(
        jira.jira_list_issue_changes(
            "ENG-1", since="2026-12-04T03:50:00Z", until="2026-12-11T03:50:00Z"
        )
    )

    # Compared to the second, as shown: a time taken from the result and
    # passed back as until still covers the change it came from.
    assert [c["to"] for c in result["changes"]] == ["at since", "at until"]


def test_issue_changes_page_further_when_the_oldest_edit_is_at_since(monkeypatch):
    history = [
        _edit("2026-12-01T10:00:00Z", "older"),
        _edit("2026-12-02T00:00:00Z", "at since"),
        _edit("2026-12-03T00:00:00Z", "newer"),
    ]
    monkeypatch.setattr(jira, "_request", _changelog_request(history))

    at_since = json.loads(
        jira.jira_list_issue_changes("ENG-1", limit=2, since="2026-12-02T00:00:00Z")
    )
    past_since = json.loads(
        jira.jira_list_issue_changes("ENG-1", limit=2, since="2026-12-02T00:00:01Z")
    )

    # Another edit in the same second may sit on the older page.
    assert at_since["window_start_reached"] is False
    assert past_since["window_start_reached"] is True


def test_issue_changes_name_no_fields_when_the_window_holds_nothing(monkeypatch):
    history = [_edit("2026-12-01T10:00:00Z", "a")]
    monkeypatch.setattr(jira, "_request", _changelog_request(history))

    result = json.loads(
        jira.jira_list_issue_changes(
            "ENG-1", fields=["assignee"], since="2026-12-05T00:00:00Z"
        )
    )

    assert result["changes"] == []
    assert result["change_count"] == 0
    assert "fields_on_page" not in result


def test_issue_changes_keep_an_unreadable_time_inside_any_window(monkeypatch):
    history = [
        _edit("2026-12-01T10:00:00Z", "outside"),
        _edit("yesterday", "unreadable"),
    ]
    monkeypatch.setattr(jira, "_request", _changelog_request(history))

    result = json.loads(
        jira.jira_list_issue_changes(
            "ENG-1", since="2026-12-05T00:00:00Z", until="2026-12-06T00:00:00Z"
        )
    )

    assert [c["to"] for c in result["changes"]] == ["unreadable"]


def test_issue_changes_name_only_in_window_fields_when_the_filter_misses(
    monkeypatch,
):
    history = [
        {
            "created": "2026-12-01T10:00:00Z",
            "author": _MICHELLE,
            "items": [{"field": "labels", "toString": "old"}],
        },
        _edit("2026-12-06T10:00:00Z", "a"),
    ]
    monkeypatch.setattr(jira, "_request", _changelog_request(history))

    result = json.loads(
        jira.jira_list_issue_changes(
            "ENG-1", fields=["assignee"], since="2026-12-05T00:00:00Z"
        )
    )

    assert result["fields_on_page"] == ["duedate"]


def test_issue_changes_take_until_alone(monkeypatch):
    history = [
        _edit("2026-12-01T10:00:00Z", "before"),
        _edit("2026-12-06T10:00:00Z", "after"),
    ]
    monkeypatch.setattr(jira, "_request", _changelog_request(history))

    result = json.loads(
        jira.jira_list_issue_changes("ENG-1", until="2026-12-05T00:00:00Z")
    )

    assert [c["to"] for c in result["changes"]] == ["before"]
    assert result["window"] == {"until": "2026-12-05T00:00:00Z"}
    assert "window_start_reached" not in result


def test_issue_changes_window_start_unknown_when_the_oldest_time_is_unreadable(
    monkeypatch,
):
    history = [
        _edit("2026-12-01T10:00:00Z", "older"),
        _edit("yesterday", "unreadable"),
        _edit("2026-12-06T10:00:00Z", "newer"),
    ]
    monkeypatch.setattr(jira, "_request", _changelog_request(history))

    result = json.loads(
        jira.jira_list_issue_changes("ENG-1", limit=2, since="2026-12-05T00:00:00Z")
    )

    assert result["window_start_reached"] is False


def test_issue_changes_name_an_out_of_range_window_as_such(monkeypatch):
    monkeypatch.setattr(jira, "_request", _changelog_request([]))

    result = json.loads(
        jira.jira_list_issue_changes("ENG-1", since="0001-01-01T00:00:00+01:00")
    )

    assert result["status"] == "error"
    assert "out of the supported date range" in result["message"]


@pytest.mark.parametrize(
    "window",
    [
        {"since": "2026-12-04T11:50:00"},
        {"until": "2026-12-04"},
        {"since": "last week"},
        {"since": "2026-12-05T00:00:00Z", "until": "2026-12-04T00:00:00Z"},
        {"since": "0001-01-01T00:00:00+01:00"},
    ],
)
def test_issue_changes_reject_a_window_without_a_zone_or_out_of_order(
    monkeypatch, window
):
    def no_request(*args, **kwargs):
        raise AssertionError("must not call Jira")

    monkeypatch.setattr(jira, "_request", no_request)

    result = json.loads(jira.jira_list_issue_changes("ENG-1", **window))

    assert result["status"] == "error"
    assert "since" in result["message"] or "until" in result["message"]


def test_issue_changes_return_bounded_json_when_page_exceeds_output_cap(monkeypatch):
    history = [
        {
            "created": "2026-12-01T10:00:00.000+0000",
            "author": _MICHELLE,
            "items": [
                {"field": "description", "fromString": "A" * 200, "toString": "B" * 200}
            ],
        }
        for _ in range(50)
    ]
    monkeypatch.setattr(jira, "_request", _changelog_request(history))
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 4096)

    response = jira.jira_list_issue_changes("ENG-1")

    assert len(response) <= 4096
    result = json.loads(response)
    assert result["status"] == "error"
    assert "smaller limit" in result["message"]
    assert "narrow with fields" in result["message"]


def test_transition_issue_matches_name_case_insensitively(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(
                json_data={
                    "transitions": [
                        {"id": "11", "name": "In Progress"},
                        {"id": "21", "name": "Done"},
                    ]
                }
            ),
            MockResponse(json_data={}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_transition_issue("ENG-1", "done"))

    assert result["status"] == "success"
    assert result["transitioned_to"] == "Done"
    transition_call = mock_request.call_args_list[2]
    assert transition_call.kwargs["json"] == {"transition": {"id": "21"}}


def test_transition_issue_rejects_a_matched_transition_missing_an_id(monkeypatch):
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data={"transitions": [{"id": None, "name": "Done"}]}),
            ]
        ),
    )

    result = json.loads(jira.jira_transition_issue("ENG-1", "done"))

    assert result["status"] == "error"
    assert "missing a valid 'id'" in result["message"]


def test_transition_issue_rejects_a_matched_transition_with_a_blank_id(monkeypatch):
    # Presence, not truthiness, means a falsy-but-valid id like 0 is
    # accepted -- but a blank/padded string has no other contractual
    # meaning and is embedded directly into the POST body below with no
    # other guard (unlike a URL-bound id, which _path_segment would
    # catch), so it must still be rejected explicitly here.
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data={"transitions": [{"id": "  ", "name": "Done"}]}),
            ]
        ),
    )

    result = json.loads(jira.jira_transition_issue("ENG-1", "done"))

    assert result["status"] == "error"
    assert "missing a valid 'id'" in result["message"]


def test_transition_issue_rejects_a_matched_transition_with_a_padded_id(monkeypatch):
    # A blank check alone (`not value.strip()`) only catches an
    # all-whitespace string -- a value padded AROUND real content
    # (e.g. " 31") has a non-empty strip() result and would silently
    # pass through into the POST body unless the stricter
    # `strip() != value` form is used instead.
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(
                    json_data={"transitions": [{"id": " 31", "name": "Done"}]}
                ),
            ]
        ),
    )

    result = json.loads(jira.jira_transition_issue("ENG-1", "done"))

    assert result["status"] == "error"
    assert "missing a valid 'id'" in result["message"]


def test_transition_issue_accepts_a_falsy_zero_id(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"transitions": [{"id": 0, "name": "Done"}]}),
            MockResponse(json_data={}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_transition_issue("ENG-1", "done"))

    assert result["status"] == "success"
    transition_call = mock_request.call_args_list[2]
    assert transition_call.kwargs["json"] == {"transition": {"id": 0}}


def test_transition_issue_reports_available_transitions_when_not_found(monkeypatch):
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(
                    json_data={"transitions": [{"id": "11", "name": "In Progress"}]}
                ),
            ]
        ),
    )

    result = json.loads(jira.jira_transition_issue("ENG-1", "Nonexistent"))

    assert result["status"] == "error"
    assert "In Progress" in result["message"]


def test_list_comments_reports_truncated(monkeypatch):
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(
                    json_data={
                        "comments": [{"id": "1", "body": "First"}],
                        "total": 3,
                    }
                ),
            ]
        ),
    )

    result = json.loads(jira.jira_list_comments("ENG-1"))

    assert result["status"] == "success"
    assert result["issue_key"] == "ENG-1"
    assert result["truncated"] is True
    assert result["next_start_at"] == 1


def test_list_comments_paginates_with_start_at(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(
                json_data={
                    "comments": [{"id": "2", "body": "Second"}],
                    "total": 2,
                }
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_list_comments("ENG-1", start_at=1))

    assert result["truncated"] is False
    assert result["next_start_at"] is None
    assert result["issue_key"] == "ENG-1"
    comment_call = mock_request.call_args_list[1]
    assert comment_call.kwargs["params"]["startAt"] == 1


def test_list_comments_tail_discovers_total_then_reads_bounded_tail(monkeypatch):
    comments = [{"id": str(i), "body": f"comment-{i}"} for i in range(45, 50)]
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data={"comments": [{"id": "0"}], "total": 50}),
            MockResponse(json_data={"comments": comments, "total": 50}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_list_comments("ENG-1", cloud_id="cloud-a", limit=5, tail=True)
    )

    assert result["total"] == 50
    assert result["issue_key"] == "ENG-1"
    assert result["returned_count"] == 5
    assert result["truncated"] is False
    assert result["next_start_at"] is None
    assert [comment["id"] for comment in result["comments"]] == [
        "45",
        "46",
        "47",
        "48",
        "49",
    ]
    assert [call.kwargs["params"] for call in mock_request.call_args_list] == [
        {"maxResults": 1, "startAt": 0},
        {"maxResults": 5, "startAt": 45},
    ]


def test_list_comments_tail_relocates_when_total_grows(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data={"comments": [{"id": "0"}], "total": 50}),
            MockResponse(
                json_data={
                    "comments": [{"id": str(i)} for i in range(45, 50)],
                    "total": 52,
                }
            ),
            MockResponse(
                json_data={
                    "comments": [{"id": str(i)} for i in range(47, 52)],
                    "total": 52,
                }
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_list_comments("ENG-1", cloud_id="cloud-a", limit=5, tail=True)
    )

    assert result["total"] == 52
    assert [comment["id"] for comment in result["comments"]] == [
        "47",
        "48",
        "49",
        "50",
        "51",
    ]
    assert [
        call.kwargs["params"]["startAt"] for call in mock_request.call_args_list
    ] == [
        0,
        45,
        47,
    ]


def test_list_comments_tail_relocates_when_total_shrinks(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data={"comments": [{"id": "0"}], "total": 50}),
            MockResponse(json_data={"comments": [], "total": 4}),
            MockResponse(
                json_data={
                    "comments": [{"id": str(i)} for i in range(4)],
                    "total": 4,
                }
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_list_comments("ENG-1", cloud_id="cloud-a", limit=5, tail=True)
    )

    assert result["total"] == 4
    assert [comment["id"] for comment in result["comments"]] == ["0", "1", "2", "3"]
    assert [
        call.kwargs["params"]["startAt"] for call in mock_request.call_args_list
    ] == [
        0,
        45,
        0,
    ]


def test_list_comments_tail_stops_relocating_when_total_keeps_changing(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data={"comments": [{"id": "0"}], "total": 50}),
            MockResponse(
                json_data={
                    "comments": [{"id": str(i)} for i in range(45, 50)],
                    "total": 52,
                }
            ),
            MockResponse(
                json_data={
                    "comments": [{"id": str(i)} for i in range(47, 52)],
                    "total": 54,
                }
            ),
            MockResponse(
                json_data={
                    "comments": [{"id": str(i)} for i in range(49, 54)],
                    "total": 56,
                }
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_list_comments("ENG-1", cloud_id="cloud-a", limit=5, tail=True)
    )

    assert result["total"] == 56
    assert [comment["id"] for comment in result["comments"]] == [
        "49",
        "50",
        "51",
        "52",
        "53",
    ]
    assert result["truncated"] is True
    assert result["next_start_at"] == 54
    assert [
        call.kwargs["params"]["startAt"] for call in mock_request.call_args_list
    ] == [0, 45, 47, 49]


def test_list_comments_tail_preserves_page_size_adaptation(monkeypatch):
    raw_comments = [_raw_comment_with_body(str(i), 200) for i in range(30, 50)]
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data={"comments": [{"id": "0"}], "total": 50}),
            MockResponse(json_data={"comments": raw_comments, "total": 50}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 1500)

    result = json.loads(
        jira.jira_list_comments("ENG-1", cloud_id="cloud-a", limit=20, tail=True)
    )

    assert result["status"] == "success"
    assert result["issue_key"] == "ENG-1"
    assert 0 < result["returned_count"] < 20
    assert result["truncated"] is True
    assert result["next_start_at"] == 30 + result["returned_count"]
    assert mock_request.call_args_list[1].kwargs["params"] == {
        "maxResults": 20,
        "startAt": 30,
    }


def test_list_comments_tail_empty_result_reuses_probe(monkeypatch):
    mock_request = Mock(
        return_value=MockResponse(json_data={"comments": [], "total": 0})
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_list_comments("ENG-1", cloud_id="cloud-a", limit=5, tail=True)
    )

    assert result["total"] == 0
    assert result["comments"] == []
    assert result["next_start_at"] is None
    assert mock_request.call_count == 1


def test_list_comments_tail_rejects_explicit_continuation(monkeypatch):
    mock_request = Mock()
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_list_comments("ENG-1", cloud_id="cloud-a", start_at=5, tail=True)
    )

    assert result["status"] == "error"
    assert "tail=true requires start_at=0" in result["message"]
    mock_request.assert_not_called()


def test_list_comments_empty_page_never_repeats_offset(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"comments": [], "total": 10}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_list_comments("ENG-1", start_at=5))

    assert result["truncated"] is False
    assert result["next_start_at"] is None


def test_list_comments_clamps_limit_and_offset(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"comments": [], "total": 0}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    json.loads(jira.jira_list_comments("ENG-1", limit=9999, start_at=-5))

    comment_call = mock_request.call_args_list[1]
    assert comment_call.kwargs["params"]["maxResults"] == jira.MAX_LIMIT
    assert comment_call.kwargs["params"]["startAt"] == 0


def test_list_comments_ignores_non_int_total(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(
                json_data={"comments": [{"id": "1", "body": "First"}], "total": None}
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_list_comments("ENG-1"))

    assert result["status"] == "success"
    assert result["truncated"] is False
    assert result["next_start_at"] is None


def test_list_comments_ignores_a_bool_total(monkeypatch):
    # bool is a subclass of int in Python -- a malformed/proxied
    # {"total": true} response must not be silently used as a real
    # count (total==True behaves as 1 in arithmetic, corrupting both
    # the returned `total` field and the has_more/next_start_at
    # pagination math), the same class of bug _approximate_count
    # already guards against for its own count field. Two comments (not
    # one) makes the bug observable: True==1 would report total=1
    # despite 2 comments actually being on the page.
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(
                json_data={
                    "comments": [
                        {"id": "1", "body": "First"},
                        {"id": "2", "body": "Second"},
                    ],
                    "total": True,
                }
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_list_comments("ENG-1"))

    assert result["status"] == "success"
    assert result["total"] == 2
    assert result["truncated"] is False
    assert result["next_start_at"] is None


def test_list_comments_flattens_adf_body_and_drops_avatar_urls(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(
                json_data={
                    "comments": [
                        {
                            "id": "10001",
                            "author": {
                                "accountId": "u1",
                                "displayName": "Bruce",
                                "avatarUrls": {
                                    "48x48": "https://secure.gravatar.com/..."
                                },
                            },
                            "body": {
                                "type": "doc",
                                "version": 1,
                                "content": [
                                    {
                                        "type": "paragraph",
                                        "content": [
                                            {"type": "text", "text": "Looks good"}
                                        ],
                                    }
                                ],
                            },
                            "created": "2026-09-11T10:00:00.000+0000",
                            "updated": "2026-09-11T10:00:00.000+0000",
                        }
                    ],
                    "total": 1,
                }
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_list_comments("ENG-1"))

    assert result["total"] == 1
    assert result["returned_count"] == 1
    assert result["comments"] == [
        {
            "id": "10001",
            "author": {"account_id": "u1", "display_name": "Bruce"},
            "body": "Looks good",
            "visibility": None,
            "jsd_public": None,
            "body_truncated": False,
            "created": "2026-09-11T10:00:00.000+0000",
            "updated": "2026-09-11T10:00:00.000+0000",
        }
    ]
    assert "avatarUrls" not in json.dumps(result)


def test_list_comments_raw_fields_returns_the_unflattened_jira_shape(monkeypatch):
    raw_comment = {
        "id": "10001",
        "author": {"accountId": "u1", "displayName": "Bruce"},
        "body": {
            "type": "doc",
            "version": 1,
            "content": [
                {
                    "type": "paragraph",
                    "content": [{"type": "text", "text": "Looks good"}],
                }
            ],
        },
        "renderedBody": "<p>Looks good</p>",
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"comments": [raw_comment], "total": 1}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_list_comments("ENG-1", raw_fields=True))

    assert result["comments"] == [raw_comment]
    assert result["next_start_at"] is None


def test_list_comments_raw_fields_shrinks_page_to_fit_and_advances_correctly(
    monkeypatch,
):
    raw_comments = [{"id": str(i), "body": "x" * 300} for i in range(20)]
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"comments": raw_comments, "total": 20}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 3000)

    raw_response = jira.jira_list_comments("ENG-1", raw_fields=True)
    result = json.loads(raw_response)

    assert len(raw_response) <= 3000
    assert result["status"] == "success"
    assert 0 < len(result["comments"]) < 20
    assert result["truncated"] is True
    assert result["next_start_at"] == len(result["comments"])


def test_list_comments_raw_fields_skips_an_unfittable_single_comment(monkeypatch):
    # A raw comment's body is an ADF object, not a plain string
    # _cap_text_field can shrink -- unlike the summarized path, a
    # single unfittable raw comment can't be shrunk further, so it
    # falls back to a genuinely empty page (smaller than even a
    # body-length-zero comment envelope) rather than erroring, with
    # next_start_at skipping past the comment that couldn't fit.
    raw_comment = {"id": "1", "body": {"type": "doc", "content": "x" * 5000}}
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"comments": [raw_comment], "total": 1}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 300)

    result = json.loads(jira.jira_list_comments("ENG-1", raw_fields=True))

    assert result["status"] == "success"
    assert result["comments"] == []
    assert result["next_start_at"] == 1
    assert result["next_start_at"] != 0


def test_list_comments_raw_fields_errors_when_not_even_an_empty_page_fits(monkeypatch):
    raw_comment = {"id": "1", "body": {"type": "doc", "content": "x" * 5000}}
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"comments": [raw_comment], "total": 1}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    empty_page_size = len(jira._build_comments_response([], 1, 1))
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: empty_page_size - 1)

    result = json.loads(jira.jira_list_comments("ENG-1", raw_fields=True))

    assert result["status"] == "error"


def _raw_comment_with_body(comment_id: str, body_length: int):
    return {"id": comment_id, "body": "x" * body_length}


def test_list_comments_truncates_an_oversized_single_body(monkeypatch):
    long_body = "x" * (jira._COMMENT_BODY_MAX_CHARS + 500)
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(
                json_data={
                    "comments": [{"id": "1", "body": long_body}],
                    "total": 1,
                }
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_list_comments("ENG-1"))

    assert result["comments"][0]["body_truncated"] is True
    assert len(result["comments"][0]["body"]) <= jira._COMMENT_BODY_MAX_CHARS + len(
        "... [truncated]"
    )


def test_list_comments_returns_fewer_than_requested_when_page_overflows(monkeypatch):
    # 20 body-capped comments together still overflow a small budget --
    # the page must shrink to a whole prefix that fits, with
    # next_start_at pointing at the RAW position of the first comment
    # left out (not the count of comments actually returned).
    raw_comments = [_raw_comment_with_body(str(i), 200) for i in range(20)]
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"comments": raw_comments, "total": 20}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 1500)

    result = json.loads(jira.jira_list_comments("ENG-1"))

    assert result["status"] == "success"
    assert 0 < len(result["comments"]) < 20
    assert result["truncated"] is True
    assert result["next_start_at"] == len(result["comments"])


def test_list_comments_returns_bounded_error_when_single_comment_too_big(monkeypatch):
    huge_body = "x" * (jira._COMMENT_BODY_MAX_CHARS + 500)
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(
                json_data={"comments": [{"id": "1", "body": huge_body}], "total": 1}
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    # Small enough that even one body-capped comment doesn't fit.
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 5)

    result = json.loads(jira.jira_list_comments("ENG-1"))

    assert result["status"] == "error"
    assert "output limit" in result["message"]


def test_list_comments_shrinks_a_single_oversized_comment_instead_of_dropping_it(
    monkeypatch,
):
    # When a single comment doesn't fit at its default per-comment body
    # cap, it must be shrunk further (a smaller body cap, same
    # body_truncated signal) rather than dropped from the page --
    # next_start_at advances past it normally (it WAS delivered), not
    # skipped as if it never existed.
    raw_comment = {"id": "1", "body": "x" * 500}
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"comments": [raw_comment], "total": 1}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 400)

    result = json.loads(jira.jira_list_comments("ENG-1"))

    assert result["status"] == "success"
    assert len(result["comments"]) == 1
    comment = result["comments"][0]
    assert comment["id"] == "1"
    assert comment["body_truncated"] is True
    assert 0 < len(comment["body"]) < 500
    assert len(json.dumps(result)) <= 400
    assert result["next_start_at"] is None  # this WAS the whole (one-comment) page


def test_list_comments_falls_back_to_an_empty_page_when_single_comment_unfittable(
    monkeypatch,
):
    # A budget too small for even a body-length-zero single comment, but
    # big enough for a genuinely empty page -- a real budget range where
    # the empty-page fallback (smaller than any single comment's
    # id/author/visibility/jsd_public/timestamps overhead) succeeds
    # rather than erroring, with next_start_at skipping past the
    # comment that couldn't fit.
    raw_comment = {"id": "1", "body": "x" * 50}
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"comments": [raw_comment], "total": 1}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    empty_page_size = len(jira._build_comments_response([], 1, 1, "ENG-1"))
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: empty_page_size + 5)

    result = json.loads(jira.jira_list_comments("ENG-1"))

    assert result["status"] == "success"
    assert result["comments"] == []
    assert result["next_start_at"] == 1
    assert result["next_start_at"] != 0


def test_list_comments_returns_error_when_not_even_an_empty_page_fits(monkeypatch):
    raw_comment = {"id": "1", "body": "x" * 50}
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"comments": [raw_comment], "total": 1}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    empty_page_size = len(jira._build_comments_response([], 1, 1))
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: empty_page_size - 1)

    result = json.loads(jira.jira_list_comments("ENG-1"))

    assert result["status"] == "error"


def test_fit_comments_page_shrinks_a_single_unfittable_comment():
    # A single comment that doesn't fit at the default cap, preceded by
    # a malformed (non-dict) raw entry -- next_start_at_for(1)'s "every
    # raw comment accounted for" branch must still be reached (the
    # malformed entry is filtered, not counted against kept), and the
    # comment's body must be shrunk (not the comment dropped).
    raw_comments = ["not-a-dict", {"id": "1", "body": "x" * 500}]
    offset = 10

    response = jira._fit_comments_page(raw_comments, offset, 12, True, 400)

    assert response is not None
    result = json.loads(response)
    assert len(result["comments"]) == 1
    assert result["comments"][0]["body_truncated"] is True
    assert 0 < len(result["comments"][0]["body"]) < 500
    # has_more_raw=True and every kept (filtered) comment is included --
    # the raw-page-relative "more beyond this page" signal, not a
    # skip-past-the-unfittable-entry one.
    assert result["next_start_at"] == offset + len(raw_comments)


def test_fit_comments_page_falls_back_to_empty_when_unfittable_even_shrunk():
    # Mirrors the empty-page-fallback case above but calls
    # _fit_comments_page directly: a budget too small for even a
    # body-length-zero single comment still fits a genuinely empty
    # page, so this returns a valid (non-None) success response with
    # next_start_at skipping past the comment that couldn't fit --
    # not None (the caller's cue for a bounded error).
    raw_comments = ["not-a-dict", {"id": "1", "body": "x" * 50}]
    offset = 10
    empty_page_size = len(jira._build_comments_response([], 5, offset + 2))

    response = jira._fit_comments_page(
        raw_comments, offset, 5, False, empty_page_size + 5
    )

    assert response is not None
    result = json.loads(response)
    assert result["comments"] == []
    assert result["next_start_at"] == offset + 2
    assert result["next_start_at"] != offset


def test_fit_comments_page_returns_none_when_not_even_an_empty_page_fits():
    raw_comments = ["not-a-dict", {"id": "1", "body": "x" * 50}]
    offset = 10
    empty_page_size = len(jira._build_comments_response([], 5, offset + 2))

    response = jira._fit_comments_page(
        raw_comments, offset, 5, False, empty_page_size - 1
    )

    assert response is None


def test_list_comments_next_start_at_counts_raw_page_not_filtered(monkeypatch):
    # Same reasoning as the equivalent jira_list_projects test: one
    # malformed (non-dict) entry alongside two real comments must not
    # shrink next_start_at below the raw page size Jira's startAt is
    # positional over.
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(
                json_data={
                    "comments": [
                        {"id": "1", "body": "First"},
                        "not-a-dict",
                        {"id": "2", "body": "Second"},
                    ],
                    "total": 10,
                }
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_list_comments("ENG-1"))

    assert result["returned_count"] == 2
    assert result["truncated"] is True
    assert result["next_start_at"] == 3


def test_list_comments_surfaces_restricted_visibility(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(
                json_data={
                    "comments": [
                        {
                            "id": "1",
                            "body": "internal only",
                            "visibility": {"type": "role", "value": "Administrators"},
                        }
                    ],
                    "total": 1,
                }
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_list_comments("ENG-1"))

    assert result["comments"][0]["visibility"] == {
        "type": "role",
        "value": "Administrators",
    }


def test_list_comments_surfaces_jsd_internal_flag_with_no_visibility_set(monkeypatch):
    # Jira Service Management marks a comment internal-only via
    # jsdPublic, a mechanism separate from (and not mirrored into)
    # visibility -- a JSM agent can mark a comment internal with no
    # visibility restriction set at all, so visibility alone would
    # silently report it as public.
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(
                json_data={
                    "comments": [
                        {"id": "1", "body": "agent-only note", "jsdPublic": False}
                    ],
                    "total": 1,
                }
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_list_comments("ENG-1"))

    assert result["comments"][0]["visibility"] is None
    assert result["comments"][0]["jsd_public"] is False


def test_get_issue_requests_exact_field_list(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"key": "ENG-1", "fields": {}}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    jira.jira_get_issue("ENG-1")

    issue_call = mock_request.call_args_list[1]
    assert issue_call.kwargs["params"]["fields"] == (
        f"{jira._GET_ISSUE_FIELDS},{jira._GET_ISSUE_CUSTOM_FIELDS_SELECTOR}"
    )


def test_get_issue_fields_constant_value():
    # test_get_issue_requests_exact_field_list only proves the request
    # uses whatever _GET_ISSUE_FIELDS currently is -- if the constant
    # itself were accidentally emptied or weakened, both sides of that
    # comparison would move together and stay green. Pin the literal
    # text here so a change to the constant is caught on its own.
    assert jira._GET_ISSUE_FIELDS == (
        "summary,description,status,assignee,reporter,creator,"
        "priority,issuetype,project,parent,resolution,labels,"
        "components,fixVersions,duedate,created,updated,"
        "issuelinks,subtasks"
    )


def test_summarize_issue_link_reports_outward_for_empty_but_present_outward_issue():
    # A permission-redacted linked issue can come back as a present but
    # empty outwardIssue ({}) rather than an absent key. Truthiness on
    # outwardIssue would treat that the same as "no outward issue at
    # all" and silently fall through to inwardIssue, inverting the
    # reported relationship direction.
    link = {
        "type": {"inward": "is blocked by", "outward": "blocks"},
        "outwardIssue": {},
    }
    assert jira._summarize_issue_link(link) == {
        "relationship": "blocks",
        "issue_key": None,
        "summary": None,
        "status": None,
    }


def test_summarize_issue_link_reports_inward_for_present_inward_issue():
    # The inward branch had zero coverage -- every other fixture in
    # this file only exercises outwardIssue.
    link = {
        "type": {"inward": "is blocked by", "outward": "blocks"},
        "inwardIssue": {"key": "ENG-2", "fields": {"summary": "Blocker"}},
    }
    assert jira._summarize_issue_link(link) == {
        "relationship": "is blocked by",
        "issue_key": "ENG-2",
        "summary": "Blocker",
        "status": None,
    }


def test_summarize_issue_link_reports_neither_when_no_side_is_present():
    # A malformed link entry with neither outwardIssue nor inwardIssue
    # must not silently fall into the inward branch by default and
    # fabricate a concrete relationship/direction for a link this
    # module can't actually identify.
    link = {"type": {"inward": "is blocked by", "outward": "blocks"}}
    assert jira._summarize_issue_link(link) == {
        "relationship": None,
        "issue_key": None,
        "summary": None,
        "status": None,
    }


def test_summarize_comment_reports_restricted_for_empty_but_present_visibility():
    # Same presence-vs-truthiness bug class: a present-but-empty {}
    # visibility object must still be reported as restricted, not
    # collapsed into None (which this tool's docstring says means "not
    # restricted").
    summarized = jira._summarize_comment({"id": "1", "body": "x", "visibility": {}})
    assert summarized["visibility"] == {"type": None, "value": None}


def test_summarize_person_reports_present_for_empty_but_present_person():
    # Same presence-vs-truthiness bug class: a permission-redacted
    # assignee/reporter/creator/author can come back as a present but
    # empty {} rather than an absent key. Truthiness would collapse
    # that into the same None used for "genuinely unassigned", hiding
    # "assigned to someone you can't see" as "unassigned".
    assert jira._summarize_person({}) == {"account_id": None, "display_name": None}
    assert jira._summarize_person(None) is None


def test_get_issue_caps_an_oversized_extra_field_value(monkeypatch):
    long_value = "x" * (jira._ISSUE_DESCRIPTION_MAX_CHARS + 500)
    raw_issue = {
        "key": "ENG-1",
        "fields": {"summary": "ok", "customfield_10099": long_value},
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    result = json.loads(jira.jira_get_issue("ENG-1", extra_fields="customfield_10099"))

    value = result["extra_field_values"]["customfield_10099"]
    assert len(value) <= jira._ISSUE_DESCRIPTION_MAX_CHARS + len("... [truncated]")
    assert value.endswith("[truncated]")
    assert result["extra_field_values_truncated"] is True


def test_get_issue_flattens_and_caps_an_adf_shaped_extra_field(monkeypatch):
    # A custom "Rich Text" field comes back as an ADF dict, the same
    # shape description does -- it must be flattened to plain text (not
    # returned as a raw JSON tree) and still capped like any other large
    # extra_fields value, since isinstance(value, str) alone would miss
    # it entirely.
    long_adf = {
        "type": "doc",
        "version": 1,
        "content": [
            {
                "type": "paragraph",
                "content": [
                    {
                        "type": "text",
                        "text": "x" * (jira._ISSUE_DESCRIPTION_MAX_CHARS + 500),
                    }
                ],
            }
        ],
    }
    raw_issue = {
        "key": "ENG-1",
        "fields": {"summary": "ok", "customfield_10050": long_adf},
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    result = json.loads(jira.jira_get_issue("ENG-1", extra_fields="customfield_10050"))

    value = result["extra_field_values"]["customfield_10050"]
    assert isinstance(value, str)
    assert len(value) <= jira._ISSUE_DESCRIPTION_MAX_CHARS + len("... [truncated]")
    assert result["extra_field_values_truncated"] is True


def test_get_issue_caps_an_oversized_list_shaped_extra_field(monkeypatch):
    # A multi-value picker/linked-records field can come back as a list
    # rather than a string -- isinstance(value, str) alone would let it
    # through uncapped.
    long_list = ["x" * 200 for _ in range(200)]
    raw_issue = {
        "key": "ENG-1",
        "fields": {"summary": "ok", "customfield_10060": long_list},
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    result = json.loads(jira.jira_get_issue("ENG-1", extra_fields="customfield_10060"))

    value = result["extra_field_values"]["customfield_10060"]
    assert isinstance(value, str)
    assert len(value) <= jira._ISSUE_DESCRIPTION_MAX_CHARS + len("... [truncated]")
    assert result["extra_field_values_truncated"] is True


def test_get_issue_response_always_has_a_truncated_key(monkeypatch):
    # Every other capped-response path in this package guarantees a
    # top-level "truncated" key is always present; the normal (fits
    # comfortably) path must not be the one exception.
    raw_issue = {"key": "ENG-1", "fields": {"summary": "ok"}}
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    result = json.loads(jira.jira_get_issue("ENG-1"))

    assert result["truncated"] is False


def test_get_issue_extra_field_values_survives_capped_dict_fallback(monkeypatch):
    # extra_field_values is a top-level field (a sibling of "issue"),
    # not nested inside it, specifically so success_with_capped_dict's
    # shrink pass -- which only touches `issue` -- can't collapse it.
    # This matters beyond just the *_truncated flag: each value here is
    # already capped before this point, so nesting the dict itself
    # inside `issue` would let the generic pass's dict-shrinking (which
    # halves a dict's KEY COUNT) collapse a single-key extra_field_values
    # straight to {} in one step once `issue` needs to shrink at all --
    # unlike a list, which degrades gradually, a 1-key dict has nowhere
    # to go but empty. It must survive fully even when the fallback
    # shrinks `issue` itself down to just its id.
    long_value = "x" * (jira._ISSUE_DESCRIPTION_MAX_CHARS + 500)
    raw_issue = {
        "key": "ENG-1",
        "fields": {
            "summary": "ok",
            "customfield_10099": long_value,
            "issuelinks": [
                {
                    "type": {"outward": "blocks"},
                    "outwardIssue": {
                        "key": f"ENG-{i}",
                        "fields": {"summary": "x" * 200, "status": {"name": "Open"}},
                    },
                }
                for i in range(50)
            ],
        },
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 25000)
    monkeypatch.setattr(jira_mcp_utils, "get_tool_max_output_length", lambda: 25000)

    raw_response = jira.jira_get_issue("ENG-1", extra_fields="customfield_10099")
    result = json.loads(raw_response)

    assert len(raw_response) <= 25000
    assert result["status"] == "success"
    assert "extra_field_values" not in result["issue"]
    assert result["extra_field_values"]["customfield_10099"].endswith("[truncated]")
    assert result["extra_field_values_truncated"] is True
    # `issue` (its issuelinks, specifically) is what had to shrink here,
    # not extra_field_values -- confirming the two are protected
    # independently rather than the whole response degrading together.
    assert len(result["issue"].get("issue_links", [])) < 50


def test_flatten_adf_mention_falls_back_to_account_id_without_text():
    adf = {
        "type": "doc",
        "version": 1,
        "content": [
            {
                "type": "paragraph",
                "content": [{"type": "mention", "attrs": {"id": "u1"}}],
            }
        ],
    }
    assert jira._flatten_adf(adf) == "@u1"


def test_flatten_adf_mention_falls_back_to_at_sign_for_empty_but_present_id():
    # Presence, not truthiness: an empty-but-present id (a plausible
    # broken/deleted-user mention reference) must still render as "@",
    # not silently collapse to "" the same way a genuinely absent id
    # would.
    adf = {
        "type": "doc",
        "version": 1,
        "content": [
            {
                "type": "paragraph",
                "content": [{"type": "mention", "attrs": {"id": ""}}],
            }
        ],
    }
    assert jira._flatten_adf(adf) == "@"


def test_flatten_adf_inline_card_falls_back_to_data_when_no_url():
    adf = {
        "type": "doc",
        "version": 1,
        "content": [
            {
                "type": "paragraph",
                "content": [
                    {
                        "type": "inlineCard",
                        "attrs": {"data": {"name": "DW-782 config doc"}},
                    }
                ],
            }
        ],
    }
    assert jira._flatten_adf(adf) == "DW-782 config doc"


def test_flatten_adf_tolerates_non_dict_attrs():
    # A malformed node with `attrs` as a non-dict truthy value (e.g. a
    # string) must degrade to an empty rendering, not raise AttributeError.
    adf = {
        "type": "doc",
        "version": 1,
        "content": [
            {
                "type": "paragraph",
                "content": [
                    {"type": "text", "text": "before "},
                    {"type": "mention", "attrs": "not-a-dict"},
                    {"type": "text", "text": " after"},
                ],
            }
        ],
    }
    assert jira._flatten_adf(adf) == "before  after"


def test_flatten_adf_tolerates_non_dict_inline_card_data():
    adf = {
        "type": "doc",
        "version": 1,
        "content": [
            {
                "type": "paragraph",
                "content": [{"type": "inlineCard", "attrs": {"data": "not-a-dict"}}],
            }
        ],
    }
    assert jira._flatten_adf(adf) is None


def test_flatten_adf_does_not_recurse_past_max_depth():
    # Build a pathologically nested blockquote chain -- well past
    # _ADF_MAX_DEPTH -- and confirm it degrades to a truncation marker
    # instead of raising RecursionError.
    node = {"type": "paragraph", "content": [{"type": "text", "text": "bottom"}]}
    for _ in range(jira._ADF_MAX_DEPTH + 20):
        node = {"type": "blockquote", "content": [node]}
    adf = {"type": "doc", "version": 1, "content": [node]}

    result = jira._flatten_adf(adf)

    assert result is not None
    assert jira._ADF_NESTED_TOO_DEEP_MESSAGE in result


def test_add_comment_sends_body(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"id": "1", "body": "Looks good"}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_add_comment("ENG-1", "Looks good"))

    assert result["status"] == "success"
    comment_call = mock_request.call_args_list[1]
    assert comment_call.kwargs["json"] == {"body": "Looks good"}


def test_search_users_maps_fields(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(
                json_data=[
                    {
                        "accountId": "u1",
                        "displayName": "Ada Lovelace",
                        "emailAddress": "ada@example.com",
                    }
                ]
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_search_users("ada"))

    assert result["status"] == "success"
    assert result["users"] == [
        {"account_id": "u1", "display_name": "Ada Lovelace", "email": "ada@example.com"}
    ]
    assert result["truncated"] is False
    user_call = mock_request.call_args_list[1]
    assert user_call.kwargs["params"]["startAt"] == 0


def test_search_users_reports_truncated_on_full_page(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(
                json_data=[
                    {
                        "accountId": f"u{i}",
                        "displayName": f"User {i}",
                        "emailAddress": f"u{i}@example.com",
                    }
                    for i in range(2)
                ]
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_search_users("a", limit=2, start_at=2))

    assert result["truncated"] is True
    assert result["next_start_at"] == 4
    user_call = mock_request.call_args_list[1]
    assert user_call.kwargs["params"]["startAt"] == 2


def test_search_users_clamps_limit_and_offset(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=[]),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    json.loads(jira.jira_search_users("ada", limit=9999, start_at=-5))

    user_call = mock_request.call_args_list[1]
    assert user_call.kwargs["params"]["maxResults"] == jira.MAX_LIMIT
    assert user_call.kwargs["params"]["startAt"] == 0


def test_search_users_returns_error_on_non_list_response(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"unexpected": "shape"}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_search_users("ada"))

    assert result["status"] == "error"
    assert "Unexpected response format" in result["message"]


def test_search_users_counts_raw_page_for_pagination(monkeypatch):
    # A malformed (non-dict) element is dropped from users but must still
    # count toward the page size, or pagination would stall or re-read rows.
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(
                json_data=[
                    {"accountId": "u1", "displayName": "Ada", "emailAddress": "a@x.io"},
                    "malformed-entry",
                ]
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_search_users("a", limit=2))

    assert result["status"] == "success"
    assert len(result["users"]) == 1
    assert result["truncated"] is True
    assert result["next_start_at"] == 2


def test_jira_app_registry_includes_offline_access_scope():
    from xagent.web.builtin_mcp_registry import get_builtin_public_mcp_app_rows

    jira_app = next(
        row for row in get_builtin_public_mcp_app_rows() if row["app_id"] == "jira"
    )
    assert "offline_access" in jira_app["oauth_scopes"]


# ---------------------------------------------------------------------------
# jira_delete_issue
# ---------------------------------------------------------------------------


def test_delete_issue_sends_delete_without_subtasks_by_default(monkeypatch):
    mock_request = Mock(
        side_effect=[MockResponse(json_data=[_SITE_A]), MockResponse(status_code=204)]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_delete_issue("ENG-1"))

    assert result == {"status": "success", "issue_key": "ENG-1", "deleted": True}
    delete_call = mock_request.call_args_list[1]
    assert delete_call.kwargs["method"] == "DELETE"
    assert delete_call.kwargs["url"] == (
        "https://api.atlassian.com/ex/jira/site-a/rest/api/2/issue/ENG-1"
    )
    # Jira reads the literal "true"/"false"; requests would send a Python
    # bool as "True"/"False".
    assert delete_call.kwargs["params"] == {"deleteSubtasks": "false"}


def test_delete_issue_deletes_subtasks_when_asked(monkeypatch):
    mock_request = Mock(return_value=MockResponse(status_code=204))
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_delete_issue("ENG-1", delete_subtasks=True, cloud_id="site-a")
    )

    assert result["status"] == "success"
    mock_request.assert_called_once()
    assert mock_request.call_args.kwargs["params"] == {"deleteSubtasks": "true"}


def test_delete_issue_percent_encodes_the_issue_key(monkeypatch):
    mock_request = Mock(return_value=MockResponse(status_code=204))
    monkeypatch.setattr(jira.requests, "request", mock_request)

    jira.jira_delete_issue("ENG-1/../x", cloud_id="site-a")

    assert mock_request.call_args.kwargs["url"].endswith(
        "/rest/api/2/issue/ENG-1%2F..%2Fx"
    )


@pytest.mark.parametrize("issue_key", ["", " ENG-1", ".", "..", None])
def test_delete_issue_rejects_an_invalid_key_without_a_request(monkeypatch, issue_key):
    mock_request = Mock()
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_delete_issue(issue_key, cloud_id="site-a"))

    assert result["status"] == "error"
    assert "path segment" in result["message"]
    mock_request.assert_not_called()


def test_delete_issue_with_subtasks_asks_the_agent_to_check_with_the_user(
    monkeypatch,
):
    jira_message = "The issue has subtasks; set deleteSubtasks to delete them."
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            return_value=MockResponse(
                status_code=400, json_data={"errorMessages": [jira_message]}
            )
        ),
    )

    result = json.loads(jira.jira_delete_issue("ENG-1", cloud_id="site-a"))

    assert result["status"] == "error"
    assert result["message"].startswith(jira_delete.DELETE_HAS_SUBTASKS_HINT)
    assert "ask the user" in result["message"]
    assert jira_message in result["message"]


def test_delete_issue_400_with_subtasks_requested_gets_no_subtask_hint(monkeypatch):
    # The subtask hint would tell the agent to retry with the flag it already
    # sent, so a 400 then is reported as Jira's own message only.
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            return_value=MockResponse(
                status_code=400, json_data={"errorMessages": ["Something else"]}
            )
        ),
    )

    result = json.loads(
        jira.jira_delete_issue("ENG-1", delete_subtasks=True, cloud_id="site-a")
    )

    assert result["status"] == "error"
    assert jira_delete.DELETE_HAS_SUBTASKS_HINT not in result["message"]
    assert "Something else" in result["message"]


def test_delete_issue_403_names_the_jira_permission(monkeypatch):
    monkeypatch.setattr(
        jira.requests, "request", Mock(return_value=MockResponse(status_code=403))
    )

    result = json.loads(jira.jira_delete_issue("ENG-1", cloud_id="site-a"))

    assert result["status"] == "error"
    message = result["message"]
    assert message.startswith(jira_delete.DELETE_STATUS_HINTS[403])
    assert "Delete issues" in message
    assert "not a broken connection" in message


def test_delete_issue_404_forbids_guessing_another_key(monkeypatch):
    monkeypatch.setattr(
        jira.requests, "request", Mock(return_value=MockResponse(status_code=404))
    )

    result = json.loads(jira.jira_delete_issue("ENG-1", cloud_id="site-a"))

    assert result["status"] == "error"
    message = result["message"]
    assert message.startswith(jira_delete.DELETE_STATUS_HINTS[404])
    assert "confirm the exact issue key with the user" in message
    assert "guessed" in message


def _non_json_success_response():
    # A 2xx whose body is not JSON (e.g. a proxy's HTML page): the request
    # reached Jira, so the deletion may have happened.
    response = MockResponse(status_code=200, text="<html>proxy</html>")
    response.json = Mock(
        side_effect=requests.exceptions.JSONDecodeError(
            "Expecting value", "<html>proxy</html>", 0
        )
    )
    return response


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(requests.ReadTimeout("read timed out"), id="read-timeout"),
        pytest.param(
            requests.ConnectionError("connection reset"), id="connection-dropped"
        ),
        pytest.param(
            requests.exceptions.ChunkedEncodingError("body cut off"),
            id="chunked-encoding",
        ),
        pytest.param(MockResponse(status_code=502), id="bad-gateway"),
        pytest.param(MockResponse(status_code=503), id="unavailable"),
        pytest.param(MockResponse(status_code=504), id="gateway-timeout"),
        pytest.param(_non_json_success_response(), id="non-json-body"),
    ],
)
def test_delete_issue_unknown_outcome_says_to_check_before_retrying(
    monkeypatch, failure
):
    # A Mock side_effect iterable raises exception items and returns the rest.
    monkeypatch.setattr(jira.requests, "request", Mock(side_effect=[failure]))

    result = json.loads(jira.jira_delete_issue("ENG-1", cloud_id="site-a"))

    assert result["status"] == "error"
    assert result["message"].startswith(jira_delete.DELETE_MAY_HAVE_COMPLETED)


@pytest.mark.parametrize("status_code", [401, 500])
def test_delete_issue_unmapped_status_returns_jira_message_without_hint(
    monkeypatch, status_code
):
    # Only the mapped statuses and the unknown-outcome set get a hint.
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(return_value=MockResponse(status_code=status_code)),
    )

    result = json.loads(jira.jira_delete_issue("ENG-1", cloud_id="site-a"))

    assert result["status"] == "error"
    assert result["message"].startswith(f"{status_code} Client Error")


def test_delete_issue_connect_timeout_gets_no_outcome_hint(monkeypatch):
    # A ConnectTimeout is a ConnectionError too, but it is the one failure
    # known to have sent nothing.
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(side_effect=requests.ConnectTimeout("connect timed out")),
    )

    result = json.loads(jira.jira_delete_issue("ENG-1", cloud_id="site-a"))

    assert result["status"] == "error"
    assert jira_delete.DELETE_MAY_HAVE_COMPLETED not in result["message"]


def test_delete_issue_site_lookup_failure_gets_no_delete_hint(monkeypatch):
    # A ReadTimeout on the DELETE gets the outcome-unknown hint, so the same
    # timeout on the site lookup would get it too if the lookup were inside the
    # DELETE's try. It must not, since nothing was sent to the issue.
    mock_request = Mock(side_effect=requests.ReadTimeout("read timed out"))
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_delete_issue("ENG-1"))

    assert result["status"] == "error"
    assert jira_delete.DELETE_MAY_HAVE_COMPLETED not in result["message"]
    assert mock_request.call_count == 1
    assert mock_request.call_args.kwargs["method"] == "GET"


# Custom fields: the field table, and extra_fields by name or cf[N]


# A Jira field table as /rest/api/2/field answers with it: one system field
# that is already in jira_get_issue's default projection ("duedate"), and one
# custom field with the JQL names and schema a real custom field carries.
_FIELD_TABLE = [
    {
        "id": "duedate",
        "name": "Due date",
        "custom": False,
        "searchable": True,
        "clauseNames": ["duedate", "due", "Due date"],
        "schema": {"type": "date", "system": "duedate"},
    },
    {
        "id": "customfield_10050",
        "name": "Freshdesk ticket",
        "custom": True,
        "searchable": True,
        "clauseNames": ["cf[10050]", "Freshdesk ticket"],
        "schema": {
            "type": "string",
            "custom": "com.atlassian.jira.plugin.system.customfieldtypes:textfield",
        },
    },
]


def test_list_fields_summarizes_the_field_table(monkeypatch):
    mock_request = Mock(
        side_effect=[MockResponse(json_data=[*_FIELD_TABLE, "not-a-dict"])]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_list_fields(cloud_id="site-a"))

    assert result["status"] == "success"
    assert result["total_count"] == 2
    assert result["truncated"] is False
    # clause_names and schema.type are what make the summary usable: the
    # former is what JQL accepts for the field, the latter tells a caller
    # whether to filter with ~ or =.
    assert result["fields"] == [
        {
            "id": "duedate",
            "name": "Due date",
            "custom": False,
            "type": "date",
            "clause_names": ["duedate", "due", "Due date"],
            "searchable": True,
        },
        {
            "id": "customfield_10050",
            "name": "Freshdesk ticket",
            "custom": True,
            "type": "string",
            "clause_names": ["cf[10050]", "Freshdesk ticket"],
            "searchable": True,
        },
    ]
    field_call = mock_request.call_args_list[0]
    assert field_call.kwargs["method"] == "GET"
    assert field_call.kwargs["url"] == (
        "https://api.atlassian.com/ex/jira/site-a/rest/api/2/field"
    )


def test_list_fields_resolves_the_cloud_id_once(monkeypatch):
    # An empty cloud_id must cost the same single accessible-resources call
    # every other tool pays for, not one per request.
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=_FIELD_TABLE),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_list_fields())

    assert result["status"] == "success"
    assert mock_request.call_count == 2
    assert mock_request.call_args_list[1].kwargs["url"] == (
        "https://api.atlassian.com/ex/jira/site-a/rest/api/2/field"
    )


def test_list_fields_filters_by_name_or_id_case_insensitively(monkeypatch):
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(return_value=MockResponse(json_data=_FIELD_TABLE)),
    )

    by_name = json.loads(jira.jira_list_fields(query="freshdesk", cloud_id="site-a"))
    by_id = json.loads(
        jira.jira_list_fields(query="CUSTOMFIELD_1005", cloud_id="site-a")
    )

    for result in (by_name, by_id):
        assert [field["id"] for field in result["fields"]] == ["customfield_10050"]
        # Counted after filtering: it is the size of the list this response
        # is about, not of the whole site.
        assert result["total_count"] == 1
        assert result["truncated"] is False


def test_list_fields_shrinks_to_fit_the_output_limit(monkeypatch):
    fields = [
        {
            "id": f"customfield_{i}",
            "name": f"Field {i}",
            "custom": True,
            "searchable": True,
            "clauseNames": [f"cf[{i}]", f"Field {i}"],
            "schema": {"type": "string"},
        }
        for i in range(1000, 1010)
    ]
    monkeypatch.setattr(
        jira.requests, "request", Mock(return_value=MockResponse(json_data=fields))
    )
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 800)

    raw_response = jira.jira_list_fields(cloud_id="site-a")
    result = json.loads(raw_response)

    assert len(raw_response) <= 800
    assert result["status"] == "success"
    assert result["truncated"] is True
    assert result["total_count"] == 10
    assert 0 < len(result["fields"]) < 10
    assert result["note"] == (
        f"Only {len(result['fields'])} of 10 fields fit the output limit; "
        "pass query to narrow the list."
    )
    # The counts come before the (variable-length) list, so a response cut
    # downstream still says how much was dropped.
    assert list(result)[:4] == ["status", "total_count", "truncated", "note"]


def test_list_fields_errors_when_the_response_is_not_a_list(monkeypatch):
    monkeypatch.setattr(
        jira.requests, "request", Mock(return_value=MockResponse(json_data={}))
    )

    result = json.loads(jira.jira_list_fields(cloud_id="site-a"))

    assert result["status"] == "error"
    assert "Unexpected response format" in result["message"]


def test_list_fields_errors_when_the_request_fails(monkeypatch):
    monkeypatch.setattr(
        jira.requests, "request", Mock(side_effect=requests.ConnectionError("boom"))
    )

    result = json.loads(jira.jira_list_fields(cloud_id="site-a"))

    assert result["status"] == "error"
    assert "boom" in result["message"]


def test_get_issue_resolves_a_custom_field_name(monkeypatch):
    raw_issue = {
        "key": "DW-571",
        "fields": {"summary": "ok", "customfield_10050": "139325"},
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=_FIELD_TABLE),
            MockResponse(json_data=raw_issue),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_get_issue("DW-571", extra_fields="Freshdesk ticket"))

    assert result["extra_field_values"] == {"Freshdesk ticket": "139325"}
    assert result["extra_field_ids"] == {"Freshdesk ticket": "customfield_10050"}
    assert "unresolved_extra_fields" not in result
    # The field table is what turns the name into the id Jira's API takes;
    # the issue request then asks for it alongside the default set.
    field_call, issue_call = mock_request.call_args_list[1:]
    assert field_call.kwargs["url"] == (
        "https://api.atlassian.com/ex/jira/site-a/rest/api/2/field"
    )
    assert issue_call.kwargs["params"]["fields"] == (
        f"{jira._GET_ISSUE_FIELDS},customfield_10050,"
        f"{jira._GET_ISSUE_CUSTOM_FIELDS_SELECTOR}"
    )


def test_get_issue_resolves_a_custom_field_name_regardless_of_case(monkeypatch):
    raw_issue = {
        "key": "DW-571",
        "fields": {"summary": "ok", "customfield_10050": "139325"},
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=_FIELD_TABLE),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    result = json.loads(jira.jira_get_issue("DW-571", extra_fields="freshdesk TICKET"))

    assert result["extra_field_values"] == {"freshdesk TICKET": "139325"}
    assert result["extra_field_ids"] == {"freshdesk TICKET": "customfield_10050"}


def test_get_issue_maps_cf_field_syntax_without_a_field_table_request(monkeypatch):
    raw_issue = {
        "key": "DW-571",
        "fields": {"summary": "ok", "customfield_10050": "139325"},
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=raw_issue),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_get_issue("DW-571", extra_fields="cf[10050]"))

    assert result["extra_field_values"] == {"cf[10050]": "139325"}
    assert result["extra_field_ids"] == {"cf[10050]": "customfield_10050"}
    assert mock_request.call_count == 2
    issue_call = mock_request.call_args_list[1]
    assert issue_call.kwargs["params"]["fields"] == (
        f"{jira._GET_ISSUE_FIELDS},customfield_10050,"
        f"{jira._GET_ISSUE_CUSTOM_FIELDS_SELECTOR}"
    )


def test_get_issue_reports_an_unresolved_field_name(monkeypatch):
    raw_issue = {"key": "DW-571", "fields": {"summary": "ok"}}
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=_FIELD_TABLE),
            MockResponse(json_data=raw_issue),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_get_issue("DW-571", extra_fields="Nonexistent"))

    assert result["unresolved_extra_fields"] == [
        {"field": "Nonexistent", "candidates": []}
    ]
    assert "extra_field_values" not in result
    assert "extra_field_ids" not in result
    issue_call = mock_request.call_args_list[2]
    assert issue_call.kwargs["params"]["fields"] == (
        f"{jira._GET_ISSUE_FIELDS},{jira._GET_ISSUE_CUSTOM_FIELDS_SELECTOR}"
    )


def test_get_issue_reports_a_field_name_shared_by_two_fields(monkeypatch):
    # Jira lets two fields carry the same name, and picking one of them for
    # the caller would silently return the wrong field's value.
    duplicate = [
        *_FIELD_TABLE,
        {
            "id": "customfield_10060",
            "name": "Freshdesk ticket",
            "custom": True,
            "searchable": True,
            "clauseNames": ["cf[10060]", "Freshdesk ticket"],
            "schema": {"type": "string"},
        },
    ]
    raw_issue = {"key": "DW-571", "fields": {"summary": "ok"}}
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=duplicate),
            MockResponse(json_data=raw_issue),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_get_issue("DW-571", extra_fields="Freshdesk ticket"))

    assert result["unresolved_extra_fields"] == [
        {
            "field": "Freshdesk ticket",
            "candidates": ["customfield_10050", "customfield_10060"],
        }
    ]
    assert "extra_field_values" not in result
    issue_call = mock_request.call_args_list[2]
    assert issue_call.kwargs["params"]["fields"] == (
        f"{jira._GET_ISSUE_FIELDS},{jira._GET_ISSUE_CUSTOM_FIELDS_SELECTOR}"
    )


def test_get_issue_drops_a_name_that_resolves_to_a_default_field(monkeypatch):
    raw_issue = {"key": "DW-571", "fields": {"summary": "ok", "duedate": "2026-01-01"}}
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=_FIELD_TABLE),
            MockResponse(json_data=raw_issue),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_get_issue("DW-571", extra_fields="Due date"))

    assert result["issue"]["due_date"] == "2026-01-01"
    assert "extra_field_values" not in result
    assert "extra_field_ids" not in result
    issue_call = mock_request.call_args_list[2]
    assert issue_call.kwargs["params"]["fields"] == (
        f"{jira._GET_ISSUE_FIELDS},{jira._GET_ISSUE_CUSTOM_FIELDS_SELECTOR}"
    )


def test_get_issue_fetches_a_field_named_both_ways_once(monkeypatch):
    raw_issue = {
        "key": "DW-571",
        "fields": {"summary": "ok", "customfield_10050": "139325"},
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=_FIELD_TABLE),
            MockResponse(json_data=raw_issue),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_get_issue("DW-571", extra_fields="Freshdesk ticket,customfield_10050")
    )

    assert result["extra_field_values"] == {
        "Freshdesk ticket": "139325",
        "customfield_10050": "139325",
    }
    # Only the name needed mapping; the id the caller wrote is not echoed
    # back as a mapping of itself.
    assert result["extra_field_ids"] == {"Freshdesk ticket": "customfield_10050"}
    issue_call = mock_request.call_args_list[2]
    assert issue_call.kwargs["params"]["fields"] == (
        f"{jira._GET_ISSUE_FIELDS},customfield_10050,"
        f"{jira._GET_ISSUE_CUSTOM_FIELDS_SELECTOR}"
    )


def test_get_issue_raw_fields_carries_the_resolved_id(monkeypatch):
    raw_issue = {
        "key": "DW-571",
        "fields": {
            "summary": "ok",
            "customfield_10050": {"type": "doc", "content": []},
        },
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=_FIELD_TABLE),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    result = json.loads(
        jira.jira_get_issue("DW-571", extra_fields="Freshdesk ticket", raw_fields=True)
    )

    # Raw mode fetches the value in the issue's own fields object; the
    # mapping is what tells a caller which key to read it under.
    assert result["extra_field_ids"] == {"Freshdesk ticket": "customfield_10050"}
    assert result["issue"]["fields"]["customfield_10050"] == {
        "type": "doc",
        "content": [],
    }
    assert "extra_field_values" not in result


def test_get_issue_resolves_the_cloud_id_once_when_naming_a_field(monkeypatch):
    raw_issue = {
        "key": "DW-571",
        "fields": {"summary": "ok", "customfield_10050": "139325"},
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=_FIELD_TABLE),
            MockResponse(json_data=raw_issue),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    jira.jira_get_issue("DW-571", extra_fields="Freshdesk ticket")

    # One accessible-resources call, then the field table and the issue --
    # both under the id it resolved, not a second lookup each.
    assert [call.kwargs["url"] for call in mock_request.call_args_list] == [
        jira.ACCESSIBLE_RESOURCES_URL,
        "https://api.atlassian.com/ex/jira/site-a/rest/api/2/field",
        "https://api.atlassian.com/ex/jira/site-a/rest/api/2/issue/DW-571",
    ]


def test_search_issues_projects_a_custom_field_named_by_name(monkeypatch):
    raw_issue = {
        "key": "DW-571",
        "fields": {
            "summary": "Freshdesk import",
            "customfield_10050": "139325",
        },
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=_FIELD_TABLE),
            MockResponse(json_data={"issues": [raw_issue]}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    raw_response = jira.jira_search_issues(
        '"Freshdesk ticket" ~ "139325"', extra_fields="Freshdesk ticket"
    )
    result = json.loads(raw_response)

    assert result["status"] == "success"
    assert result["extra_field_ids"] == {"Freshdesk ticket": "customfield_10050"}
    # Raw mode (the default) leaves the value where Jira put it.
    assert result["issues"][0]["fields"]["customfield_10050"] == "139325"
    assert "extra_field_values" not in result["issues"][0]
    search_call = mock_request.call_args_list[2]
    assert search_call.kwargs["params"]["jql"] == '"Freshdesk ticket" ~ "139325"'
    assert search_call.kwargs["params"]["fields"] == (
        f"{jira._SEARCH_ISSUE_FIELDS},customfield_10050"
    )
    # The mapping and any unresolved token are page-level facts, so they sit
    # with the counts ahead of the (much larger) issues list.
    assert list(result)[:2] == ["status", "total_count"]
    assert list(result).index("extra_field_ids") < list(result).index("issues")


def test_search_issues_projects_a_custom_field_into_each_summary(monkeypatch):
    adf_value = {
        "type": "doc",
        "version": 1,
        "content": [
            {"type": "paragraph", "content": [{"type": "text", "text": "139325"}]}
        ],
    }
    raw_issue = {
        "key": "DW-571",
        "fields": {
            "summary": "Freshdesk import",
            "customfield_10050": adf_value,
            "customfield_10060": "x" * (jira._SEARCH_EXTRA_FIELD_MAX_CHARS + 500),
        },
    }
    second_issue = {
        "key": "DW-572",
        "fields": {
            "summary": "Freshdesk import, second batch",
            "customfield_10050": "139326",
        },
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=_FIELD_TABLE),
                MockResponse(json_data={"issues": [raw_issue, second_issue]}),
            ]
        ),
    )

    result = json.loads(
        jira.jira_search_issues(
            "project = DW",
            raw_fields=False,
            extra_fields="Freshdesk ticket,cf[10060]",
        )
    )

    values = result["issues"][0]["extra_field_values"]
    # ADF rich text is flattened the same way jira_get_issue flattens it,
    # and a value too big for a page-sized cap is cut to a truncated string.
    assert values["Freshdesk ticket"] == "139325"
    assert values["cf[10060]"].endswith("[truncated]")
    assert len(values["cf[10060]"]) <= (
        jira._SEARCH_EXTRA_FIELD_MAX_CHARS + len("... [truncated]")
    )
    # Every issue in the page carries its own values for the fields asked
    # for, not just the first one.
    assert [
        issue["extra_field_values"]["Freshdesk ticket"] for issue in result["issues"]
    ] == ["139325", "139326"]


def test_search_issues_keeps_its_extra_fields_across_page_size_retries(
    monkeypatch,
):
    large_page = {
        "issues": [_raw_issue_with_summary(f"ENG-{i}", 200) for i in range(20)],
        "nextPageToken": "orig-next-token",
    }
    small_page = {
        "issues": [_raw_issue_with_summary(f"ENG-{i}", 200) for i in range(3)],
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=_FIELD_TABLE),
            MockResponse(json_data=large_page),
            MockResponse(json_data=small_page),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 2000)

    result = json.loads(
        jira.jira_search_issues("project = ENG", extra_fields="Freshdesk ticket")
    )

    # The field table is a per-site constant: one lookup serves every
    # page-size attempt, and each attempt asks for the same fields.
    urls = [call.kwargs["url"] for call in mock_request.call_args_list]
    assert urls.count("https://api.atlassian.com/ex/jira/site-a/rest/api/2/field") == 1
    search_calls = [
        call
        for call in mock_request.call_args_list
        if call.kwargs["url"].endswith("/rest/api/3/search/jql")
    ]
    assert len(search_calls) == 2
    for call in search_calls:
        assert call.kwargs["params"]["fields"] == (
            f"{jira._SEARCH_ISSUE_FIELDS},customfield_10050"
        )
    # The retried page is a normal success that still reports how the name
    # token was mapped, not merely one whose request asked for the field.
    assert result["status"] == "success"
    assert result["extra_field_ids"] == {"Freshdesk ticket": "customfield_10050"}


def test_search_issues_reports_an_unresolved_field_name_and_still_searches(
    monkeypatch,
):
    raw_issue = {"key": "DW-571", "fields": {"summary": "Freshdesk import"}}
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=_FIELD_TABLE),
            MockResponse(json_data={"issues": [raw_issue]}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_search_issues("project = DW", extra_fields="Nonexistent")
    )

    # JQL and extra_fields are independent: a token that resolved to no
    # field must not fail the search, only be reported.
    assert result["status"] == "success"
    assert result["unresolved_extra_fields"] == [
        {"field": "Nonexistent", "candidates": []}
    ]
    assert "extra_field_ids" not in result
    search_call = mock_request.call_args_list[2]
    assert search_call.kwargs["params"]["fields"] == jira._SEARCH_ISSUE_FIELDS


# Review follow-ups: field-table failures, id casing, quoted names, the
# extra_fields hints in the overflow error, per-issue truncation marks, and
# the extra-field bookkeeping once a small output budget forces a shrink.


def test_get_issue_passes_a_field_name_through_when_the_field_table_fails(
    monkeypatch, caplog
):
    raw_issue = {
        "key": "DW-571",
        "fields": {"summary": "ok", "Freshdesk ticket": "139325"},
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            requests.ConnectionError("boom"),
            MockResponse(json_data=raw_issue),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    with caplog.at_level(logging.WARNING, logger="jira-mcp"):
        result = json.loads(
            jira.jira_get_issue("DW-571", extra_fields="Freshdesk ticket")
        )

    # A field table that can't be fetched must not fail the call: the token
    # is passed through to the issue request as the id it was written as,
    # which is exactly what extra_fields did before it accepted names.
    assert result["status"] == "success"
    assert "unresolved_extra_fields" not in result
    assert result["extra_field_values"] == {"Freshdesk ticket": "139325"}
    assert mock_request.call_count == 3
    issue_call = mock_request.call_args_list[2]
    assert issue_call.kwargs["params"]["fields"] == (
        f"{jira._GET_ISSUE_FIELDS},Freshdesk ticket,"
        f"{jira._GET_ISSUE_CUSTOM_FIELDS_SELECTOR}"
    )
    # One warning, carrying the exception's type but not its message.
    assert "field table" in caplog.text
    assert "boom" not in caplog.text


def test_get_issue_passes_a_field_name_through_when_the_field_table_is_not_a_list(
    monkeypatch,
):
    raw_issue = {
        "key": "DW-571",
        "fields": {"summary": "ok", "Freshdesk ticket": "139325"},
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={}),
            MockResponse(json_data=raw_issue),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_get_issue("DW-571", extra_fields="Freshdesk ticket"))

    assert result["status"] == "success"
    assert "unresolved_extra_fields" not in result
    assert mock_request.call_count == 3
    issue_call = mock_request.call_args_list[2]
    assert issue_call.kwargs["params"]["fields"] == (
        f"{jira._GET_ISSUE_FIELDS},Freshdesk ticket,"
        f"{jira._GET_ISSUE_CUSTOM_FIELDS_SELECTOR}"
    )


def test_search_issues_passes_a_field_name_through_when_the_field_table_fails(
    monkeypatch,
):
    page = {
        "issues": [
            {"key": "DW-571", "fields": {"summary": "ok", "Freshdesk ticket": "139325"}}
        ]
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            requests.ConnectionError("boom"),
            MockResponse(json_data=page),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_search_issues("project = DW", extra_fields="Freshdesk ticket")
    )

    assert result["status"] == "success"
    assert "unresolved_extra_fields" not in result
    assert "extra_field_ids" not in result
    search_call = mock_request.call_args_list[2]
    assert search_call.kwargs["params"]["fields"] == (
        f"{jira._SEARCH_ISSUE_FIELDS},Freshdesk ticket"
    )


def test_search_issues_passes_a_field_name_through_when_the_field_table_is_not_a_list(
    monkeypatch,
):
    page = {
        "issues": [
            {"key": "DW-571", "fields": {"summary": "ok", "Freshdesk ticket": "139325"}}
        ]
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={}),
            MockResponse(json_data=page),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_search_issues("project = DW", extra_fields="Freshdesk ticket")
    )

    assert result["status"] == "success"
    assert "unresolved_extra_fields" not in result
    search_call = mock_request.call_args_list[2]
    assert search_call.kwargs["params"]["fields"] == (
        f"{jira._SEARCH_ISSUE_FIELDS},Freshdesk ticket"
    )


def test_get_issue_resolves_a_standard_field_id_the_field_table_knows(monkeypatch):
    # "votes" is not a customfield_* token, so it is looked up -- and the
    # table answers with itself. It stays the id it was written as (no
    # extra_field_ids entry for a token that already is its id), and the
    # value comes back under that token, as it did before names were
    # accepted.
    field_table = [
        *_FIELD_TABLE,
        {
            "id": "votes",
            "name": "Votes",
            "custom": False,
            "searchable": True,
            "clauseNames": ["votes"],
            "schema": {"type": "vote"},
        },
    ]
    raw_issue = {"key": "DW-571", "fields": {"summary": "ok", "votes": {"votes": 3}}}
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=field_table),
            MockResponse(json_data=raw_issue),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_get_issue("DW-571", extra_fields="votes"))

    assert result["status"] == "success"
    assert result["extra_field_values"] == {"votes": {"votes": 3}}
    assert "extra_field_ids" not in result
    assert "unresolved_extra_fields" not in result
    issue_call = mock_request.call_args_list[2]
    assert issue_call.kwargs["params"]["fields"] == (
        f"{jira._GET_ISSUE_FIELDS},votes,{jira._GET_ISSUE_CUSTOM_FIELDS_SELECTOR}"
    )


def test_search_issues_does_not_fetch_the_field_table_for_ids(monkeypatch):
    raw_issue = {"key": "DW-571", "fields": {"summary": "ok"}}
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"issues": [raw_issue]}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_search_issues(
            "project = DW", extra_fields="customfield_10050,cf[10060]"
        )
    )

    # A token that already spells a field id costs no field-table request.
    assert result["status"] == "success"
    assert [call.kwargs["url"] for call in mock_request.call_args_list] == [
        jira.ACCESSIBLE_RESOURCES_URL,
        "https://api.atlassian.com/ex/jira/site-a/rest/api/3/search/jql",
    ]
    assert result["extra_field_ids"] == {"cf[10060]": "customfield_10060"}
    search_call = mock_request.call_args_list[1]
    assert search_call.kwargs["params"]["fields"] == (
        f"{jira._SEARCH_ISSUE_FIELDS},customfield_10050,customfield_10060"
    )


#: A third field next to _FIELD_TABLE's own: a system field whose Jira id
#: is camelCase, so only a case-insensitive id match can find it.
_FIX_VERSIONS_FIELD = {
    "id": "fixVersions",
    "name": "Fix versions",
    "custom": False,
    "searchable": True,
    "clauseNames": ["fixVersion", "Fix versions"],
    "schema": {"type": "array", "items": "version"},
}


def test_search_issues_matches_a_field_id_case_insensitively(monkeypatch):
    raw_issue = {
        "key": "DW-571",
        "fields": {"summary": "ok", "fixVersions": [{"name": "1.0"}]},
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=[*_FIELD_TABLE, _FIX_VERSIONS_FIELD]),
            MockResponse(json_data={"issues": [raw_issue]}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_search_issues("project = DW", extra_fields="fixversions")
    )

    # The search does not project fixVersions by default, so it is fetched
    # -- under the field table's own spelling, which is what Jira's API
    # takes -- instead of landing in unresolved_extra_fields.
    assert result["status"] == "success"
    assert result["extra_field_ids"] == {"fixversions": "fixVersions"}
    assert "unresolved_extra_fields" not in result
    search_call = mock_request.call_args_list[2]
    assert search_call.kwargs["params"]["fields"] == (
        f"{jira._SEARCH_ISSUE_FIELDS},fixVersions"
    )


def test_get_issue_drops_a_default_field_id_matched_case_insensitively(monkeypatch):
    raw_issue = {
        "key": "DW-571",
        "fields": {"summary": "ok", "fixVersions": [{"name": "1.0"}]},
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=raw_issue),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_get_issue("DW-571", extra_fields="fixversions"))

    # fixVersions is already in jira_get_issue's default set, so the token
    # is dropped before any lookup -- no field-table request, no second
    # request for the field, no extra_field_values duplicate.
    assert result["issue"]["fix_versions"] == ["1.0"]
    assert "extra_field_values" not in result
    assert "extra_field_ids" not in result
    assert "unresolved_extra_fields" not in result
    assert [call.kwargs["url"] for call in mock_request.call_args_list] == [
        jira.ACCESSIBLE_RESOURCES_URL,
        "https://api.atlassian.com/ex/jira/site-a/rest/api/2/issue/DW-571",
    ]
    issue_call = mock_request.call_args_list[1]
    assert issue_call.kwargs["params"]["fields"] == (
        f"{jira._GET_ISSUE_FIELDS},{jira._GET_ISSUE_CUSTOM_FIELDS_SELECTOR}"
    )


def test_get_issue_accepts_a_quoted_field_name(monkeypatch):
    raw_issue = {
        "key": "DW-571",
        "fields": {"summary": "ok", "customfield_10050": "139325"},
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=_FIELD_TABLE),
            MockResponse(json_data=raw_issue),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    # The way JQL spells the name works as an extra_fields token too, and
    # the quotes are not part of the key it is reported under; an empty
    # quoted token (one pair of quotes, nothing between) is dropped.
    result = json.loads(
        jira.jira_get_issue("DW-571", extra_fields='"Freshdesk ticket",""')
    )

    assert result["status"] == "success"
    assert result["extra_field_values"] == {"Freshdesk ticket": "139325"}
    assert result["extra_field_ids"] == {"Freshdesk ticket": "customfield_10050"}
    issue_call = mock_request.call_args_list[2]
    assert issue_call.kwargs["params"]["fields"] == (
        f"{jira._GET_ISSUE_FIELDS},customfield_10050,"
        f"{jira._GET_ISSUE_CUSTOM_FIELDS_SELECTOR}"
    )


def _oversized_extra_field_page() -> dict:
    return {
        "issues": [
            {
                "key": "DW-571",
                "fields": {"summary": "ok", "customfield_10050": "x" * 5_000},
            }
        ]
    }


def test_search_issues_error_hints_at_fewer_extra_fields(monkeypatch):
    page = _oversized_extra_field_page()
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=_FIELD_TABLE),
            MockResponse(json_data=page),
            MockResponse(json_data=page),
            MockResponse(json_data=page),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 800)

    result = json.loads(
        jira.jira_search_issues("project = DW", extra_fields="Freshdesk ticket")
    )

    # A raw extra field's value alone can make even a one-issue page too
    # big, so the error names that too instead of only blaming the JQL.
    assert result["status"] == "error"
    assert "fewer extra_fields" in result["message"]
    assert "raw_fields=False" in result["message"]


def test_search_issues_error_omits_the_raw_fields_hint_when_summarizing(monkeypatch):
    page = _oversized_extra_field_page()
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=_FIELD_TABLE),
            MockResponse(json_data=page),
            MockResponse(json_data=page),
            MockResponse(json_data=page),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 800)

    result = json.loads(
        jira.jira_search_issues(
            "project = DW", extra_fields="Freshdesk ticket", raw_fields=False
        )
    )

    # The values are already capped in this mode, so suggesting
    # raw_fields=False would be wrong; asking for fewer fields still helps.
    assert result["status"] == "error"
    assert "fewer extra_fields" in result["message"]
    assert "raw_fields=False" not in result["message"]


def test_search_issues_marks_a_summary_whose_extra_field_value_was_cut(monkeypatch):
    cut_value = "x" * (jira._SEARCH_EXTRA_FIELD_MAX_CHARS + 500)
    page = {
        "issues": [
            {
                "key": "DW-571",
                "fields": {"summary": "big", "customfield_10060": cut_value},
            },
            {
                "key": "DW-572",
                "fields": {"summary": "small", "customfield_10060": "short"},
            },
        ]
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data={"issues": page["issues"]}),
            ]
        ),
    )

    result = json.loads(
        jira.jira_search_issues(
            "project = DW", extra_fields="cf[10060]", raw_fields=False
        )
    )

    # The cut is marked on the issue it happened to, so a value that reads
    # as a short string is not taken for the field's whole content; the
    # untruncated issue carries no flag at all.
    assert result["issues"][0]["extra_field_values"]["cf[10060]"].endswith(
        "[truncated]"
    )
    assert result["issues"][0]["extra_field_values_truncated"] is True
    assert "extra_field_values_truncated" not in result["issues"][1]


def test_get_issue_restores_extra_field_ids_when_it_still_fits(monkeypatch):
    # Too small for the whole extras block, so success_with_capped_dict's
    # last resort drops the bookkeeping -- but the mapping alone fits, and
    # without it a caller cannot tell which field the token named.
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 140)
    monkeypatch.setattr(jira_mcp_utils, "get_tool_max_output_length", lambda: 140)
    raw_issue = {
        "id": "1",
        "key": "DW-571",
        "fields": {"summary": "ok", "customfield_10050": "139325"},
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=_FIELD_TABLE),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    result = json.loads(jira.jira_get_issue("DW-571", extra_fields="Freshdesk ticket"))

    assert result["status"] == "success"
    assert result["extra_field_ids"] == {"Freshdesk ticket": "customfield_10050"}
    assert len(json.dumps(result)) <= 140


def test_get_issue_drops_extra_field_ids_instead_of_leaving_true(monkeypatch):
    # Small enough that the last resort degrades the mapping to a bare
    # `true`; restoring the real dict doesn't fit, so the key must be gone
    # entirely -- a missing key reads as "not returned", while `true` looks
    # like a value.
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 190)
    monkeypatch.setattr(jira_mcp_utils, "get_tool_max_output_length", lambda: 190)
    raw_issue = {
        "id": "1",
        "key": "DW-571",
        "fields": {"summary": "ok", "customfield_10050": "139325"},
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=_FIELD_TABLE),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    result = json.loads(jira.jira_get_issue("DW-571", extra_fields="Freshdesk ticket"))

    assert result["status"] == "success"
    assert "extra_field_ids" not in result
    assert len(json.dumps(result)) <= 190


def test_get_issue_raw_fields_keeps_extra_field_ids_when_it_fits(monkeypatch):
    # A small cap that still leaves room for the bookkeeping: it must come
    # back as the real mapping, not as a `true` placeholder.
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 116)
    monkeypatch.setattr(jira_mcp_utils, "get_tool_max_output_length", lambda: 116)
    raw_issue = {
        "id": "1",
        "key": "DW-571",
        "fields": {"summary": "ok", "customfield_10050": "139325"},
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=_FIELD_TABLE),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    result = json.loads(
        jira.jira_get_issue("DW-571", extra_fields="Freshdesk ticket", raw_fields=True)
    )

    assert result["status"] == "success"
    assert result["extra_field_ids"] == {"Freshdesk ticket": "customfield_10050"}
    assert len(json.dumps(result)) <= 116


def test_get_issue_raw_fields_drops_extra_field_ids_instead_of_leaving_true(
    monkeypatch,
):
    # The raw path goes through the same restore-or-drop: a mapping that
    # can't be restored to its real value is removed, not left as `true`.
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 88)
    monkeypatch.setattr(jira_mcp_utils, "get_tool_max_output_length", lambda: 88)
    raw_issue = {
        "id": "1",
        "key": "DW-571",
        "fields": {"summary": "ok", "customfield_10050": "139325"},
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=_FIELD_TABLE),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    result = json.loads(
        jira.jira_get_issue("DW-571", extra_fields="Freshdesk ticket", raw_fields=True)
    )

    assert result["status"] == "success"
    assert "extra_field_ids" not in result
    assert len(json.dumps(result)) <= 88


def test_list_fields_error_does_not_suggest_a_query(monkeypatch):
    # An empty list's response size is fixed, so a query cannot make it
    # fit -- the error must not tell the caller to pass one.
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 50)
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(return_value=MockResponse(json_data=[*_FIELD_TABLE])),
    )

    result = json.loads(jira.jira_list_fields(cloud_id="site-a"))

    assert result["status"] == "error"
    assert "output limit" in result["message"]
    assert "query" not in result["message"]


# Custom fields on jira_get_issue's default (summarized) response.


def test_get_issue_lists_the_custom_fields_with_values_by_default(monkeypatch):
    # The whole point of the feature: asking one question about an issue
    # must not require the model to guess a custom field's name first.
    raw_issue = {
        "id": "1",
        "key": "ENG-1",
        "names": {
            "customfield_10116": "GitHub Issue URL",
            "customfield_10019": "Story Points",
        },
        "fields": {
            "summary": "ok",
            "customfield_10116": "https://github.com/example/repo/issues/1",
            "customfield_10019": 5,
        },
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=raw_issue),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_get_issue("ENG-1"))

    # One request, the default field set plus the custom-fields selector,
    # asking for `names` in the same response.
    issue_calls = [
        call
        for call in mock_request.call_args_list
        if call.kwargs["url"].endswith("/rest/api/2/issue/ENG-1")
    ]
    assert len(issue_calls) == 1
    assert issue_calls[0].kwargs["params"] == {
        "fields": (
            f"{jira._GET_ISSUE_FIELDS},{jira._GET_ISSUE_CUSTOM_FIELDS_SELECTOR}"
        ),
        "expand": "names",
    }
    # No separate field-table request.
    assert not [
        call
        for call in mock_request.call_args_list
        if call.kwargs["url"].endswith("/rest/api/2/field")
    ]
    # Sorted by display name: "GitHub Issue URL" before "Story Points",
    # which is the reverse of sorting by field id.
    assert result["issue"]["custom_fields"] == [
        {
            "id": "customfield_10116",
            "name": "GitHub Issue URL",
            "value": "https://github.com/example/repo/issues/1",
        },
        {
            "id": "customfield_10019",
            "name": "Story Points",
            "value": 5,
        },
    ]
    assert "custom_fields_truncated" not in result


def test_get_issue_omits_custom_fields_that_hold_no_value(monkeypatch):
    # An empty custom field must not be listed as a row saying nothing:
    # the list is meant to answer "what is set here", and 0 is a real
    # value that still has to appear.
    raw_issue = {
        "id": "1",
        "key": "ENG-1",
        "fields": {
            "summary": "ok",
            "customfield_1": None,
            "customfield_2": "",
            "customfield_3": "   ",
            "customfield_4": [],
            "customfield_5": {},
            "customfield_6": [{"value": ""}],
            "customfield_7": [None],
            "customfield_8": 0,
        },
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    result = json.loads(jira.jira_get_issue("ENG-1"))

    assert result["issue"]["custom_fields"] == [
        {"id": "customfield_8", "name": None, "value": 0}
    ]


def test_get_issue_returns_an_empty_custom_fields_list_when_nothing_is_set(
    monkeypatch,
):
    # Always present, never a missing key: an empty list is the tool
    # saying "this issue really has no custom field with a value".
    raw_issue = {
        "id": "1",
        "key": "ENG-1",
        "fields": {"summary": "ok", "customfield_1": None, "customfield_2": ""},
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    result = json.loads(jira.jira_get_issue("ENG-1"))

    assert result["issue"]["custom_fields"] == []


def test_get_issue_simplifies_custom_field_values(monkeypatch):
    # Each field type Jira has a well-known shape for is reduced to the
    # part a reader wants, instead of echoing the whole nested object.
    rich_text = {
        "type": "doc",
        "version": 1,
        "content": [
            {
                "type": "paragraph",
                "content": [{"type": "text", "text": "Rich text body"}],
            }
        ],
    }
    raw_issue = {
        "id": "1",
        "key": "ENG-1",
        "fields": {
            "summary": "ok",
            "customfield_1": {"self": "https://x/1", "value": "High", "id": "1"},
            "customfield_2": {"value": "A", "child": {"value": "B"}},
            "customfield_3": {"accountId": "acc-1", "displayName": "Ann"},
            "customfield_4": [{"value": "a"}, {"value": "b"}],
            "customfield_5": [{"id": 1, "name": "Sprint 3", "state": "active"}],
            "customfield_6": rich_text,
            "customfield_7": 5,
        },
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    result = json.loads(jira.jira_get_issue("ENG-1"))
    values = {entry["id"]: entry["value"] for entry in result["issue"]["custom_fields"]}

    assert values == {
        "customfield_1": "High",
        "customfield_2": "A / B",
        "customfield_3": "Ann",
        "customfield_4": ["a", "b"],
        "customfield_5": ["Sprint 3"],
        "customfield_6": "Rich text body",
        "customfield_7": 5,
    }


def test_get_issue_lists_two_custom_fields_that_share_a_name(monkeypatch):
    # Jira allows two fields with the same name; both must be listed and
    # told apart by their id.
    raw_issue = {
        "id": "1",
        "key": "ENG-1",
        "names": {
            "customfield_10020": "Story Points",
            "customfield_10021": "Story Points",
        },
        "fields": {
            "summary": "ok",
            "customfield_10020": 3,
            "customfield_10021": 5,
        },
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    result = json.loads(jira.jira_get_issue("ENG-1"))

    assert result["issue"]["custom_fields"] == [
        {"id": "customfield_10020", "name": "Story Points", "value": 3},
        {"id": "customfield_10021", "name": "Story Points", "value": 5},
    ]


def test_get_issue_custom_fields_without_a_name_are_still_listed(monkeypatch):
    # A response that carried no `names` expansion: the id and value are
    # still worth returning, so the field is listed with name None.
    raw_issue = {
        "id": "1",
        "key": "ENG-1",
        "fields": {"summary": "ok", "customfield_10116": "https://example.invalid/1"},
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    result = json.loads(jira.jira_get_issue("ENG-1"))

    assert result["issue"]["custom_fields"] == [
        {
            "id": "customfield_10116",
            "name": None,
            "value": "https://example.invalid/1",
        }
    ]


def test_get_issue_custom_fields_exclude_system_fields(monkeypatch):
    # `*all` brings every system field back too; those are not custom
    # fields and must not be listed here.
    raw_issue = {
        "id": "1",
        "key": "ENG-1",
        "names": {"customfield_10050": "Freshdesk ticket"},
        "fields": {
            "summary": "ok",
            "votes": {"votes": 3, "hasVoted": False},
            "environment": "Production",
            "customfield_10050": "139325",
        },
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    result = json.loads(jira.jira_get_issue("ENG-1"))

    assert result["issue"]["custom_fields"] == [
        {"id": "customfield_10050", "name": "Freshdesk ticket", "value": "139325"}
    ]


def test_get_issue_caps_an_oversized_custom_field_value(monkeypatch):
    oversized = "x" * 5000
    raw_issue = {
        "id": "1",
        "key": "ENG-1",
        "fields": {"summary": "ok", "customfield_1": oversized},
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    result = json.loads(jira.jira_get_issue("ENG-1"))

    assert result["issue"]["custom_fields"] == [
        {
            "id": "customfield_1",
            "name": None,
            "value": jira.truncate_error_text(
                oversized, jira._CUSTOM_FIELD_VALUE_MAX_CHARS
            ),
        }
    ]
    assert result["custom_fields_truncated"] is True


def test_get_issue_marks_custom_fields_shortened_to_fit_the_output_cap(monkeypatch):
    # custom_fields lives inside `issue`, so success_with_capped_dict can
    # halve the list (or drop it entirely) to fit the budget -- long after
    # the per-value check above already said nothing was cut. Shrinking
    # the list has to be signalled too.
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 2000)
    monkeypatch.setattr(jira_mcp_utils, "get_tool_max_output_length", lambda: 2000)
    names = {f"customfield_{i}": f"Field {i:02d}" for i in range(40)}
    fields = {f"customfield_{i}": f"value-{i:02d}-" + "y" * 40 for i in range(40)}
    raw_issue = {
        "id": "1",
        "key": "ENG-1",
        "names": names,
        "fields": {"summary": "ok", **fields},
    }
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=[_SITE_A]),
                MockResponse(json_data=raw_issue),
            ]
        ),
    )

    raw_response = jira.jira_get_issue("ENG-1")
    result = json.loads(raw_response)

    assert result["status"] == "success"
    assert len(raw_response) <= 2000
    assert result["custom_fields_truncated"] is True
    returned = result["issue"].get("custom_fields", [])
    assert len(returned) < len(fields)


def test_get_issue_does_not_repeat_an_extra_fields_field_in_custom_fields(
    monkeypatch,
):
    # A field named in extra_fields is already reported, raw, under
    # extra_field_values; listing it again under custom_fields would spend
    # output budget on the same data twice.
    raw_issue = {
        "id": "1",
        "key": "ENG-1",
        "names": {
            "customfield_10116": "GitHub Issue URL",
            "customfield_10019": "Story Points",
        },
        "fields": {
            "summary": "ok",
            "customfield_10116": "https://github.com/example/repo/issues/1",
            "customfield_10019": 5,
        },
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=raw_issue),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_get_issue("ENG-1", extra_fields="customfield_10116"))

    assert result["extra_field_values"] == {
        "customfield_10116": "https://github.com/example/repo/issues/1"
    }
    assert result["issue"]["custom_fields"] == [
        {
            "id": "customfield_10019",
            "name": "Story Points",
            "value": 5,
        }
    ]
    issue_call = mock_request.call_args_list[1]
    assert issue_call.kwargs["params"]["fields"] == (
        f"{jira._GET_ISSUE_FIELDS},customfield_10116,"
        f"{jira._GET_ISSUE_CUSTOM_FIELDS_SELECTOR}"
    )


@pytest.mark.parametrize(
    ("field_id", "field_name", "excluded"),
    [
        ("comment", "Comment", "-comment"),
        ("worklog", "Worklog", "-worklog"),
        ("attachment", "Attachment", "-attachment"),
    ],
)
def test_get_issue_does_not_exclude_a_field_named_in_extra_fields(
    monkeypatch, field_id, field_name, excluded
):
    # The selector excludes comment/worklog/attachment because they are
    # unbounded; asking for one of them by name must not leave it
    # excluded, or Jira would drop the very value the caller asked for.
    raw_issue = {
        "id": "1",
        "key": "ENG-1",
        "fields": {"summary": "ok", field_id: {field_id: [{"id": "1"}], "total": 1}},
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=[{"id": field_id, "name": field_name}]),
            MockResponse(json_data=raw_issue),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_get_issue("ENG-1", extra_fields=field_id))

    assert result["extra_field_values"] == {
        field_id: {field_id: [{"id": "1"}], "total": 1}
    }
    issue_call = mock_request.call_args_list[2]
    requested_fields = issue_call.kwargs["params"]["fields"].split(",")
    assert excluded not in requested_fields
    assert "*all" in requested_fields
    for other in jira._GET_ISSUE_CUSTOM_FIELDS_SELECTOR.split(","):
        if other != excluded:
            assert other in requested_fields
    assert issue_call.kwargs["params"]["expand"] == "names"


def test_get_issue_keeps_the_all_selector_for_a_field_named_all(monkeypatch):
    # A field literally named "all" is not the `*all` selector. When the
    # field table can't be consulted the token is passed through as an id,
    # and matching it against the selector entries by name alone used to
    # drop `*all` itself -- leaving the summary in the exact state the
    # feature exists to avoid (no custom fields, no explanation).
    raw_issue = {
        "id": "1",
        "key": "ENG-1",
        "names": {"customfield_10116": "GitHub Issue URL"},
        "fields": {
            "summary": "ok",
            "customfield_10116": "https://github.com/example/repo/issues/1",
        },
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            requests.ConnectionError("boom"),
            MockResponse(json_data=raw_issue),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_get_issue("ENG-1", extra_fields="all"))

    assert result["status"] == "success"
    assert mock_request.call_count == 3
    issue_call = mock_request.call_args_list[2]
    requested_fields = issue_call.kwargs["params"]["fields"].split(",")
    assert "*all" in requested_fields
    for excluded in ("-comment", "-worklog", "-attachment"):
        assert excluded in requested_fields
    # The custom fields still come back as usual.
    assert result["issue"]["custom_fields"] == [
        {
            "id": "customfield_10116",
            "name": "GitHub Issue URL",
            "value": "https://github.com/example/repo/issues/1",
        }
    ]


def test_get_issue_raw_fields_requests_no_custom_fields_selector(monkeypatch):
    # raw_fields keeps the request exactly as it was -- no selector, no
    # names expansion -- and produces no custom_fields list.
    raw_issue = {
        "id": "1",
        "key": "ENG-1",
        "fields": {"summary": "ok", "customfield_1": "raw value"},
    }
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data=raw_issue),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_get_issue("ENG-1", raw_fields=True))

    issue_call = mock_request.call_args_list[1]
    assert issue_call.kwargs["params"] == {"fields": jira._GET_ISSUE_FIELDS}
    assert "custom_fields" not in result["issue"]
    assert "custom_fields_truncated" not in result


# The flag that reports a shortened custom_fields list has to fit inside
# the same budget it reports on: a response sized to the cap must not come
# back with the list dropped and only the generic truncated flag, which
# reads as "this issue has no custom field with a value".


def _issue_at_the_output_cap(description_length, custom_field_count):
    names = {}
    fields = {"summary": "ok", "description": "d" * description_length}
    for index in range(custom_field_count):
        field_id = f"customfield_{10000 + index}"
        names[field_id] = f"Field {index:02d}"
        fields[field_id] = f"value-{index:02d}"
    return {"id": "1", "key": "ENG-1", "names": names, "fields": fields}


def test_get_issue_reports_one_custom_field_shortened_at_the_output_cap(
    monkeypatch,
):
    # One short custom field and a description that fills the rest of the
    # 2,000-character budget: by the time the shrink pass has to give up
    # the list, fewer characters are left than the custom_fields_truncated
    # key itself takes, so patching the flag in afterwards used to fail
    # and hand back a bare "custom_fields": [] with no field-specific
    # marker -- which the tool contract reads as "no such field". The
    # description length where that happens depends on the other summary
    # fields, so scan the length across the budget rather than pinning one
    # value that an unrelated change could move out of the window.
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 2000)
    monkeypatch.setattr(jira_mcp_utils, "get_tool_max_output_length", lambda: 2000)

    shortened = 0
    for description_length in range(1200, 2001):
        monkeypatch.setattr(
            jira.requests,
            "request",
            Mock(
                side_effect=[
                    MockResponse(json_data=[_SITE_A]),
                    MockResponse(
                        json_data=_issue_at_the_output_cap(description_length, 1)
                    ),
                ]
            ),
        )

        raw_response = jira.jira_get_issue("ENG-1")
        result = json.loads(raw_response)

        assert len(raw_response) <= 2000
        returned = (result.get("issue") or {}).get("custom_fields")
        if not isinstance(returned, list) or len(returned) < 1:
            assert result.get("custom_fields_truncated") is True
            shortened += 1
    assert shortened > 0


def test_get_issue_reports_many_custom_fields_shortened_at_the_output_cap(
    monkeypatch,
):
    # Same scan with ten populated fields: the list now shrinks in
    # halving steps instead of disappearing in one, and every one of those
    # steps still has to be reported within the same cap.
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 2000)
    monkeypatch.setattr(jira_mcp_utils, "get_tool_max_output_length", lambda: 2000)

    shortened = 0
    for description_length in range(1200, 2001):
        monkeypatch.setattr(
            jira.requests,
            "request",
            Mock(
                side_effect=[
                    MockResponse(json_data=[_SITE_A]),
                    MockResponse(
                        json_data=_issue_at_the_output_cap(description_length, 10)
                    ),
                ]
            ),
        )

        raw_response = jira.jira_get_issue("ENG-1")
        result = json.loads(raw_response)

        assert len(raw_response) <= 2000
        returned = (result.get("issue") or {}).get("custom_fields")
        if not isinstance(returned, list) or len(returned) < 10:
            assert result.get("custom_fields_truncated") is True
            shortened += 1
    assert shortened > 0


def test_search_sends_current_status_questions_to_get_issue():
    doc = jira.jira_search_issues.__doc__
    text = " ".join(doc.split())
    assert "does not guarantee that this search is read-after-write consistent" in text
    assert "read it with jira_get_issue instead of quoting a search result" in text


# ---------------------------------------------------------------------------
# jira_create_issue: one issue per request (xorbitsai/xagent-saas#3882)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tool_name",
    [
        "jira_create_issue",
        "jira_add_comment",
        "jira_add_attachment",
    ],
)
def test_additive_write_tools_declare_non_idempotent_write(tool_name):
    """Repeating one of these adds a second issue/comment/attachment or moves
    the issue again, so they must declare idempotentHint=False: that is what
    enrolls them in the ReAct same-turn duplicate-write guard. Undeclared,
    a model that re-issues jira_create_issue in one turn creates an issue
    per call."""
    tool = jira.mcp._tool_manager.get_tool(tool_name)

    assert tool.annotations is not None
    assert tool.annotations.idempotentHint is False
    assert tool.annotations.destructiveHint is False


def test_transition_declares_a_non_idempotent_overwrite():
    """A transition overwrites the status, and a repeat moves the issue
    again: destructive and not idempotent, which still enrolls it in the
    duplicate-write guard."""
    tool = jira.mcp._tool_manager.get_tool("jira_transition_issue")

    assert tool.annotations is not None
    assert tool.annotations.destructiveHint is True
    assert tool.annotations.idempotentHint is False


@pytest.mark.parametrize("tool_name", ["jira_update_issue", "jira_delete_issue"])
def test_overwriting_write_tools_declare_destructive_idempotent(tool_name):
    tool = jira.mcp._tool_manager.get_tool(tool_name)

    assert tool.annotations is not None
    assert tool.annotations.destructiveHint is True
    assert tool.annotations.idempotentHint is True


def test_create_issue_schema_requires_description():
    tool = jira.mcp._tool_manager.get_tool("jira_create_issue")

    assert "description" in tool.parameters["required"]


@pytest.mark.parametrize("description", ["", "   ", "\n\t"])
def test_create_issue_rejects_blank_description(monkeypatch, description):
    mock_request = Mock()
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description=description
        )
    )

    assert result["status"] == "error"
    assert "description" in result["message"]
    mock_request.assert_not_called()


def _recent_page(*issues):
    return MockResponse(json_data={"issues": list(issues)})


def _hit(key, summary):
    return {
        "key": key,
        "id": key.split("-")[1],
        "fields": {"summary": summary, "status": {"name": "Backlog"}},
    }


def test_create_issue_returns_existing_issue_with_same_summary(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            _recent_page(
                _hit("ENG-7", "Other issue"),
                _hit("ENG-5", "  new   BUG "),
            ),
            MockResponse(json_data={"fields": {"description": "Login fails"}}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description="Steps"
        )
    )

    assert result["status"] == "duplicate"
    assert result["created"] is False
    assert result["existing_issue"]["key"] == "ENG-5"
    assert result["existing_issue"]["description_excerpt"] == "Login fails"
    assert "description_excerpt_truncated" not in result["existing_issue"]
    assert "duplicate_of='ENG-5'" in result["message"]
    methods = [c.kwargs["method"] for c in mock_request.call_args_list]
    assert "POST" not in methods
    search_call = mock_request.call_args_list[1]
    assert search_call.kwargs["url"].endswith("/site-a/rest/api/3/search/jql")
    params = search_call.kwargs["params"]
    # Open issues of any age: a request repeated weeks later still finds the
    # issue tracking it, while a closed one does not block a new copy.
    assert params["jql"] == (
        'project = "ENG" AND statusCategory != Done ORDER BY created DESC'
    )
    assert params["maxResults"] == jira.DUPLICATE_SCAN_LIMIT == jira.MAX_LIMIT
    assert params["fields"] == "summary,status,created"
    # Advisory: a short budget for the search and the excerpt read.
    assert search_call.kwargs["timeout"] == jira.DUPLICATE_CHECK_TIMEOUT_SECONDS
    read_call = mock_request.call_args_list[2]
    assert read_call.kwargs["timeout"] == jira.DUPLICATE_CHECK_TIMEOUT_SECONDS


def test_create_issue_creates_when_no_recent_issue_matches(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            _recent_page(_hit("ENG-7", "New bug in login")),
            MockResponse(json_data={"key": "ENG-8", "id": "10008"}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description="Steps"
        )
    )

    assert result["status"] == "success"
    assert result["issue"]["key"] == "ENG-8"
    create_call = mock_request.call_args_list[2]
    assert create_call.kwargs["method"] == "POST"
    assert create_call.kwargs["url"].endswith("/site-a/rest/api/2/issue")


def test_create_issue_duplicate_of_the_matching_key_creates_a_copy(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            _recent_page(_hit("ENG-5", "New bug")),
            MockResponse(json_data={"fields": {"description": "Login fails"}}),
            MockResponse(json_data={"key": "ENG-9", "id": "10009"}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="New bug",
            description="Steps",
            duplicate_of=" eng-5 ",
        )
    )

    assert result["status"] == "success"
    assert result["issue"]["key"] == "ENG-9"
    assert result["duplicate_of"] == "ENG-5"
    assert [c.kwargs["method"] for c in mock_request.call_args_list][-1] == "POST"


def test_create_issue_duplicate_of_a_possible_duplicate_creates_with_status(
    monkeypatch,
):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            _recent_page(_hit("ENG-5", "New bug in the login page")),
            MockResponse(json_data={"fields": {"description": "Login fails"}}),
            MockResponse(json_data={"key": "ENG-9", "id": "10009"}),
            _issue_in("Backlog"),
            _transitions(("31", "Plan it", "Scheduled")),
            MockResponse(status_code=204),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="New bug login page",
            description="Steps",
            components=["Backend"],
            status="Scheduled",
            duplicate_of="ENG-5",
        )
    )

    assert result["status"] == "success"
    assert result["duplicate_of"] == "ENG-5"
    create_call = mock_request.call_args_list[3]
    assert create_call.kwargs["method"] == "POST"
    assert create_call.kwargs["json"]["fields"]["components"] == [{"name": "Backend"}]
    assert result["status_set"] == "Scheduled"


def test_create_issue_duplicate_of_another_key_is_refused(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            _recent_page(_hit("ENG-5", "New bug")),
            MockResponse(json_data={"fields": {"description": "Login fails"}}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="New bug",
            description="Steps",
            duplicate_of="ENG-4",
        )
    )

    assert result["status"] == "duplicate"
    assert result["created"] is False
    assert result["existing_issue"]["key"] == "ENG-5"
    assert "ENG-5" in result["duplicate_of_refused"]
    assert "POST" not in [c.kwargs["method"] for c in mock_request.call_args_list]


def test_create_issue_duplicate_of_without_a_match_creates_as_usual(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            _recent_page(_hit("ENG-7", "Other issue")),
            MockResponse(json_data={"key": "ENG-9", "id": "10009"}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="New bug",
            description="Steps",
            duplicate_of="ENG-5",
        )
    )

    assert result["status"] == "success"
    assert "duplicate_of" not in result


def test_create_issue_has_no_switch_that_skips_the_duplicate_check():
    with pytest.raises(TypeError):
        jira.jira_create_issue(
            project_key="ENG",
            summary="New bug",
            description="Steps",
            allow_duplicate=True,
        )


def test_create_issue_doc_says_to_check_before_confirming_and_how_to_copy():
    doc = " ".join(jira.jira_create_issue.__doc__.split())
    assert "call with check_only=true" in doc
    assert "duplicate_of set to that existing issue's key" in doc
    assert (
        "Permission to write without confirming is not permission to duplicate" in doc
    )


def test_create_issue_still_creates_when_duplicate_check_fails(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(status_code=403, json_data={"errorMessages": ["no"]}),
            MockResponse(json_data={"key": "ENG-10", "id": "10010"}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description="Steps"
        )
    )

    assert result["status"] == "success"
    assert result["issue"]["key"] == "ENG-10"
    assert "duplicate check" in result["duplicate_check"]


def test_create_issue_duplicate_check_quotes_the_project_key(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data={"issues": []}),
            MockResponse(json_data={"key": "ENG-11", "id": "10011"}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    jira.jira_create_issue(
        project_key='EN"G\\',
        summary="New bug",
        description="Steps",
        cloud_id="site-a",
    )

    jql = mock_request.call_args_list[0].kwargs["params"]["jql"]
    # One backslash and one quote in the key, each escaped once.
    assert jql.startswith('project = "EN\\"G\\\\" AND ')


def test_create_issue_duplicate_reads_a_bounded_description_excerpt(monkeypatch):
    long_description = "x" * (jira.DUPLICATE_DESCRIPTION_EXCERPT_CHARS + 1)
    mock_request = Mock(
        side_effect=[
            _recent_page(_hit("ENG-5", "New bug")),
            MockResponse(json_data={"fields": {"description": long_description}}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description="Steps", cloud_id="site-a"
        )
    )

    existing = result["existing_issue"]
    assert len(existing["description_excerpt"]) == (
        jira.DUPLICATE_DESCRIPTION_EXCERPT_CHARS
    )
    assert existing["description_excerpt_truncated"] is True
    read_call = mock_request.call_args_list[1]
    assert read_call.kwargs["url"].endswith("/site-a/rest/api/2/issue/ENG-5")
    assert read_call.kwargs["params"] == {"fields": "description"}


def test_create_issue_duplicate_still_returned_when_excerpt_read_fails(monkeypatch):
    mock_request = Mock(
        side_effect=[
            _recent_page(_hit("ENG-5", "New bug")),
            MockResponse(status_code=404, json_data={"errorMessages": ["gone"]}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description="Steps", cloud_id="site-a"
        )
    )

    assert result["status"] == "duplicate"
    assert result["existing_issue"]["key"] == "ENG-5"
    assert "404" in result["existing_issue"]["description_excerpt_error"]
    assert "POST" not in [c.kwargs["method"] for c in mock_request.call_args_list]


def _screen_rejects_description():
    return MockResponse(
        status_code=400,
        json_data={
            "errorMessages": [],
            "errors": {
                "description": "Field 'description' cannot be set. It is not on "
                "the appropriate screen, or unknown."
            },
        },
    )


def test_create_issue_retries_without_description_the_screen_lacks(monkeypatch):
    mock_request = Mock(
        side_effect=[
            _recent_page(),
            _screen_rejects_description(),
            MockResponse(json_data={"key": "ENG-12", "id": "10012"}),
            MockResponse(json_data=[_SITE_A]),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description="Steps", cloud_id="site-a"
        )
    )

    assert result["status"] == "success"
    assert result["issue"]["key"] == "ENG-12"
    assert "created without it" in result["description_dropped"]
    assert "not on the appropriate screen" in result["description_dropped"]
    first, retry = mock_request.call_args_list[1:3]
    assert first.kwargs["json"]["fields"]["description"] == "Steps"
    assert "description" not in retry.kwargs["json"]["fields"]
    assert retry.kwargs["json"]["fields"]["summary"] == "New bug"


def test_create_issue_does_not_retry_other_rejections(monkeypatch):
    mock_request = Mock(
        side_effect=[
            _recent_page(),
            MockResponse(
                status_code=400,
                json_data={
                    "errors": {"priority": "Priority name 'Urgent' is not valid"}
                },
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="New bug",
            description="Steps",
            priority="Urgent",
            cloud_id="site-a",
        )
    )

    assert result["status"] == "error"
    assert "priority" in result["message"]
    assert mock_request.call_count == 2


def test_create_issue_rejects_description_over_jira_limit(monkeypatch):
    mock_request = Mock()
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="New bug",
            description="x" * (jira.JIRA_TEXT_FIELD_MAX_CHARS + 1),
            cloud_id="site-a",
        )
    )

    assert result["status"] == "error"
    assert str(jira.JIRA_TEXT_FIELD_MAX_CHARS) in result["message"]
    mock_request.assert_not_called()


def test_create_issue_sends_description_at_jira_limit(monkeypatch):
    description = "x" * jira.JIRA_TEXT_FIELD_MAX_CHARS
    mock_request = Mock(
        side_effect=[
            _recent_page(),
            MockResponse(json_data={"key": "ENG-13", "id": "10013"}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="New bug",
            description=description,
            cloud_id="site-a",
        )
    )

    assert result["status"] == "success"
    sent = mock_request.call_args_list[1].kwargs["json"]["fields"]["description"]
    assert sent == description


def test_create_issue_does_not_retry_a_non_400_over_description(monkeypatch):
    rejected = _screen_rejects_description()
    rejected.status_code = 403
    mock_request = Mock(side_effect=[_recent_page(), rejected])
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description="Steps", cloud_id="site-a"
        )
    )

    assert result["status"] == "error"
    assert mock_request.call_count == 2


def test_create_issue_reports_a_failed_retry_without_a_third_post(monkeypatch):
    mock_request = Mock(
        side_effect=[
            _recent_page(),
            _screen_rejects_description(),
            MockResponse(
                status_code=400,
                json_data={
                    "errors": {"priority": "Priority name 'Urgent' is not valid"}
                },
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="New bug",
            description="Steps",
            priority="Urgent",
            cloud_id="site-a",
        )
    )

    assert result["status"] == "error"
    assert "priority" in result["message"]
    methods = [c.kwargs["method"] for c in mock_request.call_args_list]
    assert methods.count("POST") == 2


def test_create_issue_duplicate_check_does_not_wait_out_a_429(monkeypatch):
    sleep = Mock()
    monkeypatch.setattr(jira.time, "sleep", sleep)
    mock_request = Mock(
        side_effect=[
            MockResponse(status_code=429, headers={"Retry-After": "20"}),
            MockResponse(json_data={"key": "ENG-14", "id": "10014"}),
            MockResponse(json_data=[_SITE_A]),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description="Steps", cloud_id="site-a"
        )
    )

    assert result["status"] == "success"
    assert "429" in result["duplicate_check"]
    sleep.assert_not_called()
    # The search, the create and the site-address lookup for the link.
    assert mock_request.call_count == 3


def test_create_issue_does_not_retry_when_other_fields_are_refused_too(monkeypatch):
    mock_request = Mock(
        side_effect=[
            _recent_page(),
            MockResponse(
                status_code=400,
                json_data={
                    "errors": {
                        "description": "Field 'description' cannot be set.",
                        "priority": "Priority name 'Urgent' is not valid",
                    }
                },
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="New bug",
            description="Steps",
            priority="Urgent",
            cloud_id="site-a",
        )
    )

    # Both refusals reach the model; nothing is retried.
    assert result["status"] == "error"
    assert "description" in result["message"]
    assert "priority" in result["message"]
    assert mock_request.call_count == 2


def test_create_issue_excerpt_read_does_not_wait_out_a_429(monkeypatch):
    sleep = Mock()
    monkeypatch.setattr(jira.time, "sleep", sleep)
    mock_request = Mock(
        side_effect=[
            _recent_page(_hit("ENG-5", "New bug")),
            MockResponse(status_code=429, headers={"Retry-After": "20"}),
            MockResponse(json_data=[_SITE_A]),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description="Steps", cloud_id="site-a"
        )
    )

    assert result["status"] == "duplicate"
    assert "429" in result["existing_issue"]["description_excerpt_error"]
    sleep.assert_not_called()
    # The search, the excerpt read and the site-address lookup for the link.
    assert mock_request.call_count == 3


# ---------------------------------------------------------------------------
# Similar summaries
# ---------------------------------------------------------------------------


def test_create_issue_flags_a_shortened_summary_as_possible_duplicate(monkeypatch):
    # The production case: a retry in the same turn trimmed the title.
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            _recent_page(
                _hit("ENG-7", "Update pricing of starter tiers"),
                _hit(
                    "ENG-1549",
                    "Jira ticket creation errors - 5 duplicate ITDEV-1544 to "
                    "1547 tickets raised by Toby",
                ),
            ),
            MockResponse(json_data={"fields": {"description": "Toby made 4 copies"}}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="Jira ticket creation errors - duplicate ITDEV tickets raised by Toby",
            description="Steps",
        )
    )

    assert result["status"] == "possible_duplicate"
    assert result["created"] is False
    assert result["existing_issue"]["key"] == "ENG-1549"
    assert result["existing_issue"]["description_excerpt"] == "Toby made 4 copies"
    assert "duplicate_of='ENG-1549'" in result["message"]
    assert "POST" not in [c.kwargs["method"] for c in mock_request.call_args_list]
    read_call = mock_request.call_args_list[2]
    assert read_call.kwargs["url"].endswith("/rest/api/2/issue/ENG-1549")
    assert read_call.kwargs["timeout"] == jira.DUPLICATE_CHECK_TIMEOUT_SECONDS


def test_create_issue_prefers_an_identical_summary_over_a_newer_similar_one(
    monkeypatch,
):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            _recent_page(
                _hit("ENG-9", "Login fails on Safari browser"),
                _hit("ENG-4", "Login fails on Safari"),
            ),
            MockResponse(json_data={"fields": {"description": "d"}}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="login fails on safari", description="d"
        )
    )

    assert result["status"] == "duplicate"
    assert result["existing_issue"]["key"] == "ENG-4"


def test_create_issue_similar_match_ignores_case_punctuation_and_filler_words(
    monkeypatch,
):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            _recent_page(_hit("ENG-4", "login fails in the Safari browser")),
            MockResponse(json_data={"fields": {"description": "d"}}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="Login: fails on Safari!", description="d"
        )
    )

    assert result["status"] == "possible_duplicate"
    assert result["existing_issue"]["key"] == "ENG-4"


@pytest.mark.parametrize(
    ("existing", "summary"),
    [
        # Swapping a word makes another issue, however long the title.
        ("Fix login bug on Android app", "Fix login bug on iOS app"),
        ("Weekly report 2026-12-04", "Weekly report 2026-12-11"),
        ("Onboard new hire Alice Smith", "Onboard new hire Bob Smith"),
        # Too few meaningful words to call titles similar.
        ("Update the docs for billing", "Update the docs"),
    ],
)
def test_create_issue_creates_when_no_summary_contains_the_other(
    monkeypatch, existing, summary
):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            _recent_page(_hit("ENG-4", existing)),
            MockResponse(json_data={"key": "ENG-8", "id": "10008"}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(project_key="ENG", summary=summary, description="d")
    )

    assert result["status"] == "success"
    assert result["issue"]["key"] == "ENG-8"


def test_create_issue_flags_a_longer_summary_containing_an_open_one(monkeypatch):
    # The other direction: the new title extends an open issue's.
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            _recent_page(_hit("ENG-4", "Billing export drops invoices")),
            MockResponse(json_data={"fields": {"description": "d"}}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="Billing export drops refunded invoices",
            description="d",
        )
    )

    assert result["status"] == "possible_duplicate"
    assert result["existing_issue"]["key"] == "ENG-4"


def test_create_issue_returns_the_newest_of_two_similar_issues(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            _recent_page(
                _hit("ENG-9", "Login fails on Safari browser"),
                _hit("ENG-4", "Login fails on Safari browser again"),
            ),
            MockResponse(json_data={"fields": {"description": "d"}}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="Login fails on Safari", description="d"
        )
    )

    assert result["status"] == "possible_duplicate"
    assert result["existing_issue"]["key"] == "ENG-9"


def test_create_issue_flags_the_same_words_in_another_order(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            _recent_page(_hit("ENG-4", "Login fails on Safari")),
            MockResponse(json_data={"fields": {"description": "d"}}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="Safari: login fails", description="d"
        )
    )

    assert result["status"] == "possible_duplicate"
    assert result["existing_issue"]["key"] == "ENG-4"


# ---------------------------------------------------------------------------
# Components and status
# ---------------------------------------------------------------------------


def test_get_project_options_encodes_the_project_key(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[]),
            MockResponse(json_data=[]),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    jira.jira_get_project_options(project_key="A/../B", cloud_id="site-a")

    assert (
        "/project/A%2F..%2FB/components" in mock_request.call_args_list[0].kwargs["url"]
    )


def test_create_issue_sends_components(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"issues": []}),
            MockResponse(json_data={"key": "ENG-2", "id": "10002"}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="New bug",
            description="Steps",
            components=["Backend", "Frontend"],
        )
    )

    assert result["status"] == "success"
    fields = mock_request.call_args_list[2].kwargs["json"]["fields"]
    assert fields["components"] == [{"name": "Backend"}, {"name": "Frontend"}]


def test_create_issue_rejects_blank_component(monkeypatch):
    mock_request = Mock()
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description="d", components=[" "]
        )
    )

    assert result["status"] == "error"
    assert "components" in result["message"]
    mock_request.assert_not_called()


def _transitions(*pairs):
    return MockResponse(
        json_data={
            "transitions": [
                {"id": tid, "name": name, "to": {"name": to}} for tid, name, to in pairs
            ]
        }
    )


def _issue_in(status):
    return MockResponse(json_data={"fields": {"status": {"name": status}}})


def test_create_issue_skips_status_change_for_a_duplicate(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"issues": [_hit("ENG-5", "Parser leaks tags")]}),
            MockResponse(json_data={"fields": {"description": "Steps"}}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="Parser leaks tags",
            description="Steps",
            status="Scheduled",
        )
    )

    assert result["status"] == "duplicate"
    assert "POST" not in [c.kwargs["method"] for c in mock_request.call_args_list]
    assert mock_request.call_count == 3


def test_update_issue_adds_and_removes_components(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(status_code=204),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_update_issue(
            "ENG-9", add_components=["Backend"], remove_components=["Frontend"]
        )
    )

    assert result["status"] == "success"
    body = mock_request.call_args_list[1].kwargs["json"]
    assert body == {
        "update": {
            "components": [
                {"add": {"name": "Backend"}},
                {"remove": {"name": "Frontend"}},
            ]
        }
    }


def _create_with_status(monkeypatch, status, *after_create):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data={"issues": []}),
            MockResponse(json_data={"key": "ENG-9", "id": "10009"}),
            *after_create,
            # The site-address lookup for the link comes last.
            MockResponse(json_data=[_SITE_A]),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)
    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="Parser leaks tags",
            description="Steps",
            status=status,
            cloud_id="site-a",
        )
    )
    return result, mock_request


def test_create_issue_status_reports_missing_issue_key(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data={"issues": []}),
            MockResponse(json_data={"id": "10009"}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="Parser leaks tags",
            description="Steps",
            status="Scheduled",
            cloud_id="site-a",
        )
    )

    assert result["status"] == "success"
    assert "key" in result["status_error"]
    assert mock_request.call_count == 2


def test_list_transitions_includes_the_status_each_leads_to(monkeypatch):
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(side_effect=[_transitions(("11", "Plan it", "Scheduled"))]),
    )

    result = json.loads(jira.jira_list_transitions("ENG-1", cloud_id="site-a"))

    assert result["transitions"] == [{"id": "11", "name": "Plan it", "to": "Scheduled"}]


def test_transition_issue_prefers_a_transition_name_over_a_status_name(monkeypatch):
    mock_request = Mock(
        side_effect=[
            _transitions(("11", "Plan it", "Review"), ("21", "Review", "Done")),
            MockResponse(status_code=204),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    jira.jira_transition_issue("ENG-1", "Review", cloud_id="site-a")

    assert mock_request.call_args_list[1].kwargs["json"] == {"transition": {"id": "21"}}


def test_update_issue_sets_labels_and_components_together(monkeypatch):
    mock_request = Mock(side_effect=[MockResponse(status_code=204)])
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_update_issue(
            "ENG-9",
            add_labels=["mvp"],
            add_components=["Backend"],
            cloud_id="site-a",
        )
    )

    assert result["status"] == "success"
    update = mock_request.call_args_list[0].kwargs["json"]["update"]
    assert update["labels"] == [{"add": "mvp"}]
    assert update["components"] == [{"add": {"name": "Backend"}}]


def test_transition_issue_lists_where_each_available_transition_leads(monkeypatch):
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(
                    json_data={
                        "transitions": [
                            {
                                "id": "11",
                                "name": "Plan it",
                                "to": {"name": "Scheduled"},
                            },
                            {"id": "21", "name": "Close"},
                        ]
                    }
                )
            ]
        ),
    )

    result = json.loads(jira.jira_transition_issue("ENG-1", "Nope", cloud_id="site-a"))

    assert result["status"] == "error"
    assert result["message"].endswith(
        "Available transitions: Plan it -> Scheduled, Close"
    )


def _transition_without_target(tid, name):
    return {"id": tid, "name": name}


def _raw_transitions(*transitions):
    return MockResponse(json_data={"transitions": list(transitions)})


def _posts(mock_request):
    return [c for c in mock_request.call_args_list if c.kwargs["method"] == "POST"]


def test_get_project_options_groups_statuses_by_workflow(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(
                json_data=[
                    {"id": "10001", "name": "Backend", "self": "x"},
                    {"id": "10002", "name": "Frontend", "lead": {"x": 1}},
                ]
            ),
            MockResponse(
                json_data=[
                    {
                        "id": "1",
                        "name": "Task",
                        "subtask": False,
                        "statuses": [
                            {"id": "10006", "name": "Backlog"},
                            {"id": "10007", "name": "Scheduled"},
                        ],
                    },
                    {
                        "id": "2",
                        "name": "Bug",
                        "statuses": [{"id": "10006", "name": "Backlog"}],
                    },
                    {
                        "id": "3",
                        "name": "Story",
                        "statuses": [
                            {"id": "10006", "name": "Backlog"},
                            {"id": "10007", "name": "Scheduled"},
                        ],
                    },
                ]
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(jira.jira_get_project_options(project_key="ENG"))

    assert result["status"] == "success"
    assert result["components"] == [
        {"id": "10001", "name": "Backend"},
        {"id": "10002", "name": "Frontend"},
    ]
    # Types sharing a set of statuses are listed once.
    assert result["workflows"] == [
        {"issue_types": ["Task", "Story"], "statuses": ["Backlog", "Scheduled"]},
        {"issue_types": ["Bug"], "statuses": ["Backlog"]},
    ]
    assert result["truncated"] is False
    urls = [c.kwargs["url"] for c in mock_request.call_args_list[1:]]
    assert urls[0].endswith("/site-a/rest/api/2/project/ENG/components")
    assert urls[1].endswith("/site-a/rest/api/2/project/ENG/statuses")


def test_get_project_options_shrinks_to_fit_the_output_limit(monkeypatch):
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 1500)
    components = [{"id": str(i), "name": f"Component {i:03d}"} for i in range(200)]
    types = [{"name": "Task", "statuses": [{"name": "Backlog"}]}]
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(
            side_effect=[
                MockResponse(json_data=components),
                MockResponse(json_data=types),
            ]
        ),
    )

    raw = jira.jira_get_project_options(project_key="ENG", cloud_id="site-a")

    assert len(raw) <= 1500
    result = json.loads(raw)
    assert result["truncated"] is True
    assert 0 < len(result["components"]) < 200
    assert result["workflows"] == [{"issue_types": ["Task"], "statuses": ["Backlog"]}]


@pytest.mark.parametrize(
    "responses",
    [
        [MockResponse(json_data={"errorMessages": ["x"]}), MockResponse(json_data=[])],
        [MockResponse(status_code=404, json_data={"errorMessages": ["No project"]})],
    ],
)
def test_get_project_options_reports_a_bad_response(monkeypatch, responses):
    monkeypatch.setattr(jira.requests, "request", Mock(side_effect=responses))

    result = json.loads(
        jira.jira_get_project_options(project_key="ENG", cloud_id="site-a")
    )

    assert result["status"] == "error"


def test_create_issue_moves_new_issue_to_requested_status(monkeypatch):
    result, mock_request = _create_with_status(
        monkeypatch,
        "scheduled",
        _issue_in("Backlog"),
        _transitions(("11", "Plan it", "Scheduled"), ("21", "Start", "In Dev")),
        MockResponse(status_code=204),
    )

    assert result["status"] == "success"
    assert result["issue"]["key"] == "ENG-9"
    assert result["status_set"] == "Scheduled"
    assert "status_note" not in result
    read_call = mock_request.call_args_list[2]
    assert read_call.kwargs["url"].endswith("/site-a/rest/api/2/issue/ENG-9")
    assert read_call.kwargs["params"] == {"fields": "status"}
    post = mock_request.call_args_list[4]
    assert post.kwargs["method"] == "POST"
    assert post.kwargs["url"].endswith("/rest/api/2/issue/ENG-9/transitions")
    assert post.kwargs["json"] == {"transition": {"id": "11"}}


def test_create_issue_does_not_move_an_issue_already_in_the_status(monkeypatch):
    # No self-transition: it would re-run the transition's post-functions.
    result, mock_request = _create_with_status(
        monkeypatch, "backlog", _issue_in("Backlog")
    )

    assert result["status_set"] == "Backlog"
    assert "status_error" not in result
    assert len(_posts(mock_request)) == 1
    # Search, create, status read and the site-address lookup for the link.
    assert mock_request.call_count == 4


def test_create_issue_reports_status_it_could_not_reach(monkeypatch):
    result, mock_request = _create_with_status(
        monkeypatch,
        "Scheduled",
        _issue_in("Backlog"),
        _transitions(("21", "Start", "In Dev")),
    )

    # The issue exists either way; the caller must hear both facts.
    assert result["status"] == "success"
    assert result["issue"]["key"] == "ENG-9"
    assert "status_set" not in result
    assert "Scheduled" in result["status_error"]
    assert "Start -> In Dev" in result["status_error"]
    assert "(Backlog)" in result["status_error"]
    assert "jira_transition_issue" in result["status_error"]
    assert len(_posts(mock_request)) == 1


def test_create_issue_does_not_pick_among_transitions_into_the_status(monkeypatch):
    result, mock_request = _create_with_status(
        monkeypatch,
        "Closed",
        _issue_in("In Dev"),
        _transitions(("31", "Done", "Closed"), ("41", "Won't Do", "Closed")),
    )

    assert "status_set" not in result
    assert "Done -> Closed" in result["status_error"]
    assert "Won't Do -> Closed" in result["status_error"]
    assert len(_posts(mock_request)) == 1


def test_create_issue_never_applies_a_named_transition_leading_elsewhere(
    monkeypatch,
):
    result, mock_request = _create_with_status(
        monkeypatch,
        "Done",
        _issue_in("To Do"),
        _transitions(("21", "Start", "In Dev"), ("31", "Done", "Closed")),
    )

    assert "status_set" not in result
    assert "Done -> Closed" in result["status_error"]
    assert len(_posts(mock_request)) == 1


def test_create_issue_applies_a_named_transition_without_a_target(monkeypatch):
    result, mock_request = _create_with_status(
        monkeypatch,
        "Done",
        _issue_in("To Do"),
        _raw_transitions(_transition_without_target("31", "Done")),
        MockResponse(status_code=204),
    )

    # Jira does not say where it leads, so success is not claimed.
    assert "status_set" not in result
    assert "status_error" not in result
    assert "jira_get_issue" in result["status_note"]
    assert mock_request.call_args_list[4].kwargs["json"] == {"transition": {"id": "31"}}


def test_create_issue_does_not_pick_among_named_transitions_without_a_target(
    monkeypatch,
):
    result, mock_request = _create_with_status(
        monkeypatch,
        "Done",
        _issue_in("To Do"),
        _raw_transitions(
            _transition_without_target("31", "Done"),
            _transition_without_target("32", "done"),
        ),
    )

    assert "status_set" not in result
    assert "several transitions" in result["status_error"]
    assert len(_posts(mock_request)) == 1


def test_create_issue_target_match_beats_a_transition_named_like_the_status(
    monkeypatch,
):
    result, mock_request = _create_with_status(
        monkeypatch,
        "Scheduled",
        _issue_in("Backlog"),
        _raw_transitions(
            _transition_without_target("31", "Scheduled"),
            {"id": "11", "name": "Plan it", "to": {"name": "Scheduled"}},
        ),
        MockResponse(status_code=204),
    )

    assert result["status_set"] == "Scheduled"
    assert mock_request.call_args_list[4].kwargs["json"] == {"transition": {"id": "11"}}


def test_create_issue_status_unknown_when_transition_gets_no_answer(monkeypatch):
    result, _ = _create_with_status(
        monkeypatch,
        "Scheduled",
        _issue_in("Backlog"),
        _transitions(("11", "Plan it", "Scheduled")),
        requests.exceptions.ReadTimeout("read timed out"),
    )

    assert result["status"] == "success"
    assert "status_set" not in result
    assert "unknown" in result["status_error"]
    assert "not moved" not in result["status_error"]


@pytest.mark.parametrize("status_code", [500, 504])
def test_create_issue_status_unknown_when_jira_answers_with_a_5xx(
    monkeypatch, status_code
):
    result, _ = _create_with_status(
        monkeypatch,
        "Scheduled",
        _issue_in("Backlog"),
        _transitions(("11", "Plan it", "Scheduled")),
        MockResponse(status_code=status_code, text="Server error"),
    )

    assert "status_set" not in result
    assert "unknown" in result["status_error"]
    assert "not moved" not in result["status_error"]


@pytest.mark.parametrize("status_code", [400, 429, 499])
def test_create_issue_status_rejected_by_jira_reports_not_moved(
    monkeypatch, status_code
):
    # A 4xx is Jira refusing the transition: it did not happen. (The 429
    # here has no Retry-After, so it is not retried.)
    result, _ = _create_with_status(
        monkeypatch,
        "Scheduled",
        _issue_in("Backlog"),
        _transitions(("11", "Plan it", "Scheduled")),
        MockResponse(
            status_code=status_code, json_data={"errorMessages": ["Field required"]}
        ),
    )

    assert "not moved" in result["status_error"]
    assert "Field required" in result["status_error"]


def test_create_issue_status_reports_transitions_read_failure(monkeypatch):
    result, _ = _create_with_status(
        monkeypatch,
        "Scheduled",
        _issue_in("Backlog"),
        MockResponse(status_code=403, json_data={"errorMessages": ["no"]}),
    )

    assert result["issue"]["key"] == "ENG-9"
    assert "not moved" in result["status_error"]
    assert "403" in result["status_error"]


def test_create_issue_status_error_when_current_status_unreadable(monkeypatch):
    result, _ = _create_with_status(
        monkeypatch,
        "Scheduled",
        MockResponse(status_code=403, json_data={"errorMessages": ["no"]}),
        _transitions(("21", "Start", "In Dev")),
    )

    assert "not moved" in result["status_error"]
    assert "(unknown)" in result["status_error"]


def test_create_issue_duplicate_says_components_and_status_were_not_applied(
    monkeypatch,
):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data={"issues": [_hit("ENG-5", "Parser leaks tags")]}),
            MockResponse(json_data={"fields": {"description": "Steps"}}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="Parser leaks tags",
            description="Steps",
            components=["Backend"],
            status="Scheduled",
            cloud_id="site-a",
        )
    )

    assert result["status"] == "duplicate"
    assert "components and status" in result["not_applied"]
    assert "ENG-5" in result["not_applied"]


def test_create_issue_duplicate_without_components_or_status_has_no_note(
    monkeypatch,
):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data={"issues": [_hit("ENG-5", "Parser leaks tags")]}),
            MockResponse(json_data={"fields": {"description": "Steps"}}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="Parser leaks tags",
            description="Steps",
            cloud_id="site-a",
        )
    )

    assert result["status"] == "duplicate"
    assert "not_applied" not in result


def test_transition_issue_moves_to_a_status(monkeypatch):
    mock_request = Mock(
        side_effect=[
            _issue_in("Backlog"),
            _transitions(("21", "Start", "In Dev"), ("11", "Plan it", "Scheduled")),
            MockResponse(status_code=204),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_transition_issue("ENG-1", status="scheduled", cloud_id="site-a")
    )

    assert result["status"] == "success"
    assert result["status_set"] == "Scheduled"
    assert mock_request.call_args_list[2].kwargs["json"] == {"transition": {"id": "11"}}


def test_transition_issue_by_status_reports_ambiguity_as_an_error(monkeypatch):
    mock_request = Mock(
        side_effect=[
            _issue_in("In Dev"),
            _transitions(("31", "Done", "Closed"), ("41", "Won't Do", "Closed")),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_transition_issue("ENG-1", status="Closed", cloud_id="site-a")
    )

    assert result["status"] == "error"
    assert "Done -> Closed" in result["message"]
    assert "Won't Do -> Closed" in result["message"]
    assert _posts(mock_request) == []


def test_transition_issue_by_status_already_there_posts_nothing(monkeypatch):
    mock_request = Mock(side_effect=[_issue_in("Scheduled")])
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_transition_issue("ENG-1", status="Scheduled", cloud_id="site-a")
    )

    assert result["status_set"] == "Scheduled"
    assert mock_request.call_count == 1


def test_transition_issue_name_does_not_fall_back_to_a_status(monkeypatch):
    # A transition name means that transition; a status is passed as status.
    mock_request = Mock(side_effect=[_transitions(("11", "Plan it", "Scheduled"))])
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_transition_issue("ENG-1", "Scheduled", cloud_id="site-a")
    )

    assert result["status"] == "error"
    assert "Plan it -> Scheduled" in result["message"]
    assert _posts(mock_request) == []


@pytest.mark.parametrize(
    "kwargs", [{}, {"transition_name": "Start", "status": "In Dev"}]
)
def test_transition_issue_needs_exactly_one_of_name_and_status(monkeypatch, kwargs):
    mock_request = Mock()
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_transition_issue("ENG-1", cloud_id="site-a", **kwargs)
    )

    assert result["status"] == "error"
    mock_request.assert_not_called()


@pytest.mark.parametrize("field", ["add_components", "remove_components"])
def test_update_issue_rejects_a_blank_component_name(monkeypatch, field):
    mock_request = Mock()
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_update_issue("ENG-9", cloud_id="site-a", **{field: ["Backend", " "]})
    )

    assert result["status"] == "error"
    assert field in result["message"]
    mock_request.assert_not_called()


def test_get_project_options_shrinks_workflows_when_components_are_not_enough(
    monkeypatch,
):
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 1500)
    types = [
        {"name": f"Type {i:03d}", "statuses": [{"name": f"Status {i:03d}"}]}
        for i in range(100)
    ]
    monkeypatch.setattr(
        jira.requests,
        "request",
        Mock(side_effect=[MockResponse(json_data=[]), MockResponse(json_data=types)]),
    )

    raw = jira.jira_get_project_options(project_key="ENG", cloud_id="site-a")

    assert len(raw) <= 1500
    result = json.loads(raw)
    assert result["truncated"] is True
    assert 0 < len(result["workflows"]) < 100


def test_transition_issue_rejects_a_blank_status(monkeypatch):
    mock_request = Mock()
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_transition_issue("ENG-1", status=" ", cloud_id="site-a")
    )

    assert result["status"] == "error"
    assert "status" in result["message"]
    mock_request.assert_not_called()


def test_transition_issue_by_status_reports_an_unknown_outcome(monkeypatch):
    mock_request = Mock(
        side_effect=[
            _issue_in("Backlog"),
            _transitions(("11", "Plan it", "Scheduled")),
            requests.exceptions.ReadTimeout("read timed out"),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_transition_issue("ENG-1", status="Scheduled", cloud_id="site-a")
    )

    assert result["status"] == "error"
    assert result["message"].startswith("Whether ENG-1 moved to 'Scheduled'")
    assert "jira_get_issue" in result["message"]


def test_transition_issue_by_status_notes_an_unknown_destination(monkeypatch):
    mock_request = Mock(
        side_effect=[
            _issue_in("To Do"),
            _raw_transitions(_transition_without_target("31", "Done")),
            MockResponse(status_code=204),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_transition_issue("ENG-1", status="Done", cloud_id="site-a")
    )

    assert result["status"] == "success"
    assert "status_set" not in result
    assert "jira_get_issue" in result["status_note"]


def test_transition_issue_by_status_does_not_claim_a_missing_issue_exists(
    monkeypatch,
):
    mock_request = Mock(
        side_effect=[
            MockResponse(status_code=404, json_data={"errorMessages": ["No issue."]}),
            MockResponse(status_code=404, json_data={"errorMessages": ["No issue."]}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_transition_issue("ENG-404", status="Done", cloud_id="site-a")
    )

    assert result["status"] == "error"
    assert result["message"].startswith("ENG-404 was not moved to 'Done'")
    assert "exists" not in result["message"]
    assert ".." not in result["message"]


@pytest.mark.parametrize(
    ("kwargs", "phrase"),
    [
        ({"components": ["Backend"]}, "requested components were not applied"),
        ({"status": "Scheduled"}, "requested status was not applied"),
    ],
)
def test_create_issue_duplicate_note_names_what_was_not_applied(
    monkeypatch, kwargs, phrase
):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data={"issues": [_hit("ENG-5", "Parser leaks tags")]}),
            MockResponse(json_data={"fields": {"description": "Steps"}}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="Parser leaks tags",
            description="Steps",
            cloud_id="site-a",
            **kwargs,
        )
    )

    assert phrase in result["not_applied"]


# --- The created or existing issue's web link (ITDEV-1623 UAT) ---------------


def test_create_issue_returns_the_new_issues_web_link(monkeypatch):
    # The site's own address comes from the accessible-resources lookup that
    # already resolves an omitted cloud_id, so the link costs no extra call.
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"issues": []}),
            MockResponse(
                json_data={
                    "key": "ENG-2",
                    "id": "10002",
                    "self": "https://api.atlassian.com/ex/jira/site-a/rest/api/2/issue/10002",
                }
            ),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description="Steps"
        )
    )

    assert result["status"] == "success"
    assert result["issue_url"] == "https://acme.atlassian.net/browse/ENG-2"
    assert mock_request.call_count == 3


def test_create_issue_duplicate_returns_the_existing_issues_web_link(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            _recent_page(_hit("ENG-5", "New bug")),
            MockResponse(json_data={"fields": {"description": "Login fails"}}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description="Steps"
        )
    )

    assert result["status"] == "duplicate"
    assert result["existing_issue"]["url"] == "https://acme.atlassian.net/browse/ENG-5"
    assert mock_request.call_count == 3


def test_create_issue_with_explicit_cloud_id_looks_up_the_site_address(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data={"issues": []}),
            MockResponse(json_data={"key": "ENG-2", "id": "10002"}),
            MockResponse(json_data=[_SITE_A, _SITE_B]),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="New bug",
            description="Steps",
            cloud_id="site-b",
        )
    )

    assert result["status"] == "success"
    assert result["issue_url"] == "https://beta.atlassian.net/browse/ENG-2"
    assert mock_request.call_args_list[2].kwargs["url"] == jira.ACCESSIBLE_RESOURCES_URL


def test_create_issue_still_succeeds_when_the_site_address_is_unavailable(
    monkeypatch,
):
    # The issue exists either way: a failed address lookup only leaves the
    # link out.
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data={"issues": []}),
            MockResponse(json_data={"key": "ENG-2", "id": "10002"}),
            MockResponse(status_code=500, json_data={"errorMessages": ["boom"]}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="New bug",
            description="Steps",
            cloud_id="site-a",
        )
    )

    assert result["status"] == "success"
    assert result["issue"]["key"] == "ENG-2"
    assert "issue_url" not in result


@pytest.mark.parametrize(
    "site_url",
    [None, "", "http://acme.atlassian.net", "javascript:alert(1)", 42],
)
def test_create_issue_leaves_out_a_link_built_on_an_unusable_site_address(
    monkeypatch, site_url
):
    site = {"id": "site-a", "name": "Acme", "url": site_url}
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[site]),
            MockResponse(json_data={"issues": []}),
            MockResponse(json_data={"key": "ENG-2", "id": "10002"}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description="Steps"
        )
    )

    assert result["status"] == "success"
    assert "issue_url" not in result


def test_create_issue_does_not_build_a_link_from_an_unexpected_key(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"issues": []}),
            MockResponse(json_data={"key": "../../admin", "id": "10002"}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description="Steps"
        )
    )

    assert result["status"] == "success"
    assert "issue_url" not in result


def test_create_issue_docstring_asks_for_the_link_in_the_reply():
    doc = jira.jira_create_issue.__doc__ or ""
    assert "issue_url" in doc
    assert "existing_issue.url" in doc
    assert "issue.self" in doc


def test_create_issue_site_address_lookup_does_not_wait_out_a_429(monkeypatch):
    # The link is a convenience: a rate-limited lookup leaves it out at once
    # instead of holding the reply for the Retry-After.
    sleep = Mock()
    monkeypatch.setattr(jira.time, "sleep", sleep)
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data={"issues": []}),
            MockResponse(json_data={"key": "ENG-2", "id": "10002"}),
            MockResponse(status_code=429, headers={"Retry-After": "20"}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description="Steps", cloud_id="site-a"
        )
    )

    assert result["status"] == "success"
    assert "issue_url" not in result
    sleep.assert_not_called()
    lookup = mock_request.call_args_list[2]
    assert lookup.kwargs["url"] == jira.ACCESSIBLE_RESOURCES_URL
    assert lookup.kwargs["timeout"] == jira.DUPLICATE_CHECK_TIMEOUT_SECONDS


def test_create_issue_link_drops_a_trailing_slash_on_the_site_address(monkeypatch):
    site = {"id": "site-a", "name": "Acme", "url": "https://acme.atlassian.net/"}
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[site]),
            MockResponse(json_data={"issues": []}),
            MockResponse(json_data={"key": "ENG-2", "id": "10002"}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description="Steps"
        )
    )

    assert result["issue_url"] == "https://acme.atlassian.net/browse/ENG-2"


@pytest.mark.parametrize("key", ["ENG-2/x", "ENG-2 ", "eng-2", "ENG-"])
def test_create_issue_link_needs_the_whole_key_to_be_an_issue_key(monkeypatch, key):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(json_data={"issues": []}),
            MockResponse(json_data={"key": key, "id": "10002"}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description="Steps"
        )
    )

    assert result["status"] == "success"
    assert "issue_url" not in result


def test_create_issue_duplicate_with_explicit_cloud_id_links_that_site(monkeypatch):
    mock_request = Mock(
        side_effect=[
            _recent_page(_hit("ENG-5", "New bug")),
            MockResponse(json_data={"fields": {"description": "Login fails"}}),
            MockResponse(json_data=[_SITE_A, _SITE_B]),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description="Steps", cloud_id="site-b"
        )
    )

    assert result["status"] == "duplicate"
    assert result["existing_issue"]["url"] == "https://beta.atlassian.net/browse/ENG-5"
    assert mock_request.call_count == 3


def test_create_issue_leaves_out_the_link_when_the_cloud_id_is_not_listed(
    monkeypatch,
):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data={"issues": []}),
            MockResponse(json_data={"key": "ENG-2", "id": "10002"}),
            MockResponse(json_data=[_SITE_A]),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description="Steps", cloud_id="site-b"
        )
    )

    assert result["status"] == "success"
    assert "issue_url" not in result


def test_create_issue_retry_without_description_links_the_created_issue(monkeypatch):
    mock_request = Mock(
        side_effect=[
            _recent_page(),
            _screen_rejects_description(),
            MockResponse(json_data={"key": "ENG-12", "id": "10012"}),
            MockResponse(json_data=[_SITE_A]),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description="Steps", cloud_id="site-a"
        )
    )

    assert result["issue_url"] == "https://acme.atlassian.net/browse/ENG-12"
    assert mock_request.call_count == 4


# check_only: the model checks for an open issue before asking the user to
# confirm a create (ITDEV-1623). It must never write.


def test_create_issue_check_only_returns_the_duplicate_without_writing(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            _recent_page(_hit("ENG-5", "New bug")),
            MockResponse(json_data={"fields": {"description": "Login fails"}}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description="Steps", check_only=True
        )
    )

    assert result["status"] == "duplicate"
    assert result["created"] is False
    assert result["existing_issue"]["key"] == "ENG-5"
    assert result["existing_issue"]["url"] == "https://acme.atlassian.net/browse/ENG-5"
    assert "POST" not in [c.kwargs["method"] for c in mock_request.call_args_list]


def test_create_issue_check_only_without_a_match_says_so(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            _recent_page(_hit("ENG-7", "Other issue")),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description="Steps", check_only=True
        )
    )

    assert result["status"] == "no_duplicate"
    assert result["created"] is False
    assert mock_request.call_count == 2
    assert "POST" not in [c.kwargs["method"] for c in mock_request.call_args_list]


def test_create_issue_check_only_says_when_the_check_could_not_run(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            MockResponse(status_code=403, json_data={"errorMessages": ["no"]}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG", summary="New bug", description="Steps", check_only=True
        )
    )

    assert result["status"] == "not_checked"
    assert "duplicate check" in result["duplicate_check"]
    assert result["created"] is False
    assert mock_request.call_count == 2


def test_create_issue_check_only_with_duplicate_of_still_writes_nothing(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            _recent_page(_hit("ENG-5", "New bug")),
            MockResponse(json_data={"fields": {"description": "Login fails"}}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="New bug",
            description="Steps",
            duplicate_of="ENG-5",
            check_only=True,
        )
    )

    assert result["status"] == "duplicate"
    assert result["created"] is False
    assert "POST" not in [c.kwargs["method"] for c in mock_request.call_args_list]


def test_create_issue_check_only_never_sets_status_on_a_duplicate(monkeypatch):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            _recent_page(_hit("ENG-5", "New bug")),
            MockResponse(json_data={"fields": {"description": "Login fails"}}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="New bug",
            description="Steps",
            status="Scheduled",
            check_only=True,
        )
    )

    assert "not_applied" in result
    assert mock_request.call_count == 3


def test_create_issue_check_only_returns_a_possible_duplicate_without_writing(
    monkeypatch,
):
    mock_request = Mock(
        side_effect=[
            MockResponse(json_data=[_SITE_A]),
            _recent_page(_hit("ENG-5", "New bug in the login page")),
            MockResponse(json_data={"fields": {"description": "Login fails"}}),
        ]
    )
    monkeypatch.setattr(jira.requests, "request", mock_request)

    result = json.loads(
        jira.jira_create_issue(
            project_key="ENG",
            summary="New bug login page",
            description="Steps",
            check_only=True,
        )
    )

    assert result["status"] == "possible_duplicate"
    assert "POST" not in [c.kwargs["method"] for c in mock_request.call_args_list]


@pytest.fixture(autouse=False)
def one_site(monkeypatch):
    monkeypatch.setattr(
        jira, "_resolve_cloud_id", lambda cloud_id: cloud_id or "site-1"
    )


def _issues_changelog_request(histories_by_key, failing=()):
    def request(method, cloud_id, path, *, params):
        assert method == "GET"
        key = path.split("/issue/")[1].split("/")[0]
        if key in failing:
            raise RuntimeError(f"Jira returned 404 for {key}")
        history = histories_by_key[key]
        offset = params["startAt"]
        return {
            "total": len(history),
            "values": history[offset : offset + params["maxResults"]],
        }

    return request


_ROLIE = {"accountId": "acc-r", "displayName": "Rolie"}


def _history(hid, created, author, *items):
    return {"id": hid, "created": created, "author": author, "items": list(items)}


@pytest.mark.usefixtures("one_site")
def test_recent_changes_list_every_issue_with_who_and_when(monkeypatch):
    histories = {
        "KAN-4": [
            _history(
                "29",
                "2026-12-11T02:38:25.000+0000",
                _ROLIE,
                {"field": "labels", "fromString": "", "toString": "web"},
            ),
            _history(
                "32",
                "2026-12-11T02:38:47.000+0000",
                _ROLIE,
                {"field": "status", "fromString": "Idea", "toString": "To Do"},
            ),
        ],
        "KAN-7": [],
        "KAN-16": [
            _history(
                "49",
                "2026-12-16T06:47:09.000+0000",
                _MICHELLE,
                {"field": "Attachment", "fromString": None, "toString": "qa.txt"},
            ),
        ],
    }
    monkeypatch.setattr(jira, "_request", _issues_changelog_request(histories))

    result = json.loads(
        jira.jira_list_recent_changes(
            ["KAN-4", "KAN-7", "KAN-16"], since="2026-12-09T14:00:00+08:00"
        )
    )

    assert result["status"] == "success"
    assert result["issues_with_changes"] == ["KAN-4", "KAN-16"]
    assert result["issues_without_changes"] == ["KAN-7"]
    assert result["issues_not_fully_read"] == []
    assert result["change_count"] == 3
    by_key = {issue["issue_key"]: issue for issue in result["issues"]}
    assert [issue["issue_key"] for issue in result["issues"]] == [
        "KAN-4",
        "KAN-7",
        "KAN-16",
    ]
    assert by_key["KAN-4"]["change_count"] == 2
    assert [
        (c["at"], c["by"], c["field"], c["from"], c["to"])
        for c in by_key["KAN-4"]["changes"]
    ] == [
        ("2026-12-11T02:38:25Z", "Rolie", "labels", "", "web"),
        ("2026-12-11T02:38:47Z", "Rolie", "status", "Idea", "To Do"),
    ]
    assert by_key["KAN-7"] == {
        "issue_key": "KAN-7",
        "change_count": 0,
        "changes": [],
        "complete": True,
    }
    assert by_key["KAN-16"]["changes"][0]["by"] == "Michelle"
    assert by_key["KAN-16"]["changes"][0]["to"] == "qa.txt"


@pytest.mark.usefixtures("one_site")
def test_recent_changes_page_back_until_the_window_is_covered(monkeypatch):
    history = [
        _history(
            str(day),
            f"2026-12-{day:02d}T10:00:00.000+0000",
            _ROLIE,
            {"field": "summary", "toString": f"v{day}"},
        )
        for day in range(1, 8)
    ]
    monkeypatch.setattr(jira, "_request", _issues_changelog_request({"ENG-1": history}))
    monkeypatch.setattr(jira, "RECENT_CHANGES_PAGE_SIZE", 2)

    result = json.loads(
        jira.jira_list_recent_changes(["ENG-1"], since="2026-12-02T00:00:00Z")
    )

    [issue] = result["issues"]
    # Seven histories in pages of two: the oldest page overlaps the one
    # after it, and its edit from 1 Dec is outside the window.
    assert [c["to"] for c in issue["changes"]] == [f"v{d}" for d in range(2, 8)]
    assert issue["complete"] is True


@pytest.mark.usefixtures("one_site")
def test_recent_changes_keep_only_the_window(monkeypatch):
    history = [
        _history("1", "2026-12-01T10:00:00.000+0000", _ROLIE, {"field": "a"}),
        _history("2", "2026-12-05T10:00:00.000+0000", _ROLIE, {"field": "b"}),
        _history("3", "2026-12-09T10:00:00.000+0000", _ROLIE, {"field": "c"}),
    ]
    monkeypatch.setattr(jira, "_request", _issues_changelog_request({"ENG-1": history}))

    result = json.loads(
        jira.jira_list_recent_changes(
            ["ENG-1"],
            since="2026-12-02T00:00:00+00:00",
            until="2026-12-08T00:00:00+00:00",
        )
    )

    assert [c["field"] for c in result["issues"][0]["changes"]] == ["b"]
    assert result["window"] == {
        "since": "2026-12-02T00:00:00Z",
        "until": "2026-12-08T00:00:00Z",
    }


@pytest.mark.usefixtures("one_site")
def test_recent_changes_name_a_hidden_or_missing_author(monkeypatch):
    history = [
        _history("1", "2026-12-05T10:00:00.000+0000", {}, {"field": "a"}),
        {
            "id": "2",
            "created": "2026-12-05T11:00:00.000+0000",
            "items": [{"field": "b"}],
        },
    ]
    monkeypatch.setattr(jira, "_request", _issues_changelog_request({"ENG-1": history}))

    changes = json.loads(
        jira.jira_list_recent_changes(["ENG-1"], since="2026-12-01T00:00:00Z")
    )["issues"][0]["changes"]

    assert [c["by"] for c in changes] == ["(hidden user)", "(no user recorded)"]


@pytest.mark.usefixtures("one_site")
def test_recent_changes_report_an_unreadable_issue_and_keep_the_rest(monkeypatch):
    histories = {
        "ENG-2": [_history("1", "2026-12-05T10:00:00.000+0000", _ROLIE, {"field": "a"})]
    }
    monkeypatch.setattr(
        jira,
        "_request",
        _issues_changelog_request(histories, failing={"ENG-1"}),
    )

    result = json.loads(
        jira.jira_list_recent_changes(["ENG-1", "ENG-2"], since="2026-12-01T00:00:00Z")
    )

    assert result["issues_with_changes"] == ["ENG-2"]
    assert result["issues_not_fully_read"] == ["ENG-1"]
    failed = result["issues"][0]
    assert failed["issue_key"] == "ENG-1"
    assert "404" in failed["error"]


@pytest.mark.usefixtures("one_site")
def test_recent_changes_flag_an_issue_with_too_much_history(monkeypatch):
    history = [
        _history(
            str(i),
            "2026-12-05T10:00:00.000+0000",
            _ROLIE,
            {"field": "summary", "toString": str(i)},
        )
        for i in range(10)
    ]
    monkeypatch.setattr(jira, "_request", _issues_changelog_request({"ENG-1": history}))
    monkeypatch.setattr(jira, "RECENT_CHANGES_PAGE_SIZE", 2)
    monkeypatch.setattr(jira, "RECENT_CHANGES_MAX_PAGES", 2)

    result = json.loads(
        jira.jira_list_recent_changes(["ENG-1"], since="2026-12-01T00:00:00Z")
    )

    [issue] = result["issues"]
    assert issue["complete"] is False
    assert [c["to"] for c in issue["changes"]] == ["6", "7", "8", "9"]
    assert result["issues_not_fully_read"] == ["ENG-1"]


@pytest.mark.usefixtures("one_site")
def test_recent_changes_filter_by_field(monkeypatch):
    history = [
        _history(
            "1",
            "2026-12-05T10:00:00.000+0000",
            _ROLIE,
            {"field": "duedate", "toString": "2026-12-23"},
            {"field": "labels", "toString": "web"},
        )
    ]
    monkeypatch.setattr(jira, "_request", _issues_changelog_request({"ENG-1": history}))

    result = json.loads(
        jira.jira_list_recent_changes(
            ["ENG-1"], since="2026-12-01T00:00:00Z", fields=["Due date"]
        )
    )

    assert [c["field"] for c in result["issues"][0]["changes"]] == ["duedate"]


@pytest.mark.parametrize(
    "keys, kwargs, message",
    [
        ([], {"since": "2026-12-01T00:00:00Z"}, "issue_keys"),
        ([f"ENG-{i}" for i in range(21)], {"since": "2026-12-01T00:00:00Z"}, "20"),
        (["ENG-1"], {"since": ""}, "since"),
        (["ENG-1"], {"since": "2026-12-01"}, "UTC offset"),
        (
            ["ENG-1"],
            {"since": "2026-12-02T00:00:00Z", "until": "2026-12-01T00:00:00Z"},
            "later than until",
        ),
    ],
)
@pytest.mark.usefixtures("one_site")
def test_recent_changes_reject_bad_arguments(monkeypatch, keys, kwargs, message):
    monkeypatch.setattr(jira, "_request", Mock(side_effect=AssertionError))

    result = json.loads(jira.jira_list_recent_changes(keys, **kwargs))

    assert result["status"] == "error"
    assert message in result["message"]


@pytest.mark.usefixtures("one_site")
def test_recent_changes_read_each_issue_once(monkeypatch):
    calls = []
    inner = _issues_changelog_request({"ENG-1": [], "ENG-2": []})

    def request(method, cloud_id, path, *, params):
        calls.append(path)
        return inner(method, cloud_id, path, params=params)

    monkeypatch.setattr(jira, "_request", request)

    result = json.loads(
        jira.jira_list_recent_changes(
            ["ENG-1", "ENG-2", "eng-1", " ENG-1 "], since="2026-12-01T00:00:00Z"
        )
    )

    assert [issue["issue_key"] for issue in result["issues"]] == ["ENG-1", "ENG-2"]
    # One count request and one page read per issue.
    assert len(calls) == 4


@pytest.mark.usefixtures("one_site")
def test_recent_changes_do_not_call_a_filtered_out_issue_unchanged(monkeypatch):
    histories = {
        "ENG-1": [
            _history(
                "1",
                "2026-12-05T10:00:00.000+0000",
                _ROLIE,
                {"field": "Attachment", "fieldId": "attachment", "toString": "a.txt"},
            )
        ],
        "ENG-2": [
            _history("2", "2026-11-05T10:00:00.000+0000", _ROLIE, {"field": "x"})
        ],
    }
    monkeypatch.setattr(jira, "_request", _issues_changelog_request(histories))

    result = json.loads(
        jira.jira_list_recent_changes(
            ["ENG-1", "ENG-2"],
            since="2026-12-01T00:00:00Z",
            fields=["attachments"],
        )
    )

    assert result["issues_without_matching_changes"] == ["ENG-1"]
    assert result["issues"][0]["fields_in_window"] == ["Attachment"]
    # ENG-2 has nothing in the window at all: that is "no changes".
    assert result["issues_without_changes"] == ["ENG-2"]


@pytest.mark.usefixtures("one_site")
def test_recent_changes_fail_when_no_issue_can_be_read(monkeypatch):
    monkeypatch.setattr(
        jira,
        "_request",
        _issues_changelog_request({}, failing={"ENG-1", "ENG-2"}),
    )

    result = json.loads(
        jira.jira_list_recent_changes(["ENG-1", "ENG-2"], since="2026-12-01T00:00:00Z")
    )

    assert result["status"] == "error"
    assert "404" in result["message"]


@pytest.mark.usefixtures("one_site")
def test_recent_changes_flag_a_gap_left_by_a_short_page(monkeypatch):
    history = [
        _history(str(i), "2026-12-05T10:00:00.000+0000", _ROLIE, {"field": str(i)})
        for i in range(7)
    ]

    def request(method, cloud_id, path, *, params):
        offset = params["startAt"]
        # Jira answers older pages with fewer histories than asked for.
        size = params["maxResults"] if offset + 4 >= len(history) else 2
        return {"total": len(history), "values": history[offset : offset + size]}

    monkeypatch.setattr(jira, "_request", request)
    monkeypatch.setattr(jira, "RECENT_CHANGES_PAGE_SIZE", 4)

    [issue] = json.loads(
        jira.jira_list_recent_changes(["ENG-1"], since="2026-12-01T00:00:00Z")
    )["issues"]

    assert issue["complete"] is False


@pytest.mark.usefixtures("one_site")
def test_recent_changes_follow_history_added_after_the_latest_page(monkeypatch):
    history = [
        _history(str(i), "2026-12-05T10:00:00.000+0000", _ROLIE, {"field": str(i)})
        for i in range(5)
    ]
    # Edits keep landing while the latest page is located, so it is still
    # short of the end after the last retry and next_start_at is set.
    totals = iter([2, 3, 4, 5])

    def request(method, cloud_id, path, *, params):
        offset = params["startAt"]
        total = next(totals, len(history))
        return {
            "total": total,
            "values": history[offset : offset + params["maxResults"]],
        }

    monkeypatch.setattr(jira, "_request", request)
    monkeypatch.setattr(jira, "RECENT_CHANGES_PAGE_SIZE", 2)

    [issue] = json.loads(
        jira.jira_list_recent_changes(["ENG-1"], since="2026-12-01T00:00:00Z")
    )["issues"]

    assert [c["field"] for c in issue["changes"]] == ["0", "1", "2", "3", "4"]
    assert issue["complete"] is True


@pytest.mark.usefixtures("one_site")
def test_recent_changes_drop_the_largest_issue_to_fit_the_output_cap(monkeypatch):
    big = [
        _history(
            str(i),
            "2026-12-05T10:00:00.000+0000",
            _ROLIE,
            {"field": "description", "fromString": "A" * 200, "toString": "B" * 200},
        )
        for i in range(20)
    ]
    small = [_history("1", "2026-12-05T10:00:00.000+0000", _ROLIE, {"field": "a"})]
    monkeypatch.setattr(
        jira, "_request", _issues_changelog_request({"ENG-1": big, "ENG-2": small})
    )
    monkeypatch.setattr(jira, "get_tool_max_output_length", lambda: 4096)

    response = jira.jira_list_recent_changes(
        ["ENG-1", "ENG-2"], since="2026-12-01T00:00:00Z"
    )

    assert len(response) <= 4096
    result = json.loads(response)
    assert result["status"] == "success"
    assert result["issues_with_changes"] == ["ENG-2"]
    assert result["issues_not_fully_read"] == ["ENG-1"]
    assert "20 changes not shown" in result["issues"][0]["error"]
