"""Tests for the Zoho Desk MCP connector.

Scope note: these are mocked against the REST API v1 reference published at
desk.zoho.com/DeskAPIDocument. They pin the request this module builds and how
it translates a response; they cannot show that the documented shape matches
a live organization, which is still outstanding (xorbitsai/xagent-saas#3706).
"""

import json
from typing import Any

import pytest
import requests

from xagent.config import TOOL_MAX_OUTPUT_LENGTH
from xagent.web.tools.mcp import zoho_desk


class _FakeResponse:
    """Only the attributes the connector reads, so a drift shows up as an
    AttributeError instead of a mock that quietly answers everything."""

    def __init__(
        self,
        *,
        status_code: int = 200,
        payload: Any = None,
        text: str = "",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text if payload is None else json.dumps(payload)
        self.headers = headers or {}

    def json(self) -> Any:
        if self._payload is None:
            raise ValueError("no JSON body")
        return self._payload


class _Recorder:
    def __init__(self, *responses: _FakeResponse | Exception) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> _FakeResponse:
        self.calls.append(kwargs)
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    @property
    def call(self) -> dict[str, Any]:
        assert len(self.calls) == 1
        return self.calls[0]


@pytest.fixture(autouse=True)
def _no_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _unpatched(**kwargs: Any) -> None:
        raise AssertionError(f"real HTTP request to {kwargs.get('url')!r}")

    monkeypatch.setattr(zoho_desk._session, "request", _unpatched)


@pytest.fixture(autouse=True)
def _default_output_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    # An ambient XAGENT_TOOL_MAX_OUTPUT_LENGTH must not decide whether a page
    # or record is trimmed. Tests about trimming set their own limit.
    monkeypatch.delenv(TOOL_MAX_OUTPUT_LENGTH, raising=False)


@pytest.fixture(autouse=True)
def _no_real_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []
    monkeypatch.setattr(zoho_desk.time, "sleep", slept.append)
    return slept


TOKEN = "1000.zohotesttoken0123456789abcdef"


@pytest.fixture
def configured_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZOHO_DESK_ACCESS_TOKEN", TOKEN)
    monkeypatch.setenv("ZOHO_DESK_DATA_CENTER", "au")
    monkeypatch.setenv("ZOHO_DESK_ORG_ID", "7001234")


def _install(
    monkeypatch: pytest.MonkeyPatch, *responses: _FakeResponse | Exception
) -> _Recorder:
    recorder = _Recorder(*responses)
    monkeypatch.setattr(zoho_desk._session, "request", recorder)
    return recorder


def _ok(body: Any, **kwargs: Any) -> _FakeResponse:
    return _FakeResponse(payload=body, **kwargs)


def _payload(raw: str) -> dict[str, Any]:
    parsed = json.loads(raw)
    assert isinstance(parsed, dict)
    return parsed


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "host"),
    [
        ("us", "desk.zoho.com"),
        ("eu", "desk.zoho.eu"),
        ("in", "desk.zoho.in"),
        ("au", "desk.zoho.com.au"),
        ("jp", "desk.zoho.jp"),
        ("ca", "desk.zohocloud.ca"),
        ("sa", "desk.zoho.sa"),
        (" AU ", "desk.zoho.com.au"),
    ],
)
def test_data_center_picks_its_desk_host(
    monkeypatch: pytest.MonkeyPatch, code: str, host: str
):
    monkeypatch.setenv("ZOHO_DESK_DATA_CENTER", code)
    assert zoho_desk._base_url() == f"https://{host}/api/v1"


@pytest.mark.parametrize(
    "value",
    ["cn", "uk", "desk.zoho.com", "https://desk.zoho.com", "evil.com", "us/evil"],
)
def test_data_center_outside_the_table_is_refused(
    monkeypatch: pytest.MonkeyPatch, value: str
):
    """A host is never taken from the value itself: anything that is not a
    known code is refused rather than turned into a URL."""
    monkeypatch.setenv("ZOHO_DESK_DATA_CENTER", value)
    with pytest.raises(ValueError, match="ZOHO_DESK_DATA_CENTER"):
        zoho_desk._base_url()


@pytest.mark.parametrize("value", ["abc", "70 01", "7001234\n", "-1", "1" * 31])
def test_org_id_must_be_numeric(monkeypatch: pytest.MonkeyPatch, value: str):
    monkeypatch.setenv("ZOHO_DESK_ORG_ID", value)
    if value.strip() != value:
        # Surrounding whitespace is trimmed like every other setting.
        assert zoho_desk._org_id() == value.strip()
        return
    with pytest.raises(ValueError, match="ZOHO_DESK_ORG_ID"):
        zoho_desk._org_id()


def test_missing_settings_are_actionable(monkeypatch: pytest.MonkeyPatch):
    for name in ("ZOHO_DESK_ACCESS_TOKEN", "ZOHO_DESK_DATA_CENTER", "ZOHO_DESK_ORG_ID"):
        monkeypatch.setenv(name, "  ")
    with pytest.raises(ValueError, match="ZOHO_DESK_ACCESS_TOKEN"):
        zoho_desk._access_token()
    with pytest.raises(ValueError, match="ZOHO_DESK_DATA_CENTER"):
        zoho_desk._base_url()
    with pytest.raises(ValueError, match="ZOHO_DESK_ORG_ID"):
        zoho_desk._org_id()


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------


def test_request_sends_the_token_and_org_and_refuses_redirects(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    recorder = _install(monkeypatch, _ok({"id": "1"}))
    assert zoho_desk._request("GET", "/tickets/1") == {"id": "1"}
    call = recorder.call
    assert call["method"] == "GET"
    assert call["url"] == "https://desk.zoho.com.au/api/v1/tickets/1"
    assert call["headers"]["Authorization"] == f"Zoho-oauthtoken {TOKEN}"
    assert call["headers"]["orgId"] == "7001234"
    assert call["allow_redirects"] is False
    assert call["timeout"] == zoho_desk.DEFAULT_TIMEOUT_SECONDS


def test_request_drops_unset_params(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    recorder = _install(monkeypatch, _ok({"data": []}))
    zoho_desk._request("GET", "/tickets", {"status": None, "priority": "", "limit": 5})
    assert recorder.call["params"] == {"limit": 5}


@pytest.mark.parametrize(
    "response",
    [_FakeResponse(status_code=204), _FakeResponse(status_code=200, text="  ")],
)
def test_no_content_reads_as_an_empty_object(
    monkeypatch: pytest.MonkeyPatch, configured_env: None, response: _FakeResponse
):
    _install(monkeypatch, response)
    assert zoho_desk._request("GET", "/tickets/search") == {}


def test_redirect_is_refused(monkeypatch: pytest.MonkeyPatch, configured_env: None):
    _install(monkeypatch, _FakeResponse(status_code=302, headers={"Location": "x"}))
    with pytest.raises(RuntimeError, match="redirect"):
        zoho_desk._request("GET", "/tickets")


def test_non_json_and_non_object_bodies_are_errors(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    _install(monkeypatch, _FakeResponse(text="<html>"), _ok([1, 2]))
    with pytest.raises(RuntimeError, match="non-JSON"):
        zoho_desk._request("GET", "/tickets")
    with pytest.raises(RuntimeError, match="unexpected response"):
        zoho_desk._request("GET", "/tickets")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "code", "expected"),
    [
        (401, "INVALID_OAUTH", "reconnect Zoho Desk"),
        (403, "SCOPE_MISMATCH", "not granted permission"),
        (403, "OAUTH_ORG_MISMATCH", "different Zoho Desk organization"),
        (403, "FORBIDDEN", "does not have permission"),
        (403, "LICENSE_ACCESS_LIMITED", "edition"),
        (404, "URL_NOT_FOUND", "check the id"),
        (400, "THRESHOLD_EXCEEDED", "daily Zoho Desk API credits"),
    ],
)
def test_error_codes_get_an_actionable_hint(
    monkeypatch: pytest.MonkeyPatch,
    configured_env: None,
    status: int,
    code: str,
    expected: str,
):
    _install(
        monkeypatch,
        _FakeResponse(status_code=status, payload={"errorCode": code, "message": "m"}),
    )
    with pytest.raises(RuntimeError) as excinfo:
        zoho_desk._request("GET", "/tickets")
    message = str(excinfo.value)
    assert f"HTTP {status}, {code}" in message
    assert expected in message


def test_bare_401_still_points_at_reconnecting(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    _install(monkeypatch, _FakeResponse(status_code=401, text=""))
    with pytest.raises(RuntimeError, match="reconnect Zoho Desk"):
        zoho_desk._request("GET", "/tickets")


def test_validation_error_names_the_rejected_fields(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    _install(
        monkeypatch,
        _FakeResponse(
            status_code=422,
            payload={
                "errorCode": "INVALID_DATA",
                "message": "An invalid value was passed",
                "errors": [{"fieldName": "/departmentId", "errorType": "missing"}],
            },
        ),
    )
    with pytest.raises(RuntimeError, match=r"/departmentId \(missing\)"):
        zoho_desk._request("POST", "/tickets", body={"subject": "s"})


def test_error_text_never_carries_the_token_or_a_query(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    _install(
        monkeypatch,
        requests.ConnectionError(
            f"failed for https://desk.zoho.com.au/api/v1/contacts/search?email=a@b.c "
            f"with {TOKEN}"
        ),
    )
    with pytest.raises(RuntimeError) as excinfo:
        zoho_desk._request("GET", "/contacts/search", {"email": "a@b.c"})
    message = str(excinfo.value)
    assert TOKEN not in message
    assert "a@b.c" not in message
    assert "<query redacted>" in message


@pytest.mark.parametrize(
    "limited",
    [
        _FakeResponse(status_code=429, headers={"Retry-After": "2"}),
        _FakeResponse(
            status_code=400,
            payload={"errorCode": "TOO_MANY_REQUESTS"},
            headers={"Retry-After": "2"},
        ),
    ],
)
def test_rate_limited_get_is_retried_once_after_a_short_wait(
    monkeypatch: pytest.MonkeyPatch,
    configured_env: None,
    _no_real_sleep: list[float],
    limited: _FakeResponse,
):
    recorder = _install(monkeypatch, limited, _ok({"data": []}))
    assert zoho_desk._request("GET", "/tickets") == {"data": []}
    assert len(recorder.calls) == 2
    assert _no_real_sleep == [2]


@pytest.mark.parametrize("retry_after", ["", "0", "31", "soon", "²"])
def test_rate_limit_without_a_short_wait_is_not_retried(
    monkeypatch: pytest.MonkeyPatch, configured_env: None, retry_after: str
):
    recorder = _install(
        monkeypatch,
        _FakeResponse(status_code=429, headers={"Retry-After": retry_after}),
    )
    with pytest.raises(RuntimeError, match="too many requests"):
        zoho_desk._request("GET", "/tickets")
    assert len(recorder.calls) == 1


def test_rate_limited_write_is_never_retried(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    recorder = _install(
        monkeypatch, _FakeResponse(status_code=429, headers={"Retry-After": "1"})
    )
    with pytest.raises(RuntimeError):
        zoho_desk._request("POST", "/tickets/1/comments", body={"content": "x"})
    assert len(recorder.calls) == 1


@pytest.mark.parametrize(
    "failure",
    [requests.ConnectionError("reset"), _FakeResponse(status_code=502, text="")],
)
def test_write_that_may_have_landed_is_marked_outcome_unknown(
    monkeypatch: pytest.MonkeyPatch, configured_env: None, failure: Any
):
    _install(monkeypatch, failure)
    with pytest.raises(zoho_desk._OutcomeUnknownError):
        zoho_desk._request("POST", "/tickets/1/comments", body={"content": "x"})


@pytest.mark.parametrize(
    "failure",
    [requests.ConnectionError("reset"), _FakeResponse(status_code=502, text="")],
)
def test_failed_read_is_a_plain_error(
    monkeypatch: pytest.MonkeyPatch, configured_env: None, failure: Any
):
    _install(monkeypatch, failure)
    with pytest.raises(RuntimeError) as excinfo:
        zoho_desk._request("GET", "/tickets/1")
    assert not isinstance(excinfo.value, zoho_desk._OutcomeUnknownError)


def test_run_turns_an_exception_into_a_token_free_error_envelope(
    configured_env: None,
):
    def _boom() -> str:
        raise RuntimeError(f"bad {TOKEN}")

    payload = _payload(zoho_desk._run("zoho_desk_test", _boom))
    assert payload["status"] == "error"
    assert TOKEN not in payload["message"]


# ---------------------------------------------------------------------------
# Read tools
# ---------------------------------------------------------------------------


async def _tool_annotations() -> dict[str, Any]:
    tools = await zoho_desk.mcp.list_tools()
    return {tool.name: tool.annotations for tool in tools}


READ_TOOLS = {
    "zoho_desk_list_departments",
    "zoho_desk_list_tickets",
    "zoho_desk_search_tickets",
    "zoho_desk_get_ticket",
    "zoho_desk_list_ticket_threads",
    "zoho_desk_get_ticket_thread",
    "zoho_desk_list_ticket_comments",
    "zoho_desk_get_ticket_comment",
    "zoho_desk_get_contact",
    "zoho_desk_search_contacts",
}


@pytest.mark.asyncio
async def test_read_tools_are_declared_read_only():
    annotations = await _tool_annotations()
    for name in READ_TOOLS:
        assert annotations[name] is not None, name
        assert annotations[name].readOnlyHint is True, name


def test_list_tickets_sends_filters_and_pages(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    recorder = _install(monkeypatch, _ok({"data": [{"id": "1"}, {"id": "2"}]}))
    payload = _payload(
        zoho_desk.zoho_desk_list_tickets(
            department_id="55",
            status="Open,On Hold",
            sort_by="-createdTime",
            limit=2,
            from_index=4,
        )
    )
    call = recorder.call
    assert call["url"].endswith("/api/v1/tickets")
    assert call["params"] == {
        "departmentIds": "55",
        "status": "Open,On Hold",
        "sortBy": "-createdTime",
        "include": "contacts,assignee",
        "from": 4,
        "limit": 2,
    }
    # A list answer has no count, so a full page may have more after it.
    assert payload["tickets"] == [{"id": "1"}, {"id": "2"}]
    assert payload["has_more"] is True
    assert payload["next_from_index"] == 6


def test_short_page_is_the_last_one(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    _install(monkeypatch, _ok({"data": [{"id": "1"}]}))
    payload = _payload(zoho_desk.zoho_desk_list_tickets(limit=10))
    assert payload["has_more"] is False
    assert payload["next_from_index"] is None


@pytest.mark.parametrize(
    "empty", [_FakeResponse(status_code=204), _ok({"data": []}), _ok({})]
)
def test_empty_list_answers_are_an_empty_page(
    monkeypatch: pytest.MonkeyPatch, configured_env: None, empty: _FakeResponse
):
    _install(monkeypatch, empty)
    payload = _payload(zoho_desk.zoho_desk_list_tickets())
    assert payload["status"] == "success"
    assert payload["tickets"] == []
    assert payload["has_more"] is False


def test_limit_and_from_index_are_clamped(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    recorder = _install(monkeypatch, _ok({"data": []}))
    zoho_desk.zoho_desk_list_tickets(limit=500, from_index=-3)
    assert recorder.call["params"]["limit"] == 100
    assert recorder.call["params"]["from"] == 0


def test_unknown_sort_is_refused_before_any_request(configured_env: None):
    payload = _payload(zoho_desk.zoho_desk_list_tickets(sort_by="dueDate"))
    assert payload["status"] == "error"
    assert "sort_by" in payload["message"]


def test_search_tickets_uses_the_count_for_has_more(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    recorder = _install(
        monkeypatch, _ok({"data": [{"id": "1"}, {"id": "2"}], "count": 2})
    )
    payload = _payload(
        zoho_desk.zoho_desk_search_tickets(email="jack*", status="Open", limit=2)
    )
    assert recorder.call["url"].endswith("/api/v1/tickets/search")
    assert recorder.call["params"] == {
        "email": "jack*",
        "status": "Open",
        "from": 0,
        "limit": 2,
    }
    assert payload["count"] == 2
    assert payload["has_more"] is False


def test_search_needs_a_filter(configured_env: None):
    for raw in (
        zoho_desk.zoho_desk_search_tickets(),
        zoho_desk.zoho_desk_search_contacts(text=""),
    ):
        payload = _payload(raw)
        assert payload["status"] == "error"
        assert "at least one" in payload["message"]


def test_get_ticket_includes_its_people_and_department(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    recorder = _install(monkeypatch, _ok({"id": "9", "subject": "s"}))
    payload = _payload(zoho_desk.zoho_desk_get_ticket("9"))
    assert recorder.call["url"].endswith("/api/v1/tickets/9")
    assert recorder.call["params"] == {"include": "contacts,assignee,departments"}
    assert payload["ticket"] == {"id": "9", "subject": "s"}


def test_ids_cannot_escape_their_path_segment(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    recorder = _install(monkeypatch, _ok({"id": "x"}))
    zoho_desk.zoho_desk_get_ticket("1/../../contacts?x=1")
    assert recorder.call["url"].endswith("/tickets/1%2F..%2F..%2Fcontacts%3Fx%3D1")
    payload = _payload(zoho_desk.zoho_desk_get_ticket(".."))
    assert payload["status"] == "error"


def test_thread_is_read_in_full_with_plain_text(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    recorder = _install(monkeypatch, _ok({"id": "t1", "content": "<p>hi</p>"}))
    payload = _payload(zoho_desk.zoho_desk_get_ticket_thread("9", "t1"))
    assert recorder.call["url"].endswith("/api/v1/tickets/9/threads/t1")
    assert recorder.call["params"] == {"include": "plainText"}
    assert payload["thread"]["content"] == "<p>hi</p>"


def test_threads_and_comments_page_under_their_ticket(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    recorder = _install(monkeypatch, _ok({"data": []}), _ok({"data": []}))
    zoho_desk.zoho_desk_list_ticket_threads("9", limit=500)
    zoho_desk.zoho_desk_list_ticket_comments("9", limit=500)
    threads, comments = recorder.calls
    assert threads["url"].endswith("/api/v1/tickets/9/threads")
    assert threads["params"] == {"from": 0, "limit": 200}
    assert comments["url"].endswith("/api/v1/tickets/9/comments")
    assert comments["params"] == {"include": "plainText", "from": 0, "limit": 100}


def test_contacts_and_departments(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    recorder = _install(
        monkeypatch,
        _ok({"id": "c1"}),
        _ok({"data": [{"id": "c1"}], "count": 1}),
        _ok({"data": [{"id": "d1"}]}),
    )
    zoho_desk.zoho_desk_get_contact("c1")
    zoho_desk.zoho_desk_search_contacts(email="a@b.c", name="Ann Lee")
    zoho_desk.zoho_desk_list_departments()
    contact, search, departments = recorder.calls
    assert contact["url"].endswith("/api/v1/contacts/c1")
    assert contact["params"] == {"include": "accounts"}
    assert search["url"].endswith("/api/v1/contacts/search")
    assert search["params"] == {
        "email": "a@b.c",
        "fullName": "Ann Lee",
        "from": 0,
        "limit": 10,
    }
    assert departments["url"].endswith("/api/v1/departments")
    assert departments["params"] == {"isEnabled": "true", "from": 0, "limit": 50}


def test_page_that_does_not_fit_is_trimmed_with_the_dropped_ids(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    monkeypatch.setattr(zoho_desk, "get_tool_max_output_length", lambda: 600)
    tickets = [{"id": str(n), "description": "x" * 150} for n in range(8)]
    _install(monkeypatch, _ok({"data": tickets}))
    payload = _payload(zoho_desk.zoho_desk_list_tickets(limit=8))
    assert payload["truncated"] is True
    kept = [ticket["id"] for ticket in payload["tickets"]]
    assert kept + payload["omitted_ids"] == [str(n) for n in range(8)]


def test_malformed_data_is_an_error(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    _install(monkeypatch, _ok({"data": {"id": "1"}}))
    payload = _payload(zoho_desk.zoho_desk_list_tickets())
    assert payload["status"] == "error"


# ---------------------------------------------------------------------------
# Write tools
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_every_tool_is_classified_and_writes_are_declared():
    annotations = await _tool_annotations()
    writes = set(annotations) - READ_TOOLS
    assert writes == {
        "zoho_desk_create_ticket",
        "zoho_desk_update_ticket",
        "zoho_desk_send_reply",
        "zoho_desk_add_comment",
    }
    for name in (
        "zoho_desk_create_ticket",
        "zoho_desk_send_reply",
        "zoho_desk_add_comment",
    ):
        # Declared non-idempotent: a repeat would create a second one.
        assert annotations[name].idempotentHint is False, name
        assert annotations[name].readOnlyHint is not True, name
    assert annotations["zoho_desk_update_ticket"].idempotentHint is True
    assert annotations["zoho_desk_update_ticket"].destructiveHint is True


def test_create_ticket_for_an_existing_contact(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    recorder = _install(monkeypatch, _ok({"id": "100", "ticketNumber": "101"}))
    payload = _payload(
        zoho_desk.zoho_desk_create_ticket(
            subject="Refund", department_id="55", contact_id="c1", priority="High"
        )
    )
    call = recorder.call
    assert call["method"] == "POST"
    assert call["url"].endswith("/api/v1/tickets")
    assert call["json"] == {
        "subject": "Refund",
        "departmentId": "55",
        "priority": "High",
        "contactId": "c1",
    }
    assert payload["ticket"]["id"] == "100"


def test_create_ticket_by_contact_email(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    recorder = _install(monkeypatch, _ok({"id": "100"}))
    zoho_desk.zoho_desk_create_ticket(
        subject="Refund",
        department_id="55",
        contact_email="ann@example.com",
        contact_last_name="Lee",
    )
    assert recorder.call["json"]["contact"] == {
        "email": "ann@example.com",
        "lastName": "Lee",
    }
    assert "contactId" not in recorder.call["json"]


@pytest.mark.parametrize(
    "contact", [{}, {"contact_id": "c1", "contact_email": "ann@example.com"}]
)
def test_create_ticket_needs_exactly_one_contact(
    configured_env: None, contact: dict[str, str]
):
    payload = _payload(
        zoho_desk.zoho_desk_create_ticket(subject="s", department_id="55", **contact)
    )
    assert payload["status"] == "error"
    assert "exactly one" in payload["message"]


def test_create_ticket_that_may_have_landed_says_to_check_first(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    _install(monkeypatch, requests.ConnectionError("reset"))
    payload = _payload(
        zoho_desk.zoho_desk_create_ticket(
            subject="s", department_id="55", contact_id="c1"
        )
    )
    assert payload["status"] == "error"
    assert "may have been created" in payload["message"]
    assert "zoho_desk_search_tickets" in payload["message"]


def test_update_ticket_patches_only_the_given_fields(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    recorder = _install(monkeypatch, _ok({"id": "9", "status": "Closed"}))
    zoho_desk.zoho_desk_update_ticket("9", status="Closed", assignee_id="a1")
    assert recorder.call["method"] == "PATCH"
    assert recorder.call["url"].endswith("/api/v1/tickets/9")
    assert recorder.call["json"] == {"status": "Closed", "assigneeId": "a1"}


def test_update_ticket_needs_a_field(configured_env: None):
    payload = _payload(zoho_desk.zoho_desk_update_ticket("9"))
    assert payload["status"] == "error"
    assert "at least one" in payload["message"]


def test_send_reply_emails_from_a_support_address(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    recorder = _install(monkeypatch, _ok({"id": "t2", "direction": "out"}))
    payload = _payload(
        zoho_desk.zoho_desk_send_reply(
            "9",
            content="Thanks, refunded.",
            to="ann@example.com",
            from_email_address="support@acme.zohodesk.com",
        )
    )
    call = recorder.call
    assert call["method"] == "POST"
    assert call["url"].endswith("/api/v1/tickets/9/sendReply")
    assert call["json"] == {
        "channel": "EMAIL",
        "content": "Thanks, refunded.",
        "contentType": "plainText",
        "to": "ann@example.com",
        "fromEmailAddress": "support@acme.zohodesk.com",
    }
    assert payload["thread"]["id"] == "t2"


def test_send_reply_that_may_have_gone_out_is_not_retried(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    recorder = _install(
        monkeypatch,
        _FakeResponse(status_code=503, text="", headers={"Retry-After": "1"}),
    )
    payload = _payload(
        zoho_desk.zoho_desk_send_reply(
            "9", content="x", to="a@b.c", from_email_address="s@b.c"
        )
    )
    assert len(recorder.calls) == 1
    assert "may have been sent" in payload["message"]


def test_add_comment_is_internal_by_default(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    recorder = _install(monkeypatch, _ok({"id": "m1"}))
    zoho_desk.zoho_desk_add_comment("9", content="Called the customer.")
    assert recorder.call["url"].endswith("/api/v1/tickets/9/comments")
    assert recorder.call["json"] == {
        "content": "Called the customer.",
        "isPublic": False,
        "contentType": "plainText",
    }


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (
            lambda: zoho_desk.zoho_desk_add_comment(
                "9", content="x", content_type="md"
            ),
            "content_type must be one of",
        ),
        (
            lambda: zoho_desk.zoho_desk_add_comment("9", content=" "),
            "content cannot be empty",
        ),
        (
            lambda: zoho_desk.zoho_desk_send_reply(
                "9", content="x", to="", from_email_address="s@b.c"
            ),
            "to cannot be empty",
        ),
    ],
)
def test_bad_write_input_is_refused_before_any_request(
    monkeypatch: pytest.MonkeyPatch, configured_env: None, call, message: str
):
    # No responses queued: a request attempt is recorded, then fails.
    recorder = _Recorder()
    monkeypatch.setattr(zoho_desk._session, "request", recorder)
    payload = _payload(call())
    assert recorder.calls == []
    assert payload["status"] == "error"
    assert message in payload["message"]


def test_search_does_not_offer_a_page_past_its_reach(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    items = [{"id": str(n)} for n in range(10)]
    _install(monkeypatch, _ok({"data": items, "count": 12000}))
    payload = _payload(
        zoho_desk.zoho_desk_search_tickets(text="refund", limit=10, from_index=4990)
    )
    assert payload["has_more"] is False
    assert payload["next_from_index"] is None
    assert "first 5000 matches" in payload["message"]


def test_a_capped_last_search_page_keeps_its_records_and_reach_notice(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    """The last page search reaches, too long for the output limit, is
    trimmed with its omitted ids; the notice that search stops there stays."""
    monkeypatch.setattr(zoho_desk, "get_tool_max_output_length", lambda: 2000)
    items = [{"id": str(n), "subject": "s" * 40} for n in range(100)]
    _install(monkeypatch, _ok({"data": items, "count": 12000}))
    payload = _payload(
        zoho_desk.zoho_desk_search_tickets(text="refund", limit=100, from_index=4900)
    )
    assert payload["status"] == "success"
    assert payload["truncated"] is True
    assert 0 < len(payload["tickets"]) < 100
    kept = [ticket["id"] for ticket in payload["tickets"]]
    assert kept + payload["omitted_ids"] == [str(n) for n in range(100)]
    assert payload["has_more"] is False
    assert "zoho_desk_get_ticket" in payload["message"]
    assert "first 5000 matches" in payload["message"]


def test_search_offers_the_last_reachable_page(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    items = [{"id": str(n)} for n in range(9)]
    _install(monkeypatch, _ok({"data": items, "count": 12000}))
    payload = _payload(
        zoho_desk.zoho_desk_search_contacts(text="a", limit=9, from_index=4990)
    )
    assert payload["has_more"] is True
    assert payload["next_from_index"] == 4999


@pytest.mark.parametrize(
    "call",
    [
        lambda: zoho_desk.zoho_desk_update_ticket("9", status=""),
        lambda: zoho_desk.zoho_desk_update_ticket("9", assignee_id=" "),
        lambda: zoho_desk.zoho_desk_create_ticket(
            subject="s", department_id="55", contact_id="c1", priority=""
        ),
        lambda: zoho_desk.zoho_desk_send_reply(
            "9", content="x", to="a@b.c", from_email_address="s@b.c", cc=""
        ),
    ],
)
def test_blank_field_is_refused_rather_than_sent(configured_env: None, call):
    """An empty string could read as "clear this field" (for example
    unassigning the ticket), so it never reaches Zoho."""
    payload = _payload(call())
    assert payload["status"] == "error"
    assert "cannot be empty" in payload["message"]


def test_message_body_keeps_a_trailing_newline(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    recorder = _install(monkeypatch, _ok({"id": "m1"}))
    zoho_desk.zoho_desk_add_comment("9", content="Called the customer.\n")
    assert recorder.call["json"]["content"] == "Called the customer.\n"


def test_update_that_may_have_landed_says_to_check_first(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    _install(monkeypatch, _FakeResponse(status_code=500, text=""))
    payload = _payload(zoho_desk.zoho_desk_update_ticket("9", status="Closed"))
    assert payload["status"] == "error"
    assert "may have been saved" in payload["message"]
    assert "zoho_desk_get_ticket" in payload["message"]


@pytest.mark.parametrize(
    "failure",
    [
        _FakeResponse(status_code=502, text="<html>" + "gateway " * 2000 + "</html>"),
        requests.ConnectionError("reset " * 2000),
    ],
)
def test_check_before_retry_survives_a_long_diagnostic(
    monkeypatch: pytest.MonkeyPatch, configured_env: None, failure: Any
):
    """The bounded error keeps the instruction and trims only the diagnostic,
    so a later retry is still told to check first."""
    _install(monkeypatch, failure)
    payload = _payload(
        zoho_desk.zoho_desk_create_ticket(
            subject="s", department_id="55", contact_id="c1"
        )
    )
    assert payload["status"] == "error"
    assert payload["message"].startswith("The ticket may have been created")
    assert "zoho_desk_search_tickets before creating it again" in payload["message"]
    assert len(payload["message"]) < 1100


def test_get_ticket_comment_reads_one_comment_in_full(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    recorder = _install(monkeypatch, _ok({"id": "m1", "content": "<p>hi</p>"}))
    payload = _payload(zoho_desk.zoho_desk_get_ticket_comment("9", "m1"))
    assert recorder.call["url"].endswith("/api/v1/tickets/9/comments/m1")
    assert recorder.call["params"] == {"include": "plainText"}
    assert payload["comment"]["id"] == "m1"


def test_comment_too_long_for_a_page_is_recoverable_by_its_get_tool(
    monkeypatch: pytest.MonkeyPatch, configured_env: None
):
    """A comment of the documented maximum (32,000 characters), returned as
    both HTML and plain text, is left out of the page with its id and a
    pointer to a tool that exists; that tool returns its text."""
    # Pinned: an ambient XAGENT_TOOL_MAX_OUTPUT_LENGTH must not decide
    # whether the page is trimmed.
    monkeypatch.setattr(zoho_desk, "get_tool_max_output_length", lambda: 51200)
    text = "word " * 6400  # 32,000 characters
    huge = {"id": "m1", "content": f"<p>{text}</p>", "plainText": text}
    _install(monkeypatch, _ok({"data": [huge]}), _ok(huge))
    payload = _payload(zoho_desk.zoho_desk_list_ticket_comments("9", limit=1))
    assert payload["comments"] == []
    assert payload["omitted_ids"] == ["m1"]
    assert "zoho_desk_get_ticket_comment" in payload["message"]

    single = _payload(zoho_desk.zoho_desk_get_ticket_comment("9", "m1"))
    assert single["comment"]["plainText"] == text
    assert "content" not in single["comment"]
    assert single["truncated"] is True


@pytest.mark.parametrize(
    ("call", "get_tool"),
    [
        (lambda: zoho_desk.zoho_desk_list_tickets(limit=8), "zoho_desk_get_ticket"),
        (
            lambda: zoho_desk.zoho_desk_list_ticket_threads("9", limit=8),
            "zoho_desk_get_ticket_thread",
        ),
        (lambda: zoho_desk.zoho_desk_list_departments(limit=8), None),
    ],
)
def test_trimmed_page_points_only_at_a_get_tool_that_exists(
    monkeypatch: pytest.MonkeyPatch, configured_env: None, call, get_tool
):
    monkeypatch.setattr(zoho_desk, "get_tool_max_output_length", lambda: 600)
    _install(
        monkeypatch,
        _ok({"data": [{"id": str(n), "x": "x" * 150} for n in range(8)]}),
    )
    message = _payload(call())["message"]
    if get_tool:
        assert get_tool in message
    else:
        assert "fetch each" not in message
        assert "smaller limit" in message


@pytest.mark.parametrize("cap", [20, 36, 40, 64, 100])
@pytest.mark.parametrize("count", [0, 3])
def test_page_under_a_tiny_output_cap_is_still_valid_json_within_it(
    monkeypatch: pytest.MonkeyPatch, configured_env: None, cap: int, count: int
):
    monkeypatch.setattr(zoho_desk, "get_tool_max_output_length", lambda: cap)
    _install(monkeypatch, _ok({"data": [{"id": str(n)} for n in range(count)]}))
    raw = zoho_desk.zoho_desk_list_ticket_comments("9")
    assert len(raw) <= cap
    # Within the cap, the parent output filter leaves it whole, so it stays
    # valid JSON there too.
    payload = _payload(raw)
    assert payload.get("status", "success") == "success"
    assert payload["truncated"] is True


_GETTERS = [
    (lambda: zoho_desk.zoho_desk_get_ticket_comment("9", "m1"), "comment"),
    (lambda: zoho_desk.zoho_desk_get_ticket_thread("9", "m1"), "thread"),
]


def _body_last(text: str, **extra: Any) -> dict[str, Any]:
    """Metadata first, both body fields last: the order in which a prefix of
    keys would keep only metadata."""
    return {
        "id": "m1",
        "commentedTime": "2026-12-01T00:00:00.000Z",
        "isPublic": False,
        **extra,
        "content": f"<div>{text}</div>",
        "plainText": text,
    }


@pytest.mark.parametrize(("call", "field"), _GETTERS)
def test_message_getter_keeps_the_text_whatever_the_field_order(
    monkeypatch: pytest.MonkeyPatch, configured_env: None, call, field: str
):
    monkeypatch.setattr(zoho_desk, "get_tool_max_output_length", lambda: 51200)
    text = "x" * 32000
    _install(monkeypatch, _ok(_body_last(text)))
    raw = call()
    payload = _payload(raw)
    assert len(raw) <= 51200
    assert payload[field]["plainText"] == text
    assert payload[field]["id"] == "m1"
    assert payload[field]["isPublic"] is False
    # The text is whole, so the message only reports the HTML left out.
    assert "content" in payload["message"]
    assert "cut" not in payload["message"]


@pytest.mark.parametrize(("call", "field"), _GETTERS)
def test_message_getter_cuts_the_text_to_fit_and_drops_big_metadata_first(
    monkeypatch: pytest.MonkeyPatch, configured_env: None, call, field: str
):
    monkeypatch.setattr(zoho_desk, "get_tool_max_output_length", lambda: 2000)
    text = "The customer asked for a refund. " * 500
    _install(monkeypatch, _ok(_body_last(text, attachments=[{"name": "a" * 5000}])))
    raw = call()
    payload = _payload(raw)
    assert len(raw) <= 2000
    assert payload["truncated"] is True
    record = payload[field]
    assert record["id"] == "m1"
    assert "attachments" not in record
    assert text.startswith(record["plainText"])
    assert len(record["plainText"]) > 1000
    assert "attachments" in payload["message"]


@pytest.mark.parametrize(("call", "field"), _GETTERS)
def test_message_getter_without_plain_text_cuts_the_html(
    monkeypatch: pytest.MonkeyPatch, configured_env: None, call, field: str
):
    monkeypatch.setattr(zoho_desk, "get_tool_max_output_length", lambda: 1000)
    html = "<p>" + "y" * 5000 + "</p>"
    _install(monkeypatch, _ok({"id": "m1", "content": html}))
    payload = _payload(call())
    assert html.startswith(payload[field]["content"])
    assert payload["truncated"] is True


@pytest.mark.parametrize(("call", "field"), _GETTERS)
def test_message_getter_that_fits_is_returned_whole(
    monkeypatch: pytest.MonkeyPatch, configured_env: None, call, field: str
):
    # Pinned: an ambient XAGENT_TOOL_MAX_OUTPUT_LENGTH must not decide
    # whether this small record fits.
    monkeypatch.setattr(zoho_desk, "get_tool_max_output_length", lambda: 51200)
    record = {"id": "m1", "content": "<p>hi</p>", "plainText": "hi"}
    _install(monkeypatch, _ok(record))
    payload = _payload(call())
    assert payload[field] == record
    assert "truncated" not in payload


@pytest.mark.parametrize(("call", "field"), _GETTERS)
def test_message_getter_gives_the_text_priority_over_metadata(
    monkeypatch: pytest.MonkeyPatch, configured_env: None, call, field: str
):
    """Metadata smaller than the cap but bigger than the room left for the
    text is dropped before the text is cut, and the message lists only the
    first few dropped names."""
    monkeypatch.setattr(zoho_desk, "get_tool_max_output_length", lambda: 4000)
    text = "z" * 3000
    many = {f"field{n:03d}": "v" * 20 for n in range(60)}
    _install(monkeypatch, _ok(_body_last(text, **many)))
    raw = call()
    payload = _payload(raw)
    assert len(raw) <= 4000
    assert payload[field]["plainText"] == text
    assert payload[field]["id"] == "m1"
    assert "cut" not in payload["message"]
    assert "more" in payload["message"]


@pytest.mark.parametrize(("call", "field"), _GETTERS)
def test_message_getter_uses_the_html_when_plain_text_is_empty(
    monkeypatch: pytest.MonkeyPatch, configured_env: None, call, field: str
):
    monkeypatch.setattr(zoho_desk, "get_tool_max_output_length", lambda: 1000)
    html = "<p>" + "y" * 5000 + "</p>"
    _install(monkeypatch, _ok({"id": "m1", "plainText": "", "content": html}))
    payload = _payload(call())
    assert html.startswith(payload[field]["content"])
    assert len(payload[field]["content"]) > 500


@pytest.mark.parametrize("count", [0, 3])
def test_page_at_a_36_character_cap_survives_the_parent_output_filter(
    monkeypatch: pytest.MonkeyPatch, configured_env: None, count: int
):
    """Through the no-spill path: the parent filter cuts strings at the same
    cap, and the result must still parse."""
    from xagent.core.tools.adapters.vibe.output_filter import OutputValueFilter

    monkeypatch.setattr(zoho_desk, "get_tool_max_output_length", lambda: 36)
    _install(monkeypatch, _ok({"data": [{"id": str(n)} for n in range(count)]}))
    filtered = OutputValueFilter(
        max_chars=36, max_fields=1000, max_recursion=20
    ).filter(zoho_desk.zoho_desk_list_ticket_comments("9"))
    assert json.loads(filtered)["truncated"] is True
