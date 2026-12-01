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
