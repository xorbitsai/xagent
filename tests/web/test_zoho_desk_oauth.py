"""Zoho Desk OAuth helpers, refresh and launch env (xorbitsai/xagent-saas#3706).

Mocked against the Zoho Accounts and Desk API references; not yet run against
a live account.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from xagent.web import zoho_desk_oauth
from xagent.web.tools import config as tool_config
from xagent.web.tools.config import (
    WebToolConfig,
    _OAuthInstanceUrlRequired,
    _OAuthRefreshPermanentlyInvalid,
    build_oauth_refresh_request,
)
from xagent.web.tools.mcp import zoho_desk

TOKEN = "1000.zohoaccesstoken0123456789abcdef"


# ---------------------------------------------------------------------------
# Data centers
# ---------------------------------------------------------------------------


def test_data_centers_match_the_connector_hosts():
    """The connect flow and the connector must agree on every data center:
    a code one accepts and the other refuses would connect and then fail."""
    assert {
        code: hosts[1] for code, hosts in zoho_desk_oauth.ZOHO_DATA_CENTERS.items()
    } == zoho_desk.DESK_API_HOSTS


@pytest.mark.parametrize(
    ("location", "accounts_server", "expected"),
    [
        ("us", "https://accounts.zoho.com", "us"),
        ("au", "https://accounts.zoho.com.au", "au"),
        ("AU", "https://Accounts.Zoho.com.au/", "au"),
        ("ca", "https://accounts.zohocloud.ca", "ca"),
    ],
)
def test_callback_data_center_is_accepted_when_both_values_agree(
    location: str, accounts_server: str, expected: str
):
    assert (
        zoho_desk_oauth.data_center_from_callback(location, accounts_server) == expected
    )


@pytest.mark.parametrize(
    ("location", "accounts_server", "message"),
    [
        (None, "https://accounts.zoho.com", "which data center"),
        ("", "https://accounts.zoho.com", "which data center"),
        ("uk", "https://accounts.zoho.uk", "not supported"),
        ("au", "https://accounts.zoho.com", "does not match"),
        ("au", "https://evil.example/accounts.zoho.com.au", "does not match"),
        ("au", "http://accounts.zoho.com.au", "does not match"),
        ("au", None, "does not match"),
    ],
)
def test_callback_data_center_is_refused_otherwise(
    location: Any, accounts_server: Any, message: str
):
    with pytest.raises(zoho_desk_oauth.ZohoDeskOAuthError, match=message):
        zoho_desk_oauth.data_center_from_callback(location, accounts_server)


def test_token_url_comes_from_the_table():
    assert (
        zoho_desk_oauth.token_url("au") == "https://accounts.zoho.com.au/oauth/v2/token"
    )


def test_stored_connection_round_trips():
    connection = zoho_desk_oauth.ZohoDeskConnection("eu", "7001234")
    assert connection.instance_url() == "eu:7001234"
    assert zoho_desk_oauth.parse_connection("eu:7001234") == connection


@pytest.mark.parametrize(
    "value",
    [None, "", "eu", "eu:", ":7001234", "uk:7001234", "eu:abc", "eu:70:01", 5],
)
def test_malformed_stored_connection_is_refused(value: Any):
    with pytest.raises(ValueError):
        zoho_desk_oauth.parse_connection(value)


# ---------------------------------------------------------------------------
# Organization and agent lookup
# ---------------------------------------------------------------------------


class _Response:
    def __init__(self, status_code: int = 200, payload: Any = None, text: str = ""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self) -> Any:
        if self._payload is None:
            raise ValueError("no JSON")
        return self._payload


def _install_get(monkeypatch: pytest.MonkeyPatch, *responses: Any) -> list[dict]:
    calls: list[dict] = []
    queue = list(responses)

    def _get(url: str, **kwargs: Any) -> Any:
        calls.append({"url": url, **kwargs})
        response = queue.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(zoho_desk_oauth.requests, "get", _get)
    return calls


def test_identity_reads_the_one_organization_then_the_agent(
    monkeypatch: pytest.MonkeyPatch,
):
    calls = _install_get(
        monkeypatch,
        _Response(payload={"data": [{"id": "7001234", "companyName": "Acme"}]}),
        _Response(payload={"id": "900001", "emailId": "ann@acme.example"}),
    )
    identity = zoho_desk_oauth.fetch_identity(TOKEN, "au")
    assert identity == zoho_desk_oauth.ZohoDeskIdentity(
        org_id="7001234", agent_id="900001", email="ann@acme.example"
    )
    orgs, me = calls
    assert orgs["url"] == "https://desk.zoho.com.au/api/v1/accessibleOrganizations"
    assert orgs["headers"]["Authorization"] == f"Zoho-oauthtoken {TOKEN}"
    assert "orgId" not in orgs["headers"]
    assert orgs["allow_redirects"] is False
    assert me["url"] == "https://desk.zoho.com.au/api/v1/myinfo"
    assert me["headers"]["orgId"] == "7001234"


def test_numeric_ids_are_kept_as_text(monkeypatch: pytest.MonkeyPatch):
    _install_get(
        monkeypatch,
        _Response(payload={"data": [{"id": 7001234}]}),
        _Response(payload={"id": 900001}),
    )
    identity = zoho_desk_oauth.fetch_identity(TOKEN, "us")
    assert identity.org_id == "7001234"
    assert identity.agent_id == "900001"
    assert identity.email is None


@pytest.mark.parametrize("me", [{}, {"id": ""}, {"id": None}, {"id": True}, []])
def test_missing_agent_id_is_refused(monkeypatch: pytest.MonkeyPatch, me: Any):
    """The agent id identifies the connection; without it a reconnect would
    add a row instead of replacing the old one."""
    _install_get(
        monkeypatch,
        _Response(payload={"data": [{"id": "7001234"}]}),
        _Response(payload=me),
    )
    with pytest.raises(zoho_desk_oauth.ZohoDeskOAuthError):
        zoho_desk_oauth.fetch_identity(TOKEN, "us")


@pytest.mark.parametrize(
    ("organizations", "message"),
    [
        ({"data": []}, "no Zoho Desk organization"),
        ({}, "no Zoho Desk organization"),
        ({"data": [{"id": "1"}, {"id": "2"}]}, "more than one"),
        ({"data": [{"id": "../1"}]}, "invalid Desk organization id"),
        ({"data": [{"id": True}]}, "invalid Desk organization id"),
    ],
)
def test_organization_count_other_than_one_is_refused(
    monkeypatch: pytest.MonkeyPatch, organizations: dict, message: str
):
    _install_get(monkeypatch, _Response(payload=organizations))
    with pytest.raises(zoho_desk_oauth.ZohoDeskOAuthError, match=message):
        zoho_desk_oauth.fetch_identity(TOKEN, "us")


def test_failed_lookup_never_echoes_the_token(monkeypatch: pytest.MonkeyPatch):
    _install_get(
        monkeypatch,
        zoho_desk_oauth.requests.RequestException(f"boom {TOKEN}"),
    )
    with pytest.raises(zoho_desk_oauth.ZohoDeskOAuthError) as excinfo:
        zoho_desk_oauth.fetch_identity(TOKEN, "us")
    assert TOKEN not in str(excinfo.value)


def test_http_error_is_reported(monkeypatch: pytest.MonkeyPatch):
    _install_get(monkeypatch, _Response(status_code=401, text="INVALID_OAUTH"))
    with pytest.raises(zoho_desk_oauth.ZohoDeskOAuthError, match="HTTP 401"):
        zoho_desk_oauth.fetch_identity(TOKEN, "us")


# ---------------------------------------------------------------------------
# Refresh
# ---------------------------------------------------------------------------


def _provider_config() -> SimpleNamespace:
    return SimpleNamespace(
        token_url="https://accounts.zoho.com/oauth/v2/token", default_scopes=[]
    )


async def _refresh_request(instance_url: Any) -> Any:
    return await build_oauth_refresh_request(
        "zoho-desk",
        _provider_config(),
        client_id="cid",
        client_secret="secret",
        access_token="old",
        refresh_token="1000.refresh",
        instance_url=instance_url,
        user_id=1,
    )


@pytest.mark.asyncio
async def test_refresh_goes_to_the_connection_data_center():
    request = await _refresh_request("au:7001234")
    assert request.method == "POST"
    assert request.url == "https://accounts.zoho.com.au/oauth/v2/token"
    assert request.kwargs["data"] == {
        "grant_type": "refresh_token",
        "refresh_token": "1000.refresh",
        "client_id": "cid",
        "client_secret": "secret",
    }
    assert request.kwargs["follow_redirects"] is False
    # The stored data center is never replaced by a refresh response.
    assert request.account_hosted is True


@pytest.mark.asyncio
@pytest.mark.parametrize("instance_url", [None, "", "zz:1", "au:abc"])
async def test_refresh_without_a_valid_stored_data_center_is_permanent(
    instance_url: Any,
):
    with pytest.raises(_OAuthRefreshPermanentlyInvalid):
        await _refresh_request(instance_url)


def test_revoked_refresh_token_code_is_recognised():
    assert (
        "invalid_code"
        in (tool_config._PROVIDER_DEAD_REFRESH_TOKEN_ERROR_CODES["zoho-desk"])
    )


# ---------------------------------------------------------------------------
# Launch env
# ---------------------------------------------------------------------------


def _zoho_app_info() -> dict:
    return {
        "launch_config": {
            "command": "python",
            "args": ["-m", "xagent.web.tools.mcp.zoho_desk"],
            "env_mapping": {
                "ZOHO_DESK_ACCESS_TOKEN": "access_token",
                "ZOHO_DESK_DATA_CENTER": "zoho_desk_data_center",
                "ZOHO_DESK_ORG_ID": "zoho_desk_org_id",
            },
        }
    }


def test_launch_env_splits_the_stored_connection():
    transport_config = WebToolConfig(
        db=None, request=None
    )._build_oauth_mcp_stdio_transport_config(
        server=SimpleNamespace(name="Zoho Desk"),
        app_info=_zoho_app_info(),
        access_token=TOKEN,
        instance_url="au:7001234",
    )
    env = transport_config["env"]
    assert env["ZOHO_DESK_ACCESS_TOKEN"] == TOKEN
    assert env["ZOHO_DESK_DATA_CENTER"] == "au"
    assert env["ZOHO_DESK_ORG_ID"] == "7001234"


@pytest.mark.parametrize("instance_url", [None, "au", "https://x.example"])
def test_launch_without_a_valid_stored_connection_asks_to_reconnect(
    instance_url: Any,
):
    with pytest.raises(_OAuthInstanceUrlRequired):
        WebToolConfig(db=None, request=None)._build_oauth_mcp_stdio_transport_config(
            server=SimpleNamespace(name="Zoho Desk"),
            app_info=_zoho_app_info(),
            access_token=TOKEN,
            instance_url=instance_url,
        )


def test_registry_provider_row_matches_the_oauth_helper():
    from xagent.web.builtin_mcp_registry import get_builtin_oauth_provider_rows

    (row,) = [
        row
        for row in get_builtin_oauth_provider_rows()
        if row["provider_name"] == zoho_desk_oauth.PROVIDER_NAME
    ]
    assert row["auth_url"] == zoho_desk_oauth.AUTHORIZE_URL
    assert row["token_url"] == zoho_desk_oauth.token_url("us")


@pytest.mark.parametrize(
    ("code", "client_rejected"),
    [
        ("invalid_client", True),
        ("invalid_client_secret", True),
        ("invalid_code", False),
    ],
)
def test_refresh_client_errors_are_told_apart_from_a_dead_token(
    code: str, client_rejected: bool
):
    from xagent.web.oauth_client_verification import is_client_rejected

    assert is_client_rejected("zoho-desk", 200, {"error": code}) is client_rejected
