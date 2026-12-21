"""QuickBooks connects through Composio-hosted auth (ITDEV-1136).

QuickBooks has no native Intuit client and no backend switch: both Toby
(actor) and web connects always go through Composio's ``quickbooks``
toolkit, without any ``oauth_providers`` row, and the catalog offers it only
where its Composio auth config is set. The grant is keyed by the company (realm) the
connected account names, after that company's CompanyInfo is read through
Composio's proxy. Composio is faked here; no request leaves the process.
"""

from __future__ import annotations

import logging
from typing import Any
from urllib.parse import urlsplit

import pytest

from xagent.web import composio_apps, composio_auth
from xagent.web.api import auth as auth_api
from xagent.web.builtin_mcp_registry import get_builtin_public_mcp_app
from xagent.web.mcp_apps import ensure_builtin_oauth_server_definition
from xagent.web.models.actor_oauth_flow import ActorOAuthFlowState
from xagent.web.models.mcp import UserMCPServer
from xagent.web.models.oauth_provider import OAuthProvider
from xagent.web.models.public_mcp import PublicMCPApp

from . import composio_web_start as web_start
from . import test_composio_facebook_connect as facebook_connect
from .test_composio_facebook_connect import (
    CALLBACK_URL,
    COMPOSIO_REDIRECT,
    OWNER,
    Browser,
    FakeComposio,
    _flow_cookies,
    _grants,
    _meta_provider,
    _Response,
    _verify_url,
)

composio_env = facebook_connect.composio_env
db_session = facebook_connect.db_session

QUICKBOOKS_AUTH_CONFIG_ID = "ac_quickbooks_test"
REALM = "9130347596974445"
COMPANY_INFO_URL = (
    f"https://quickbooks.api.intuit.com/v3/company/{REALM}/companyinfo/{REALM}"
)


class QuickBooksComposio(FakeComposio):
    """Composio answering for QuickBooks accounts too."""

    def __init__(self) -> None:
        super().__init__()
        # The connected account's ``state.val``; a test may replace it.
        self.quickbooks_state: Any = {"realmId": REALM}
        self.company_info: Any = {"CompanyInfo": {"Id": "1", "CompanyName": "Acme"}}

    def request(self, *, method, url, headers, json, timeout):  # noqa: A002
        path = url[len(composio_auth.COMPOSIO_API_BASE_URL) :]
        if method == "POST" and path == "/tools/execute/QUICKBOOKS_GET_COMPANY_INFO":
            self.calls.append((method, path, json))
            return _Response(200, {"successful": True, "data": self.company_info})
        if method == "POST" and path == "/tools/execute/proxy":
            if urlsplit(json["endpoint"]).hostname == "quickbooks.api.intuit.com":
                self.calls.append((method, path, json))
                return _Response(200, {"data": self.company_info, "status": 200})
        response = super().request(
            method=method, url=url, headers=headers, json=json, timeout=timeout
        )
        if (
            method == "GET"
            and path.startswith("/connected_accounts/")
            and self.auth_configs.get(path.rsplit("/", 1)[1])
            == QUICKBOOKS_AUTH_CONFIG_ID
        ):
            response._payload["toolkit"] = {"slug": "quickbooks"}
            response._payload["state"] = {
                "authScheme": "OAUTH2",
                "val": self.quickbooks_state,
            }
        return response


@pytest.fixture
def composio(monkeypatch) -> QuickBooksComposio:
    fake = QuickBooksComposio()
    monkeypatch.setattr(composio_auth.requests, "request", fake.request)
    return fake


@pytest.fixture
def quickbooks_env(composio_env, monkeypatch):
    monkeypatch.delenv("XAGENT_QUICKBOOKS_MANAGED_READS", raising=False)
    monkeypatch.setenv("COMPOSIO_QUICKBOOKS_AUTH_CONFIG_ID", QUICKBOOKS_AUTH_CONFIG_ID)


@pytest.fixture
def quickbooks(db_session, quickbooks_env, composio):
    """QuickBooks switched on, its connector installed for the user."""
    db, user = db_session
    # The migration-seeded Meta row whose callback URL every Composio app uses.
    meta = _meta_provider()
    db.add(
        OAuthProvider(
            **{
                name: getattr(meta, name)
                for name in (
                    "provider_name",
                    "client_id",
                    "client_secret",
                    "auth_url",
                    "token_url",
                    "redirect_uri",
                    "userinfo_url",
                    "user_id_path",
                    "email_path",
                    "default_scopes",
                )
            },
            name="Meta",
        )
    )
    app = get_builtin_public_mcp_app("quickbooks")
    assert app is not None
    db.add(PublicMCPApp(**{**app, "is_visible_in_connector": True}))
    db.commit()
    server = ensure_builtin_oauth_server_definition(db, app_id="quickbooks")
    db.add(
        UserMCPServer(
            user_id=int(user.id),
            mcpserver_id=int(server.id),
            is_owner=True,
            is_active=True,
        )
    )
    db.commit()
    return db, user, composio


def _start_actor(db, user, browser: Browser) -> Any:
    response = auth_api.start_builtin_oauth_for_resource_owner(
        provider="quickbooks",
        app_id="quickbooks",
        user=user,
        resource_owner_key=OWNER,
        redirect="https://toby.example.com/settings",
        db=db,
        db_provider=None,
    )
    db.commit()
    browser.receive(response)
    return response


def _connect_actor(db, user, composio: QuickBooksComposio) -> Any:
    browser = Browser()
    begin = browser.get(db, _start_actor(db, user, browser).headers["location"])
    assert begin.status_code == 302, begin.body
    assert begin.headers["location"] == COMPOSIO_REDIRECT
    return browser.get(db, _verify_url(composio))


def _identity_reads(composio: QuickBooksComposio) -> list[Any]:
    return [body for _, path, body in composio.calls if path == "/tools/execute/proxy"]


# --- Registration ---------------------------------------------------------------


def test_quickbooks_is_registered_on_composios_quickbooks_toolkit():
    app = composio_apps.COMPOSIO_APPS["quickbooks"]

    assert (app.provider, app.toolkit_slug, app.web_start) == (
        "quickbooks",
        "quickbooks",
        True,
    )
    # Composio-only: no backend switch.
    assert app.backend_env is None
    assert app.auth_config_env == "COMPOSIO_QUICKBOOKS_AUTH_CONFIG_ID"


def test_quickbooks_goes_through_composio_where_configured(quickbooks_env):
    app = composio_apps.composio_web_app("quickbooks", "quickbooks")
    assert app is not None and app.app_id == "quickbooks"
    assert composio_apps.composio_app("quickbooks", "quickbooks") is app
    # Only ever started under its own provider.
    assert composio_apps.composio_app("salesforce", "quickbooks") is None


def test_unconfigured_quickbooks_is_off_and_claims_no_callbacks(
    composio_env, monkeypatch
):
    """Without its auth config it is not offered, and a denial-shaped
    callback is not taken as a Composio one on its account."""
    monkeypatch.delenv("COMPOSIO_QUICKBOOKS_AUTH_CONFIG_ID", raising=False)
    for app in composio_apps.COMPOSIO_APPS.values():
        if app.backend_env is not None:
            monkeypatch.delenv(app.backend_env, raising=False)

    assert composio_apps.composio_app("quickbooks", "quickbooks") is None
    assert (
        composio_auth.callback_step(
            {"status": "failed", "connected_account_id": "ca_x"}
        )
        is None
    )


def test_the_builtin_row_is_visible_and_composio_only():
    app = get_builtin_public_mcp_app("quickbooks")

    assert app is not None
    assert app["transport"] == "oauth"
    assert app["provider_name"] == "quickbooks"
    assert app["is_visible_in_connector"] is True
    assert "env_mapping" not in app["launch_config"]
    assert app["launch_config"]["args"] == ["-m", "xagent.web.tools.mcp.quickbooks"]


# --- The realm on the connected account ------------------------------------------


@pytest.mark.parametrize(
    "account",
    [
        {"state": {"val": {"realmId": REALM}}},
        {"state": {"val": {"realm_id": REALM}}},
        {"data": {"realmId": REALM}},
        # Composio may keep the realm as a JSON number.
        {"state": {"val": {"realm_id": int(REALM)}}, "data": {"realm_id": int(REALM)}},
        # Masked at the top level, kept in full with the callback's data.
        {
            "state": {"val": {"realm_id": REALM[:4] + "..."}},
            "data": {"realm_id": REALM[:4] + "...", "queryParams": {"realmId": REALM}},
        },
        {"data": {"realm_id": "REDACTED", "extra_data": {"realm_id": REALM}}},
        {"data": {"base_url": f"https://quickbooks.api.intuit.com/v3/company/{REALM}"}},
    ],
)
def test_the_realm_is_read_from_the_account(account):
    assert composio_apps.quickbooks_realm_id(account) == REALM


@pytest.mark.parametrize(
    "account",
    [
        {},
        {"state": {"val": {}}},
        {"state": {"val": {"realmId": ""}}},
        {"state": {"val": {"realmId": "123/../456"}}},
        {"state": {"val": {"realmId": 0}}},
        {"state": {"val": {"realmId": -5}}},
        {"state": {"val": {"realmId": True}}},
        {"state": {"val": {"realmId": 9130347596974445.0}}},
        {"state": {"val": {"realm_id": REALM[:4] + "..."}}},
        {"state": {"val": {"queryParams": {"realmId": REALM}}}},
        {"data": {"queryParams": {"realmId": "123..."}}},
        {"data": {"base_url": "https://quickbooks.api.intuit.com"}},
        {
            "data": {
                "base_url": f"https://quickbooks.api.intuit.com/v3/company/{REALM}x"
            }
        },
        {"params": {"realmId": REALM}},
        {"state": "ACTIVE", "data": None},
    ],
)
def test_no_realm_is_taken_from_anything_else(account):
    assert composio_apps.quickbooks_realm_id(account) is None


# --- Connect --------------------------------------------------------------------


def test_an_actor_connect_stores_the_company_it_read(quickbooks):
    db, user, composio = quickbooks

    response = _connect_actor(db, user, composio)

    assert response.status_code == 200, response.body
    (identity,) = _identity_reads(composio)
    assert identity["endpoint"] == COMPANY_INFO_URL
    assert identity["method"] == "GET"
    assert identity["parameters"] == [
        {"name": "minorversion", "value": "75", "type": "query"},
        # QuickBooks answers XML unless asked for JSON.
        {"name": "Accept", "value": "application/json", "type": "header"},
    ]
    (grant,) = _grants(db)
    assert (grant.provider, grant.provider_user_id, grant.token_type) == (
        "quickbooks",
        REALM,
        "composio",
    )
    assert grant.access_token == composio.created[-1]
    assert db.query(ActorOAuthFlowState).count() == 0


def test_a_connect_needs_no_provider_row(quickbooks, monkeypatch):
    db, user, composio = quickbooks
    monkeypatch.delenv("QUICKBOOKS_CLIENT_ID", raising=False)
    assert (
        db.query(OAuthProvider)
        .filter(OAuthProvider.provider_name == "quickbooks")
        .first()
        is None
    )

    response = _connect_actor(db, user, composio)

    assert response.status_code == 200, response.body


def test_an_account_naming_no_company_is_refused_without_a_proxy_call(
    quickbooks, caplog
):
    db, user, composio = quickbooks
    composio.quickbooks_state = {"scope": "com.intuit.quickbooks.accounting"}

    with caplog.at_level(logging.WARNING):
        response = _connect_actor(db, user, composio)

    assert response.status_code == 400
    body = response.body.decode()
    assert "doesn't name a QuickBooks Online company" in body
    assert "choose the QuickBooks Online company" in body
    assert _identity_reads(composio) == []
    assert _grants(db) == []
    # Where the realm might be is logged by key name, never by value.
    (line,) = [
        r.getMessage() for r in caplog.records if "names no realm" in r.getMessage()
    ]
    assert "state.val keys=['scope']" in line
    assert "com.intuit" not in line


def test_a_malformed_realm_is_logged_by_type_never_by_value(quickbooks, caplog):
    db, user, composio = quickbooks
    composio.quickbooks_state = {"realm_id": " 4620816365171352 "}

    with caplog.at_level(logging.WARNING):
        response = _connect_actor(db, user, composio)

    assert response.status_code == 400
    assert _identity_reads(composio) == []
    (line,) = [
        r.getMessage() for r in caplog.records if "names no realm" in r.getMessage()
    ]
    assert "realm={'realm_id': 'str(len=18,digits=False)'}" in line
    assert "base_url company path=False" in line
    assert "4620816365171352" not in line


def test_a_reply_without_company_info_is_refused(quickbooks):
    db, user, composio = quickbooks
    composio.company_info = {"Fault": {"Error": [{"Message": "denied"}]}}

    response = _connect_actor(db, user, composio)

    assert response.status_code == 503
    assert "can't be connected right now" in response.body.decode()
    assert _grants(db) == []
    # The account the refused connect activated is deleted.
    assert composio.paths("DELETE") == [f"/connected_accounts/{composio.created[-1]}"]


def test_a_web_connect_goes_through_composio(quickbooks):
    db, user, composio = quickbooks
    browser = Browser()

    response, _ = web_start.web_begin(db, user, "quickbooks", "quickbooks", "launch")
    location, _ = web_start.begin_redirect(response)
    assert location.startswith(f"{CALLBACK_URL}?state=")
    browser.receive(response)

    assert browser.get(db, location).status_code == 302
    verify = browser.get(db, _verify_url(composio))
    assert verify.status_code == 200, verify.body

    db.expire_all()
    (grant,) = _grants(db)
    assert grant.resource_owner_key is None
    assert (grant.provider, grant.provider_user_id) == ("quickbooks", REALM)
    assert _flow_cookies(browser) == []


# --- Launch and catalog ---------------------------------------------------------


def test_the_launch_carries_the_verified_realm(monkeypatch):
    from xagent.web.tools import config as tools_config

    monkeypatch.setenv("COMPOSIO_API_KEY", "key")

    env = tools_config._composio_grant_env(
        app_id="quickbooks",
        connected_account_id="ca_1",
        composio_user_id="xagent-user",
        provider_user_id=REALM,
    )

    assert env["QUICKBOOKS_REALM_ID"] == REALM


def test_a_grant_without_a_realm_is_reported_unavailable(monkeypatch):
    from xagent.web.tools import config as tools_config

    monkeypatch.setenv("COMPOSIO_API_KEY", "key")

    with pytest.raises(tools_config._OAuthInstanceUrlRequired):
        tools_config._composio_grant_env(
            app_id="quickbooks",
            connected_account_id="ca_1",
            composio_user_id="xagent-user",
        )


def test_other_apps_get_no_realm(monkeypatch):
    from xagent.web.tools import config as tools_config

    monkeypatch.setenv("COMPOSIO_API_KEY", "key")

    env = tools_config._composio_grant_env(
        app_id="salesforce",
        connected_account_id="ca_1",
        composio_user_id="xagent-user",
        provider_user_id="005Hs00000AbCdEFGH",
    )

    assert "QUICKBOOKS_REALM_ID" not in env


@pytest.mark.parametrize(
    "unset",
    [
        None,
        "COMPOSIO_QUICKBOOKS_AUTH_CONFIG_ID",
        "COMPOSIO_API_KEY",
        "COMPOSIO_USER_ID_SECRET",
    ],
)
def test_the_catalog_shows_quickbooks_only_where_composio_is_configured(
    monkeypatch, unset
):
    from xagent.web.mcp_apps import _app_to_dict

    for name in (
        "COMPOSIO_QUICKBOOKS_AUTH_CONFIG_ID",
        "COMPOSIO_API_KEY",
        "COMPOSIO_USER_ID_SECRET",
    ):
        monkeypatch.setenv(name, "set")
    if unset is not None:
        monkeypatch.delenv(unset)
    app = get_builtin_public_mcp_app("quickbooks")
    assert app is not None

    shown = _app_to_dict(PublicMCPApp(**app))

    assert shown["is_visible_in_connector"] is (unset is None)


def test_masked_realm_verifies_the_exact_account_and_survives_flag_rollback(
    quickbooks, monkeypatch
):
    from xagent.web.tools.config import _composio_grant_env

    db, user, api = quickbooks
    monkeypatch.setenv("XAGENT_QUICKBOOKS_MANAGED_READS", "1")
    api.quickbooks_state = {"realm_id": "1234****"}
    assert _connect_actor(db, user, api).status_code == 200
    (grant,) = _grants(db)
    account = api.created[-1]
    assert grant.provider_user_id == grant.access_token == account
    assert _identity_reads(api) == []
    assert [
        body for _, path, body in api.calls if path.endswith("GET_COMPANY_INFO")
    ] == [
        {
            "arguments": {},
            "connected_account_id": account,
            "user_id": api.owners[account],
            "version": "20261214_00",
        }
    ]

    monkeypatch.delenv("XAGENT_QUICKBOOKS_MANAGED_READS")
    env = _composio_grant_env(
        app_id="quickbooks",
        connected_account_id=account,
        composio_user_id=grant.instance_url,
        provider_user_id=grant.provider_user_id,
    )
    assert "QUICKBOOKS_REALM_ID" not in env
    assert env["QUICKBOOKS_READ_ONLY"] == "1"


def test_failed_managed_reconnect_preserves_the_working_account(
    quickbooks, monkeypatch
):
    db, user, api = quickbooks
    monkeypatch.setenv("XAGENT_QUICKBOOKS_MANAGED_READS", "1")
    api.quickbooks_state = {}
    assert _connect_actor(db, user, api).status_code == 200
    first = api.created[-1]
    api.company_info = {"CompanyInfo": {}}
    assert _connect_actor(db, user, api).status_code == 503
    (grant,) = _grants(db)
    assert grant.access_token == first
    assert api.paths("DELETE") == [f"/connected_accounts/{api.created[-1]}"]


def test_masked_reconnect_cannot_downgrade_a_realm_grant(quickbooks, monkeypatch):
    db, user, api = quickbooks
    monkeypatch.setenv("XAGENT_QUICKBOOKS_MANAGED_READS", "1")
    assert _connect_actor(db, user, api).status_code == 200
    first = api.created[-1]
    api.quickbooks_state = {"realm_id": "1234****"}
    response = _connect_actor(db, user, api)
    assert response.status_code == 409
    assert "read-only" in response.body.decode()
    (grant,) = _grants(db)
    assert (grant.provider_user_id, grant.access_token) == (REALM, first)
    assert api.paths("DELETE") == [f"/connected_accounts/{api.created[-1]}"]
