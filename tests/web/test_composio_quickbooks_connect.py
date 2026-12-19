"""QuickBooks connects through Composio-hosted auth (ITDEV-1136).

QuickBooks has no native Intuit client and no backend switch: both Toby
(actor) and web connects always go through Composio's ``quickbooks`` toolkit,
without any ``oauth_providers`` row, and the catalog offers it only where its
Composio auth config is set. A connect verifies the account it activated by
running Composio's own ``QUICKBOOKS_GET_COMPANY_INFO`` tool on exactly that
connected account and Composio user, the same tool and execution path the
runtime uses, and stores the verified connected account id as the grant's
provider_user_id. Nothing is read from the account's own fields: no company
id, no realm and no URL. Composio is faked here; no request leaves the
process.
"""

from __future__ import annotations

from typing import Any

import pytest

from xagent.web import composio_apps, composio_auth
from xagent.web.api import auth as auth_api
from xagent.web.builtin_mcp_registry import get_builtin_public_mcp_app
from xagent.web.mcp_apps import ensure_builtin_oauth_server_definition
from xagent.web.models.actor_oauth_flow import ActorOAuthFlowState
from xagent.web.models.mcp import UserMCPServer
from xagent.web.models.oauth_provider import OAuthProvider
from xagent.web.models.public_mcp import PublicMCPApp
from xagent.web.models.user_oauth import UserOAuth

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
COMPANY_INFO_TOOL = "QUICKBOOKS_GET_COMPANY_INFO"
TOOL_PATH = f"/tools/execute/{COMPANY_INFO_TOOL}"
COMPANY_INFO = {"CompanyInfo": {"Id": "1", "CompanyName": "Acme Pty Ltd"}}


class QuickBooksComposio(FakeComposio):
    """Composio answering for QuickBooks accounts and tools too."""

    def __init__(self) -> None:
        super().__init__()
        # The connected account's ``state.val``; a test may replace it.
        self.quickbooks_state: Any = {"realm_id": "9130347596974445..."}
        # What the CompanyInfo tool answers with, and whether it succeeds.
        self.company_info: Any = COMPANY_INFO
        self.company_info_problem: str | None = None
        self.company_info_status = 200

    def request(self, *, method, url, headers, json, timeout, **kwargs):  # noqa: A002
        path = url[len(composio_auth.COMPOSIO_API_BASE_URL) :]
        if method == "POST" and path == TOOL_PATH:
            assert headers["x-api-key"] == facebook_connect.API_KEY
            self.calls.append((method, path, json))
            if self.company_info_status != 200:
                return _Response(
                    self.company_info_status,
                    {"error": {"message": "tool unavailable", "slug": "NotFound"}},
                )
            return _Response(
                200,
                {
                    "data": self.company_info,
                    "error": self.company_info_problem,
                    "successful": self.company_info_problem is None,
                },
            )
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


def _begin_and_verify(db, user, browser: Browser, composio: FakeComposio) -> Any:
    begin = browser.get(db, _start_actor(db, user, browser).headers["location"])
    assert begin.status_code == 302, begin.body
    assert begin.headers["location"] == COMPOSIO_REDIRECT
    return browser.get(db, _verify_url(composio))


def _connect_actor(db, user, composio: FakeComposio) -> Any:
    return _begin_and_verify(db, user, Browser(), composio)


def _tool_calls(composio: QuickBooksComposio) -> list[Any]:
    return [body for _, path, body in composio.calls if path == TOOL_PATH]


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


def test_quickbooks_is_verified_by_its_own_tool_not_a_proxied_endpoint():
    app = composio_apps.COMPOSIO_APPS["quickbooks"]

    assert app.identity_tool == COMPANY_INFO_TOOL
    assert app.identity_tool_arguments == ()
    assert app.tools_version == "20261214_00"
    assert app.identity_url is None
    assert app.identity_field is None
    assert app.identity_params == ()
    assert app.identity_id_pattern.fullmatch("ca_quickbooks_1")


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


# --- What a company answer proves ------------------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        {"CompanyInfo": {"CompanyName": "Acme Pty Ltd"}},
        {"CompanyInfo": {"Id": "1", "LegalName": "Acme", "CompanyName": "Acme"}},
        # A company whose displayed name is only the legal one.
        {"CompanyInfo": {"Id": "1", "LegalName": "Acme Pty Ltd"}},
        '{"CompanyInfo": {"CompanyName": "Acme Pty Ltd"}}',
        {"CompanyName": "Acme Pty Ltd"},
    ],
)
def test_a_company_answer_with_a_name_proves_the_account(answer):
    assert composio_apps.quickbooks_company_info_valid(answer) is True
    assert composio_apps.quickbooks_company_name(answer) in (
        "Acme Pty Ltd",
        "Acme",
    )


@pytest.mark.parametrize(
    "answer",
    [
        None,
        {},
        "",
        {"CompanyInfo": {}},
        {"CompanyInfo": {"Id": "1"}},
        {"CompanyInfo": {"CompanyName": "   "}},
        {"CompanyInfo": "Acme"},
        {"Fault": {"Error": [{"Message": "denied"}]}},
        "not json",
    ],
)
def test_a_company_answer_without_a_name_proves_nothing(answer):
    assert composio_apps.quickbooks_company_info_valid(answer) is False


# --- Connect --------------------------------------------------------------------


def test_an_actor_connect_verifies_the_account_it_activated(quickbooks):
    db, user, composio = quickbooks

    response = _connect_actor(db, user, composio)

    assert response.status_code == 200, response.body
    account_id = composio.created[-1]
    (tool_call,) = _tool_calls(composio)
    assert tool_call["connected_account_id"] == account_id
    assert tool_call["user_id"] == facebook_connect._expected_composio_user(user)
    assert tool_call["arguments"] == {}
    assert tool_call["version"] == "20261214_00"
    (grant,) = _grants(db)
    assert (grant.provider, grant.provider_user_id, grant.token_type) == (
        "quickbooks",
        account_id,
        "composio",
    )
    # The account itself is what every later tool call runs on.
    assert grant.access_token == account_id
    assert db.query(ActorOAuthFlowState).count() == 0


def test_a_connect_reads_nothing_from_the_accounts_own_fields(quickbooks):
    """The account Composio reports names no company anywhere, which is what
    stage showed; a connect must not depend on it."""
    db, user, composio = quickbooks
    composio.quickbooks_state = {"scope": "com.intuit.quickbooks.accounting"}

    response = _connect_actor(db, user, composio)

    assert response.status_code == 200, response.body
    (grant,) = _grants(db)
    assert grant.provider_user_id == composio.created[-1]


def test_a_connect_makes_no_proxy_call(quickbooks):
    db, user, composio = quickbooks

    _connect_actor(db, user, composio)

    assert "/tools/execute/proxy" not in composio.paths("POST")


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


def test_a_tool_answer_without_a_company_is_refused(quickbooks):
    db, user, composio = quickbooks
    composio.company_info = {"CompanyInfo": {}}

    response = _connect_actor(db, user, composio)

    assert response.status_code == 503
    assert "can't be connected right now" in response.body.decode()
    assert _grants(db) == []
    # The account the refused connect activated is deleted.
    assert composio.paths("DELETE") == [f"/connected_accounts/{composio.created[-1]}"]


def test_a_tool_that_reports_failure_is_refused(quickbooks):
    db, user, composio = quickbooks
    composio.company_info_problem = "QuickBooks refused the connection"

    response = _connect_actor(db, user, composio)

    assert response.status_code == 503
    assert _grants(db) == []
    assert composio.paths("DELETE") == [f"/connected_accounts/{composio.created[-1]}"]


def test_a_composio_refusal_of_the_tool_is_refused(quickbooks):
    db, user, composio = quickbooks
    composio.company_info_status = 404

    response = _connect_actor(db, user, composio)

    assert response.status_code == 503
    assert _grants(db) == []
    assert composio.paths("DELETE") == [f"/connected_accounts/{composio.created[-1]}"]


def test_a_failed_reconnect_keeps_the_connection_that_worked(quickbooks):
    db, user, composio = quickbooks
    assert _connect_actor(db, user, composio).status_code == 200
    (before,) = _grants(db)
    kept = (before.id, before.access_token, before.provider_user_id)
    composio.company_info = {"CompanyInfo": {}}

    response = _begin_and_verify(db, user, Browser(), composio)

    assert response.status_code == 503
    (after,) = _grants(db)
    assert (after.id, after.access_token, after.provider_user_id) == kept
    # Only the account this failed connect activated is deleted.
    assert composio.paths("DELETE") == [f"/connected_accounts/{composio.created[-1]}"]
    assert composio.created[-1] != kept[1]


def test_a_successful_reconnect_replaces_the_old_connection(quickbooks):
    db, user, composio = quickbooks
    assert _connect_actor(db, user, composio).status_code == 200
    (before,) = _grants(db)
    old_account = composio.created[-1]

    assert _begin_and_verify(db, user, Browser(), composio).status_code == 200

    (after,) = _grants(db)
    # One grant, still the same owner's and still the app's, now bound to the
    # account the second connect activated. Its row id is not part of the
    # contract: a replaced-and-inserted row may or may not reuse one.
    assert after.resource_owner_key == before.resource_owner_key == OWNER
    assert after.user_id == before.user_id
    assert (after.provider, after.token_type) == ("quickbooks", "composio")
    assert after.access_token == after.provider_user_id == composio.created[-1]
    assert after.access_token != old_account
    assert (
        db.query(UserOAuth)
        .filter(
            UserOAuth.user_id == after.user_id,
            UserOAuth.resource_owner_key == OWNER,
            UserOAuth.provider == "quickbooks",
        )
        .count()
    ) == 1
    # The replaced Composio account is deleted once the new grant commits.
    assert f"/connected_accounts/{old_account}" in composio.paths("DELETE")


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
    assert (grant.provider, grant.provider_user_id) == (
        "quickbooks",
        composio.created[-1],
    )
    assert _flow_cookies(browser) == []


# --- Launch and catalog ---------------------------------------------------------


def test_the_launch_carries_only_the_composio_ids(monkeypatch):
    from xagent.web.tools import config as tools_config

    monkeypatch.setenv("COMPOSIO_API_KEY", "key")

    env = tools_config._composio_grant_env(
        app_id="quickbooks",
        connected_account_id="ca_1",
        composio_user_id="xagent-user",
    )

    assert env == {
        "COMPOSIO_API_KEY": "key",
        "COMPOSIO_CONNECTED_ACCOUNT_ID": "ca_1",
        "COMPOSIO_USER_ID": "xagent-user",
    }


def test_a_grant_needs_no_company_id_to_launch(monkeypatch):
    from xagent.web.tools import config as tools_config

    monkeypatch.setenv("COMPOSIO_API_KEY", "key")

    env = tools_config._composio_grant_env(
        app_id="quickbooks",
        connected_account_id="ca_1",
        composio_user_id="xagent-user",
    )

    assert env["COMPOSIO_CONNECTED_ACCOUNT_ID"] == "ca_1"


def test_other_apps_get_no_company_id(monkeypatch):
    from xagent.web.tools import config as tools_config

    monkeypatch.setenv("COMPOSIO_API_KEY", "key")

    env = tools_config._composio_grant_env(
        app_id="salesforce",
        connected_account_id="ca_1",
        composio_user_id="xagent-user",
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
