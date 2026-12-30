"""Gmail connections in Agent Builder (#4433).

The builder's two entry points use one dedicated POST that binds google/gmail
and mints a signed launch intent. The ordinary redemption and the regional
handoff read that intent back to start the approved Composio web flow, while
the ordinary google/gmail POST still yields the reported 404. The tests use
a local Composio double and make no external requests.

The two Gmail-only operations live on the mounted MCP router
(``/api/mcp/apps/gmail/...``). The SaaS registry checks the complete set of
routes on the shared auth router.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi import FastAPI
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from starlette.requests import Request

from xagent.web import composio_auth
from xagent.web.api import auth as auth_api
from xagent.web.api.auth import auth_router
from xagent.web.api.mcp import list_mcp_apps, mcp_router
from xagent.web.builtin_mcp_registry import get_builtin_public_mcp_app
from xagent.web.mcp_apps import requires_app_scoped_oauth_grant
from xagent.web.models.database import Base
from xagent.web.models.mcp import MCPServer, UserMCPServer
from xagent.web.models.oauth_provider import OAuthProvider
from xagent.web.models.public_mcp import PublicMCPApp
from xagent.web.models.user import User
from xagent.web.models.user_oauth import UserOAuth
from xagent.web.tools.config import WebToolConfig

from . import test_composio_google_connect as google_connect
from . import test_composio_regional_handoff as regional
from .test_composio_facebook_connect import (
    API_KEY,
    Browser,
    _grants,
    _verify_url,
)

OWNER = "toby:workspace-7:member-alice"

# Pytest discovers fixtures from this module's namespace; re-export the
# Google connect fixtures so this file's tests can use them directly.
composio_env = google_connect.composio_env
db_session = google_connect.db_session
composio = google_connect.composio
google = google_connect.google


def _builder_request(**overrides: Any) -> SimpleNamespace:
    headers = overrides.pop("headers", {})
    return SimpleNamespace(
        query_params=overrides.pop("query_params", {}), headers=headers
    )


def _builder_launch(
    db: Session, user: User, redirect: str | None = None
) -> dict[str, Any]:
    response = auth_api.start_builder_gmail_authorization(
        _builder_request(),
        auth_api.BuilderGmailLaunchRequest(redirect=redirect),
        db,
        user,
    )
    assert response.status_code == 200, response.body
    return json.loads(response.body)


def _ticket(body: dict[str, Any]) -> str:
    return parse_qs(urlsplit(body["authorization_url"]).query)["ticket"][0]


def _redeem(db: Session, body: dict[str, Any]) -> Any:
    return auth_api.redeem_oauth_launch(
        "google", _builder_request(), ticket=_ticket(body), db=db
    )


def _listed_gmail(db: Session, user: User) -> dict[str, Any]:
    apps = list_mcp_apps(location="remote", db=db, current_user=user)
    return next(app for app in apps if app["id"] == "gmail")


def _gmail_association(db: Session) -> UserMCPServer:
    return (
        db.query(UserMCPServer)
        .join(MCPServer, MCPServer.id == UserMCPServer.mcpserver_id)
        .filter(MCPServer.name == "Gmail")
        .one()
    )


def _install_gmail_app_row(db: Session) -> None:
    """Install Gmail's catalog row without a personal association, so the
    builder connect is the first thing to create one."""
    row = get_builtin_public_mcp_app("gmail")
    assert row is not None
    db.add(PublicMCPApp(**row))
    db.commit()


def _dependency_names(route: Any) -> set[str]:
    names: set[str] = set()

    def walk(node: Any) -> None:
        for dependency in node.dependencies:
            if dependency.call is not None:
                names.add(getattr(dependency.call, "__name__", ""))
            walk(dependency)

    walk(route.dependant)  # codespell:ignore dependant
    return names


def test_the_builder_operations_live_on_the_mcp_router_only() -> None:
    """The SaaS registry contract reconciles core's complete auth_router route
    set, so these two operations are registered on the mounted MCP router
    while keeping the same authenticated-user dependency."""
    mcp_routes = {
        (route.path, method): route
        for route in mcp_router.routes
        for method in getattr(route, "methods", set())
    }
    login = mcp_routes[("/api/mcp/apps/gmail/builder-login", "POST")]
    credential = mcp_routes[("/api/mcp/apps/gmail/builder-credential", "DELETE")]

    assert {"get_current_user", "get_db"} <= _dependency_names(login)
    assert {"get_current_user", "get_db"} <= _dependency_names(credential)
    assert not any("builder" in route.path for route in auth_router.routes)


# --- The two ordinary (same-region) entries ------------------------------------


def test_the_builder_entry_mints_the_intent_and_starts_composio(google, monkeypatch):
    db, user, composio = google
    google_connect._switch_on(monkeypatch, "gmail")
    google_connect._install(db, user, "gmail")

    body = _builder_launch(db, user, "https://builder.example.com")
    claims = auth_api.verify_token(_ticket(body))
    assert claims["provider"] == "google"
    assert claims["options"] == {
        "app_id": "gmail",
        "account": None,
        "redirect": "https://builder.example.com",
    }
    assert claims["launch_intent"] == composio_auth.BUILDER_GMAIL_LAUNCH_INTENT

    redeem = _redeem(db, body)

    assert redeem.status_code in (302, 307), redeem.body
    location = redeem.headers["location"]
    assert location.startswith(google_connect.CALLBACK_URL + "?state=")
    state = auth_api.verify_token(parse_qs(urlsplit(location).query)["state"][0])
    assert state[composio_auth.AUTH_BACKEND_CLAIM] == composio_auth.AUTH_BACKEND
    assert state["app_id"] == "gmail"
    assert state.get("resource_owner_key") is None
    assert state["actor_flow_nonce"] == state["browser_nonce_hash"]
    assert composio.calls == []

    browser = Browser()
    browser.receive(redeem)
    begin = browser.get(db, location)
    assert begin.status_code == 302, begin.body
    assert composio.paths("POST") == ["/connected_accounts/link"]
    verify = browser.get(db, _verify_url(composio))
    assert verify.status_code == 200, verify.body

    (grant,) = _grants(db)
    assert (grant.provider, grant.token_type, grant.access_token) == (
        "gmail",
        "composio",
        composio.created[-1],
    )
    assert grant.resource_owner_key is None


def test_the_ordinary_google_gmail_post_keeps_the_reported_404(google, monkeypatch):
    """The same app through the ordinary entry is unchanged, even though the
    builder entry works in the same deployment."""
    db, user, composio = google
    google_connect._switch_on(monkeypatch, "gmail")
    google_connect._install(db, user, "gmail")
    google_connect._add_google_provider(db)

    body = auth_api.start_oauth_authorization(
        "google",
        _builder_request(),
        auth_api.OAuthLaunchRequest(
            app_id="gmail", redirect="https://builder.example.com"
        ),
        db,
        user,
    )
    assert body.status_code == 200, body.body
    body = json.loads(body.body)
    claims = auth_api.verify_token(_ticket(body))
    assert "launch_intent" not in claims

    response = _redeem(db, body)

    assert response.status_code == 404
    assert b"This app is not currently available." in response.body
    assert composio.calls == []


def test_the_builder_entry_rejects_connector_or_identity_input(google):
    db, user, _composio = google

    for query in (
        {"app_id": "google-drive"},
        {"account": "tenant"},
        {"auth_backend": "composio"},
    ):
        with pytest.raises(auth_api.HTTPException) as refused:
            auth_api.start_builder_gmail_authorization(
                _builder_request(query_params=query),
                auth_api.BuilderGmailLaunchRequest(),
                db,
                user,
            )
        assert refused.value.status_code == 400

    with pytest.raises(ValueError):
        auth_api.BuilderGmailLaunchRequest.model_validate(
            {"redirect": "https://builder.example.com", "app_id": "gmail"}
        )


def test_the_signed_intent_selects_nothing_for_another_app_or_value(google):
    db, user, _composio = google
    for provider, app_id, intent in (
        ("google", "google-drive", composio_auth.BUILDER_GMAIL_LAUNCH_INTENT),
        ("google", "gmail", "other_intent"),
        ("meta", "facebook", composio_auth.BUILDER_GMAIL_LAUNCH_INTENT),
    ):
        assert (
            composio_auth.composio_builder_gmail_app(provider, app_id, intent) is None
        )


def test_the_gmail_app_scope_follows_its_backend_and_the_restricted_gate(
    google, monkeypatch
):
    """Only while Composio is Gmail's web flow, with Google's restricted-scope
    gate closed, may a bare Google sign-in grant stop standing in for Gmail.
    A native Gmail web flow keeps selecting the native (bare) grant."""
    _db, _user, _composio = google
    app = {"id": "gmail", "provider": "google"}
    google_connect._switch_on(monkeypatch, "gmail")
    monkeypatch.delenv(google_connect.RESTRICTED_FLAG, raising=False)
    assert requires_app_scoped_oauth_grant(app) is True

    monkeypatch.delenv(composio_auth.GMAIL_AUTH_BACKEND_ENV, raising=False)
    assert requires_app_scoped_oauth_grant(app) is False

    google_connect._switch_on(monkeypatch, "gmail")
    monkeypatch.setenv(google_connect.RESTRICTED_FLAG, "true")
    assert requires_app_scoped_oauth_grant(app) is False


def test_the_listing_reports_the_composio_backend_for_the_connected_grant(
    google, monkeypatch
):
    db, user, composio = google
    google_connect._switch_on(monkeypatch, "gmail")
    google_connect._install(db, user, "gmail")
    body = _builder_launch(db, user, redirect=None)
    redeem = _redeem(db, body)
    browser = Browser()
    browser.receive(redeem)
    assert browser.get(db, redeem.headers["location"]).status_code == 302
    assert browser.get(db, _verify_url(composio)).status_code == 200

    listed = _listed_gmail(db, user)

    assert listed["is_connected"] is True
    assert listed["connected_credential_backend"] == "composio"
    assert listed["connected_account"] == "a@example.com"


# --- Runtime selection ----------------------------------------------------------


@pytest.mark.asyncio
async def test_the_connected_ordinary_grant_launches_the_gmail_runtime(
    google, monkeypatch
):
    db, user, composio = google
    google_connect._switch_on(monkeypatch, "gmail")
    google_connect._install(db, user, "gmail")
    body = _builder_launch(db, user, redirect=None)
    redeem = _redeem(db, body)
    browser = Browser()
    browser.receive(redeem)
    assert browser.get(db, redeem.headers["location"]).status_code == 302
    assert browser.get(db, _verify_url(composio)).status_code == 200
    (grant,) = _grants(db)

    config = WebToolConfig(
        db=db,
        request=None,
        user=user,
        user_id=user.id,
        workspace_config={"base_dir": "/tmp", "task_id": "task-1"},
    )
    configs = await config.get_mcp_server_configs()
    gmail = next(item for item in configs if item["name"] == "Gmail")
    env = gmail["config"]["env"]

    assert "GOOGLE_ACCESS_TOKEN" not in env
    assert env["COMPOSIO_API_KEY"] == API_KEY
    assert env["COMPOSIO_CONNECTED_ACCOUNT_ID"] == grant.access_token
    assert env["COMPOSIO_USER_ID"] == grant.instance_url


# --- Disconnect -----------------------------------------------------------------


def _native_gmail(db: Session, user: User, **overrides: Any) -> UserOAuth:
    values = {
        "user_id": int(user.id),
        "provider": "gmail",
        "resource_owner_key": None,
        "provider_user_id": google_connect.GOOGLE_SUBJECT,
        "access_token": "native-gmail-token",
        "token_type": "Bearer",
        "email": "native@example.com",
    }
    values.update(overrides)
    row = UserOAuth(**values)
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def _actor_gmail(db: Session, user: User) -> UserOAuth:
    values = {
        "user_id": int(user.id),
        "provider": "gmail",
        "resource_owner_key": OWNER,
        "provider_user_id": google_connect.GOOGLE_SUBJECT,
        "access_token": "ca_actor_gmail",
        "token_type": "composio",
        "instance_url": "actor-composio-user",
        "email": "toby@example.com",
    }
    row = UserOAuth(**values)
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def test_disconnect_removes_only_the_builders_composio_gmail_grant(google, monkeypatch):
    db, user, composio = google
    google_connect._switch_on(monkeypatch, "gmail")
    google_connect._install(db, user, "gmail")
    body = _builder_launch(db, user, redirect=None)
    redeem = _redeem(db, body)
    browser = Browser()
    browser.receive(redeem)
    assert browser.get(db, redeem.headers["location"]).status_code == 302
    assert browser.get(db, _verify_url(composio)).status_code == 200
    (builders,) = _grants(db)
    builder_id, builder_account = int(builders.id), str(builders.access_token)
    actor = _actor_gmail(db, user)
    actor_id = int(actor.id)
    association = _gmail_association(db)
    server_id = int(association.mcpserver_id)

    result = auth_api.disconnect_builder_gmail_credential(db=db, user=user)

    assert result == {"provider": "gmail", "disconnected": True}
    assert db.get(UserOAuth, builder_id) is None
    assert db.get(UserOAuth, actor_id) is not None
    # The connector association and definition stay: this is a credential
    # disconnect, not the generic server DELETE.
    assert db.get(UserMCPServer, int(association.id)) is not None
    assert db.get(MCPServer, server_id) is not None
    # The remote account is deleted only once the local delete committed.
    assert composio.paths("DELETE") == [f"/connected_accounts/{builder_account}"]
    assert _listed_gmail(db, user)["is_connected"] is False


def test_disconnect_leaves_a_native_credential_and_refuses_without_composio(
    google,
):
    db, user, composio = google
    native = _native_gmail(db, user)

    with pytest.raises(auth_api.HTTPException) as refused:
        auth_api.disconnect_builder_gmail_credential(db=db, user=user)

    assert refused.value.status_code == 404
    assert db.get(UserOAuth, int(native.id)) is not None
    assert composio.calls == []


def test_disconnect_leaves_a_native_google_sibling_grant(google, monkeypatch):
    """A bare native Google grant is not this credential, and the Gmail entry
    reads its connected state from the real Gmail grant: with only the bare
    Google sibling left it must not report the app as connected, just as the
    runtime must not run Gmail tools on that Google token."""
    db, user, composio = google
    google_connect._switch_on(monkeypatch, "gmail")
    google_connect._install(db, user, "gmail")
    body = _builder_launch(db, user, redirect=None)
    redeem = _redeem(db, body)
    browser = Browser()
    browser.receive(redeem)
    assert browser.get(db, redeem.headers["location"]).status_code == 302
    assert browser.get(db, _verify_url(composio)).status_code == 200
    (builders,) = _grants(db)
    builder_id, builder_account = int(builders.id), str(builders.access_token)
    sibling = _native_gmail(
        db,
        user,
        provider="google",
        access_token="native-google-token",
        email="google@example.com",
    )

    auth_api.disconnect_builder_gmail_credential(db=db, user=user)

    assert db.get(UserOAuth, builder_id) is None
    assert db.get(UserOAuth, int(sibling.id)) is not None
    assert composio.paths("DELETE") == [f"/connected_accounts/{builder_account}"]
    assert _listed_gmail(db, user)["is_connected"] is False


def test_a_toby_non_owner_association_survives_the_builder_disconnect(
    google, monkeypatch
):
    from xagent.web.mcp_apps import ensure_builtin_oauth_server_visibility_for_user

    db, user, composio = google
    google_connect._switch_on(monkeypatch, "gmail")
    _install_gmail_app_row(db)
    # Toby connected first: its internal account created a visible, non-owner
    # association that may not delete.
    ensure_builtin_oauth_server_visibility_for_user(
        db, user_id=int(user.id), app_id="gmail"
    )
    db.commit()
    association = _gmail_association(db)
    assert association.is_owner is False and association.can_delete is False

    body = _builder_launch(db, user, redirect=None)
    redeem = _redeem(db, body)
    browser = Browser()
    browser.receive(redeem)
    assert browser.get(db, redeem.headers["location"]).status_code == 302
    assert browser.get(db, _verify_url(composio)).status_code == 200
    (builders,) = _grants(db)
    builder_id = int(builders.id)
    actor = _actor_gmail(db, user)

    auth_api.disconnect_builder_gmail_credential(db=db, user=user)

    assert db.get(UserOAuth, builder_id) is None
    assert db.get(UserOAuth, int(actor.id)) is not None
    db.refresh(association)
    assert (association.is_owner, association.can_delete, association.is_active) == (
        False,
        False,
        True,
    )


def test_a_builder_first_association_survives_the_disconnect(google, monkeypatch):
    db, user, composio = google
    google_connect._switch_on(monkeypatch, "gmail")
    _install_gmail_app_row(db)
    body = _builder_launch(db, user, redirect=None)
    redeem = _redeem(db, body)
    browser = Browser()
    browser.receive(redeem)
    assert browser.get(db, redeem.headers["location"]).status_code == 302
    assert browser.get(db, _verify_url(composio)).status_code == 200
    (builders,) = _grants(db)
    association = _gmail_association(db)
    server_id = int(association.mcpserver_id)

    auth_api.disconnect_builder_gmail_credential(db=db, user=user)

    assert db.get(UserMCPServer, int(association.id)) is not None
    assert db.get(MCPServer, server_id) is not None
    assert (
        db.query(MCPServer).filter(MCPServer.id == server_id).one().auth["app_id"]
        == "gmail"
    )
    assert _listed_gmail(db, user)["is_connected"] is False


def test_a_reconnect_after_disconnect_stores_a_fresh_ordinary_grant(
    google, monkeypatch
):
    db, user, composio = google
    google_connect._switch_on(monkeypatch, "gmail")
    first = _builder_launch(db, user, redirect=None)
    redeem = _redeem(db, first)
    browser = Browser()
    browser.receive(redeem)
    assert browser.get(db, redeem.headers["location"]).status_code == 302
    assert browser.get(db, _verify_url(composio)).status_code == 200
    (old,) = _grants(db)
    old_account = str(old.access_token)
    auth_api.disconnect_builder_gmail_credential(db=db, user=user)

    second = _builder_launch(db, user, redirect=None)
    redeem = _redeem(db, second)
    browser = Browser()
    browser.receive(redeem)
    assert browser.get(db, redeem.headers["location"]).status_code == 302
    assert browser.get(db, _verify_url(composio)).status_code == 200
    (fresh,) = _grants(db)

    assert fresh.provider == "gmail" and fresh.token_type == "composio"
    assert fresh.resource_owner_key is None
    assert fresh.access_token != old_account
    assert composio.paths("DELETE") == [f"/connected_accounts/{old_account}"]


# --- Regional handoff -----------------------------------------------------------


@pytest.fixture
def builder_regional(tmp_path, monkeypatch):
    fake = google_connect.GoogleComposio()
    monkeypatch.setattr(composio_auth.requests, "request", fake.request)

    def no_provider_call(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a Composio flow must never call Google directly")

    monkeypatch.setattr(auth_api.requests, "post", no_provider_call)
    monkeypatch.setattr(auth_api.requests, "get", no_provider_call)
    monkeypatch.setenv("XAGENT_APP_BASE_URL", regional.OLD)
    monkeypatch.setenv("XAGENT_DUAL_ENTRY_OAUTH_ENABLED", "true")
    monkeypatch.setenv(
        "XAGENT_PUBLIC_ENTRIES_JSON",
        json.dumps(
            [
                {
                    "origin": origin,
                    "region_cookie_domain": None,
                    "google_oidc_redirect_uri": origin
                    + "/api/auth/oidc/google/callback",
                }
                for origin in [regional.OLD, regional.NEW]
            ]
        ),
    )
    monkeypatch.setenv("XAGENT_COMPOSIO_CALLBACK_URL", regional.CALLBACK_URL)
    monkeypatch.setenv(composio_auth.COMPOSIO_API_KEY_ENV, API_KEY)
    monkeypatch.setenv(composio_auth.COMPOSIO_USER_ID_SECRET_ENV, "secret")
    monkeypatch.setenv(composio_auth.GMAIL_AUTH_BACKEND_ENV, "composio")
    monkeypatch.setenv(
        composio_auth.COMPOSIO_GMAIL_AUTH_CONFIG_ID_ENV,
        google_connect.AUTH_CONFIGS["gmail"],
    )
    monkeypatch.delenv(google_connect.RESTRICTED_FLAG, raising=False)
    engine = create_engine(
        f"sqlite:///{tmp_path / 'builder-regional.db'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    db = Session(engine)
    user = User(
        username="builder-regional", password_hash="unused", session_epoch="epoch"
    )
    db.add(user)
    db.commit()
    app = FastAPI()
    app.state.oauth_handoff_adapter = regional.Adapter()
    try:
        yield db, user, fake, app
    finally:
        db.close()
        engine.dispose()


def _public_entry_request(app: FastAPI, origin: str = regional.NEW) -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/",
            "query_string": b"",
            "headers": [
                (b"host", urlsplit(origin).netloc.encode()),
                (b"x-xagent-oauth-launch-version", b"2"),
            ],
            "app": app,
        }
    )


def _regional_body(db: Session, user: User, app: FastAPI) -> dict[str, Any]:
    response = auth_api.start_builder_gmail_authorization(
        _public_entry_request(app),
        auth_api.BuilderGmailLaunchRequest(redirect=regional.NEW),
        db,
        user,
    )
    assert response.status_code == 200, response.body
    return json.loads(response.body)


def test_a_regional_builder_launch_carries_the_signed_intent(
    builder_regional,
):
    db, user, fake, app = builder_regional
    body = _regional_body(db, user, app)
    ticket = _ticket(body)
    claims = auth_api.verify_token(ticket)

    assert body["authorization_url"].startswith(f"{regional.OLD}/api/oauth/launch/au?")
    assert claims["resource"]["launch_intent"] == (
        composio_auth.BUILDER_GMAIL_LAUNCH_INTENT
    )
    assert claims["resource"]["provider"] == "google"
    assert claims["resource"]["options"]["app_id"] == "gmail"

    ticket, confirm, cookie = regional._confirm(app, db, body, regional.OLD)
    response = regional._redeem(db, app, ticket, confirm, cookie)

    assert response.status_code == 303, response.body
    location = response.headers["location"]
    assert location.startswith(f"{regional.CALLBACK_URL}?state=")
    state = auth_api.verify_token(parse_qs(urlsplit(location).query)["state"][0])
    assert state[composio_auth.AUTH_BACKEND_CLAIM] == composio_auth.AUTH_BACKEND
    assert state["app_id"] == "gmail"
    assert fake.calls == []

    browser = Browser()
    browser.receive(response)
    assert browser.get(db, location).status_code == 302
    assert browser.get(db, _verify_url(fake)).status_code == 200
    (grant,) = _grants(db)
    assert (grant.provider, grant.token_type, grant.resource_owner_key) == (
        "gmail",
        "composio",
        None,
    )


def test_a_regional_ordinary_gmail_launch_still_returns_404(builder_regional):
    """The reported baseline negative control: the same region, app and
    Composio backend, but a ticket without the signed intent."""
    db, user, fake, app = builder_regional
    native = google_connect._google_provider()
    db.add(
        OAuthProvider(
            provider_name="google",
            name="Google",
            client_id=native.client_id,
            client_secret=native.client_secret,
            auth_url=native.auth_url,
            token_url=native.token_url,
            redirect_uri=native.redirect_uri,
            userinfo_url=native.userinfo_url,
            user_id_path=native.user_id_path,
            email_path=native.email_path,
            default_scopes=native.default_scopes,
        )
    )
    db.commit()

    response = auth_api.start_oauth_authorization(
        "google",
        _public_entry_request(app),
        auth_api.OAuthLaunchRequest(app_id="gmail", redirect=regional.NEW),
        db,
        user,
    )
    assert response.status_code == 200, response.body
    body = json.loads(response.body)
    ticket = _ticket(body)
    claims = auth_api.verify_token(ticket)
    assert "launch_intent" not in claims
    assert "launch_intent" not in claims["resource"]

    ticket, confirm, cookie = regional._confirm(app, db, body, regional.OLD)
    result = regional._redeem(db, app, ticket, confirm, cookie)

    assert result.status_code == 404, result.body
    assert b"This app is not currently available." in result.body
    assert fake.calls == []
