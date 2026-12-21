"""Gmail and Google Drive connect through Composio-hosted auth (#3649).

Composio's Google app already holds Google's restricted-scope approval, so a
Gmail or Drive connect started through it gets full access while our own
review gate (``XAGENT_GOOGLE_RESTRICTED_SCOPES_ENABLED``) stays closed. Native
Google connects keep obeying that gate. Composio is faked here; no request
leaves the process.
"""

from __future__ import annotations

import threading
from datetime import timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import pytest
from sqlalchemy import event
from sqlalchemy.orm import Session, sessionmaker

from xagent.core.utils.encryption import encrypt_value
from xagent.web import composio_auth, mcp_apps
from xagent.web.api import auth as auth_api
from xagent.web.builtin_mcp_registry import (
    GOOGLE_RESTRICTED_SCOPES,
    get_builtin_public_mcp_app,
)
from xagent.web.mcp_apps import ensure_builtin_oauth_server_definition
from xagent.web.models.actor_oauth_flow import ActorOAuthFlowState
from xagent.web.models.database import (
    _initialize_database_schema,
    get_engine,
    init_db,
)
from xagent.web.models.mcp import MCPServer, UserMCPServer
from xagent.web.models.oauth_provider import OAuthProvider
from xagent.web.models.public_mcp import PublicMCPApp
from xagent.web.models.user import User
from xagent.web.models.user_oauth import UserOAuth
from xagent.web.services.google_oauth_grants import (
    resolve_google_shared_oauth_account,
    write_google_shared_oauth_callback,
)
from xagent.web.services.user_oauth import delete_scoped_user_oauth_accounts

from . import composio_web_start as web_start
from . import test_composio_facebook_connect as facebook_connect
from .test_composio_facebook_connect import (
    CALLBACK_URL,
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

RESTRICTED_FLAG = "XAGENT_GOOGLE_RESTRICTED_SCOPES_ENABLED"
USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"
GOOGLE_SUBJECT = "110248495921238986420"
AUTH_CONFIGS = {"gmail": "ac_gmail_test", "google-drive": "ac_drive_test"}
TOOLKITS = {"gmail": "gmail", "google-drive": "googledrive"}
SWITCHES = {
    "gmail": ("XAGENT_GMAIL_AUTH_BACKEND", "COMPOSIO_GMAIL_AUTH_CONFIG_ID"),
    "google-drive": (
        "XAGENT_GOOGLE_DRIVE_AUTH_BACKEND",
        "COMPOSIO_GOOGLE_DRIVE_AUTH_CONFIG_ID",
    ),
}
GOOGLE_APPS = tuple(AUTH_CONFIGS)
# What Composio's Google auth configs are granted when the member allows
# everything: Gmail's full access among the identity scopes.
GRANTED_SCOPE = (
    "openid https://www.googleapis.com/auth/userinfo.email https://mail.google.com/"
)


class GoogleComposio(FakeComposio):
    """Composio answering for Gmail and Drive accounts too."""

    def __init__(self) -> None:
        super().__init__()
        self.google_identity: Any = {"sub": GOOGLE_SUBJECT, "email": "a@example.com"}
        # Google's own status, as the proxy relays it.
        self.google_status = 200
        # What an account lookup reports in ``state.val`` (seen live): the
        # scopes Google granted and the account's address. ``display_names``
        # overrides the address per connected account id.
        self.granted_scope = GRANTED_SCOPE
        self.display_name: str | None = "a@example.com"
        self.display_names: dict[str, str | None] = {}

    def request(self, *, method, url, headers, json, timeout):  # noqa: A002
        path = url[len(composio_auth.COMPOSIO_API_BASE_URL) :]
        if (
            method == "POST"
            and path == "/tools/execute/proxy"
            and json["endpoint"] == USERINFO_URL
        ):
            self.calls.append((method, path, json))
            return _Response(
                200, {"data": self.google_identity, "status": self.google_status}
            )
        response = super().request(
            method=method, url=url, headers=headers, json=json, timeout=timeout
        )
        if method == "GET" and path.startswith("/connected_accounts/"):
            account_id = path.rsplit("/", 1)[1]
            config = self.auth_configs.get(account_id)
            for app_id, google_config in AUTH_CONFIGS.items():
                if config == google_config:
                    response._payload["toolkit"] = {"slug": TOOLKITS[app_id]}
                    response._payload["state"] = {
                        "authScheme": "OAUTH2",
                        "val": {
                            "scope": self.granted_scope,
                            "displayName": self.display_names.get(
                                account_id, self.display_name
                            ),
                        },
                    }
        return response


@pytest.fixture
def composio(monkeypatch) -> GoogleComposio:
    fake = GoogleComposio()
    monkeypatch.setattr(composio_auth.requests, "request", fake.request)

    def no_provider_call(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a Composio flow must never call Google directly")

    monkeypatch.setattr(auth_api.requests, "post", no_provider_call)
    monkeypatch.setattr(auth_api.requests, "get", no_provider_call)
    return fake


def _switch_on(monkeypatch, app_id: str) -> None:
    backend_env, auth_config_env = SWITCHES[app_id]
    monkeypatch.setenv(backend_env, "composio")
    monkeypatch.setenv(auth_config_env, AUTH_CONFIGS[app_id])


@pytest.fixture
def google(db_session, composio_env, composio, monkeypatch):
    """Both switches and the review gate off; nothing installed yet."""
    for backend_env, auth_config_env in SWITCHES.values():
        monkeypatch.delenv(backend_env, raising=False)
        monkeypatch.delenv(auth_config_env, raising=False)
    monkeypatch.delenv(RESTRICTED_FLAG, raising=False)
    db, user = db_session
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
    db.commit()
    return db, user, composio


def _install(db: Session, user: User, *app_ids: str) -> None:
    """Install the apps' catalog rows as the current environment seeds them,
    and link them to ``user``. Drive is visible, as in production: while the
    gate is closed the startup sync leaves its visibility alone, and the Picker
    migration turned it on."""
    for app_id in app_ids:
        row = get_builtin_public_mcp_app(app_id)
        assert row is not None
        if app_id == "google-drive":
            row = {**row, "is_visible_in_connector": True}
        db.add(PublicMCPApp(**row))
    db.commit()
    for app_id in app_ids:
        server = ensure_builtin_oauth_server_definition(db, app_id=app_id)
        db.add(
            UserMCPServer(
                user_id=int(user.id),
                mcpserver_id=int(server.id),
                is_owner=True,
                is_active=True,
            )
        )
    db.commit()


def _google_provider() -> SimpleNamespace:
    return SimpleNamespace(
        provider_name="google",
        client_id=encrypt_value("google-client-id"),
        client_secret=encrypt_value("google-client-secret"),
        auth_url="https://accounts.google.com/o/oauth2/auth",
        token_url="https://oauth2.googleapis.com/token",
        redirect_uri="https://app.example.com/api/auth/google/callback",
        userinfo_url="https://www.googleapis.com/oauth2/v2/userinfo",
        user_id_path="id",
        email_path="email",
        default_scopes=["openid", "email", "profile"],
    )


def _start_google(
    db: Session,
    user: User,
    browser: Browser,
    app_id: str,
    provider: SimpleNamespace | None = None,
) -> Any:
    response = auth_api.start_builtin_oauth_for_resource_owner(
        provider="google",
        app_id=app_id,
        user=user,
        resource_owner_key=OWNER,
        redirect="https://toby.example.com/settings",
        db=db,
        db_provider=provider or _google_provider(),
    )
    db.commit()
    browser.receive(response)
    return response


def _connect(
    db: Session,
    user: User,
    composio: GoogleComposio,
    app_id: str,
    provider: SimpleNamespace | None = None,
) -> Any:
    browser = Browser()
    start = _start_google(db, user, browser, app_id, provider)
    assert start.status_code in (302, 307), start.body
    begin = browser.get(db, start.headers["location"])
    assert begin.status_code == 302, begin.body
    return browser.get(db, _verify_url(composio))


def _native_start(
    db: Session,
    user: User,
    app_id: str,
    provider: SimpleNamespace | None = None,
) -> Any:
    """The ordinary (non-actor) web start, which never goes through Composio."""
    return auth_api.generic_oauth_login(
        "google",
        token=auth_api.create_access_token(
            data={
                "sub": user.username,
                "user_id": user.id,
                "session_epoch": user.session_epoch,
            }
        ),
        app_id=app_id,
        db=db,
        db_provider=provider or _google_provider(),
    )


# --- Registration ---------------------------------------------------------------


@pytest.mark.parametrize("app_id", GOOGLE_APPS)
def test_each_google_app_follows_only_its_own_switch(google, monkeypatch, app_id):
    other = next(other for other in GOOGLE_APPS if other != app_id)
    assert composio_auth.composio_app("google", app_id) is None

    _switch_on(monkeypatch, app_id)

    app = composio_auth.composio_app("google", app_id)
    assert app is not None and app.app_id == app_id
    assert app.toolkit_slug == TOOLKITS[app_id]
    assert composio_auth.composio_app("google", other) is None
    # Other Google apps (Calendar, Docs...) have no Composio switch.
    assert composio_auth.composio_app("google", "google-calendar") is None
    assert composio_auth.composio_app("meta", app_id) is None


@pytest.mark.parametrize("app_id", GOOGLE_APPS)
def test_a_google_app_connects_and_stores_its_google_subject(
    google, monkeypatch, app_id
):
    db, user, composio = google
    # The review gate is open here; closing it is covered below.
    monkeypatch.setenv(RESTRICTED_FLAG, "true")
    _switch_on(monkeypatch, app_id)
    _install(db, user, app_id)

    response = _connect(db, user, composio, app_id)

    assert response.status_code == 200, response.body
    (link,) = [body for _, path, body in composio.calls if path.endswith("/link")]
    assert link["auth_config_id"] == AUTH_CONFIGS[app_id]
    (identity,) = [
        body for _, path, body in composio.calls if path == "/tools/execute/proxy"
    ]
    assert identity["endpoint"] == USERINFO_URL
    assert identity["parameters"] == []
    (grant,) = _grants(db)
    assert (grant.provider, grant.provider_user_id) == (app_id, GOOGLE_SUBJECT)
    assert grant.token_type == "composio"
    assert grant.resource_owner_key == OWNER
    assert db.query(ActorOAuthFlowState).count() == 0


_GOOGLE_ERROR = {"error": {"code": 401, "status": "UNAUTHENTICATED"}}


@pytest.mark.parametrize(
    ("identity", "google_status"),
    [
        ({"sub": "not-a-google-subject"}, 200),
        ({"sub": 110248495921238986420}, 200),
        ({}, 200),
        # What Google answers when the auth config does not request openid.
        (_GOOGLE_ERROR, 401),
        ({**_GOOGLE_ERROR, "sub": GOOGLE_SUBJECT}, 403),
    ],
    ids=["text", "number", "missing", "upstream-401", "upstream-403"],
)
def test_a_google_identity_must_be_a_google_subject(
    google, monkeypatch, identity, google_status
):
    db, user, composio = google
    monkeypatch.setenv(RESTRICTED_FLAG, "true")
    _switch_on(monkeypatch, "gmail")
    _install(db, user, "gmail")
    composio.google_identity = identity
    composio.google_status = google_status

    response = _connect(db, user, composio, "gmail")

    assert response.status_code == 503
    assert _grants(db) == []
    # The refused account is not left behind at Composio.
    assert composio.paths("DELETE") == [f"/connected_accounts/{composio.created[0]}"]


def test_a_google_flow_uses_the_shared_callback_not_googles(google, monkeypatch):
    db, user, composio = google
    monkeypatch.setenv(RESTRICTED_FLAG, "true")
    _switch_on(monkeypatch, "google-drive")
    _install(db, user, "google-drive")
    browser = Browser()

    start = _start_google(db, user, browser, "google-drive")

    assert start.headers["location"].startswith(
        "https://app.example.com/api/auth/meta/callback?state="
    )
    assert composio.calls == []
    assert _flow_cookies(browser) == []


def test_a_google_composio_start_needs_no_provider_row(google, monkeypatch):
    db, user, composio = google
    app_id = "google-drive"
    _switch_on(monkeypatch, app_id)
    _install(db, user, app_id)
    monkeypatch.delenv("GOOGLE_CLIENT_ID", raising=False)
    monkeypatch.delenv("GOOGLE_CLIENT_SECRET", raising=False)
    assert (
        db.query(OAuthProvider).filter(OAuthProvider.provider_name == "google").first()
        is None
    )
    browser = Browser()

    start = auth_api.start_builtin_oauth_for_resource_owner(
        provider="google",
        app_id=app_id,
        user=user,
        resource_owner_key=OWNER,
        redirect="https://app.example.com/settings",
        db=db,
        db_provider=None,
    )
    db.commit()
    browser.receive(start)

    assert start.status_code in (302, 307)
    assert start.headers["location"].startswith(f"{CALLBACK_URL}?state=")
    begin = browser.get(db, start.headers["location"])
    assert begin.status_code == 302, begin.body
    response = browser.get(db, _verify_url(composio))

    assert response.status_code == 200, response.body
    (grant,) = _grants(db)
    assert (grant.provider, grant.token_type) == (app_id, "composio")


# --- The review gate binds native starts only -------------------------------------


@pytest.mark.parametrize("app_id", GOOGLE_APPS)
def test_a_composio_google_app_connects_while_the_gate_is_closed(
    google, monkeypatch, app_id
):
    db, user, composio = google
    _switch_on(monkeypatch, app_id)
    _install(db, user, app_id)

    response = _connect(db, user, composio, app_id)

    assert response.status_code == 200, response.body
    (grant,) = _grants(db)
    assert (grant.provider, grant.token_type) == (app_id, "composio")


def _restricted_defaults_provider() -> SimpleNamespace:
    """A Google provider whose administrator-edited default scopes carry
    every restricted scope (``OAuthProvider.default_scopes``)."""
    provider = _google_provider()
    provider.default_scopes = [
        *provider.default_scopes,
        *sorted(GOOGLE_RESTRICTED_SCOPES),
    ]
    return provider


@pytest.mark.parametrize("app_id", GOOGLE_APPS)
def test_restricted_provider_defaults_leave_a_composio_start_alone(
    google, monkeypatch, app_id
):
    """Native provider defaults are never sent in a Composio flow, so they do
    not meet the review gate there."""
    db, user, composio = google
    _switch_on(monkeypatch, app_id)
    _install(db, user, app_id)

    response = _connect(db, user, composio, app_id, _restricted_defaults_provider())

    assert response.status_code == 200, response.body
    (grant,) = _grants(db)
    assert (grant.provider, grant.token_type) == (app_id, "composio")


def test_restricted_provider_defaults_still_refuse_a_native_start(google, monkeypatch):
    db, user, composio = google
    _switch_on(monkeypatch, "google-drive")
    _install(db, user, "google-drive")

    response = _native_start(
        db, user, "google-drive", provider=_restricted_defaults_provider()
    )

    assert response.status_code == 403
    assert "location" not in response.headers
    assert composio.calls == []


def test_restricted_provider_defaults_still_refuse_a_native_actor_start(
    google, monkeypatch
):
    """Toby's own start is native while the app's switch is off, and keeps
    meeting the restricted-scope check."""
    db, user, composio = google
    _install(db, user, "google-drive")

    response = _start_google(
        db, user, Browser(), "google-drive", provider=_restricted_defaults_provider()
    )

    assert response.status_code == 403
    assert "location" not in response.headers
    assert composio.calls == []


def test_gmail_stays_refused_while_only_drive_goes_through_composio(
    google, monkeypatch
):
    db, user, composio = google
    _switch_on(monkeypatch, "google-drive")

    response = _start_google(db, user, Browser(), "gmail")

    assert response.status_code == 404
    assert "location" not in response.headers
    assert composio.calls == []


def test_a_native_gmail_start_is_refused_while_the_composio_switch_is_on(
    google, monkeypatch
):
    db, user, composio = google
    _switch_on(monkeypatch, "gmail")
    _install(db, user, "gmail")

    response = _native_start(db, user, "gmail")

    assert response.status_code == 404
    assert "location" not in response.headers


def test_a_native_gmail_callback_is_refused_while_the_composio_switch_is_on(
    google, monkeypatch
):
    """A native Gmail state that reaches Google's callback, however it was
    minted, still meets the gate there."""
    from tests.shared.oauth_browser_fixture import (
        create_access_token,
        generic_oauth_callback,
    )

    db, user, _ = google
    _switch_on(monkeypatch, "gmail")
    _install(db, user, "gmail")
    state = create_access_token(
        data={
            "type": "oauth_state",
            "user_id": user.id,
            "provider": "google",
            "app_id": "gmail",
        },
        expires_delta=timedelta(minutes=10),
    )
    request = SimpleNamespace(query_params={"code": "code", "state": state})

    response = generic_oauth_callback("google", request, db, _google_provider())

    assert response.status_code == 404
    assert _grants(db) == []


def _add_google_provider(db: Session) -> None:
    provider = _google_provider()
    db.add(
        OAuthProvider(
            provider_name="google",
            name="Google",
            client_id=provider.client_id,
            client_secret=provider.client_secret,
            auth_url=provider.auth_url,
            token_url=provider.token_url,
            redirect_uri=provider.redirect_uri,
            userinfo_url=provider.userinfo_url,
            user_id_path=provider.user_id_path,
            email_path=provider.email_path,
            default_scopes=provider.default_scopes,
        )
    )
    db.commit()


@pytest.mark.parametrize("entry", web_start.WEB_ENTRIES)
def test_each_web_drive_entry_stays_native_while_the_composio_switch_is_on(
    google, monkeypatch, entry
):
    """The switch moves the actor connect only: every web entry keeps the native
    drive.file connect."""
    db, user, composio = google
    _switch_on(monkeypatch, "google-drive")
    _install(db, user, "google-drive")
    _add_google_provider(db)
    browser = Browser()

    response, callback_origin = web_start.web_begin(
        db, user, "google", "google-drive", entry
    )

    assert response.status_code in (302, 307), response.body
    location = urlsplit(response.headers["location"])
    assert location.netloc == "accounts.google.com"
    scopes = parse_qs(location.query)["scope"][0].split()
    assert "https://www.googleapis.com/auth/drive.file" in scopes
    assert "https://www.googleapis.com/auth/drive" not in scopes
    assert callback_origin in (None, "https://app.example.com")
    state = auth_api.verify_token(parse_qs(location.query)["state"][0])
    assert composio_auth.AUTH_BACKEND_CLAIM not in state
    assert "actor_flow_nonce" not in state
    assert db.query(ActorOAuthFlowState).count() == 0
    assert composio.calls == []
    name = auth_api._ordinary_oauth_cookie_name(state["browser_nonce_hash"])
    browser.receive(response)
    assert browser.cookies[name][1] == "/"


def test_a_web_drive_connect_stays_native_while_the_composio_switch_is_on(
    google, monkeypatch
):
    """Drive on the web is a working drive.file connect with the Picker; the
    switch moves only Toby's connect to Composio."""
    db, user, composio = google
    _switch_on(monkeypatch, "google-drive")
    _install(db, user, "google-drive")

    response = _native_start(db, user, "google-drive")

    assert response.status_code in (302, 307)
    location = urlsplit(response.headers["location"])
    assert location.netloc == "accounts.google.com"
    scopes = parse_qs(location.query)["scope"][0].split()
    assert "https://www.googleapis.com/auth/drive.file" in scopes
    assert "https://www.googleapis.com/auth/drive" not in scopes
    assert composio.calls == []


def test_a_web_drive_connect_stays_native_while_the_composio_switch_is_off(
    google, monkeypatch
):
    db, user, composio = google
    _install(db, user, "google-drive")
    _add_google_provider(db)
    browser = Browser()

    response = auth_api.oauth_login(
        "google",
        token=web_start.access_token(user),
        app_id="google-drive",
        db=db,
    )

    assert response.status_code in (302, 307)
    location = urlsplit(response.headers["location"])
    assert location.netloc == "accounts.google.com"
    scopes = parse_qs(location.query)["scope"][0].split()
    assert "https://www.googleapis.com/auth/drive.file" in scopes
    assert "https://www.googleapis.com/auth/drive" not in scopes
    state = auth_api.verify_token(parse_qs(location.query)["state"][0])
    assert composio_auth.AUTH_BACKEND_CLAIM not in state
    assert "actor_flow_nonce" not in state
    assert db.query(ActorOAuthFlowState).count() == 0
    assert composio.calls == []
    name = auth_api._ordinary_oauth_cookie_name(state["browser_nonce_hash"])
    browser.receive(response)
    assert browser.cookies[name][1] == "/"


# --- The catalog -------------------------------------------------------------------


def _catalog(app_id: str) -> dict[str, Any]:
    row = get_builtin_public_mcp_app(app_id)
    assert row is not None
    return row


def test_the_drive_switch_changes_only_drives_description(monkeypatch):
    for backend_env, _ in SWITCHES.values():
        monkeypatch.delenv(backend_env, raising=False)
    monkeypatch.delenv(RESTRICTED_FLAG, raising=False)
    native_gmail, native_drive = _catalog("gmail"), _catalog("google-drive")
    assert native_gmail["is_visible_in_connector"] is False
    assert "file picker" in native_drive["description"]

    _switch_on(monkeypatch, "gmail")
    _switch_on(monkeypatch, "google-drive")

    gmail, drive = _catalog("gmail"), _catalog("google-drive")
    assert gmail["is_visible_in_connector"] is True
    # Web Drive stays a native drive.file connect with the Picker, so the
    # switch leaves the row alone except for a description true of both.
    assert {k: v for k, v in drive.items() if k != "description"} == {
        k: v for k, v in native_drive.items() if k != "description"
    }
    assert drive["description"] != native_drive["description"]
    # True of a full-Drive Composio grant, a Picker-limited web one and an
    # existing native drive.file grant alike.
    assert "picker" not in drive["description"].lower()
    assert "allowed to use" in drive["description"]
    # Scopes are the native ones: a Composio start never sends them.
    assert gmail["oauth_scopes"] == native_gmail["oauth_scopes"] == []


def test_a_stale_gmail_row_is_shown_only_while_gmail_goes_through_composio(
    google, monkeypatch
):
    db, _user, _ = google
    db.add(PublicMCPApp(**{**_catalog("gmail"), "is_visible_in_connector": True}))
    db.commit()

    assert mcp_apps.get_app_by_id(db, "gmail")["is_visible_in_connector"] is False
    _switch_on(monkeypatch, "gmail")
    assert mcp_apps.get_app_by_id(db, "gmail")["is_visible_in_connector"] is True


def test_a_gmail_row_an_administrator_hid_stays_hidden(google, monkeypatch):
    """The switch lifts the gate's override; it does not override the row."""
    db, _user, _ = google
    db.add(PublicMCPApp(**{**_catalog("gmail"), "is_visible_in_connector": False}))
    db.commit()
    _switch_on(monkeypatch, "gmail")

    assert mcp_apps.get_app_by_id(db, "gmail")["is_visible_in_connector"] is False


@pytest.mark.parametrize("drive_visible", [True, False])
def test_startup_converges_the_google_rows_with_the_switches(
    tmp_path, monkeypatch, drive_visible
):
    for backend_env, _ in SWITCHES.values():
        monkeypatch.delenv(backend_env, raising=False)
    monkeypatch.delenv(RESTRICTED_FLAG, raising=False)
    init_db(db_url=f"sqlite:///{tmp_path / 'startup.db'}")
    engine = get_engine()
    with Session(engine) as db:
        db.query(PublicMCPApp).filter_by(
            app_id="google-drive"
        ).one().is_visible_in_connector = drive_visible
        db.commit()

    def rows() -> tuple[PublicMCPApp, PublicMCPApp]:
        with Session(engine) as db:
            return (
                db.query(PublicMCPApp).filter_by(app_id="gmail").one(),
                db.query(PublicMCPApp).filter_by(app_id="google-drive").one(),
            )

    gmail, drive = rows()
    assert gmail.is_visible_in_connector is False
    picker_description, drive_scopes = drive.description, drive.oauth_scopes

    _switch_on(monkeypatch, "gmail")
    _switch_on(monkeypatch, "google-drive")
    assert _initialize_database_schema(engine) == []
    gmail, drive = rows()
    assert gmail.is_visible_in_connector is True
    assert drive.description == _catalog("google-drive")["description"]
    assert drive.description != picker_description
    # Drive's visibility and scopes are the web's, and the switch leaves them.
    assert drive.is_visible_in_connector is drive_visible
    assert drive.oauth_scopes == drive_scopes

    for backend_env, _ in SWITCHES.values():
        monkeypatch.delenv(backend_env)
    assert _initialize_database_schema(engine) == []
    gmail, drive = rows()
    assert gmail.is_visible_in_connector is False
    assert drive.description == picker_description
    assert drive.is_visible_in_connector is drive_visible
    assert drive.oauth_scopes == drive_scopes


@pytest.mark.parametrize(
    "edited",
    [
        "Our own words",
        # Built on the earlier default, but no longer exactly it.
        "Access the Google Drive files Xagent is allowed to use, including reading "
        "documents and managing those files. Ask IT before connecting.",
    ],
)
def test_startup_keeps_an_administrators_drive_description(
    tmp_path, monkeypatch, edited
):
    for backend_env, _ in SWITCHES.values():
        monkeypatch.delenv(backend_env, raising=False)
    monkeypatch.delenv(RESTRICTED_FLAG, raising=False)
    init_db(db_url=f"sqlite:///{tmp_path / 'startup.db'}")
    engine = get_engine()
    with Session(engine) as db:
        drive = db.query(PublicMCPApp).filter_by(app_id="google-drive").one()
        drive.description = edited
        db.commit()

    _switch_on(monkeypatch, "google-drive")
    assert _initialize_database_schema(engine) == []

    with Session(engine) as db:
        drive = db.query(PublicMCPApp).filter_by(app_id="google-drive").one()
        assert drive.description == edited


@pytest.mark.parametrize("through_composio", [False, True])
@pytest.mark.parametrize(
    "earlier_description",
    [
        "Access Google Drive files selected through Google's file picker or "
        "created by Xagent, including reading documents and managing those files.",
        "Access the Google Drive files Xagent is allowed to use, including reading "
        "documents and managing those files.",
    ],
)
def test_startup_replaces_the_earlier_drive_descriptions(
    tmp_path, monkeypatch, earlier_description, through_composio
):
    """Catalog rows are seeded once, so a reworded default reaches an existing
    deployment only through the startup sync."""
    for backend_env, _ in SWITCHES.values():
        monkeypatch.delenv(backend_env, raising=False)
    monkeypatch.delenv(RESTRICTED_FLAG, raising=False)
    init_db(db_url=f"sqlite:///{tmp_path / 'startup.db'}")
    engine = get_engine()
    with Session(engine) as db:
        drive = db.query(PublicMCPApp).filter_by(app_id="google-drive").one()
        drive.description = earlier_description
        db.commit()

    if through_composio:
        _switch_on(monkeypatch, "google-drive")
    assert _initialize_database_schema(engine) == []

    with Session(engine) as db:
        description = mcp_apps.get_app_by_id(db, "google-drive")["description"]
    assert description == _catalog("google-drive")["description"]
    assert "xagent" not in description.lower()

    # The new text is a default too, so the next startup has nothing to write.
    updates = []

    def record_updates(_conn, _cursor, statement, _params, _context, _many):
        if statement.upper().startswith("UPDATE PUBLIC_MCP_APPS"):
            updates.append(statement)

    event.listen(engine, "before_cursor_execute", record_updates)
    try:
        assert _initialize_database_schema(engine) == []
    finally:
        event.remove(engine, "before_cursor_execute", record_updates)
    assert updates == []


# --- Native shared Google grants ---------------------------------------------------

SHARED_FLAG = "XAGENT_GOOGLE_SHARED_OAUTH_GRANTS_ENABLED"


def _native_shared_grant(db: Session, user: User, *app_ids: str) -> UserOAuth:
    """A native shared Google grant of the same Google account, owned by the
    same actor and associated with ``app_ids``."""
    shared = None
    for app_id in app_ids:
        legacy = UserOAuth(
            user_id=int(user.id),
            provider=app_id,
            resource_owner_key=OWNER,
            provider_user_id=GOOGLE_SUBJECT,
            access_token=f"native-{app_id}",
        )
        db.add(legacy)
        db.flush()
        shared, _, _ = write_google_shared_oauth_callback(
            db,
            user_id=int(user.id),
            resource_owner_key=OWNER,
            oauth_client_id="google-client-id",
            app_id=app_id,
            google_subject=GOOGLE_SUBJECT,
            access_token="native-access",
            refresh_token="native-refresh",
            granted_scopes="openid email profile",
            requested_scopes=["openid"],
            email="a@example.com",
            token_type="Bearer",
            expires_at=None,
            legacy_oauth_account=legacy,
        )
    db.commit()
    assert shared is not None
    return shared


def _shared_for(db: Session, user: User, app_id: str) -> UserOAuth | None:
    db.expire_all()
    return resolve_google_shared_oauth_account(
        db,
        user_id=int(user.id),
        resource_owner_key=OWNER,
        oauth_client_id="google-client-id",
        app_id=app_id,
    )


def test_a_native_shared_grant_never_stands_in_for_the_composio_grant(
    google, monkeypatch
):
    db, user, composio = google
    monkeypatch.setenv(SHARED_FLAG, "true")
    _switch_on(monkeypatch, "google-drive")
    _install(db, user, "google-drive")
    shared = _native_shared_grant(db, user, "google-drive")
    shared_id = int(shared.id)
    assert _shared_for(db, user, "google-drive") is not None

    response = _connect(db, user, composio, "google-drive")

    assert response.status_code == 200, response.body
    # The runtime prefers an associated shared grant over the app's own row.
    # The association named the native Drive row the Composio grant replaced,
    # so it no longer resolves and the native drive.file token cannot stand
    # in for the Composio grant.
    assert _shared_for(db, user, "google-drive") is None
    (grant,) = [row for row in _grants(db) if row.provider == "google-drive"]
    assert grant.token_type == "composio"
    # Connecting through Composio deletes no native credential.
    assert db.get(UserOAuth, shared_id).access_token == "native-access"


def test_a_composio_grant_leaves_the_shared_grant_other_apps_use(google, monkeypatch):
    db, user, composio = google
    monkeypatch.setenv(SHARED_FLAG, "true")
    _switch_on(monkeypatch, "google-drive")
    _install(db, user, "google-drive")
    shared = _native_shared_grant(db, user, "google-drive", "google-docs")
    shared_id = int(shared.id)

    response = _connect(db, user, composio, "google-drive")

    assert response.status_code == 200, response.body
    assert _shared_for(db, user, "google-drive") is None
    docs = _shared_for(db, user, "google-docs")
    assert docs is not None and int(docs.id) == shared_id
    assert db.get(UserOAuth, shared_id).access_token == "native-access"


def test_disconnecting_the_composio_grant_leaves_the_native_shared_grant(
    google, monkeypatch
):
    db, user, composio = google
    monkeypatch.setenv(SHARED_FLAG, "true")
    _switch_on(monkeypatch, "google-drive")
    _install(db, user, "google-drive")
    shared = _native_shared_grant(db, user, "google-drive", "google-docs")
    shared_id = int(shared.id)
    _connect(db, user, composio, "google-drive")

    delete_scoped_user_oauth_accounts(
        db,
        user_id=int(user.id),
        resource_owner_key=OWNER,
        providers=["google-drive"],
    )
    db.commit()

    assert [row.provider for row in _grants(db) if row.token_type == "composio"] == []
    docs = _shared_for(db, user, "google-docs")
    assert docs is not None and int(docs.id) == shared_id


@pytest.mark.parametrize("app_id", GOOGLE_APPS)
def test_a_composio_start_never_enters_shared_grant_mode(google, monkeypatch, app_id):
    db, user, composio = google
    monkeypatch.setenv(SHARED_FLAG, "true")
    # Composio needs no Google client of ours; shared-grant mode keys on it.
    monkeypatch.delenv("GOOGLE_CLIENT_ID", raising=False)
    _switch_on(monkeypatch, app_id)
    _install(db, user, app_id)
    provider = _google_provider()
    provider.client_id = None
    browser = Browser()

    start = _start_google(db, user, browser, app_id, provider)

    assert start.status_code in (302, 307), start.body
    state = auth_api.verify_token(
        parse_qs(urlsplit(start.headers["location"]).query)["state"][0]
    )
    assert "google_shared_mode" not in state
    assert browser.get(db, start.headers["location"]).status_code == 302
    assert browser.get(db, _verify_url(composio)).status_code == 200


def test_a_native_shared_connect_leaves_the_composio_gmail_grant(google, monkeypatch):
    db, user, composio = google
    monkeypatch.setenv(SHARED_FLAG, "true")
    _switch_on(monkeypatch, "gmail")
    _install(db, user, "gmail")
    assert _connect(db, user, composio, "gmail").status_code == 200
    (before,) = _grants(db)
    account_id = before.access_token

    # A native shared Google connect of the same Google account for another
    # app, by the same actor.
    _native_shared_grant(db, user, "google-docs")

    (gmail,) = [row for row in _grants(db) if row.provider == "gmail"]
    assert (gmail.token_type, gmail.access_token) == ("composio", account_id)
    assert gmail.refresh_token is None
    assert _shared_for(db, user, "gmail") is None


@pytest.mark.parametrize("shared_mode", [True, False], ids=["shared", "legacy"])
def test_a_native_reconnect_replaces_the_composio_grant_and_deletes_its_account(
    google, monkeypatch, shared_mode
):
    """Switching Drive back to native and reconnecting the same Google account
    replaces the Composio grant like any other reconnect, so its Composio
    account is deleted rather than orphaned."""
    db, user, composio = google
    if shared_mode:
        monkeypatch.setenv(SHARED_FLAG, "true")
    _switch_on(monkeypatch, "google-drive")
    _install(db, user, "google-drive")
    assert _connect(db, user, composio, "google-drive").status_code == 200
    (before,) = _grants(db)
    account_id = before.access_token
    backend_env, auth_config_env = SWITCHES["google-drive"]
    monkeypatch.delenv(backend_env)
    monkeypatch.delenv(auth_config_env)

    browser = Browser()
    start = _start_google(db, user, browser, "google-drive")
    assert start.status_code in (302, 307), start.body
    location = urlsplit(start.headers["location"])
    assert location.netloc == "accounts.google.com"
    state = parse_qs(location.query)["state"][0]
    assert ("google_shared_mode" in auth_api.verify_token(state)) is shared_mode
    monkeypatch.setattr(
        auth_api.requests,
        "post",
        Mock(
            return_value=_Response(
                200,
                {
                    "access_token": "native-access",
                    "refresh_token": "native-refresh",
                    "token_type": "Bearer",
                    "scope": "openid email profile "
                    "https://www.googleapis.com/auth/drive.file",
                },
            )
        ),
    )
    monkeypatch.setattr(
        auth_api.requests,
        "get",
        Mock(
            return_value=_Response(
                200,
                {"id": GOOGLE_SUBJECT, "sub": GOOGLE_SUBJECT, "email": "a@example.com"},
            )
        ),
    )
    response = auth_api.generic_oauth_callback(
        "google",
        SimpleNamespace(
            query_params={"code": "code", "state": state},
            cookies=browser.for_path("/api/auth/google/callback"),
        ),
        db,
        _google_provider(),
    )

    assert response.status_code == 200, response.body
    drive = [row for row in _grants(db) if row.provider == "google-drive"]
    assert [row.token_type for row in drive] == ["Bearer"]
    assert [row.access_token for row in drive] == ["native-access"]
    assert composio.paths("DELETE") == [f"/connected_accounts/{account_id}"]


@pytest.mark.parametrize("gate_open", [False, True], ids=["gate-closed", "gate-open"])
def test_a_bare_google_login_links_gmail_only_while_the_gate_is_open(
    google, monkeypatch, gate_open
):
    """A bare Google login requests only the provider's default scopes, never
    Gmail's. The Gmail switch shows Gmail while the gate is closed, but the
    batch must still skip it there, as it did while Gmail was hidden;
    otherwise Gmail reads as connected on an openid/email/profile grant."""
    from tests.shared.oauth_browser_fixture import (
        create_access_token,
        generic_oauth_callback,
    )

    db, user, _ = google
    if gate_open:
        monkeypatch.setenv(RESTRICTED_FLAG, "true")
    _switch_on(monkeypatch, "gmail")
    for app_id in GOOGLE_APPS:
        row = get_builtin_public_mcp_app(app_id)
        assert row is not None
        db.add(PublicMCPApp(**{**row, "is_visible_in_connector": True}))
    db.commit()
    state = create_access_token(
        data={"type": "oauth_state", "user_id": user.id, "provider": "google"},
        expires_delta=timedelta(minutes=10),
    )
    monkeypatch.setattr(
        auth_api.requests,
        "post",
        Mock(
            return_value=_Response(
                200,
                {
                    "access_token": "bare-access",
                    "token_type": "Bearer",
                    "scope": "openid email profile",
                },
            )
        ),
    )
    monkeypatch.setattr(
        auth_api.requests,
        "get",
        Mock(return_value=_Response(200, {"id": GOOGLE_SUBJECT})),
    )
    request = SimpleNamespace(query_params={"code": "code", "state": state})

    response = generic_oauth_callback("google", request, db, _google_provider())

    assert response.status_code == 200, response.body
    linked = {
        server.name
        for server in db.query(MCPServer)
        .join(UserMCPServer, UserMCPServer.mcpserver_id == MCPServer.id)
        .filter(UserMCPServer.user_id == int(user.id))
    } & {"Gmail", "Google Drive"}
    expected = {"Google Drive", "Gmail"} if gate_open else {"Google Drive"}
    assert linked == expected


@pytest.mark.parametrize("auth_backend", ["", "native", "Composio", "nango"])
def test_an_unknown_auth_backend_is_a_programming_error(
    google, monkeypatch, auth_backend
):
    """Only ``None`` (a native start) and Composio's backend are known. Any
    other value is refused before anything is written, instead of being read
    as "not native" and skipping the native-only Google gates."""
    db, user, _ = google
    _switch_on(monkeypatch, "gmail")
    _install(db, user, "gmail")
    flows_before = db.query(ActorOAuthFlowState).count()

    with pytest.raises(ValueError, match="auth_backend"):
        auth_api._generic_oauth_login(
            "google",
            token=None,
            app_id="gmail",
            redirect=None,
            db=db,
            db_provider=_google_provider(),
            trusted_user_id=int(user.id),
            resource_owner_key=OWNER,
            actor_flow_nonce="nonce-digest",
            account=None,
            auth_backend=auth_backend,
        )

    assert db.query(ActorOAuthFlowState).count() == flows_before
    assert _grants(db) == []


# --- Granted scope, address, and several Gmail accounts per actor --------------------

SECOND_SUBJECT = "220248495921238986420"


def _gmail_on(google, monkeypatch) -> tuple[Session, User, GoogleComposio]:
    db, user, composio = google
    _switch_on(monkeypatch, "gmail")
    _install(db, user, "gmail")
    return db, user, composio


def _connect_gmail_as(
    db: Session,
    user: User,
    composio: GoogleComposio,
    subject: str,
    address: str | None,
) -> Any:
    """Connect Gmail with the Google account ``subject`` whose address is ``address``."""
    composio.google_identity = {"sub": subject}
    composio.display_name = address
    return _connect(db, user, composio, "gmail")


def _gmail_rows(db: Session) -> list[UserOAuth]:
    return [row for row in _grants(db) if row.provider == "gmail"]


@pytest.mark.parametrize(
    "granted",
    ["openid https://www.googleapis.com/auth/userinfo.email", "", None],
    ids=["gmail-unticked", "empty", "missing"],
)
def test_a_gmail_account_without_full_gmail_access_is_refused(
    google, monkeypatch, granted
):
    """Google lets the member untick the Gmail permission; the account is
    ACTIVE anyway (seen live) but every Gmail call 403s, so it is refused and
    the activated account is deleted."""
    db, user, composio = _gmail_on(google, monkeypatch)
    composio.granted_scope = granted

    response = _connect(db, user, composio, "gmail")

    assert response.status_code == 400
    page = response.body.decode()
    assert "Gmail wasn't connected" in page
    assert "allows access to Gmail is ticked" in page
    assert _grants(db) == []
    assert composio.paths("DELETE") == [f"/connected_accounts/{composio.created[0]}"]
    # Refused before the identity read: the account is unusable anyway.
    assert "/tools/execute/proxy" not in composio.paths("POST")


def test_drive_has_no_required_scope(google, monkeypatch):
    db, user, composio = google
    _switch_on(monkeypatch, "google-drive")
    _install(db, user, "google-drive")
    composio.granted_scope = "openid"

    assert _connect(db, user, composio, "google-drive").status_code == 200


@pytest.mark.parametrize("app_id", GOOGLE_APPS)
def test_the_accounts_address_is_stored(google, monkeypatch, app_id):
    db, user, composio = google
    _switch_on(monkeypatch, app_id)
    _install(db, user, app_id)
    composio.display_name = "ada@example.com"

    assert _connect(db, user, composio, app_id).status_code == 200

    (grant,) = _grants(db)
    assert grant.email == "ada@example.com"


@pytest.mark.parametrize("display_name", ["Ada Lovelace", None, "a@b"])
def test_a_display_name_that_is_not_an_address_stores_none(
    google, monkeypatch, display_name
):
    db, user, composio = _gmail_on(google, monkeypatch)
    composio.display_name = display_name

    assert _connect(db, user, composio, "gmail").status_code == 200

    (grant,) = _grants(db)
    assert grant.email is None


def test_a_second_gmail_account_is_added_beside_the_default_first(google, monkeypatch):
    db, user, composio = _gmail_on(google, monkeypatch)
    assert (
        _connect_gmail_as(db, user, composio, GOOGLE_SUBJECT, "a@example.com")
    ).status_code == 200
    assert (
        _connect_gmail_as(db, user, composio, SECOND_SUBJECT, "b@example.com")
    ).status_code == 200

    first, second = _gmail_rows(db)
    assert (first.provider_user_id, first.email, first.is_default) == (
        GOOGLE_SUBJECT,
        "a@example.com",
        True,
    )
    assert (second.provider_user_id, second.email, second.is_default) == (
        SECOND_SUBJECT,
        "b@example.com",
        False,
    )
    assert [first.access_token, second.access_token] == composio.created
    # Nothing was replaced, so nothing is deleted at Composio.
    assert composio.paths("DELETE") == []


def test_adding_an_account_fills_the_address_an_older_account_lacks(
    google, monkeypatch
):
    """A grant stored before addresses were read has none; adding another
    account reads it from its connected account."""
    db, user, composio = _gmail_on(google, monkeypatch)
    _connect_gmail_as(db, user, composio, GOOGLE_SUBJECT, None)
    (old,) = _gmail_rows(db)
    assert old.email is None
    composio.display_names[str(old.access_token)] = "a@example.com"

    _connect_gmail_as(db, user, composio, SECOND_SUBJECT, "b@example.com")

    assert [row.email for row in _gmail_rows(db)] == [
        "a@example.com",
        "b@example.com",
    ]


def test_an_unreadable_older_account_leaves_its_address_empty(google, monkeypatch):
    db, user, composio = _gmail_on(google, monkeypatch)
    _connect_gmail_as(db, user, composio, GOOGLE_SUBJECT, None)
    (old,) = _gmail_rows(db)
    composio.account_lookup[str(old.access_token)] = (500, {"error": {}})

    response = _connect_gmail_as(db, user, composio, SECOND_SUBJECT, "b@example.com")

    assert response.status_code == 200
    assert [row.email for row in _gmail_rows(db)] == [None, "b@example.com"]


def test_two_overlapping_first_gmail_connects_both_succeed(google, monkeypatch):
    """Two first Gmail callbacks for one actor, both in ``_store_grant`` at
    once and each pausing before its insert flushes: on SQLite, where the
    FOR UPDATE locks are ignored, both used to read no account, both chose
    themselves as the default, and one failed with a 500. Each insert waits
    until the other callback has reached the operation they compete on."""
    db, user, composio = _gmail_on(google, monkeypatch)
    identities: dict[str, str] = {}
    identity_lock = threading.Lock()
    original_request = composio.request

    def request(*, method, url, headers, json, timeout):  # noqa: A002
        # The two callbacks share this fake; each sees its own Google account.
        with identity_lock:
            account = (json or {}).get("connected_account_id")
            if account in identities:
                composio.google_identity = {"sub": identities[account]}
            return original_request(
                method=method, url=url, headers=headers, json=json, timeout=timeout
            )

    monkeypatch.setattr(composio_auth.requests, "request", request)
    browsers = []
    for subject, address in (
        (GOOGLE_SUBJECT, "a@example.com"),
        (SECOND_SUBJECT, "b@example.com"),
    ):
        browser = Browser()
        start = _start_google(db, user, browser, "gmail")
        assert start.status_code in (302, 307), start.body
        assert browser.get(db, start.headers["location"]).status_code == 302
        account = composio.created[-1]
        identities[account] = subject
        composio.display_names[account] = address
        browsers.append((browser, _verify_url(composio, account)))

    both_in = threading.Barrier(2, timeout=10)
    original_store = composio_auth._store_grant
    which = threading.local()
    # Set once a callback has reached the database operation the other one
    # competes with: its write-lock attempt, or (without one) its read of the
    # owner's accounts.
    reached = [threading.Event(), threading.Event()]

    def store_together(*args: Any, **kwargs: Any) -> Any:
        both_in.wait()
        which.index = threading_index[threading.get_ident()]
        try:
            return original_store(*args, **kwargs)
        finally:
            which.index = None

    def mark_lock_attempt(_conn, _cursor, statement, *_args: Any) -> None:
        index = getattr(which, "index", None)
        if index is not None and statement.strip().upper() == "BEGIN IMMEDIATE":
            reached[index].set()

    def mark_owner_read(_conn, _cursor, statement, *_args: Any) -> None:
        index = getattr(which, "index", None)
        normalized = statement.lstrip().upper()
        if (
            index is not None
            and normalized.startswith("SELECT")
            and ("FROM USER_OAUTH" in normalized)
        ):
            reached[index].set()

    engine = db.get_bind()
    event.listen(engine, "before_cursor_execute", mark_lock_attempt)
    event.listen(engine, "after_cursor_execute", mark_owner_read)
    monkeypatch.setattr(composio_auth, "_store_grant", store_together)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    statuses: list[int] = []
    errors: list[BaseException] = []
    threading_index: dict[int, int] = {}

    def hold_insert_until_the_other_competes(
        session: Session, _context: Any, _instances: Any
    ) -> None:
        # This callback's insert (and so its commit) waits until the other has
        # reached the operation it competes on; a write lock makes that the
        # other's blocked BEGIN IMMEDIATE.
        index = getattr(which, "index", None)
        if index is not None and any(isinstance(r, UserOAuth) for r in session.new):
            assert reached[1 - index].wait(timeout=10)

    def callback(index: int, browser: Browser, url: str) -> None:
        threading_index[threading.get_ident()] = index
        with factory() as session:
            event.listen(session, "before_flush", hold_insert_until_the_other_competes)
            try:
                statuses.append(browser.get(session, url).status_code)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

    threads = [
        threading.Thread(target=callback, args=(index, *pair))
        for index, pair in enumerate(browsers)
    ]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
    finally:
        event.remove(engine, "before_cursor_execute", mark_lock_attempt)
        event.remove(engine, "after_cursor_execute", mark_owner_read)

    assert errors == []
    assert statuses == [200, 200]
    rows = _gmail_rows(db)
    assert sorted(row.provider_user_id for row in rows) == sorted(
        [GOOGLE_SUBJECT, SECOND_SUBJECT]
    )
    assert [row.is_default for row in rows].count(True) == 1
    # Both accounts were bound, so neither was deleted at Composio.
    assert composio.paths("DELETE") == []


def test_reconnecting_the_same_gmail_account_refreshes_it_in_place(google, monkeypatch):
    """Composio activates a new connected account per sign-in and keeps the
    old one ACTIVE (seen live): the row keeps its id, creation time, label and
    default mark, takes the new account, and the old one is deleted."""
    from xagent.web.services.user_oauth import set_actor_account_label

    db, user, composio = _gmail_on(google, monkeypatch)
    _connect_gmail_as(db, user, composio, GOOGLE_SUBJECT, "a@example.com")
    _connect_gmail_as(db, user, composio, SECOND_SUBJECT, "b@example.com")
    first, _second = _gmail_rows(db)
    set_actor_account_label(
        db,
        user_id=int(user.id),
        resource_owner_key=OWNER,
        account_id=int(first.id),
        label="Work",
    )
    db.commit()
    kept = (first.id, first.created_at, first.label, first.is_default)
    old_account = first.access_token

    # The address Composio now reports replaces the stored one.
    response = _connect_gmail_as(db, user, composio, GOOGLE_SUBJECT, "ada@example.com")

    assert response.status_code == 200, response.body
    refreshed, second = _gmail_rows(db)
    assert (
        refreshed.id,
        refreshed.created_at,
        refreshed.label,
        refreshed.is_default,
    ) == kept
    assert refreshed.access_token == composio.created[-1] != old_account
    assert refreshed.email == "ada@example.com"
    assert second.provider_user_id == SECOND_SUBJECT
    assert composio.paths("DELETE") == [f"/connected_accounts/{old_account}"]


def test_a_refresh_keeps_the_stored_address_when_none_is_reported(google, monkeypatch):
    db, user, composio = _gmail_on(google, monkeypatch)
    _connect_gmail_as(db, user, composio, GOOGLE_SUBJECT, "a@example.com")

    _connect_gmail_as(db, user, composio, GOOGLE_SUBJECT, None)

    (row,) = _gmail_rows(db)
    assert row.email == "a@example.com"


def _store_gmail_accounts(db: Session, user: User, count: int) -> None:
    for index in range(count):
        db.add(
            UserOAuth(
                user_id=int(user.id),
                provider="gmail",
                resource_owner_key=OWNER,
                provider_user_id=f"9{index:020d}",
                access_token=f"ca_stored_{index}",
                token_type="composio",
                instance_url="xagent-actor",
                email=f"stored{index}@example.com",
                is_default=index == 0,
            )
        )
    db.commit()


def test_a_gmail_account_past_the_limit_is_refused(google, monkeypatch):
    db, user, composio = _gmail_on(google, monkeypatch)
    _store_gmail_accounts(db, user, composio_auth.MULTI_ACCOUNT_LIMIT)

    response = _connect_gmail_as(db, user, composio, GOOGLE_SUBJECT, "a@example.com")

    assert response.status_code == 400
    page = response.body.decode()
    assert f"already have {composio_auth.MULTI_ACCOUNT_LIMIT} Gmail accounts" in page
    rows = _gmail_rows(db)
    assert len(rows) == composio_auth.MULTI_ACCOUNT_LIMIT
    assert GOOGLE_SUBJECT not in {row.provider_user_id for row in rows}
    # The account the refused connect activated is deleted, no stored one.
    assert composio.paths("DELETE") == [f"/connected_accounts/{composio.created[0]}"]
    # At the limit no older account's address is looked up either.
    assert [
        path
        for path in composio.paths("GET")
        if path.startswith("/connected_accounts/ca_stored")
    ] == []


def test_an_account_already_connected_refreshes_at_the_limit(google, monkeypatch):
    db, user, composio = _gmail_on(google, monkeypatch)
    _store_gmail_accounts(db, user, composio_auth.MULTI_ACCOUNT_LIMIT)
    stored_subject = f"9{0:020d}"

    response = _connect_gmail_as(db, user, composio, stored_subject, "x@example.com")

    assert response.status_code == 200, response.body
    rows = _gmail_rows(db)
    assert len(rows) == composio_auth.MULTI_ACCOUNT_LIMIT
    assert rows[0].access_token == composio.created[0]
    assert composio.paths("DELETE") == ["/connected_accounts/ca_stored_0"]


def test_another_actors_gmail_accounts_do_not_count(google, monkeypatch):
    db, user, composio = _gmail_on(google, monkeypatch)
    _store_gmail_accounts(db, user, composio_auth.MULTI_ACCOUNT_LIMIT)
    for row in _gmail_rows(db):
        row.resource_owner_key = facebook_connect.OTHER_OWNER
    db.commit()

    response = _connect_gmail_as(db, user, composio, GOOGLE_SUBJECT, "a@example.com")

    assert response.status_code == 200, response.body
    (mine,) = [row for row in _gmail_rows(db) if row.resource_owner_key == OWNER]
    assert mine.is_default is True


def test_a_composio_gmail_connect_replaces_a_native_actor_grant(google, monkeypatch):
    db, user, composio = _gmail_on(google, monkeypatch)
    db.add(
        UserOAuth(
            user_id=int(user.id),
            provider="gmail",
            resource_owner_key=OWNER,
            provider_user_id=GOOGLE_SUBJECT,
            access_token="native-gmail-token",
            token_type="Bearer",
        )
    )
    db.commit()

    response = _connect_gmail_as(db, user, composio, GOOGLE_SUBJECT, "a@example.com")

    assert response.status_code == 200, response.body
    (row,) = _gmail_rows(db)
    assert (row.token_type, row.access_token, row.is_default) == (
        "composio",
        composio.created[0],
        True,
    )


def test_reconnecting_drive_still_replaces_its_grant(google, monkeypatch):
    """Drive is not a multi-account app: another Google account replaces the
    actor's grant and deletes the replaced account, as before."""
    db, user, composio = google
    _switch_on(monkeypatch, "google-drive")
    _install(db, user, "google-drive")
    composio.google_identity = {"sub": GOOGLE_SUBJECT}
    assert _connect(db, user, composio, "google-drive").status_code == 200
    composio.google_identity = {"sub": SECOND_SUBJECT}

    assert _connect(db, user, composio, "google-drive").status_code == 200

    (row,) = _grants(db)
    assert (row.provider_user_id, row.access_token) == (
        SECOND_SUBJECT,
        composio.created[1],
    )
    assert row.is_default is False
    assert composio.paths("DELETE") == [f"/connected_accounts/{composio.created[0]}"]
