"""Zoho Desk connect flow: authorize request and callback
(xorbitsai/xagent-saas#3706). Mocked against the Zoho Accounts and Desk API
references; not yet run against a live account."""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
from urllib.parse import parse_qs, urlparse

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from tests.shared.oauth_browser_fixture import (
    create_access_token,
    generic_oauth_callback,
)
from xagent.core.utils.encryption import encrypt_value
from xagent.web import zoho_desk_oauth
from xagent.web.api import auth as auth_api
from xagent.web.api.auth import generic_oauth_login
from xagent.web.builtin_mcp_registry import get_builtin_public_mcp_app_rows
from xagent.web.models.database import Base
from xagent.web.models.public_mcp import PublicMCPApp
from xagent.web.models.user import User
from xagent.web.models.user_oauth import UserOAuth

PROVIDER = "zoho-desk"


class _Response:
    def __init__(self, payload: Any = None, status_code: int = 200, text: str = ""):
        self._payload = payload
        self.status_code = status_code
        self.text = text

    def json(self) -> Any:
        if self._payload is None:
            raise ValueError("no JSON")
        return self._payload


@pytest.fixture()
def db_session(tmp_path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'test.db'}", connect_args={"check_same_thread": False}
    )
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine, autoflush=False, autocommit=False)()
    user = User(username="alice", password_hash="x", is_admin=False)
    db.add(user)
    row = next(r for r in get_builtin_public_mcp_app_rows() if r["app_id"] == PROVIDER)
    db.add(PublicMCPApp(**{**row, "is_visible_in_connector": True}))
    db.commit()
    db.refresh(user)
    yield db, user
    db.close()
    engine.dispose()


def _provider() -> SimpleNamespace:
    return SimpleNamespace(
        provider_name=PROVIDER,
        client_id=encrypt_value("zoho-client-id"),
        client_secret=encrypt_value("zoho-client-secret"),
        auth_url="https://accounts.zoho.com/oauth/v2/auth",
        token_url="https://accounts.zoho.com/oauth/v2/token",
        redirect_uri="https://app.example.com/api/auth/zoho-desk/callback",
        userinfo_url="",
        user_id_path="",
        email_path="",
        default_scopes=[],
    )


def _callback_request(user: User, **extra: str):
    state = create_access_token(
        data={
            "type": "oauth_state",
            "user_id": user.id,
            "provider": PROVIDER,
            "app_id": PROVIDER,
        },
        expires_delta=timedelta(minutes=10),
    )
    return SimpleNamespace(query_params={"code": "zoho-code", "state": state, **extra})


AU = {"location": "au", "accounts-server": "https://accounts.zoho.com.au"}


def _install(monkeypatch: pytest.MonkeyPatch, token: Any, *gets: Any):
    post = Mock(return_value=token)
    get = Mock(side_effect=list(gets))
    monkeypatch.setattr(auth_api.requests, "post", post)
    monkeypatch.setattr(zoho_desk_oauth.requests, "get", get)
    return post, get


def _token() -> _Response:
    return _Response(
        {
            "access_token": "1000.access",
            "refresh_token": "1000.refresh",
            "api_domain": "https://www.zohoapis.com.au",
            "token_type": "Bearer",
            "expires_in": 3600,
        }
    )


def _connection(db, user) -> UserOAuth | None:
    return (
        db.query(UserOAuth)
        .filter(UserOAuth.user_id == user.id, UserOAuth.provider == PROVIDER)
        .one_or_none()
    )


def test_login_asks_for_an_offline_grant_with_comma_separated_scopes(db_session):
    db, user = db_session
    token = create_access_token(
        data={
            "sub": user.username,
            "user_id": user.id,
            "session_epoch": user.session_epoch,
            "type": "access",
        },
        expires_delta=timedelta(minutes=5),
    )
    response = generic_oauth_login(
        provider=PROVIDER,
        token=token,
        app_id=PROVIDER,
        redirect=None,
        db=db,
        db_provider=_provider(),
    )
    url = urlparse(response.headers["location"])
    query = parse_qs(url.query)
    assert f"{url.scheme}://{url.netloc}{url.path}" == (
        "https://accounts.zoho.com/oauth/v2/auth"
    )
    assert query["access_type"] == ["offline"]
    assert query["prompt"] == ["consent"]
    scopes = query["scope"][0].split(",")
    assert "Desk.tickets.READ" in scopes
    assert "Desk.organization.READ" in scopes
    assert " " not in query["scope"][0]


def test_callback_exchanges_on_the_account_data_center_and_stores_it(
    db_session, monkeypatch
):
    db, user = db_session
    post, get = _install(
        monkeypatch,
        _token(),
        _Response({"data": [{"id": "7001234"}]}),
        _Response({"id": "900001", "emailId": "ann@acme.example"}),
    )

    response = generic_oauth_callback(
        PROVIDER, _callback_request(user, **AU), db, _provider()
    )

    assert response.status_code == 200
    assert post.call_args.args[0] == "https://accounts.zoho.com.au/oauth/v2/token"
    assert post.call_args.kwargs["allow_redirects"] is False
    assert get.call_args_list[0].args[0] == (
        "https://desk.zoho.com.au/api/v1/organizations"
    )
    connection = _connection(db, user)
    assert connection is not None
    assert connection.access_token == "1000.access"
    assert connection.refresh_token == "1000.refresh"
    assert connection.instance_url == "au:7001234"
    assert connection.provider_user_id == "900001"
    assert connection.email == "ann@acme.example"


def test_reconnecting_replaces_the_earlier_connection(db_session, monkeypatch):
    db, user = db_session
    db.add(
        UserOAuth(
            user_id=user.id,
            provider=PROVIDER,
            access_token="old-token",
            refresh_token="old-refresh",
            instance_url="us:1",
        )
    )
    db.commit()
    _install(
        monkeypatch,
        _token(),
        _Response({"data": [{"id": "7001234"}]}),
        _Response({"id": "900001", "emailId": "ann@acme.example"}),
    )

    response = generic_oauth_callback(
        PROVIDER, _callback_request(user, **AU), db, _provider()
    )

    assert response.status_code == 200
    rows = (
        db.query(UserOAuth)
        .filter(UserOAuth.user_id == user.id, UserOAuth.provider == PROVIDER)
        .all()
    )
    assert len(rows) == 1
    assert rows[0].access_token == "1000.access"
    assert rows[0].refresh_token == "1000.refresh"
    assert rows[0].instance_url == "au:7001234"


@pytest.mark.parametrize(
    ("query", "message"),
    [
        ({}, "which data center"),
        (
            {"location": "uk", "accounts-server": "https://accounts.zoho.uk"},
            "not supported",
        ),
        (
            {"location": "au", "accounts-server": "https://evil.example"},
            "does not match",
        ),
    ],
)
def test_callback_with_an_untrusted_data_center_spends_nothing_and_keeps_the_old_grant(
    db_session, monkeypatch, query: dict, message: str
):
    db, user = db_session
    db.add(
        UserOAuth(
            user_id=user.id,
            provider=PROVIDER,
            access_token="old-working-token",
            instance_url="us:1",
        )
    )
    db.commit()
    post, get = _install(monkeypatch, _token())

    response = generic_oauth_callback(
        PROVIDER, _callback_request(user, **query), db, _provider()
    )

    assert response.status_code == 400
    assert message in response.body.decode()
    post.assert_not_called()
    get.assert_not_called()
    connection = _connection(db, user)
    assert connection.access_token == "old-working-token"
    assert connection.instance_url == "us:1"


def test_callback_refuses_a_token_with_no_single_organization(db_session, monkeypatch):
    db, user = db_session
    db.add(
        UserOAuth(
            user_id=user.id,
            provider=PROVIDER,
            access_token="old-working-token",
            instance_url="us:1",
        )
    )
    db.commit()
    _install(
        monkeypatch,
        _token(),
        _Response({"data": [{"id": "1"}, {"id": "2"}]}),
        # The token works in both, so which one was meant cannot be told.
        _Response({"id": "900001"}),
        _Response({"id": "900002"}),
    )

    response = generic_oauth_callback(
        PROVIDER, _callback_request(user, **AU), db, _provider()
    )

    assert response.status_code == 400
    assert "more than one" in response.body.decode()
    # Refused before persistence: the prior working grant is untouched.
    connection = _connection(db, user)
    assert connection.access_token == "old-working-token"
    assert connection.instance_url == "us:1"


def test_callback_reports_a_rejected_code(db_session, monkeypatch):
    """Zoho reports a bad code in the body (invalid_code); nothing is stored
    and no Desk call is made."""
    db, user = db_session
    _, get = _install(monkeypatch, _Response({"error": "invalid_code"}))

    response = generic_oauth_callback(
        PROVIDER, _callback_request(user, **AU), db, _provider()
    )

    assert response.status_code == 400
    get.assert_not_called()
    assert _connection(db, user) is None
