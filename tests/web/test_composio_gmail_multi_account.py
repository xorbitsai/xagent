"""A Toby member connects several Gmail accounts through Composio.

With ``XAGENT_TOBY_GMAIL_MULTI_ACCOUNT_ENABLED`` on, an actor's Gmail connect
adds an account instead of replacing the one already there; reconnecting the
same Google account still replaces only that account. The first account is the
default. With the switch off, a connect replaces every Gmail account as before.
Composio is faked; no request leaves the process.
"""

from __future__ import annotations

import pytest

from xagent.web.models.user_oauth import UserOAuth
from xagent.web.services.user_oauth import (
    get_default_user_oauth_account_id,
    set_default_user_oauth_account,
)

from . import test_composio_facebook_connect as facebook_connect
from . import test_composio_google_connect as google_connect
from .test_composio_facebook_connect import OWNER, _grants
from .test_composio_google_connect import _connect, _install, _switch_on

composio_env = facebook_connect.composio_env
db_session = facebook_connect.db_session
composio = google_connect.composio
google = google_connect.google

MULTI_FLAG = "XAGENT_TOBY_GMAIL_MULTI_ACCOUNT_ENABLED"
MAX_ACCOUNTS = "XAGENT_TOBY_GMAIL_MAX_ACCOUNTS"
PERSONAL = "110248495921238986420"
SUPPORT = "220248495921238986421"
THIRD = "330248495921238986422"


@pytest.fixture
def gmail(google, monkeypatch):
    db, user, fake = google
    monkeypatch.delenv(MULTI_FLAG, raising=False)
    monkeypatch.delenv(MAX_ACCOUNTS, raising=False)
    _switch_on(monkeypatch, "gmail")
    _install(db, user, "gmail")
    return db, user, fake


def _connect_as(gmail, subject: str, email: object = None):
    db, user, fake = gmail
    identity: dict[str, object] = {"sub": subject}
    if email is not None:
        identity["email"] = email
    fake.google_identity = identity
    response = _connect(db, user, fake, "gmail")
    db.expire_all()
    return response


def _subjects(db) -> list[str]:
    return [str(row.provider_user_id) for row in _grants(db)]


def _default_subject(db, user) -> str | None:
    default_id = get_default_user_oauth_account_id(
        db, user_id=int(user.id), resource_owner_key=OWNER, provider="gmail"
    )
    if default_id is None:
        return None
    return str(db.get(UserOAuth, default_id).provider_user_id)


def test_with_the_switch_off_a_second_account_replaces_the_first(gmail):
    db, _user, fake = gmail
    assert _connect_as(gmail, PERSONAL).status_code == 200
    first = fake.created[-1]

    assert _connect_as(gmail, SUPPORT).status_code == 200

    assert _subjects(db) == [SUPPORT]
    assert fake.paths("DELETE") == [f"/connected_accounts/{first}"]


def test_a_second_account_is_added_and_the_first_stays_default(gmail, monkeypatch):
    db, user, fake = gmail
    monkeypatch.setenv(MULTI_FLAG, "true")

    assert _connect_as(gmail, PERSONAL).status_code == 200
    assert _connect_as(gmail, SUPPORT).status_code == 200

    assert sorted(_subjects(db)) == sorted([PERSONAL, SUPPORT])
    assert _default_subject(db, user) == PERSONAL
    assert fake.paths("DELETE") == []


def test_reconnecting_one_account_replaces_only_that_account(gmail, monkeypatch):
    db, _user, fake = gmail
    monkeypatch.setenv(MULTI_FLAG, "true")
    _connect_as(gmail, PERSONAL)
    _connect_as(gmail, SUPPORT)
    old_support = fake.created[-1]

    assert _connect_as(gmail, SUPPORT).status_code == 200

    assert sorted(_subjects(db)) == sorted([PERSONAL, SUPPORT])
    assert fake.paths("DELETE") == [f"/connected_accounts/{old_support}"]


def test_reconnecting_the_default_account_keeps_it_default(gmail, monkeypatch):
    db, user, _fake = gmail
    monkeypatch.setenv(MULTI_FLAG, "true")
    _connect_as(gmail, PERSONAL)
    _connect_as(gmail, SUPPORT)
    support = next(row for row in _grants(db) if row.provider_user_id == SUPPORT)
    set_default_user_oauth_account(
        db,
        user_id=int(user.id),
        resource_owner_key=OWNER,
        provider="gmail",
        account_id=int(support.id),
    )
    db.commit()

    _connect_as(gmail, SUPPORT)

    assert _default_subject(db, user) == SUPPORT


def test_a_connect_past_the_limit_is_refused(gmail, monkeypatch):
    db, _user, fake = gmail
    monkeypatch.setenv(MULTI_FLAG, "true")
    monkeypatch.setenv(MAX_ACCOUNTS, "2")
    _connect_as(gmail, PERSONAL)
    _connect_as(gmail, SUPPORT)

    response = _connect_as(gmail, THIRD)

    assert response.status_code == 409
    assert "maximum" in response.body.decode()
    assert sorted(_subjects(db)) == sorted([PERSONAL, SUPPORT])
    assert fake.paths("DELETE") == [f"/connected_accounts/{fake.created[-1]}"]


def test_reconnecting_an_account_at_the_limit_is_allowed(gmail, monkeypatch):
    db, _user, _fake = gmail
    monkeypatch.setenv(MULTI_FLAG, "true")
    monkeypatch.setenv(MAX_ACCOUNTS, "2")
    _connect_as(gmail, PERSONAL)
    _connect_as(gmail, SUPPORT)

    assert _connect_as(gmail, SUPPORT).status_code == 200
    assert sorted(_subjects(db)) == sorted([PERSONAL, SUPPORT])


@pytest.mark.parametrize(
    ("email", "stored"),
    [
        ("support@example.com", "support@example.com"),
        (None, None),
        ("not-an-email", None),
        (12345, None),
    ],
    ids=["email", "missing", "malformed", "number"],
)
def test_the_accounts_email_is_kept_when_google_gives_one(
    gmail, monkeypatch, email, stored
):
    db, _user, _fake = gmail
    monkeypatch.setenv(MULTI_FLAG, "true")

    assert _connect_as(gmail, SUPPORT, email=email).status_code == 200

    (grant,) = _grants(db)
    assert grant.email == stored


def test_other_google_apps_still_replace(google, monkeypatch):
    db, user, fake = google
    monkeypatch.setenv(MULTI_FLAG, "true")
    _switch_on(monkeypatch, "google-drive")
    _install(db, user, "google-drive")
    for subject in (PERSONAL, SUPPORT):
        fake.google_identity = {"sub": subject}
        assert _connect(db, user, fake, "google-drive").status_code == 200
        db.expire_all()

    assert [row.provider_user_id for row in _grants(db)] == [SUPPORT]


@pytest.mark.parametrize(
    ("actor_flow", "app_id", "keeps"),
    [(True, "gmail", True), (False, "gmail", False), (True, "google-drive", False)],
    ids=["toby-gmail", "ordinary-gmail", "toby-drive"],
)
def test_only_a_toby_members_gmail_keeps_several_accounts(
    monkeypatch, actor_flow, app_id, keeps
):
    from types import SimpleNamespace

    from xagent.web import composio_auth

    monkeypatch.setenv(MULTI_FLAG, "true")
    flow = SimpleNamespace(actor_flow=actor_flow, app_id=app_id)

    assert composio_auth._keeps_several_accounts(flow) is keeps
