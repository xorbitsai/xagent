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
    assert "most Gmail accounts allowed" in response.body.decode()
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


def _in_use_subject(db, user) -> str | None:
    from xagent.web.services.user_oauth import (
        get_effective_default_user_oauth_account_id,
    )

    in_use = get_effective_default_user_oauth_account_id(
        db, user_id=int(user.id), resource_owner_key=OWNER, provider="gmail"
    )
    return None if in_use is None else str(db.get(UserOAuth, in_use).provider_user_id)


def test_a_new_account_never_changes_the_account_in_use(gmail, monkeypatch):
    """A (default), B, C; A disconnected, so C is in use; connecting D keeps C."""
    from xagent.web.services.user_oauth import delete_scoped_user_oauth_account

    db, user, _fake = gmail
    monkeypatch.setenv(MULTI_FLAG, "true")
    for subject in (PERSONAL, SUPPORT, THIRD):
        _connect_as(gmail, subject)
    first = next(row for row in _grants(db) if row.provider_user_id == PERSONAL)
    delete_scoped_user_oauth_account(
        db,
        user_id=int(user.id),
        resource_owner_key=OWNER,
        provider="gmail",
        account_id=int(first.id),
    )
    db.commit()
    assert _in_use_subject(db, user) == THIRD

    _connect_as(gmail, "440248495921238986423")

    assert _in_use_subject(db, user) == THIRD


def _native_gmail(db, user, subject: str) -> UserOAuth:
    row = UserOAuth(
        user_id=int(user.id),
        provider="gmail",
        resource_owner_key=OWNER,
        provider_user_id=subject,
        access_token="native-google-token",
        refresh_token="native-refresh",
        token_type="Bearer",
        oauth_provider="google",
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def test_a_composio_connect_replaces_the_members_native_gmail(gmail, monkeypatch):
    db, user, _fake = gmail
    monkeypatch.setenv(MULTI_FLAG, "true")
    _native_gmail(db, user, "990248495921238986429")

    assert _connect_as(gmail, SUPPORT).status_code == 200

    assert [(row.provider_user_id, row.token_type) for row in _grants(db)] == [
        (SUPPORT, "composio")
    ]
    assert _in_use_subject(db, user) == SUPPORT


def test_a_native_gmail_does_not_count_toward_the_limit(gmail, monkeypatch):
    db, user, _fake = gmail
    monkeypatch.setenv(MULTI_FLAG, "true")
    monkeypatch.setenv(MAX_ACCOUNTS, "1")
    _native_gmail(db, user, "990248495921238986429")

    assert _connect_as(gmail, SUPPORT).status_code == 200


def test_with_the_switch_off_the_email_is_not_stored(gmail):
    db, _user, _fake = gmail

    assert _connect_as(gmail, SUPPORT, email="support@example.com").status_code == 200

    (grant,) = _grants(db)
    assert grant.email is None


def test_a_connect_replaces_an_account_waiting_for_reconnect(gmail, monkeypatch):
    """A row whose token was cleared needs a reconnect and cannot run; like a
    native row it is replaced, so it can neither stay in use nor fill the
    limit."""
    db, user, _fake = gmail
    monkeypatch.setenv(MULTI_FLAG, "true")
    monkeypatch.setenv(MAX_ACCOUNTS, "1")
    _connect_as(gmail, PERSONAL)
    (personal,) = _grants(db)
    personal.access_token = ""
    db.commit()

    assert _connect_as(gmail, SUPPORT).status_code == 200

    assert _subjects(db) == [SUPPORT]
    assert _in_use_subject(db, user) == SUPPORT


def test_turning_the_switch_off_goes_back_to_one_account(gmail, monkeypatch):
    from xagent.web.models.user_oauth_default import UserOAuthDefaultAccount

    db, user, fake = gmail
    monkeypatch.setenv(MULTI_FLAG, "true")
    _connect_as(gmail, PERSONAL)
    _connect_as(gmail, SUPPORT)
    earlier = list(fake.created)
    monkeypatch.setenv(MULTI_FLAG, "false")

    assert _connect_as(gmail, THIRD).status_code == 200

    assert _subjects(db) == [THIRD]
    assert db.query(UserOAuthDefaultAccount).count() == 0
    assert _in_use_subject(db, user) == THIRD
    assert sorted(fake.paths("DELETE")) == sorted(
        f"/connected_accounts/{account}" for account in earlier
    )


def _clear_token(db, subject: str) -> None:
    row = next(row for row in _grants(db) if row.provider_user_id == subject)
    row.access_token = ""
    db.commit()


@pytest.mark.parametrize(
    ("reconnected", "in_use"),
    [(PERSONAL, PERSONAL), (THIRD, THIRD)],
    ids=["reconnect-the-default", "connect-another"],
)
def test_a_default_waiting_for_reconnect_hands_over_to_this_connect(
    gmail, monkeypatch, reconnected, in_use
):
    """PERSONAL (the default) needs a reconnect and SUPPORT still works.
    Connecting must not quietly move the member onto SUPPORT."""
    db, user, _fake = gmail
    monkeypatch.setenv(MULTI_FLAG, "true")
    _connect_as(gmail, PERSONAL)
    _connect_as(gmail, SUPPORT)
    _clear_token(db, PERSONAL)

    assert _connect_as(gmail, reconnected).status_code == 200

    assert _in_use_subject(db, user) == in_use


def test_an_account_the_current_key_cannot_read_is_kept(gmail, monkeypatch):
    """A token encrypted under a rotated key reads as empty but is still
    there; restoring the key brings the account back, so it is not replaced."""
    from cryptography.fernet import Fernet
    from sqlalchemy import text

    db, _user, fake = gmail
    monkeypatch.setenv(MULTI_FLAG, "true")
    _connect_as(gmail, PERSONAL)
    (personal,) = _grants(db)
    db.execute(
        text("UPDATE user_oauth SET access_token = :value WHERE id = :id"),
        {
            "value": Fernet(Fernet.generate_key()).encrypt(b"ca_x").decode(),
            "id": int(personal.id),
        },
    )
    db.commit()
    db.expire_all()

    assert _connect_as(gmail, SUPPORT).status_code == 200

    assert sorted(_subjects(db)) == sorted([PERSONAL, SUPPORT])
    assert fake.paths("DELETE") == []


def test_an_account_in_use_that_vanishes_mid_connect_hands_over(gmail, monkeypatch):
    """A whole-app disconnect can land between reading the account in use and
    recording it; the connect then makes its own account the default instead
    of failing."""
    from xagent.web.services import user_oauth as service

    db, user, _fake = gmail
    monkeypatch.setenv(MULTI_FLAG, "true")
    _connect_as(gmail, PERSONAL)
    monkeypatch.setattr(
        service,
        "get_effective_default_user_oauth_account_id",
        lambda *args, **kwargs: 987654,
    )

    assert _connect_as(gmail, SUPPORT).status_code == 200

    monkeypatch.undo()
    assert _in_use_subject(db, user) == SUPPORT
