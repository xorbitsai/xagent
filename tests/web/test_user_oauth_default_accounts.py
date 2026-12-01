"""An actor's default credential when it holds several for one app."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from xagent.web.models.database import Base
from xagent.web.models.user import User
from xagent.web.models.user_oauth import COMPOSIO_TOKEN_TYPE, UserOAuth
from xagent.web.models.user_oauth_default import UserOAuthDefaultAccount
from xagent.web.services import user_oauth as service

ALICE = "toby:1:alice"
BOB = "toby:1:bob"


@pytest.fixture
def db(tmp_path) -> Iterator[Session]:
    # No PRAGMA foreign_keys: like the deployed SQLite, deletes do not cascade.
    engine = create_engine(f"sqlite:///{tmp_path / 'defaults.db'}")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine, autoflush=False, autocommit=False)()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture
def user(db: Session) -> User:
    owner = User(username="workspace-owner", password_hash="hash")
    db.add(owner)
    db.commit()
    db.refresh(owner)
    return owner


def _grant(
    db: Session,
    user: User,
    *,
    owner: str | None = ALICE,
    provider: str = "gmail",
    subject: str,
    account_id: str | None = None,
) -> UserOAuth:
    row = UserOAuth(
        user_id=int(user.id),
        provider=provider,
        resource_owner_key=owner,
        provider_user_id=subject,
        access_token=account_id or f"ca_{subject}",
        token_type=COMPOSIO_TOKEN_TYPE,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def _default(db: Session, user: User, owner: str = ALICE) -> int | None:
    return service.get_default_user_oauth_account_id(
        db, user_id=int(user.id), resource_owner_key=owner, provider="gmail"
    )


def test_an_actor_without_a_default_has_none(db, user):
    _grant(db, user, subject="personal")

    assert _default(db, user) is None


def test_setting_a_default_names_that_credential(db, user):
    _grant(db, user, subject="personal")
    support = _grant(db, user, subject="support")

    assert service.set_default_user_oauth_account(
        db,
        user_id=int(user.id),
        resource_owner_key=ALICE,
        provider="gmail",
        account_id=int(support.id),
    )
    db.commit()

    assert _default(db, user) == support.id


def test_setting_a_default_again_moves_it(db, user):
    personal = _grant(db, user, subject="personal")
    support = _grant(db, user, subject="support")
    for row in (support, personal):
        service.set_default_user_oauth_account(
            db,
            user_id=int(user.id),
            resource_owner_key=ALICE,
            provider="gmail",
            account_id=int(row.id),
        )
        db.commit()

    assert _default(db, user) == personal.id
    assert db.query(UserOAuthDefaultAccount).count() == 1


@pytest.mark.parametrize(
    ("owner", "provider"),
    [(BOB, "gmail"), (ALICE, "googledrive")],
    ids=["another actor", "another app"],
)
def test_a_default_must_be_the_actors_own_credential_for_that_app(
    db, user, owner, provider
):
    other = _grant(db, user, owner=owner, provider=provider, subject="other")

    assert not service.set_default_user_oauth_account(
        db,
        user_id=int(user.id),
        resource_owner_key=ALICE,
        provider="gmail",
        account_id=int(other.id),
    )
    assert db.query(UserOAuthDefaultAccount).count() == 0


def test_a_default_whose_credential_is_gone_is_ignored(db, user):
    support = _grant(db, user, subject="support")
    service.set_default_user_oauth_account(
        db,
        user_id=int(user.id),
        resource_owner_key=ALICE,
        provider="gmail",
        account_id=int(support.id),
    )
    db.commit()
    # A delete outside these helpers, with no cascade on SQLite.
    db.query(UserOAuth).filter(UserOAuth.id == support.id).delete()
    db.commit()

    assert _default(db, user) is None


def test_ordinary_credentials_have_no_default(db, user):
    with pytest.raises(ValueError):
        service.get_default_user_oauth_account_id(
            db, user_id=int(user.id), resource_owner_key=None, provider="gmail"
        )


def test_disconnecting_one_account_keeps_the_others(db, user, monkeypatch):
    scheduled: list[list[str]] = []
    monkeypatch.setattr(
        "xagent.web.composio_auth.schedule_account_deletions",
        lambda _db, *, user_id, account_ids: scheduled.append(list(account_ids)),
    )
    personal = _grant(db, user, subject="personal", account_id="ca_personal")
    support = _grant(db, user, subject="support", account_id="ca_support")
    bobs = _grant(db, user, owner=BOB, subject="support", account_id="ca_bob")

    deleted = service.delete_scoped_user_oauth_account(
        db,
        user_id=int(user.id),
        resource_owner_key=ALICE,
        provider="gmail",
        account_id=int(support.id),
    )
    db.commit()

    assert deleted == 1
    remaining = {row.id for row in db.query(UserOAuth).all()}
    assert remaining == {personal.id, bobs.id}
    assert scheduled == [["ca_support"]]


def test_disconnecting_another_actors_account_deletes_nothing(db, user):
    bobs = _grant(db, user, owner=BOB, subject="support")

    deleted = service.delete_scoped_user_oauth_account(
        db,
        user_id=int(user.id),
        resource_owner_key=ALICE,
        provider="gmail",
        account_id=int(bobs.id),
    )
    db.commit()

    assert deleted == 0
    assert db.query(UserOAuth).count() == 1


def test_disconnecting_the_default_account_clears_the_default(db, user):
    personal = _grant(db, user, subject="personal")
    support = _grant(db, user, subject="support")
    service.set_default_user_oauth_account(
        db,
        user_id=int(user.id),
        resource_owner_key=ALICE,
        provider="gmail",
        account_id=int(support.id),
    )
    db.commit()

    service.delete_scoped_user_oauth_account(
        db,
        user_id=int(user.id),
        resource_owner_key=ALICE,
        provider="gmail",
        account_id=int(support.id),
    )
    db.commit()

    assert db.query(UserOAuthDefaultAccount).count() == 0
    assert _default(db, user) is None
    assert db.query(UserOAuth).one().id == personal.id


def test_disconnecting_the_whole_app_clears_its_default(db, user):
    support = _grant(db, user, subject="support")
    service.set_default_user_oauth_account(
        db,
        user_id=int(user.id),
        resource_owner_key=ALICE,
        provider="gmail",
        account_id=int(support.id),
    )
    db.commit()

    service.delete_scoped_user_oauth_accounts(
        db, user_id=int(user.id), resource_owner_key=ALICE, providers=["gmail"]
    )
    db.commit()

    assert db.query(UserOAuthDefaultAccount).count() == 0


def _in_use(db: Session, user: User, owner: str = ALICE) -> int | None:
    return service.get_effective_default_user_oauth_account_id(
        db, user_id=int(user.id), resource_owner_key=owner, provider="gmail"
    )


def test_without_a_default_the_newest_credential_is_in_use(db, user):
    _grant(db, user, subject="personal")
    support = _grant(db, user, subject="support")

    assert _in_use(db, user) == support.id


def test_the_default_credential_is_in_use_over_a_newer_one(db, user):
    personal = _grant(db, user, subject="personal")
    _grant(db, user, subject="support")
    service.set_default_user_oauth_account(
        db,
        user_id=int(user.id),
        resource_owner_key=ALICE,
        provider="gmail",
        account_id=int(personal.id),
    )
    db.commit()

    assert _in_use(db, user) == personal.id


def test_an_actor_without_credentials_has_none_in_use(db, user):
    _grant(db, user, owner=BOB, subject="bobs")

    assert _in_use(db, user) is None
