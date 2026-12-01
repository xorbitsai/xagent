"""Owner-scoped lookup and revocation for builtin OAuth credentials."""

import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from xagent.web import composio_auth
from xagent.web.models.database import Base
from xagent.web.models.user import User
from xagent.web.models.user_oauth import UserOAuth
from xagent.web.services.user_oauth import (
    ActorAccountLabelTaken,
    ActorAccountLabelTooLong,
    ActorAccountNotFound,
    delete_scoped_user_oauth_accounts,
    effective_default_account,
    get_scoped_user_oauth_account,
    get_user_oauth_account_by_id,
    list_actor_app_accounts,
    list_scoped_user_oauth_accounts,
    normalize_user_oauth_resource_owner_key,
    set_actor_account_label,
    set_actor_default_account,
)

ALICE = "toby:slack:41:UALICE"
BOB = "toby:slack:41:UBOB"


def test_owner_key_normalization_rejects_invalid_actor_keys() -> None:
    with pytest.raises(ValueError, match="must be a string"):
        normalize_user_oauth_resource_owner_key(41)
    with pytest.raises(ValueError, match="must not be blank"):
        normalize_user_oauth_resource_owner_key("   ")
    with pytest.raises(ValueError, match="exceeds 512 characters"):
        normalize_user_oauth_resource_owner_key("x" * 513)


def _db(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'oauth-service.db'}")
    Base.metadata.create_all(engine)
    local = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    db = local()
    user = User(username="owner", password_hash="hash")
    db.add(user)
    db.commit()
    db.refresh(user)
    rows = [
        UserOAuth(
            user_id=int(user.id),
            provider="gmail",
            resource_owner_key=None,
            provider_user_id="ordinary",
            access_token="ordinary",
        ),
        UserOAuth(
            user_id=int(user.id),
            provider="gmail",
            resource_owner_key=ALICE,
            provider_user_id="alice",
            access_token="alice",
        ),
        UserOAuth(
            user_id=int(user.id),
            provider="gmail",
            resource_owner_key=BOB,
            provider_user_id="bob",
            access_token="bob",
        ),
    ]
    db.add_all(rows)
    db.commit()
    for row in rows:
        db.refresh(row)
    return engine, db, user, rows


def test_listing_never_crosses_owner_namespaces(tmp_path) -> None:
    engine, db, user, _rows = _db(tmp_path)
    try:
        ordinary = list_scoped_user_oauth_accounts(
            db, user_id=int(user.id), resource_owner_key=None
        )
        alice = list_scoped_user_oauth_accounts(
            db, user_id=int(user.id), resource_owner_key=ALICE
        )

        assert [row.access_token for row in ordinary] == ["ordinary"]
        assert [row.access_token for row in alice] == ["alice"]
    finally:
        db.close()
        engine.dispose()


def test_direct_id_lookup_requires_the_expected_owner(tmp_path) -> None:
    engine, db, user, rows = _db(tmp_path)
    alice_row = rows[1]
    try:
        assert (
            get_scoped_user_oauth_account(
                db,
                user_id=int(user.id),
                account_id=int(alice_row.id),
                resource_owner_key=ALICE,
            )
            is not None
        )
        assert (
            get_scoped_user_oauth_account(
                db,
                user_id=int(user.id),
                account_id=int(alice_row.id),
                resource_owner_key=BOB,
            )
            is None
        )
        assert (
            get_scoped_user_oauth_account(
                db,
                user_id=int(user.id),
                account_id=int(alice_row.id),
                resource_owner_key=None,
            )
            is None
        )
    finally:
        db.close()
        engine.dispose()


def test_scoped_lookup_rejects_another_users_account_id(tmp_path) -> None:
    engine, db, _owner, rows = _db(tmp_path)
    other_user = User(username="other-owner", password_hash="hash")
    db.add(other_user)
    db.commit()
    db.refresh(other_user)
    alice_row = rows[1]
    try:
        assert (
            get_scoped_user_oauth_account(
                db,
                user_id=int(other_user.id),
                account_id=int(alice_row.id),
                resource_owner_key=ALICE,
            )
            is None
        )
        assert (
            list_scoped_user_oauth_accounts(
                db,
                user_id=int(other_user.id),
                resource_owner_key=ALICE,
            )
            == []
        )
    finally:
        db.close()
        engine.dispose()


def test_scoped_id_lookup_refreshes_an_identity_mapped_account(tmp_path) -> None:
    engine, db, user, rows = _db(tmp_path)
    alice_row = rows[1]
    other_db = sessionmaker(bind=engine, autoflush=False, autocommit=False)()
    try:
        other_db.query(UserOAuth).filter(UserOAuth.id == int(alice_row.id)).update(
            {UserOAuth.access_token: "alice-refreshed"},
            synchronize_session=False,
        )
        other_db.commit()

        account = get_scoped_user_oauth_account(
            db,
            user_id=int(user.id),
            account_id=int(alice_row.id),
            resource_owner_key=ALICE,
        )

        assert account is alice_row
        assert account.access_token == "alice-refreshed"
    finally:
        other_db.close()
        db.close()
        engine.dispose()


def test_owner_only_id_lookup_supports_internal_foreign_key_consumers(tmp_path) -> None:
    engine, db, _user, rows = _db(tmp_path)
    try:
        assert (
            get_user_oauth_account_by_id(
                db,
                account_id=int(rows[0].id),
                resource_owner_key=None,
            )
            is rows[0]
        )
        assert (
            get_user_oauth_account_by_id(
                db,
                account_id=int(rows[1].id),
                resource_owner_key=None,
            )
            is None
        )
    finally:
        db.close()
        engine.dispose()


def test_owner_only_id_lookup_refreshes_an_identity_mapped_account(tmp_path) -> None:
    engine, db, _user, rows = _db(tmp_path)
    ordinary_row = rows[0]
    other_db = sessionmaker(bind=engine, autoflush=False, autocommit=False)()
    try:
        other_db.query(UserOAuth).filter(UserOAuth.id == int(ordinary_row.id)).update(
            {UserOAuth.access_token: "ordinary-refreshed"},
            synchronize_session=False,
        )
        other_db.commit()

        account = get_user_oauth_account_by_id(
            db,
            account_id=int(ordinary_row.id),
            resource_owner_key=None,
        )

        assert account is ordinary_row
        assert account.access_token == "ordinary-refreshed"
    finally:
        other_db.close()
        db.close()
        engine.dispose()


def test_destructive_provider_filter_must_be_explicit(tmp_path) -> None:
    engine, db, user, _rows = _db(tmp_path)
    try:
        with pytest.raises(TypeError):
            delete_scoped_user_oauth_accounts(
                db,
                user_id=int(user.id),
                resource_owner_key=ALICE,
            )
    finally:
        db.close()
        engine.dispose()


def test_empty_provider_filter_deletes_nothing(tmp_path) -> None:
    engine, db, user, _rows = _db(tmp_path)
    try:
        assert (
            delete_scoped_user_oauth_accounts(
                db,
                user_id=int(user.id),
                resource_owner_key=ALICE,
                providers=[],
            )
            == 0
        )
        assert db.query(UserOAuth).count() == 3
    finally:
        db.close()
        engine.dispose()


def test_none_provider_filter_cannot_delete_an_owner_namespace(tmp_path) -> None:
    engine, db, user, _rows = _db(tmp_path)
    try:
        with pytest.raises(TypeError):
            delete_scoped_user_oauth_accounts(
                db,
                user_id=int(user.id),
                resource_owner_key=ALICE,
                providers=None,  # type: ignore[arg-type]
            )
        assert (
            db.query(UserOAuth).filter(UserOAuth.resource_owner_key == ALICE).count()
            == 1
        )
    finally:
        db.close()
        engine.dispose()


def test_string_provider_filter_is_rejected(tmp_path) -> None:
    engine, db, user, _rows = _db(tmp_path)
    try:
        with pytest.raises(TypeError, match="sequence, not a string"):
            delete_scoped_user_oauth_accounts(
                db,
                user_id=int(user.id),
                resource_owner_key=ALICE,
                providers="gmail",
            )
        assert db.query(UserOAuth).count() == 3
    finally:
        db.close()
        engine.dispose()


def test_actor_revocation_leaves_ordinary_and_other_actor_rows(tmp_path) -> None:
    engine, db, user, _rows = _db(tmp_path)
    try:
        deleted = delete_scoped_user_oauth_accounts(
            db,
            user_id=int(user.id),
            resource_owner_key=ALICE,
            providers=["gmail"],
        )
        db.commit()

        assert deleted == 1
        remaining = {
            (row.resource_owner_key, row.access_token)
            for row in db.query(UserOAuth).all()
        }
        assert remaining == {(None, "ordinary"), (BOB, "bob")}
    finally:
        db.close()
        engine.dispose()


# --- Several accounts of one app per actor ------------------------------------------

_T0 = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)


@pytest.fixture
def accounts(tmp_path):
    """Alice holds three Gmail accounts (connected in order, none marked
    default) and one Drive grant; Bob holds one Gmail account."""
    engine = create_engine(f"sqlite:///{tmp_path / 'oauth-accounts.db'}")
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine, autoflush=False, autocommit=False)()
    user = User(username="owner", password_hash="hash")
    db.add(user)
    db.commit()
    db.refresh(user)

    def grant(owner: str, provider: str, name: str, minutes: int) -> UserOAuth:
        return UserOAuth(
            user_id=int(user.id),
            provider=provider,
            resource_owner_key=owner,
            provider_user_id=name,
            access_token=f"ca_{name}",
            token_type="composio",
            email=f"{name}@example.com",
            created_at=_T0 + timedelta(minutes=minutes),
        )

    rows = {
        "a": grant(ALICE, "gmail", "a", 0),
        "b": grant(ALICE, "gmail", "b", 1),
        "c": grant(ALICE, "gmail", "c", 2),
        "drive": grant(ALICE, "google-drive", "drive", 3),
        "bob": grant(BOB, "gmail", "bob", 0),
    }
    db.add_all(rows.values())
    db.commit()
    ids = {name: int(row.id) for name, row in rows.items()}
    yield SimpleNamespace(db=db, user_id=int(user.id), ids=ids)
    db.close()
    engine.dispose()


def _alice_gmail(accounts) -> list[str]:
    accounts.db.expire_all()
    return [
        str(row.provider_user_id)
        for row in list_actor_app_accounts(
            accounts.db,
            user_id=accounts.user_id,
            resource_owner_key=ALICE,
            provider="gmail",
        )
    ]


def _row(**fields) -> SimpleNamespace:
    return SimpleNamespace(**{"is_default": False, "id": 1, **fields})


def test_the_effective_default_is_the_marked_account_else_the_earliest() -> None:
    early = _row(id=7, created_at=_T0)
    late = _row(id=3, created_at=_T0 + timedelta(minutes=1))
    marked = _row(id=9, created_at=_T0 + timedelta(minutes=2), is_default=True)
    tie = _row(id=5, created_at=_T0)

    assert effective_default_account([]) is None
    assert effective_default_account([late, early]) is early
    assert effective_default_account([late, early, marked]) is marked
    # Same creation time: the lowest id.
    assert effective_default_account([early, tie]) is tie
    # SQLite hands created_at back naive; it is read as UTC.
    naive = _row(id=8, created_at=(_T0 - timedelta(minutes=1)).replace(tzinfo=None))
    assert effective_default_account([early, naive]) is naive


def test_the_account_list_puts_the_default_first_then_oldest_first(accounts) -> None:
    assert _alice_gmail(accounts) == ["a", "b", "c"]

    set_actor_default_account(
        accounts.db,
        user_id=accounts.user_id,
        resource_owner_key=ALICE,
        account_id=accounts.ids["c"],
    )
    accounts.db.commit()

    assert _alice_gmail(accounts) == ["c", "a", "b"]


def test_setting_the_default_moves_the_mark(accounts) -> None:
    db = accounts.db
    for name in ("b", "c"):
        set_actor_default_account(
            db,
            user_id=accounts.user_id,
            resource_owner_key=ALICE,
            account_id=accounts.ids[name],
        )
        db.commit()

    db.expire_all()
    marked = {
        str(row.provider_user_id)
        for row in db.query(UserOAuth).filter(UserOAuth.is_default.is_(True))
    }
    assert marked == {"c"}


def test_setting_the_same_default_again_is_a_no_op(accounts) -> None:
    db = accounts.db
    for _ in range(2):
        set_actor_default_account(
            db,
            user_id=accounts.user_id,
            resource_owner_key=ALICE,
            account_id=accounts.ids["b"],
        )
        db.commit()

    assert _alice_gmail(accounts) == ["b", "a", "c"]


def test_the_partial_index_refuses_a_second_default(accounts) -> None:
    db = accounts.db
    for name in ("a", "b"):
        db.get(UserOAuth, accounts.ids[name]).is_default = True
    with pytest.raises(IntegrityError):
        db.commit()


def test_another_actors_account_cannot_be_changed(accounts) -> None:
    for change in (
        lambda: set_actor_default_account(
            accounts.db,
            user_id=accounts.user_id,
            resource_owner_key=ALICE,
            account_id=accounts.ids["bob"],
        ),
        lambda: set_actor_account_label(
            accounts.db,
            user_id=accounts.user_id,
            resource_owner_key=ALICE,
            account_id=accounts.ids["bob"],
            label="Mine",
        ),
        lambda: set_actor_account_label(
            accounts.db,
            user_id=accounts.user_id + 1,
            resource_owner_key=BOB,
            account_id=accounts.ids["bob"],
            label="Mine",
        ),
        lambda: set_actor_account_label(
            accounts.db,
            user_id=accounts.user_id,
            resource_owner_key=ALICE,
            account_id=999_999,
            label="Mine",
        ),
    ):
        with pytest.raises(ActorAccountNotFound) as raised:
            change()
        assert raised.value.code == "account_not_found"
    accounts.db.rollback()
    bob = accounts.db.get(UserOAuth, accounts.ids["bob"])
    assert (bob.label, bob.is_default) == (None, False)


def test_a_label_is_stripped_and_blank_clears_it(accounts) -> None:
    db = accounts.db

    def label(value):
        row = set_actor_account_label(
            db,
            user_id=accounts.user_id,
            resource_owner_key=ALICE,
            account_id=accounts.ids["a"],
            label=value,
        )
        db.commit()
        return row.label

    assert label("  Support  ") == "Support"
    assert label("   ") is None
    assert label("Work") == "Work"
    assert label(None) is None


def test_a_label_must_be_unique_ignoring_case_within_the_actors_app(accounts) -> None:
    db = accounts.db

    def label(name: str, value: str, owner: str = ALICE) -> None:
        set_actor_account_label(
            db,
            user_id=accounts.user_id,
            resource_owner_key=owner,
            account_id=accounts.ids[name],
            label=value,
        )
        db.commit()

    label("a", "Work")
    with pytest.raises(ActorAccountLabelTaken) as raised:
        label("b", "  wORK ")
    assert raised.value.code == "label_taken"
    db.rollback()
    # Relabeling the same account, another app's grant and another actor's
    # account may all use it.
    label("a", "WORK")
    label("drive", "Work")
    label("bob", "Work", owner=BOB)

    db.expire_all()
    assert db.get(UserOAuth, accounts.ids["b"]).label is None


def test_concurrent_labels_on_sqlite_cannot_both_take_one_name(accounts) -> None:
    """SQLite ignores FOR UPDATE: the setter takes the write lock before it
    reads the siblings, so a second session labelling another account waits
    for the first to commit and then sees its label."""
    first = accounts.db
    second = sessionmaker(bind=first.get_bind(), autoflush=False)()
    outcome: list[BaseException | None] = []

    def label(db, name: str, value: str) -> None:
        set_actor_account_label(
            db,
            user_id=accounts.user_id,
            resource_owner_key=ALICE,
            account_id=accounts.ids[name],
            label=value,
        )
        db.commit()

    def label_in_second() -> None:
        try:
            label(second, "b", "work")
            outcome.append(None)
        except BaseException as e:  # reported on the main thread
            second.rollback()
            outcome.append(e)

    set_actor_account_label(
        first,
        user_id=accounts.user_id,
        resource_owner_key=ALICE,
        account_id=accounts.ids["a"],
        label="Work",
    )
    # The second session's first write is the one that waits for the lock:
    # the setter's no-op lock UPDATE, or, without it, the label UPDATE after
    # its sibling read. Release the first session only once it is reached.
    worker = threading.Thread(target=label_in_second)
    write_reached = threading.Event()

    def on_execute(conn, cursor, statement, *args) -> None:
        if threading.get_ident() == worker.ident and statement.startswith("UPDATE"):
            write_reached.set()

    engine = first.get_bind()
    event.listen(engine, "before_cursor_execute", on_execute)
    try:
        worker.start()
        assert write_reached.wait(10), "the second session never reached a write"
        first.commit()
        worker.join(10)
    finally:
        event.remove(engine, "before_cursor_execute", on_execute)
        second.close()

    assert len(outcome) == 1 and isinstance(outcome[0], ActorAccountLabelTaken)


def test_a_label_longer_than_the_column_is_refused(accounts) -> None:
    with pytest.raises(ActorAccountLabelTooLong):
        set_actor_account_label(
            accounts.db,
            user_id=accounts.user_id,
            resource_owner_key=ALICE,
            account_id=accounts.ids["a"],
            label="x" * 101,
        )
    set_actor_account_label(
        accounts.db,
        user_id=accounts.user_id,
        resource_owner_key=ALICE,
        account_id=accounts.ids["a"],
        label="x" * 100,
    )


def test_one_account_can_be_disconnected(accounts, monkeypatch) -> None:
    monkeypatch.setenv(composio_auth.COMPOSIO_API_KEY_ENV, "key")
    deleted_at_composio: list[str] = []
    monkeypatch.setattr(
        composio_auth,
        "delete_account",
        lambda _key, account_id: deleted_at_composio.append(account_id) or True,
    )

    deleted = delete_scoped_user_oauth_accounts(
        accounts.db,
        user_id=accounts.user_id,
        resource_owner_key=ALICE,
        providers=["gmail"],
        # Bob's account and Alice's Drive grant are outside the filter.
        account_ids=[accounts.ids["b"], accounts.ids["bob"], accounts.ids["drive"]],
    )
    accounts.db.commit()

    assert deleted == 1
    assert deleted_at_composio == ["ca_b"]
    assert _alice_gmail(accounts) == ["a", "c"]
    assert accounts.db.get(UserOAuth, accounts.ids["bob"]) is not None
    assert accounts.db.get(UserOAuth, accounts.ids["drive"]) is not None


def test_an_empty_account_filter_deletes_nothing(accounts) -> None:
    assert (
        delete_scoped_user_oauth_accounts(
            accounts.db,
            user_id=accounts.user_id,
            resource_owner_key=ALICE,
            providers=["gmail"],
            account_ids=[],
        )
        == 0
    )
    assert _alice_gmail(accounts) == ["a", "b", "c"]


def test_disconnecting_the_default_makes_the_earliest_remaining_one_default(
    accounts,
) -> None:
    db = accounts.db
    set_actor_default_account(
        db,
        user_id=accounts.user_id,
        resource_owner_key=ALICE,
        account_id=accounts.ids["b"],
    )
    db.commit()
    assert _alice_gmail(accounts) == ["b", "a", "c"]

    delete_scoped_user_oauth_accounts(
        db,
        user_id=accounts.user_id,
        resource_owner_key=ALICE,
        providers=["gmail"],
        account_ids=[accounts.ids["b"]],
    )
    db.commit()

    # No row is promoted: the rule picks the earliest remaining account.
    assert _alice_gmail(accounts) == ["a", "c"]
    db.expire_all()
    assert db.query(UserOAuth).filter(UserOAuth.is_default.is_(True)).count() == 0
