"""Two Gmail connect callbacks for one Toby member at the same time.

On SQLite, ``SELECT ... FOR UPDATE`` takes no lock, and pysqlite's default
transaction handling does not even begin a transaction for a read. Without a
real write reservation, two callbacks can read the same accounts before
either writes: both pass the account limit, or both see no default and the
second overwrites the first's. Each callback here runs on its own thread and
session against a file database set up as production sets it up.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from xagent.db.sqlite import apply_sqlite_concurrency_pragmas
from xagent.web import composio_auth
from xagent.web.models.database import Base
from xagent.web.models.user import User
from xagent.web.models.user_oauth import COMPOSIO_TOKEN_TYPE, UserOAuth
from xagent.web.services import user_oauth as service

from .test_composio_facebook_connect import OWNER
from .test_composio_google_connect import _install, _switch_on

MULTI_FLAG = "XAGENT_TOBY_GMAIL_MULTI_ACCOUNT_ENABLED"


@pytest.fixture
def production_sqlite(tmp_path, monkeypatch):
    monkeypatch.setenv(MULTI_FLAG, "true")
    _switch_on(monkeypatch, "gmail")
    engine = create_engine(
        f"sqlite:///{tmp_path / 'concurrent.db'}",
        connect_args={"check_same_thread": False},
    )
    apply_sqlite_concurrency_pragmas(engine)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    with factory() as db:
        user = User(username="workspace-account", password_hash="hash")
        db.add(user)
        db.commit()
        _install(db, user, "gmail")
        user_id = int(user.id)
    yield factory, user_id
    engine.dispose()


def _flow(user_id: int) -> Any:
    return composio_auth._Flow(
        state="state",
        nonce="0" * 64,
        user_id=user_id,
        owner_key=OWNER,
        redirect=None,
        connector_callback_uri=None,
        expires_at=time.time() + 600,
        app_id="gmail",
        shape="actor",
        session_epoch=None,
    )


def _existing(factory, user_id: int, subject: str) -> None:
    with factory() as db:
        db.add(
            UserOAuth(
                user_id=user_id,
                provider="gmail",
                resource_owner_key=OWNER,
                provider_user_id=subject,
                access_token=f"ca_{subject}",
                token_type=COMPOSIO_TOKEN_TYPE,
                instance_url="xagent-composio-user",
            )
        )
        db.commit()


def _race(factory, user_id: int, monkeypatch) -> dict[str, Any]:
    """Run callback A, hold it just after it decided, then run callback B.

    A pauses inside its decision (after reading the account in use) for
    longer than B needs to finish when nothing makes B wait.
    """
    a_decided = threading.Event()
    real = service.get_effective_default_user_oauth_account_id

    def slow_for_a(*args: Any, **kwargs: Any) -> int | None:
        result = real(*args, **kwargs)
        if threading.current_thread().name == "A":
            a_decided.set()
            time.sleep(1.0)
        return result

    monkeypatch.setattr(
        service, "get_effective_default_user_oauth_account_id", slow_for_a
    )
    outcomes: dict[str, Any] = {"order": []}

    def callback(name: str, subject: str) -> None:
        with factory() as db:
            try:
                composio_auth._store_grant(
                    db,
                    flow=_flow(user_id),
                    account_id=f"ca_{subject}",
                    composio_user="xagent-composio-user",
                    provider_user_id=subject,
                )
                outcomes[name] = "stored"
                outcomes["order"].append(subject)
            except composio_auth._Rejected as rejected:
                outcomes[name] = rejected.reason

    first = threading.Thread(target=callback, args=("A", "first"), name="A")
    first.start()
    assert a_decided.wait(5)
    second = threading.Thread(target=callback, args=("B", "second"), name="B")
    second.start()
    first.join(15)
    second.join(15)
    assert not first.is_alive() and not second.is_alive(), "a callback hung"
    return outcomes


def _subjects(factory, user_id: int) -> list[str]:
    with factory() as db:
        return sorted(
            str(row.provider_user_id)
            for row in db.query(UserOAuth).filter(UserOAuth.user_id == user_id).all()
        )


def test_two_callbacks_never_pass_the_limit_together(production_sqlite, monkeypatch):
    factory, user_id = production_sqlite
    monkeypatch.setenv("XAGENT_TOBY_GMAIL_MAX_ACCOUNTS", "2")
    _existing(factory, user_id, "already")

    outcomes = _race(factory, user_id, monkeypatch)

    assert (outcomes["A"], outcomes["B"]) == ("stored", "account_limit_reached")
    assert _subjects(factory, user_id) == ["already", "first"]


def test_the_first_account_stays_the_default(production_sqlite, monkeypatch):
    factory, user_id = production_sqlite

    outcomes = _race(factory, user_id, monkeypatch)

    assert (outcomes["A"], outcomes["B"]) == ("stored", "stored")
    # The account connected (committed) first is the default; the other
    # callback must not replace it with its own.
    committed_first = outcomes["order"][0]
    with factory() as db:
        in_use = real_default(db, user_id)
        assert db.get(UserOAuth, in_use).provider_user_id == committed_first


def real_default(db, user_id: int) -> int | None:
    return service.get_default_user_oauth_account_id(
        db, user_id=user_id, resource_owner_key=OWNER, provider="gmail"
    )


def test_the_writer_lock_holds_sqlites_write_lock(production_sqlite):
    import sqlite3

    from sqlalchemy.exc import OperationalError

    factory, user_id = production_sqlite
    with factory() as holder, factory() as other:
        assert service.lock_user_oauth_writers(holder, user_id)
        # A second writer gives up quickly instead of waiting five seconds.
        other.connection().exec_driver_sql("PRAGMA busy_timeout=100")
        with pytest.raises(OperationalError) as blocked:
            other.execute(
                UserOAuth.__table__.update()
                .where(UserOAuth.user_id == user_id)
                .values(scope=None)
            )
        assert isinstance(blocked.value.orig, sqlite3.OperationalError)
        assert "locked" in str(blocked.value.orig)
        holder.rollback()


@pytest.mark.parametrize("writer", ["set_default", "delete_one"])
def test_the_default_and_disconnect_writers_take_the_lock(
    production_sqlite, monkeypatch, writer
):
    factory, user_id = production_sqlite
    _existing(factory, user_id, "already")
    locked: list[int] = []
    real_lock = service.lock_user_oauth_writers
    monkeypatch.setattr(
        service,
        "lock_user_oauth_writers",
        lambda db, uid: (locked.append(uid), real_lock(db, uid))[1],
    )
    with factory() as db:
        row_id = int(
            db.query(UserOAuth.id).filter(UserOAuth.user_id == user_id).scalar()
        )
        call = (
            service.set_default_user_oauth_account
            if writer == "set_default"
            else service.delete_scoped_user_oauth_account
        )
        call(
            db,
            user_id=user_id,
            resource_owner_key=OWNER,
            provider="gmail",
            account_id=row_id,
        )
        db.rollback()

    assert locked == [user_id]
