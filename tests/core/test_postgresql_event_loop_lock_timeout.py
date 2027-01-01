"""Statements issued from an event-loop thread wait a bounded time for locks.

The PostgreSQL cases run on a real server in a throwaway schema when
``XAGENT_TEST_POSTGRES_URL`` is set. Where the bound must not change an
outcome, a case runs the same steps on a plain engine without the bound and
compares.
"""

from __future__ import annotations

import asyncio
import gc
import os
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Self
from urllib.parse import quote

import httpx
import pytest
import sqlalchemy as sa
from fastapi import Depends, FastAPI
from sqlalchemy.exc import DBAPIError, IntegrityError, OperationalError
from sqlalchemy.orm import Session, sessionmaker

from xagent.db import postgresql as pg
from xagent.db.postgresql import EventLoopLockWaitTimeout
from xagent.web.models.database import create_database_engine

# Shorter than the real bound so the timing cases stay quick; the value is read
# when the bound is applied, so patching the module constant is enough.
TEST_BOUND = "300ms"
TEST_BOUND_S = 0.3


@dataclass
class Db:
    engine: sa.Engine  # the web engine, with the bound
    plain: sa.Engine  # same database, no bound: today's behaviour
    admin: sa.Engine


@pytest.fixture
def db(monkeypatch: pytest.MonkeyPatch) -> Iterator[Db]:
    url = os.environ.get("XAGENT_TEST_POSTGRES_URL")
    if not url:
        pytest.skip("XAGENT_TEST_POSTGRES_URL is not set")
    monkeypatch.setattr(pg, "EVENT_LOOP_LOCK_TIMEOUT", TEST_BOUND)
    schema = f"loop_lock_{uuid.uuid4().hex[:12]}"
    admin = sa.create_engine(url)
    with admin.begin() as connection:
        connection.execute(sa.text(f"CREATE SCHEMA {schema}"))
    sep = "&" if "?" in url else "?"
    scoped = f"{url}{sep}options={quote(f'-csearch_path={schema}')}"
    engine = create_database_engine(scoped)
    plain = sa.create_engine(scoped, hide_parameters=True)
    with engine.begin() as connection:
        connection.execute(
            sa.text("CREATE TABLE rows (id int primary key, v text, nowait_at int)")
        )
        connection.execute(sa.text("INSERT INTO rows VALUES (1, 'a')"))
    try:
        yield Db(engine, plain, admin)
    finally:
        engine.dispose()
        plain.dispose()
        with admin.begin() as connection:
            connection.execute(sa.text(f"DROP SCHEMA {schema} CASCADE"))
        admin.dispose()


def _show(session: Session | sa.Connection) -> str:
    return session.execute(sa.text("SHOW lock_timeout")).scalar_one()


def _pid(session: Session) -> int:
    return session.execute(sa.text("SELECT pg_backend_pid()")).scalar_one()


class _Holder:
    """Runs ``statement`` in its own transaction on another thread until released."""

    def __init__(
        self,
        engine: sa.Engine,
        statement: str = "SELECT 1 FROM rows WHERE id = 1 FOR UPDATE",
    ) -> None:
        self._engine = engine
        self._statement = statement
        self._held = threading.Event()
        self._release = threading.Event()
        self._thread = threading.Thread(target=self._run)

    def _run(self) -> None:
        with sessionmaker(bind=self._engine)() as session:
            session.execute(sa.text(self._statement))
            self._held.set()
            # Bounded so that, without the bound under test, the waiter
            # still finishes and the test fails instead of hanging.
            self._release.wait(3)
            session.commit()

    async def __aenter__(self) -> Self:
        self._thread.start()
        await asyncio.to_thread(self._held.wait)
        return self

    async def __aexit__(self, *_exc: object) -> None:
        self._release.set()
        await asyncio.to_thread(self._thread.join)


class _BlockedWatch:
    """Records when the backend ``pid`` is first seen blocked by another one."""

    def __init__(self, admin: sa.Engine, pid: int) -> None:
        self._admin, self._pid = admin, pid
        self.blocked_at: float | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run)

    def _run(self) -> None:
        with self._admin.connect() as connection:
            while not self._stop.is_set() and self.blocked_at is None:
                blockers = connection.execute(
                    sa.text("SELECT cardinality(pg_blocking_pids(:p))"),
                    {"p": self._pid},
                ).scalar_one()
                connection.rollback()
                if blockers:
                    self.blocked_at = time.monotonic()
                time.sleep(0.01)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        self._thread.join()


# ---------------------------------------------------------------- the bound


@pytest.mark.parametrize(
    ("holder", "waiter", "today"),
    [
        (
            "SELECT 1 FROM rows WHERE id = 1 FOR UPDATE",
            # A bound parameter: the replacement error must not show it.
            "UPDATE rows SET v = :v WHERE id = 1",
            "acquired",
        ),
        (
            # NOWAIT only inside a comment: still a bounded wait.
            "SELECT 1 FROM rows WHERE id = 1 FOR UPDATE",
            "UPDATE rows SET v = 'b' WHERE id = 1 /* nowait */",
            "acquired",
        ),
        (
            # An identifier that only contains the word: still a bounded wait.
            "SELECT 1 FROM rows WHERE id = 1 FOR UPDATE",
            "UPDATE rows SET nowait_at = 1 WHERE id = 1",
            "acquired",
        ),
        (
            "SELECT pg_advisory_xact_lock(4242)",
            "SELECT pg_advisory_xact_lock(4242)",
            "acquired",
        ),
        (
            "LOCK TABLE rows IN ACCESS EXCLUSIVE MODE",
            "SELECT count(*) FROM rows",
            "acquired",
        ),
        (
            "INSERT INTO rows VALUES (2, 'x')",
            "INSERT INTO rows VALUES (2, 'y')",
            "IntegrityError",
        ),
    ],
    ids=[
        "row_lock",
        "row_lock_nowait_in_comment",
        "row_lock_nowait_at_column",
        "advisory_lock",
        "table_lock",
        "unique_key_conflict",
    ],
)
async def test_every_lock_wait_kind_is_bounded(
    db: Db, holder: str, waiter: str, today: str
) -> None:
    async def attempt(engine: sa.Engine) -> tuple[str, float | None]:
        async with _Holder(engine, holder):
            session = sessionmaker(bind=engine)()
            watch = _BlockedWatch(db.admin, _pid(session))
            try:
                with watch:
                    session.execute(
                        sa.text(waiter), {"v": "secret-x"} if ":v" in waiter else None
                    )
                return "acquired", None
            except (EventLoopLockWaitTimeout, IntegrityError) as exc:
                if isinstance(exc, EventLoopLockWaitTimeout):
                    assert isinstance(exc, OperationalError)
                    assert exc.orig.pgcode == pg.LOCK_NOT_AVAILABLE
                    assert "secret-x" not in str(exc)
                assert watch.blocked_at is not None, "the statement never waited"
                return type(exc).__name__, time.monotonic() - watch.blocked_at
            finally:
                session.rollback()
                session.close()

    assert (await attempt(db.plain))[0] == today
    with db.engine.begin() as connection:
        connection.execute(sa.text("DELETE FROM rows WHERE id = 2"))
        connection.execute(sa.text("UPDATE rows SET v = 'a' WHERE id = 1"))
    outcome, waited = await attempt(db.engine)
    assert outcome == "EventLoopLockWaitTimeout"
    # Timed from the moment the server saw the statement blocked; well under
    # the holder's own 3 s release, so only the bound can have ended it.
    assert waited is not None and TEST_BOUND_S - 0.05 <= waited < 2.5
    assert db.engine.pool.checkedout() == 0
    with db.engine.connect() as connection:
        assert (
            connection.execute(sa.text("SELECT v FROM rows WHERE id = 1")).scalar_one()
            == "a"
        )


@pytest.mark.parametrize("path", ["executemany", "no_parameters", "server_side_cursor"])
async def test_first_statement_of_each_execute_path_is_bounded(
    db: Db, path: str
) -> None:
    # Each DBAPI execute path (executemany, execute without parameters, a
    # named server-side cursor) must apply the bound itself when it carries
    # the transaction's first statement.
    async with _Holder(db.engine):
        with db.engine.connect() as connection:
            try:
                with pytest.raises(EventLoopLockWaitTimeout):
                    if path == "executemany":
                        connection.execute(
                            sa.text("UPDATE rows SET v = :v WHERE id = :i"),
                            [{"v": "x", "i": 1}, {"v": "y", "i": 1}],
                        )
                    elif path == "no_parameters":
                        connection.execution_options(
                            no_parameters=True
                        ).exec_driver_sql("UPDATE rows SET v = 'x' WHERE id = 1")
                    else:
                        list(
                            connection.execute(
                                sa.text(
                                    "SELECT id FROM rows FOR UPDATE"
                                ).execution_options(yield_per=1)
                            )
                        )
            finally:
                connection.rollback()


async def test_async_route_after_a_def_dependency_is_bounded(db: Db) -> None:
    factory = sessionmaker(bind=db.engine)
    app = FastAPI()

    def get_db() -> Iterator[Session]:
        session = factory()
        try:
            yield session
        finally:
            session.close()

    # Plain defaults, not Annotated: these are local names, which FastAPI
    # cannot resolve from string annotations.
    def current_user(session: Session = Depends(get_db)) -> str:  # noqa: B008
        # Runs in the threadpool and begins the request's transaction there.
        return _show(session)

    @app.get("/route")
    async def route(
        dep: str = Depends(current_user),  # noqa: B008
        session: Session = Depends(get_db),  # noqa: B008
    ) -> dict:
        return {
            "dependency": dep,
            "body": _show(session),
            "in_txn": session.in_transaction(),
        }

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        body = (await client.get("/route")).json()
    assert body == {"dependency": "0", "body": TEST_BOUND, "in_txn": True}


async def test_one_set_per_loop_transaction_and_none_in_autocommit(
    db: Db, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[str] = []
    real = pg._set_local
    monkeypatch.setattr(pg, "_set_local", lambda c, v: (sent.append(v), real(c, v)))
    with sessionmaker(bind=db.engine)() as session:
        for _ in range(3):
            session.execute(sa.text("SELECT 1"))
        session.commit()
    assert sent == [f"'{TEST_BOUND}'"]
    sent.clear()
    with db.engine.connect().execution_options(
        isolation_level="AUTOCOMMIT"
    ) as connection:
        connection.execute(sa.text("SELECT 1"))
    assert sent == []


async def test_savepoint_control_sends_no_set(
    db: Db, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[str] = []
    real = pg._set_local
    monkeypatch.setattr(pg, "_set_local", lambda c, v: (sent.append(v), real(c, v)))
    with db.engine.connect() as connection:
        await asyncio.to_thread(_show, connection)
        # Savepoint control takes no lock: no SET for it, even on the loop
        # thread; the next ordinary statement applies the bound.
        connection.execute(sa.text("SAVEPOINT sp1"))
        connection.execute(sa.text("RELEASE SAVEPOINT sp1"))
        assert sent == []
        assert _show(connection) == TEST_BOUND
        assert sent == [f"'{TEST_BOUND}'"]
        connection.rollback()


# ------------------------------------------------------ the record's lifecycle


@pytest.mark.parametrize(
    "end", ["commit", "rollback", "close", "garbage_collected", "invalidated"]
)
async def test_a_finished_transaction_leaves_nothing_behind(db: Db, end: str) -> None:
    if end in ("commit", "rollback"):
        # The same Connection carries on without going back to the pool.
        with db.engine.connect() as connection:
            assert _show(connection) == TEST_BOUND
            connection.execute(sa.text("SAVEPOINT sp1"))
            getattr(connection, end)()
            assert not connection.info.get(pg._SAVEPOINTS_KEY)
            # Loop thread first: a stale record would skip the SET here.
            assert _show(connection) == TEST_BOUND
            connection.rollback()
            assert await asyncio.to_thread(_show, connection) == "0"
        return

    factory = sessionmaker(bind=db.engine)

    def borrow() -> int:
        session = factory()
        assert _show(session) == TEST_BOUND
        pid = _pid(session)
        session.execute(sa.text("SAVEPOINT sp1"))
        if end == "invalidated":
            session.invalidate()
        if end == "close":
            session.close()
        return pid  # garbage_collected: neither committed nor closed

    pid = borrow()
    gc.collect()  # the pool resets an abandoned connection at the DBAPI level

    def next_borrow() -> tuple[str, int]:
        with factory() as other:
            assert not other.connection().info.get(pg._SAVEPOINTS_KEY)
            return _show(other), _pid(other)

    # Loop thread first: the bound must be applied afresh, not assumed from a
    # record the previous borrower left on the connection.
    value, next_pid = next_borrow()
    assert value == TEST_BOUND
    assert (next_pid == pid) is (end != "invalidated")
    assert await asyncio.to_thread(next_borrow) == ("0", next_pid)


@pytest.mark.parametrize(
    "case", ["compiled", "text", "worker_default_reverted", "transaction_owned"]
)
async def test_savepoint_rollback_reestablishes_what_each_thread_needs(
    db: Db, case: str
) -> None:
    session = sessionmaker(bind=db.engine)()
    try:
        if case == "worker_default_reverted":
            assert _show(session) == TEST_BOUND
            savepoint = session.begin_nested()
            # The worker thread's SET DEFAULT is made inside the savepoint ...
            assert await asyncio.to_thread(_show, session) == "0"
            # ... so rolling it back brings the bound back, and the next
            # worker statement must clear it again.
            await asyncio.to_thread(savepoint.rollback)
            assert await asyncio.to_thread(_show, session) == "0"
            assert _show(session) == TEST_BOUND
            return
        if case == "transaction_owned":
            session.execute(sa.text("SET LOCAL lock_timeout = '200ms'"))
            savepoint = session.begin_nested()
            assert _show(session) == "200ms"
            savepoint.rollback()
            assert _show(session) == "200ms"
            assert await asyncio.to_thread(_show, session) == "200ms"
            return

        def open_savepoint_on_worker_thread() -> Any:
            if case == "compiled":
                savepoint = session.begin_nested()
            else:
                savepoint = None
                session.execute(sa.text("SAVEPOINT sp1"))
            # SAVEPOINT is emitted with the first statement inside it.
            assert _show(session) == "0"
            return savepoint

        assert await asyncio.to_thread(_show, session) == "0"
        # So the bound is first set inside the savepoint.
        savepoint = await asyncio.to_thread(open_savepoint_on_worker_thread)
        assert _show(session) == TEST_BOUND
        if case == "compiled":
            savepoint.rollback()
        else:
            session.execute(sa.text("ROLLBACK TO SAVEPOINT sp1"))
        # The SET LOCAL made inside the savepoint is gone with it.
        assert _show(session) == TEST_BOUND
        assert await asyncio.to_thread(_show, session) == "0"
    finally:
        session.close()


_OWN = "SET LOCAL lock_timeout = '200ms'"


def _server_value(connection: sa.Connection) -> str:
    """The value in effect, read without the engine's events seeing it."""
    cursor = connection.connection.cursor()
    try:
        cursor.execute("SHOW lock_timeout")
        return cursor.fetchone()[0]
    finally:
        cursor.close()


@pytest.mark.parametrize("refused", [False, True], ids=["accepted", "refused"])
@pytest.mark.parametrize(
    ("before", "server"),
    [("absent", "0"), ("bounded", TEST_BOUND), ("owned", "200ms"), ("unknown", "0")],
)
async def test_own_value_set_inside_a_savepoint_is_undone_with_it(
    db: Db, before: str, server: str, refused: bool
) -> None:
    with db.engine.connect() as connection:
        await asyncio.to_thread(_show, connection)
        if before == "bounded":
            _show(connection)
        elif before == "owned":
            connection.execute(sa.text(_OWN))
        elif before == "unknown":
            connection.begin_nested().rollback()
        assert (pg._read_state(connection) or "absent") == before

        savepoint = connection.begin_nested()
        if refused:
            with pytest.raises(DBAPIError):
                connection.execute(sa.text("SET LOCAL lock_timeout = 'bogus'"))
        else:
            connection.execute(sa.text("SET LOCAL lock_timeout = '100ms'"))
            assert _show(connection) == "100ms"
        savepoint.rollback()

        assert _server_value(connection) == server
        # Worker thread first: it must not inherit a bound set earlier.
        on_worker = await asyncio.to_thread(_show, connection)
        owned = before == "owned"
        assert on_worker == ("200ms" if owned else "0")
        assert _show(connection) == ("200ms" if owned else TEST_BOUND)


@pytest.mark.parametrize(
    ("statements", "expected"),
    [
        (["SAVEPOINT a", _OWN, "RELEASE a"], "200ms"),
        (
            ["SAVEPOINT a", "SAVEPOINT b", _OWN, "RELEASE b", "ROLLBACK TO a"],
            TEST_BOUND,
        ),
        (["SAVEPOINT a", _OWN, "SAVEPOINT b", "ROLLBACK TO b"], "200ms"),
        (
            ["SAVEPOINT a", _OWN, "SAVEPOINT b", "ROLLBACK TO b", "ROLLBACK TO a"],
            TEST_BOUND,
        ),
        (["SAVEPOINT a", _OWN, "ROLLBACK TO a", _OWN, "ROLLBACK TO a"], TEST_BOUND),
        # Of two savepoints with one name the newest answers ...
        (["SAVEPOINT a", _OWN, "SAVEPOINT a", "ROLLBACK TO a"], "200ms"),
        # ... until it is released, or undone with an outer savepoint.
        (
            ["SAVEPOINT a", _OWN, "SAVEPOINT a", "RELEASE a", "ROLLBACK TO a"],
            TEST_BOUND,
        ),
        (
            [
                *("SAVEPOINT a", "SAVEPOINT b", _OWN, "SAVEPOINT a"),
                *("ROLLBACK TO b", "ROLLBACK TO a"),
            ],
            TEST_BOUND,
        ),
        (['SAVEPOINT "A b"', _OWN, 'SAVEPOINT "a b"', 'ROLLBACK TO "A b"'], TEST_BOUND),
        (['SAVEPOINT "a"', _OWN, "ROLLBACK TO SAVEPOINT A;"], TEST_BOUND),
        (["SAVEPOINT savepoint", _OWN, "ROLLBACK TO savepoint"], TEST_BOUND),
        (["SAVEPOINT /* c */ a", _OWN, "ROLLBACK -- c\nWORK TO a"], TEST_BOUND),
        # The transaction is aborted, so the second SAVEPOINT makes nothing.
        (
            ["SAVEPOINT a", _OWN, "!SELECT 1/0", "!SAVEPOINT a", "ROLLBACK TO a"],
            TEST_BOUND,
        ),
        # Not seen: only the first statement of a text is classified.
        ([_OWN, "SELECT 1; SAVEPOINT a", "ROLLBACK TO a"], "200ms"),
        # A refused text that would end the transaction leaves the savepoints.
        (
            [
                *("SAVEPOINT a", "!COMMIT PREPARED 'none'", "ROLLBACK TO a"),
                *(_OWN, "ROLLBACK TO a"),
            ],
            TEST_BOUND,
        ),
        ([_OWN, "SAVEPOINT a", "!COMMIT PREPARED 'none'", "ROLLBACK TO a"], "200ms"),
    ],
    ids=[
        "release_keeps_the_value",
        "outer_rollback_after_release",
        "inner_rollback",
        "inner_then_outer_rollback",
        "same_savepoint_twice",
        "same_name_newest",
        "same_name_after_release",
        "same_name_after_outer_rollback",
        "quoted_names_differ_by_case",
        "quoted_name_equals_unquoted",
        "keyword_as_name",
        "comments_inside",
        "failed_savepoint",
        "unseen_savepoint",
        "refused_end_then_own_value",
        "refused_end_keeps_the_owner",
    ],
)
async def test_own_value_follows_the_savepoint_the_server_means(
    db: Db, statements: list[str], expected: str
) -> None:
    with db.engine.connect() as connection:
        for statement in statements:
            if statement.startswith("!"):
                with pytest.raises(DBAPIError):
                    connection.execute(sa.text(statement[1:]))
            else:
                connection.execute(sa.text(statement))
        assert _show(connection) == expected


@pytest.mark.parametrize(
    ("before", "expected"),
    # SAVEPOINT sends no SET, so nothing is in effect before the refused one.
    [("SAVEPOINT sp1", TEST_BOUND), (_OWN, "200ms")],
    ids=["nothing_set", "own_value"],
)
async def test_a_set_that_never_reached_the_server_changes_nothing(
    db: Db, before: str, expected: str
) -> None:
    with db.engine.connect() as connection:
        connection.execute(sa.text(before))
        with pytest.raises(KeyError):  # psycopg2: the parameter is missing
            connection.exec_driver_sql("SET LOCAL lock_timeout = %(v)s", {"x": 1})
        assert _show(connection) == expected


async def test_a_timeout_in_the_statement_that_sets_it_is_the_transactions_own(
    db: Db,
) -> None:
    lock = "SELECT pg_advisory_xact_lock(4242)"
    with db.engine.connect() as connection:
        assert _show(connection) == TEST_BOUND
        async with _Holder(db.engine, lock):
            with pytest.raises(OperationalError) as caught:
                connection.execute(
                    sa.text(
                        "SELECT set_config('lock_timeout', '100ms', true),"
                        " pg_advisory_xact_lock(4242)"
                    )
                )
        assert not isinstance(caught.value, EventLoopLockWaitTimeout)


@pytest.mark.parametrize(
    "statement",
    [
        ("SELECT set_config('lock_timeout', '200ms', true)", None),
        ("SELECT set_config(:name, '200ms', true)", {"name": "lock_timeout"}),
        ("SET LOCAL LOCK_TIMEOUT = '200ms'", None),
    ],
    ids=["set_config", "set_config_bound_name", "uppercase_set"],
)
async def test_lock_timeout_set_by_the_transaction_owns_it(
    db: Db, statement: Any
) -> None:
    text, params = statement
    session = sessionmaker(bind=db.engine)()
    try:
        session.execute(sa.text(text), params)
        assert _show(session) == "200ms"
        # Neither thread changes the transaction's own value.
        assert await asyncio.to_thread(_show, session) == "200ms"
        async with _Holder(db.engine):
            with pytest.raises(OperationalError) as caught:
                session.execute(sa.text("UPDATE rows SET v = 'b' WHERE id = 1"))
        assert not isinstance(caught.value, EventLoopLockWaitTimeout)
        session.rollback()
        assert _show(session) == TEST_BOUND
    finally:
        session.rollback()
        session.close()


async def test_nowait_refusal_is_not_reported_as_a_bounded_wait(db: Db) -> None:
    session = sessionmaker(bind=db.engine)()
    try:
        async with _Holder(db.engine):
            with pytest.raises(OperationalError) as caught:
                session.execute(
                    sa.text("SELECT 1 FROM rows WHERE id = 1 FOR UPDATE NOWAIT")
                )
        assert caught.value.orig.pgcode == pg.LOCK_NOT_AVAILABLE
        assert not isinstance(caught.value, EventLoopLockWaitTimeout)
    finally:
        session.rollback()
        session.close()


_KINDS = pg._Kind


def _variants(text: str) -> list[str]:
    """The same statement as callers may write it."""
    first, _, rest = text.partition(" ")
    return [
        text,
        text.lower(),
        f"{first}\n\t{rest}".replace(" ", "\t ", 1),
        f"-- a note\n{text}",
        f"/* a note\n over lines */ {text}",
        f"  \n{text} -- trailing note",
    ]


def _cases(kind: Any, *texts: str, parameters: Any = None) -> list[Any]:
    return [(v, parameters, kind) for text in texts for v in _variants(text)]


_CLASSIFICATION_CASES = [
    *_cases(
        _KINDS.SAVEPOINT_ROLLBACK,
        "ROLLBACK TO SAVEPOINT sp1",
        "ROLLBACK TRANSACTION TO SAVEPOINT sp1",
        "ROLLBACK WORK TO sp1",
    ),
    *_cases(_KINDS.SAVEPOINT_OTHER, "SAVEPOINT sp1", "RELEASE SAVEPOINT sp1"),
    *_cases(
        _KINDS.ENDS_TRANSACTION,
        "COMMIT",
        "END TRANSACTION",
        "ROLLBACK",
        "ABORT",
        "PREPARE TRANSACTION 'tx1'",
    ),
    *_cases(
        _KINDS.SETS_LOCK_TIMEOUT,
        "SET LOCAL lock_timeout = '1s'",
        "SET SESSION lock_timeout TO 0",
        "SET lock_timeout = '1s'",
        "RESET lock_timeout",
        "RESET ALL",
        "SELECT set_config('lock_timeout', '1s', true)",
    ),
    *_cases(
        _KINDS.SETS_LOCK_TIMEOUT,
        "SELECT set_config(:name, '1s', true)",
        parameters={"name": "lock_timeout"},
    ),
    # A comment between the keywords.
    ("ROLLBACK /* c */ TO SAVEPOINT sp1", None, _KINDS.SAVEPOINT_ROLLBACK),
    ("SET -- c\nLOCAL lock_timeout = '1s'", None, _KINDS.SETS_LOCK_TIMEOUT),
    # Mentioned only in a comment: not a write of lock_timeout.
    ("SET LOCAL statement_timeout = '1s' -- lock_timeout", None, _KINDS.OTHER),
    (
        "SELECT set_config('statement_timeout', '1s', true) /* lock_timeout */",
        None,
        _KINDS.OTHER,
    ),
    ("SHOW lock_timeout", None, _KINDS.OTHER),
    ("SELECT 1 -- COMMIT", None, _KINDS.OTHER),
    ("UPDATE rows SET v = 'commit' WHERE id = 1", None, _KINDS.OTHER),
    ("SELECT * FROM savepoints", None, _KINDS.OTHER),
]


@pytest.mark.parametrize(("text", "parameters", "kind"), _CLASSIFICATION_CASES)
def test_statement_classification(text: str, parameters: Any, kind: Any) -> None:
    assert pg._classify(text, parameters) is kind


def test_classification_table_covers_every_kind() -> None:
    assert {kind for _text, _parameters, kind in _CLASSIFICATION_CASES} == set(pg._Kind)


async def test_a_transaction_ended_as_text_leaves_no_bounded_record(db: Db) -> None:
    with db.engine.connect() as connection:
        assert _show(connection) == TEST_BOUND
        assert pg._read_state(connection) == pg._BOUNDED
        connection.execute(sa.text("SAVEPOINT sp1"))
        connection.execute(sa.text("/* done */ COMMIT"))
        assert not connection.info.get(pg._SAVEPOINTS_KEY)
        # The server dropped the SET LOCAL with that transaction; the record
        # must not keep claiming the bound is in effect.
        assert pg._read_state(connection) == pg._UNKNOWN
        connection.rollback()


async def test_a_session_value_on_a_worker_thread_is_not_reported_as_the_bound(
    db: Db,
) -> None:
    with db.engine.connect() as connection:
        connection.execute(sa.text("SET lock_timeout = '200ms'"))
        connection.commit()

        def wait_on_worker_thread() -> BaseException:
            with pytest.raises(OperationalError) as caught:
                connection.execute(sa.text("UPDATE rows SET v = 'b' WHERE id = 1"))
            connection.rollback()
            return caught.value

        async with _Holder(db.engine):
            error = await asyncio.to_thread(wait_on_worker_thread)
        assert error.orig.pgcode == pg.LOCK_NOT_AVAILABLE
        assert not isinstance(error, EventLoopLockWaitTimeout)
        connection.execute(sa.text("RESET lock_timeout"))
        connection.commit()


async def test_a_worker_thread_running_its_own_loop_is_bounded(db: Db) -> None:
    async def on_its_loop() -> str:
        with sessionmaker(bind=db.engine)() as session:
            return _show(session)

    assert await asyncio.to_thread(asyncio.run, on_its_loop()) == TEST_BOUND


def test_bookkeeping_leaves_a_closed_connection_alone(db: Db) -> None:
    connection = db.engine.connect()
    connection.close()
    # Reading Connection.info here would raise ResourceClosedError.
    assert pg._read_state(connection) is None
    pg._write_state(connection, pg._BOUNDED)
    pg._follow_savepoint(connection, pg._Kind.SAVEPOINT_OTHER, "SAVEPOINT sp1")
    pg._after_execute(connection, None, "COMMIT", None, None, False)


# ----------------------------------- the bound never changes an outcome itself


def _terminate(admin: sa.Engine, pid: int) -> None:
    with admin.begin() as connection:
        connection.execute(sa.text("SELECT pg_terminate_backend(:p)"), {"p": pid})
    time.sleep(0.1)


def _step(fn: Callable[[], Any]) -> str:
    try:
        fn()
        return "ok"
    except Exception as exc:  # recorded and compared, never swallowed silently
        return type(exc).__module__.split(".")[0] + "." + type(exc).__name__


@pytest.mark.parametrize(
    ("begin_on", "next_on"),
    [("thread", "thread"), ("thread", "loop"), ("loop", "loop")],
)
async def test_disconnect_mid_transaction_matches_a_plain_engine(
    db: Db, begin_on: str, next_on: str
) -> None:
    async def run_on(where: str, fn: Callable[[], Any]) -> Any:
        return await asyncio.to_thread(fn) if where == "thread" else fn()

    async def scenario(engine: sa.Engine) -> list[str]:
        session = sessionmaker(bind=engine)()
        pid = await run_on(begin_on, lambda: _pid(session))
        _terminate(db.admin, pid)
        outcome = [await run_on(next_on, lambda: _step(lambda: _show(session)))]
        outcome.append(await run_on(next_on, lambda: _step(session.rollback)))
        outcome.append(_step(session.close))
        with sessionmaker(bind=engine)() as again:
            outcome.append(_step(lambda: _show(again)))
        return outcome

    expected = await scenario(db.plain)
    assert expected[1:3] == ["ok", "ok"]
    assert await scenario(db.engine) == expected


@pytest.mark.parametrize("fails_on", ["loop", "thread"])
async def test_failed_transaction_reports_like_a_plain_engine(
    db: Db, fails_on: str
) -> None:
    async def scenario(engine: sa.Engine) -> list[str]:
        session = sessionmaker(bind=engine)()

        def fail() -> str:
            return _step(lambda: session.execute(sa.text("SELECT 1/0")))

        outcome = [await asyncio.to_thread(fail) if fails_on == "thread" else fail()]
        # The next statement, on the loop thread, meets the aborted
        # transaction; with the bound a SET runs first and must fail the same way.
        outcome.append(_step(lambda: _show(session)))
        outcome.append(_step(session.rollback))
        outcome.append(_step(lambda: _show(session)))
        outcome.append(_step(session.close))
        return outcome

    expected = await scenario(db.plain)
    assert expected[1] == "sqlalchemy.InternalError"
    assert await scenario(db.engine) == expected


def test_sqlite_engines_are_left_alone(tmp_path) -> None:
    sqlite = create_database_engine(f"sqlite:///{tmp_path / 'x.db'}")
    try:
        assert not sa.event.contains(sqlite, "do_execute", pg._do_execute)

        async def on_loop() -> int:
            with sessionmaker(bind=sqlite)() as session:
                return session.execute(sa.text("SELECT 1")).scalar_one()

        assert asyncio.run(on_loop()) == 1
    finally:
        sqlite.dispose()
