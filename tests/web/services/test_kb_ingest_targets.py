"""The generation fence of a KB ingest target, on both kinds of database.

On a database with row locks the fence is ``SELECT ... FOR UPDATE`` on the
target's row, kept open for the whole block. SQLite has no row locks, so there
it is the admission lock of the path's file, and the ownership read's
transaction ends before the block starts.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import event
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session
from sqlalchemy.sql import operators
from sqlalchemy.sql.elements import BooleanClauseList

from xagent.web.models.kb_ingest_target import KBIngestTarget
from xagent.web.services import kb_ingest_targets as targets

FILE_ID = "10101010-1010-4010-8010-101010101010"
GENERATION = "11111111-1111-4111-8111-111111111111"
NEWER_GENERATION = "22222222-2222-4222-8222-222222222222"


@pytest.fixture
def db(tmp_path: Path) -> Iterator[Session]:
    from xagent.web.models.database import get_session_local, init_db

    init_db(f"sqlite:///{tmp_path / 'kb-ingest-targets.db'}")
    session = get_session_local()()
    try:
        yield session
    finally:
        session.close()


def _store_target(
    db: Session, *, generation_id: str, deleted_at: datetime | None = None
) -> None:
    from xagent.web.models.user import User

    if db.get(User, 1) is None:
        db.add(User(id=1, username="kb-fence", password_hash="x"))
        db.add(User(id=2, username="kb-fence-2", password_hash="x"))
        db.commit()
    db.add(
        KBIngestTarget(
            user_id=1,
            collection="kb",
            target_path="doc.pdf",
            file_id=FILE_ID,
            latest_generation_id=generation_id,
            latest_job_id=None,
            latest_file_sha256="0" * 64,
            deleted_at=deleted_at,
        )
    )
    db.commit()


def _hold(db: Session, generation_id: str | None = GENERATION):
    return targets.hold_kb_ingest_generation(
        db,
        user_id=1,
        collection="kb",
        target_path="doc.pdf",
        generation_id=generation_id,
        file_id=FILE_ID,
    )


def _pretend_the_database_has_row_locks(
    db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(db.get_bind().dialect, "name", "postgresql")


class TestTheRowLockPath:
    """What a database with row locks gets from the fence."""

    def test_it_takes_the_row_lock_and_no_file_lock(
        self, db: Session, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _store_target(db, generation_id=GENERATION)
        _pretend_the_database_has_row_locks(db, monkeypatch)
        file_locks: list[list[str]] = []

        @contextmanager
        def record_file_lock(file_ids):
            file_locks.append(list(file_ids))
            yield

        monkeypatch.setattr(targets, "file_reference_lock", record_file_lock)

        with _hold(db) as current:
            assert current is True

        # The row lock is the fence here, so the path's admission lock is never
        # taken.
        assert file_locks == []

    def test_the_ownership_read_asks_for_the_row_lock(
        self, db: Session, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The hold's own read is what takes the lock, not just a helper.

        SQLite drops the clause when it compiles, so this asserts on the ORM
        statement the hold executed, compiled as PostgreSQL would. The three
        columns are in the projection too, so only their equality conditions --
        with the values the hold was asked for -- show that the read is
        filtered at all.
        """
        _store_target(db, generation_id=GENERATION)
        _pretend_the_database_has_row_locks(db, monkeypatch)
        executed: list[Any] = []

        def record(orm_execute_state: Any) -> None:
            executed.append(orm_execute_state.statement)

        event.listen(db, "do_orm_execute", record)

        with _hold(db) as current:
            assert current is True

        assert len(executed) == 1
        dialect = postgresql.dialect()
        assert "FOR UPDATE" in str(executed[0].compile(dialect=dialect))
        where_clause = executed[0].whereclause
        assert isinstance(where_clause, BooleanClauseList)
        # The three equalities are joined with AND: an OR would match every
        # other target the three columns could name.
        assert where_clause.operator is operators.and_
        assert len(where_clause.clauses) == 3
        where = str(
            executed[0].whereclause.compile(
                dialect=dialect, compile_kwargs={"literal_binds": True}
            )
        )
        assert "kb_ingest_targets.user_id = 1" in where
        assert "kb_ingest_targets.collection = 'kb'" in where
        assert "kb_ingest_targets.target_path = 'doc.pdf'" in where

    def test_the_transaction_stays_open_for_the_block(
        self, db: Session, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _store_target(db, generation_id=GENERATION)
        _pretend_the_database_has_row_locks(db, monkeypatch)

        with _hold(db) as current:
            assert current is True
            # The row lock lives as long as the transaction that took it.
            assert db.in_transaction()

        assert not db.in_transaction()

    def test_a_failing_block_still_rolls_back(
        self, db: Session, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _store_target(db, generation_id=GENERATION)
        _pretend_the_database_has_row_locks(db, monkeypatch)

        with pytest.raises(RuntimeError):
            with _hold(db):
                db.add(
                    KBIngestTarget(
                        user_id=2,
                        collection="kb",
                        target_path="other.pdf",
                        file_id="another-file",
                        latest_generation_id=GENERATION,
                        latest_job_id=None,
                        latest_file_sha256="0" * 64,
                    )
                )
                raise RuntimeError("stop the block")

        assert not db.in_transaction()
        assert db.query(KBIngestTarget).count() == 1


class TestTheOwnershipAnswer:
    """Both kinds of fence answer the same question about the row."""

    @pytest.mark.parametrize(
        ("stored", "deleted", "asked", "expected"),
        [
            pytest.param(GENERATION, False, GENERATION, True, id="latest"),
            pytest.param(
                "22222222-2222-4222-8222-222222222222",
                False,
                GENERATION,
                False,
                id="a-newer-generation",
            ),
            pytest.param(GENERATION, True, GENERATION, False, id="the-target-is-gone"),
            pytest.param(GENERATION, False, None, False, id="no-generation-asked"),
        ],
    )
    @pytest.mark.parametrize("row_locks", [True, False], ids=["row-lock", "file-lock"])
    def test_it_answers_whether_this_generation_owns_the_target(
        self,
        db: Session,
        monkeypatch: pytest.MonkeyPatch,
        row_locks: bool,
        stored: str,
        deleted: bool,
        asked: str | None,
        expected: bool,
    ) -> None:
        _store_target(
            db,
            generation_id=stored,
            deleted_at=datetime.now(timezone.utc) if deleted else None,
        )
        if row_locks:
            _pretend_the_database_has_row_locks(db, monkeypatch)

        with _hold(db, asked) as current:
            assert current is expected


class TestTheFileLockPath:
    """What SQLite gets from the fence, as the contrast to the row lock."""

    def test_it_takes_the_admission_lock_and_ends_the_read(
        self, db: Session, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _store_target(db, generation_id=GENERATION)
        real_lock = targets.file_reference_lock
        file_locks: list[list[str]] = []

        @contextmanager
        def record_file_lock(file_ids):
            file_locks.append(list(file_ids))
            with real_lock(file_ids):
                yield

        monkeypatch.setattr(targets, "file_reference_lock", record_file_lock)

        with _hold(db) as current:
            assert current is True
            # Held while the block runs...
            assert file_locks == [[FILE_ID]]
            # ...and the ownership read's transaction is already over, so the
            # block's deletes hold no database lock.
            assert not db.in_transaction()

        assert not db.in_transaction()

    def test_a_lock_it_cannot_take_answers_false(
        self, db: Session, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from filelock import Timeout

        _store_target(db, generation_id=GENERATION)

        def another_process_holds_it(*_args, **_kwargs):
            raise Timeout("kb-ingest.lock")

        monkeypatch.setattr(targets, "file_reference_lock", another_process_holds_it)

        with _hold(db) as current:
            assert current is False

    def test_an_unreadable_target_ends_the_transaction(
        self, db: Session, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def unreadable(*_args, **_kwargs):
            raise RuntimeError("the target cannot be read")

        monkeypatch.setattr(targets, "is_latest_kb_ingest_generation", unreadable)

        with pytest.raises(RuntimeError):
            with _hold(db):
                pass

        assert not db.in_transaction()


class TestAReleaseThatRunsIntoAnAdmission:
    """The two writers of one target row, in both commit orders.

    SQLite has no row lock, so nothing but their commit order separates a
    release from an admission of the same target. Each runs in its own thread
    and the test fixes that order with ``before_cursor_execute``: the release
    writes either between the admission's read and its write, or after the
    admission commits. Whatever the order, the row left behind is the newer
    generation, undeleted.
    """

    @pytest.mark.parametrize(
        "release_first", [True, False], ids=["release-first", "admission-first"]
    )
    def test_the_newer_generation_is_left_undeleted(
        self,
        db: Session,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        release_first: bool,
    ) -> None:
        from xagent.web.models.background_job import BackgroundJobType
        from xagent.web.models.database import get_session_local
        from xagent.web.services.background_jobs import create_background_job

        monkeypatch.setenv("LANCEDB_DIR", str(tmp_path / "lance"))
        target = dict(user_id=1, collection="kb", target_path="doc.pdf")
        _store_target(db, generation_id=GENERATION)
        newer_job = create_background_job(
            db,
            user_id=1,
            job_type=BackgroundJobType.KB_INGEST_DOCUMENT,
            payload={"collection": "kb"},
        )
        SessionLocal = get_session_local()

        release_done = threading.Event()
        admission_read = threading.Event()
        admission_done = threading.Event()
        released: list[bool] = []
        errors: list[BaseException] = []

        def release_the_target() -> None:
            try:
                with SessionLocal() as session:
                    released.append(
                        targets.release_kb_ingest_target_generation(
                            session, generation_id=GENERATION, **target
                        )
                    )
            except BaseException as exc:  # noqa: BLE001 - reported to the test
                errors.append(exc)
            finally:
                release_done.set()

        def admit_the_newer_target() -> None:
            try:
                with SessionLocal() as session:
                    targets.admit_kb_ingest_target(
                        session,
                        generation_id=NEWER_GENERATION,
                        job_id=str(newer_job.id),
                        file_id=FILE_ID,
                        file_sha256="1" * 64,
                        **target,
                    )
            except BaseException as exc:  # noqa: BLE001 - reported to the test
                errors.append(exc)
            finally:
                admission_done.set()

        release_thread = threading.Thread(
            target=release_the_target, name="release", daemon=True
        )
        admission_thread = threading.Thread(
            target=admit_the_newer_target, name="admission", daemon=True
        )

        def before_cursor_execute(
            _conn: Any,
            _cursor: Any,
            statement: str,
            _parameters: Any,
            _context: Any,
            _executemany: Any,
        ) -> None:
            if not statement.startswith("UPDATE kb_ingest_targets"):
                return
            if threading.current_thread() is release_thread and release_first:
                # The admission has read the row, and not written it yet.
                assert admission_read.wait(30)
            elif threading.current_thread() is release_thread:
                # The admission's generation is committed before this write.
                assert admission_done.wait(30)
            elif threading.current_thread() is admission_thread and release_first:
                # The release commits between this admission's read and write.
                assert release_done.wait(30)

        def after_cursor_execute(
            _conn: Any,
            _cursor: Any,
            statement: str,
            _parameters: Any,
            _context: Any,
            _executemany: Any,
        ) -> None:
            if (
                statement.startswith("SELECT")
                and "kb_ingest_targets" in statement
                and threading.current_thread() is admission_thread
            ):
                admission_read.set()

        engine = db.get_bind()
        event.listen(engine, "before_cursor_execute", before_cursor_execute)
        event.listen(engine, "after_cursor_execute", after_cursor_execute)
        try:
            release_thread.start()
            admission_thread.start()
            release_thread.join(timeout=30)
            admission_thread.join(timeout=30)
        finally:
            event.remove(engine, "before_cursor_execute", before_cursor_execute)
            event.remove(engine, "after_cursor_execute", after_cursor_execute)

        assert not release_thread.is_alive()
        assert not admission_thread.is_alive()
        assert not errors, errors
        # The release only writes where its own generation still holds the row.
        assert released == [release_first]

        db.expire_all()
        row = db.query(KBIngestTarget).filter_by(**target).one()
        assert str(row.latest_generation_id) == NEWER_GENERATION
        assert row.deleted_at is None
