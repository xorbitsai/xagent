"""The generation fence of a KB ingest target, on both kinds of database.

On a database with row locks the fence is ``SELECT ... FOR UPDATE`` on the
target's row, kept open for the whole block. SQLite has no row locks, so there
it is the admission lock of the path's file, and the ownership read's
transaction ends before the block starts.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import event
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session

from xagent.web.models.kb_ingest_target import KBIngestTarget
from xagent.web.services import kb_ingest_targets as targets

FILE_ID = "10101010-1010-4010-8010-101010101010"
GENERATION = "11111111-1111-4111-8111-111111111111"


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
        assert executed[0].whereclause is not None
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
