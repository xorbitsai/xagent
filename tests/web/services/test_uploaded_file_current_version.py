"""``current_uploaded_file_version`` re-reads a row only while it is unchanged."""

from typing import Iterator
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Query, Session, sessionmaker

from xagent.web.models.database import Base
from xagent.web.models.uploaded_file import UploadedFile
from xagent.web.models.user import User
from xagent.web.services.uploaded_file_store import (
    current_uploaded_file_version,
    snapshot_uploaded_file_version,
)


@pytest.fixture
def db() -> Iterator[Session]:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    user = User(username="owner", password_hash="hash", is_admin=False)
    session.add(user)
    session.commit()
    yield session
    session.close()


def _row(db: Session, *, file_id: str = "file-1", checksum: str = "c1") -> UploadedFile:
    owner = db.query(User).one()
    record = UploadedFile(
        file_id=file_id,
        user_id=int(owner.id),
        filename=f"{file_id}.md",
        storage_path=f"/tmp/{file_id}.md",
        checksum=checksum,
        storage_status="available",
        file_size=3,
    )
    db.add(record)
    db.commit()
    return record


def test_unchanged_row_is_returned(db: Session) -> None:
    record = _row(db)
    snapshot = snapshot_uploaded_file_version(record)

    found = current_uploaded_file_version(db, snapshot)

    assert found is not None and found.file_id == "file-1"


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("checksum", "c2"),
        ("file_size", 99),
        ("storage_status", "compensating"),
        ("storage_path", "/tmp/moved.md"),
        ("etag", "new-etag"),
    ],
)
def test_changed_row_is_not_returned(db: Session, column: str, value: object) -> None:
    record = _row(db)
    snapshot = snapshot_uploaded_file_version(record)
    db.query(UploadedFile).filter(UploadedFile.id == record.id).update(
        {column: value}, synchronize_session=False
    )
    db.commit()

    assert current_uploaded_file_version(db, snapshot) is None


def test_deleted_row_is_not_returned(db: Session) -> None:
    record = _row(db)
    snapshot = snapshot_uploaded_file_version(record)
    db.delete(record)
    db.commit()

    assert current_uploaded_file_version(db, snapshot) is None


@pytest.mark.parametrize("for_update", [False, True])
def test_row_lock_is_requested_only_on_demand(db: Session, for_update: bool) -> None:
    record = _row(db)
    snapshot = snapshot_uploaded_file_version(record)

    with patch.object(
        Query, "with_for_update", autospec=True, side_effect=Query.with_for_update
    ) as locking:
        found = current_uploaded_file_version(db, snapshot, for_update=for_update)

    assert found is not None
    assert locking.call_count == (1 if for_update else 0)


def test_lookup_does_not_commit(db: Session) -> None:
    record = _row(db)
    snapshot = snapshot_uploaded_file_version(record)
    _row(db, file_id="file-2")
    db.add(
        UploadedFile(
            file_id="file-3",
            user_id=int(record.user_id),
            filename="file-3.md",
            storage_path="/tmp/file-3.md",
            storage_status="available",
            file_size=1,
        )
    )

    current_uploaded_file_version(db, snapshot)
    db.rollback()

    assert db.query(UploadedFile).filter_by(file_id="file-3").first() is None
