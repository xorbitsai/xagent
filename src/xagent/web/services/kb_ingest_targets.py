from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from typing import Any, cast

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from ...core.tools.core.RAG_tools.storage.file_reference import file_reference_lock
from ..models.database import release_db_connection_if_clean
from ..models.kb_ingest_target import KBIngestTarget
from .kb_reference_protection import guard_ingest_admission

logger = logging.getLogger(__name__)


def _target_query(
    db: Session,
    *,
    user_id: int,
    collection: str,
    target_path: str,
) -> Any:
    return db.query(KBIngestTarget).filter(
        KBIngestTarget.user_id == user_id,
        KBIngestTarget.collection == collection,
        KBIngestTarget.target_path == target_path,
    )


def _target_query_for_update(
    db: Session,
    *,
    user_id: int,
    collection: str,
    target_path: str,
) -> Any:
    return _target_query(
        db,
        user_id=user_id,
        collection=collection,
        target_path=target_path,
    ).with_for_update()


@guard_ingest_admission
def admit_kb_ingest_target(
    db: Session,
    *,
    user_id: int,
    collection: str,
    target_path: str,
    file_id: str,
    generation_id: str,
    job_id: str,
    file_sha256: str,
) -> KBIngestTarget:
    """Accept a new background-ingest generation for one canonical KB target.

    The UPDATE names ``deleted_at`` even when the row already reads NULL: SQLite
    ignores ``SELECT ... FOR UPDATE``, so a release can commit between this
    admission's read and its write, and an UPDATE without the column would keep
    the deletion it just wrote.
    """

    try:
        target = cast(
            KBIngestTarget | None,
            _target_query_for_update(
                db,
                user_id=user_id,
                collection=collection,
                target_path=target_path,
            ).first(),
        )
        if target is None:
            target = KBIngestTarget(
                user_id=user_id,
                collection=collection,
                target_path=target_path,
                file_id=file_id,
                latest_generation_id=generation_id,
                latest_job_id=job_id,
                latest_file_sha256=file_sha256,
                deleted_at=None,
            )
        else:
            setattr(target, "file_id", file_id)
            setattr(target, "latest_generation_id", generation_id)
            setattr(target, "latest_job_id", job_id)
            setattr(target, "latest_file_sha256", file_sha256)
            setattr(target, "deleted_at", None)
            # A same-value assignment leaves the attribute unmodified, and
            # SQLAlchemy would then leave the column out of the UPDATE.
            flag_modified(target, "deleted_at")

        db.add(target)
        db.commit()
        db.refresh(target)
        return target
    except IntegrityError:
        db.rollback()
        target = cast(
            KBIngestTarget,
            _target_query_for_update(
                db,
                user_id=user_id,
                collection=collection,
                target_path=target_path,
            ).one(),
        )
        setattr(target, "file_id", file_id)
        setattr(target, "latest_generation_id", generation_id)
        setattr(target, "latest_job_id", job_id)
        setattr(target, "latest_file_sha256", file_sha256)
        setattr(target, "deleted_at", None)
        flag_modified(target, "deleted_at")
        db.add(target)
        db.commit()
        db.refresh(target)
        return target


def is_latest_kb_ingest_generation(
    db: Session,
    *,
    user_id: int,
    collection: str,
    target_path: str,
    generation_id: str | None,
) -> bool:
    """Whether ``generation_id`` still owns the target, read under its lock.

    The ``SELECT ... FOR UPDATE`` holds only where the database has row locks,
    and the transaction the answer was read under ends with it: a caller that
    acts on the answer needs :func:`hold_kb_ingest_generation` instead.
    """
    if not generation_id:
        return False

    target = cast(
        KBIngestTarget | None,
        _target_query_for_update(
            db,
            user_id=user_id,
            collection=collection,
            target_path=target_path,
        ).first(),
    )
    return (
        target is not None
        and target.deleted_at is None
        and str(target.latest_generation_id) == generation_id
    )


@contextmanager
def _hold_admission_fence(file_id: str) -> Iterator[bool]:
    """Hold this path's admission lock for the block, or answer that it is taken.

    ``guard_ingest_admission`` holds that lock around a whole admission -- the
    target read, the generation change and the commit -- so holding it here puts
    this block between two admissions of the same file rather than between one
    admission's read and its commit. It is a filesystem lock under the shared
    LanceDB directory, so it also holds off other processes.

    A lock another process keeps past its 15 s timeout answers False instead of
    waiting for it. So does a lock directory or a lock file that cannot be
    opened (``EACCES``, ``EMFILE``, a read-only mount): a caller that could not
    take the fence must not act on an answer it would need the fence for.
    """
    stack = ExitStack()
    try:
        stack.enter_context(file_reference_lock([file_id]))
    except OSError:
        logger.warning(
            "Could not take the file lock that fences admissions off the KB "
            "ingest target of %s: it timed out, or its directory or lock file "
            "could not be opened; not reading whether this run still owns it",
            file_id,
            exc_info=True,
        )
        yield False
        return
    try:
        yield True
    finally:
        stack.close()


@contextmanager
def hold_kb_ingest_generation(
    db: Session,
    *,
    user_id: int,
    collection: str,
    target_path: str,
    generation_id: str | None,
    file_id: str | None,
) -> Iterator[bool]:
    """Answer whether this generation owns the target, holding admission off.

    ``is_latest_kb_ingest_generation`` is enough for a caller that only reads
    the answer. A caller that *acts* on it -- removing what the generation
    stored -- cannot use it: an admission takes the same barrier, so an answer
    that stops being true before the caller's write lands removes what the
    newer upload now holds. Keeping the barrier until the block exits makes the
    check and that write one step with respect to admission.

    The barrier is the target's row lock where the database has one. SQLite
    ignores ``SELECT ... FOR UPDATE``, so there the barrier is the admission
    lock of this path's file (``_hold_admission_fence``): the document id is
    derived from ``file_id``, so an upload that shares the row this block acts
    on shares this ``file_id`` and admits under the same lock -- one that was
    given a new ``file_id``, as a cleanup claim gives it, also lands on a
    different row. That is why the block only needs to read the target: no
    admission under this lock can be half-committed while it holds it. That
    read's transaction is ended before the block starts, so the deletes the
    caller runs inside it hold no SQLite write lock: one slow vector-store
    delete no longer stops every other writer in the application. A newer
    upload that reuses this ``file_id`` waits for the block instead, and is
    refused as busy past the lock's 15 s timeout; on SQLite the lock is the
    file's, so an upload given a new ``file_id`` does not queue behind it.

    ``file_id`` is only the file lock's key: the row lock names the target by
    who owns it and where it is, so a payload that names no file id keeps its
    fence where the database has row locks, and answers False only on SQLite,
    where there is no lock to take.

    Without a barrier the block yields False rather than the unread answer: a
    caller that could not fence admissions off must not act on an answer it
    would need the fence for.
    """
    if db.get_bind().dialect.name != "sqlite":
        try:
            yield is_latest_kb_ingest_generation(
                db,
                user_id=user_id,
                collection=collection,
                target_path=target_path,
                generation_id=generation_id,
            )
        finally:
            db.rollback()
        return

    if not file_id or not release_db_connection_if_clean(db):
        yield False
        return

    with _hold_admission_fence(file_id) as held:
        if not held:
            yield False
            return
        try:
            current = is_latest_kb_ingest_generation(
                db,
                user_id=user_id,
                collection=collection,
                target_path=target_path,
                generation_id=generation_id,
            )
        finally:
            db.rollback()
        yield current


def release_kb_ingest_target_generation(
    db: Session,
    *,
    user_id: int,
    collection: str,
    target_path: str,
    generation_id: str | None,
) -> bool:
    """Delete the target if ``generation_id`` still owns it; answer whether it did.

    One conditional write, not a read and then a write by primary key: SQLite
    ignores ``SELECT ... FOR UPDATE``, so a release that reads that it owns the
    target and then writes can delete a generation an admission set in between.
    ``deleted_at`` is only written where the row still holds ``generation_id``,
    and an admission writes ``deleted_at`` itself, so either order ends with the
    newer generation and no deletion. Row locks serialize the writes instead,
    and the waiting UPDATE re-evaluates its WHERE against the committed row.
    """
    if not generation_id:
        return False

    affected = (
        _target_query(
            db,
            user_id=user_id,
            collection=collection,
            target_path=target_path,
        )
        .filter(KBIngestTarget.latest_generation_id == generation_id)
        .update(
            {KBIngestTarget.deleted_at: datetime.now(timezone.utc)},
            synchronize_session=False,
        )
    )
    db.commit()
    return bool(affected)


def tombstone_kb_ingest_target(
    db: Session,
    *,
    user_id: int,
    collection: str,
    target_path: str,
    file_id: str | None = None,
    commit: bool = True,
) -> KBIngestTarget:
    target = cast(
        KBIngestTarget | None,
        _target_query_for_update(
            db,
            user_id=user_id,
            collection=collection,
            target_path=target_path,
        ).first(),
    )
    if target is None:
        target = KBIngestTarget(
            user_id=user_id,
            collection=collection,
            target_path=target_path,
            file_id=file_id or str(uuid.uuid4()),
            latest_generation_id=str(uuid.uuid4()),
            latest_job_id=None,
            latest_file_sha256="",
        )
    else:
        if file_id:
            setattr(target, "file_id", file_id)
        setattr(target, "latest_generation_id", str(uuid.uuid4()))
        setattr(target, "latest_job_id", None)

    setattr(target, "deleted_at", datetime.now(timezone.utc))
    db.add(target)
    if commit:
        db.commit()
        db.refresh(target)
    return target


def tombstone_kb_ingest_targets_for_collection(
    db: Session,
    *,
    user_id: int,
    collection: str,
) -> int:
    targets = cast(
        list[KBIngestTarget],
        (
            db.query(KBIngestTarget)
            .filter(
                KBIngestTarget.user_id == user_id,
                KBIngestTarget.collection == collection,
            )
            .with_for_update()
            .all()
        ),
    )
    if not targets:
        return 0

    now = datetime.now(timezone.utc)
    for target in targets:
        setattr(target, "latest_generation_id", str(uuid.uuid4()))
        setattr(target, "latest_job_id", None)
        setattr(target, "deleted_at", now)
        db.add(target)
    db.commit()
    return len(targets)
