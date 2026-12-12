"""Record versions of a personal skill's files.

:func:`record_skill_version` is the single writer of ``skill_versions``,
``skill_version_files`` and ``skill_blobs``. Every function that changes a
personal skill calls it in its own transaction:

- before changing an existing skill, with kind ``untracked`` and
  :data:`BASELINE_ACTOR`: the files as they are now are recorded as
  ``initial`` when the skill has no version yet, or as ``untracked`` when
  they differ from its newest version (they were changed without being
  recorded);
- before committing, with the kind of the change (``create`` for a new
  skill, flushed so it has an id; ``save`` for an edit; ``import`` for a
  skill the importer wrote; ``restore`` for files written back from an
  earlier version).

Deleting a skill records nothing here: the database deletes its history
with it (``ON DELETE CASCADE``).

Never commits or rolls back. Callers must not await between the call and the
end of their transaction: the skill row stays locked until then.

The history endpoints read versions with :func:`version_page`,
:func:`get_skill_version` and :func:`version_files`; finding the caller's
skill and restoring are in ``skill_management``.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import Integer, and_, exists, insert, literal, select, text
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session
from sqlalchemy.sql import func

from ..models.skill import UserSkill, UserSkillFile
from ..models.skill_version import SkillBlob, SkillVersion, SkillVersionFile
from .agent_versions import ConfigActor

SKILL_VERSION_KINDS: frozenset[str] = frozenset(
    {"initial", "create", "save", "untracked", "import", "restore"}
)
BASELINE_ACTOR = ConfigActor.system("baseline")

_SKILLS = UserSkill.__table__
_FILES = UserSkillFile.__table__
_BLOBS = SkillBlob.__table__
_VERSIONS = SkillVersion.__table__
_VERSION_FILES = SkillVersionFile.__table__
_BLOB_COLUMNS = ["skill_id", "sha256", "size_bytes", "content"]


def _lock_skill(
    db: Session, skill_id: int, *, for_delete: bool = False
) -> tuple[int, str] | None:
    """Lock the skill row; its owner and name, or ``None`` if not found.

    SQLite ignores ``FOR UPDATE``; a no-op write takes its database write lock
    instead (raw SQL, so ``updated_at``'s ``onupdate`` does not fire).
    PostgreSQL takes ``FOR NO KEY UPDATE``, which serializes writers of the
    row without blocking the inserts below that reference it. ``for_delete``
    takes plain ``FOR UPDATE`` instead, the lock the ``DELETE`` takes anyway,
    so rows that would reference the skill are not inserted until the
    deletion ends. The lock is held until the session's transaction ends,
    also when ``None`` is returned.
    """
    query = select(_SKILLS.c.user_id, _SKILLS.c.name).where(_SKILLS.c.id == skill_id)
    if db.get_bind().dialect.name == "sqlite":
        db.execute(
            text("UPDATE user_skills SET id = id WHERE id = :skill_id"),
            {"skill_id": skill_id},
        )
    else:
        query = query.with_for_update(key_share=not for_delete)
    row = db.execute(query).first()
    return None if row is None else (int(row.user_id), str(row.name))


def _copy_missing_blobs(db: Session, skill_id: int) -> None:
    """Copy the skill's file contents not yet in ``skill_blobs``, in the database.

    Only contents whose ``sha256`` the skill has no blob for are selected, so
    contents an earlier version stored are not read again. Files with the same
    ``sha256`` share one blob. The conflict clause only covers a blob inserted
    concurrently; the caller holds the skill's lock, so none is expected.
    """
    files = _FILES
    stored = exists().where(
        _BLOBS.c.skill_id == skill_id, _BLOBS.c.sha256 == files.c.sha256
    )
    statement: Any
    if db.get_bind().dialect.name == "postgresql":
        source = (
            select(
                literal(skill_id, Integer),
                files.c.sha256,
                files.c.size_bytes,
                files.c.content,
            )
            .where(files.c.skill_id == skill_id, ~stored)
            .distinct(files.c.sha256)
            .order_by(files.c.sha256, files.c.id)
        )
        statement = postgresql_insert(_BLOBS)
    else:
        # SQLite needs the WHERE clause for an upsert on INSERT ... SELECT.
        source = (
            select(
                literal(skill_id, Integer),
                files.c.sha256,
                func.min(files.c.size_bytes),
                func.min(files.c.content),
            )
            .where(files.c.skill_id == skill_id, ~stored)
            .group_by(files.c.sha256)
        )
        statement = sqlite_insert(_BLOBS)
    db.execute(
        statement.from_select(_BLOB_COLUMNS, source).on_conflict_do_nothing(
            index_elements=["skill_id", "sha256"]
        )
    )


def record_skill_version(
    db: Session, *, skill_id: int, actor: ConfigActor, kind: str
) -> int | None:
    """Record the skill's files as a new version when they changed.

    In order: flush the session; lock the skill row (``_lock_skill``), and
    return ``None`` when it does not exist; compare the ``path`` and
    ``sha256`` of its ``user_skill_files`` with the files of its newest
    version. When they are equal, nothing is written and the newest version
    number is returned. Otherwise the missing contents are copied into
    ``skill_blobs`` (``_copy_missing_blobs``) and a version of ``kind``
    attributed to ``actor`` is inserted with its files; its number is
    returned. ``untracked`` on a skill with no version records ``initial``.

    Any exception propagates; the caller rolls back.
    """
    if kind not in SKILL_VERSION_KINDS:
        raise ValueError(f"Unsupported skill version kind: {kind}")
    skill_id = int(skill_id)
    db.flush()
    with db.no_autoflush:
        skill = _lock_skill(db, skill_id)
        if skill is None:
            return None
        user_id, skill_name = skill
        current: dict[str, str] = {
            row.path: row.sha256
            for row in db.execute(
                select(_FILES.c.path, _FILES.c.sha256).where(
                    _FILES.c.skill_id == skill_id
                )
            )
        }
        latest = db.execute(
            select(_VERSIONS.c.id, _VERSIONS.c.version_no)
            .where(_VERSIONS.c.skill_id == skill_id)
            .order_by(_VERSIONS.c.version_no.desc())
            .limit(1)
        ).first()
        if latest is None:
            version_no = 1
            if kind == "untracked":
                kind = "initial"
        else:
            recorded: dict[str, str] = {
                row.path: row.sha256
                for row in db.execute(
                    select(_VERSION_FILES.c.path, _BLOBS.c.sha256)
                    .join(_BLOBS, _BLOBS.c.id == _VERSION_FILES.c.blob_id)
                    .where(_VERSION_FILES.c.skill_version_id == latest.id)
                )
            }
            if recorded == current:
                return int(latest.version_no)
            version_no = int(latest.version_no) + 1

        _copy_missing_blobs(db, skill_id)
        inserted: Any = db.execute(
            insert(_VERSIONS).values(
                skill_id=skill_id,
                user_id=user_id,
                skill_name=skill_name,
                version_no=version_no,
                kind=kind,
                actor_kind=actor.kind,
                actor_user_id=actor.user_id,
                actor_key_prefix=actor.key_prefix,
                actor_source=actor.entry_point,
            )
        )
        version_id = int(inserted.inserted_primary_key[0])
        db.execute(
            insert(_VERSION_FILES).from_select(
                ["skill_version_id", "path", "blob_id"],
                select(literal(version_id, Integer), _FILES.c.path, _BLOBS.c.id)
                .select_from(
                    _FILES.join(
                        _BLOBS,
                        and_(
                            _BLOBS.c.skill_id == _FILES.c.skill_id,
                            _BLOBS.c.sha256 == _FILES.c.sha256,
                        ),
                    )
                )
                .where(_FILES.c.skill_id == skill_id),
            )
        )
    return version_no


# -- reading versions ---------------------------------------------------------

_VERSION_SUMMARY_COLUMNS = (
    _VERSIONS.c.id,
    _VERSIONS.c.version_no,
    _VERSIONS.c.kind,
    _VERSIONS.c.created_at,
    _VERSIONS.c.actor_kind,
    _VERSIONS.c.actor_user_id,
    _VERSIONS.c.actor_source,
)


def current_version_no(db: Session, skill_id: int) -> int:
    """The skill's largest ``version_no``, or 0 when it has no versions."""
    value = db.execute(
        select(func.max(_VERSIONS.c.version_no)).where(
            _VERSIONS.c.skill_id == int(skill_id)
        )
    ).scalar()
    return int(value) if value is not None else 0


def _file_hashes(db: Session, version_ids: list[int]) -> dict[int, dict[str, str]]:
    """``path -> sha256`` of the files of each version in ``version_ids``."""
    hashes: dict[int, dict[str, str]] = {version_id: {} for version_id in version_ids}
    if not version_ids:
        return hashes
    for row in db.execute(
        select(
            _VERSION_FILES.c.skill_version_id, _VERSION_FILES.c.path, _BLOBS.c.sha256
        )
        .join(_BLOBS, _BLOBS.c.id == _VERSION_FILES.c.blob_id)
        .where(_VERSION_FILES.c.skill_version_id.in_(version_ids))
    ):
        hashes[int(row.skill_version_id)][str(row.path)] = str(row.sha256)
    return hashes


def changed_files(
    previous: dict[str, str] | None, current: dict[str, str]
) -> dict[str, list[str]]:
    """Paths added, removed and modified since ``previous``, each sorted.

    A version with no earlier version has nothing to compare against and
    lists none.
    """
    if previous is None:
        return {"added": [], "removed": [], "modified": []}
    return {
        "added": sorted(set(current) - set(previous)),
        "removed": sorted(set(previous) - set(current)),
        "modified": sorted(
            path
            for path in set(current) & set(previous)
            if current[path] != previous[path]
        ),
    }


def _summary(row: Any, files: dict[str, list[str]]) -> dict[str, Any]:
    return {
        "version_no": int(row.version_no),
        "kind": row.kind,
        "created_at": row.created_at,
        "actor_kind": row.actor_kind,
        "actor_user_id": row.actor_user_id,
        "actor_source": row.actor_source,
        "changed_files": files,
    }


def _versions_from(
    db: Session, skill_id: int, *, newest: int | None, limit: int, offset: int = 0
) -> list[Any]:
    query = select(*_VERSION_SUMMARY_COLUMNS).where(
        _VERSIONS.c.skill_id == int(skill_id)
    )
    if newest is not None:
        query = query.where(_VERSIONS.c.version_no <= int(newest))
    return list(
        db.execute(
            query.order_by(_VERSIONS.c.version_no.desc()).limit(limit).offset(offset)
        )
    )


def _summaries(rows: list[Any], count: int, db: Session) -> list[dict[str, Any]]:
    """The first ``count`` of ``rows`` (newest first), each against the next one."""
    hashes = _file_hashes(db, [int(row.id) for row in rows])
    items = []
    for index, row in enumerate(rows[:count]):
        older = rows[index + 1] if index + 1 < len(rows) else None
        items.append(
            _summary(
                row,
                changed_files(
                    hashes[int(older.id)] if older is not None else None,
                    hashes[int(row.id)],
                ),
            )
        )
    return items


def list_skill_versions(
    db: Session, skill_id: int, *, page: int, size: int
) -> list[dict[str, Any]]:
    """Versions of one skill, newest first, without their files.

    Each item carries ``changed_files`` against the next older version. One
    row beyond the page is read so the page's oldest item has its
    predecessor; the oldest version of the skill lists none.
    """
    rows = _versions_from(
        db, skill_id, newest=None, limit=size + 1, offset=(page - 1) * size
    )
    return _summaries(rows, size, db)


def version_page(db: Session, skill_id: int, *, page: int, size: int) -> dict[str, Any]:
    """``{"current_version_no", "items"}`` for the history list endpoints.

    The first page's newest item is the current version, so it is not read
    separately; the two then cannot disagree.
    """
    items = list_skill_versions(db, skill_id, page=page, size=size)
    if page == 1:
        current = items[0]["version_no"] if items else 0
    else:
        current = current_version_no(db, skill_id)
    return {"current_version_no": current, "items": items}


def _text_or_none(content: bytes) -> str | None:
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return None


def version_files(
    db: Session, skill_id: int, version_no: int
) -> dict[str, bytes] | None:
    """The files of version ``version_no`` of one skill, or ``None`` when absent."""
    version_id = db.execute(
        select(_VERSIONS.c.id).where(
            _VERSIONS.c.skill_id == int(skill_id),
            _VERSIONS.c.version_no == int(version_no),
        )
    ).scalar()
    if version_id is None:
        return None
    return {
        str(row.path): bytes(row.content)
        for row in db.execute(
            select(_VERSION_FILES.c.path, _BLOBS.c.content)
            .join(_BLOBS, _BLOBS.c.id == _VERSION_FILES.c.blob_id)
            .where(_VERSION_FILES.c.skill_version_id == int(version_id))
        )
    }


def get_skill_version(
    db: Session, skill_id: int, version_no: int
) -> dict[str, Any] | None:
    """Version ``version_no`` of one skill with its files, or ``None``.

    Each file has its path, size and ``sha256``, and its text when it decodes
    as UTF-8 (``content`` is ``None`` otherwise). ``changed_files`` is
    computed as in :func:`list_skill_versions`.
    """
    rows = _versions_from(db, skill_id, newest=version_no, limit=2)
    if not rows or int(rows[0].version_no) != int(version_no):
        return None
    [item] = _summaries(rows, 1, db)
    # Sorted here rather than by the database, whose collation may not order
    # by code point.
    item["files"] = sorted(
        (
            {
                "path": str(row.path),
                "size_bytes": int(row.size_bytes),
                "sha256": str(row.sha256),
                "content": _text_or_none(bytes(row.content)),
            }
            for row in db.execute(
                select(
                    _VERSION_FILES.c.path,
                    _BLOBS.c.size_bytes,
                    _BLOBS.c.sha256,
                    _BLOBS.c.content,
                )
                .join(_BLOBS, _BLOBS.c.id == _VERSION_FILES.c.blob_id)
                .where(_VERSION_FILES.c.skill_version_id == int(rows[0].id))
            )
        ),
        key=lambda entry: entry["path"],
    )
    return item
