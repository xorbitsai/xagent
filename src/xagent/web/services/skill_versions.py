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
  skill the importer wrote).

Deleting a skill records nothing here: the database deletes its history
with it (``ON DELETE CASCADE``).

Never commits or rolls back. Callers must not await between the call and the
end of their transaction: the skill row stays locked until then.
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
    {"initial", "create", "save", "untracked", "import"}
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
