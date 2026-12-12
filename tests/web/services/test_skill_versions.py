"""Versions recorded for personal skills.

Cases run on SQLite (with the repository's connection pragmas, so foreign
keys are enforced) and on PostgreSQL, except the few that build a race only
SQLite allows, which say so. The PostgreSQL half comes from
``disposable_database_factory``, which reads ``XAGENT_TEST_POSTGRES_URL`` and
skips when it is unset.
"""

from __future__ import annotations

import hashlib
import io
import threading
import warnings
import zipfile
from collections.abc import Awaitable, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException, UploadFile
from sqlalchemy import create_engine, delete, event, func, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session, sessionmaker

from tests.shared.async_waits import DB_PROGRESS_TIMEOUT
from tests.shared.postgres_disposable import disposable_database_factory
from xagent.db.sqlite import apply_sqlite_concurrency_pragmas
from xagent.migration.bundle import MigrationBundle, SkillItem
from xagent.migration.loaders import MigrationLoader
from xagent.skills.library import SkillScopeContext
from xagent.web.api import skill_hub
from xagent.web.models.config_operation import ConfigOperation
from xagent.web.models.database import Base
from xagent.web.models.skill import UserSkill, UserSkillFile
from xagent.web.models.skill_version import SkillBlob, SkillVersion, SkillVersionFile
from xagent.web.models.user import User
from xagent.web.schemas.skill_version import SkillRestoreRequest
from xagent.web.services import skill_management, skill_versions
from xagent.web.services.agent_versions import ConfigActor
from xagent.web.services.skill_management import SkillManagementRuntime
from xagent.web.services.skill_versions import (
    BASELINE_ACTOR,
    record_skill_version,
)

KEY_PREFIX = "xak_test"
SKILL_MD = "# Alpha\n\n## Description\nA test skill.\n"
EDITED_MD = "# Alpha\n\n## Description\nAn edited test skill.\n"
MIB = 1024 * 1024


def _sqlite_sessions(path: Path) -> Iterator[sessionmaker[Session]]:
    engine = create_engine(f"sqlite:///{path}")
    apply_sqlite_concurrency_pragmas(engine)
    Base.metadata.create_all(engine)
    try:
        yield sessionmaker(autocommit=False, autoflush=False, bind=engine)
    finally:
        engine.dispose()


@pytest.fixture()
def sqlite_sessions(tmp_path: Path) -> Iterator[sessionmaker[Session]]:
    yield from _sqlite_sessions(tmp_path / "skill_versions.db")


@pytest.fixture()
def pg_sessions() -> Iterator[sessionmaker[Session]]:
    with disposable_database_factory("xagent_skill_versions") as make_database:
        engine = make_database("s")
        Base.metadata.create_all(engine)
        yield sessionmaker(autocommit=False, autoflush=False, bind=engine)


@pytest.fixture(
    params=["sqlite", pytest.param("postgresql", marks=pytest.mark.postgresql)]
)
def sessions(request: pytest.FixtureRequest) -> sessionmaker[Session]:
    name = "sqlite_sessions" if request.param == "sqlite" else "pg_sessions"
    return request.getfixturevalue(name)


@dataclass
class Env:
    sessions: sessionmaker[Session]
    user_id: int
    monkeypatch: pytest.MonkeyPatch
    # The request Session of the last web route called.
    request_db: Session | None = None


@pytest.fixture()
def env(sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch) -> Env:
    with sessions() as db:
        user = User(username="owner", password_hash="x", is_admin=False)
        db.add(user)
        db.commit()
        user_id = int(user.id)

    class _Manager:
        async def get_skill(self, name: str) -> dict[str, Any]:
            return {"name": name, "scope": "personal"}

    async def _scoped(*_args: Any) -> _Manager:
        return _Manager()

    monkeypatch.setattr(skill_hub, "_get_scoped_manager", _scoped)
    monkeypatch.setattr(skill_management, "get_session_local", lambda: sessions)
    return Env(sessions, user_id, monkeypatch)


# -- the write points -------------------------------------------------------


async def _web(
    env: Env, route: Callable[..., Awaitable[Any]], *args: Any, **kwargs: Any
) -> None:
    with env.sessions() as db:
        env.request_db = db
        await route(
            *args,
            **kwargs,
            context=SkillScopeContext(user_id=env.user_id, metadata={}),
            db=db,
            _user=SimpleNamespace(id=env.user_id),
        )


def _zip(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path, content in files.items():
            archive.writestr(path, content)
    return buffer.getvalue()


async def web_create(env: Env, name: str) -> None:
    await _web(
        env,
        skill_hub.create_skill,
        skill_hub.CreateSkillRequest(name=name, skill_md=SKILL_MD),
        SimpleNamespace(),
    )


async def web_upload(env: Env, name: str) -> None:
    upload = UploadFile(
        file=io.BytesIO(_zip({"SKILL.md": SKILL_MD.encode(), "ref.md": b"r"})),
        filename="bundle.zip",
    )
    await _web(
        env,
        skill_hub.upload_skill,
        SimpleNamespace(),
        file=upload,
        scope="personal",
        name=name,
    )


async def web_install(env: Env, name: str) -> None:
    registry = SimpleNamespace(
        id="testhub",
        display_name="TestHub",
        get_skill=lambda slug: {},
        extract_scan_status=lambda detail: None,
        download_skill=lambda slug, version: (
            200,
            _zip({"SKILL.md": SKILL_MD.encode()}),
        ),
    )
    env.monkeypatch.setattr(skill_hub, "get_registry", lambda source: registry)
    await _web(
        env,
        skill_hub.install_skill,
        "testhub",
        skill_hub.InstallSkillRequest(slug=name),
        SimpleNamespace(),
    )


async def web_edit(env: Env, name: str, skill_md: str = EDITED_MD) -> None:
    await _web(
        env,
        skill_hub.edit_installed,
        name,
        skill_hub.EditSkillRequest(skill_md=skill_md),
        SimpleNamespace(),
    )


async def v1_create(env: Env, name: str) -> None:
    await SkillManagementRuntime().create_skill(
        user_id=env.user_id, key_prefix=KEY_PREFIX, name=name, skill_md=SKILL_MD
    )


async def v1_upload(env: Env, name: str) -> None:
    await SkillManagementRuntime().upload_skill(
        user_id=env.user_id,
        key_prefix=KEY_PREFIX,
        name=name,
        files={"SKILL.md": SKILL_MD.encode(), "ref.md": b"r"},
    )


async def v1_update(env: Env, name: str, skill_md: str = EDITED_MD) -> None:
    await SkillManagementRuntime().update_skill(
        user_id=env.user_id, key_prefix=KEY_PREFIX, name=name, skill_md=skill_md
    )


async def web_restore(env: Env, name: str) -> None:
    """Edit the skill, then restore its version 1 on the web."""
    await web_edit(env, name)
    with env.sessions() as db:
        env.request_db = db
        await skill_hub.restore_skill_version(
            name,
            SkillRestoreRequest(version_no=1),
            db=db,
            _user=SimpleNamespace(id=env.user_id),
        )


async def v1_restore(env: Env, name: str) -> None:
    """Edit the skill, then restore its version 1 over ``/v1``."""
    await v1_update(env, name)
    await SkillManagementRuntime().restore_version(
        user_id=env.user_id,
        key_prefix=KEY_PREFIX,
        name=name,
        version_no=1,
    )


def _import(env: Env, name: str, conflict: str) -> None:
    with env.sessions() as db:
        user = db.get(User, env.user_id)
        bundle = MigrationBundle(
            source="test",
            source_root="/",
            skills=[
                SkillItem(
                    name=name,
                    files={"SKILL.md": SKILL_MD.encode(), "extra.md": b"e"},
                    source_path="",
                )
            ],
        )
        report = MigrationLoader(db, user=user, skill_conflict=conflict).load(bundle)
        assert report.ok, report.errors
        assert report.skills_imported


IMPORTED = {"SKILL.md": SKILL_MD.encode(), "extra.md": b"e"}


def _import_files(
    env: Env,
    files_by_name: dict[str, dict[str, bytes]],
    *,
    slug: str | None = None,
) -> Any:
    """Run one overwrite import of ``files_by_name`` and return its report."""
    with env.sessions() as db:
        user = db.get(User, env.user_id)
        bundle = MigrationBundle(
            source="test",
            source_root="/",
            skills=[
                SkillItem(name=name, files=files, source_path="", slug=slug)
                for name, files in files_by_name.items()
            ],
        )
        return MigrationLoader(db, user=user, skill_conflict="overwrite").load(bundle)


def _row(db: Session, skill_id: int) -> UserSkill:
    return db.execute(select(UserSkill).where(UserSkill.id == skill_id)).scalar_one()


def _other_user(env: Env) -> int:
    with env.sessions() as db:
        user = User(username="other", password_hash="x", is_admin=False)
        db.add(user)
        db.commit()
        return int(user.id)


async def import_new(env: Env, name: str) -> None:
    _import(env, name, "skip")


async def import_overwrite(env: Env, name: str) -> None:
    _import(env, name, "overwrite")


@dataclass(frozen=True)
class WritePoint:
    write: Callable[[Env, str], Awaitable[None]]
    # Whether a skill named ``alpha`` is created on the web first.
    needs_existing: bool
    # The skill the write leaves behind.
    result_name: str
    kind: str
    actor_kind: str
    actor_source: str
    actor_key_prefix: str | None = None


WRITE_POINTS: dict[str, WritePoint] = {
    "web_create": WritePoint(web_create, False, "alpha", "create", "user", "web"),
    "web_upload": WritePoint(web_upload, False, "alpha", "create", "user", "web"),
    "web_install": WritePoint(web_install, False, "alpha", "create", "user", "web"),
    "web_edit": WritePoint(web_edit, True, "alpha", "save", "user", "web"),
    "v1_create": WritePoint(
        v1_create, False, "alpha", "create", "api_key", "v1", KEY_PREFIX
    ),
    "v1_upload": WritePoint(
        v1_upload, False, "alpha", "create", "api_key", "v1", KEY_PREFIX
    ),
    "v1_update": WritePoint(
        v1_update, True, "alpha", "save", "api_key", "v1", KEY_PREFIX
    ),
    "web_restore": WritePoint(web_restore, True, "alpha", "restore", "user", "web"),
    "v1_restore": WritePoint(
        v1_restore, True, "alpha", "restore", "api_key", "v1", KEY_PREFIX
    ),
    "import_new": WritePoint(import_new, False, "alpha", "import", "user", "import"),
    "import_overwrite": WritePoint(
        import_overwrite, True, "alpha", "import", "user", "import"
    ),
}
EDIT_POINTS = {"web_edit": web_edit, "v1_update": v1_update}


# -- reading the history ----------------------------------------------------


def _skill_id(db: Session, user_id: int, name: str) -> int:
    return int(
        db.execute(
            select(UserSkill.id).where(
                UserSkill.user_id == user_id, UserSkill.name == name
            )
        ).scalar_one()
    )


def _current(db: Session, skill_id: int) -> dict[str, bytes]:
    return {
        row.path: bytes(row.content)
        for row in db.execute(
            select(UserSkillFile.path, UserSkillFile.content).where(
                UserSkillFile.skill_id == skill_id
            )
        )
    }


def _versions(db: Session, skill_id: int) -> list[Any]:
    return list(
        db.execute(
            select(SkillVersion)
            .where(SkillVersion.skill_id == skill_id)
            .order_by(SkillVersion.version_no)
        ).scalars()
    )


def _version_files(db: Session, version_id: int) -> dict[str, bytes]:
    return {
        row.path: bytes(row.content)
        for row in db.execute(
            select(SkillVersionFile.path, SkillBlob.content)
            .join(SkillBlob, SkillBlob.id == SkillVersionFile.blob_id)
            .where(SkillVersionFile.skill_version_id == version_id)
        )
    }


def _blob_count(db: Session, skill_id: int) -> int:
    return int(
        db.execute(
            select(func.count()).where(SkillBlob.skill_id == skill_id)
        ).scalar_one()
    )


def _seed(db: Session, user_id: int, name: str, files: dict[str, bytes]) -> int:
    """A skill written without any version, as skills written before."""
    skill = UserSkill(user_id=user_id, name=name, origin="custom")
    db.add(skill)
    db.flush()
    _set_files(db, int(skill.id), files)
    db.commit()
    return int(skill.id)


def _set_files(db: Session, skill_id: int, files: dict[str, bytes]) -> None:
    db.query(UserSkillFile).filter(UserSkillFile.skill_id == skill_id).delete()
    for path, content in files.items():
        db.add(
            UserSkillFile(
                skill_id=skill_id,
                path=path,
                content=content,
                size_bytes=len(content),
                sha256=hashlib.sha256(content).hexdigest(),
            )
        )
    db.flush()


# -- every write point ------------------------------------------------------


@pytest.mark.parametrize("point", WRITE_POINTS)
async def test_write_point_records_the_files_it_left(env: Env, point: str) -> None:
    spec = WRITE_POINTS[point]
    if spec.needs_existing:
        await web_create(env, "alpha")
    await spec.write(env, "alpha")

    with env.sessions() as db:
        skill_id = _skill_id(db, env.user_id, spec.result_name)
        versions = _versions(db, skill_id)
        latest = versions[-1]
        assert _version_files(db, int(latest.id)) == _current(db, skill_id)
        assert (
            latest.kind,
            latest.actor_kind,
            latest.actor_user_id,
            latest.actor_source,
            latest.actor_key_prefix,
        ) == (
            spec.kind,
            spec.actor_kind,
            env.user_id,
            spec.actor_source,
            spec.actor_key_prefix,
        )
        assert (latest.user_id, latest.skill_name) == (env.user_id, spec.result_name)
        assert [v.version_no for v in versions] == list(range(1, len(versions) + 1))


@pytest.mark.parametrize("point", EDIT_POINTS)
async def test_first_change_to_an_unversioned_skill_records_initial_then_save(
    env: Env, point: str
) -> None:
    with env.sessions() as db:
        skill_id = _seed(
            db, env.user_id, "alpha", {"SKILL.md": SKILL_MD.encode(), "a.md": b"a"}
        )
    await EDIT_POINTS[point](env, "alpha")

    with env.sessions() as db:
        initial, save = _versions(db, skill_id)
        assert (initial.kind, initial.actor_kind, initial.actor_source) == (
            "initial",
            BASELINE_ACTOR.kind,
            BASELINE_ACTOR.entry_point,
        )
        assert _version_files(db, int(initial.id)) == {
            "SKILL.md": SKILL_MD.encode(),
            "a.md": b"a",
        }
        assert save.kind == "save"
        assert _version_files(db, int(save.id)) == _current(db, skill_id)
        assert _current(db, skill_id)["SKILL.md"] == EDITED_MD.encode()


@pytest.mark.parametrize("point", EDIT_POINTS)
async def test_a_change_made_outside_the_writers_is_recorded_as_untracked(
    env: Env, point: str
) -> None:
    await web_create(env, "alpha")
    with env.sessions() as db:
        skill_id = _skill_id(db, env.user_id, "alpha")
        _set_files(db, skill_id, {"SKILL.md": SKILL_MD.encode(), "b.md": b"b"})
        db.commit()
    await EDIT_POINTS[point](env, "alpha")

    with env.sessions() as db:
        versions = _versions(db, skill_id)
        assert [v.kind for v in versions] == ["create", "untracked", "save"]
        assert versions[1].actor_source == BASELINE_ACTOR.entry_point
        assert _version_files(db, int(versions[1].id)) == {
            "SKILL.md": SKILL_MD.encode(),
            "b.md": b"b",
        }


@pytest.mark.parametrize("point", EDIT_POINTS)
async def test_saving_unchanged_files_records_no_version(env: Env, point: str) -> None:
    await web_create(env, "alpha")
    await EDIT_POINTS[point](env, "alpha", SKILL_MD)

    with env.sessions() as db:
        skill_id = _skill_id(db, env.user_id, "alpha")
        assert [v.kind for v in _versions(db, skill_id)] == ["create"]


WEB_ROUTES: dict[str, tuple[str, bool, Callable[[Env, str], Awaitable[None]]]] = {
    "create": ("_write_personal_skill", False, web_create),
    "upload": ("_write_personal_skill", False, web_upload),
    "install": ("_write_personal_skill", False, web_install),
    "edit": ("_update_personal_skill_md", True, web_edit),
    "restore": ("_restore_personal_skill_files", True, web_restore),
    "delete": (
        "_delete_personal_skill",
        True,
        lambda env, name: _web(
            env, skill_hub.delete_installed, name, SimpleNamespace()
        ),
    ),
}


@pytest.mark.parametrize("route", WEB_ROUTES)
async def test_web_routes_write_in_a_worker_with_its_own_session(
    env: Env, route: str
) -> None:
    writer, needs_existing, call = WEB_ROUTES[route]
    if needs_existing:
        await web_create(env, "alpha")
    real = getattr(skill_hub, writer)
    calls: list[tuple[bool, bool, int]] = []

    def spy(*, db: Session, **kwargs: Any) -> Any:
        assert env.request_db is not None
        calls.append(
            (
                db is env.request_db,
                env.request_db.in_transaction(),
                threading.get_ident(),
            )
        )
        return real(db=db, **kwargs)

    env.monkeypatch.setattr(skill_hub, writer, spy)
    await call(env, "alpha")

    [(same_session, request_in_transaction, thread)] = calls
    assert not same_session
    assert not request_in_transaction
    assert thread != threading.get_ident()


async def test_a_write_for_a_user_deleted_meanwhile_is_404(
    sessions: sessionmaker[Session],
) -> None:
    with sessions() as db, pytest.raises(HTTPException) as exc:
        await skill_hub._run_personal_write(db, 987654, lambda worker_db, user: None)
    assert exc.value.status_code == 404


def test_an_edit_of_a_skill_gone_before_its_lock_is_404(
    sqlite_sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    """On SQLite the edit's lookup takes no lock; the skill is deleted before
    the version lock. (On PostgreSQL the lookup locks the row.)"""
    with sqlite_sessions() as db:
        user = User(username="owner", password_hash="x", is_admin=False)
        db.add(user)
        db.commit()
        user_id = int(user.id)
        skill_id = _seed(db, user_id, "alpha", {"SKILL.md": SKILL_MD.encode()})
    real_lock = skill_versions._lock_skill
    answers: list[Any] = []

    def lock_after_the_delete(db: Session, locked_id: int, **kwargs: Any) -> Any:
        if not answers:
            with sqlite_sessions() as other:
                other.execute(
                    text("DELETE FROM user_skills WHERE id = :i"), {"i": locked_id}
                )
                other.commit()
        answers.append(real_lock(db, locked_id, **kwargs))
        return answers[-1]

    monkeypatch.setattr(skill_versions, "_lock_skill", lock_after_the_delete)

    with sqlite_sessions() as db, pytest.raises(HTTPException) as exc:
        skill_hub._update_personal_skill_md(
            db=db, user=SimpleNamespace(id=user_id), name="alpha", skill_md=EDITED_MD
        )
    assert exc.value.status_code == 404
    assert answers == [None]
    with sqlite_sessions() as db:
        assert db.get(UserSkill, skill_id) is None
        assert _current(db, skill_id) == {}
        assert _versions(db, skill_id) == []
        assert _blob_count(db, skill_id) == 0


OTHER_MD = "# Alpha\n\n## Description\nAnother edit.\n"
SECOND_MD = "# Alpha\n\n## Description\nThe second edit.\n"


def _edit_with(skill_md: str) -> Callable[[Session, Any], None]:
    def edit(db: Session, owner: Any) -> None:
        skill_hub._update_personal_skill_md(
            db=db, user=owner, name="alpha", skill_md=skill_md
        )

    return edit


def _restore_version_1(db: Session, owner: Any) -> None:
    skill_management.restore_skill_version(
        db,
        user_id=owner.id,
        name="alpha",
        version_no=1,
        actor=skill_hub._web_actor(owner.id),
    )


# Each case: whether versions 1 (``SKILL_MD``) and 2 (``OTHER_MD``) are
# recorded first, the two writers, and the kind and SKILL.md of every version
# after both.
CONCURRENT_WRITES: dict[str, tuple[bool, Any, Any, list[tuple[str, str]]]] = {
    "edit_and_edit": (
        False,
        _edit_with(EDITED_MD),
        _edit_with(SECOND_MD),
        [("initial", SKILL_MD), ("save", EDITED_MD), ("save", SECOND_MD)],
    ),
    "restore_and_edit": (
        True,
        _restore_version_1,
        _edit_with(SECOND_MD),
        [
            ("initial", SKILL_MD),
            ("save", OTHER_MD),
            ("restore", SKILL_MD),
            ("save", SECOND_MD),
        ],
    ),
    "edit_and_restore": (
        True,
        _edit_with(EDITED_MD),
        _restore_version_1,
        [
            ("initial", SKILL_MD),
            ("save", OTHER_MD),
            ("save", EDITED_MD),
            ("restore", SKILL_MD),
        ],
    ),
}


@pytest.mark.parametrize("case", CONCURRENT_WRITES)
def test_concurrent_writes_of_one_skill_number_their_versions_in_order(
    sessions: sessionmaker[Session], case: str
) -> None:
    """The second writer waits for the first one's lock, then records after it."""
    two_versions, first_write, second_write, expected = CONCURRENT_WRITES[case]
    with sessions() as db:
        user = User(username="owner", password_hash="x", is_admin=False)
        db.add(user)
        db.commit()
        owner = SimpleNamespace(id=int(user.id))
        skill_id = _seed(db, owner.id, "alpha", {"SKILL.md": SKILL_MD.encode()})
        if two_versions:
            record_skill_version(
                db, skill_id=skill_id, actor=BASELINE_ACTOR, kind="untracked"
            )
            _set_files(db, skill_id, {"SKILL.md": OTHER_MD.encode()})
            record_skill_version(
                db, skill_id=skill_id, actor=skill_hub._web_actor(owner.id), kind="save"
            )
            db.commit()
    first_holds_the_lock = threading.Event()
    release_the_first = threading.Event()
    second_finished = threading.Event()
    first_db, second_db = sessions(), sessions()
    real_commit = first_db.commit

    def paced_commit() -> None:
        # Reached with the first writer's versions written, uncommitted.
        first_holds_the_lock.set()
        assert release_the_first.wait(timeout=DB_PROGRESS_TIMEOUT)
        real_commit()

    first_db.commit = paced_commit  # type: ignore[method-assign]

    def second() -> None:
        try:
            second_write(second_db, owner)
        finally:
            second_finished.set()

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(first_write, first_db, owner)
            assert first_holds_the_lock.wait(timeout=DB_PROGRESS_TIMEOUT)
            later = executor.submit(second)
            try:
                assert not second_finished.wait(timeout=1.0), (
                    "the second writer did not wait for the first one's lock"
                )
            finally:
                release_the_first.set()
            first.result(timeout=DB_PROGRESS_TIMEOUT)
            later.result(timeout=DB_PROGRESS_TIMEOUT)
    finally:
        first_db.close()
        second_db.close()

    with sessions() as db:
        versions = _versions(db, skill_id)
        assert [v.version_no for v in versions] == list(range(1, len(expected) + 1))
        assert [
            (v.kind, _version_files(db, int(v.id))["SKILL.md"].decode())
            for v in versions
        ] == expected


# -- deduplicated contents --------------------------------------------------

SKILL = SKILL_MD.encode()
LARGE = b"x" * MIB

# Each case: the files of each recorded version, and the blobs stored after.
DEDUP_CASES: dict[str, tuple[list[dict[str, bytes]], int]] = {
    "files_with_the_same_content": (
        [{"SKILL.md": SKILL, "a": b"", "b": b"", "c": b"c", "d": b"c"}],
        3,
    ),
    "all_different": ([{"SKILL.md": SKILL, "a": b"a", "b": b"b"}], 3),
    "same_as_a_stored_blob": (
        [{"SKILL.md": SKILL, "a": LARGE}, {"SKILL.md": SKILL, "a": b"", "b": LARGE}],
        3,
    ),
}


@pytest.mark.parametrize("case", DEDUP_CASES)
def test_contents_are_stored_once_per_skill(
    sessions: sessionmaker[Session], case: str
) -> None:
    steps, expected_blobs = DEDUP_CASES[case]
    with sessions() as db:
        user = User(username="owner", password_hash="x", is_admin=False)
        db.add(user)
        db.commit()
        skill_id = _seed(db, int(user.id), "alpha", {})
        actor = skill_hub._web_actor(int(user.id))
        for number, files in enumerate(steps, start=1):
            _set_files(db, skill_id, files)
            kind = "create" if number == 1 else "save"
            assert (
                record_skill_version(db, skill_id=skill_id, actor=actor, kind=kind)
                == number
            )
            db.commit()

        versions = _versions(db, skill_id)
        assert len(versions) == len(steps)
        for version, files in zip(versions, steps):
            assert _version_files(db, int(version.id)) == files
        assert _blob_count(db, skill_id) == expected_blobs


def test_a_missing_skill_records_nothing(sessions: sessionmaker[Session]) -> None:
    with sessions() as db:
        assert (
            record_skill_version(
                db, skill_id=12345, actor=BASELINE_ACTOR, kind="untracked"
            )
            is None
        )
        assert db.execute(select(func.count()).select_from(SkillVersion)).scalar() == 0


# -- deleting a skill --------------------------------------------------------


async def web_delete(env: Env, name: str) -> None:
    await _web(env, skill_hub.delete_installed, name, SimpleNamespace())


async def v1_delete(env: Env, name: str) -> None:
    await SkillManagementRuntime().delete_skill(
        user_id=env.user_id, key_prefix=KEY_PREFIX, name=name
    )


async def user_delete(env: Env, name: str) -> None:
    with env.sessions() as db:
        db.execute(delete(User).where(User.id == env.user_id))
        db.commit()


@dataclass(frozen=True)
class DeletePath:
    delete: Callable[[Env, str], Awaitable[None]]
    # The actor of the ``skill_delete`` row, or ``None`` when none is written.
    actor: tuple[str, str, str | None] | None


DELETE_PATHS: dict[str, DeletePath] = {
    "web": DeletePath(web_delete, ("user", "web", None)),
    "v1": DeletePath(v1_delete, ("api_key", "v1", KEY_PREFIX)),
    "user_delete": DeletePath(user_delete, None),
}


def _history_ids(db: Session, skill_id: int) -> dict[str, set[int]]:
    versions = set(
        db.execute(
            select(SkillVersion.id).where(SkillVersion.skill_id == skill_id)
        ).scalars()
    )
    return {
        "skill_versions": versions,
        "skill_version_files": set(
            db.execute(
                select(SkillVersionFile.id).where(
                    SkillVersionFile.skill_version_id.in_(versions)
                )
            ).scalars()
        ),
        "skill_blobs": set(
            db.execute(
                select(SkillBlob.id).where(SkillBlob.skill_id == skill_id)
            ).scalars()
        ),
    }


def _left_behind(db: Session, skill_id: int, version_ids: set[int]) -> dict[str, int]:
    """Rows of the deleted skill still stored.

    Counted by the deleted versions' ids, and for blobs by being stored under
    the skill's id without belonging to a version recorded since: SQLite may
    give a skill created afterwards the same id.
    """
    surviving_blobs = select(SkillVersionFile.blob_id).where(
        SkillVersionFile.skill_version_id.not_in(version_ids)
    )
    counts = {
        "skill_versions": select(func.count()).where(SkillVersion.id.in_(version_ids)),
        "skill_version_files": select(func.count()).where(
            SkillVersionFile.skill_version_id.in_(version_ids)
        ),
        "skill_blobs": select(func.count()).where(
            SkillBlob.skill_id == skill_id, SkillBlob.id.not_in(surviving_blobs)
        ),
    }
    return {
        table: int(db.execute(query).scalar_one()) for table, query in counts.items()
    }


def _delete_operations(db: Session) -> list[Any]:
    return list(
        db.execute(
            select(ConfigOperation).where(ConfigOperation.action == "skill_delete")
        ).scalars()
    )


@pytest.mark.parametrize("path", DELETE_PATHS)
async def test_deleting_a_skill_deletes_its_history(env: Env, path: str) -> None:
    await web_create(env, "alpha")
    await web_edit(env, "alpha")
    with env.sessions() as db:
        skill_id = _skill_id(db, env.user_id, "alpha")
        history = _history_ids(db, skill_id)
    assert {table: len(ids) for table, ids in history.items()} == {
        "skill_versions": 2,
        "skill_version_files": 2,
        "skill_blobs": 2,
    }

    spec = DELETE_PATHS[path]
    await spec.delete(env, "alpha")

    with env.sessions() as db:
        assert _left_behind(db, skill_id, history["skill_versions"]) == dict.fromkeys(
            history, 0
        )
        operations = _delete_operations(db)
        if spec.actor is None:
            assert operations == []
            return
        [operation] = operations
        assert (
            operation.target_type,
            operation.skill_id,
            operation.agent_id,
            operation.target_name,
            operation.owner_user_id,
            operation.team_id,
            operation.version_no,
        ) == ("skill", skill_id, None, "alpha", env.user_id, None, None)
        assert (
            operation.actor_kind,
            operation.actor_source,
            operation.actor_key_prefix,
            operation.actor_user_id,
        ) == (*spec.actor, env.user_id)


def _refuse_operation_rows(db: Session) -> None:
    if db.get_bind().dialect.name == "sqlite":
        db.execute(
            text(
                "CREATE TRIGGER refuse_operations BEFORE INSERT ON config_operations "
                "BEGIN SELECT RAISE(ABORT, 'refused'); END"
            )
        )
    else:
        db.execute(
            text(
                "CREATE FUNCTION refuse_operations() RETURNS trigger "
                "LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'refused'; END $$"
            )
        )
        db.execute(
            text(
                "CREATE TRIGGER refuse_operations BEFORE INSERT ON config_operations "
                "FOR EACH ROW EXECUTE FUNCTION refuse_operations()"
            )
        )
    db.commit()


@pytest.mark.parametrize("path", ["web", "v1"])
async def test_a_delete_whose_operation_cannot_be_written_deletes_nothing(
    env: Env, path: str
) -> None:
    await web_create(env, "alpha")
    with env.sessions() as db:
        skill_id = _skill_id(db, env.user_id, "alpha")
        history = _history_ids(db, skill_id)
        _refuse_operation_rows(db)

    with pytest.raises(DBAPIError):
        await DELETE_PATHS[path].delete(env, "alpha")

    with env.sessions() as db:
        assert _skill_id(db, env.user_id, "alpha") == skill_id
        assert _current(db, skill_id) == {"SKILL.md": SKILL_MD.encode()}
        assert _history_ids(db, skill_id) == history
        assert _delete_operations(db) == []


def _against_a_held_web_delete(
    sessions: sessionmaker[Session],
    user_id: int,
    second: Callable[[Session], Any],
) -> Any:
    """Run ``second`` while a web delete of ``alpha`` holds its lock.

    The delete is stopped just before its commit, with the skill row locked
    and the operation row written but not committed. ``second`` starts then,
    must still be waiting a second later, and gets its turn once the delete
    commits. Returns what ``second`` returns, or the ``HTTPException`` it
    raises.
    """
    first_holds_the_lock = threading.Event()
    release_the_first = threading.Event()
    second_finished = threading.Event()
    first_db, second_db = sessions(), sessions()
    real_commit = first_db.commit

    def paced_commit() -> None:
        first_holds_the_lock.set()
        assert release_the_first.wait(timeout=DB_PROGRESS_TIMEOUT)
        real_commit()

    first_db.commit = paced_commit  # type: ignore[method-assign]

    def first_delete() -> None:
        skill_hub._delete_personal_skill(
            db=first_db,
            user=SimpleNamespace(id=user_id),
            name="alpha",
            actor=ConfigActor.user(user_id, entry_point="web"),
        )

    def second_request() -> Any:
        try:
            return second(second_db)
        except HTTPException as exc:
            return exc
        finally:
            second_finished.set()

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(first_delete)
            assert first_holds_the_lock.wait(timeout=DB_PROGRESS_TIMEOUT)
            second_result = executor.submit(second_request)
            try:
                assert not second_finished.wait(timeout=1.0), (
                    "the second request did not wait for the delete's lock"
                )
            finally:
                release_the_first.set()
            first.result(timeout=DB_PROGRESS_TIMEOUT)
            return second_result.result(timeout=DB_PROGRESS_TIMEOUT)
    finally:
        first_db.close()
        second_db.close()


def test_a_second_concurrent_delete_is_404_and_writes_no_row(
    env: Env,
) -> None:
    with env.sessions() as db:
        _seed(db, env.user_id, "alpha", {"SKILL.md": SKILL_MD.encode()})

    def second(db: Session) -> None:
        skill_hub._delete_personal_skill(
            db=db,
            user=SimpleNamespace(id=env.user_id),
            name="alpha",
            actor=ConfigActor.api_key(env.user_id, KEY_PREFIX),
        )

    outcome = _against_a_held_web_delete(env.sessions, env.user_id, second)

    assert isinstance(outcome, HTTPException)
    assert outcome.status_code == 404
    with env.sessions() as db:
        [operation] = _delete_operations(db)
        assert operation.actor_source == "web"
        assert db.query(UserSkill).filter(UserSkill.name == "alpha").count() == 0


def test_an_import_overwrite_of_a_skill_deleted_meanwhile_imports_it_as_new(
    env: Env,
) -> None:
    with env.sessions() as db:
        old_id = _seed(db, env.user_id, "alpha", {"SKILL.md": SKILL_MD.encode()})
    bundle = MigrationBundle(
        source="test",
        source_root="/",
        skills=[
            SkillItem(
                name="alpha", files={"SKILL.md": EDITED_MD.encode()}, source_path=""
            )
        ],
    )
    old_skill_locks: list[str] = []
    engine = env.sessions.kw["bind"]

    @event.listens_for(engine, "before_cursor_execute")
    def _note_old_skill_lock(
        conn: Any, cursor: Any, statement: str, parameters: Any, *_: Any
    ) -> None:
        # The lock statement of ``_lock_skill`` on the skill that was deleted.
        if statement.startswith("SELECT user_skills.user_id, user_skills.name"):
            values = parameters.values() if isinstance(parameters, dict) else parameters
            if old_id in tuple(values):
                old_skill_locks.append(statement.rstrip())

    def second(db: Session) -> Any:
        loader = MigrationLoader(
            db, user=db.get(User, env.user_id), skill_conflict="overwrite"
        )
        return loader.load(bundle)

    # Process-wide, so it also records what the importer's thread warns.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            report = _against_a_held_web_delete(env.sessions, env.user_id, second)
        finally:
            event.remove(engine, "before_cursor_execute", _note_old_skill_lock)
    # The deleted alpha must not stay in the importer's session: on SQLite the
    # imported alpha takes its id.
    assert not [w for w in caught if "Identity map already had" in str(w.message)]

    assert report.skills_imported == ["alpha"]
    assert report.errors == []
    with env.sessions() as db:
        [operation] = _delete_operations(db)
        assert operation.actor_source == "web"
        skill_id = _skill_id(db, env.user_id, "alpha")
        assert _current(db, skill_id) == {"SKILL.md": EDITED_MD.encode()}
        assert [(v.version_no, v.kind) for v in _versions(db, skill_id)] == [
            (1, "import")
        ]
    if engine.dialect.name == "sqlite":
        # The identity map check above only bites while the id is reused.
        assert skill_id == old_id
    if engine.dialect.name == "postgresql":
        # The web delete locks the old row first, with plain FOR UPDATE; the
        # importer's lock comes after it. The importer overwrites in place
        # and deletes nothing, so it takes the lock a restore takes.
        assert len(old_skill_locks) == 2
        assert old_skill_locks[0].endswith(" FOR UPDATE")
        assert old_skill_locks[1].endswith(" FOR NO KEY UPDATE")


@pytest.mark.parametrize("path", ["web", "import_overwrite"])
def test_a_lock_that_finds_another_skill_under_the_id_is_treated_as_gone(
    sqlite_sessions: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    path: str,
) -> None:
    """On SQLite a deleted skill's id can go to a new skill of another user."""
    with sqlite_sessions() as db:
        users = [User(username=n, password_hash="x", is_admin=False) for n in "ab"]
        db.add_all(users)
        db.commit()
        owner_id, other_id = (int(user.id) for user in users)
        _seed(db, owner_id, "alpha", {"SKILL.md": SKILL_MD.encode()})
    real_lock = skill_versions._lock_skill
    swapped = False
    taken_ids: list[int] = []

    def lock_after_the_swap(db: Session, skill_id: int, **kwargs: Any) -> Any:
        nonlocal swapped
        if not swapped:
            swapped = True
            taken_ids.append(skill_id)
            # Between the lookup and the lock: alpha is deleted, and the
            # other user's new skill takes its id.
            with sqlite_sessions() as other:
                other.execute(
                    text("DELETE FROM user_skills WHERE id = :i"), {"i": skill_id}
                )
                other.commit()
                skill_hub._write_personal_skill(
                    db=other,
                    user=other.get(User, other_id),
                    name="gamma",
                    files={"SKILL.md": SKILL_MD.encode()},
                )
        return real_lock(db, skill_id, **kwargs)

    monkeypatch.setattr(skill_versions, "_lock_skill", lock_after_the_swap)

    with sqlite_sessions() as db:
        if path == "web":
            with pytest.raises(HTTPException) as exc:
                skill_hub._delete_personal_skill(
                    db=db, user=SimpleNamespace(id=owner_id), name="alpha"
                )
            assert exc.value.status_code == 404
        else:
            bundle = MigrationBundle(
                source="test",
                source_root="/",
                skills=[
                    SkillItem(
                        name="alpha",
                        files={"SKILL.md": EDITED_MD.encode()},
                        source_path="",
                    )
                ],
            )
            report = MigrationLoader(
                db, user=db.get(User, owner_id), skill_conflict="overwrite"
            ).load(bundle)
            assert report.skills_imported == ["alpha"]
            assert report.errors == []

    with sqlite_sessions() as db:
        gamma = (
            db.query(UserSkill)
            .filter(UserSkill.user_id == other_id, UserSkill.name == "gamma")
            .one()
        )
        # The case only exists while gamma really took alpha's id.
        assert taken_ids == [int(gamma.id)]
        assert _delete_operations(db) == []


def test_an_import_overwrite_of_a_skill_re_created_meanwhile_overwrites_it(
    sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Between the importer's lookup and its lock, alpha is deleted and
    created again under the same name with another id."""
    with sessions() as db:
        user = User(username="owner", password_hash="x", is_admin=False)
        db.add(user)
        db.commit()
        user_id = int(user.id)
        old_id = _seed(db, user_id, "alpha", {"SKILL.md": SKILL_MD.encode()})
        # On SQLite the re-created alpha would otherwise take the old id.
        _seed(db, user_id, "beta", {"SKILL.md": SKILL_MD.encode()})
    real_lock = skill_versions._lock_skill
    locked_ids: list[int] = []
    recreated_ids: list[int] = []
    importer_sessions: list[Session] = []
    raced = False

    def lock_after_the_re_creation(db: Session, skill_id: int, **kwargs: Any) -> Any:
        nonlocal raced
        if not raced:
            # Set first: re-creating alpha takes this lock too.
            raced = True
            with sessions() as other:
                other.execute(
                    text("DELETE FROM user_skills WHERE id = :i"), {"i": skill_id}
                )
                other.commit()
                skill_hub._write_personal_skill(
                    db=other,
                    user=other.get(User, user_id),
                    name="alpha",
                    files={"SKILL.md": SKILL_MD.encode()},
                )
                recreated_ids.append(_skill_id(other, user_id, "alpha"))
        if db in importer_sessions:
            locked_ids.append(skill_id)
        return real_lock(db, skill_id, **kwargs)

    monkeypatch.setattr(skill_versions, "_lock_skill", lock_after_the_re_creation)

    with sessions() as db:
        importer_sessions.append(db)
        bundle = MigrationBundle(
            source="test",
            source_root="/",
            skills=[
                SkillItem(
                    name="alpha", files={"SKILL.md": EDITED_MD.encode()}, source_path=""
                )
            ],
        )
        report = MigrationLoader(
            db, user=db.get(User, user_id), skill_conflict="overwrite"
        ).load(bundle)

    assert report.errors == []
    assert report.skills_imported == ["alpha"]
    [recreated_id] = recreated_ids
    assert recreated_id != old_id
    # The importer locked the old id, then the re-created skill, which it
    # then wrote to in place.
    assert locked_ids[:2] == [old_id, recreated_id]
    with sessions() as db:
        assert _skill_id(db, user_id, "alpha") == recreated_id
        assert _current(db, recreated_id) == {"SKILL.md": EDITED_MD.encode()}
        assert [(v.version_no, v.kind) for v in _versions(db, recreated_id)] == [
            (1, "create"),
            (2, "import"),
        ]
        assert _delete_operations(db) == []


def _refuse_storing_a_blob_again(db: Session) -> None:
    if db.get_bind().dialect.name == "sqlite":
        db.execute(
            text(
                "CREATE TRIGGER refuse_stored_blobs BEFORE INSERT ON skill_blobs "
                "WHEN EXISTS (SELECT 1 FROM skill_blobs b WHERE "
                "b.skill_id = NEW.skill_id AND b.sha256 = NEW.sha256) "
                "BEGIN SELECT RAISE(ABORT, 'stored again'); END"
            )
        )
    else:
        db.execute(
            text(
                "CREATE FUNCTION refuse_stored_blobs() RETURNS trigger "
                "LANGUAGE plpgsql AS $$ BEGIN IF EXISTS (SELECT 1 FROM skill_blobs b "
                "WHERE b.skill_id = NEW.skill_id AND b.sha256 = NEW.sha256) THEN "
                "RAISE EXCEPTION 'stored again'; END IF; RETURN NEW; END $$"
            )
        )
        db.execute(
            text(
                "CREATE TRIGGER refuse_stored_blobs BEFORE INSERT ON skill_blobs "
                "FOR EACH ROW EXECUTE FUNCTION refuse_stored_blobs()"
            )
        )
    db.commit()


def test_a_new_version_does_not_offer_stored_contents_again(
    sessions: sessionmaker[Session],
) -> None:
    """Only contents not yet in the skill's own ``skill_blobs`` rows are
    selected for the copy; the trigger fires for every row offered, also for
    one the conflict clause would discard. Another skill holding the same
    contents does not count as stored."""
    with sessions() as db:
        user = User(username="owner", password_hash="x", is_admin=False)
        db.add(user)
        db.commit()
        user_id = int(user.id)
        files = {"SKILL.md": SKILL_MD.encode(), "a.bin": b"a" * 1024}
        other_id = _seed(db, user_id, "beta", files)
        record_skill_version(db, skill_id=other_id, actor=BASELINE_ACTOR, kind="create")
        db.commit()
        skill_id = _seed(db, user_id, "alpha", files)
        record_skill_version(db, skill_id=skill_id, actor=BASELINE_ACTOR, kind="create")
        db.commit()
        _refuse_storing_a_blob_again(db)
        _set_files(db, skill_id, {**files, "SKILL.md": EDITED_MD.encode()})
        assert (
            record_skill_version(
                db, skill_id=skill_id, actor=BASELINE_ACTOR, kind="save"
            )
            == 2
        )
        db.commit()
        assert _blob_count(db, skill_id) == 3


# -- overwrite import -------------------------------------------------------


def _operation_count(db: Session) -> int:
    return int(
        db.execute(select(func.count()).select_from(ConfigOperation)).scalar_one()
    )


async def _prepare(env: Env, before: str) -> None:
    if before == "unversioned":
        with env.sessions() as db:
            _seed(db, env.user_id, "alpha", {"SKILL.md": SKILL_MD.encode()})
        return
    await web_create(env, "alpha")
    if before == "edited":
        await web_edit(env, "alpha")
    elif before == "changed_outside_writers":
        with env.sessions() as db:
            _set_files(
                db,
                _skill_id(db, env.user_id, "alpha"),
                {"SKILL.md": SKILL_MD.encode(), "b.md": b"b"},
            )
            db.commit()


@pytest.mark.parametrize(
    ("before", "kinds"),
    [
        ("unversioned", ["initial", "import"]),
        ("created", ["create", "import"]),
        ("edited", ["create", "save", "import"]),
        ("changed_outside_writers", ["create", "untracked", "import"]),
    ],
)
async def test_overwrite_import_keeps_the_skill_and_its_history(
    env: Env, before: str, kinds: list[str]
) -> None:
    await _prepare(env, before)
    with env.sessions() as db:
        skill_id = _skill_id(db, env.user_id, "alpha")
        row = _row(db, skill_id)
        created = (row.created_at, row.created_by_user_id)
        old_ids = [v.id for v in _versions(db, skill_id)]

    report = _import_files(env, {"alpha": IMPORTED})

    assert report.errors == []
    assert report.skills_imported == ["alpha"]
    with env.sessions() as db:
        assert _skill_id(db, env.user_id, "alpha") == skill_id
        row = _row(db, skill_id)
        assert (row.created_at, row.created_by_user_id) == created
        versions = _versions(db, skill_id)
        assert [v.kind for v in versions] == kinds
        assert [v.id for v in versions][: len(old_ids)] == old_ids
        latest = versions[-1]
        assert _version_files(db, latest.id) == _current(db, skill_id) == IMPORTED
        assert (latest.actor_kind, latest.actor_user_id, latest.actor_source) == (
            "user",
            env.user_id,
            "import",
        )
        assert _operation_count(db) == 0


@pytest.mark.parametrize(
    ("prior", "import_slug"),
    [
        pytest.param(("custom", None, None), None, id="custom"),
        pytest.param(("upload", None, None), "s", id="upload"),
        pytest.param(("testhub", "alpha", "1.0"), None, id="registry"),
    ],
)
async def test_overwrite_import_sets_the_origin_fields(
    env: Env, prior: tuple[str, str | None, str | None], import_slug: str | None
) -> None:
    with env.sessions() as db:
        skill_id = _seed(db, env.user_id, "alpha", {"SKILL.md": SKILL_MD.encode()})
        row = _row(db, skill_id)
        row.origin, row.clawhub_slug, row.clawhub_version = prior
        db.commit()

    report = _import_files(env, {"alpha": IMPORTED}, slug=import_slug)

    assert report.errors == []
    with env.sessions() as db:
        row = _row(db, skill_id)
        assert (
            row.origin,
            row.clawhub_slug,
            row.clawhub_version,
            row.updated_by_user_id,
        ) == ("imported", import_slug, None, env.user_id)


@pytest.mark.parametrize(
    ("before", "files", "kinds"),
    [
        ("created", {"SKILL.md": SKILL_MD.encode()}, ["create"]),
        ("imported", IMPORTED, ["create", "import"]),
        ("unversioned", {"SKILL.md": SKILL_MD.encode()}, ["initial"]),
    ],
)
async def test_overwrite_import_of_the_same_files_records_no_version(
    env: Env, before: str, files: dict[str, bytes], kinds: list[str]
) -> None:
    if before == "imported":
        await web_create(env, "alpha")
        assert _import_files(env, {"alpha": IMPORTED}).errors == []
    else:
        await _prepare(env, before)
    with env.sessions() as db:
        skill_id = _skill_id(db, env.user_id, "alpha")

    report = _import_files(env, {"alpha": files})

    assert report.errors == []
    assert report.skills_imported == ["alpha"]
    with env.sessions() as db:
        assert _skill_id(db, env.user_id, "alpha") == skill_id
        assert [v.kind for v in _versions(db, skill_id)] == kinds


@pytest.mark.parametrize(
    ("bad", "extra", "code"),
    [
        ("no_skill_md", False, "400"),
        ("non_utf8_skill_md", False, "400"),
        ("size_budget", True, "413"),
    ],
)
async def test_overwrite_import_that_fails_validation_changes_nothing(
    env: Env, bad: str, extra: bool, code: str
) -> None:
    files = {
        "no_skill_md": {"README.md": b"x"},
        "non_utf8_skill_md": {"SKILL.md": b"# Alpha\n\xff"},
        "size_budget": {"SKILL.md": SKILL_MD.encode(), "big.md": b"x" * 1000},
    }[bad]
    if extra:
        env.monkeypatch.setattr(skill_hub, "_MAX_DOWNLOAD_BYTES", 500)
    await web_create(env, "alpha")
    with env.sessions() as db:
        skill_id = _skill_id(db, env.user_id, "alpha")
        before = (
            _current(db, skill_id),
            _history_ids(db, skill_id),
            _row(db, skill_id).origin,
        )

    report = _import_files(
        env, {"alpha": files, "beta": {"SKILL.md": SKILL_MD.encode()}}
    )

    [error] = report.errors
    assert error.startswith("skill 'alpha': ")
    assert code in error
    assert report.skills_imported == ["beta"]
    with env.sessions() as db:
        assert (
            _current(db, skill_id),
            _history_ids(db, skill_id),
            _row(db, skill_id).origin,
        ) == before
        assert _operation_count(db) == 0


def _before_the_first_lock(env: Env, change: Callable[[Session, int], None]) -> None:
    """Apply ``change`` to the skill, committed in another session, just
    before the first ``_lock_skill`` of the run takes the skill's lock."""
    real_lock = skill_versions._lock_skill
    changed = False

    def lock_after_the_change(db: Session, skill_id: int, **kwargs: Any) -> Any:
        nonlocal changed
        if not changed:
            changed = True
            with env.sessions() as other:
                change(other, skill_id)
                other.commit()
        return real_lock(db, skill_id, **kwargs)

    env.monkeypatch.setattr(skill_versions, "_lock_skill", lock_after_the_change)


async def test_overwrite_import_of_a_skill_deleted_meanwhile_recreates_it(
    env: Env,
) -> None:
    await web_create(env, "alpha")

    def deleted(other: Session, skill_id: int) -> None:
        other.execute(delete(UserSkill).where(UserSkill.id == skill_id))

    _before_the_first_lock(env, deleted)

    report = _import_files(env, {"alpha": IMPORTED})

    assert report.errors == []
    assert report.skills_imported == ["alpha"]
    with env.sessions() as db:
        rows = db.execute(
            select(UserSkill.id).where(UserSkill.user_id == env.user_id)
        ).all()
        assert len(rows) == 1
        skill_id = int(rows[0].id)
        assert _skill_id(db, env.user_id, "alpha") == skill_id
        assert [v.kind for v in _versions(db, skill_id)] == ["import"]
        assert _current(db, skill_id) == IMPORTED
        assert _operation_count(db) == 0


@pytest.mark.parametrize(
    ("target", "kinds"),
    [("no_alpha", ["import"]), ("has_alpha", ["create", "import"])],
)
async def test_overwrite_import_never_writes_another_users_skill(
    env: Env, target: str, kinds: list[str]
) -> None:
    # no_alpha stays green when only the lookup loses its user filter: the
    # owner check under the lock refuses B's row.
    other = _other_user(env)
    with env.sessions() as db:
        other_id = _seed(db, other, "alpha", {"SKILL.md": SKILL_MD.encode()})
        other_state = (
            _current(db, other_id),
            [v.kind for v in _versions(db, other_id)],
            _row(db, other_id).origin,
        )
    if target == "has_alpha":
        await web_create(env, "alpha")
        with env.sessions() as db:
            own_id = _skill_id(db, env.user_id, "alpha")

    report = _import_files(env, {"alpha": IMPORTED})

    assert report.errors == []
    with env.sessions() as db:
        mine = _skill_id(db, env.user_id, "alpha")
        assert mine != other_id
        if target == "has_alpha":
            assert mine == own_id
        assert [v.kind for v in _versions(db, mine)] == kinds
        assert _current(db, mine) == IMPORTED
        assert (
            _current(db, other_id),
            [v.kind for v in _versions(db, other_id)],
            _row(db, other_id).origin,
        ) == other_state


async def test_overwrite_import_of_a_skill_renamed_meanwhile_writes_nothing_to_it(
    env: Env,
) -> None:
    with env.sessions() as db:
        skill_id = _seed(db, env.user_id, "alpha", {"SKILL.md": SKILL_MD.encode()})

    def renamed(other: Session, locked_id: int) -> None:
        _row(other, locked_id).name = "alpha-moved"

    _before_the_first_lock(env, renamed)

    report = _import_files(env, {"alpha": IMPORTED})

    assert report.errors == []
    assert report.skills_imported == ["alpha"]
    with env.sessions() as db:
        assert _versions(db, skill_id) == []
        assert _current(db, skill_id) == {"SKILL.md": SKILL_MD.encode()}
        new_id = _skill_id(db, env.user_id, "alpha")
        assert new_id != skill_id
        assert [v.kind for v in _versions(db, new_id)] == ["import"]


def test_a_restore_refused_under_the_lock_leaves_the_session_clean(env: Env) -> None:
    with env.sessions() as db:
        skill_id = _seed(db, env.user_id, "alpha", {"SKILL.md": SKILL_MD.encode()})
        _row(db, skill_id).name = "alpha-moved"
        db.commit()
        with pytest.raises(HTTPException) as exc:
            skill_hub._restore_personal_skill_files(
                db=db,
                skill_id=skill_id,
                owner_user_id=env.user_id,
                skill_name="alpha",
                files={"SKILL.md": EDITED_MD.encode()},
                actor=ConfigActor.user(env.user_id, entry_point="web"),
            )
        assert exc.value.status_code == 404
        db.commit()
    with env.sessions() as db:
        assert _versions(db, skill_id) == []
