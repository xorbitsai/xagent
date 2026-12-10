"""Versions recorded for personal skills.

Every case runs on SQLite (with the repository's connection pragmas, so
foreign keys are enforced) and on PostgreSQL. The PostgreSQL half comes from
``disposable_database_factory``, which reads ``XAGENT_TEST_POSTGRES_URL`` and
skips when it is unset.
"""

from __future__ import annotations

import hashlib
import io
import threading
import zipfile
from collections.abc import Awaitable, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException, UploadFile
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session, sessionmaker

from tests.shared.async_waits import DB_PROGRESS_TIMEOUT
from tests.shared.postgres_disposable import disposable_database_factory
from xagent.db.sqlite import apply_sqlite_concurrency_pragmas
from xagent.migration.bundle import MigrationBundle, SkillItem
from xagent.migration.loaders import MigrationLoader
from xagent.skills.library import SkillScopeContext
from xagent.web.api import skill_hub
from xagent.web.models.database import Base
from xagent.web.models.skill import UserSkill, UserSkillFile
from xagent.web.models.skill_version import SkillBlob, SkillVersion, SkillVersionFile
from xagent.web.models.user import User
from xagent.web.services import skill_management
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
    sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    from xagent.web.services import skill_versions

    with sessions() as db:
        user = User(username="owner", password_hash="x", is_admin=False)
        db.add(user)
        db.commit()
        user_id = int(user.id)
        skill_id = _seed(db, user_id, "alpha", {"SKILL.md": SKILL_MD.encode()})
    # What ``record_skill_version`` answers once the row is gone.
    monkeypatch.setattr(skill_versions, "record_skill_version", lambda db, **kw: None)

    with sessions() as db, pytest.raises(HTTPException) as exc:
        skill_hub._update_personal_skill_md(
            db=db, user=SimpleNamespace(id=user_id), name="alpha", skill_md=EDITED_MD
        )
    assert exc.value.status_code == 404
    with sessions() as db:
        assert _current(db, skill_id) == {"SKILL.md": SKILL_MD.encode()}


def test_concurrent_edits_of_one_skill_number_their_versions_in_order(
    sessions: sessionmaker[Session],
) -> None:
    """The second edit waits for the first one's lock, then records after it."""
    with sessions() as db:
        user = User(username="owner", password_hash="x", is_admin=False)
        db.add(user)
        db.commit()
        owner = SimpleNamespace(id=int(user.id))
        skill_id = _seed(db, owner.id, "alpha", {"SKILL.md": SKILL_MD.encode()})
    second_md = "# Alpha\n\n## Description\nThe second edit.\n"
    first_holds_the_lock = threading.Event()
    release_the_first = threading.Event()
    second_finished = threading.Event()
    first_db, second_db = sessions(), sessions()
    real_commit = first_db.commit

    def paced_commit() -> None:
        # Reached with both of the first edit's versions written, uncommitted.
        first_holds_the_lock.set()
        assert release_the_first.wait(timeout=DB_PROGRESS_TIMEOUT)
        real_commit()

    first_db.commit = paced_commit  # type: ignore[method-assign]

    def edit(db: Session, skill_md: str) -> None:
        skill_hub._update_personal_skill_md(
            db=db, user=owner, name="alpha", skill_md=skill_md
        )

    def second_edit() -> None:
        try:
            edit(second_db, second_md)
        finally:
            second_finished.set()

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(edit, first_db, EDITED_MD)
            assert first_holds_the_lock.wait(timeout=DB_PROGRESS_TIMEOUT)
            second = executor.submit(second_edit)
            try:
                assert not second_finished.wait(timeout=1.0), (
                    "the second edit did not wait for the first one's lock"
                )
            finally:
                release_the_first.set()
            first.result(timeout=DB_PROGRESS_TIMEOUT)
            second.result(timeout=DB_PROGRESS_TIMEOUT)
    finally:
        first_db.close()
        second_db.close()

    with sessions() as db:
        versions = _versions(db, skill_id)
        assert [(v.version_no, v.kind) for v in versions] == [
            (1, "initial"),
            (2, "save"),
            (3, "save"),
        ]
        assert _version_files(db, int(versions[1].id)) == {
            "SKILL.md": EDITED_MD.encode()
        }
        assert _version_files(db, int(versions[2].id)) == {
            "SKILL.md": second_md.encode()
        }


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
