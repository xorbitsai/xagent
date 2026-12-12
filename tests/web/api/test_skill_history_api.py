"""Skill version history: list, one version and restore, on ``/api`` and ``/v1``.

Every case runs on SQLite (with the repository's connection pragmas) and on
PostgreSQL; the PostgreSQL half comes from ``disposable_database_factory``,
which reads ``XAGENT_TEST_POSTGRES_URL`` and skips when it is unset. The
routers are mounted on a small app whose authentication dependencies are
replaced by the ``X-Test-User`` header.
"""

from __future__ import annotations

import hashlib
import inspect
import re
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import Depends, FastAPI, Header
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from sqlalchemy import create_engine, delete, event, func, insert, select, update
from sqlalchemy.orm import Session, sessionmaker

from tests.shared.postgres_disposable import disposable_database_factory
from xagent.db.sqlite import apply_sqlite_concurrency_pragmas
from xagent.web.api import skill_hub
from xagent.web.api.v1 import v1_router
from xagent.web.api.v1.deps import (
    PersonalApiKeySnapshot,
    UserPrincipalSnapshot,
    get_user_from_personal_key,
)
from xagent.web.api.v1.errors import V1ApiError, v1_api_error_handler
from xagent.web.app import validation_exception_handler
from xagent.web.auth_dependencies import get_current_user
from xagent.web.models.agent import Agent
from xagent.web.models.config_operation import ConfigOperation
from xagent.web.models.database import Base, get_db
from xagent.web.models.skill import UserSkill, UserSkillFile
from xagent.web.models.skill_version import SkillBlob, SkillVersion, SkillVersionFile
from xagent.web.models.user import User
from xagent.web.schemas.skill_version import (
    SKILL_VERSION_NO_MAX,
    SKILL_VERSIONS_MAX_PAGE,
)
from xagent.web.services import config_operations, skill_management, skill_versions
from xagent.web.services.agent_versions import ConfigActor
from xagent.web.services.skill_runtime import (
    SkillRuntimeSessionBoundaryError,
    skill_runtime_session_boundary_error_handler,
)
from xagent.web.services.skill_versions import record_skill_version

KEY_PREFIX = "xak_test"
MD_1 = b"# Alpha\n\n## Description\nFirst.\n"
MD_2 = b"# Alpha\n\n## Description\nSecond.\n"
MD_3 = b"# Alpha\n\n## Description\nThird.\n"
SURFACES = ["web", "v1"]
ENDPOINTS = ["list", "single", "restore"]


# -- databases --------------------------------------------------------------


@pytest.fixture()
def sqlite_sessions(tmp_path: Path) -> Iterator[sessionmaker[Session]]:
    engine = create_engine(f"sqlite:///{tmp_path / 'skill_history.db'}")
    apply_sqlite_concurrency_pragmas(engine)
    Base.metadata.create_all(engine)
    try:
        yield sessionmaker(autocommit=False, autoflush=False, bind=engine)
    finally:
        engine.dispose()


@pytest.fixture()
def pg_sessions() -> Iterator[sessionmaker[Session]]:
    with disposable_database_factory("xagent_skill_history") as make_database:
        engine = make_database("h")
        Base.metadata.create_all(engine)
        yield sessionmaker(autocommit=False, autoflush=False, bind=engine)


@pytest.fixture(
    params=["sqlite", pytest.param("postgresql", marks=pytest.mark.postgresql)]
)
def sessions(request: pytest.FixtureRequest) -> sessionmaker[Session]:
    name = "sqlite_sessions" if request.param == "sqlite" else "pg_sessions"
    return request.getfixturevalue(name)


# -- the app ----------------------------------------------------------------


@dataclass
class Env:
    sessions: sessionmaker[Session]
    client: httpx.AsyncClient
    owner: int
    other: int
    monkeypatch: pytest.MonkeyPatch
    app: FastAPI
    # The request Sessions the web routes were given, in order.
    request_dbs: list[Session] = field(default_factory=list)

    async def call(
        self,
        surface: str,
        endpoint: str,
        *,
        user: int | None = None,
        name: str = "alpha",
        version_no: int = 1,
        params: dict[str, Any] | None = None,
    ) -> httpx.Response:
        prefix = (
            f"/api/skill-hub/installed/{name}"
            if surface == "web"
            else f"/v1/skills/{name}"
        )
        headers = {"X-Test-User": str(self.owner if user is None else user)}
        if endpoint == "list":
            return await self.client.get(
                f"{prefix}/versions", headers=headers, params=params
            )
        if endpoint == "single":
            return await self.client.get(
                f"{prefix}/versions/{version_no}", headers=headers, params=params
            )
        return await self.client.post(
            f"{prefix}/restore",
            headers=headers,
            params=params,
            json={"version_no": version_no},
        )


def _user(db: Session, username: str) -> int:
    user = User(username=username, password_hash="x", is_admin=False)
    db.add(user)
    db.commit()
    return int(user.id)


@pytest.fixture()
async def env(
    sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Env]:
    with sessions() as db:
        owner, other = _user(db, "owner"), _user(db, "other")
    request_dbs: list[Session] = []

    def request_db() -> Iterator[Session]:
        db = sessions()
        request_dbs.append(db)
        try:
            yield db
        finally:
            db.close()

    def web_user(x_test_user: int = Header(), db: Session = Depends(get_db)) -> Any:
        # Authentication reads through the request Session, which leaves a
        # read transaction open for the route to release.
        db.execute(select(User.id).where(User.id == x_test_user))
        return User(id=x_test_user)

    def key_user(
        x_test_user: int = Header(),
    ) -> tuple[UserPrincipalSnapshot, PersonalApiKeySnapshot]:
        return (
            UserPrincipalSnapshot(
                id=x_test_user, username="u", email=None, is_admin=False
            ),
            PersonalApiKeySnapshot(key_prefix=KEY_PREFIX),
        )

    app = FastAPI()
    app.include_router(skill_hub.router)
    app.include_router(v1_router)
    app.add_exception_handler(V1ApiError, v1_api_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(
        RequestValidationError,
        validation_exception_handler,  # type: ignore[arg-type]
    )
    app.add_exception_handler(
        SkillRuntimeSessionBoundaryError,
        skill_runtime_session_boundary_error_handler,  # type: ignore[arg-type]
    )
    app.dependency_overrides[get_db] = request_db
    app.dependency_overrides[get_current_user] = web_user
    app.dependency_overrides[get_user_from_personal_key] = key_user
    monkeypatch.setattr(skill_management, "get_session_local", lambda: sessions)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield Env(sessions, client, owner, other, monkeypatch, app, request_dbs)


# -- the skill and its versions ---------------------------------------------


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


def _skill(env: Env, steps: list[dict[str, bytes]], name: str = "alpha") -> int:
    """A skill of the owner with one recorded version per step."""
    with env.sessions() as db:
        skill = UserSkill(user_id=env.owner, name=name, origin="custom")
        db.add(skill)
        db.flush()
        skill_id = int(skill.id)
        actor = ConfigActor.user(env.owner, entry_point="web")
        for number, files in enumerate(steps, start=1):
            _set_files(db, skill_id, files)
            kind = "create" if number == 1 else "save"
            assert (
                record_skill_version(db, skill_id=skill_id, actor=actor, kind=kind)
                == number
            )
            db.commit()
        db.commit()
    return skill_id


def _current(env: Env, skill_id: int) -> dict[str, bytes]:
    with env.sessions() as db:
        return {
            row.path: bytes(row.content)
            for row in db.execute(
                select(UserSkillFile.path, UserSkillFile.content).where(
                    UserSkillFile.skill_id == skill_id
                )
            )
        }


def _versions(env: Env, skill_id: int) -> list[SkillVersion]:
    with env.sessions() as db:
        return list(
            db.execute(
                select(SkillVersion)
                .where(SkillVersion.skill_id == skill_id)
                .order_by(SkillVersion.version_no)
            ).scalars()
        )


def _version_files(env: Env, version_id: int) -> dict[str, bytes]:
    with env.sessions() as db:
        return {
            row.path: bytes(row.content)
            for row in db.execute(
                select(SkillVersionFile.path, SkillBlob.content)
                .join(SkillBlob, SkillBlob.id == SkillVersionFile.blob_id)
                .where(SkillVersionFile.skill_version_id == version_id)
            )
        }


def _updated_by(env: Env, skill_id: int) -> int | None:
    with env.sessions() as db:
        return db.execute(
            select(UserSkill.updated_by_user_id).where(UserSkill.id == skill_id)
        ).scalar_one()


def _blob_count(env: Env, skill_id: int) -> int:
    with env.sessions() as db:
        return int(
            db.execute(
                select(func.count()).where(SkillBlob.skill_id == skill_id)
            ).scalar_one()
        )


def _assert_error(
    response: httpx.Response, surface: str, status: int, v1_code: str
) -> None:
    assert response.status_code == status, response.text
    if surface == "v1":
        assert response.json()["error"]["code"] == v1_code


TWO_VERSIONS = [{"SKILL.md": MD_1}, {"SKILL.md": MD_2}]


# -- who may read and restore -----------------------------------------------


# (case, caller, expected status)
VISIBILITY = [
    ("owner", "owner", 200),
    ("someone_else", "other", 404),
]


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize(
    ("caller", "status"),
    [case[1:] for case in VISIBILITY],
    ids=[case[0] for case in VISIBILITY],
)
async def test_who_may_read_and_restore(
    env: Env, surface: str, endpoint: str, caller: str, status: int
) -> None:
    skill_id = _skill(env, TWO_VERSIONS)
    user = env.owner if caller == "owner" else env.other

    response = await env.call(surface, endpoint, user=user, version_no=1)

    if status == 200:
        assert response.status_code == 200, response.text
    else:
        _assert_error(response, surface, status, "skill_not_found")
        assert len(_versions(env, skill_id)) == 2


# The web history routes. ``test_skills.py`` sends real requests with every
# kind of key to the ``/v1`` ones.
HISTORY_ROUTES = [
    (skill_hub.router, "GET", "/api/skill-hub/installed/{name}/versions"),
    (
        skill_hub.router,
        "GET",
        "/api/skill-hub/installed/{name}/versions/{version_no}",
    ),
    (skill_hub.router, "POST", "/api/skill-hub/installed/{name}/restore"),
    (skill_hub.router, "GET", "/api/skill-hub/deleted-records"),
]


@pytest.mark.parametrize(
    ("router", "method", "path"),
    HISTORY_ROUTES,
    ids=[f"{method} {path}" for _router, method, path in HISTORY_ROUTES],
)
def test_history_routes_authenticate_like_the_other_skill_routes(
    router: Any, method: str, path: str
) -> None:
    [route] = [
        route
        for route in router.routes
        if isinstance(route, APIRoute)
        and route.path == path
        and method in route.methods
    ]
    expected = (
        get_current_user if router is skill_hub.router else get_user_from_personal_key
    )
    defaults = inspect.signature(route.endpoint).parameters.values()
    assert expected in [getattr(p.default, "dependency", None) for p in defaults]


# -- missing versions and read failures -------------------------------------


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("endpoint", ["single", "restore"])
async def test_a_missing_version_is_404(env: Env, surface: str, endpoint: str) -> None:
    skill_id = _skill(env, TWO_VERSIONS)
    response = await env.call(surface, endpoint, version_no=3)
    _assert_error(response, surface, 404, "version_not_found")
    assert len(_versions(env, skill_id)) == 2


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize(
    ("endpoint", "reader"),
    [
        ("list", "version_page"),
        ("single", "get_skill_version"),
        ("restore", "version_files"),
    ],
)
async def test_a_read_failure_is_500(
    env: Env, surface: str, endpoint: str, reader: str
) -> None:
    skill_id = _skill(env, TWO_VERSIONS)

    def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("database unavailable")

    env.monkeypatch.setattr(skill_versions, reader, fail)
    response = await env.call(surface, endpoint)
    _assert_error(response, surface, 500, "internal_error")
    assert len(_versions(env, skill_id)) == 2


# -- the list and one version -----------------------------------------------


@pytest.mark.parametrize("surface", SURFACES)
async def test_changed_files_compare_with_the_previous_version_across_pages(
    env: Env, surface: str
) -> None:
    _skill(
        env,
        [
            {"SKILL.md": MD_1, "a.md": b"a", "b.md": b"b"},
            {"SKILL.md": MD_1, "a.md": b"a2", "c.md": b"c"},
            {"SKILL.md": MD_2, "a.md": b"a2", "c.md": b"c"},
            {"SKILL.md": MD_2, "c.md": b"c", "d.md": b"d"},
        ],
    )

    first = await env.call(surface, "list", params={"page": 1, "size": 2})
    second = await env.call(surface, "list", params={"page": 2, "size": 2})

    def changes(response: httpx.Response) -> list[tuple[int, dict[str, list[str]]]]:
        assert response.status_code == 200, response.text
        return [
            (item["version_no"], item["changed_files"])
            for item in response.json()["items"]
        ]

    assert first.json()["current_version_no"] == 4
    assert second.json()["current_version_no"] == 4
    assert changes(first) == [
        (4, {"added": ["d.md"], "removed": ["a.md"], "modified": []}),
        (3, {"added": [], "removed": [], "modified": ["SKILL.md"]}),
    ]
    assert changes(second) == [
        (2, {"added": ["c.md"], "removed": ["b.md"], "modified": ["a.md"]}),
        (1, {"added": [], "removed": [], "modified": []}),
    ]


@pytest.mark.parametrize("surface", SURFACES)
async def test_list_items_carry_who_and_through_which_entry_point(
    env: Env, surface: str
) -> None:
    _skill(env, TWO_VERSIONS)
    [newest, oldest] = (await env.call(surface, "list")).json()["items"]
    assert (newest["kind"], oldest["kind"]) == ("save", "create")
    assert newest["actor_kind"] == "user"
    assert newest["actor_user_id"] == env.owner
    assert newest["actor_source"] == "web"
    assert "actor_key_prefix" not in newest


@pytest.mark.parametrize("surface", SURFACES)
async def test_a_skill_without_versions_lists_none(env: Env, surface: str) -> None:
    _skill(env, [])
    body = (await env.call(surface, "list")).json()
    assert body["current_version_no"] == 0
    assert body["items"] == []


@pytest.mark.parametrize("surface", SURFACES)
async def test_one_version_lists_its_files_with_text_where_it_decodes(
    env: Env, surface: str
) -> None:
    binary = b"\xff\xfe\x00binary"
    _skill(
        env, [{"SKILL.md": MD_1}, {"SKILL.md": MD_2, "ref.md": b"r", "x.bin": binary}]
    )

    response = await env.call(surface, "single", version_no=2)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["version_no"] == 2
    assert body["changed_files"] == {
        "added": ["ref.md", "x.bin"],
        "removed": [],
        "modified": ["SKILL.md"],
    }
    assert body["files"] == [
        {
            "path": path,
            "size_bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
            "content": text,
        }
        for path, content, text in [
            ("SKILL.md", MD_2, MD_2.decode()),
            ("ref.md", b"r", "r"),
            ("x.bin", binary, None),
        ]
    ]


@pytest.mark.parametrize("surface", SURFACES)
async def test_recorded_times_carry_utc(env: Env, surface: str) -> None:
    skill_id = _skill(env, TWO_VERSIONS)
    sent = (await env.call(surface, "single", version_no=2)).json()["created_at"]

    parsed = datetime.fromisoformat(sent.replace("Z", "+00:00"))
    assert parsed.utcoffset() is not None
    assert parsed.utcoffset().total_seconds() == 0  # type: ignore[union-attr]
    stored = _versions(env, skill_id)[1].created_at
    if stored.tzinfo is None:
        stored = stored.replace(tzinfo=timezone.utc)
    assert parsed == stored


# -- restore ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("surface", "actor_kind", "key_prefix", "source"),
    [("web", "user", None, "web"), ("v1", "api_key", KEY_PREFIX, "v1")],
)
async def test_restore_writes_the_version_back_as_a_restore_version(
    env: Env,
    surface: str,
    actor_kind: str,
    key_prefix: str | None,
    source: str,
) -> None:
    first = {"SKILL.md": MD_1, "ref.md": b"r"}
    skill_id = _skill(env, [first, {"SKILL.md": MD_2, "other.md": b"o"}])
    blobs = _blob_count(env, skill_id)

    response = await env.call(surface, "restore", version_no=1)

    assert response.status_code == 200, response.text
    assert response.json() == {"version_no": 3, "restored_from": 1, "restored": True}
    assert _current(env, skill_id) == first
    # Version 1's contents are stored already.
    assert _blob_count(env, skill_id) == blobs
    assert _updated_by(env, skill_id) == env.owner
    versions = _versions(env, skill_id)
    assert [v.kind for v in versions] == ["create", "save", "restore"]
    restore = versions[2]
    assert (
        restore.actor_kind,
        restore.actor_user_id,
        restore.actor_key_prefix,
        restore.actor_source,
    ) == (actor_kind, env.owner, key_prefix, source)
    assert _version_files(env, int(restore.id)) == first
    listed = (await env.call(surface, "list")).json()
    assert listed["current_version_no"] == 3
    assert listed["items"][0]["changed_files"] == {
        "added": ["ref.md"],
        "removed": ["other.md"],
        "modified": ["SKILL.md"],
    }


@contextmanager
def _file_writes(env: Env) -> Iterator[list[str]]:
    """The statements that delete or insert ``user_skill_files`` rows."""
    statements: list[str] = []
    engine = env.sessions.kw["bind"]

    def collect(_conn: Any, _cursor: Any, statement: str, *_rest: Any) -> None:
        if re.match(
            r"\s*(DELETE\s+FROM|INSERT\s+INTO)\s+user_skill_files\b", statement, re.I
        ):
            statements.append(statement)

    event.listen(engine, "before_cursor_execute", collect)
    try:
        yield statements
    finally:
        event.remove(engine, "before_cursor_execute", collect)


@pytest.mark.parametrize("surface", SURFACES)
async def test_restoring_the_current_files_adds_no_version(
    env: Env, surface: str
) -> None:
    skill_id = _skill(env, [{"SKILL.md": MD_1}, {"SKILL.md": MD_2}, {"SKILL.md": MD_1}])

    with _file_writes(env) as file_writes:
        response = await env.call(surface, "restore", version_no=1)

    assert response.status_code == 200, response.text
    assert response.json() == {"version_no": 3, "restored_from": 1, "restored": False}
    assert file_writes == []
    assert len(_versions(env, skill_id)) == 3
    assert _current(env, skill_id) == {"SKILL.md": MD_1}
    assert _updated_by(env, skill_id) is None


# Each case: files written outside the writers before the restore of version
# 1, the response's ``restored``, and the kinds recorded after it.
OUTSIDE_CHANGES: dict[str, tuple[dict[str, bytes], bool, list[str]]] = {
    "different_files": (
        {"SKILL.md": MD_3, "x.md": b"x"},
        True,
        ["create", "save", "untracked", "restore"],
    ),
    "the_files_of_the_version": (
        {"SKILL.md": MD_1},
        False,
        ["create", "save", "untracked"],
    ),
}


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("case", OUTSIDE_CHANGES)
async def test_a_restore_first_records_files_changed_outside_the_writers(
    env: Env, surface: str, case: str
) -> None:
    outside, restored, kinds = OUTSIDE_CHANGES[case]
    skill_id = _skill(env, TWO_VERSIONS)
    with env.sessions() as db:
        _set_files(db, skill_id, outside)
        db.commit()

    with _file_writes(env) as file_writes:
        response = await env.call(surface, "restore", version_no=1)

    assert response.status_code == 200, response.text
    # The files already are the version's: no file row is touched.
    assert (file_writes == []) is (not restored)
    assert response.json() == {
        "version_no": len(kinds),
        "restored_from": 1,
        "restored": restored,
    }
    versions = _versions(env, skill_id)
    assert [v.kind for v in versions] == kinds
    assert versions[2].actor_source == "baseline"
    assert _version_files(env, int(versions[2].id)) == outside
    assert _current(env, skill_id) == {"SKILL.md": MD_1}


# Each case: what happens to the skill row after it was found and before the
# restore locks it.
def _given_to_someone_else(db: Session, env: Env, skill_id: int) -> None:
    db.execute(
        update(UserSkill).where(UserSkill.id == skill_id).values(user_id=env.other)
    )


def _renamed(db: Session, env: Env, skill_id: int) -> None:
    db.execute(update(UserSkill).where(UserSkill.id == skill_id).values(name="beta"))


def _deleted_row(db: Session, env: Env, skill_id: int) -> None:
    db.execute(delete(UserSkill).where(UserSkill.id == skill_id))


ROW_CHANGES: dict[str, Callable[[Session, Env, int], None]] = {
    "given_to_someone_else": _given_to_someone_else,
    "renamed": _renamed,
    "deleted": _deleted_row,
}


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("change", ROW_CHANGES)
async def test_a_restore_rechecks_the_owner_and_name_under_the_lock(
    env: Env, surface: str, change: str
) -> None:
    skill_id = _skill(env, TWO_VERSIONS)
    real = skill_versions.version_files

    def read_files_then_change(db: Session, *args: Any, **kwargs: Any) -> Any:
        # The restore has found the skill and read the version's files; the
        # row changes before it locks the row. (Deleting it any earlier would
        # take the versions with it, and the restore would stop at the
        # missing version instead.)
        found = real(db, *args, **kwargs)
        with env.sessions() as other_db:
            ROW_CHANGES[change](other_db, env, skill_id)
            other_db.commit()
        return found

    env.monkeypatch.setattr(skill_versions, "version_files", read_files_then_change)

    response = await env.call(surface, "restore", version_no=1)

    _assert_error(response, surface, 404, "skill_not_found")
    # Nothing was written: no version beyond the two (a deleted row takes its
    # versions with it, on SQLite as on PostgreSQL).
    assert {v.kind for v in _versions(env, skill_id)} <= {"create", "save"}
    if change != "deleted":
        assert _current(env, skill_id) == {"SKILL.md": MD_2}


# Each case lowers a limit the write checks apply, so version 1 no longer
# passes them.
REFUSALS: dict[str, tuple[str, int]] = {
    "size_budget": ("_MAX_DOWNLOAD_BYTES", len(MD_1) + 1),
    "skill_md_characters": ("_MAX_SKILL_MD_CHARS", len(MD_1) - 1),
}


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("refusal", REFUSALS)
async def test_restoring_a_version_the_write_checks_now_refuse_is_400(
    env: Env, surface: str, refusal: str
) -> None:
    first = {"SKILL.md": MD_1, "ref.md": b"0123456789"}
    skill_id = _skill(env, [first, {"SKILL.md": MD_2}])
    blobs = _blob_count(env, skill_id)
    limit, value = REFUSALS[refusal]
    env.monkeypatch.setattr(skill_hub, limit, value)

    response = await env.call(surface, "restore", version_no=1)

    _assert_error(response, surface, 400, "invalid_input")
    assert _current(env, skill_id) == {"SKILL.md": MD_2}
    assert [v.kind for v in _versions(env, skill_id)] == ["create", "save"]
    assert _blob_count(env, skill_id) == blobs


# -- where the reads run ------------------------------------------------------


@pytest.mark.parametrize(
    ("endpoint", "reader"),
    [("list", "read_version_page"), ("single", "read_version")],
)
async def test_web_reads_run_in_a_worker_with_their_own_session(
    env: Env, endpoint: str, reader: str
) -> None:
    _skill(env, TWO_VERSIONS)
    real = getattr(skill_management, reader)
    calls: list[tuple[bool, bool, int]] = []

    def spy(db: Session, **kwargs: Any) -> Any:
        [request_db] = env.request_dbs
        calls.append(
            (db is request_db, request_db.in_transaction(), threading.get_ident())
        )
        return real(db, **kwargs)

    env.monkeypatch.setattr(skill_management, reader, spy)
    response = await env.call("web", endpoint)

    assert response.status_code == 200, response.text
    [(same_session, request_in_transaction, thread)] = calls
    assert not same_session
    assert not request_in_transaction
    assert thread != threading.get_ident()


# -- request validation -------------------------------------------------------


# Each case: the endpoint, the query parameters and the version number sent.
# The version number is in the path of ``single`` and in the body of
# ``restore``.
OUT_OF_RANGE: list[tuple[str, dict[str, Any], int]] = [
    ("list", {"page": 0}, 1),
    ("list", {"page": SKILL_VERSIONS_MAX_PAGE + 1}, 1),
    ("list", {"size": 0}, 1),
    ("list", {"size": 101}, 1),
    ("single", {}, 0),
    ("single", {}, SKILL_VERSION_NO_MAX + 1),
    ("restore", {}, 0),
    ("restore", {}, SKILL_VERSION_NO_MAX + 1),
]


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize(
    ("endpoint", "params", "version_no"),
    OUT_OF_RANGE,
    ids=[f"{e}-{p or v}" for e, p, v in OUT_OF_RANGE],
)
async def test_out_of_range_parameters_are_422(
    env: Env,
    surface: str,
    endpoint: str,
    params: dict[str, Any],
    version_no: int,
) -> None:
    skill_id = _skill(env, TWO_VERSIONS)
    response = await env.call(
        surface, endpoint, version_no=version_no, params=params or None
    )
    _assert_error(response, surface, 422, "invalid_input")
    assert len(_versions(env, skill_id)) == 2


# -- deleted skills ---------------------------------------------------------

DELETED_RECORDS = "/api/skill-hub/deleted-records"


def _record_deletion(
    env: Env, owner: int, name: str, *, team_id: int | None = None
) -> None:
    with env.sessions() as db:
        config_operations.record_skill_operation(
            db,
            action="skill_delete",
            actor=ConfigActor(
                "user", user_id=owner, key_prefix=KEY_PREFIX, entry_point="web"
            ),
            skill_id=1,
            target_name=name,
            owner_user_id=owner,
            team_id=team_id,
        )
        db.commit()


async def _deleted(env: Env, user: int) -> httpx.Response:
    return await env.client.get(DELETED_RECORDS, headers={"X-Test-User": str(user)})


async def test_the_owner_sees_their_own_deleted_skills(env: Env) -> None:
    _record_deletion(env, env.owner, "first")
    _record_deletion(env, env.owner, "second")
    response = await _deleted(env, env.owner)

    assert response.status_code == 200, response.text
    body = response.json()
    assert [row["target_name"] for row in body] == ["second", "first"]
    assert body[0]["actor_kind"] == "user"
    assert body[0]["actor_user_id"] == env.owner
    assert body[0]["actor_source"] == "web"
    assert "actor_key_prefix" not in body[0]
    assert "skill_id" not in body[0]
    assert body[0]["created_at"].endswith(("Z", "+00:00"))


async def test_another_users_deleted_skill_is_not_listed(env: Env) -> None:
    _record_deletion(env, env.owner, "mine")
    response = await _deleted(env, env.other)
    assert response.status_code == 200
    assert response.json() == []


async def test_a_team_skill_deletion_is_not_listed(env: Env) -> None:
    _record_deletion(env, env.owner, "shared", team_id=7)
    response = await _deleted(env, env.owner)
    assert response.status_code == 200
    assert response.json() == []


async def test_no_deleted_skills_is_an_empty_list(env: Env) -> None:
    response = await _deleted(env, env.owner)
    assert response.status_code == 200
    assert response.json() == []


async def test_agent_operations_are_not_listed_as_deleted_skills(env: Env) -> None:
    with env.sessions() as db:
        agent = Agent(user_id=env.owner, name="bot")
        db.add(agent)
        db.commit()
        config_operations.record_agent_operation(
            db,
            action="delete",
            actor=ConfigActor("user", user_id=env.owner, entry_point="web"),
            agent_id=int(agent.id),
            target_name="bot",
            owner_user_id=env.owner,
            team_id=None,
        )
        db.commit()
    response = await _deleted(env, env.owner)
    assert response.status_code == 200
    assert response.json() == []


async def test_a_failure_listing_deleted_skills_is_500(env: Env) -> None:
    def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("database unavailable")

    env.monkeypatch.setattr(config_operations, "list_skill_deletions", fail)
    response = await _deleted(env, env.owner)
    assert response.status_code == 500
    assert response.json() == {"detail": "Failed to list deleted skills"}


async def test_each_filter_condition_excludes_rows_on_its_own(env: Env) -> None:
    with env.sessions() as db:
        agent = Agent(user_id=env.owner, name="bot")
        db.add(agent)
        db.commit()
        base = {
            "actor_kind": "user",
            "actor_user_id": env.owner,
            "owner_user_id": env.owner,
            "team_id": None,
        }
        db.execute(
            insert(ConfigOperation),
            [
                # A skill row whose action is not a deletion.
                {
                    **base,
                    "target_type": "skill",
                    "action": "skill_other",
                    "skill_id": 1,
                    "target_name": "wrong-action",
                },
                # A deletion action on an agent row.
                {
                    **base,
                    "target_type": "agent",
                    "action": "skill_delete",
                    "agent_id": int(agent.id),
                    "target_name": "wrong-target",
                },
            ],
        )
        db.commit()
    _record_deletion(env, env.owner, "kept")

    response = await _deleted(env, env.owner)

    assert response.status_code == 200
    assert [row["target_name"] for row in response.json()] == ["kept"]


@pytest.mark.parametrize(
    "params",
    [
        {"page": 0},
        {"page": SKILL_VERSIONS_MAX_PAGE + 1},
        {"size": 0},
        {"size": 101},
    ],
    ids=lambda params: "-".join(f"{k}={v}" for k, v in params.items()),
)
async def test_out_of_range_deleted_records_parameters_are_422(
    env: Env, params: dict[str, int]
) -> None:
    response = await env.client.get(
        DELETED_RECORDS, headers={"X-Test-User": str(env.owner)}, params=params
    )
    assert response.status_code == 422, response.text


# -- the request Session cannot be handed off -----------------------------------

HANDOFF_ROUTES = [
    ("list", "GET", "/api/skill-hub/installed/alpha/versions"),
    ("single", "GET", "/api/skill-hub/installed/alpha/versions/1"),
    ("deleted", "GET", DELETED_RECORDS),
    ("restore", "POST", "/api/skill-hub/installed/alpha/restore"),
]


@pytest.mark.parametrize(
    ("method", "path"),
    [route[1:] for route in HANDOFF_ROUTES],
    ids=[route[0] for route in HANDOFF_ROUTES],
)
async def test_a_session_handoff_failure_reaches_its_handler(
    env: Env, method: str, path: str
) -> None:
    skill_id = _skill(env, TWO_VERSIONS)

    def user_with_a_pending_write(
        x_test_user: int = Header(), db: Session = Depends(get_db)
    ) -> Any:
        # A write that is not committed: the request Session cannot give up
        # its connection, so the real handoff fails.
        db.add(User(username="pending", password_hash="x", is_admin=False))
        return User(id=x_test_user)

    env.app.dependency_overrides[get_current_user] = user_with_a_pending_write
    response = await env.client.request(
        method,
        path,
        headers={"X-Test-User": str(env.owner)},
        json={"version_no": 1} if method == "POST" else None,
    )

    assert response.status_code == 500
    assert response.json() == {"detail": "Skill runtime is temporarily unavailable."}
    assert len(_versions(env, skill_id)) == 2
