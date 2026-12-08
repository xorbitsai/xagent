"""``config_operations`` rows written for agent actions.

Every dialect-sensitive case runs on SQLite (with the repository's connection
pragmas, so foreign keys are enforced) and on PostgreSQL. The PostgreSQL half
comes from ``disposable_database_factory``, which reads
``XAGENT_TEST_POSTGRES_URL`` and skips when it is unset.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, event, select, text
from sqlalchemy.orm import Session, sessionmaker

from tests.shared.postgres_disposable import disposable_database_factory
from xagent.db.sqlite import apply_sqlite_concurrency_pragmas
from xagent.web.models.agent import Agent
from xagent.web.models.agent_version import AgentVersion
from xagent.web.models.config_operation import ConfigOperation
from xagent.web.models.database import Base
from xagent.web.models.user import User
from xagent.web.services import agent_team_scope
from xagent.web.services.agent_management import AgentManagementService
from xagent.web.services.agent_store import AgentStore
from xagent.web.services.agent_team_scope import AgentTeamScope
from xagent.web.services.agent_versions import (
    ConfigActor,
    SystemWrite,
    apply_agent_change,
)
from xagent.web.services.config_operations import AGENT_ACTIONS

TEAM_ID = 7
SCOPE = AgentTeamScope(team_id=TEAM_ID, is_team_admin=True)

COLUMNS = (
    "action",
    "target_type",
    "agent_id",
    "skill_id",
    "target_name",
    "previous_name",
    "owner_user_id",
    "team_id",
    "version_no",
    "changed_fields",
    "actor_kind",
    "actor_user_id",
    "actor_key_prefix",
    "actor_source",
)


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
    yield from _sqlite_sessions(tmp_path / "operations.db")


@pytest.fixture()
def pg_sessions() -> Iterator[sessionmaker[Session]]:
    with disposable_database_factory("xagent_config_operations") as make_database:
        engine = make_database("o")
        Base.metadata.create_all(engine)
        yield sessionmaker(autocommit=False, autoflush=False, bind=engine)


@pytest.fixture(
    params=["sqlite", pytest.param("postgresql", marks=pytest.mark.postgresql)]
)
def sessions(request: pytest.FixtureRequest) -> sessionmaker[Session]:
    name = "sqlite_sessions" if request.param == "sqlite" else "pg_sessions"
    return request.getfixturevalue(name)


@pytest.fixture(autouse=True)
def team_admin_scope() -> Iterator[None]:
    """Every user is an admin of team ``TEAM_ID``; needed by visibility and
    promotion, and harmless to personal agents (they resolve by user id)."""
    agent_team_scope.set_agent_team_scope_hook(lambda _db, _user_id: SCOPE)
    try:
        yield
    finally:
        agent_team_scope.set_agent_team_scope_hook(None)


def _user(db: Session, name: str = "owner") -> int:
    user = User(username=name, password_hash="x", is_admin=False)
    db.add(user)
    db.commit()
    return int(user.id)


def _web(user_id: int) -> ConfigActor:
    return ConfigActor.user(user_id, entry_point="web")


def _create(db: Session, user_id: int, name: str = "a", **fields: Any) -> int:
    agent = AgentStore(db).create_agent(
        user_id=user_id,
        name=name,
        description="d",
        instructions="v1",
        actor=_web(user_id),
        **fields,
    )
    return int(agent.id)


def _rows(db: Session, after_id: int = 0) -> list[dict[str, Any]]:
    table = ConfigOperation.__table__
    return [
        {column: row[column] for column in COLUMNS}
        for row in db.execute(
            select(table).where(table.c.id > after_id).order_by(table.c.id)
        ).mappings()
    ]


def _last_id(db: Session) -> int:
    table = ConfigOperation.__table__
    return int(db.execute(select(table.c.id).order_by(table.c.id.desc())).scalar() or 0)


def _expected(user_id: int, agent_id: int | None, **values: Any) -> dict[str, Any]:
    """A row as written by a web action of ``user_id`` on a personal agent
    named ``a``; ``values`` overrides columns."""
    row = {
        "target_type": "agent",
        "agent_id": agent_id,
        "skill_id": None,
        "target_name": "a",
        "previous_name": None,
        "owner_user_id": user_id,
        "team_id": None,
        "version_no": None,
        "changed_fields": None,
        "actor_kind": "user",
        "actor_user_id": user_id,
        "actor_key_prefix": None,
        "actor_source": "web",
    }
    row.update(values)
    return row


@dataclass(frozen=True)
class Case:
    """``setup`` prepares an agent and returns its id; ``act`` performs the
    action and commits; ``expected`` lists the rows ``act`` adds."""

    setup: Callable[[Session, int], int | None]
    act: Callable[[Session, int, int | None], None]
    expected: Callable[[int, int | None], list[dict[str, Any]]]


def _save(db: Session, user_id: int, agent_id: int, updates: dict[str, Any]) -> None:
    saved = AgentStore(db).update_agent_fields(
        user_id, agent_id, updates, actor=_web(user_id)
    )
    assert saved is not None


def _untracked_setup(db: Session, user_id: int) -> int:
    agent_id = _create(db, user_id)
    db.execute(
        text("UPDATE agents SET instructions = 'raw' WHERE id = :id"), {"id": agent_id}
    )
    db.commit()
    return agent_id


def _system_rewrite(db: Session, _user_id: int, agent_id: int | None) -> None:
    assert agent_id is not None
    result = apply_agent_change(
        db,
        agent_id,
        {"instructions": "rewritten"},
        actor=ConfigActor.system("migration"),
        authority=SystemWrite(),
    )
    assert result.status == "applied"
    db.commit()


def _delete(db: Session, user_id: int, agent_id: int | None) -> None:
    assert agent_id is not None
    user = db.get(User, user_id)
    assert user is not None
    result = AgentManagementService(db).delete_agent(
        actor=user, agent_id=agent_id, config_actor=_web(user_id)
    )
    assert result is not None


def _promoted(db: Session, user_id: int) -> int:
    agent_id = _create(db, user_id)
    assert AgentStore(db).promote_agent_to_team(user_id, agent_id, SCOPE)
    return agent_id


def _published(db: Session, user_id: int) -> int:
    agent_id = _create(db, user_id)
    assert AgentStore(db).publish_agent(user_id, agent_id)
    return agent_id


CASES: dict[str, Case] = {
    "save": Case(
        _create,
        lambda db, u, a: _save(db, u, a, {"instructions": "v2"}),
        lambda u, a: [
            _expected(
                u, a, action="save", version_no=2, changed_fields=["instructions"]
            )
        ],
    ),
    "system_rewrite": Case(
        _create,
        _system_rewrite,
        lambda u, a: [
            _expected(
                u,
                a,
                action="system_rewrite",
                version_no=2,
                changed_fields=["instructions"],
                actor_kind="system",
                actor_user_id=None,
                actor_source="migration",
            )
        ],
    ),
    "untracked_detected": Case(
        _untracked_setup,
        # Equal to the stored value: no change, only the baseline check.
        lambda db, u, a: _save(db, u, a, {"instructions": "raw"}),
        lambda u, a: [
            _expected(
                u,
                a,
                action="untracked_detected",
                version_no=2,
                actor_kind="system",
                actor_user_id=None,
                actor_source="baseline",
            )
        ],
    ),
    "create": Case(
        lambda db, u: None,
        lambda db, u, a: _create(db, u) and None,
        # The created agent's id is the first one: every case starts empty.
        lambda u, a: [_expected(u, 1, action="create", version_no=1)],
    ),
    # No version is recorded: the row stays at version 1.
    "rename": Case(
        _create,
        lambda db, u, a: _save(db, u, a, {"name": "b", "description": "new"}),
        lambda u, a: [
            _expected(
                u,
                a,
                action="rename",
                target_name="b",
                previous_name="a",
                version_no=1,
                changed_fields=["name", "description"],
            )
        ],
    ),
    "avatar": Case(
        _create,
        lambda db, u, a: _save(db, u, a, {"logo_url": "/logos/x.png"}),
        lambda u, a: [
            _expected(u, a, action="avatar", version_no=1, changed_fields=["logo_url"])
        ],
    ),
    "visibility": Case(
        _create,
        lambda db, u, a: _save(db, u, a, {"visibility": "admins"}),
        lambda u, a: [
            _expected(
                u, a, action="visibility", version_no=1, changed_fields=["visibility"]
            )
        ],
    ),
    "delete": Case(
        _create,
        _delete,
        # The agent is gone, so the row's agent_id is NULL.
        lambda u, a: [_expected(u, None, action="delete")],
    ),
    "promote_team": Case(
        _create,
        lambda db, u, a: (
            AgentStore(db).promote_agent_to_team(u, a, SCOPE, actor=_web(u)) and None
        ),
        lambda u, a: [
            _expected(
                u, a, action="promote_team", team_id=TEAM_ID, changed_fields=["team_id"]
            )
        ],
    ),
    "demote_personal": Case(
        _promoted,
        lambda db, u, a: (
            AgentStore(db).demote_agent_to_personal(u, a, actor=_web(u)) and None
        ),
        # Recorded under the team the agent left.
        lambda u, a: [
            _expected(
                u,
                a,
                action="demote_personal",
                team_id=TEAM_ID,
                changed_fields=["team_id"],
            )
        ],
    ),
    "publish": Case(
        _create,
        lambda db, u, a: AgentStore(db).publish_agent(u, a, actor=_web(u)) and None,
        lambda u, a: [_expected(u, a, action="publish", changed_fields=["status"])],
    ),
    "unpublish": Case(
        _published,
        lambda db, u, a: AgentStore(db).unpublish_agent(u, a, actor=_web(u)) and None,
        lambda u, a: [_expected(u, a, action="unpublish", changed_fields=["status"])],
    ),
}


# Calls that change less than their action's case, or nothing.
PARTIAL_CASES: dict[str, Case] = {
    "description_only": Case(
        _create,
        lambda db, u, a: _save(db, u, a, {"description": "new"}),
        lambda u, a: [
            _expected(
                u, a, action="rename", version_no=1, changed_fields=["description"]
            )
        ],
    ),
    "promote_visibility_only": Case(
        _promoted,
        lambda db, u, a: (
            AgentStore(db).promote_agent_to_team(
                u, a, SCOPE, visibility="admins", actor=_web(u)
            )
            and None
        ),
        lambda u, a: [
            _expected(
                u,
                a,
                action="visibility",
                team_id=TEAM_ID,
                changed_fields=["visibility"],
            )
        ],
    ),
    "promote_unchanged": Case(
        _promoted,
        lambda db, u, a: (
            AgentStore(db).promote_agent_to_team(u, a, SCOPE, actor=_web(u)) and None
        ),
        lambda u, a: [],
    ),
    "publish_published": Case(
        _published,
        lambda db, u, a: AgentStore(db).publish_agent(u, a, actor=_web(u)) and None,
        lambda u, a: [],
    ),
    "unpublish_draft": Case(
        _create,
        lambda db, u, a: AgentStore(db).unpublish_agent(u, a, actor=_web(u)) and None,
        lambda u, a: [],
    ),
}


def test_every_action_has_a_case() -> None:
    assert len(AGENT_ACTIONS) == 12
    assert set(CASES) == set(AGENT_ACTIONS)


@pytest.mark.parametrize("name", [*AGENT_ACTIONS, *PARTIAL_CASES])
def test_each_call_writes_exactly_its_rows(
    sessions: sessionmaker[Session], name: str
) -> None:
    case = {**CASES, **PARTIAL_CASES}[name]
    with sessions() as db:
        user_id = _user(db)
        agent_id = case.setup(db, user_id)
        before = _last_id(db)
        case.act(db, user_id, agent_id)
    with sessions() as db:
        rows = _rows(db, before)

    assert rows == case.expected(user_id, agent_id)


def test_content_and_name_in_one_save_write_two_rows(
    sessions: sessionmaker[Session],
) -> None:
    with sessions() as db:
        user_id = _user(db)
        agent_id = _create(db, user_id)
        before = _last_id(db)
        _save(db, user_id, agent_id, {"instructions": "v2", "name": "b"})
        rows = _rows(db, before)

    assert rows == [
        _expected(
            user_id,
            agent_id,
            action="save",
            target_name="b",
            version_no=2,
            changed_fields=["instructions"],
        ),
        _expected(
            user_id,
            agent_id,
            action="rename",
            target_name="b",
            previous_name="a",
            version_no=2,
            changed_fields=["name"],
        ),
    ]


def test_rows_never_hold_field_values(sessions: sessionmaker[Session]) -> None:
    secret = "PROMPT-SECRET-4711"
    with sessions() as db:
        user_id = _user(db)
        agent_id = _create(db, user_id)
        _save(
            db,
            user_id,
            agent_id,
            {"instructions": secret, "logo_url": f"/{secret}.png", "name": "b"},
        )
        rows = [
            dict(row)
            for row in db.execute(select(ConfigOperation.__table__)).mappings()
        ]

    assert rows
    assert all(secret not in repr(row) for row in rows)


def _table_state(db: Session) -> dict[str, list[tuple[Any, ...]]]:
    state = {}
    for model in (Agent, AgentVersion, ConfigOperation):
        table = model.__table__
        state[table.name] = [
            tuple(row) for row in db.execute(select(table).order_by(table.c.id)).all()
        ]
    return state


@pytest.mark.parametrize("action", AGENT_ACTIONS)
def test_failed_row_write_undoes_the_action(
    sessions: sessionmaker[Session], action: str
) -> None:
    case = CASES[action]
    with sessions() as db:
        user_id = _user(db)
        agent_id = case.setup(db, user_id)
        before = _table_state(db)
        db.rollback()
        engine = db.get_bind()

        def refuse(_conn, _cursor, statement, *_args):  # type: ignore[no-untyped-def]
            if statement.lstrip().upper().startswith("INSERT INTO CONFIG_OPERATIONS"):
                raise RuntimeError("operation row refused")

        event.listen(engine, "before_cursor_execute", refuse)
        try:
            with pytest.raises(RuntimeError, match="operation row refused"):
                case.act(db, user_id, agent_id)
        finally:
            event.remove(engine, "before_cursor_execute", refuse)
        db.rollback()
    with sessions() as db:
        after = _table_state(db)

    assert after == before


def _parameters(method: Any) -> list[tuple[str, Any, Any]]:
    return [
        (p.name, p.kind, p.default)
        for p in list(inspect.signature(method).parameters.values())[1:]
    ]


POSITIONAL = inspect.Parameter.POSITIONAL_OR_KEYWORD
KEYWORD = inspect.Parameter.KEYWORD_ONLY
EMPTY = inspect.Parameter.empty


@pytest.mark.parametrize(
    ("method", "previous", "added"),
    [
        (
            AgentStore.promote_agent_to_team,
            [
                ("user_id", POSITIONAL, EMPTY),
                ("agent_id", POSITIONAL, EMPTY),
                ("scope", POSITIONAL, EMPTY),
                ("visibility", KEYWORD, "team"),
            ],
            "actor",
        ),
        (
            AgentStore.demote_agent_to_personal,
            [("user_id", POSITIONAL, EMPTY), ("agent_id", POSITIONAL, EMPTY)],
            "actor",
        ),
        (
            AgentStore.publish_agent,
            [("user_id", POSITIONAL, EMPTY), ("agent_id", POSITIONAL, EMPTY)],
            "actor",
        ),
        (
            AgentStore.unpublish_agent,
            [("user_id", POSITIONAL, EMPTY), ("agent_id", POSITIONAL, EMPTY)],
            "actor",
        ),
        (
            AgentManagementService.delete_agent,
            [("actor", KEYWORD, EMPTY), ("agent_id", KEYWORD, EMPTY)],
            "config_actor",
        ),
    ],
)
def test_actor_parameters_are_optional_and_trailing(
    method: Any, previous: list[tuple[str, Any, Any]], added: str
) -> None:
    assert _parameters(method) == [*previous, (added, KEYWORD, None)]


def test_store_actions_without_actor_record_unspecified(
    sqlite_sessions: sessionmaker[Session],
) -> None:
    with sqlite_sessions() as db:
        user_id = _user(db)
        agent_id = _create(db, user_id)
        before = _last_id(db)
        AgentStore(db).publish_agent(user_id, agent_id)
        rows = _rows(db, before)

    assert [(r["action"], r["actor_kind"], r["actor_user_id"]) for r in rows] == [
        ("publish", "unspecified", None)
    ]
