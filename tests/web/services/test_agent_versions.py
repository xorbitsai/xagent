"""Agent version rows written by ``apply_agent_change`` and its committing wrapper.

The fixtures run every dialect-sensitive test on SQLite (with the repository's
connection pragmas, so foreign keys are enforced) and on PostgreSQL. The
PostgreSQL half comes from ``disposable_database_factory``, which reads
``XAGENT_TEST_POSTGRES_URL`` and skips when it is unset.
"""

from __future__ import annotations

import ast
import inspect
import shutil
import subprocess
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import create_engine, event, func, insert, select, text
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session, sessionmaker

from tests.shared.postgres_disposable import disposable_database_factory
from xagent.db.sqlite import apply_sqlite_concurrency_pragmas
from xagent.web.api import agents as agents_api
from xagent.web.api.v1 import agents as v1_agents
from xagent.web.api.v1.deps import PersonalApiKeySnapshot, UserPrincipalSnapshot
from xagent.web.models.agent import Agent
from xagent.web.models.agent_version import AgentVersion
from xagent.web.models.config_operation import ConfigOperation
from xagent.web.models.database import Base
from xagent.web.models.task import Task
from xagent.web.models.user import User
from xagent.web.schemas.v1 import V1AgentCreateRequest, V1AgentTemplateCreateRequest
from xagent.web.services import agent_versions
from xagent.web.services.agent_store import AgentStore
from xagent.web.services.agent_versions import (
    EMPTY_EQUIVALENT,
    ORDER_INSENSITIVE,
    VERSIONED_FIELDS,
    AppliedChange,
    ConfigActor,
    OwnedBy,
    PendingVersionedChange,
    SessionBoundaryError,
    SystemWrite,
    VersionOneMismatch,
    _record_agent_created,
    apply_agent_change,
    model_slot_is_unset,
    rewrite_agent_references,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
WEB = ConfigActor.user(1, entry_point="web")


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
    yield from _sqlite_sessions(tmp_path / "versions.db")


@pytest.fixture()
def pg_sessions() -> Iterator[sessionmaker[Session]]:
    with disposable_database_factory("xagent_agent_versions") as make_database:
        engine = make_database("v")
        Base.metadata.create_all(engine)
        yield sessionmaker(autocommit=False, autoflush=False, bind=engine)


@pytest.fixture(
    params=["sqlite", pytest.param("postgresql", marks=pytest.mark.postgresql)]
)
def sessions(request: pytest.FixtureRequest) -> sessionmaker[Session]:
    name = "sqlite_sessions" if request.param == "sqlite" else "pg_sessions"
    return request.getfixturevalue(name)


def _user(db: Session, name: str = "owner") -> int:
    user = User(username=name, password_hash="x", is_admin=False)
    db.add(user)
    db.commit()
    return int(user.id)


def _agent(db: Session, user_id: int, name: str = "a", **fields: Any) -> int:
    """An agent as it exists when it predates versioning: no version rows.

    Most cases here exercise the save path's baseline check from that state;
    agents created with their first version are covered under "creating an
    agent" below.
    """
    values: dict[str, Any] = {
        "description": None,
        "instructions": "v1",
        "tool_categories": ["basic_tools"],
        **fields,
    }
    agent = AgentStore(db).add_agent(user_id=user_id, name=name, **values)
    db.execute(
        AgentVersion.__table__.delete().where(
            AgentVersion.__table__.c.agent_id == agent.id
        )
    )
    db.commit()
    return int(agent.id)


def _versions(db: Session, agent_id: int) -> list[AgentVersion]:
    return list(
        db.execute(
            select(AgentVersion)
            .where(AgentVersion.agent_id == agent_id)
            .order_by(AgentVersion.version_no)
        ).scalars()
    )


def _row_content(db: Session, agent_id: int) -> dict[str, Any]:
    row = (
        db.execute(select(Agent.__table__).where(Agent.__table__.c.id == agent_id))
        .mappings()
        .one()
    )
    return {field: row[field] for field in VERSIONED_FIELDS}


def _save(db: Session, user_id: int, agent_id: int, updates: dict[str, Any]) -> Any:
    return AgentStore(db).update_agent_fields(
        user_id, agent_id, updates, actor=ConfigActor.user(user_id, entry_point="web")
    )


# -- constants and canonical form ------------------------------------------


def test_versioned_field_constants() -> None:
    assert len(VERSIONED_FIELDS) == 10
    assert set(VERSIONED_FIELDS) <= set(Agent.__table__.c.keys())
    assert "tool_categories" not in EMPTY_EQUIVALENT
    assert "knowledge_bases" not in ORDER_INSENSITIVE
    assert "suggested_prompts" not in ORDER_INSENSITIVE
    assert EMPTY_EQUIVALENT <= set(VERSIONED_FIELDS)
    assert ORDER_INSENSITIVE <= set(VERSIONED_FIELDS)


PCF_A = [{"name": "site", "max_length": 100, "description": None}]
PCF_B = [{"name": "site", "max_length": 200, "description": None}]

# Stored model slot values and whether each is unset (model_slot_is_unset).
SLOT_VALUES_UNSET: list[tuple[Any, bool]] = [
    (None, True),
    (False, True),
    ("", True),
    (0, True),
    (0.0, False),
    ([], False),
    ({}, False),
    (True, False),
    (1.0, False),
    ("0", False),
    (1, False),
]

# field -> (stored value, requested value, is it a new version?)
CANONICAL_MATRIX: dict[str, list[tuple[Any, Any, bool]]] = {
    "instructions": [
        (None, "", False),
        ("v1", "  v1\n", False),
        ("v1", "v2", True),
    ],
    "execution_mode": [("graph", "graph", False), ("graph", "flash", True)],
    "prompt_context_fields": [
        (None, [], False),
        (PCF_A, [dict(PCF_A[0])], False),
        (PCF_A, PCF_B, True),
    ],
    "suggested_prompts": [
        (None, [], False),
        (["a", "b"], ["a", "b"], False),
        (["a", "b"], ["b", "a"], True),
        (["a", ""], ["a"], True),
    ],
    "skills": [
        (None, [], False),
        (["a", "b"], ["b", "a"], False),
        (["a"], ["a", "c"], True),
    ],
    "models": [
        (None, {}, False),
        ({"general": 1, "compact": None}, {"general": 1}, False),
        ({"general": 1}, {"general": 2}, True),
        # Compared as JSON: ``True`` and ``1.0`` do not name model 1.
        ({"general": True}, {"general": 1}, True),
        ({"general": 1.0}, {"general": 1}, True),
        # Clearing a slot, with ``None`` or by leaving it out, is a change
        # only when the stored value is not unset (model_slot_is_unset).
        ({"general": 0}, {"general": None}, False),
        ({"general": 0}, {}, False),
        ({"general": False}, {"general": None}, False),
        ({"general": False}, {}, False),
        ({"general": ""}, {"general": None}, False),
        ({"general": ""}, {}, False),
        ({"general": 0.0}, {"general": None}, True),
        ({"general": 0.0}, {}, True),
        ({"general": []}, {"general": None}, True),
        ({"general": []}, {}, True),
        ({"general": {}}, {"general": None}, True),
        ({"general": {}}, {}, True),
    ],
    "knowledge_bases": [
        (None, [], False),
        (["a", "b"], ["a", "b"], False),
        (["a", "b"], ["b", "a"], True),
        (["a"], ["b"], True),
    ],
    "tool_categories": [
        (None, [], True),
        ([], None, True),
        (["a", "b"], ["b", "a"], False),
        (["a"], ["b"], True),
    ],
    "tool_choice": [
        (None, None, False),
        ("auto", "auto", False),
        (None, "auto", True),
        ("auto", "required", True),
        ("required", None, True),
    ],
    "reasoning_effort": [
        (None, None, False),
        ("low", "low", False),
        (None, "off", True),
        ("low", "high", True),
        ("off", None, True),
    ],
}


def test_canonical_matrix_covers_every_versioned_field() -> None:
    assert set(CANONICAL_MATRIX) == set(VERSIONED_FIELDS)


@pytest.mark.parametrize(
    ("value", "unset"),
    SLOT_VALUES_UNSET,
    ids=[repr(value) for value, _ in SLOT_VALUES_UNSET],
)
def test_model_slot_unset_rule(value: Any, unset: bool) -> None:
    assert model_slot_is_unset(value) is unset


def test_models_matrix_follows_the_unset_rule() -> None:
    """Every clear-a-slot row of the matrix expects a change exactly when the
    stored value is not unset."""
    clears = [
        (stored["general"], new)
        for stored, requested, new in CANONICAL_MATRIX["models"]
        if isinstance(stored, dict)
        and list(stored) == ["general"]
        and requested in ({"general": None}, {})
    ]
    assert len(clears) == 12
    for value, new in clears:
        assert new is (not model_slot_is_unset(value)), value


@pytest.mark.parametrize(
    ("field", "stored", "requested", "is_new_version"),
    [
        (field, stored, requested, new)
        for field, cases in CANONICAL_MATRIX.items()
        for stored, requested, new in cases
    ],
)
def test_canonical_form_decides_new_versions(
    sqlite_sessions: sessionmaker[Session],
    field: str,
    stored: Any,
    requested: Any,
    is_new_version: bool,
) -> None:
    with sqlite_sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id)
        db.execute(
            Agent.__table__.update()
            .where(Agent.__table__.c.id == agent_id)
            .values({field: stored})
        )
        db.commit()
        result = apply_agent_change(
            db,
            agent_id,
            {field: requested},
            actor=WEB,
            authority=SystemWrite(),
        )
        db.commit()
        stored_after = _row_content(db, agent_id)[field]
        kinds = [v.kind for v in _versions(db, agent_id)]

    assert result.status == ("applied" if is_new_version else "no_change")
    assert kinds == (["initial", "save"] if is_new_version else ["initial"])
    # A value equal in canonical form is not written at all.
    assert stored_after == (requested if is_new_version else stored)


# -- version sequence, baseline check --------------------------------------


def test_saves_number_versions_from_one(sessions: sessionmaker[Session]) -> None:
    with sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id)
        before = _row_content(db, agent_id)
        _save(db, user_id, agent_id, {"instructions": "v2"})
        _save(db, user_id, agent_id, {"instructions": "v3"})
        agent = _save(db, user_id, agent_id, {"instructions": "v3"})
        versions = _versions(db, agent_id)

    assert agent is not None and agent.instructions == "v3"
    assert [(v.version_no, v.kind) for v in versions] == [
        (1, "initial"),
        (2, "save"),
        (3, "save"),
    ]
    assert versions[0].content == before
    assert (versions[0].actor_kind, versions[0].actor_source) == ("system", "baseline")
    assert versions[0].actor_user_id is None
    assert (versions[2].actor_kind, versions[2].actor_user_id) == ("user", user_id)
    assert versions[2].actor_source == "web"
    assert versions[2].content["instructions"] == "v3"


def test_raw_sql_bypass_is_recorded_as_untracked(
    sessions: sessionmaker[Session],
) -> None:
    with sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id)
        _save(db, user_id, agent_id, {"instructions": "v2"})
        db.execute(
            text("UPDATE agents SET instructions = 'bypass' WHERE id = :id"),
            {"id": agent_id},
        )
        db.commit()
        _save(db, user_id, agent_id, {"instructions": "v3"})
        versions = _versions(db, agent_id)

    assert [(v.version_no, v.kind) for v in versions] == [
        (1, "initial"),
        (2, "save"),
        (3, "untracked"),
        (4, "save"),
    ]
    assert versions[2].content["instructions"] == "bypass"
    assert (versions[2].actor_kind, versions[2].actor_source) == ("system", "baseline")
    assert versions[3].content["instructions"] == "v3"


def test_a_bypass_that_changes_only_a_value_type_is_recorded_as_untracked(
    sessions: sessionmaker[Session],
) -> None:
    with sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id)
        _save(db, user_id, agent_id, {"models": {"general": 1}})
        # ``True == 1`` in Python; the baseline check compares as JSON.
        db.execute(
            Agent.__table__.update()
            .where(Agent.__table__.c.id == agent_id)
            .values(models={"general": True})
        )
        db.commit()
        _save(db, user_id, agent_id, {"instructions": "v3"})
        versions = _versions(db, agent_id)

    assert [(v.version_no, v.kind) for v in versions] == [
        (1, "initial"),
        (2, "save"),
        (3, "untracked"),
        (4, "save"),
    ]
    assert versions[2].content["models"]["general"] is True


@pytest.mark.parametrize("updates", [{"name": "renamed"}, {"instructions": "v2"}])
def test_agent_without_versions_gets_initial_first(
    sessions: sessionmaker[Session], updates: dict[str, Any]
) -> None:
    with sessions() as db:
        user_id = _user(db)
        db.execute(
            text(
                "INSERT INTO agents (user_id, visibility, name, instructions, "
                "execution_mode, tool_categories, widget_enabled, share_enabled, "
                "widget_voice_enabled, origin, status, created_at, updated_at) "
                "VALUES (:user_id, 'team', 'raw', 'v1', 'graph', '[\"basic_tools\"]', "
                "false, false, false, 'user', 'draft', CURRENT_TIMESTAMP, "
                "CURRENT_TIMESTAMP)"
            ),
            {"user_id": user_id},
        )
        db.commit()
        agent_id = int(db.execute(select(func.max(Agent.id))).scalar_one())
        before = _row_content(db, agent_id)
        _save(db, user_id, agent_id, updates)
        versions = _versions(db, agent_id)

    assert versions[0].kind == "initial"
    assert versions[0].content == before
    assert [v.kind for v in versions] == (
        ["initial"] if "name" in updates else ["initial", "save"]
    )


# -- outcomes, sync contract -----------------------------------------------


def test_three_outcomes(sessions: sessionmaker[Session]) -> None:
    with sessions() as db:
        owner = _user(db, "owner")
        other = _user(db, "other")
        agent_id = _agent(db, owner)

        def call(user_id: int, target: int, change: dict[str, Any]) -> AppliedChange:
            result = apply_agent_change(
                db,
                target,
                change,
                actor=WEB,
                authority=OwnedBy(user_id, None),
            )
            db.commit()
            return result

        missing = call(owner, agent_id + 100, {"instructions": "x"})
        not_owned = call(other, agent_id, {"instructions": "x"})
        versions_after_refusals = len(_versions(db, agent_id))
        applied = call(owner, agent_id, {"instructions": "x"})
        unchanged = call(owner, agent_id, {"instructions": "x"})

    assert missing == AppliedChange("not_found", agent_id + 100)
    assert not_owned == AppliedChange("not_found", agent_id)
    assert versions_after_refusals == 0
    assert applied == AppliedChange("applied", agent_id, 2)
    assert unchanged == AppliedChange("no_change", agent_id, 2)


def test_core_functions_are_synchronous() -> None:
    assert not inspect.iscoroutinefunction(apply_agent_change)
    assert not inspect.iscoroutinefunction(rewrite_agent_references)


def test_change_callable_gets_a_deep_copy(
    sqlite_sessions: sessionmaker[Session],
) -> None:
    def mutate_in_place(row: dict[str, Any]) -> dict[str, Any]:
        row["tool_categories"].append("web_tools")
        return {"tool_categories": row["tool_categories"]}

    with sqlite_sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id)
        result = apply_agent_change(
            db,
            agent_id,
            mutate_in_place,
            actor=WEB,
            authority=SystemWrite(),
        )
        db.commit()
        versions = _versions(db, agent_id)
        stored = _row_content(db, agent_id)["tool_categories"]

    assert result.status == "applied"
    assert stored == ["basic_tools", "web_tools"]
    assert [(v.kind, v.content["tool_categories"]) for v in versions] == [
        ("initial", ["basic_tools"]),
        ("save", ["basic_tools", "web_tools"]),
    ]


def test_pending_versioned_change_is_refused(
    sqlite_sessions: sessionmaker[Session],
) -> None:
    with sqlite_sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id)
        agent = db.get(Agent, agent_id)
        assert agent is not None
        agent.instructions = "unflushed"  # type: ignore[assignment]
        with pytest.raises(PendingVersionedChange):
            _save(db, user_id, agent_id, {"name": "renamed"})
        assert agent.instructions == "v1"
        assert _versions(db, agent_id) == []


def test_validate_that_ends_the_transaction_is_refused(
    sqlite_sessions: sessionmaker[Session],
) -> None:
    with sqlite_sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id)
        with pytest.raises(SessionBoundaryError):
            apply_agent_change(
                db,
                agent_id,
                {"instructions": "x"},
                actor=WEB,
                authority=SystemWrite(),
                validate=lambda _row, _change: db.commit(),
            )
        db.rollback()
        assert _versions(db, agent_id) == []
        assert _row_content(db, agent_id)["instructions"] == "v1"


def test_database_error_undoes_only_the_failing_change(
    sessions: sessionmaker[Session],
) -> None:
    """A unique-name violation inside the core rolls back its savepoint only:
    the caller can still commit the rest of the transaction, and the failing
    agent keeps no half-written baseline row."""
    with sessions() as db:
        user_id = _user(db)
        first = _agent(db, user_id, "first")
        second = _agent(db, user_id, "second")

        def call(agent_id: int, change: dict[str, Any]) -> AppliedChange:
            return apply_agent_change(
                db,
                agent_id,
                change,
                actor=WEB,
                authority=SystemWrite(),
            )

        assert call(first, {"instructions": "kept"}).status == "applied"
        with pytest.raises(IntegrityError):
            call(second, {"name": "first", "instructions": "lost"})
        db.commit()
        first_versions = [v.kind for v in _versions(db, first)]
        second_versions = _versions(db, second)
        stored = _row_content(db, first)["instructions"]
        second_stored = _row_content(db, second)["instructions"]

    assert stored == "kept"
    assert first_versions == ["initial", "save"]
    assert second_versions == []
    assert second_stored == "v1"


def test_outer_savepoint_rollback_restores_the_session_object(
    sessions: sessionmaker[Session],
) -> None:
    """Rolling back a savepoint that contains a change also rolls back the
    in-memory agent object, not only the database row."""
    with sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id)
        agent = db.get(Agent, agent_id)
        assert agent is not None and agent.instructions == "v1"
        outer = db.begin_nested()
        apply_agent_change(
            db,
            agent_id,
            {"instructions": "inside"},
            actor=WEB,
            authority=SystemWrite(),
        )
        assert agent.instructions == "inside"
        outer.rollback()
        in_memory = agent.instructions
        in_database = _row_content(db, agent_id)["instructions"]
        db.commit()
        versions = _versions(db, agent_id)

    assert (in_memory, in_database) == ("v1", "v1")
    assert versions == []


def test_deleted_agent_takes_its_versions_along(
    sessions: sessionmaker[Session],
) -> None:
    """On SQLite a new agent can get a deleted agent's id; the deleted agent's
    versions are gone by then, so the new agent starts at version 1."""
    with sessions() as db:
        user_id = _user(db)
        _agent(db, user_id, "keep")
        newest = _agent(db, user_id, "newest")
        _save(db, user_id, newest, {"instructions": "v2"})
        store = AgentStore(db)
        agent = store.get_owned_agent(user_id, newest)
        assert agent is not None
        store.stage_delete_agent(agent)
        db.commit()
        left = len(_versions(db, newest))
        replacement = _agent(db, user_id, "replacement")
        _save(db, user_id, replacement, {"instructions": "fresh"})
        versions = [(v.version_no, v.kind) for v in _versions(db, replacement)]
        dialect = db.get_bind().dialect.name

    assert left == 0
    if dialect == "sqlite":
        assert replacement == newest
    assert versions == [(1, "initial"), (2, "save")]


@pytest.mark.postgresql
def test_held_change_does_not_block_new_tasks(
    pg_sessions: sessionmaker[Session],
) -> None:
    """While a change holds the agent row lock, another connection can still
    insert a task that references the agent (its foreign-key check takes FOR
    KEY SHARE, which FOR NO KEY UPDATE does not block)."""
    with pg_sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id)

    holder = pg_sessions()
    try:
        apply_agent_change(
            holder,
            agent_id,
            {"instructions": "held"},
            actor=WEB,
            authority=OwnedBy(user_id, None),
        )
        outcome: dict[str, Any] = {}

        def insert_task() -> None:
            started = time.monotonic()
            with pg_sessions() as other:
                other.add(Task(user_id=user_id, title="t", agent_id=agent_id))
                other.commit()
            outcome["seconds"] = time.monotonic() - started

        worker = threading.Thread(target=insert_task)
        worker.start()
        worker.join(timeout=5)
        assert not worker.is_alive()
        assert outcome["seconds"] < 1.0
        holder.commit()
    finally:
        holder.close()


# -- the committing wrapper ------------------------------------------------


def test_wrapper_signature_keeps_existing_parameters() -> None:
    params = inspect.signature(AgentStore.update_agent_fields).parameters
    original = [
        ("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        ("user_id", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        ("agent_id", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        ("updates", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        ("team_scope", inspect.Parameter.KEYWORD_ONLY),
        ("agent", inspect.Parameter.KEYWORD_ONLY),
    ]
    assert [(name, params[name].kind) for name, _ in original] == original
    assert list(params)[: len(original)] == [name for name, _ in original]
    assert params["agent"].default is None
    assert params["actor"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["actor"].default is None


def test_wrapper_returns_none_or_the_refreshed_agent(
    sqlite_sessions: sessionmaker[Session],
) -> None:
    with sqlite_sessions() as db:
        owner = _user(db, "owner")
        other = _user(db, "other")
        agent_id = _agent(db, owner)
        store = AgentStore(db)
        assert store.update_agent_fields(other, agent_id, {"name": "x"}) is None
        # The wrapper ended the transaction its row lock opened.
        assert not db.in_transaction()
        updated = store.update_agent_fields(owner, agent_id, {"instructions": "v2"})
        assert isinstance(updated, Agent)
        assert updated.instructions == "v2"
        versions = _versions(db, agent_id)

    # Omitting ``actor`` records ``unspecified``.
    assert (versions[-1].actor_kind, versions[-1].actor_user_id) == (
        "unspecified",
        None,
    )


def test_wrapper_rolls_back_before_raising(
    sqlite_sessions: sessionmaker[Session],
) -> None:
    with sqlite_sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id)
        db.add(User(username="staged", password_hash="x", is_admin=False))
        db.flush()
        with pytest.raises(ValueError):
            _save(db, user_id, agent_id, {"instructions": "v2", "not_a_field": 1})
        staged = db.query(User).filter(User.username == "staged").count()
        assert staged == 0
        assert _versions(db, agent_id) == []
        assert _row_content(db, agent_id)["instructions"] == "v1"


def test_wrapper_validates_against_the_locked_row(
    sqlite_sessions: sessionmaker[Session],
) -> None:
    """The visibility guard sees the stored value, not the caller's stale
    object: the object still says ``team`` while the row says ``admins``."""
    with sqlite_sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id)
        stale = db.get(Agent, agent_id)
        assert stale is not None and stale.visibility == "team"
        with sqlite_sessions() as other:
            other.execute(
                text("UPDATE agents SET visibility = 'admins' WHERE id = :id"),
                {"id": agent_id},
            )
            other.commit()
        assert stale.visibility == "team"
        with pytest.raises(PermissionError):
            AgentStore(db).update_agent_fields(
                user_id,
                agent_id,
                {"visibility": "team"},
                agent=stale,
                actor=WEB,
            )
        stored = db.execute(
            text("SELECT visibility FROM agents WHERE id = :id"), {"id": agent_id}
        ).scalar_one()
    assert stored == "admins"


def test_unchanged_save_writes_nothing(sessions: sessionmaker[Session]) -> None:
    """Saving every field with its stored value issues no UPDATE: no new
    version, and ``updated_at`` keeps its value."""
    with sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id, description="d")
        _save(db, user_id, agent_id, {"instructions": "v2"})
        before = db.execute(
            select(Agent.__table__.c.updated_at).where(Agent.__table__.c.id == agent_id)
        ).scalar_one()
        time.sleep(0.01)
        _save(
            db,
            user_id,
            agent_id,
            {"name": "a", "description": "d", "instructions": "v2", "skills": []},
        )
        after = db.execute(
            select(Agent.__table__.c.updated_at).where(Agent.__table__.c.id == agent_id)
        ).scalar_one()
        count = len(_versions(db, agent_id))
    assert after == before
    assert count == 2


def _method_calls(*methods: str) -> list[ast.Call]:
    """Calls ``<expr>.<method>(...)`` of any of ``methods`` under ``src``."""
    if shutil.which("git") is None:
        pytest.skip("git is not available")
    patterns = [arg for method in methods for arg in ("-e", f"{method}(")]
    listed = subprocess.run(
        ["git", "grep", "-l", "-F", *patterns, "--", "src"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    calls = []
    for relative in listed:
        tree = ast.parse((REPO_ROOT / relative).read_text())
        calls.extend(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in methods
        )
    return calls


def test_every_wrapper_call_names_its_actor() -> None:
    calls = _method_calls("update_agent_fields", "save_agent_fields")
    # update_agent_fields: web agents API 7, builder tool 1, personal-key
    # skills, connectors and update 3, import tool 1. save_agent_fields: the
    # web save and the body of update_agent_fields. A new call site updates
    # this count and passes ``actor``.
    assert len(calls) == 14
    assert all(any(k.arg == "actor" for k in call.keywords) for call in calls)


# -- entry points ----------------------------------------------------------


def _holder_names() -> Any:
    from xagent.web.services.mcp_server_management import HolderConnectorNames

    return HolderConnectorNames(
        visible=frozenset({"github"}),
        own_active=frozenset({"github"}),
        own_inactive=frozenset(),
        team_keys=frozenset(),
    )


@pytest.mark.parametrize("entry", ["skills", "connectors", "update"])
def test_personal_key_entries_record_api_key_versions(
    sqlite_sessions: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    entry: str,
) -> None:
    from xagent.web.services import agent_management
    from xagent.web.services.agent_management import AgentManagementRuntime

    monkeypatch.setattr(agent_management, "get_session_local", lambda: sqlite_sessions)
    with sqlite_sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id, skills=["b", "a"])

    if entry == "skills":
        written = AgentManagementRuntime._set_agent_skills_sync(
            user_id=user_id,
            key_prefix="xk_abc",
            agent_id=agent_id,
            skills=["a", "b"],
            visible=frozenset({"a", "b"}),
        )
        # Reordering only is no change; the response reads back what is stored.
        assert written == (("b", "a"), ())
        written = AgentManagementRuntime._set_agent_skills_sync(
            user_id=user_id,
            key_prefix="xk_abc",
            agent_id=agent_id,
            skills=["a", "c"],
            visible=frozenset({"a", "c"}),
        )
        assert written == (("a", "c"), ("c",))
    elif entry == "update":
        detail = AgentManagementRuntime._update_agent_sync(
            user_id=user_id,
            key_prefix="xk_abc",
            agent_id=agent_id,
            changes={"instructions": "changed through the personal key"},
        )
        assert detail is not None
    else:
        snapshot = AgentManagementRuntime._set_agent_connectors_sync(
            user_id=user_id,
            key_prefix="xk_abc",
            agent_id=agent_id,
            connectors=["github"],
            all_connectors=False,
            names=_holder_names(),
        )
        assert snapshot is not None

    with sqlite_sessions() as db:
        versions = _versions(db, agent_id)
        row = _row_content(db, agent_id)
    if entry == "connectors":
        assert row["tool_categories"] == ["basic_tools", "mcp:github"]
    assert versions[-1].content == row
    assert (
        versions[-1].actor_kind,
        versions[-1].actor_user_id,
        versions[-1].actor_key_prefix,
        versions[-1].actor_source,
    ) == ("api_key", user_id, "xk_abc", "v1")


def _bundle(persona: str) -> Any:
    from xagent.migration.bundle import MigrationBundle, PersonaItem

    return MigrationBundle(
        source="hermes",
        source_root="/nowhere",
        agent_name="Hermes",
        persona=PersonaItem(instructions=persona),
    )


def test_import_rerun_records_an_import_version(
    sqlite_sessions: sessionmaker[Session],
) -> None:
    from xagent.migration.loaders import MigrationLoader

    with sqlite_sessions() as db:
        user = User(username="importer", password_hash="x", is_admin=False)
        db.add(user)
        db.commit()
        MigrationLoader(db, user=user).load(_bundle("first persona"))
        report = MigrationLoader(db, user=user).load(_bundle("second persona"))
        agent_id = int(
            db.execute(select(Agent.id).where(Agent.user_id == user.id)).scalar_one()
        )
        versions = _versions(db, agent_id)
        row = _row_content(db, agent_id)

    assert report.agent_reused is True
    assert row["instructions"] == "second persona"
    assert [v.kind for v in versions] == ["create", "save"]
    assert versions[-1].content == row
    assert (versions[-1].actor_kind, versions[-1].actor_source) == ("user", "import")
    assert versions[-1].actor_user_id == int(user.id)


def _move_agent_away(
    sessions: sessionmaker[Session], agent_id: int, new_owner: int
) -> None:
    """Hand the agent to another user from another session, so the caller's
    ownership no longer holds when its write locks the row."""
    with sessions() as other:
        other.execute(
            text("UPDATE agents SET user_id = :owner WHERE id = :id"),
            {"owner": new_owner, "id": agent_id},
        )
        other.commit()


def _owner_other_agent(sessions: sessionmaker[Session]) -> tuple[int, int, int]:
    with sessions() as db:
        user_id = _user(db, "owner")
        other_id = _user(db, "other")
        agent_id = _agent(db, user_id)
    return user_id, other_id, agent_id


@pytest.mark.asyncio
async def test_web_save_records_a_web_version(
    sqlite_sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    from xagent.web.api import agents as agents_api
    from xagent.web.api.agents import AgentUpdateRequest

    user_id, _other, agent_id = _owner_other_agent(sqlite_sessions)

    async def visible(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(agents_api, "_validate_knowledge_bases_exist", visible)
    with sqlite_sessions() as db:
        user = db.get(User, user_id)
        response = await agents_api.update_agent(
            agent_id,
            AgentUpdateRequest(instructions="from web"),
            current_user=user,
            db=db,
        )
        versions = _versions(db, agent_id)
        row = _row_content(db, agent_id)

    assert response.instructions == "from web"
    assert versions[-1].content == row
    assert (versions[-1].actor_kind, versions[-1].actor_source) == ("user", "web")
    assert versions[-1].actor_user_id == user_id


@pytest.mark.asyncio
async def test_web_save_of_an_agent_gone_meanwhile_is_404(
    sqlite_sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import HTTPException

    from xagent.web.api import agents as agents_api
    from xagent.web.api.agents import AgentUpdateRequest

    user_id, other_id, agent_id = _owner_other_agent(sqlite_sessions)

    async def taken_away(*_args: Any, **_kwargs: Any) -> None:
        _move_agent_away(sqlite_sessions, agent_id, other_id)

    monkeypatch.setattr(agents_api, "_validate_knowledge_bases_exist", taken_away)
    with sqlite_sessions() as db:
        user = db.get(User, user_id)
        with pytest.raises(HTTPException) as raised:
            await agents_api.update_agent(
                agent_id,
                AgentUpdateRequest(instructions="lost"),
                current_user=user,
                db=db,
            )
        versions = _versions(db, agent_id)
        row = _row_content(db, agent_id)

    assert raised.value.status_code == 404
    assert versions == []
    assert row["instructions"] == "v1"


@pytest.mark.asyncio
async def test_builder_tool_records_a_builder_version(
    sqlite_sessions: sessionmaker[Session],
) -> None:
    from xagent.core.tools.adapters.vibe.agent_tool import UpdateAgentTool

    with sqlite_sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id)

    result = await UpdateAgentTool(
        session_factory=sqlite_sessions, user_id=user_id
    ).run_json_async({"agent_id": agent_id, "instructions": "from builder"})

    with sqlite_sessions() as db:
        versions = _versions(db, agent_id)
        row = _row_content(db, agent_id)
    assert result["status"] == "success"
    assert row["instructions"] == "from builder"
    assert versions[-1].content == row
    assert (versions[-1].actor_kind, versions[-1].actor_source) == (
        "user",
        "builder_tool",
    )


class _StoreThatLosesTheAgent(AgentStore):
    """Hands the agent to another user right before the write locks it."""

    sessions: sessionmaker[Session]
    agent_id: int
    new_owner: int

    def update_agent_fields(self, *args: Any, **kwargs: Any) -> Any:
        _move_agent_away(self.sessions, self.agent_id, self.new_owner)
        return super().update_agent_fields(*args, **kwargs)


@pytest.mark.parametrize("entry", ["skills", "connectors"])
def test_personal_key_write_of_an_agent_gone_meanwhile_is_not_found(
    sqlite_sessions: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    entry: str,
) -> None:
    from xagent.web.services import agent_management
    from xagent.web.services.agent_management import AgentManagementRuntime

    monkeypatch.setattr(agent_management, "get_session_local", lambda: sqlite_sessions)
    with sqlite_sessions() as db:
        user_id = _user(db, "owner")
        other_id = _user(db, "other")
        agent_id = _agent(db, user_id, skills=["a"], tool_categories=["basic_tools"])
    monkeypatch.setattr(
        agent_management,
        "AgentStore",
        _losing_store(sqlite_sessions, agent_id, other_id),
    )

    if entry == "skills":
        result = AgentManagementRuntime._set_agent_skills_sync(
            user_id=user_id,
            key_prefix="xk_abc",
            agent_id=agent_id,
            skills=["a", "b"],
            visible=frozenset({"a", "b"}),
        )
    else:
        names = _holder_names()
        result = AgentManagementRuntime._set_agent_connectors_sync(
            user_id=user_id,
            key_prefix="xk_abc",
            agent_id=agent_id,
            connectors=["github"],
            all_connectors=False,
            names=names,
        )

    with sqlite_sessions() as db:
        versions = _versions(db, agent_id)
        row = _row_content(db, agent_id)
    assert result is None
    assert versions == []
    assert (row["skills"], row["tool_categories"]) == (["a"], ["basic_tools"])


def _losing_store(
    sessions: sessionmaker[Session], agent_id: int, new_owner: int
) -> type[AgentStore]:
    return type(
        "Store",
        (_StoreThatLosesTheAgent,),
        {"sessions": sessions, "agent_id": agent_id, "new_owner": new_owner},
    )


def test_fields_callers_may_not_write_are_refused_even_unchanged(
    sqlite_sessions: sessionmaker[Session],
) -> None:
    with sqlite_sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id)
        with pytest.raises(ValueError):
            _save(db, user_id, agent_id, {"user_id": user_id})
        with pytest.raises(ValueError):
            apply_agent_change(
                db,
                agent_id,
                {"id": agent_id},
                actor=WEB,
                authority=SystemWrite(),
            )
        db.rollback()
        assert _versions(db, agent_id) == []


def test_unchanged_admins_visibility_is_not_rechecked(
    sqlite_sessions: sessionmaker[Session],
) -> None:
    """A non-admin owner whose personal agent was created admins-only (agent
    creation does not run the visibility guard) can save it with the same
    visibility: only a value that changes is checked."""
    with sqlite_sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id, visibility="admins")
        updated = _save(
            db, user_id, agent_id, {"visibility": "admins", "instructions": "v2"}
        )
        assert updated is not None and updated.visibility == "admins"
        with pytest.raises(PermissionError):
            _save(db, user_id, agent_id, {"visibility": "team"})


def test_workforce_manager_agents_are_not_found(
    sqlite_sessions: sessionmaker[Session],
) -> None:
    from xagent.web.models.agent import AgentOrigin

    with sqlite_sessions() as db:
        user_id = _user(db)
        agent_id = _agent(
            db, user_id, origin=AgentOrigin.WORKFORCE_GENERATED_MANAGER.value
        )
        result = apply_agent_change(
            db,
            agent_id,
            {"instructions": "x"},
            actor=WEB,
            authority=OwnedBy(user_id, None),
        )
        db.rollback()
        assert result == AppliedChange("not_found", agent_id)
        assert _versions(db, agent_id) == []


@pytest.mark.asyncio
async def test_logo_upload_of_an_agent_gone_meanwhile_is_404(
    sqlite_sessions: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from fastapi import HTTPException

    from xagent.web.api import agents as agents_api

    user_id, other_id, agent_id = _owner_other_agent(sqlite_sessions)
    monkeypatch.setattr(agents_api, "get_uploads_dir", lambda: tmp_path)
    new_file = tmp_path / "new.png"

    def write_logo(*_args: Any) -> str:
        new_file.write_bytes(b"new")
        return "/uploads/new.png"

    monkeypatch.setattr(agents_api, "_save_logo", write_logo)
    monkeypatch.setattr(
        agents_api, "AgentStore", _losing_store(sqlite_sessions, agent_id, other_id)
    )
    with sqlite_sessions() as db:
        user = db.get(User, user_id)
        with pytest.raises(HTTPException) as raised:
            await agents_api.upload_agent_logo(
                agent_id, "data:image/png;base64,", current_user=user, db=db
            )
        versions = _versions(db, agent_id)

    assert raised.value.status_code == 404
    assert versions == []
    assert not new_file.exists()


@pytest.mark.asyncio
async def test_builder_tool_update_of_an_agent_gone_meanwhile_is_not_found(
    sqlite_sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    from xagent.core.tools.adapters.vibe import agent_tool
    from xagent.core.tools.adapters.vibe.agent_tool import UpdateAgentTool

    with sqlite_sessions() as db:
        user_id = _user(db, "owner")
        other_id = _user(db, "other")
        agent_id = _agent(db, user_id)
    monkeypatch.setattr(
        agent_tool, "AgentStore", _losing_store(sqlite_sessions, agent_id, other_id)
    )

    result = await UpdateAgentTool(
        session_factory=sqlite_sessions, user_id=user_id
    ).run_json_async({"agent_id": agent_id, "instructions": "lost"})

    with sqlite_sessions() as db:
        versions = _versions(db, agent_id)
        row = _row_content(db, agent_id)
    assert result["status"] == "error"
    assert "not found" in result["message"]
    assert versions == []
    assert row["instructions"] == "v1"


def test_import_rerun_on_an_unmanageable_agent_reports_a_skip(
    sqlite_sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    from xagent.migration import loaders
    from xagent.migration.loaders import MigrationLoader

    with sqlite_sessions() as db:
        user = User(username="importer", password_hash="x", is_admin=False)
        db.add(user)
        db.commit()
        other_id = _user(db, "other")
        MigrationLoader(db, user=user).load(_bundle("first persona"))
        agent_id = int(
            db.execute(select(Agent.id).where(Agent.user_id == user.id)).scalar_one()
        )
        monkeypatch.setattr(
            loaders, "AgentStore", _losing_store(sqlite_sessions, agent_id, other_id)
        )
        report = MigrationLoader(db, user=user).load(_bundle("second persona"))
        row = _row_content(db, agent_id)
        versions = _versions(db, agent_id)

    assert report.agent_reused is False
    assert report.errors == [
        "agent Hermes: not updated, the importing user can no longer manage it"
    ]
    assert row["instructions"] == "first persona"
    assert [v.kind for v in versions] == ["create"]


# -- creating an agent -----------------------------------------------------

# Every call that creates an agent or hands creation down passes ``actor``:
# the store's create_agent -> add_agent 1, web agents API 3, /v1 agents API 2,
# builder tool 1, management service and runtime 8, workforce inserts 3,
# import tool 1. A new call site updates this count and passes ``actor``.
_CREATE_METHODS = (
    "add_agent",
    "create_agent",
    "create_agent_with_optional_key",
    "create_agent_from_template",
    "resolve_agent_from_template",
    "_create_agent_with_retry_sync",
    "_resolve_agent_from_template_sync",
)


def test_every_create_call_names_its_actor() -> None:
    calls = _method_calls(*_CREATE_METHODS)
    assert len(calls) == 19
    assert all(any(k.arg == "actor" for k in call.keywords) for call in calls)


class _Templates:
    """Every template id names an agent template."""

    async def get_template(self, template_id: str) -> dict[str, Any]:
        return {"name": f"T {template_id}", "agent_config": {"instructions": "t"}}


_REQUEST = SimpleNamespace(
    app=SimpleNamespace(state=SimpleNamespace(template_manager=_Templates()))
)


def _key_holder(user: User) -> Any:
    return (
        UserPrincipalSnapshot(id=user.id, username="o", email=None, is_admin=False),
        PersonalApiKeySnapshot(key_prefix="xk_abc"),
    )


async def _via_builder(db: Session, user: User, sessions: Any) -> None:
    from xagent.core.tools.adapters.vibe.agent_tool import CreateAgentTool

    result = await CreateAgentTool(
        session_factory=sessions, user_id=int(user.id)
    ).run_json_async({"name": "b", "description": "d", "instructions": "i"})
    assert result["status"] == "success"


async def _via_workforce_prompt(db: Session, user: User, sessions: Any) -> None:
    from xagent.web.services.workforce_creator import _create_staged_agent

    for is_manager in (True, False):
        spec = {"name": f"m{is_manager}", "instructions": "i"}
        _create_staged_agent(db, user, spec, is_manager=is_manager)
    db.commit()


async def _via_workforce_template(db: Session, user: User, sessions: Any) -> None:
    from xagent.web.services.workforce_creator import create_workforce_from_template

    workforce = {
        "name": "WF",
        "workforce_config": {
            "manager": {"instructions": "lead"},
            "agents": [{"template_id": "t", "assignment_instructions": "do"}],
        },
    }
    await create_workforce_from_template(db, user, _Templates(), workforce)


async def _via_import(db: Session, user: User, sessions: Any) -> None:
    from xagent.migration.loaders import MigrationLoader

    MigrationLoader(db, user=user).load(_bundle("persona"))


def _web(call: Any, request: Any) -> Any:
    return lambda db, user, _sessions: call(request, _REQUEST, current_user=user, db=db)


def _v1(call: Any, request: Any) -> Any:
    return lambda _db, user, _sessions: call(
        request, _REQUEST, authed=_key_holder(user)
    )


OWNER = "<creating user>"
WEB_ACTOR = ("user", OWNER, None, "web")
API_KEY_ACTOR = ("api_key", OWNER, "xk_abc", "v1")
# entry -> (how to create, expected actor columns, agents it creates);
# ``OWNER`` stands for the creating user's id. The web create uploads a logo,
# which saves the agent once more right after creating it.
CREATE_ENTRIES: dict[str, tuple[Any, tuple[Any, ...], int]] = {
    "web": (
        lambda db, user, _sessions: agents_api.create_agent(
            agents_api.AgentCreateRequest(name="web", logo_base64="AAAA"),
            current_user=user,
            db=db,
        ),
        WEB_ACTOR,
        1,
    ),
    "web_template": (
        _web(
            agents_api.create_agent_from_template,
            agents_api.AgentFromTemplateRequest(template_id="t"),
        ),
        WEB_ACTOR,
        1,
    ),
    "web_quick_access": (
        _web(
            agents_api.resolve_agent_from_template,
            agents_api.AgentFromTemplateRequest(template_id="t"),
        ),
        WEB_ACTOR,
        1,
    ),
    "builder_tool": (_via_builder, ("user", OWNER, None, "builder_tool"), 1),
    "v1": (
        lambda _db, user, _sessions: v1_agents.create_agent(
            V1AgentCreateRequest(name="v1", generate_runtime_key=False),
            authed=_key_holder(user),
        ),
        API_KEY_ACTOR,
        1,
    ),
    "v1_template": (
        _v1(
            v1_agents.create_agent_from_template,
            V1AgentTemplateCreateRequest(template_id="t", generate_runtime_key=False),
        ),
        API_KEY_ACTOR,
        1,
    ),
    "workforce_prompt": (
        _via_workforce_prompt,
        ("user", OWNER, None, "workforce_prompt"),
        2,
    ),
    # The manager and the worker agent.
    "workforce_template": (
        _via_workforce_template,
        ("user", OWNER, None, "workforce_template"),
        2,
    ),
    "import": (_via_import, ("user", OWNER, None, "import"), 1),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", sorted(CREATE_ENTRIES))
async def test_each_create_entry_records_version_one(
    sqlite_sessions: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    entry: str,
) -> None:
    from xagent.web.services import agent_management

    async def visible(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(agents_api, "_validate_knowledge_bases_exist", visible)
    monkeypatch.setattr(agents_api, "_save_logo", lambda *_args: "/logos/a.png")
    monkeypatch.setattr(agent_management, "get_session_local", lambda: sqlite_sessions)
    create, actor, created = CREATE_ENTRIES[entry]
    with sqlite_sessions() as db:
        user_id = _user(db)
        await create(db, db.get(User, user_id), sqlite_sessions)
    with sqlite_sessions() as db:
        agents = list(db.execute(select(Agent).order_by(Agent.id)).scalars())
        assert len(agents) == created
        for agent in agents:
            versions = _versions(db, int(agent.id))
            assert [(v.version_no, v.kind) for v in versions] == [(1, "create")]
            assert versions[0].content == _row_content(db, int(agent.id))
            assert (
                versions[0].actor_kind,
                versions[0].actor_user_id,
                versions[0].actor_key_prefix,
                versions[0].actor_source,
            ) == tuple(user_id if v == OWNER else v for v in actor)
    if entry == "web":
        assert agents[0].logo_url == "/logos/a.png"
    if entry == "import":
        # The import tool now creates through add_agent, which gives every
        # widget-enabled agent a widget key.
        assert (agents[0].widget_enabled, agents[0].widget_key is not None) == (
            True,
            True,
        )


@pytest.mark.asyncio
async def test_v1_create_with_its_default_runtime_key_records_version_one(
    sqlite_sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    from xagent.web.models.agent_api_key import AgentApiKey
    from xagent.web.services import agent_management

    monkeypatch.setattr(agent_management, "get_session_local", lambda: sqlite_sessions)
    request = V1AgentCreateRequest(name="v1")
    assert request.generate_runtime_key is True
    with sqlite_sessions() as db:
        user_id = _user(db)
        response = await v1_agents.create_agent(
            request, authed=_key_holder(db.get(User, user_id))
        )
    assert response.api_key is not None
    with sqlite_sessions() as db:
        agent = db.execute(select(Agent)).scalar_one()
        keys = db.execute(select(AgentApiKey.agent_id, AgentApiKey.key_prefix)).all()
        versions = _versions(db, int(agent.id))
        row = _row_content(db, int(agent.id))
    assert keys == [(agent.id, response.api_key.key_prefix)]
    assert [(v.version_no, v.kind) for v in versions] == [(1, "create")]
    assert versions[0].content == row
    assert (
        versions[0].actor_kind,
        versions[0].actor_user_id,
        versions[0].actor_key_prefix,
        versions[0].actor_source,
    ) == ("api_key", user_id, "xk_abc", "v1")


@pytest.mark.asyncio
async def test_v1_create_retried_on_a_key_prefix_collision_keeps_one_version(
    sqlite_sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    from xagent.web.models.agent_api_key import AgentApiKey
    from xagent.web.services import agent_management

    monkeypatch.setattr(agent_management, "get_session_local", lambda: sqlite_sessions)
    with sqlite_sessions() as db:
        user_id = _user(db)
        holder = AgentStore(db).add_agent(
            user_id=user_id, name="holder", description=None, instructions="x"
        )
        db.add(AgentApiKey(agent_id=holder.id, key_prefix="ABC123", key_hash="h1"))
        db.commit()
        holder_id = int(holder.id)
        user = db.get(User, user_id)
        # The first candidate reuses the holder's prefix; the second is free.
        candidates = iter(
            [
                ("xag_ABC123_" + "a" * 32, "ABC123", "h1"),
                ("xag_XYZ789_" + "b" * 32, "XYZ789", "h2"),
            ]
        )
        generated: list[str] = []

        def generate(*_args: Any, **_kwargs: Any) -> tuple[str, str, str]:
            candidate = next(candidates)
            generated.append(candidate[1])
            return candidate

        monkeypatch.setattr(agent_management, "generate_api_key", generate)
        response = await v1_agents.create_agent(
            V1AgentCreateRequest(name="retry"), authed=_key_holder(user)
        )
    assert generated == ["ABC123", "XYZ789"]
    assert response.api_key is not None
    assert response.api_key.key_prefix == "XYZ789"
    with sqlite_sessions() as db:
        retry_ids = list(
            db.execute(select(Agent.id).where(Agent.name == "retry")).scalars()
        )
        assert len(retry_ids) == 1
        assert db.execute(select(func.count(Agent.id))).scalar_one() == 2
        assert [(v.version_no, v.kind) for v in _versions(db, retry_ids[0])] == [
            (1, "create")
        ]
        assert [(v.version_no, v.kind) for v in _versions(db, holder_id)] == [
            (1, "create")
        ]
        assert db.execute(select(func.count(AgentVersion.id))).scalar_one() == 2


@pytest.mark.asyncio
async def test_v1_create_whose_first_version_fails_leaves_no_agent_or_key(
    sqlite_sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    from xagent.web.models.agent_api_key import AgentApiKey
    from xagent.web.services import agent_management

    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("version insert failed")

    monkeypatch.setattr(agent_management, "get_session_local", lambda: sqlite_sessions)
    monkeypatch.setattr(agent_versions, "_insert_version", fail)
    with sqlite_sessions() as db:
        user = db.get(User, _user(db))
        with pytest.raises(RuntimeError, match="version insert failed"):
            await v1_agents.create_agent(
                V1AgentCreateRequest(name="svc"), authed=_key_holder(user)
            )
    with sqlite_sessions() as db:
        assert db.execute(select(func.count(Agent.id))).scalar_one() == 0
        assert db.execute(select(func.count(AgentVersion.id))).scalar_one() == 0
        assert db.execute(select(func.count(AgentApiKey.id))).scalar_one() == 0


@pytest.mark.parametrize("method", [AgentStore.add_agent, AgentStore.create_agent])
def test_create_methods_take_an_optional_keyword_only_actor(method: Any) -> None:
    actor = inspect.signature(method).parameters["actor"]
    assert actor.kind is inspect.Parameter.KEYWORD_ONLY
    assert actor.default is None


def test_add_agent_without_actor_records_unspecified(
    sessions: sessionmaker[Session],
) -> None:
    with sessions() as db:
        agent = AgentStore(db).add_agent(
            user_id=_user(db), name="a", description=None, instructions="v1"
        )
        db.commit()
        versions = _versions(db, int(agent.id))

    assert [(v.version_no, v.kind) for v in versions] == [(1, "create")]
    assert (versions[0].actor_kind, versions[0].actor_user_id) == ("unspecified", None)


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("not_flushed", ValueError),
        ("other_session", ValueError),
        ("unflushed_change", PendingVersionedChange),
    ],
)
def test_recording_version_one_refuses_an_agent_it_cannot_read_back(
    sqlite_sessions: sessionmaker[Session], case: str, error: type[Exception]
) -> None:
    with sqlite_sessions() as db, sqlite_sessions() as other:
        session = other if case == "other_session" else db
        if case == "not_flushed":
            agent: Agent | None = Agent(user_id=_user(db), name="a")
            db.add(agent)
        else:
            agent = db.get(Agent, _agent(db, _user(db)))
        assert agent is not None
        if case == "unflushed_change":
            agent.instructions = "unsaved"
        with pytest.raises(error):
            _record_agent_created(session, agent, actor=WEB)


def test_failed_first_version_fails_the_create(
    sqlite_sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    from xagent.web.services import agent_versions

    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("version insert failed")

    monkeypatch.setattr(agent_versions, "_insert_version", fail)
    with sqlite_sessions() as db:
        user_id = _user(db)
        with pytest.raises(RuntimeError):
            AgentStore(db).create_agent(
                user_id=user_id, name="a", description=None, instructions="v1"
            )
    with sqlite_sessions() as db:
        assert db.execute(select(func.count(Agent.id))).scalar_one() == 0


def _change_instructions(db: Session, how: str) -> Any:
    """A ``before_commit`` that changes ``instructions`` in one of the ways
    a host writer could."""

    def before_commit(agent: Agent) -> None:
        if how == "attribute":
            agent.instructions = "changed by host"
        elif how == "attribute_flushed":
            agent.instructions = "changed by host"
            db.flush()
        else:  # "sql_update"
            db.execute(
                text(
                    "UPDATE agents SET instructions = 'changed by host' WHERE id = :id"
                ),
                {"id": int(agent.id)},
            )

    return before_commit


@pytest.mark.parametrize("how", ["attribute", "attribute_flushed", "sql_update"])
def test_before_commit_that_changes_a_versioned_field_fails_the_create(
    sessions: sessionmaker[Session], how: str
) -> None:
    with sessions() as db:
        user_id = _user(db)
        with pytest.raises(VersionOneMismatch, match="instructions"):
            AgentStore(db).create_agent(
                user_id=user_id,
                name="a",
                description=None,
                instructions="v1",
                before_commit=_change_instructions(db, how),
            )
        db.rollback()
    with sessions() as db:
        assert db.execute(select(func.count(Agent.id))).scalar_one() == 0
        assert db.execute(select(func.count(AgentVersion.id))).scalar_one() == 0


@pytest.mark.parametrize("how", ["other_table", "unversioned_field"])
def test_before_commit_that_leaves_versioned_fields_alone_commits(
    sessions: sessionmaker[Session], how: str
) -> None:
    with sessions() as db:
        user_id = _user(db)

        def before_commit(agent: Agent) -> None:
            if how == "other_table":
                db.add(User(username="host row", password_hash="x", is_admin=False))
            else:
                agent.description = "set by host"

        agent_id = int(
            AgentStore(db)
            .create_agent(
                user_id=user_id,
                name="a",
                description=None,
                instructions="v1",
                before_commit=before_commit,
            )
            .id
        )
    with sessions() as db:
        versions = _versions(db, agent_id)
        assert [(v.version_no, v.kind) for v in versions] == [(1, "create")]
        assert versions[0].content == _row_content(db, agent_id)
        if how == "other_table":
            assert db.execute(select(func.count(User.id))).scalar_one() == 2
        else:
            assert db.get(Agent, agent_id).description == "set by host"


@pytest.mark.asyncio
async def test_web_create_whose_host_settings_change_a_versioned_field_is_a_500(
    sqlite_sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import HTTPException

    from xagent.web.services import agent_host_settings

    async def visible(*_args: Any, **_kwargs: Any) -> None:
        return None

    def writer(_db: Session, agent: Agent, _user: User, _settings: Any) -> None:
        agent.instructions = "changed by host"

    monkeypatch.setattr(agents_api, "_validate_knowledge_bases_exist", visible)
    monkeypatch.setattr(agent_host_settings, "_writer", writer)
    with sqlite_sessions() as db:
        user = db.get(User, _user(db))
        with pytest.raises(HTTPException) as info:
            await agents_api.create_agent(
                agents_api.AgentCreateRequest(name="web", host_settings={"k": "v"}),
                current_user=user,
                db=db,
            )
    assert info.value.status_code == 500
    assert "after version 1 was recorded" in str(info.value.detail)
    with sqlite_sessions() as db:
        assert db.execute(select(func.count(Agent.id))).scalar_one() == 0
        assert db.execute(select(func.count(AgentVersion.id))).scalar_one() == 0


# -- several agents, reference rewrites ------------------------------------


def test_system_rewrite_of_several_agents_rolls_back_together(
    sessions: sessionmaker[Session],
) -> None:
    """System callers change agents one by one in ascending id order inside
    one transaction; one failure rolls the whole rewrite back."""
    with sessions() as db:
        user_id = _user(db)
        ids = [_agent(db, user_id, f"a{i}") for i in range(3)]

        def refuse_last(row: dict[str, Any], _change: dict[str, Any]) -> None:
            if row["id"] == ids[-1]:
                raise RuntimeError("refused")

        with pytest.raises(RuntimeError):
            for agent_id in sorted(ids):
                apply_agent_change(
                    db,
                    agent_id,
                    {"instructions": "rewritten"},
                    actor=ConfigActor.system("system_reconcile"),
                    authority=SystemWrite(),
                    validate=refuse_last,
                )
        db.rollback()
        stored = [_row_content(db, agent_id)["instructions"] for agent_id in ids]
        version_rows = db.execute(select(func.count(AgentVersion.id))).scalar_one()

    assert stored == ["v1", "v1", "v1"]
    assert version_rows == 0


def _kb_rename(old: str, new: str):  # type: ignore[no-untyped-def]
    def transform(value: Any) -> Any:
        if not isinstance(value, list) or old not in value:
            return value
        return [new if name == old else name for name in value]

    return transform


def test_reference_rewrite_covers_the_row_and_every_version(
    sessions: sessionmaker[Session],
) -> None:
    """The knowledge-base rename shape: every candidate agent in ascending id
    order, whether or not its current row still uses the old name."""
    with sessions() as db:
        user_id = _user(db)
        current = _agent(db, user_id, "current", knowledge_bases=["old", "x"])
        _save(db, user_id, current, {"instructions": "v2"})
        former = _agent(db, user_id, "former", knowledge_bases=["old"])
        _save(db, user_id, former, {"knowledge_bases": ["y"]})
        unrelated = _agent(db, user_id, "unrelated")
        # An unset list must stay unset (``add_agent`` would store ``[]``).
        db.execute(
            Agent.__table__.update()
            .where(Agent.__table__.c.id == unrelated)
            .values(knowledge_bases=None)
        )
        db.commit()
        _save(db, user_id, unrelated, {"instructions": "v2"})
        empty = _agent(db, user_id, "empty", knowledge_bases=[])
        _save(db, user_id, empty, {"instructions": "v2"})

        results = {
            agent_id: rewrite_agent_references(
                db,
                agent_id,
                field="knowledge_bases",
                transform=_kb_rename("old", "new"),
                source="kb_rename",
            )
            for agent_id in sorted([current, former, unrelated, empty])
        }
        db.commit()
        rows = {i: _row_content(db, i) for i in (current, former, unrelated, empty)}
        versions = {i: _versions(db, i) for i in (current, former, unrelated, empty)}
        # The row and its newest version stay equal: the next save records
        # no untracked version.
        for agent_id in (current, former, unrelated, empty):
            _save(db, user_id, agent_id, {"name": f"renamed-{agent_id}"})
        kinds_after = {i: [v.kind for v in _versions(db, i)] for i in rows}

    assert results[current].status == "rewritten"
    assert results[current].rewritten_versions == 2
    assert rows[current]["knowledge_bases"] == ["new", "x"]
    assert [v.content["knowledge_bases"] for v in versions[current]] == [
        ["new", "x"],
        ["new", "x"],
    ]
    assert results[former].status == "rewritten"
    assert results[former].rewritten_versions == 1
    assert rows[former]["knowledge_bases"] == ["y"]
    assert [v.content["knowledge_bases"] for v in versions[former]] == [
        ["new"],
        ["y"],
    ]
    assert results[unrelated].status == "unchanged"
    assert rows[unrelated]["knowledge_bases"] is None
    assert [v.content["knowledge_bases"] for v in versions[unrelated]] == [
        None,
        None,
    ]
    # An empty list stays empty in the row and in every version.
    assert results[empty].status == "unchanged"
    assert rows[empty]["knowledge_bases"] == []
    assert [v.content["knowledge_bases"] for v in versions[empty]] == [[], []]
    assert kinds_after == {
        current: ["initial", "save"],
        former: ["initial", "save"],
        unrelated: ["initial", "save"],
        empty: ["initial", "save"],
    }


def _rewrite_many_versions(
    sessions: sessionmaker[Session],
) -> tuple[Any, int, list[AgentVersion], dict[str, Any]]:
    """Rewrite an agent with 200 versions, 150 of which use the old name.

    Returns the result, the number of ``UPDATE agent_versions`` executions,
    those 200 versions afterwards and the agent row's content."""
    numbers = range(1001, 1201)
    with sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id, knowledge_bases=["x"])
        content = _row_content(db, agent_id)
        db.execute(
            AgentVersion.__table__.insert(),
            [
                {
                    "agent_id": agent_id,
                    "version_no": no,
                    "kind": "save",
                    "actor_kind": "user",
                    "actor_user_id": user_id,
                    "content": {
                        **content,
                        "instructions": f"v{no}",
                        "knowledge_bases": ["old", f"kb{no}"] if no <= 1150 else ["y"],
                    },
                }
                for no in numbers
            ],
        )
        db.commit()
        statements: list[str] = []

        def record(conn, cursor, statement, parameters, context, executemany):  # type: ignore[no-untyped-def]
            if statement.lstrip().upper().startswith("UPDATE AGENT_VERSIONS"):
                statements.append(statement)

        engine = db.get_bind()
        event.listen(engine, "before_cursor_execute", record)
        try:
            result = rewrite_agent_references(
                db,
                agent_id,
                field="knowledge_bases",
                transform=_kb_rename("old", "new"),
                source="kb_rename",
            )
        finally:
            event.remove(engine, "before_cursor_execute", record)
        db.commit()
        versions = [v for v in _versions(db, agent_id) if v.version_no in numbers]
        row = _row_content(db, agent_id)
    return result, len(statements), versions, row


def _assert_many_versions_rewritten(
    result: Any, versions: list[AgentVersion], row: dict[str, Any]
) -> None:
    numbers = range(1001, 1201)
    assert result.status == "rewritten"
    assert result.rewritten_versions == 150
    assert row["knowledge_bases"] == ["x"]
    assert [v.content["knowledge_bases"] for v in versions] == [
        ["new", f"kb{no}"] if no <= 1150 else ["y"] for no in numbers
    ]
    # Only the rewritten field changed.
    assert [v.content["instructions"] for v in versions] == [f"v{no}" for no in numbers]


def test_reference_rewrite_of_many_versions_is_one_statement(
    sessions: sessionmaker[Session],
) -> None:
    """Version rows are unbounded, so rewriting them must not cost one
    round trip per row: 150 of 200 versions change in a single UPDATE."""
    result, updates, versions, row = _rewrite_many_versions(sessions)

    assert updates == 1
    _assert_many_versions_rewritten(result, versions, row)


@pytest.mark.postgresql
def test_reference_rewrite_splits_many_versions_into_chunks(
    pg_sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    """PostgreSQL writes at most ``_VERSION_WRITE_CHUNK`` rows per statement."""
    monkeypatch.setattr(agent_versions, "_VERSION_WRITE_CHUNK", 50)
    result, updates, versions, row = _rewrite_many_versions(pg_sessions)

    assert updates == 3
    _assert_many_versions_rewritten(result, versions, row)


def test_reference_rewrite_rejects_other_fields_and_none_to_empty(
    sqlite_sessions: sessionmaker[Session],
) -> None:
    with sqlite_sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id, tool_categories=None)
        with pytest.raises(ValueError):
            rewrite_agent_references(
                db,
                agent_id,
                field="models",  # type: ignore[arg-type]
                transform=lambda value: value,
                source="test",
            )
        with pytest.raises(ValueError):
            rewrite_agent_references(
                db,
                agent_id,
                field="tool_categories",
                transform=lambda value: value or [],
                source="connector_rename",
            )
        db.rollback()
        missing = rewrite_agent_references(
            db,
            agent_id + 100,
            field="tool_categories",
            transform=lambda value: value,
            source="connector_rename",
        )
        assert missing.status == "not_found"


def test_failed_reference_rewrite_rolls_back_the_whole_rename(
    sessions: sessionmaker[Session],
) -> None:
    with sessions() as db:
        user_id = _user(db)
        first = _agent(db, user_id, "first", tool_categories=["mcp:old"])
        second = _agent(db, user_id, "second", tool_categories=["mcp:old"])

        def rename(value: Any) -> Any:
            if value == ["mcp:old"] and rename.calls:
                raise RuntimeError("second agent fails")
            rename.calls += 1
            return ["mcp:new"] if value == ["mcp:old"] else value

        rename.calls = 0  # type: ignore[attr-defined]
        with pytest.raises(RuntimeError):
            for agent_id in sorted([first, second]):
                rewrite_agent_references(
                    db,
                    agent_id,
                    field="tool_categories",
                    transform=rename,
                    source="connector_rename",
                )
        db.rollback()
        stored = [_row_content(db, i)["tool_categories"] for i in (first, second)]

    assert stored == [["mcp:old"], ["mcp:old"]]


@pytest.mark.postgresql
def test_concurrent_saves_of_one_agent_queue_on_the_row_lock(
    pg_sessions: sessionmaker[Session],
) -> None:
    """Two connections change the same agent at once. The second waits for
    the first's row lock, then numbers its version after the first's."""
    with pg_sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id)

    first_locked = threading.Event()
    errors: list[BaseException] = []

    def save(text_: str, hold: bool) -> None:
        try:
            with pg_sessions() as db:
                if not hold:
                    assert first_locked.wait(timeout=10)
                apply_agent_change(
                    db,
                    agent_id,
                    {"instructions": text_},
                    actor=WEB,
                    authority=OwnedBy(user_id, None),
                )
                if hold:
                    first_locked.set()
                    time.sleep(0.5)
                db.commit()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
            first_locked.set()

    threads = [
        threading.Thread(target=save, args=("first", True)),
        threading.Thread(target=save, args=("second", False)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)

    with pg_sessions() as db:
        versions = [(v.version_no, v.kind) for v in _versions(db, agent_id)]
        contents = [v.content["instructions"] for v in _versions(db, agent_id)]
        stored = _row_content(db, agent_id)["instructions"]

    assert errors == []
    assert versions == [(1, "initial"), (2, "save"), (3, "save")]
    assert contents == ["v1", "first", "second"]
    assert stored == "second"


# -- schema ----------------------------------------------------------------


def test_every_foreign_key_column_leads_an_index() -> None:
    table = AgentVersion.__table__
    leading = {index.columns[0].name for index in table.indexes} | {
        constraint.columns[0].name
        for constraint in table.constraints
        if constraint.__class__.__name__ == "UniqueConstraint"
    }
    foreign_key_columns = {fk.parent.name for fk in table.foreign_keys}
    assert foreign_key_columns == {"agent_id", "actor_user_id"}
    assert foreign_key_columns <= leading


# -- reading versions -------------------------------------------------------


def test_read_versions_compare_each_with_the_next_older(
    sessions: sessionmaker[Session],
) -> None:
    with sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id)
        _save(db, user_id, agent_id, {"instructions": "v2"})
        _save(db, user_id, agent_id, {"skills": ["a"], "models": {"general": 1}})

        listed = agent_versions.list_agent_versions(db, agent_id, page=1, size=50)
        # A page of one still reads its item's predecessor.
        newest_alone = agent_versions.list_agent_versions(db, agent_id, page=1, size=1)
        oldest_alone = agent_versions.list_agent_versions(db, agent_id, page=3, size=1)
        second = agent_versions.get_agent_version(db, agent_id, 2)
        first = agent_versions.get_agent_version(db, agent_id, 1)
        current = agent_versions.current_version_no(db, agent_id)

    assert current == 3
    assert [
        (item["version_no"], item["kind"], item["changed_fields"]) for item in listed
    ] == [
        (3, "save", ["skills", "models"]),
        (2, "save", ["instructions"]),
        (1, "initial", []),
    ]
    assert [(i["version_no"], i["changed_fields"]) for i in newest_alone] == [
        (3, ["skills", "models"])
    ]
    assert [(i["version_no"], i["changed_fields"]) for i in oldest_alone] == [(1, [])]
    assert all("content" not in item for item in listed)
    assert second is not None and first is not None
    assert second["changed_fields"] == ["instructions"]
    assert second["content"]["instructions"] == "v2"
    assert list(second["content"]) == list(VERSIONED_FIELDS)
    assert first["changed_fields"] == []
    assert first["content"]["instructions"] == "v1"


@pytest.mark.parametrize(
    ("previous", "content", "expected"),
    [
        # Canonically equal: no change.
        ({"skills": None}, {"skills": []}, []),
        ({"skills": ["a", "b"]}, {"skills": ["b", "a"]}, []),
        ({"instructions": "x"}, {"instructions": "  x\n"}, []),
        ({"models": {"general": 1, "fast": None}}, {"models": {"general": 1}}, []),
        # Different.
        ({"tool_categories": None}, {"tool_categories": []}, ["tool_categories"]),
        (
            {"knowledge_bases": ["a", "b"]},
            {"knowledge_bases": ["b", "a"]},
            ["knowledge_bases"],
        ),
        (
            {"instructions": "x", "execution_mode": "flash"},
            {"instructions": "y", "execution_mode": "think"},
            ["instructions", "execution_mode"],
        ),
        # Equal in Python but not as JSON: a write records a version for these.
        ({"models": {"general": 1}}, {"models": {"general": True}}, ["models"]),
        ({"models": {"general": 1}}, {"models": {"general": 1.0}}, ["models"]),
        # No earlier version.
        (None, {"instructions": "x"}, []),
    ],
)
def test_changed_fields_compare_canonical_forms(
    previous: dict[str, Any] | None, content: dict[str, Any], expected: list[str]
) -> None:
    assert agent_versions.changed_fields(previous, content) == expected


def test_same_value_and_version_detail_share_canonical_text(
    sqlite_sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The detail's ``canonical`` and a write's "is this a new version" come
    from one function, so a client comparing the texts decides as a write does."""
    with sqlite_sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id)
        apply_agent_change(
            db,
            agent_id,
            {"instructions": "v2"},
            actor=WEB,
            authority=SystemWrite(),
        )
        db.commit()
        monkeypatch.setattr(
            agent_versions, "canonical_text", lambda field, value: f"<{field}>"
        )
        same = agent_versions.same_value("instructions", "a", "b")
        detail = agent_versions.get_agent_version(db, agent_id, 1)

    assert same is True
    assert detail is not None
    assert detail["canonical"] == {f: f"<{f}>" for f in VERSIONED_FIELDS}
    assert list(detail["canonical"]) == list(VERSIONED_FIELDS)


@pytest.mark.parametrize(
    ("stored", "requested", "old_text", "new_text"),
    [
        (0.0, None, '{"general": 0.0}', "{}"),
        (1.0, 1, '{"general": 1.0}', '{"general": 1}'),
    ],
    ids=["0.0-to-null", "1.0-to-1"],
)
def test_version_canonical_text_tells_repaired_model_slots_apart(
    sessions: sessionmaker[Session],
    stored: Any,
    requested: Any,
    old_text: str,
    new_text: str,
) -> None:
    """Real stored rows: the texts differ exactly where ``changed_fields`` says.

    The same literals are the canonical texts of the compare rows in
    ``agent-history-panel.test.tsx`` ("marks Models changed for a ... repair").
    """
    with sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id, models={"general": stored})
        apply_agent_change(
            db,
            agent_id,
            {"models": {"general": requested}},
            actor=WEB,
            authority=SystemWrite(),
        )
        db.commit()
        v1 = agent_versions.get_agent_version(db, agent_id, 1)
        v2 = agent_versions.get_agent_version(db, agent_id, 2)

    assert v1 is not None and v2 is not None
    assert v2["changed_fields"] == ["models"]
    assert v1["canonical"]["models"] == old_text
    assert v2["canonical"]["models"] == new_text
    assert [
        f for f in VERSIONED_FIELDS if v1["canonical"][f] != v2["canonical"][f]
    ] == v2["changed_fields"]
    assert type(v1["content"]["models"]["general"]) is float


# -- base version check ------------------------------------------------------


def _version_row(db: Session, agent_id: int, version_no: int, kind: str) -> None:
    """Insert a version row of ``kind`` holding the agent's current content."""
    db.execute(
        insert(AgentVersion.__table__).values(
            agent_id=agent_id,
            version_no=version_no,
            kind=kind,
            actor_kind="system",
            content=_row_content(db, agent_id),
        )
    )
    db.commit()


def _snapshot(db: Session) -> dict[str, list[tuple[Any, ...]]]:
    """Every row of the tables a change can write, in a stable order."""
    result: dict[str, list[tuple[Any, ...]]] = {}
    for table in (Agent.__table__, AgentVersion.__table__, ConfigOperation.__table__):
        rows = db.execute(select(table).order_by(table.c.id)).all()
        result[table.name] = [tuple(row) for row in rows]
    return result


@pytest.mark.parametrize(
    ("kinds", "base", "expected"),
    [
        ([], 0, 0),
        ([], 1, "conflict"),
        (["initial"], 0, 1),
        (["initial"], 1, 1),
        (["initial", "save"], 0, "conflict"),
        (["initial", "save"], 1, "conflict"),
        (["initial", "save"], 2, 2),
        (["create"], 0, "conflict"),
        (["create"], 1, 1),
        (["create"], 2, "conflict"),
        (["create", "untracked"], 1, "conflict"),
        (["create", "rollback"], 1, "conflict"),
        (["initial", "untracked"], 0, "conflict"),
    ],
)
def test_check_base_version_rule(
    sessions: sessionmaker[Session],
    kinds: list[str],
    base: int,
    expected: int | str,
) -> None:
    with sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id)
        # Another agent's versions never count.
        _version_row(db, _agent(db, user_id, name="other"), 9, "save")
        for number, kind in enumerate(kinds, start=1):
            _version_row(db, agent_id, number, kind)
        if expected == "conflict":
            with pytest.raises(agent_versions.VersionConflict) as caught:
                agent_versions.check_base_version(db, agent_id, base)
            assert caught.value.current_version_no == len(kinds)
            assert caught.value.base_version_no == base
            assert caught.value.agent_id == agent_id
        else:
            assert agent_versions.check_base_version(db, agent_id, base) == expected


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"instructions": "v1"},
        {"name": "renamed"},
        {"instructions": "next"},
    ],
)
def test_stale_base_refuses_the_change_and_writes_nothing(
    sessions: sessionmaker[Session], change: dict[str, Any]
) -> None:
    with sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id)
        _version_row(db, agent_id, 1, "create")
        _save(db, user_id, agent_id, {"instructions": "v2"})
        before = _snapshot(db)
        with pytest.raises(agent_versions.VersionConflict) as caught:
            apply_agent_change(
                db,
                agent_id,
                change,
                actor=WEB,
                authority=OwnedBy(user_id, None),
                base_version_no=1,
            )
        db.rollback()
        assert caught.value.current_version_no == 2
        assert _snapshot(db) == before


def test_stale_base_is_refused_before_the_change_callable_runs(
    sessions: sessionmaker[Session],
) -> None:
    calls: list[dict[str, Any]] = []

    def change(row: dict[str, Any]) -> dict[str, Any]:
        calls.append(row)
        return {"instructions": "next"}

    with sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id)
        _version_row(db, agent_id, 1, "create")
        _version_row(db, agent_id, 2, "save")
        before = _snapshot(db)
        with pytest.raises(agent_versions.VersionConflict):
            apply_agent_change(
                db,
                agent_id,
                change,
                actor=WEB,
                authority=OwnedBy(user_id, None),
                base_version_no=1,
            )
        db.rollback()
        assert calls == []
        assert _snapshot(db) == before


def test_ownership_is_decided_before_the_base_version(
    sessions: sessionmaker[Session],
) -> None:
    with sessions() as db:
        owner = _user(db)
        other = _user(db, "other")
        agent_id = _agent(db, owner)
        _version_row(db, agent_id, 1, "create")
        _version_row(db, agent_id, 2, "save")
        before = _snapshot(db)
        result = apply_agent_change(
            db,
            agent_id,
            {"instructions": "next"},
            actor=WEB,
            authority=OwnedBy(other, None),
            base_version_no=1,
        )
        db.rollback()
        assert result.status == "not_found"
        assert _snapshot(db) == before


@pytest.mark.parametrize("state", ["no_versions", "create", "create_then_raw_edit"])
@pytest.mark.parametrize("pass_base", [False, True])
def test_current_or_absent_base_behaves_as_before(
    sessions: sessionmaker[Session], state: str, pass_base: bool
) -> None:
    def build(db: Session, user_id: int, name: str) -> int:
        if state == "no_versions":
            return _agent(db, user_id, name)
        agent = AgentStore(db).add_agent(
            user_id=user_id, name=name, description=None, instructions="v1"
        )
        db.commit()
        if state == "create_then_raw_edit":
            db.execute(
                Agent.__table__.update()
                .where(Agent.__table__.c.id == agent.id)
                .values(instructions="edited")
            )
            db.commit()
        return int(agent.id)

    outcomes = []
    with sessions() as db:
        user_id = _user(db)
        for name, base_flag in (("plain", False), ("based", pass_base)):
            agent_id = build(db, user_id, name)
            base = agent_versions.current_version_no(db, agent_id)
            applied = apply_agent_change(
                db,
                agent_id,
                {"instructions": "next"},
                actor=WEB,
                authority=OwnedBy(user_id, None),
                base_version_no=base if base_flag else None,
            )
            db.commit()
            outcomes.append(
                (
                    applied.status,
                    applied.version_no,
                    [v.kind for v in _versions(db, agent_id)],
                )
            )
    assert outcomes[0] == outcomes[1]
    assert outcomes[0][0] == "applied"


@pytest.mark.parametrize("value", [-1, True, "1", 1.5])
def test_base_version_no_argument_is_checked_before_reading(
    sessions: sessionmaker[Session], value: Any
) -> None:
    with sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id)
        before = _snapshot(db)
        with pytest.raises(ValueError, match="base_version_no"):
            apply_agent_change(
                db,
                agent_id,
                {"instructions": "next"},
                actor=WEB,
                authority=OwnedBy(user_id, None),
                base_version_no=value,
            )
        db.rollback()
        assert _snapshot(db) == before


def _on_version_read(engine: Any, when: str, action: Any) -> Any:
    """Call ``action`` once, ``when`` (before/after) a statement reads versions.

    Returns a callable that removes the listener.
    """
    fired = []

    def listener(_conn, _cursor, statement, _params, _context, _many):  # type: ignore[no-untyped-def]
        if not fired and "FROM agent_versions" in statement:
            fired.append(statement)
            action()

    event.listen(engine, f"{when}_cursor_execute", listener)

    def remove() -> None:
        event.remove(engine, f"{when}_cursor_execute", listener)
        assert fired

    return remove


def test_version_read_failure_is_not_taken_as_no_versions(
    sessions: sessionmaker[Session],
) -> None:
    def fail() -> None:
        raise OperationalError("x", {}, Exception("read failed"))

    with sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id)
        before = _snapshot(db)
        remove = _on_version_read(db.get_bind(), "before", fail)
        try:
            with pytest.raises(OperationalError):
                apply_agent_change(
                    db,
                    agent_id,
                    {"instructions": "next"},
                    actor=WEB,
                    authority=OwnedBy(user_id, None),
                    base_version_no=0,
                )
        finally:
            remove()
        db.rollback()
        assert _snapshot(db) == before


def test_a_conflict_never_reports_the_base_as_the_newest_version(
    sessions: sessionmaker[Session],
) -> None:
    """Another session commits version 2 while an unlocked check on base 1
    runs. The check sees it or not, but does not refuse base 1 while reporting
    version 1 as the newest."""
    with sessions() as db:
        agent_id = _agent(db, _user(db))
        _version_row(db, agent_id, 1, "create")

    def commit_version_two() -> None:
        with sessions() as other:
            _version_row(other, agent_id, 2, "save")

    with sessions() as db:
        remove = _on_version_read(db.get_bind(), "after", commit_version_two)
        try:
            assert agent_versions.check_base_version(db, agent_id, 1) == 1
        except agent_versions.VersionConflict as conflict:
            assert conflict.current_version_no == 2
        finally:
            remove()


@pytest.mark.parametrize("kind", sorted(agent_versions.VERSION_KINDS))
def test_conflict_counts_every_version_kind_except_initial(
    sessions: sessionmaker[Session], kind: str
) -> None:
    with sessions() as db:
        agent_id = _agent(db, _user(db))
        if kind == "initial":
            _version_row(db, agent_id, 1, kind)
            base = 0
        else:
            _version_row(db, agent_id, 1, "create")
            _version_row(db, agent_id, 2, kind)
            base = 1
        if kind == "initial":
            agent_versions.check_base_version(db, agent_id, base)
        else:
            with pytest.raises(agent_versions.VersionConflict):
                agent_versions.check_base_version(db, agent_id, base)


def _stale_agent(db: Session) -> tuple[int, dict[str, Any]]:
    """An agent at version 2 and the content a save based on version 1 restates."""
    agent_id = _agent(db, _user(db))
    _version_row(db, agent_id, 1, "create")
    _version_row(db, agent_id, 2, "save")
    return agent_id, _row_content(db, agent_id)


def test_stale_base_that_restates_the_current_content_is_accepted(
    sessions: sessionmaker[Session],
) -> None:
    with sessions() as db:
        agent_id, content = _stale_agent(db)
        with pytest.raises(agent_versions.VersionConflict):
            agent_versions.check_base_version(db, agent_id, 1)

        assert agent_versions.check_save_base_version(db, agent_id, 1, content) == 2


@pytest.mark.parametrize("base", [0, 1])
def test_a_failed_read_of_the_base_version_propagates(
    sessions: sessionmaker[Session], base: int
) -> None:
    """It is not taken as "no such version", which would report a conflict."""

    def fail_base_read(conn, cursor, statement, parameters, context, executemany):  # type: ignore[no-untyped-def]
        sql = " ".join(statement.split())
        if sql.startswith(
            ("SELECT agent_versions.content", "SELECT agent_versions.kind")
        ):
            raise OperationalError(statement, parameters, Exception("read failed"))

    with sessions() as db:
        agent_id, _content = _stale_agent(db)
        engine = db.get_bind()
        event.listen(engine, "before_cursor_execute", fail_base_read)
        try:
            with pytest.raises(OperationalError):
                agent_versions.check_save_base_version(db, agent_id, base, {})
        finally:
            event.remove(engine, "before_cursor_execute", fail_base_read)


@pytest.mark.parametrize(("base", "first_kind"), [(0, "initial"), (1, "create")])
def test_the_base_version_is_read_from_the_agent_being_saved(
    sessions: sessionmaker[Session], base: int, first_kind: str
) -> None:
    with sessions() as db:
        user_id = _user(db)
        other_kind = "create" if first_kind == "initial" else "initial"
        other_id = _agent(db, user_id, "other", instructions="other")
        _version_row(db, other_id, 1, other_kind)
        agent_id = _agent(db, user_id)
        _version_row(db, agent_id, 1, first_kind)
        _version_row(db, agent_id, 2, "save")

        assert agent_versions.check_save_base_version(db, agent_id, base, {}) == 2


def test_base_zero_without_an_initial_version_is_not_taken_as_empty_content(
    sessions: sessionmaker[Session],
) -> None:
    with sessions() as db:
        agent_id = _agent(db, _user(db), instructions=None, tool_categories=[])
        _version_row(db, agent_id, 1, "create")
        content = _row_content(db, agent_id)
        empty = {f for f in EMPTY_EQUIVALENT if not content[f]}
        assert empty
        sent = {f: v for f, v in content.items() if f not in empty}

        with pytest.raises(agent_versions.VersionConflict):
            agent_versions.check_save_base_version(db, agent_id, 0, sent)


def test_an_invalid_llm_setting_rolls_the_session_back(
    sessions: sessionmaker[Session],
) -> None:
    with sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id)
        db.execute(select(Agent.id)).first()
        assert db.in_transaction()

        with pytest.raises(ValueError):
            _save(db, user_id, agent_id, {"tool_choice": "AUTO"})

        assert not db.in_transaction()


@pytest.mark.parametrize("changed_since", [False, True])
def test_a_base_version_stored_before_a_field_existed_holds_its_empty_value(
    sessions: sessionmaker[Session], changed_since: bool
) -> None:
    with sessions() as db:
        agent_id, content = _stale_agent(db)
        older = {k: v for k, v in content.items() if k != "tool_choice"}
        db.execute(
            AgentVersion.__table__.update()
            .where(
                AgentVersion.__table__.c.agent_id == agent_id,
                AgentVersion.__table__.c.version_no == 1,
            )
            .values(content=older)
        )
        if changed_since:
            db.execute(
                Agent.__table__.update()
                .where(Agent.__table__.c.id == agent_id)
                .values(tool_choice="auto")
            )
        db.commit()

        if changed_since:
            with pytest.raises(agent_versions.VersionConflict):
                agent_versions.check_save_base_version(db, agent_id, 1, older)
        else:
            assert agent_versions.check_save_base_version(db, agent_id, 1, older) == 2


def test_stale_base_is_refused_when_the_agent_is_deleted_between_the_two_reads(
    sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    read_content = agent_versions._read_versioned_fields

    def delete_then_read(db: Session, agent_id: int) -> dict[str, Any]:
        db.execute(
            AgentVersion.__table__.delete().where(
                AgentVersion.__table__.c.agent_id == agent_id
            )
        )
        db.execute(Agent.__table__.delete().where(Agent.__table__.c.id == agent_id))
        return read_content(db, agent_id)

    with sessions() as db:
        agent_id, content = _stale_agent(db)
        monkeypatch.setattr(agent_versions, "_read_versioned_fields", delete_then_read)

        with pytest.raises(agent_versions.VersionConflict) as caught:
            agent_versions.check_save_base_version(db, agent_id, 1, content)

        assert caught.value.current_version_no == 2
        assert caught.value.base_version_no == 1


def test_stale_base_content_read_failure_propagates(
    sessions: sessionmaker[Session],
) -> None:
    """A failed read of the agent's content is not taken as a difference."""

    def fail_content_read(conn, cursor, statement, parameters, context, executemany):  # type: ignore[no-untyped-def]
        sql = " ".join(statement.split())
        if "agents.instructions" in sql and "FROM agents" in sql:
            raise OperationalError(statement, parameters, Exception("read failed"))

    with sessions() as db:
        agent_id, content = _stale_agent(db)
        engine = db.get_bind()
        event.listen(engine, "before_cursor_execute", fail_content_read)
        try:
            with pytest.raises(OperationalError):
                agent_versions.check_save_base_version(db, agent_id, 1, content)
        finally:
            event.remove(engine, "before_cursor_execute", fail_content_read)


def test_insert_version_refuses_a_kind_it_does_not_know(
    sessions: sessionmaker[Session],
) -> None:
    assert agent_versions.VERSION_KINDS == {
        "create",
        "initial",
        "save",
        "untracked",
        "rollback",
    }
    with sessions() as db:
        agent_id = _agent(db, _user(db))
        before = _snapshot(db)
        with pytest.raises(ValueError, match="Unsupported agent version kind: import"):
            agent_versions._insert_version(
                db,
                agent_id=agent_id,
                version_no=1,
                kind="import",
                actor=WEB,
                content=_row_content(db, agent_id),
            )
        assert _snapshot(db) == before


@pytest.mark.postgresql
def test_concurrent_writes_with_the_same_base_refuse_the_second(
    pg_sessions: sessionmaker[Session],
) -> None:
    """Two connections write on the same base version. The second waits for
    the first's row lock and then finds its base stale."""
    with pg_sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id)
        _save(db, user_id, agent_id, {"instructions": "first save"})
        assert [(v.version_no, v.kind) for v in _versions(db, agent_id)] == [
            (1, "initial"),
            (2, "save"),
        ]

    first_locked = threading.Event()
    errors: list[BaseException] = []

    def write(text_: str, hold: bool) -> None:
        try:
            with pg_sessions() as db:
                if not hold:
                    assert first_locked.wait(timeout=10)
                apply_agent_change(
                    db,
                    agent_id,
                    {"instructions": text_},
                    actor=WEB,
                    authority=OwnedBy(user_id, None),
                    base_version_no=2,
                )
                if hold:
                    first_locked.set()
                    time.sleep(0.5)
                db.commit()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
            first_locked.set()

    threads = [
        threading.Thread(target=write, args=("first", True)),
        threading.Thread(target=write, args=("second", False)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)

    with pg_sessions() as db:
        versions = [(v.version_no, v.kind) for v in _versions(db, agent_id)]

    assert len(errors) == 1
    assert isinstance(errors[0], agent_versions.VersionConflict)
    assert errors[0].current_version_no == 3
    assert versions == [(1, "initial"), (2, "save"), (3, "save")]


@pytest.mark.postgresql
@pytest.mark.parametrize(
    "second_content", ["same as the first", "only the changed field", "different"]
)
def test_concurrent_saves_on_the_same_base_accept_the_second_only_if_it_restates_the_first(
    pg_sessions: sessionmaker[Session], second_content: str
) -> None:
    """Two connections save on the same base. The second waits for the
    first's row lock, then finds its base stale: it is accepted without a new
    version when it restates the first's content, and refused otherwise."""
    with pg_sessions() as db:
        user_id = _user(db)
        agent_id = _agent(db, user_id)
        _save(db, user_id, agent_id, {"instructions": "earlier save"})
        first = {**_row_content(db, agent_id), "instructions": "first"}
    second = {
        "same as the first": first,
        "only the changed field": {"instructions": "first"},
        "different": {**first, "instructions": "second"},
    }[second_content]

    first_locked = threading.Event()
    outcomes: dict[str, AppliedChange | BaseException] = {}

    def write(name: str, change: dict[str, Any], hold: bool) -> None:
        try:
            with pg_sessions() as db:
                # Bounds the wait for the row lock below the join timeout.
                db.execute(text("SET LOCAL lock_timeout = '10s'"))
                if not hold:
                    assert first_locked.wait(timeout=10)
                applied = apply_agent_change(
                    db,
                    agent_id,
                    change,
                    actor=WEB,
                    authority=OwnedBy(user_id, None),
                    base_version_no=2,
                )
                if hold:
                    first_locked.set()
                    time.sleep(0.5)
                db.commit()
            outcomes[name] = applied
        except BaseException as exc:  # noqa: BLE001
            outcomes[name] = exc
            first_locked.set()

    threads = [
        threading.Thread(target=write, args=("first", first, True), daemon=True),
        threading.Thread(target=write, args=("second", second, False), daemon=True),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert [thread.is_alive() for thread in threads] == [False, False]

    with pg_sessions() as db:
        versions = [(v.version_no, v.kind) for v in _versions(db, agent_id)]
        stored = _row_content(db, agent_id)["instructions"]

    assert outcomes["first"] == AppliedChange("applied", agent_id, 3)
    if second_content != "different":
        assert outcomes["second"] == AppliedChange("no_change", agent_id, 3)
    else:
        assert isinstance(outcomes["second"], agent_versions.VersionConflict)
        assert outcomes["second"].current_version_no == 3
    assert versions == [(1, "initial"), (2, "save"), (3, "save")]
    assert stored == "first"
