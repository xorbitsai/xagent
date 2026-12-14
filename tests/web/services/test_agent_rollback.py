"""Rolling an agent back to one of its versions (``agent_rollback``).

The service is driven the way the web routes drive it: every step runs in
one Session of the database under test. The dialect-sensitive cases run on
SQLite (with the repository's connection pragmas) and on PostgreSQL, whose
half comes from ``disposable_database_factory`` and skips when
``XAGENT_TEST_POSTGRES_URL`` is unset.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, event, insert, select
from sqlalchemy.orm import Session, sessionmaker

from tests.shared.postgres_disposable import disposable_database_factory
from xagent.core.tools.adapters.vibe.selection_spec import normalize_mcp_server_name
from xagent.db.sqlite import apply_sqlite_concurrency_pragmas
from xagent.web.api.v1 import agents as v1_agents
from xagent.web.api.v1.errors import V1ErrorCode
from xagent.web.models.agent import Agent
from xagent.web.models.agent_version import AgentVersion
from xagent.web.models.config_operation import ConfigOperation
from xagent.web.models.database import Base
from xagent.web.models.model import Model as DBModel
from xagent.web.models.user import User, UserModel
from xagent.web.schemas.agent import AgentRollbackResult
from xagent.web.services import agent_management, agent_rollback, agent_team_scope
from xagent.web.services.agent_management import ModelSlotsUnusableError
from xagent.web.services.agent_rollback import (
    RollbackAgentNotFound,
    RollbackRefused,
    RollbackVersionNotFound,
)
from xagent.web.services.agent_store import AgentStore
from xagent.web.services.agent_team_scope import AgentTeamScope
from xagent.web.services.agent_versions import (
    VERSIONED_FIELDS,
    ConfigActor,
    SessionBoundaryError,
    VersionConflict,
    canonical_value,
    same_value,
)
from xagent.web.services.mcp_server_management import HolderConnectorNames

TEAM = 7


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
    yield from _sqlite_sessions(tmp_path / "rollback.db")


@pytest.fixture()
def pg_sessions() -> Iterator[sessionmaker[Session]]:
    with disposable_database_factory("xagent_agent_rollback") as make_database:
        engine = make_database("r")
        Base.metadata.create_all(engine)
        yield sessionmaker(autocommit=False, autoflush=False, bind=engine)


@pytest.fixture(
    params=["sqlite", pytest.param("postgresql", marks=pytest.mark.postgresql)]
)
def sessions(request: pytest.FixtureRequest) -> sessionmaker[Session]:
    name = "sqlite_sessions" if request.param == "sqlite" else "pg_sessions"
    return request.getfixturevalue(name)


class _World:
    """The knowledge bases and connectors the acting user can see."""

    def __init__(self) -> None:
        self.knowledge_bases: set[str] = set()
        self.connectors: set[str] = set()
        self.kb_lookups: list[list[str]] = []


@pytest.fixture(autouse=True)
def world(monkeypatch: pytest.MonkeyPatch) -> Iterator[_World]:
    state = _World()

    async def find_missing(names: list[str], **_kwargs: Any) -> list[str]:
        state.kb_lookups.append(list(names))
        # As the real lookup: blank names are skipped, the others stripped,
        # and the stripped names reported.
        requested = [name.strip() for name in names if name and name.strip()]
        return [name for name in requested if name not in state.knowledge_bases]

    def connector_names(_db: Any, _user_id: int) -> HolderConnectorNames:
        visible = frozenset(state.connectors)
        return HolderConnectorNames(
            visible=visible,
            own_active=visible,
            own_inactive=frozenset(),
            team_keys=frozenset(),
        )

    monkeypatch.setattr(agent_management, "find_missing_knowledge_bases", find_missing)
    monkeypatch.setattr(agent_rollback, "holder_connector_names", connector_names)
    agent_team_scope.set_agent_team_hooks()
    yield state
    agent_team_scope.set_agent_team_hooks()


def _user(db: Session, name: str = "owner") -> int:
    user = User(username=name, password_hash="x", is_admin=False)
    db.add(user)
    db.commit()
    return int(user.id)


def _model(db: Session, name: str, *, active: bool = True) -> int:
    result = db.execute(
        insert(DBModel.__table__).values(
            model_id=name,
            category="llm",
            model_provider="openai",
            model_name=name,
            _api_key_encrypted="x",
            is_active=active,
        )
    )
    db.commit()
    return int(result.inserted_primary_key[0])


def _create(db: Session, user_id: int, **fields: Any) -> int:
    values: dict[str, Any] = {
        "description": None,
        "instructions": "v1",
        "tool_categories": ["basic_tools"],
        **fields,
    }
    agent = AgentStore(db).create_agent(user_id=user_id, name="a", **values)
    return int(agent.id)


def _save(db: Session, user_id: int, agent_id: int, **updates: Any) -> None:
    updated = AgentStore(db).update_agent_fields(
        user_id, agent_id, updates, actor=ConfigActor.user(user_id, entry_point="web")
    )
    assert updated is not None


def _raw_set(db: Session, agent_id: int, **values: Any) -> None:
    """Change the row without a version, as a test fixture."""
    db.execute(
        Agent.__table__.update()
        .where(Agent.__table__.c.id == agent_id)
        .values(**values)
    )
    db.commit()


def _runner(db: Session) -> Any:
    async def run(step: Any) -> Any:
        return step(db)

    return run


async def _rollback(
    db: Session,
    user_id: int,
    agent_id: int,
    version_no: int,
    base_version_no: int | None = None,
) -> AgentRollbackResult:
    return await agent_rollback.rollback_agent(
        _runner(db),
        user_id=user_id,
        is_admin=False,
        agent_id=agent_id,
        version_no=version_no,
        actor=ConfigActor.user(user_id, entry_point="web"),
        base_version_no=base_version_no,
    )


async def _preview(
    db: Session, user_id: int, agent_id: int, version_no: int
) -> agent_rollback.RollbackPlan:
    return await agent_rollback.preview_rollback(
        _runner(db),
        user_id=user_id,
        is_admin=False,
        agent_id=agent_id,
        version_no=version_no,
    )


def _versions(db: Session, agent_id: int) -> list[dict[str, Any]]:
    table = AgentVersion.__table__
    return [
        dict(row)
        for row in db.execute(
            select(table).where(table.c.agent_id == agent_id).order_by(table.c.id)
        ).mappings()
    ]


def _row(db: Session, agent_id: int) -> dict[str, Any]:
    table = Agent.__table__
    return dict(
        db.execute(select(table).where(table.c.id == agent_id)).mappings().one()
    )


def _operations(db: Session, agent_id: int) -> list[dict[str, Any]]:
    table = ConfigOperation.__table__
    return [
        dict(row)
        for row in db.execute(
            select(table).where(table.c.agent_id == agent_id).order_by(table.c.id)
        ).mappings()
    ]


def _canonical(content: dict[str, Any]) -> dict[str, Any]:
    return {name: canonical_value(name, content.get(name)) for name in VERSIONED_FIELDS}


# -- what a rollback records ------------------------------------------------


async def test_rollback_records_a_rollback_version_equal_to_version_n(
    sessions: sessionmaker[Session],
) -> None:
    with sessions() as db:
        user_id = _user(db)
        agent_id = _create(db, user_id, suggested_prompts=["hi"])
        _save(db, user_id, agent_id, instructions="v2", execution_mode="flash")
        _save(db, user_id, agent_id, instructions="v3", suggested_prompts=[])
        version_1 = _versions(db, agent_id)[0]["content"]

        result = await _rollback(db, user_id, agent_id, 1)

    with sessions() as db:
        versions = _versions(db, agent_id)
        row = _row(db, agent_id)
        operations = _operations(db, agent_id)

    assert (result.status, result.version_no, result.restored_from_version_no) == (
        "applied",
        4,
        1,
    )
    newest = versions[-1]
    assert (newest["version_no"], newest["kind"]) == (4, "rollback")
    assert newest["restored_from_version_no"] == 1
    assert (newest["actor_kind"], newest["actor_source"]) == ("user", "web")
    assert _canonical(newest["content"]) == _canonical(version_1)
    assert _canonical(row) == _canonical(version_1)
    # Every other kind leaves the column empty.
    assert [v["restored_from_version_no"] for v in versions[:-1]] == [None] * 3
    last = operations[-1]
    assert (last["action"], last["version_no"]) == ("rollback", 4)
    assert last["changed_fields"] == [
        "instructions",
        "execution_mode",
        "suggested_prompts",
    ]


async def test_rollback_to_the_current_content_writes_nothing(
    sessions: sessionmaker[Session],
) -> None:
    with sessions() as db:
        user_id = _user(db)
        agent_id = _create(db, user_id)
        _save(db, user_id, agent_id, instructions="v2")
        # Equal to version 1 in canonical form, so version 3 restores it.
        _save(db, user_id, agent_id, instructions="  v1\n")
        before = (
            _versions(db, agent_id),
            _operations(db, agent_id),
            _row(db, agent_id),
        )

        result = await _rollback(db, user_id, agent_id, 1)

    with sessions() as db:
        after = (_versions(db, agent_id), _operations(db, agent_id), _row(db, agent_id))

    assert (result.status, result.version_no) == ("no_change", 3)
    assert after == before


async def test_missing_version_is_not_found_and_writes_nothing(
    sessions: sessionmaker[Session],
) -> None:
    with sessions() as db:
        user_id = _user(db)
        agent_id = _create(db, user_id)
        before = _versions(db, agent_id)
        with pytest.raises(RollbackVersionNotFound):
            await _rollback(db, user_id, agent_id, 2)
        with pytest.raises(RollbackVersionNotFound):
            await _preview(db, user_id, agent_id, 2)
    with sessions() as db:
        assert _versions(db, agent_id) == before


async def test_lock_time_ownership_decides(
    sqlite_sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The editing predicate is part of the locked read, not only step 1."""
    with sqlite_sessions() as db:
        owner = _user(db, "owner")
        other = _user(db, "other")
        agent_id = _create(db, owner)
        _save(db, owner, agent_id, instructions="v2")
        real = agent_rollback._prepare_sync

        def prepare_then_transfer(*args: Any) -> Any:
            prepared = real(*args)
            _raw_set(db, agent_id, user_id=other)
            return prepared

        monkeypatch.setattr(agent_rollback, "_prepare_sync", prepare_then_transfer)
        with pytest.raises(RollbackAgentNotFound):
            await _rollback(db, owner, agent_id, 1)
    with sqlite_sessions() as db:
        assert [v["kind"] for v in _versions(db, agent_id)] == ["create", "save"]


# -- the base version --------------------------------------------------------


@pytest.mark.parametrize(
    ("base", "applied"),
    [(None, True), (3, True), (2, False), (1, False), (4, False)],
)
async def test_rollback_with_a_stale_base_is_refused_and_writes_nothing(
    sessions: sessionmaker[Session], base: int | None, applied: bool
) -> None:
    with sessions() as db:
        user_id = _user(db)
        agent_id = _create(db, user_id)
        _save(db, user_id, agent_id, instructions="v2")
        _save(db, user_id, agent_id, instructions="v3")
        before = _state(sessions, agent_id)
        if applied:
            result = await _rollback(db, user_id, agent_id, 1, base_version_no=base)
            assert (result.status, result.version_no) == ("applied", 4)
        else:
            with pytest.raises(VersionConflict) as caught:
                await _rollback(db, user_id, agent_id, 1, base_version_no=base)
            assert caught.value.current_version_no == 3
    if not applied:
        assert _state(sessions, agent_id) == before


@pytest.mark.parametrize(
    "case", ["not_editable", "missing_version", "stale_beats_validate", "validate"]
)
async def test_rollback_guard_order(sessions: sessionmaker[Session], case: str) -> None:
    with sessions() as db:
        user_id = _user(db)
        other = _user(db, "other")
        agent_id = _create(
            db, user_id, knowledge_bases=["gone"], tool_categories=["knowledge"]
        )
        _save(db, user_id, agent_id, instructions="v2")
        _save(db, user_id, agent_id, instructions="v3")
        if case == "not_editable":
            _raw_set(db, agent_id, user_id=other)
        before = _state(sessions, agent_id)
        expected: dict[str, Any] = {
            "not_editable": (RollbackAgentNotFound, 1, 1),
            "missing_version": (RollbackVersionNotFound, 9, 1),
            "stale_beats_validate": (VersionConflict, 1, 1),
            "validate": (RollbackRefused, 1, 3),
        }
        error, version_no, base = expected[case]
        with pytest.raises(error):
            await _rollback(db, user_id, agent_id, version_no, base_version_no=base)
    assert _state(sessions, agent_id) == before


async def test_preview_reads_the_version_number_before_the_row(
    sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    with sessions() as db:
        user_id = _user(db)
        agent_id = _create(db, user_id)
        _save(db, user_id, agent_id, instructions="v2")
        real = agent_rollback._read_target
        calls: list[int] = []

        def read_after_a_save(*args: Any) -> Any:
            # The first call is the pre-lock step; the second is the
            # preview's own read.
            calls.append(1)
            if len(calls) == 2:
                _save(db, user_id, agent_id, instructions="v3")
            return real(*args)

        monkeypatch.setattr(agent_rollback, "_read_target", read_after_a_save)
        plan = await _preview(db, user_id, agent_id, 1)
        monkeypatch.undo()

        assert len(calls) == 2
        assert plan.current_version_no == 2
        with pytest.raises(VersionConflict) as caught:
            await _rollback(
                db, user_id, agent_id, 1, base_version_no=plan.current_version_no
            )
        assert caught.value.current_version_no == 3


# -- model slots ------------------------------------------------------------


# The fourth case, a slot that is empty now, follows below.
@pytest.mark.parametrize("case", ["present", "deleted", "inactive"])
async def test_model_slots(sessions: sessionmaker[Session], case: str) -> None:
    with sessions() as db:
        user_id = _user(db)
        old = _model(db, "old-model")
        current = _model(db, "current-model")
        agent_id = _create(db, user_id, models={"general": old, "visual": old})
        _save(db, user_id, agent_id, models={"general": current, "visual": current})
        if case == "deleted":
            db.execute(DBModel.__table__.delete().where(DBModel.__table__.c.id == old))
            db.commit()
        if case == "inactive":
            db.execute(
                DBModel.__table__.update()
                .where(DBModel.__table__.c.id == old)
                .values(is_active=False)
            )
            db.commit()

        plan = await _preview(db, user_id, agent_id, 1)
        result = await _rollback(db, user_id, agent_id, 1)

    with sessions() as db:
        models = canonical_value("models", _row(db, agent_id)["models"])
        newest = _versions(db, agent_id)[-1]

    kept = [k.model_dump() for k in plan.kept_model_slots]
    if case == "present":
        assert models == {"general": old, "visual": old}
        assert kept == []
    else:
        reason = "missing" if case == "deleted" else "inactive"
        assert models == {"general": current, "visual": current}
        assert kept == [
            {
                "slot": slot,
                "reason": reason,
                "version_model_id": old,
                "version_model_name": None if case == "deleted" else "old-model",
                "current_model_id": current,
                "current_model_name": "current-model",
            }
            for slot in ("general", "visual")
        ]
    # With every slot kept the rollback changes nothing.
    assert result.status == ("applied" if case == "present" else "no_change")
    assert canonical_value("models", newest["content"]["models"]) == models


async def test_kept_slot_that_is_empty_now_stays_empty(
    sessions: sessionmaker[Session],
) -> None:
    with sessions() as db:
        user_id = _user(db)
        old = _model(db, "old-model")
        current = _model(db, "current-model")
        agent_id = _create(db, user_id, models={"general": current, "visual": old})
        _save(db, user_id, agent_id, models={"general": current})
        _save(db, user_id, agent_id, instructions="v3")
        db.execute(DBModel.__table__.delete().where(DBModel.__table__.c.id == old))
        db.commit()

        plan = await _preview(db, user_id, agent_id, 1)
        result = await _rollback(db, user_id, agent_id, 1)

    with sessions() as db:
        models = canonical_value("models", _row(db, agent_id)["models"])

    assert [k.model_dump() for k in plan.kept_model_slots] == [
        {
            "slot": "visual",
            "reason": "missing",
            "version_model_id": old,
            "version_model_name": None,
            "current_model_id": None,
            "current_model_name": None,
        }
    ]
    assert models == {"general": current}
    assert result.status == "applied"
    assert plan.changed_fields == ("instructions",)


@pytest.mark.parametrize("gone", ["deleted", "inactive"])
async def test_a_slot_that_already_holds_version_ns_model_is_not_listed(
    sessions: sessionmaker[Session], gone: str
) -> None:
    with sessions() as db:
        user_id = _user(db)
        model = _model(db, "gpt")
        agent_id = _create(db, user_id, models={"general": model})
        _save(db, user_id, agent_id, instructions="v2")
        table = DBModel.__table__
        if gone == "deleted":
            db.execute(table.delete().where(table.c.id == model))
        else:
            db.execute(
                table.update().where(table.c.id == model).values(is_active=False)
            )
        db.commit()

        plan = await _preview(db, user_id, agent_id, 1)
        result = await _rollback(db, user_id, agent_id, 1)

    with sessions() as db:
        models = canonical_value("models", _row(db, agent_id)["models"])

    assert plan.kept_model_slots == ()
    assert plan.changed_fields == ("instructions",)
    assert models == {"general": model}
    assert result.status == "applied"


# -- references that no longer resolve (A-2) --------------------------------


def _team_connector_check(world: _World) -> Any:
    """A team connector check reporting, as an installed one does, each
    explicit ``mcp:<name>`` that resolves to no connector the user can see
    as ``unresolved``, once per normalized name. Every connector it
    resolves counts as shared."""

    def check(_db: Any, _user_id: int, _team_id: int, value: Any) -> list:
        names = {
            normalize_mcp_server_name(entry[len("mcp:") :])
            for entry in value
            if isinstance(entry, str) and entry.startswith("mcp:")
        }
        return [
            {"type": "mcp", "name": name, "reason": "unresolved"}
            for name in sorted(names - world.connectors)
        ]

    return check


def _version_with_reference(
    db: Session, user_id: int, reference: str, world: _World
) -> int:
    if reference == "connector":
        world.connectors = {"crm"}
        agent_id = _create(db, user_id, tool_categories=["basic_tools", "mcp:crm"])
        _save(db, user_id, agent_id, tool_categories=["basic_tools"])
    else:
        world.knowledge_bases = {"docs"}
        agent_id = _create(
            db,
            user_id,
            knowledge_bases=["docs"],
            tool_categories=["basic_tools", "knowledge"],
        )
        _save(db, user_id, agent_id, knowledge_bases=[])
    return agent_id


@pytest.mark.parametrize("owner", ["personal", "team"])
@pytest.mark.parametrize("reference", ["connector", "knowledge_base"])
@pytest.mark.parametrize("gone", ["deleted", "renamed"])
async def test_rollback_to_a_version_with_an_unresolvable_reference_is_refused(
    sessions: sessionmaker[Session],
    world: _World,
    owner: str,
    reference: str,
    gone: str,
) -> None:
    with sessions() as db:
        user_id = _user(db)
        if owner == "team":
            agent_team_scope.set_agent_team_scope_hook(
                lambda _db, _uid: AgentTeamScope(team_id=TEAM, is_team_admin=True)
            )
        agent_id = _version_with_reference(db, user_id, reference, world)
        if owner == "team":
            _raw_set(db, agent_id, team_id=TEAM)
        # Renamed without the version rows being rewritten: only the new
        # name resolves.
        names = set() if gone == "deleted" else {"renamed"}
        if reference == "connector":
            world.connectors = names
        else:
            world.knowledge_bases = names
        before = (_row(db, agent_id), _versions(db, agent_id))

        plan = await _preview(db, user_id, agent_id, 1)
        with pytest.raises(RollbackRefused) as refused:
            await _rollback(db, user_id, agent_id, 1)

    with sessions() as db:
        after = (_row(db, agent_id), _versions(db, agent_id))

    code = (
        "connectors_not_visible"
        if reference == "connector"
        else "knowledge_bases_not_visible"
    )
    name = "crm" if reference == "connector" else "docs"
    assert [(p.code, p.items) for p in refused.value.problems] == [(code, [name])]
    assert [(p.code, p.items) for p in plan.problems] == [(code, [name])]
    assert after == before


async def test_knowledge_bases_are_looked_up_before_the_row_lock(
    sqlite_sessions: sessionmaker[Session], world: _World
) -> None:
    with sqlite_sessions() as db:
        user_id = _user(db)
        agent_id = _version_with_reference(db, user_id, "knowledge_base", world)
        world.kb_lookups.clear()
        await _rollback(db, user_id, agent_id, 1)
    # One asynchronous lookup, with version 1's names.
    assert world.kb_lookups == [["docs"]]


async def test_a_name_not_looked_up_before_the_lock_is_refused(
    sqlite_sessions: sessionmaker[Session],
    world: _World,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Version N rewritten between the steps: the new name was never checked."""
    with sqlite_sessions() as db:
        user_id = _user(db)
        agent_id = _version_with_reference(db, user_id, "knowledge_base", world)
        world.knowledge_bases = {"docs", "manual"}
        real = agent_rollback._prepare_sync

        def prepare_then_rewrite(*args: Any) -> Any:
            prepared = real(*args)
            table = AgentVersion.__table__
            content = db.execute(
                select(table.c.content).where(
                    table.c.agent_id == agent_id, table.c.version_no == 1
                )
            ).scalar_one()
            db.execute(
                table.update()
                .where(table.c.agent_id == agent_id, table.c.version_no == 1)
                .values(content={**content, "knowledge_bases": ["manual"]})
            )
            db.commit()
            return prepared

        monkeypatch.setattr(agent_rollback, "_prepare_sync", prepare_then_rewrite)
        with pytest.raises(RollbackRefused) as refused:
            await _rollback(db, user_id, agent_id, 1)

    assert [(p.code, p.items) for p in refused.value.problems] == [
        ("knowledge_bases_not_visible", ["manual"])
    ]


@pytest.mark.parametrize("state", ["present", "deleted"])
async def test_a_padded_knowledge_base_name_is_looked_up_without_its_spaces(
    sessions: sessionmaker[Session], world: _World, state: str
) -> None:
    """The web save stores a name as sent; the lookup strips it and reports
    the stripped name. The rollback refuses a deleted one and restores a
    present one, as a save would."""
    with sessions() as db:
        user_id = _user(db)
        world.knowledge_bases = {"docs"}
        agent_id = _create(
            db,
            user_id,
            knowledge_bases=[" docs "],
            tool_categories=["basic_tools", "knowledge"],
        )
        _save(db, user_id, agent_id, knowledge_bases=[])
        if state == "deleted":
            world.knowledge_bases = set()
        before = (_row(db, agent_id), _versions(db, agent_id))

        plan = await _preview(db, user_id, agent_id, 1)
        if state == "deleted":
            with pytest.raises(RollbackRefused) as refused:
                await _rollback(db, user_id, agent_id, 1)
        else:
            result = await _rollback(db, user_id, agent_id, 1)

    with sessions() as db:
        after = (_row(db, agent_id), _versions(db, agent_id))

    if state == "deleted":
        expected = [("knowledge_bases_not_visible", [" docs "])]
        assert [(p.code, p.items) for p in plan.problems] == expected
        assert [(p.code, p.items) for p in refused.value.problems] == expected
        assert after == before
    else:
        assert plan.problems == ()
        assert result.status == "applied"
        assert after[0]["knowledge_bases"] == [" docs "]


async def test_knowledge_tool_check_applies_to_the_restored_content(
    sessions: sessionmaker[Session], world: _World
) -> None:
    with sessions() as db:
        user_id = _user(db)
        world.knowledge_bases = {"docs"}
        agent_id = _create(
            db, user_id, knowledge_bases=["docs"], tool_categories=["basic_tools"]
        )
        _save(db, user_id, agent_id, knowledge_bases=[])
        with pytest.raises(RollbackRefused) as refused:
            await _rollback(db, user_id, agent_id, 1)

    assert [p.code for p in refused.value.problems] == ["knowledge_tool_disabled"]
    assert refused.value.problems[0].message == (
        "Knowledge bases are selected but the Knowledge tool category is not enabled."
    )


@pytest.mark.parametrize("reference", ["connector", "knowledge_base"])
async def test_team_agent_references_must_be_shared_with_the_team(
    sessions: sessionmaker[Session], world: _World, reference: str
) -> None:
    calls: list[tuple[int, int, Any]] = []

    def unshared_connectors(_db: Any, user_id: int, team_id: int, value: Any) -> list:
        calls.append((user_id, team_id, value))
        return [{"type": "mcp", "id": 1, "name": "crm"}] if "mcp:crm" in value else []

    def unshared_kbs(_db: Any, user_id: int, team_id: int, value: Any) -> list:
        calls.append((user_id, team_id, value))
        return ["docs"] if "docs" in value else []

    with sessions() as db:
        user_id = _user(db)
        agent_id = _version_with_reference(db, user_id, reference, world)
        agent_team_scope.set_agent_team_hooks(
            scope=lambda _db, _uid: AgentTeamScope(team_id=TEAM, is_team_admin=True),
            connector_validator=unshared_connectors,
            knowledge_base_validator=unshared_kbs,
        )
        _raw_set(db, agent_id, team_id=TEAM)
        with pytest.raises(RollbackRefused) as refused:
            await _rollback(db, user_id, agent_id, 1)

    expected = (
        ("connectors_not_shared", [{"name": "crm", "reason": "not_shared"}])
        if reference == "connector"
        else ("knowledge_bases_not_shared", ["docs"])
    )
    assert [(p.code, p.items) for p in refused.value.problems] == [expected]
    # Only the field that changes is checked, as on a save.
    assert len(calls) == 1 and calls[0][:2] == (user_id, TEAM)
    # A connector the key holder can see but the team cannot use.
    assert v1_agents._refused_error(refused.value).code == (
        V1ErrorCode.CONNECTOR_NOT_SHARED
        if reference == "connector"
        else V1ErrorCode.INVALID_INPUT
    )


@pytest.mark.parametrize("owner", ["personal", "team"])
async def test_a_deleted_connector_is_reported_once_as_not_visible(
    sessions: sessionmaker[Session], world: _World, owner: str
) -> None:
    """The team check reports a name it cannot resolve as ``unresolved``; it
    is gone for the user, so only "not visible" is reported and ``/v1``
    answers ``invalid_input``, not ``connector_not_shared``."""

    with sessions() as db:
        user_id = _user(db)
        agent_id = _version_with_reference(db, user_id, "connector", world)
        if owner == "team":
            agent_team_scope.set_agent_team_hooks(
                scope=lambda _db, _uid: AgentTeamScope(
                    team_id=TEAM, is_team_admin=True
                ),
                connector_validator=_team_connector_check(world),
            )
            _raw_set(db, agent_id, team_id=TEAM)
        world.connectors = set()
        with pytest.raises(RollbackRefused) as refused:
            await _rollback(db, user_id, agent_id, 1)

    assert [(p.code, p.items) for p in refused.value.problems] == [
        ("connectors_not_visible", ["crm"])
    ]
    error = v1_agents._refused_error(refused.value)
    assert (error.code, error.http_status) == (V1ErrorCode.INVALID_INPUT, 400)


@pytest.mark.parametrize("owner", ["personal", "team"])
@pytest.mark.parametrize("edit", ["instructions_only", "another_tool", "respelled"])
async def test_a_connector_the_agent_already_references_is_checked_as_on_a_save(
    sessions: sessionmaker[Session], world: _World, owner: str, edit: str
) -> None:
    """Deleting a connector leaves ``mcp:crm`` in the agent. A rollback that
    keeps it, also spelled another way, is not refused as not visible. On a
    team agent whose tool categories change, the team check runs on the
    whole list, as on a save, and reports the deleted connector as
    ``unresolved``; when they stay the same it does not run."""
    later_tools = {
        "instructions_only": ["basic_tools", "mcp:crm"],
        "another_tool": ["basic_tools", "web_tools", "mcp:crm"],
        "respelled": ["basic_tools", "mcp:CRM"],
    }[edit]
    with sessions() as db:
        user_id = _user(db)
        world.connectors = {"crm"}
        agent_id = _create(db, user_id, tool_categories=["basic_tools", "mcp:crm"])
        _save(db, user_id, agent_id, instructions="v2")
        world.connectors = set()
        _save(db, user_id, agent_id, instructions="v3", tool_categories=later_tools)
        check = _team_connector_check(world)
        if owner == "team":
            agent_team_scope.set_agent_team_hooks(
                scope=lambda _db, _uid: AgentTeamScope(
                    team_id=TEAM, is_team_admin=True
                ),
                connector_validator=check,
            )
            _raw_set(db, agent_id, team_id=TEAM)
        else:
            # Installed but not run: a personal agent has no team.
            agent_team_scope.set_agent_team_hooks(connector_validator=check)
        before = (_row(db, agent_id), _versions(db, agent_id))

        plan = await _preview(db, user_id, agent_id, 2)
        refused_on_team = owner == "team" and edit != "instructions_only"
        if refused_on_team:
            with pytest.raises(RollbackRefused) as refused:
                await _rollback(db, user_id, agent_id, 2)
        else:
            result = await _rollback(db, user_id, agent_id, 2)

    with sessions() as db:
        after = (_row(db, agent_id), _versions(db, agent_id))

    assert plan.changed_fields == (
        ("instructions",)
        if edit == "instructions_only"
        else ("instructions", "tool_categories")
    )
    if refused_on_team:
        expected = [
            ("connectors_not_shared", [{"name": "crm", "reason": "unresolved"}])
        ]
        assert [(p.code, p.items) for p in plan.problems] == expected
        assert [(p.code, p.items) for p in refused.value.problems] == expected
        # As the /v1 connector write answers a connector the team cannot
        # resolve.
        assert (
            v1_agents._refused_error(refused.value).code
            == V1ErrorCode.CONNECTOR_NOT_SHARED
        )
        assert after == before
    else:
        assert plan.problems == ()
        assert result.status == "applied"
        assert "mcp:crm" in after[0]["tool_categories"]


async def test_a_row_changed_without_a_version_is_recorded_before_the_rollback(
    sessions: sessionmaker[Session],
) -> None:
    """The baseline check runs for a rollback as for a save."""
    with sessions() as db:
        user_id = _user(db)
        agent_id = _create(db, user_id)
        _save(db, user_id, agent_id, instructions="v2")
        _raw_set(db, agent_id, instructions="raw")

        result = await _rollback(db, user_id, agent_id, 1)

    with sessions() as db:
        versions = _versions(db, agent_id)
        actions = [o["action"] for o in _operations(db, agent_id)]

    assert [(v["version_no"], v["kind"]) for v in versions] == [
        (1, "create"),
        (2, "save"),
        (3, "untracked"),
        (4, "rollback"),
    ]
    assert versions[2]["content"]["instructions"] == "raw"
    assert versions[3]["content"]["instructions"] == "v1"
    assert actions[-2:] == ["untracked_detected", "rollback"]
    assert result.version_no == 4


async def test_the_cache_is_cleared_after_the_commit(
    sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read between clearing and committing would cache the old content."""
    seen: list[str] = []

    def read_committed(*_args: Any) -> None:
        with sessions() as other:
            seen.append(_row(other, agent_id)["instructions"])

    with sessions() as db:
        user_id = _user(db)
        agent_id = _create(db, user_id)
        _save(db, user_id, agent_id, instructions="v2")
        monkeypatch.setattr(agent_rollback, "invalidate_agent_cache", read_committed)

        await _rollback(db, user_id, agent_id, 1)

    assert seen == ["v1"]


async def test_rollback_with_a_stale_base_leaves_the_cache(
    sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    cleared: list[Any] = []
    monkeypatch.setattr(
        agent_rollback, "invalidate_agent_cache", lambda *args: cleared.append(args)
    )

    with sessions() as db:
        user_id = _user(db)
        agent_id = _create(db, user_id)
        _save(db, user_id, agent_id, instructions="v2")
        with pytest.raises(VersionConflict):
            await _rollback(db, user_id, agent_id, 1, base_version_no=1)
        assert cleared == []
        await _rollback(db, user_id, agent_id, 1, base_version_no=2)
        assert len(cleared) == 1


async def test_a_gone_connector_beside_an_unshared_one_is_invalid_input(
    sessions: sessionmaker[Session], world: _World
) -> None:
    """``connector_not_shared`` only when no refused connector is gone."""

    def unshared(_db: Any, _user_id: int, _team_id: int, value: Any) -> list:
        return [{"type": "mcp", "id": 1, "name": "crm"}] if "mcp:crm" in value else []

    with sessions() as db:
        user_id = _user(db)
        world.connectors = {"crm", "erp"}
        agent_id = _create(
            db, user_id, tool_categories=["basic_tools", "mcp:crm", "mcp:erp"]
        )
        _save(db, user_id, agent_id, tool_categories=["basic_tools"])
        agent_team_scope.set_agent_team_hooks(
            scope=lambda _db, _uid: AgentTeamScope(team_id=TEAM, is_team_admin=True),
            connector_validator=unshared,
        )
        _raw_set(db, agent_id, team_id=TEAM)
        world.connectors = {"crm"}
        with pytest.raises(RollbackRefused) as refused:
            await _rollback(db, user_id, agent_id, 1)

    assert [p.code for p in refused.value.problems] == [
        "connectors_not_visible",
        "connectors_not_shared",
    ]
    assert v1_agents._refused_error(refused.value).code == V1ErrorCode.INVALID_INPUT


async def test_a_team_check_that_ends_the_transaction_fails_the_rollback(
    sessions: sessionmaker[Session], world: _World
) -> None:
    """The team checks run under the row lock; one that commits releases it,
    so the rollback fails with nothing written, as a save does."""

    def committing(db: Any, _user_id: int, _team_id: int, _value: Any) -> list:
        db.commit()
        return []

    with sessions() as db:
        user_id = _user(db)
        world.connectors = {"crm"}
        agent_id = _create(db, user_id, tool_categories=["basic_tools", "mcp:crm"])
        _save(db, user_id, agent_id, tool_categories=["basic_tools"])
        agent_team_scope.set_agent_team_hooks(
            scope=lambda _db, _uid: AgentTeamScope(team_id=TEAM, is_team_admin=True),
            connector_validator=committing,
        )
        _raw_set(db, agent_id, team_id=TEAM)
        before = (_row(db, agent_id), _versions(db, agent_id))
        with pytest.raises(SessionBoundaryError):
            await _rollback(db, user_id, agent_id, 1)

    with sessions() as db:
        after = (_row(db, agent_id), _versions(db, agent_id))
    assert after == before


# -- the preview ------------------------------------------------------------


async def test_preview_matches_the_rollback(sessions: sessionmaker[Session]) -> None:
    with sessions() as db:
        user_id = _user(db)
        old = _model(db, "old-model")
        current = _model(db, "current-model")
        agent_id = _create(db, user_id, models={"general": old}, skills=["a"])
        _save(
            db,
            user_id,
            agent_id,
            instructions="v2",
            skills=["b"],
            models={"general": current},
        )
        db.execute(DBModel.__table__.delete().where(DBModel.__table__.c.id == old))
        db.commit()
        before = (_row(db, agent_id), _versions(db, agent_id))

        plan = await _preview(db, user_id, agent_id, 1)
        unchanged = (_row(db, agent_id), _versions(db, agent_id))
        result = await _rollback(db, user_id, agent_id, 1)

    with sessions() as db:
        operation = _operations(db, agent_id)[-1]
        newest = _versions(db, agent_id)[-1]

    assert unchanged == before
    preview = plan.preview()
    assert preview.version_no == 1 and preview.current_version_no == 2
    assert preview.can_roll_back is True and preview.problems == []
    assert preview.changed_fields == operation["changed_fields"]
    assert preview.changed_fields == ["instructions", "skills"]
    assert [k.slot for k in preview.kept_models] == ["general"]
    assert _canonical(newest["content"]) == _canonical(plan.content)
    assert result.version_no == 3


async def test_preview_lists_a_field_the_write_path_would_write(
    sessions: sessionmaker[Session],
) -> None:
    """``True`` and ``1`` are equal as Python values but have different
    canonical text; the preview decides with the comparison a write uses."""
    with sessions() as db:
        user_id = _user(db)
        agent_id = _create(db, user_id, skills=["a"])
        _save(db, user_id, agent_id, instructions="v2")
        table = AgentVersion.__table__
        content = _versions(db, agent_id)[0]["content"]
        db.execute(
            table.update()
            .where(table.c.agent_id == agent_id, table.c.version_no == 1)
            .values(content={**content, "skills": [1]})
        )
        _raw_set(db, agent_id, skills=[True])

        plan = await _preview(db, user_id, agent_id, 1)

    assert not same_value("skills", [1], [True])
    assert "skills" in plan.changed_fields


# -- model slots on /v1 -----------------------------------------------------


def _link(db: Session, user_id: int, model_id: int) -> None:
    """Make ``model_id`` one ``user_id`` owns, and so can use."""
    db.add(UserModel(user_id=user_id, model_id=model_id, is_owner=True))
    db.commit()


async def _v1_rollback(
    db: Session, user_id: int, agent_id: int, version_no: int
) -> AgentRollbackResult:
    """A rollback as ``POST /v1/agents/{id}/rollback`` runs it."""
    return await agent_rollback.rollback_agent(
        _runner(db),
        user_id=user_id,
        is_admin=False,
        agent_id=agent_id,
        version_no=version_no,
        actor=ConfigActor.api_key(user_id, "pk_test"),
        check_slot_models=True,
    )


def _state(sessions: sessionmaker[Session], agent_id: int) -> tuple[Any, ...]:
    with sessions() as db:
        return (
            _row(db, agent_id),
            _versions(db, agent_id),
            _operations(db, agent_id),
        )


@pytest.mark.parametrize("who", ["holder", "owner"])
@pytest.mark.parametrize("surface", ["web", "v1"])
async def test_v1_checks_the_restored_model_as_patch_does(
    sessions: sessionmaker[Session], surface: str, who: str
) -> None:
    """Version 1's model is one the key holder (``holder``) or, on a team
    agent saved by another member, the agent's owner (``owner``) cannot use.
    ``/v1`` refuses it as ``PATCH /v1/agents/{id}`` does, writing nothing;
    the web rollback, like the web save, restores it."""
    with sessions() as db:
        owner = _user(db)
        holder = owner if who == "holder" else _user(db, "member")
        restored = _model(db, "restored")
        current = _model(db, "current")
        if who == "owner":
            # The holder's own model, which the owner cannot see.
            _link(db, holder, restored)
            agent_team_scope.set_agent_team_hooks(
                scope=lambda _db, _uid: AgentTeamScope(team_id=TEAM, is_team_admin=True)
            )
        agent_id = _create(db, owner, models={"general": restored})
        if who == "owner":
            _raw_set(db, agent_id, team_id=TEAM)
        _save(db, owner, agent_id, models={"general": current})
    before = _state(sessions, agent_id)

    with sessions() as db:
        if surface == "web":
            result = await _rollback(db, holder, agent_id, 1)
        else:
            with pytest.raises(ModelSlotsUnusableError) as refused:
                await _v1_rollback(db, holder, agent_id, 1)

    if surface == "web":
        assert result.status == "applied"
        assert _state(sessions, agent_id)[0]["models"] == {"general": restored}
        return
    rejection: dict[str, Any] = {"slot": "general", "id": restored}
    if who == "holder":
        rejection["reason"] = "unavailable"
    else:
        rejection.update(reason="owner_cannot_use", owner_user_id=owner)
    assert refused.value.rejections == [rejection]
    assert _state(sessions, agent_id) == before


@pytest.mark.parametrize("slot_state", ["deleted", "disabled", "cleared"])
async def test_v1_does_not_check_a_slot_it_keeps_or_clears(
    sessions: sessionmaker[Session], slot_state: str
) -> None:
    """The only model slot that differs keeps its current model (version 1's
    is gone or disabled) or is cleared: no slot is set to another model, so
    the current model, which nobody can use, is not checked."""
    with sessions() as db:
        user_id = _user(db)
        current = _model(db, "current")
        if slot_state == "cleared":
            agent_id = _create(db, user_id)
        else:
            old = _model(db, "old")
            agent_id = _create(db, user_id, models={"general": old})
        _save(db, user_id, agent_id, instructions="v2", models={"general": current})
        if slot_state == "deleted":
            db.execute(DBModel.__table__.delete().where(DBModel.__table__.c.id == old))
            db.commit()
        elif slot_state == "disabled":
            db.execute(
                DBModel.__table__.update()
                .where(DBModel.__table__.c.id == old)
                .values(is_active=False)
            )
            db.commit()

        result = await _v1_rollback(db, user_id, agent_id, 1)

    assert result.status == "applied"
    expected = {} if slot_state == "cleared" else {"general": current}
    assert canonical_value("models", _state(sessions, agent_id)[0]["models"]) == (
        expected
    )


# -- failures ---------------------------------------------------------------


async def test_failed_operation_row_fails_the_rollback(
    sessions: sessionmaker[Session],
) -> None:
    with sessions() as db:
        user_id = _user(db)
        agent_id = _create(db, user_id)
        _save(db, user_id, agent_id, instructions="v2")
        before = (
            _row(db, agent_id),
            _versions(db, agent_id),
            _operations(db, agent_id),
        )
        db.rollback()
        engine = db.get_bind()

        def refuse(_conn, _cursor, statement, *_args):  # type: ignore[no-untyped-def]
            if statement.lstrip().upper().startswith("INSERT INTO CONFIG_OPERATIONS"):
                raise RuntimeError("operation row refused")

        event.listen(engine, "before_cursor_execute", refuse)
        try:
            with pytest.raises(RuntimeError, match="operation row refused"):
                await _rollback(db, user_id, agent_id, 1)
        finally:
            event.remove(engine, "before_cursor_execute", refuse)

    with sessions() as db:
        after = (_row(db, agent_id), _versions(db, agent_id), _operations(db, agent_id))
    assert after == before


async def test_failed_commit_is_rolled_back_before_it_propagates(
    sqlite_sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    with sqlite_sessions() as db:
        user_id = _user(db)
        agent_id = _create(db, user_id)
        _save(db, user_id, agent_id, instructions="v2")
        rolled_back: list[bool] = []
        real_rollback = db.rollback

        def broken_commit() -> None:
            raise RuntimeError("commit failed")

        def recording_rollback() -> None:
            rolled_back.append(True)
            real_rollback()

        monkeypatch.setattr(db, "commit", broken_commit)
        monkeypatch.setattr(db, "rollback", recording_rollback)
        with pytest.raises(RuntimeError, match="commit failed"):
            await _rollback(db, user_id, agent_id, 1)
        assert rolled_back

    with sqlite_sessions() as db:
        assert [v["kind"] for v in _versions(db, agent_id)] == ["create", "save"]


def test_workforce_fingerprint_fields_are_the_six_the_builder_lists() -> None:
    """The builder's ``WORKFORCE_FINGERPRINT_FIELDS``
    (frontend/src/components/build/agent-rollback-dialog.tsx) must change
    together with this set."""
    from xagent.web.services.workforce_snapshot import _fingerprint_agent_payload

    fields = set(_fingerprint_agent_payload(Agent()))

    assert fields == {
        "instructions",
        "execution_mode",
        "models",
        "knowledge_bases",
        "skills",
        "tool_categories",
    }
    assert fields <= set(VERSIONED_FIELDS)
