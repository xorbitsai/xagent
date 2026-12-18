"""The agent builder keeps edits to its open agent out of the database.

An ``update_agent`` call for the agent the builder page has open is answered
with status ``proposed`` and writes nothing; the page puts the values in its
form and the user saves them with Update. Every other agent is written as
before.
"""

from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from xagent.core.tools.adapters.vibe.agent_tool import (
    BuilderPageAgent,
    CreateAgentTool,
    CreateAgentToolResult,
    UpdateAgentTool,
    UpdateAgentToolResult,
)
from xagent.web.models.agent import Agent, AgentStatus
from xagent.web.models.agent_version import AgentVersion
from xagent.web.models.database import Base
from xagent.web.models.user import User

SKILL_FILE = (
    Path(__file__).parents[3] / "src/xagent/skills/builtin/agent-builder/SKILL.md"
)


@pytest.fixture
def session_local(tmp_path: Path) -> Any:
    engine = create_engine(f"sqlite:///{tmp_path / 'agents.db'}")
    Base.metadata.create_all(bind=engine)
    yield sessionmaker(autocommit=False, autoflush=False, bind=engine)
    engine.dispose()


def _seed(session_local: Any, names: tuple[str, ...] = ("open", "other")) -> tuple:
    """One user with an agent per name; returns (user_id, [agent ids])."""
    with session_local() as db:
        user = User(username="builder_user", password_hash="x", is_admin=False)
        db.add(user)
        db.commit()
        ids = []
        for name in names:
            agent = Agent(
                user_id=user.id,
                name=name,
                instructions="old",
                execution_mode="balanced",
                status=AgentStatus.DRAFT,
                tool_categories=["file", "mcp:crm"],
            )
            db.add(agent)
            db.commit()
            ids.append(agent.id)
        return user.id, ids


def _row(session_local: Any, agent_id: int) -> tuple:
    with session_local() as db:
        agent = db.get(Agent, agent_id)
        return (
            agent.name,
            agent.instructions,
            agent.execution_mode,
            agent.tool_categories,
        )


def _versions(session_local: Any, agent_id: int) -> list[tuple]:
    with session_local() as db:
        rows = (
            db.query(AgentVersion)
            .filter(AgentVersion.agent_id == agent_id)
            .order_by(AgentVersion.version_no)
            .all()
        )
        return [(r.version_no, r.kind, r.actor_source) for r in rows]


def _update(session_local: Any, user_id: int, page: Any) -> UpdateAgentTool:
    return UpdateAgentTool(
        session_factory=session_local, user_id=user_id, page_agent=page
    )


def _page(agent_id: Any) -> BuilderPageAgent:
    page = BuilderPageAgent()
    page.follow(agent_id)
    return page


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("args", "reported_categories"),
    [
        ({"instructions": "x"}, ["file"]),
        ({"execution_mode": "think"}, ["file"]),
        ({"tool_categories": ["basic_tools"]}, ["basic_tools"]),
    ],
)
async def test_update_of_the_open_agent_is_proposed_not_written(
    session_local: Any, args: dict, reported_categories: list[str], monkeypatch
) -> None:
    user_id, (open_id, _) = _seed(session_local)
    before_row = _row(session_local, open_id)
    before_versions = _versions(session_local, open_id)
    locked: list[dict] = []
    original_refresh = Session.refresh

    def recording_refresh(self, instance, *a, **kw):
        locked.append(kw)
        return original_refresh(self, instance, *a, **kw)

    monkeypatch.setattr(Session, "refresh", recording_refresh)

    result = await _update(session_local, user_id, _page(open_id)).run_json_async(
        {"agent_id": open_id, **args}
    )

    assert result["status"] == "proposed"
    assert "NOT saved" in result["message"]
    assert result["tool_categories"] == reported_categories
    assert _row(session_local, open_id) == before_row
    assert _versions(session_local, open_id) == before_versions
    assert not any(kw.get("with_for_update") for kw in locked)


@pytest.mark.asyncio
@pytest.mark.parametrize("page_kind", ["no page", "page without agent", "other open"])
async def test_update_of_another_agent_is_written_and_the_open_agent_stays(
    session_local: Any, page_kind: str
) -> None:
    user_id, (open_id, other_id) = _seed(session_local)
    page: Any = None
    if page_kind == "page without agent":
        page = _page(None)
    if page_kind == "other open":
        page = _page(open_id)

    result = await _update(session_local, user_id, page).run_json_async(
        {"agent_id": other_id, "instructions": "new"}
    )

    assert result["status"] == "success"
    assert result["proposed"] is None
    assert _row(session_local, other_id)[1] == "new"
    assert _versions(session_local, other_id)[-1][2] == "builder_tool"
    if page is not None:
        assert page.agent_id == (open_id if page_kind == "other open" else None)


@pytest.mark.asyncio
async def test_a_no_op_update_of_another_agent_never_changes_the_open_agent(
    session_local: Any,
) -> None:
    user_id, (open_id, other_id) = _seed(session_local)
    page = _page(open_id)

    result = await _update(session_local, user_id, page).run_json_async(
        {"agent_id": other_id}
    )

    assert result["status"] == "success"
    assert result["proposed"] is None
    assert page.agent_id == open_id


def _create(session_local: Any, user_id: int, page: Any) -> CreateAgentTool:
    return CreateAgentTool(
        session_factory=session_local, user_id=user_id, page_agent=page
    )


async def _create_agent(tool: CreateAgentTool, name: str) -> dict:
    mock_llm = Mock()
    mock_llm.model_id = "gpt-4"
    with patch("xagent.web.services.llm_utils.UserAwareModelStorage") as storage_class:
        storage_class.return_value.get_configured_defaults.return_value = (
            mock_llm,
            None,
            None,
            None,
        )
        return await tool.run_json_async(
            {"name": name, "description": "d", "instructions": "i"}
        )


@pytest.mark.asyncio
async def test_create_then_update_in_one_turn_proposes_the_second(
    session_local: Any,
) -> None:
    user_id, _ = _seed(session_local)
    page = _page(None)  # create mode: the page has no agent open

    created = await _create_agent(_create(session_local, user_id, page), "fresh")
    assert created["status"] == "success"
    assert page.agent_id == created["agent_id"]
    new_id = created["agent_id"]
    versions_after_create = _versions(session_local, new_id)
    row_after_create = _row(session_local, new_id)

    edited = await _update(session_local, user_id, page).run_json_async(
        {"agent_id": new_id, "instructions": "changed"}
    )

    assert edited["status"] == "proposed"
    assert _row(session_local, new_id) == row_after_create
    assert _versions(session_local, new_id) == versions_after_create


@pytest.mark.asyncio
async def test_creating_another_agent_does_not_change_the_open_agent(
    session_local: Any,
) -> None:
    user_id, (open_id, _) = _seed(session_local)
    page = _page(open_id)

    created = await _create_agent(_create(session_local, user_id, page), "side")

    assert created["status"] == "success"
    assert page.agent_id == open_id


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (5, 5),
        (0, None),
        (-1, None),
        (True, None),
        ("7", None),
        (None, None),
        (2.0, None),
    ],
)
def test_builder_page_agent_follow_accepts_positive_ints_only(
    value: Any, expected: Any
) -> None:
    page = BuilderPageAgent()
    page.follow(99)
    page.follow(value)
    assert page.agent_id == expected


def test_follow_created_only_fills_an_empty_page() -> None:
    page = BuilderPageAgent()
    page.follow_created(3)
    assert page.agent_id == 3
    page.follow_created(4)
    assert page.agent_id == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("missing", "not found"),
        ("someone else's", "not found"),
        ("archived", "Archived agents cannot be updated"),
        ("connector", "connector"),
        ("duplicate name", "already exists"),
        ("unknown knowledge base", "Knowledge base(s) not found"),
    ],
)
async def test_update_errors_ignore_the_page_agent(
    session_local: Any, case: str, message: str
) -> None:
    user_id, (open_id, _) = _seed(session_local)
    args: dict[str, Any] = {"instructions": "x"}
    target = open_id
    if case == "missing":
        target = 9999
    if case == "someone else's":
        with session_local() as db:
            stranger = User(username="stranger", password_hash="x", is_admin=False)
            db.add(stranger)
            db.commit()
            foreign = Agent(
                user_id=stranger.id, name="theirs", status=AgentStatus.DRAFT
            )
            db.add(foreign)
            db.commit()
            target = foreign.id
    if case == "archived":
        with session_local() as db:
            db.get(Agent, open_id).status = AgentStatus.ARCHIVED
            db.commit()
    if case == "connector":
        args = {"tool_categories": ["mcp"]}
    if case == "duplicate name":
        args = {"name": "other"}
    if case == "unknown knowledge base":
        args = {"knowledge_bases": ["no_such_collection"]}
    before = _row(session_local, open_id)

    result = await _update(session_local, user_id, _page(target)).run_json_async(
        {"agent_id": target, **args}
    )

    assert result["status"] == "error"
    assert result["proposed"] is None
    assert message in result["message"]
    assert _row(session_local, open_id) == before


@pytest.mark.asyncio
async def test_proposed_carries_the_normalised_values_a_save_would_store(
    session_local: Any, monkeypatch
) -> None:
    async def nothing_missing(*_args: Any, **_kwargs: Any) -> list[str]:
        return []

    monkeypatch.setattr(
        "xagent.core.tools.adapters.vibe.agent_tool._missing_knowledge_bases_for_user",
        nothing_missing,
    )
    user_id, (open_id, _) = _seed(session_local)

    result = await _update(session_local, user_id, _page(open_id)).run_json_async(
        {
            "agent_id": open_id,
            "name": "  Renamed  ",
            "skills": ["['s1', 's2']"],
            "knowledge_bases": "['kb1', 'kb2']",
            "execution_mode": "think",
            "tool_categories": [" file", "file"],
        }
    )

    assert result["status"] == "proposed"
    assert result["proposed"] == {
        "name": "Renamed",
        "skills": ["s1", "s2"],
        "knowledge_bases": ["kb1", "kb2"],
        "execution_mode": "think",
        "tool_categories": ["file"],
    }


def test_model_facing_texts_describe_the_proposed_status() -> None:
    assert "saved only when the user clicks Update" in SKILL_FILE.read_text()
    assert "do not attach the agent link" in SKILL_FILE.read_text()
    tool = UpdateAgentTool(session_factory=Mock(), user_id=1)
    assert "'proposed'" in tool.description
    assert "On success or" not in tool.description
    assert "on 'proposed'" in tool.description


def test_only_the_update_result_describes_proposed_tool_categories() -> None:
    create = CreateAgentToolResult.model_fields["tool_categories"].description
    update = UpdateAgentToolResult.model_fields["tool_categories"].description
    assert "proposed" not in (create or "")
    assert "proposed" in (update or "")
