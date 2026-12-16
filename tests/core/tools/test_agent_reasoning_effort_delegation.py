"""A delegated sub-agent runs with the delegated agent's own
``reasoning_effort``."""

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from xagent.core.tools.adapters.vibe.agent_tool import (
    AgentTool,
    get_published_agents_tools,
)
from xagent.web.models.agent import Agent, AgentStatus
from xagent.web.models.database import Base
from xagent.web.models.model import Model
from xagent.web.models.user import User

pytestmark = pytest.mark.usefixtures("no_resolvable_default_llm")


@pytest.fixture
def delegated_agents(tmp_path: Path) -> Any:
    engine = create_engine(f"sqlite:///{tmp_path / 'delegation.db'}")
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    with session_factory() as db:
        user = User(username="delegation-owner", password_hash="x", is_admin=False)
        db.add(user)
        model = Model(
            model_id="chat-model-id", category="llm", model_provider="openai",
            model_name="gpt-4", api_key="k", base_url="https://x/v1",
            temperature=0.7, abilities=["chat"],
        )  # fmt: skip
        db.add(model)
        db.commit()
        ids = {}
        for name, effort in (
            ("Reasoning agent", "low"),
            ("Unset agent", None),
            ("Corrupt agent", "bogus"),
        ):
            agent = Agent(
                user_id=user.id,
                name=name,
                status=AgentStatus.PUBLISHED,
                models={"general": model.id},
                tool_choice="auto",
                reasoning_effort=effort,
            )
            db.add(agent)
            db.commit()
            ids[name] = int(agent.id)
        user_id = int(user.id)
    try:
        yield session_factory, user_id, ids
    finally:
        engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "expected"),
    [("Reasoning agent", "low"), ("Unset agent", None), ("Corrupt agent", None)],
)
async def test_delegated_child_gets_the_delegated_agents_effort(
    delegated_agents: Any, name: str, expected: str | None
) -> None:
    session_factory, user_id, ids = delegated_agents
    tools = get_published_agents_tools(
        session_factory=session_factory, user_id=user_id, task_id="parent-task"
    )
    tool = next(
        t for t in tools if isinstance(t, AgentTool) and t._agent_id == ids[name]
    )

    with (
        patch("xagent.web.services.llm_utils.UserAwareModelStorage") as storage,
        patch("xagent.core.agent.service.AgentService") as service_class,
    ):
        storage.return_value = Mock()
        service_class.return_value.execute_task = AsyncMock(
            return_value={"output": "done", "file_outputs": []}
        )
        await tool.run_json_async({"task": "do it"})

    assert service_class.call_args.kwargs["agent_reasoning_effort"] == expected
