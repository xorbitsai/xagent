"""The skill doc tools must honor the agent's skill allowlist."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from xagent.core.agent.service import AgentService
from xagent.core.tools.adapters.vibe.factory import ToolFactory
from xagent.core.tools.adapters.vibe.skill_tools import (
    SkillTools,
    create_skill_tools_from_config,
)
from xagent.core.workspace import TaskWorkspace


@pytest.fixture
def skills_root(tmp_path: Path) -> Path:
    root = tmp_path / "skills"
    for name in ("public_skill", "private_skill"):
        (root / name).mkdir(parents=True)
        (root / name / "SKILL.md").write_text(f"# {name}")
        (root / name / "notes.md").write_text(f"notes of {name}")
    return root


@pytest.fixture
def workspace(tmp_path: Path) -> TaskWorkspace:
    return TaskWorkspace(id="allowlist_task", base_dir=str(tmp_path / "ws"))


def _tools(
    workspace: TaskWorkspace, root: Path, allowed: list[str] | None
) -> SkillTools:
    return SkillTools(
        workspace,
        skills_roots=[str(root)],
        allowed_skills_provider=lambda: allowed,
    )


def test_none_allowlist_is_unrestricted(workspace, skills_root):
    tools = _tools(workspace, skills_root, None)
    assert tools.read_skill_doc("private_skill") == "# private_skill"
    assert tools.list_skill_docs("private_skill")["count"] == 2
    assert tools.fetch_skill_file("private_skill", "notes.md")["size"] > 0


def test_no_provider_is_unrestricted(workspace, skills_root):
    tools = SkillTools(workspace, skills_roots=[str(skills_root)])
    assert tools.read_skill_doc("private_skill") == "# private_skill"


def test_allowlist_filters_read_list_fetch(workspace, skills_root):
    tools = _tools(workspace, skills_root, ["public_skill"])
    assert tools.read_skill_doc("public_skill") == "# public_skill"
    assert tools.list_skill_docs("public_skill")["count"] == 2
    assert tools.fetch_skill_file("public_skill", "notes.md")["size"] > 0

    with pytest.raises(FileNotFoundError):
        tools.read_skill_doc("private_skill")
    with pytest.raises(FileNotFoundError):
        tools.list_skill_docs("private_skill")
    with pytest.raises(FileNotFoundError):
        tools.fetch_skill_file("private_skill", "notes.md")


def test_empty_allowlist_blocks_everything(workspace, skills_root):
    tools = _tools(workspace, skills_root, [])
    with pytest.raises(FileNotFoundError):
        tools.read_skill_doc("public_skill")


@pytest.mark.parametrize(
    "call",
    [
        lambda t, s: t.read_skill_doc(s, "SKILL.md"),
        lambda t, s: t.list_skill_docs(s),
        lambda t, s: t.fetch_skill_file(s, "SKILL.md"),
    ],
    ids=["read", "list", "fetch"],
)
def test_not_allowed_looks_exactly_like_missing(workspace, skills_root, call):
    tools = _tools(workspace, skills_root, ["public_skill"])
    # Control: an unrestricted instance reaches the real missing-skill branch
    # (the name is absent from every configured root).
    unrestricted = _tools(workspace, skills_root, None)
    with pytest.raises(FileNotFoundError) as denied:
        call(tools, "private_skill")
    with pytest.raises(FileNotFoundError) as missing:
        call(unrestricted, "does_not_exist")
    assert str(denied.value).replace("private_skill", "X") == str(
        missing.value
    ).replace("does_not_exist", "X")


def test_not_allowed_skill_is_never_looked_up(workspace, skills_root):
    """No DB-record or filesystem lookup may happen for a denied skill."""
    tools = _tools(workspace, skills_root, ["public_skill"])
    tools._get_skill_record = AsyncMock(return_value=object())  # type: ignore[method-assign]
    with patch.object(SkillTools, "_find_skill_dir") as find_dir:
        with pytest.raises(FileNotFoundError):
            tools.read_skill_doc("private_skill")
    tools._get_skill_record.assert_not_awaited()
    find_dir.assert_not_called()


def test_allowlist_change_between_turns_is_honored(workspace, skills_root):
    allowed: list[str] | None = ["public_skill"]
    tools = SkillTools(
        workspace,
        skills_roots=[str(skills_root)],
        allowed_skills_provider=lambda: allowed,
    )
    with pytest.raises(FileNotFoundError):
        tools.read_skill_doc("private_skill")
    allowed = ["public_skill", "private_skill"]
    assert tools.read_skill_doc("private_skill") == "# private_skill"
    allowed = ["private_skill"]
    with pytest.raises(FileNotFoundError):
        tools.read_skill_doc("public_skill")
    allowed = None
    assert tools.read_skill_doc("public_skill") == "# public_skill"


class _StubConfig:
    def __init__(self, allowed):
        self.allowed = allowed

    def get_allowed_skills(self):
        return self.allowed

    def set_allowed_skills(self, allowed):
        self.allowed = allowed


def test_factory_tools_follow_config_and_service_updates(workspace, skills_root):
    config = _StubConfig(["public_skill"])
    with (
        patch.object(
            ToolFactory, "create_workspace_async", AsyncMock(return_value=workspace)
        ),
        patch(
            "xagent.core.tools.adapters.vibe.skill_tools._get_all_skill_roots",
            return_value=[skills_root],
        ),
    ):
        tools = asyncio.run(create_skill_tools_from_config(config))  # type: ignore[arg-type]
    read = next(t for t in tools if t.name == "read_skill_doc")

    async def read_doc(skill: str) -> str:
        return await read.func(skill)  # type: ignore[attr-defined,no-any-return]

    with pytest.raises(FileNotFoundError):
        asyncio.run(read_doc("private_skill"))

    # Same tool instances, allowlist changed through the service entry point.
    fake_service = SimpleNamespace(
        allowed_skills=None, _execution_adapter=None, tool_config=config
    )
    AgentService.set_allowed_skills(fake_service, ["private_skill"])  # type: ignore[arg-type]
    assert asyncio.run(read_doc("private_skill")) == "# private_skill"
    with pytest.raises(FileNotFoundError):
        asyncio.run(read_doc("public_skill"))


def test_default_service_config_honors_set_allowed_skills(workspace, skills_root):
    """The built-in default tool config must return the stored allowlist."""
    service = AgentService(name="default", id="svc-default", llm=MagicMock())
    assert service.tool_config.get_allowed_skills() is None
    with (
        patch.object(
            ToolFactory, "create_workspace_async", AsyncMock(return_value=workspace)
        ),
        patch(
            "xagent.core.tools.adapters.vibe.skill_tools._get_all_skill_roots",
            return_value=[skills_root],
        ),
    ):
        tools = asyncio.run(create_skill_tools_from_config(service.tool_config))
    read = next(t for t in tools if t.name == "read_skill_doc")
    assert asyncio.run(read.func("private_skill")) == "# private_skill"  # type: ignore[attr-defined]

    service.set_allowed_skills([])
    with pytest.raises(FileNotFoundError):
        asyncio.run(read.func("private_skill"))  # type: ignore[attr-defined]
