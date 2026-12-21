"""Tests for the model-invocable ``load_skill`` tool and skill index."""

from typing import Any

import pytest

from xagent.core.agent.context import ExecutionContext
from xagent.core.agent.context.enrichment import (
    SELECTED_SKILL_METADATA_KEY,
    SKILL_CONTEXT_METADATA_KEY,
)
from xagent.core.agent.context.skill_tool import (
    DURABLE_LOADED_SKILLS_METADATA_KEY,
    LOADED_SKILLS_METADATA_KEY,
    SKILL_INDEX_METADATA_KEY,
    LoadSkillTool,
    build_load_skill_tool,
)

WRITER_SKILL = {
    "name": "writer",
    "description": "Writes concise copy",
    "when_to_use": "Writing tasks",
    "content": "Use short sentences.",
}
CODER_SKILL = {
    "name": "coder",
    "description": "Writes code",
    "when_to_use": "Coding tasks",
    "content": "Prefer small functions.",
}


class FakeSkillManager:
    def __init__(self, skills: list[dict[str, Any]]) -> None:
        self.skills = {skill["name"]: skill for skill in skills}

    async def list_skills(self) -> list[dict[str, Any]]:
        return [
            {
                "name": skill["name"],
                "description": skill.get("description", ""),
                "when_to_use": skill.get("when_to_use", ""),
            }
            for skill in self.skills.values()
        ]

    async def get_skill(self, name: str) -> dict[str, Any] | None:
        return self.skills.get(name)


@pytest.mark.asyncio
async def test_build_load_skill_tool_stamps_index_on_context() -> None:
    context = ExecutionContext()
    manager = FakeSkillManager([WRITER_SKILL, CODER_SKILL])

    tool = await build_load_skill_tool(skill_manager=manager, context=context)

    assert isinstance(tool, LoadSkillTool)
    index = context.metadata[SKILL_INDEX_METADATA_KEY]
    assert [entry["name"] for entry in index] == ["writer", "coder"]
    assert index[0]["description"] == "Writes concise copy"


@pytest.mark.asyncio
async def test_build_load_skill_tool_filters_allowed_skills() -> None:
    context = ExecutionContext()
    manager = FakeSkillManager([WRITER_SKILL, CODER_SKILL])

    tool = await build_load_skill_tool(
        skill_manager=manager, context=context, allowed_skills=["coder"]
    )

    assert tool is not None
    index = context.metadata[SKILL_INDEX_METADATA_KEY]
    assert [entry["name"] for entry in index] == ["coder"]


@pytest.mark.asyncio
async def test_build_load_skill_tool_returns_none_without_skills() -> None:
    context = ExecutionContext()
    assert await build_load_skill_tool(skill_manager=None, context=context) is None
    assert (
        await build_load_skill_tool(skill_manager=FakeSkillManager([]), context=context)
        is None
    )
    assert (
        await build_load_skill_tool(
            skill_manager=FakeSkillManager([WRITER_SKILL]),
            context=context,
            allowed_skills=[],
        )
        is None
    )
    assert SKILL_INDEX_METADATA_KEY not in context.metadata


@pytest.mark.asyncio
async def test_load_skill_puts_guidance_into_context_metadata() -> None:
    context = ExecutionContext()
    manager = FakeSkillManager([WRITER_SKILL])
    tool = await build_load_skill_tool(skill_manager=manager, context=context)
    assert tool is not None

    result = await tool.execute(skill_name="writer")

    assert result["success"] is True
    assert "Use short sentences." in context.metadata[SKILL_CONTEXT_METADATA_KEY]
    assert context.metadata[SELECTED_SKILL_METADATA_KEY]["name"] == "writer"
    assert context.metadata[LOADED_SKILLS_METADATA_KEY] == ["writer"]


@pytest.mark.asyncio
async def test_load_skill_appends_second_skill_and_skips_reload() -> None:
    context = ExecutionContext()
    manager = FakeSkillManager([WRITER_SKILL, CODER_SKILL])
    tool = await build_load_skill_tool(skill_manager=manager, context=context)
    assert tool is not None

    await tool.execute(skill_name="writer")
    again = await tool.execute(skill_name="writer")
    second = await tool.execute(skill_name="coder")

    assert again["success"] is True
    assert again["already_loaded"] is True
    assert "already loaded" in again["message"]
    assert second["success"] is True
    skill_context = context.metadata[SKILL_CONTEXT_METADATA_KEY]
    assert "Use short sentences." in skill_context
    assert "Prefer small functions." in skill_context
    assert context.metadata[LOADED_SKILLS_METADATA_KEY] == ["writer", "coder"]
    assert context.metadata[DURABLE_LOADED_SKILLS_METADATA_KEY] == [
        "writer",
        "coder",
    ]

    reloaded = await tool.execute(skill_name="writer")

    assert reloaded["already_loaded"] is True
    assert context.metadata[DURABLE_LOADED_SKILLS_METADATA_KEY] == ["coder", "writer"]


@pytest.mark.asyncio
async def test_load_skill_records_a_recovered_name_as_durable() -> None:
    context = ExecutionContext()
    context.metadata[LOADED_SKILLS_METADATA_KEY] = ["writer"]
    manager = FakeSkillManager([WRITER_SKILL])
    tool = LoadSkillTool(skill_manager=manager, context=context)

    result = await tool.execute(skill_name="writer")

    assert result["already_loaded"] is True
    assert context.metadata[DURABLE_LOADED_SKILLS_METADATA_KEY] == ["writer"]


@pytest.mark.asyncio
async def test_build_load_skill_tool_skips_loaded_skills_in_index() -> None:
    context = ExecutionContext()
    context.metadata[LOADED_SKILLS_METADATA_KEY] = ["writer"]
    manager = FakeSkillManager([WRITER_SKILL, CODER_SKILL])

    tool = await build_load_skill_tool(skill_manager=manager, context=context)

    assert tool is not None
    index = context.metadata[SKILL_INDEX_METADATA_KEY]
    assert [entry["name"] for entry in index] == ["coder"]


@pytest.mark.asyncio
async def test_load_skill_returns_already_in_context_for_inherited_skill() -> None:
    inherited_context = "## Available Skill: writer\n\nInherited writer guidance."
    context = ExecutionContext()
    context.metadata[SKILL_CONTEXT_METADATA_KEY] = inherited_context
    context.metadata[LOADED_SKILLS_METADATA_KEY] = ["writer"]
    manager = FakeSkillManager([WRITER_SKILL, CODER_SKILL])
    tool = await build_load_skill_tool(skill_manager=manager, context=context)
    assert tool is not None

    assert context.metadata[LOADED_SKILLS_METADATA_KEY] == ["writer"]
    assert [entry["name"] for entry in context.metadata[SKILL_INDEX_METADATA_KEY]] == [
        "coder"
    ]

    result = await tool.execute(skill_name="writer")

    assert result["success"] is True
    assert result["already_loaded"] is True
    assert "already loaded" in result["message"]
    assert context.metadata[SKILL_CONTEXT_METADATA_KEY] == inherited_context
    assert context.metadata[LOADED_SKILLS_METADATA_KEY] == ["writer"]


@pytest.mark.asyncio
async def test_load_skill_returns_already_in_context_without_primed_metadata() -> None:
    inherited_context = "## Available Skill: writer\n\nInherited guidance."
    context = ExecutionContext()
    context.metadata[SKILL_CONTEXT_METADATA_KEY] = inherited_context
    context.metadata[LOADED_SKILLS_METADATA_KEY] = ["writer"]
    manager = FakeSkillManager([WRITER_SKILL])
    tool = LoadSkillTool(skill_manager=manager, context=context)

    result = await tool.execute(skill_name="writer")

    assert result["success"] is True
    assert result["already_loaded"] is True
    assert "already loaded" in result["message"]
    assert context.metadata[SKILL_CONTEXT_METADATA_KEY] == inherited_context
    assert context.metadata[LOADED_SKILLS_METADATA_KEY] == ["writer"]


@pytest.mark.asyncio
async def test_skill_body_heading_does_not_mark_another_skill_loaded() -> None:
    context = ExecutionContext()
    manager = FakeSkillManager(
        [
            {
                **WRITER_SKILL,
                "content": "Example:\n\n## Available Skill: coder\n\nNot really loaded.",
            },
            CODER_SKILL,
        ]
    )
    tool = await build_load_skill_tool(skill_manager=manager, context=context)
    assert tool is not None

    await tool.execute(skill_name="writer")

    assert context.metadata[LOADED_SKILLS_METADATA_KEY] == ["writer"]
    assert "coder" in [
        entry["name"] for entry in context.metadata[SKILL_INDEX_METADATA_KEY]
    ]
    result = await tool.execute(skill_name="coder")
    assert result["success"] is True
    assert "already_loaded" not in result
    assert "Prefer small functions." in context.metadata[SKILL_CONTEXT_METADATA_KEY]
    assert context.metadata[LOADED_SKILLS_METADATA_KEY] == ["writer", "coder"]


@pytest.mark.asyncio
async def test_load_skill_rejects_unknown_and_disallowed_skills() -> None:
    context = ExecutionContext()
    manager = FakeSkillManager([WRITER_SKILL, CODER_SKILL])
    tool = await build_load_skill_tool(skill_manager=manager, context=context)
    assert tool is not None

    missing = await tool.execute(skill_name="unknown")
    empty = await tool.execute(skill_name="  ")

    assert missing["success"] is False
    assert "writer" in missing["error"]
    assert empty["success"] is False

    restricted_context = ExecutionContext()
    restricted = await build_load_skill_tool(
        skill_manager=manager,
        context=restricted_context,
        allowed_skills=["writer"],
    )
    assert restricted is not None
    disallowed = await restricted.execute(skill_name="coder")

    assert disallowed["success"] is False
    assert "not available" in disallowed["error"]
    assert SKILL_CONTEXT_METADATA_KEY not in context.metadata
    assert SKILL_CONTEXT_METADATA_KEY not in restricted_context.metadata


def test_skill_index_renders_into_system_context() -> None:
    context = ExecutionContext(system_prompt="Base prompt.")
    context.metadata[SKILL_INDEX_METADATA_KEY] = [
        {
            "name": "writer",
            "description": "Writes concise copy",
            "when_to_use": "Writing tasks",
        },
        {"name": "coder", "description": "Writes code", "when_to_use": ""},
    ]
    context.add_user_message("hello")

    system_content = context.get_messages_for_llm()[0]["content"]

    assert "Available skills:" in system_content
    assert "load_skill" in system_content
    assert "- writer: Writes concise copy When to use: Writing tasks" in system_content
    assert "- coder: Writes code" in system_content


def test_skill_index_hides_already_loaded_skills() -> None:
    context = ExecutionContext(system_prompt="Base prompt.")
    context.metadata[SKILL_INDEX_METADATA_KEY] = [
        {"name": "writer", "description": "Writes concise copy", "when_to_use": ""},
        {"name": "coder", "description": "Writes code", "when_to_use": ""},
    ]
    context.metadata[LOADED_SKILLS_METADATA_KEY] = ["writer", "coder"]
    context.add_user_message("hello")

    system_content = context.get_messages_for_llm()[0]["content"]

    assert "Available skills:" not in system_content


@pytest.mark.asyncio
async def test_build_load_skill_tool_bounds_index_entries() -> None:
    context = ExecutionContext()
    long_description = "A very detailed description. " * 30
    manager = FakeSkillManager(
        [
            {
                "name": "verbose",
                "description": long_description,
                "when_to_use": "Line one.\n\nLine two with   spaces.",
                "content": "...",
            }
        ]
    )

    tool = await build_load_skill_tool(skill_manager=manager, context=context)

    assert tool is not None
    entry = context.metadata[SKILL_INDEX_METADATA_KEY][0]
    assert 200 < len(entry["description"]) <= 600
    assert entry["description"].endswith("…")
    assert "\n" not in entry["when_to_use"]
    assert entry["when_to_use"] == "Line one. Line two with spaces."


@pytest.mark.asyncio
async def test_build_load_skill_tool_keeps_a_600_char_description_whole() -> None:
    context = ExecutionContext()
    description = "x" * 600
    manager = FakeSkillManager([{"name": "exact", "description": description}])

    tool = await build_load_skill_tool(skill_manager=manager, context=context)

    assert tool is not None
    entry = context.metadata[SKILL_INDEX_METADATA_KEY][0]
    assert entry["description"] == description


@pytest.mark.asyncio
async def test_build_load_skill_tool_keeps_release_trigger_words_visible() -> None:
    context = ExecutionContext()
    prefix = "Release process for the xorbitsai org. " * 7
    description = prefix + "Use when asked to cut a release in xorbitsai."
    manager = FakeSkillManager(
        [{"name": "xinference-release", "description": description}]
    )

    tool = await build_load_skill_tool(skill_manager=manager, context=context)

    assert tool is not None
    entry = context.metadata[SKILL_INDEX_METADATA_KEY][0]
    assert "Use when asked to cut a release" in entry["description"]


def test_skill_index_renders_name_only_for_empty_meta() -> None:
    context = ExecutionContext(system_prompt="Base prompt.")
    context.metadata[SKILL_INDEX_METADATA_KEY] = [
        {"name": "bare-skill", "description": "", "when_to_use": ""},
    ]
    context.add_user_message("hello")

    system_content = context.get_messages_for_llm()[0]["content"]

    assert "- bare-skill\n" in system_content or system_content.rstrip().endswith(
        "- bare-skill"
    )
    assert "- bare-skill:" not in system_content


@pytest.mark.asyncio
async def test_build_load_skill_tool_handles_none_skill_list() -> None:
    class NoneListManager:
        async def list_skills(self) -> None:
            return None

    context = ExecutionContext()
    tool = await build_load_skill_tool(
        skill_manager=NoneListManager(),
        context=context,
        allowed_skills=["writer"],
    )

    assert tool is None
    assert SKILL_INDEX_METADATA_KEY not in context.metadata


@pytest.mark.asyncio
async def test_load_skill_rejects_non_dict_skill_payload() -> None:
    class MalformedManager(FakeSkillManager):
        async def get_skill(self, name: str):  # type: ignore[override]
            return "not-a-dict"

    context = ExecutionContext()
    tool = await build_load_skill_tool(
        skill_manager=MalformedManager([WRITER_SKILL]), context=context
    )
    assert tool is not None

    result = await tool.execute(skill_name="writer")

    assert result["success"] is False
    assert SKILL_CONTEXT_METADATA_KEY not in context.metadata


@pytest.mark.asyncio
async def test_skill_index_budget_degrades_to_names_on_a_small_window() -> None:
    from xagent.core.agent.context.execution import count_request_tokens
    from xagent.core.agent.context.skill_tool import skill_index_token_budget

    class _LLM:
        context_window = 4_096

    assert skill_index_token_budget(_LLM()) == 614

    skills = [
        {
            "name": f"skill-{index:02d}",
            "description": "处理复杂任务时使用的详细技能说明。" * 5,
            "when_to_use": "需要处理该领域任务时使用。" * 4,
            "content": "body",
        }
        for index in range(40)
    ]
    context = ExecutionContext()
    tool = await build_load_skill_tool(
        skill_manager=FakeSkillManager(skills),
        context=context,
        max_index_tokens=skill_index_token_budget(_LLM()),
    )
    assert tool is not None

    index = context.metadata[SKILL_INDEX_METADATA_KEY]
    assert [entry["name"] for entry in index] == [skill["name"] for skill in skills]
    # Detail is admitted in order, then the remainder degrades to names only.
    assert index[0]["description"]
    assert index[-1]["description"] == "" and index[-1]["when_to_use"] == ""

    rendered = context.get_messages_for_llm()
    system_text = "\n".join(
        str(message["content"]) for message in rendered if message["role"] == "system"
    )
    assert count_request_tokens(system_text) <= 4_096
    for skill in skills:
        assert skill["name"] in system_text


@pytest.mark.asyncio
async def test_skill_index_bounds_the_name_only_tail() -> None:
    from xagent.core.agent.context.skill_tool import (
        SKILL_INDEX_HEADER,
        SKILL_INDEX_OVERFLOW_KEY,
        skill_index_entry_line,
    )

    max_chars = 600
    names = [f"skill-with-a-long-name-{index:03d}" for index in range(40)]
    skills = [{"name": name, "description": "", "when_to_use": ""} for name in names]
    context = ExecutionContext()

    tool = await build_load_skill_tool(
        skill_manager=FakeSkillManager(skills),
        context=context,
        max_index_chars=max_chars,
    )
    assert tool is not None

    index = context.metadata[SKILL_INDEX_METADATA_KEY]
    rendered = "\n".join(
        [SKILL_INDEX_HEADER, *(skill_index_entry_line(entry) for entry in index)]
    )
    assert len(rendered) <= max_chars
    rendered_names = {
        entry["name"] for entry in index if str(entry.get("name") or "").strip()
    }
    assert len(rendered_names) < len(names)
    assert SKILL_INDEX_OVERFLOW_KEY in index[-1]
    omitted = len(names) - len(rendered_names)
    assert str(omitted) in str(index[-1][SKILL_INDEX_OVERFLOW_KEY])
