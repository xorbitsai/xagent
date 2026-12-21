"""Model-invocable skill loading tool.

Tool-capable agent routing and execution runs get a lightweight skill index in
the system context plus this ``load_skill`` tool, so the model pulls in full
skill guidance on demand instead of a framework-driven LLM selection call.
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field

from .enrichment import (
    SELECTED_SKILL_METADATA_KEY,
    SKILL_CONTEXT_METADATA_KEY,
    build_skill_context,
)

logger = logging.getLogger(__name__)

LOAD_SKILL_TOOL_NAME = "load_skill"
SKILL_INDEX_METADATA_KEY = "available_skills_index"
LOADED_SKILLS_METADATA_KEY = "loaded_skills"
# Durable success history, independent of prompt admission: a body omitted from
# this turn's prompt budget still counts here so compaction cannot drop it.
DURABLE_LOADED_SKILLS_METADATA_KEY = "durable_loaded_skill_names"
# A partial durable view: the recovery read failed, so compaction must not
# publish these names as the authoritative baseline a later turn inherits.
DURABLE_LOADED_SKILLS_INCOMPLETE_METADATA_KEY = "durable_loaded_skill_names_incomplete"
# Cross-turn guidance seeded by the execution adapter; request-scoped clearing
# restores it because no retained tool result carries it.
RECOVERED_SKILL_CONTEXT_METADATA_KEY = "recovered_skill_context"
RECOVERED_LOADED_SKILLS_METADATA_KEY = "recovered_loaded_skill_names"
INDEX_ENTRY_MAX_CHARS = 600
# Aggregate ceiling for the whole index: the per-entry cap does not bound a
# library with many long skills, and the index rides on every request.
INDEX_MAX_CHARS = 12_000
INDEX_WINDOW_TOKEN_SHARE = 0.15
# Last index entry when the name-only tail cannot fit: it names how many skills
# the rendered index left out.
SKILL_INDEX_OVERFLOW_KEY = "overflow"
SKILL_INDEX_HEADER = (
    "Available skills:\n"
    "Load a skill's full instructions with the load_skill tool "
    "when it clearly matches the current task. Do not load "
    "skills unrelated to the task."
)


def skill_index_entry_line(entry: Any) -> str:
    """One rendered index line; the budget accounts exactly what this emits."""
    if not isinstance(entry, dict):
        return ""
    overflow = entry.get(SKILL_INDEX_OVERFLOW_KEY)
    if isinstance(overflow, str) and overflow:
        return overflow
    name = str(entry.get("name") or "").strip()
    if not name:
        return ""
    description = str(entry.get("description") or "").strip()
    when_to_use = str(entry.get("when_to_use") or "").strip()
    line = f"- {name}: {description}" if description else f"- {name}"
    if when_to_use:
        line += f" When to use: {when_to_use}"
    return line


def _estimated_index_tokens(text: str) -> int:
    # Conservative for typical prose/CJK: ASCII at three characters per token
    # and other characters at two tokens each.
    ascii_chars = sum(1 for char in text if char.isascii())
    return -(-ascii_chars // 3) + (len(text) - ascii_chars) * 2


def skill_index_token_budget(llm: Any) -> int | None:
    """A conservative index share of the smallest window the model can serve."""
    windows: list[int] = []
    window = getattr(llm, "context_window", None)
    if isinstance(window, int) and not isinstance(window, bool) and window > 0:
        windows.append(window)
    getter = getattr(llm, "candidate_context_windows", None)
    if callable(getter):
        try:
            candidates = getter()
        except Exception:  # noqa: BLE001 - no readable candidates means no bound
            candidates = ()
        if isinstance(candidates, (tuple, list)):
            windows.extend(
                candidate
                for candidate in candidates
                if isinstance(candidate, int)
                and not isinstance(candidate, bool)
                and candidate > 0
            )
    if not windows:
        return None
    return max(1, int(min(windows) * INDEX_WINDOW_TOKEN_SHARE))


def normalize_loaded_skill_names(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple)):
        return []
    names = (str(item).strip() for item in value)
    return list(dict.fromkeys(name for name in names if name))


def normalize_recent_loaded_skill_names(value: Any) -> list[str]:
    """Normalize names keeping each name's last, most recent occurrence."""
    if not isinstance(value, (list, tuple)):
        return []
    names = [str(item).strip() for item in value]
    return list(reversed(dict.fromkeys(name for name in reversed(names) if name)))


def merge_loaded_skill_names(durable_names: Any, prompt_names: Any) -> list[str]:
    """Merge prompt names into the authoritative durable load order.

    ``durable_names`` is the full recency order (latest last). Names only in
    the prompt predate that record, so they go first and the tail stays recent.
    """
    durable = normalize_recent_loaded_skill_names(durable_names)
    seen = set(durable)
    return [
        name for name in normalize_loaded_skill_names(prompt_names) if name not in seen
    ] + durable


def _record_durable_loaded_skill(metadata: dict[str, Any], skill_name: str) -> None:
    names = normalize_loaded_skill_names(
        metadata.get(DURABLE_LOADED_SKILLS_METADATA_KEY)
    )
    if skill_name in names:
        names.remove(skill_name)
    names.append(skill_name)
    metadata[DURABLE_LOADED_SKILLS_METADATA_KEY] = names


def loaded_skill_names_in_context(context: Any) -> list[str]:
    metadata = getattr(context, "metadata", None)
    if not isinstance(metadata, dict):
        return []
    return normalize_loaded_skill_names(metadata.get(LOADED_SKILLS_METADATA_KEY))


def _index_text(value: Any, limit: int = INDEX_ENTRY_MAX_CHARS) -> str:
    """Collapse a skill meta field to a bounded single line for the index.

    Skill descriptions come from whole SKILL.md sections and may span
    paragraphs; the index goes into every LLM call's system context, so
    keep each entry to one short line.
    """
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


_LOAD_SKILL_DESCRIPTION = """Load a skill's full instructions into the system context.

The available skills are listed in the system context with one-line summaries. Call this when one of them clearly matches the current task; its detailed guidance becomes available from the next step on. Do not load skills that are unrelated to the task."""


class LoadSkillArgs(BaseModel):
    skill_name: str = Field(
        description="Exact name of the skill to load, as listed in the skill index."
    )


class LoadSkillTool:
    """Execution-scoped ``load_skill`` tool bound to a skill manager and context."""

    name = LOAD_SKILL_TOOL_NAME
    description = _LOAD_SKILL_DESCRIPTION
    args_schema = LoadSkillArgs

    def __init__(
        self,
        *,
        skill_manager: Any,
        context: Any,
        allowed_skills: list[str] | None = None,
    ) -> None:
        self.skill_manager = skill_manager
        self.context = context
        self.allowed_skills = allowed_skills

    async def execute(self, skill_name: str) -> dict[str, Any]:
        skill_name = str(skill_name or "").strip()
        if not skill_name:
            return {"success": False, "error": "skill_name must be a non-empty string."}
        if self.allowed_skills is not None and skill_name not in set(
            self.allowed_skills
        ):
            return {
                "success": False,
                "error": f"Skill '{skill_name}' is not available for this agent.",
            }

        loaded = loaded_skill_names_in_context(self.context)
        self.context.metadata[LOADED_SKILLS_METADATA_KEY] = loaded
        if skill_name in loaded:
            _record_durable_loaded_skill(self.context.metadata, skill_name)
            return {
                "success": True,
                "skill_name": skill_name,
                "already_loaded": True,
                "message": (
                    "Skill already loaded; its guidance is in the system context."
                ),
            }

        skill = await self.skill_manager.get_skill(skill_name)
        if not skill or not isinstance(skill, dict):
            available = ", ".join(
                str(entry.get("name"))
                for entry in self.context.metadata.get(SKILL_INDEX_METADATA_KEY) or []
                if isinstance(entry, dict) and entry.get("name")
            )
            return {
                "success": False,
                "error": (
                    f"Skill '{skill_name}' not found. Available skills: "
                    f"{available or '(none)'}."
                ),
            }

        skill_context = build_skill_context(skill)
        existing = str(self.context.metadata.get(SKILL_CONTEXT_METADATA_KEY) or "")
        self.context.metadata[SKILL_CONTEXT_METADATA_KEY] = (
            f"{existing}\n\n{skill_context}" if existing.strip() else skill_context
        )
        self.context.metadata[SELECTED_SKILL_METADATA_KEY] = {
            "name": skill.get("name"),
            "description": skill.get("description"),
            "when_to_use": skill.get("when_to_use"),
        }
        loaded.append(skill_name)
        _record_durable_loaded_skill(self.context.metadata, skill_name)
        logger.info(
            "Loaded skill %s into execution %s",
            skill_name,
            getattr(self.context, "execution_id", None),
        )
        return {
            "success": True,
            "skill_name": skill_name,
            "message": (
                "Skill guidance loaded into the system context; follow it from "
                "the next step on."
            ),
        }


async def build_load_skill_tool(
    *,
    skill_manager: Any | None,
    context: Any,
    allowed_skills: list[str] | None = None,
    max_index_chars: int = INDEX_MAX_CHARS,
    max_index_tokens: int | None = None,
) -> LoadSkillTool | None:
    """Create a ``load_skill`` tool and stamp the skill index onto the context.

    Returns None (and clears nothing) when there is no skill manager or no
    skills remain after ``allowed_skills`` filtering. Entries are admitted in
    order until the aggregate budget runs out; the rest degrade to name-only,
    so every installed skill stays discoverable.
    """

    if skill_manager is None:
        return None
    try:
        skills = await skill_manager.list_skills()
    except Exception:
        logger.exception("Failed to list skills for the skill index")
        return None
    if not skills:
        return None
    skills = [skill for skill in skills if isinstance(skill, dict)]
    if allowed_skills is not None:
        allowed = set(allowed_skills)
        skills = [skill for skill in skills if skill.get("name") in allowed]
    if not skills:
        return None

    loaded_names_list = loaded_skill_names_in_context(context)
    if loaded_names_list:
        context.metadata[LOADED_SKILLS_METADATA_KEY] = loaded_names_list
    loaded_names = set(loaded_names_list)
    index: list[dict[str, Any]] = []
    rendered = SKILL_INDEX_HEADER
    if len(rendered) > max_index_chars:
        rendered = rendered[:max_index_chars]

    def _fits(candidate: str) -> bool:
        return len(candidate) <= max_index_chars and (
            max_index_tokens is None
            or _estimated_index_tokens(candidate) <= max_index_tokens
        )

    def _remaining_names(start: int) -> int:
        return sum(
            1
            for rest in skills[start:]
            if (rest_name := str(rest.get("name") or "").strip())
            and rest_name not in loaded_names
        )

    degraded = False
    omitted = 0
    for position, skill in enumerate(skills):
        name = str(skill.get("name") or "").strip()
        if not name or name in loaded_names:
            continue
        entry = {
            "name": name,
            "description": _index_text(skill.get("description")),
            "when_to_use": _index_text(skill.get("when_to_use")),
        }
        line = skill_index_entry_line(entry)
        if degraded or not _fits(f"{rendered}\n{line}"):
            degraded = True
            entry["description"] = ""
            entry["when_to_use"] = ""
            line = skill_index_entry_line(entry)
            if not _fits(f"{rendered}\n{line}"):
                omitted = _remaining_names(position)
                break
        rendered = f"{rendered}\n{line}"
        index.append(entry)
    # The name-only tail stays within the ceiling: stop and say how many skills
    # the rendered index left out, shortening the notice to fit tiny budgets.
    if omitted:
        for notice in (
            f"... (+{omitted} more skills omitted)",
            f"... (+{omitted} more)",
            f"(+{omitted})",
        ):
            if _fits(f"{rendered}\n{notice}"):
                index.append({SKILL_INDEX_OVERFLOW_KEY: notice})
                break
    context.metadata[SKILL_INDEX_METADATA_KEY] = index
    return LoadSkillTool(
        skill_manager=skill_manager,
        context=context,
        allowed_skills=allowed_skills,
    )
