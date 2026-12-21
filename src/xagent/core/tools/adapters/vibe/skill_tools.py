"""Skill documentation access tools.

Provides tools for agents to access skill documentation (SKILL.md, examples,
reference materials) from skill directories. Uses "doc" terminology to avoid
confusion with MCP "resources" while remaining flexible for future storage
backends.
"""

import logging
import re
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from .....core.workspace import TaskWorkspace
from .....skills.library import SkillScopeContext
from .....skills.utils import create_skill_manager
from .base import ToolCategory
from .function import FunctionTool

logger = logging.getLogger(__name__)


def _get_all_skill_roots() -> List[Path]:
    """Get all skill directories."""
    skill_manager = create_skill_manager()
    return skill_manager.skills_roots


def _run_sync(coro: Any) -> Any:
    import asyncio

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    raise RuntimeError("Use the async skill file tool methods inside an event loop")


def _validate_skill_name(skill_name: str) -> None:
    """Validate skill name to prevent path traversal attacks."""
    if not re.match(r"^[a-zA-Z0-9_-]+$", skill_name):
        raise ValueError(
            f"Invalid skill name: '{skill_name}'. "
            "Skill names must contain only letters, numbers, underscores, and hyphens."
        )


def _validate_skill_path(path: str) -> None:
    """Validate skill path to prevent path traversal attacks.

    Args:
        path: Path within the skill to validate

    Raises:
        ValueError: If path contains path traversal attempts
    """
    if ".." in path or path.startswith("/") or path.startswith("\\"):
        raise ValueError(
            f"Invalid path: '{path}'. Relative paths within the skill are allowed."
        )


class SkillTool(FunctionTool):
    """Base class for skill tools with SKILL category."""

    category = ToolCategory.SKILL


class SkillTools:
    """Manager for skill documentation access.

    Uses "doc" terminology (short for documentation) which:
    - Avoids confusion with MCP "resources"
    - Is generic enough for future storage backends
    - Clearly indicates these are documentation/reference materials
    """

    def __init__(
        self,
        workspace: TaskWorkspace,
        skills_roots: Optional[List[str]] = None,
        skill_scope_context: SkillScopeContext | None = None,
        allowed_skills_provider: Callable[[], Optional[List[str]]] | None = None,
    ):
        """Initialize with workspace binding.

        Args:
            workspace: The workspace to bind to
            skills_roots: Optional list of skills directory paths. If None, uses default.
            allowed_skills_provider: Optional callable returning the skills the
                agent may currently use. It is called on every tool call (not
                captured at construction) so a per-turn change is honored.
                ``None`` from the provider, or no provider, means unrestricted.
        """
        self.workspace = workspace
        self._allowed_skills_provider = allowed_skills_provider

        if skills_roots is None:
            self.skills_roots = _get_all_skill_roots()
        else:
            self.skills_roots = [Path(p) for p in skills_roots]
        self.skill_scope_context = skill_scope_context or SkillScopeContext()
        self.skill_manager = create_skill_manager(
            skills_roots=[Path(p) for p in self.skills_roots],
            context=self.skill_scope_context,
        )

    def _ensure_skill_allowed(self, skill_name: str) -> None:
        """Make a skill outside the allowlist indistinguishable from a missing one."""
        if self._allowed_skills_provider is None:
            return
        allowed = self._allowed_skills_provider()
        if allowed is not None and skill_name not in set(allowed):
            raise FileNotFoundError(f"Skill not found: '{skill_name}'")

    def _find_skill_dir(self, skill_name: str) -> Optional[Path]:
        """Find skill directory across all roots."""
        for root in self.skills_roots:
            candidate = root / skill_name
            if candidate.exists() and candidate.is_dir():
                return candidate
        return None

    async def _get_skill_record(self, skill_name: str) -> Any | None:
        await self.skill_manager.ensure_initialized()
        skill = await self.skill_manager.get_skill(skill_name)
        if not skill:
            return None
        return skill.get("_record")

    def read_skill_doc(
        self, skill: str, path: str = "SKILL.md", encoding: str = "utf-8"
    ) -> str:
        return _run_sync(self.read_skill_doc_async(skill, path, encoding))  # type: ignore[no-any-return]

    async def read_skill_doc_async(
        self, skill: str, path: str = "SKILL.md", encoding: str = "utf-8"
    ) -> str:
        """Read documentation from a skill.

        Args:
            skill: Name of the skill
            path: Location identifier for the documentation within the skill.
                Defaults to SKILL.md when omitted or blank.
            encoding: Text encoding (default: utf-8)

        Returns:
            Documentation content as string

        Raises:
            FileNotFoundError: If the skill or doc doesn't exist
            ValueError: If skill or path contains invalid characters
        """
        path = path.strip() if isinstance(path, str) else "SKILL.md"
        if not path or path == ".":
            path = "SKILL.md"

        _validate_skill_name(skill)
        _validate_skill_path(path)
        self._ensure_skill_allowed(skill)

        record = await self._get_skill_record(skill)
        if record is not None:
            try:
                assert self.skill_manager.provider is not None
                return (
                    await self.skill_manager.provider.read_file(
                        self.skill_scope_context, record, path
                    )
                ).decode(encoding)
            except FileNotFoundError:
                raise FileNotFoundError(
                    f"Documentation not found: '{path}' in skill '{skill}'"
                ) from None

        skill_dir = self._find_skill_dir(skill)
        if skill_dir is None:
            raise FileNotFoundError(f"Skill not found: '{skill}'")

        full_path = skill_dir / path
        if not full_path.exists():
            raise FileNotFoundError(
                f"Documentation not found: '{path}' in skill '{skill}'"
            )

        return full_path.read_text(encoding=encoding)

    def list_skill_docs(
        self, skill: str, path: str = ".", recursive: bool = True
    ) -> Dict[str, Any]:
        return _run_sync(self.list_skill_docs_async(skill, path, recursive))  # type: ignore[no-any-return]

    async def list_skill_docs_async(
        self, skill: str, path: str = ".", recursive: bool = True
    ) -> Dict[str, Any]:
        """List documentation within a skill.

        Args:
            skill: Name of the skill
            path: Optional sub-location to scope the listing (default: '.' for all)
            recursive: Whether to list nested items (default: True)

        Returns:
            Simplified dict with documents list and count:
            {
                "documents": [
                    {"path": "SKILL.md", "size": 1234},
                    {"path": "examples/example.py", "size": 5678}
                ],
                "count": 2
            }

        Raises:
            FileNotFoundError: If the skill directory doesn't exist
            ValueError: If skill or path contains invalid characters
        """
        _validate_skill_name(skill)
        if path != ".":
            _validate_skill_path(path)
        self._ensure_skill_allowed(skill)

        record = await self._get_skill_record(skill)
        if record is not None:
            prefix = "" if path == "." else path.rstrip("/") + "/"
            documents = []
            # Use file_names (all files including media) rather than files (text-only).
            for rel_path in sorted(record.file_names):
                if rel_path.startswith("."):
                    continue
                if prefix and not rel_path.startswith(prefix):
                    continue
                remainder = rel_path[len(prefix) :] if prefix else rel_path
                if not recursive and "/" in remainder:
                    continue
                if rel_path in record.files:
                    size = len(record.files[rel_path])
                elif record.path:
                    try:
                        size = (Path(record.path) / rel_path).stat().st_size
                    except OSError:
                        size = 0
                else:
                    size = 0
                documents.append({"path": rel_path, "size": size})
            if prefix and not documents:
                raise FileNotFoundError(
                    f"Directory not found: '{path}' in skill '{skill}'"
                )
            return {"documents": documents, "count": len(documents)}

        skill_dir = self._find_skill_dir(skill)
        if skill_dir is None:
            raise FileNotFoundError(f"Skill not found: '{skill}'")

        search_path = skill_dir / path if path != "." else skill_dir

        if not search_path.exists():
            raise FileNotFoundError(f"Directory not found: '{path}' in skill '{skill}'")

        documents = []

        def scan_directory(current_path: Path) -> None:
            for item in current_path.iterdir():
                # Skip hidden files (starting with dot)
                if item.name.startswith("."):
                    continue

                # Only include files, not directories
                if item.is_file():
                    stat = item.stat()
                    rel_path = item.relative_to(skill_dir)
                    # Normalize path separators to forward slashes for consistency
                    documents.append(
                        {"path": str(rel_path).replace("\\", "/"), "size": stat.st_size}
                    )

                if recursive and item.is_dir():
                    scan_directory(item)

        scan_directory(search_path)

        return {"documents": documents, "count": len(documents)}

    def fetch_skill_file(
        self, skill: str, path: str, dest: Optional[str] = None
    ) -> Dict[str, Any]:
        return _run_sync(self.fetch_skill_file_async(skill, path, dest))  # type: ignore[no-any-return]

    async def fetch_skill_file_async(
        self, skill: str, path: str, dest: Optional[str] = None
    ) -> Dict[str, Any]:
        """Fetch a file from skill directory to workspace.

        Copies a file from the skill directory to the workspace where it can be
        used by tools, scripts, or other operations.

        Args:
            skill: Name of the skill
            path: Path to the file within the skill directory
            dest: Optional destination path in workspace (default: same filename)

        Returns:
            Dict with operation results:
            {
                "source": "original/path/in/skill",
                "destination": "workspace/path",
                "size": 1234,
                "extracted": false
            }
        """
        _validate_skill_name(skill)
        _validate_skill_path(path)
        self._ensure_skill_allowed(skill)

        record = await self._get_skill_record(skill)
        if record is not None:
            try:
                assert self.skill_manager.provider is not None
                content = await self.skill_manager.provider.read_file(
                    self.skill_scope_context, record, path
                )
            except FileNotFoundError:
                raise FileNotFoundError(
                    f"File not found: '{path}' in skill '{skill}'"
                ) from None
            if dest is None:
                dest = Path(path).name
            destination = self.workspace.output_dir / dest
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)
            self.workspace.grant_sandbox_access(destination)
            return {
                "source": f"{record.path or record.source}/{path}",
                "destination": str(
                    destination.relative_to(self.workspace.workspace_dir)
                ),
                "size": len(content),
                "extracted": False,
            }

        skill_dir = self._find_skill_dir(skill)
        if skill_dir is None:
            raise FileNotFoundError(f"Skill not found: '{skill}'")

        source = skill_dir / path
        if not source.exists():
            raise FileNotFoundError(f"File not found: '{path}' in skill '{skill}'")

        # Determine destination path
        if dest is None:
            dest = source.name

        destination = self.workspace.output_dir / dest

        # Create parent directories if needed
        destination.parent.mkdir(parents=True, exist_ok=True)

        # Copy file to workspace
        shutil.copy2(source, destination)
        self.workspace.grant_sandbox_access(destination)

        return {
            "source": str(source),
            "destination": str(destination.relative_to(self.workspace.workspace_dir)),
            "size": source.stat().st_size,
            "extracted": False,
        }

    def get_tools(self) -> List[FunctionTool]:
        """Get all tool instances."""
        return [
            SkillTool(
                self.read_skill_doc_async,
                name="read_skill_doc",
                description="Read documentation from a skill. "
                "Parameters: skill (str, required), path (str, optional, default='SKILL.md'), encoding (str, optional, default='utf-8'). "
                "If the current system context already contains selected skill guidance, do not read the main SKILL.md again; use this only for additional referenced docs, examples, or details. "
                "Returns the text content of the documentation file.",
            ),
            SkillTool(
                self.list_skill_docs_async,
                name="list_skill_docs",
                description="List available documentation within a skill. "
                "Parameters: skill (str, required), path (str, optional, default='.'), "
                "recursive (bool, optional, default=True). "
                "Returns document names and sizes.",
            ),
            SkillTool(
                self.fetch_skill_file_async,
                name="fetch_skill_file",
                description="Fetch a file from a skill directory to the workspace for use by tools or scripts. "
                "Parameters: skill (str, required), path (str, required), "
                "dest (str, optional, default=source filename). "
                "Returns source and destination paths with file size.",
            ),
        ]


def create_skill_tools(
    workspace: TaskWorkspace,
    skills_roots: Optional[List[str]] = None,
    skill_scope_context: SkillScopeContext | None = None,
    allowed_skills_provider: Callable[[], Optional[List[str]]] | None = None,
) -> List[FunctionTool]:
    """Create skill documentation access tools bound to workspace."""
    tools_instance = SkillTools(
        workspace,
        skills_roots=skills_roots,
        skill_scope_context=skill_scope_context,
        allowed_skills_provider=allowed_skills_provider,
    )
    return tools_instance.get_tools()


# Register tool creator for auto-discovery
from .factory import ToolFactory, register_tool  # noqa: E402

if TYPE_CHECKING:
    from .config import BaseToolConfig


@register_tool(categories={"skill"})
async def create_skill_tools_from_config(config: "BaseToolConfig") -> List[Any]:
    """Create skill documentation access tools from configuration."""
    workspace = await ToolFactory.create_workspace_async(config)
    if not workspace:
        return []

    try:
        skill_scope_context = (
            config.get_skill_scope_context()
            if hasattr(config, "get_skill_scope_context")
            else None
        )
        # Read the allowlist on every call: AgentService.set_allowed_skills may
        # change it between turns while these tool instances are reused.
        get_allowed = getattr(config, "get_allowed_skills", None)
        return create_skill_tools(
            workspace,
            skill_scope_context=skill_scope_context,
            allowed_skills_provider=get_allowed if callable(get_allowed) else None,
        )
    except Exception as e:
        logger.warning(f"Failed to create skill tools: {e}")
        return []
