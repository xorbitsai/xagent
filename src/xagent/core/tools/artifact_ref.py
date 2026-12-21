"""Exact ``xagent-artifact://`` content references expanded before dispatch.

A tool argument whose whole value is ``xagent-artifact://file/<file_id>`` or
``xagent-artifact://spill/<spill_id>`` is replaced with the referenced UTF-8
text before the wrapped tool runs. Only whole string values are expanded, so
prose that merely mentions a reference is passed through untouched.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Mapping, cast

from ..utils.blocking import run_blocking
from .tool_result_spill import is_valid_spill_filename, read_spill_for_artifact_ref

if TYPE_CHECKING:
    from ..workspace import TaskWorkspace

ARTIFACT_REF_PREFIX = "xagent-artifact://"
# Explicit allowlist of standard tools whose whole-string arguments may carry
# expanded artifact references. Tools outside this set receive arguments verbatim.
ARTIFACT_REF_ALLOWED_TOOLS: frozenset[str] = frozenset(
    {
        "write_file",
        "edit_file",
        "github_update_release",
    }
)
# One budget for the whole tool call, not per reference: ten 1 MiB references
# must still be refused rather than summed into an unbounded argument.
ARTIFACT_REF_MAX_BYTES = 2 * 1024 * 1024

_SPILL_REF_PREFIX = f"{ARTIFACT_REF_PREFIX}spill/"
# The spill branch is validated by the writer's own grammar (see
# is_valid_spill_filename); only the file id shape lives here.
_FILE_REF_PATTERN = re.compile(
    r"xagent-artifact://file/([A-Za-z0-9_][A-Za-z0-9._-]{0,127})\Z"
)
# Whitespace, non-ASCII prose and punctuation make the value literal text; backslash
# and non-whitespace control chars stay candidates so they are refused, not forwarded.
_REF_CANDIDATE_PATTERN = re.compile(r"[A-Za-z0-9._/:%?\-\\\x00-\x08\x0e-\x1f\x7f]*\Z")

_UNAVAILABLE = "xagent-artifact reference is unavailable"

# Omitted spill_workspace keeps the historical single-workspace behavior.
_INHERIT_WORKSPACE: object = object()

_ARTIFACT_REF_EXPANDED: ContextVar[bool] = ContextVar(
    "xagent_artifact_ref_expanded", default=False
)


class ArtifactRefError(ValueError):
    """An artifact reference could not be expanded safely."""


@contextmanager
def expanded_artifact_ref_context() -> Iterator[None]:
    """Mark the dispatch whose arguments carry expanded reference content."""

    token = _ARTIFACT_REF_EXPANDED.set(True)
    try:
        yield
    finally:
        _ARTIFACT_REF_EXPANDED.reset(token)


def artifact_refs_expanded() -> bool:
    """Whether the current dispatch carries expanded reference content."""

    return _ARTIFACT_REF_EXPANDED.get()


def is_artifact_ref_candidate(value: Any) -> bool:
    """Whether one string value is a whole-value reference candidate.

    The single classifier detection, the guard checks and substitution share.
    A reference is the value's entire text, so a URI that is followed by --
    or embedded in -- prose is literal and must reach the tool byte for byte.
    A URI-token-only value that fails to parse is still a candidate;
    substitution rejects it rather than writing an accidental URI-looking
    literal.
    """

    if not isinstance(value, str) or not value.startswith(ARTIFACT_REF_PREFIX):
        return False
    return (
        _REF_CANDIDATE_PATTERN.fullmatch(value[len(ARTIFACT_REF_PREFIX) :]) is not None
    )


def parse_artifact_ref(value: str) -> tuple[str, str] | None:
    """Return ``(kind, ref_id)`` for a well-formed candidate, otherwise None."""

    if not is_artifact_ref_candidate(value):
        return None
    if value.startswith(_SPILL_REF_PREFIX):
        spill_id = value[len(_SPILL_REF_PREFIX) :]
        if not is_valid_spill_filename(spill_id):
            return None
        return "spill", spill_id
    match = _FILE_REF_PATTERN.fullmatch(value)
    if match is None:
        return None
    return "file", match.group(1)


def contains_artifact_refs(value: Any) -> bool:
    """Return whether any string value anywhere is a reference candidate."""

    if isinstance(value, str):
        return is_artifact_ref_candidate(value)
    if isinstance(value, Mapping):
        return any(contains_artifact_refs(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(contains_artifact_refs(item) for item in value)
    return False


def resolve_artifact_refs(
    args: Mapping[str, Any],
    *,
    workspace: "TaskWorkspace | None",
    spill_workspace: "TaskWorkspace | None | object" = _INHERIT_WORKSPACE,
    spill_root: Path | None,
    allow_file_refs: bool = True,
    allow_spill_refs: bool = True,
    max_bytes: int = ARTIFACT_REF_MAX_BYTES,
) -> dict[str, Any]:
    """Replace exact reference values with their referenced text.

    ``allow_file_refs`` and ``allow_spill_refs`` carry the tool set's effective
    reader allowlist: each kind is refused unless its own reader survived
    filtering. Raises :class:`ArtifactRefError` with a bounded, path-free
    message for any reference that is malformed, unauthorized, unavailable,
    oversized, or not valid UTF-8. ``max_bytes`` bounds the total expanded text
    across the call. ``spill_workspace`` authorizes spill reads independently
    of ``workspace``; omitting it derives both from ``workspace``.
    """

    access = _RefAccess(
        file_workspace=workspace,
        spill_workspace=(
            workspace
            if spill_workspace is _INHERIT_WORKSPACE
            else cast("TaskWorkspace | None", spill_workspace)
        ),
        spill_root=spill_root,
        allow_file_refs=allow_file_refs,
        allow_spill_refs=allow_spill_refs,
    )
    budget = [max_bytes]
    return {
        key: _resolve_value(value, access=access, budget=budget)
        for key, value in args.items()
    }


async def resolve_artifact_refs_async(
    args: Mapping[str, Any],
    *,
    workspace: "TaskWorkspace | None",
    spill_workspace: "TaskWorkspace | None | object" = _INHERIT_WORKSPACE,
    spill_root: Path | None,
    allow_file_refs: bool = True,
    allow_spill_refs: bool = True,
    max_bytes: int = ARTIFACT_REF_MAX_BYTES,
) -> dict[str, Any]:
    """Run :func:`resolve_artifact_refs` without blocking the event loop."""

    return await run_blocking(
        resolve_artifact_refs,
        args,
        workspace=workspace,
        spill_workspace=spill_workspace,
        spill_root=spill_root,
        allow_file_refs=allow_file_refs,
        allow_spill_refs=allow_spill_refs,
        max_bytes=max_bytes,
    )


@dataclass(frozen=True)
class _RefAccess:
    file_workspace: "TaskWorkspace | None"
    spill_workspace: "TaskWorkspace | None"
    spill_root: Path | None
    allow_file_refs: bool
    allow_spill_refs: bool


def _resolve_value(value: Any, *, access: _RefAccess, budget: list[int]) -> Any:
    if isinstance(value, str):
        return _resolve_string(value, access=access, budget=budget)
    if isinstance(value, Mapping):
        return {
            key: _resolve_value(item, access=access, budget=budget)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_resolve_value(item, access=access, budget=budget) for item in value]
    if isinstance(value, tuple):
        return tuple(
            _resolve_value(item, access=access, budget=budget) for item in value
        )
    return value


def _resolve_string(value: str, *, access: _RefAccess, budget: list[int]) -> str:
    if not is_artifact_ref_candidate(value):
        return value
    parsed = parse_artifact_ref(value)
    if parsed is None:
        raise ArtifactRefError("Invalid xagent-artifact reference")
    kind, ref_id = parsed
    if kind == "file":
        if not access.allow_file_refs:
            raise ArtifactRefError(
                "xagent-artifact://file references require a bound read_file "
                "tool in this tool set"
            )
        raw = _read_file_ref(ref_id, access.file_workspace, budget[0])
    else:
        if not access.allow_spill_refs:
            raise ArtifactRefError(
                "xagent-artifact://spill references require a bound "
                "read_tool_result tool in this tool set"
            )
        raw = _read_spill_ref(
            ref_id, access.spill_workspace, access.spill_root, budget[0]
        )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ArtifactRefError("xagent-artifact reference is not valid UTF-8") from None
    budget[0] -= len(raw)
    return text


def _read_file_ref(
    file_id: str, workspace: "TaskWorkspace | None", limit: int
) -> bytes:
    if workspace is None:
        raise ArtifactRefError(
            "xagent-artifact://file references require a task workspace"
        )
    try:
        return workspace.open_authorized_file_for_artifact_read(
            file_id, max_bytes=limit
        )
    except (OSError, ValueError) as exc:
        raise ArtifactRefError(_UNAVAILABLE) from exc


def _read_spill_ref(
    spill_id: str,
    workspace: "TaskWorkspace | None",
    spill_root: Path | None,
    limit: int,
) -> bytes:
    if workspace is None:
        raise ArtifactRefError(
            "xagent-artifact://spill references require a task workspace"
        )
    # Authority is checked before any spill byte is touched: a share, widget or
    # otherwise unscoped workspace must not reach another task's stored results.
    try:
        workspace.require_file_operation_authority(_UNAVAILABLE)
    except ValueError as exc:
        raise ArtifactRefError(_UNAVAILABLE) from exc
    if spill_root is None:
        raise ArtifactRefError(_UNAVAILABLE)
    try:
        return read_spill_for_artifact_ref(spill_root, spill_id, max_bytes=limit)
    except (OSError, ValueError) as exc:
        raise ArtifactRefError(_UNAVAILABLE) from exc
