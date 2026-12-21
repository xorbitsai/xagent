"""Exact ``xagent-artifact://`` content references expanded before dispatch.

A tool argument whose whole value is ``xagent-artifact://file/<file_id>`` or
``xagent-artifact://spill/<spill_id>`` is replaced with the referenced UTF-8
text before the wrapped tool runs. Only whole string values are expanded, so
prose that merely mentions a reference is passed through untouched.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from .tool_result_spill import read_spill_for_artifact_ref

if TYPE_CHECKING:
    from ..workspace import TaskWorkspace

ARTIFACT_REF_PREFIX = "xagent-artifact://"
# One budget for the whole tool call, not per reference: ten 1 MiB references
# must still be refused rather than summed into an unbounded argument.
ARTIFACT_REF_MAX_BYTES = 2 * 1024 * 1024

_REF_PATTERN = re.compile(
    r"xagent-artifact://(file|spill)/([A-Za-z0-9][A-Za-z0-9._-]{0,127})\Z"
)

_UNAVAILABLE = "xagent-artifact reference is unavailable"


class ArtifactRefError(ValueError):
    """An artifact reference could not be expanded safely."""


def contains_artifact_refs(value: Any) -> bool:
    """Return whether any string value anywhere is a reference candidate."""

    if isinstance(value, str):
        return value.startswith(ARTIFACT_REF_PREFIX)
    if isinstance(value, Mapping):
        return any(contains_artifact_refs(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(contains_artifact_refs(item) for item in value)
    return False


def resolve_artifact_refs(
    args: Mapping[str, Any],
    *,
    workspace: "TaskWorkspace | None",
    spill_root: Path | None,
    max_bytes: int = ARTIFACT_REF_MAX_BYTES,
) -> dict[str, Any]:
    """Replace exact reference values with their referenced text.

    Raises :class:`ArtifactRefError` with a bounded, path-free message for any
    reference that is malformed, unauthorized, unavailable, oversized, or not
    valid UTF-8. ``max_bytes`` bounds the total expanded text across the call.
    """

    budget = [max_bytes]
    return {
        key: _resolve_value(
            value,
            workspace=workspace,
            spill_root=spill_root,
            budget=budget,
        )
        for key, value in args.items()
    }


async def resolve_artifact_refs_async(
    args: Mapping[str, Any],
    *,
    workspace: "TaskWorkspace | None",
    spill_root: Path | None,
    max_bytes: int = ARTIFACT_REF_MAX_BYTES,
) -> dict[str, Any]:
    """Run :func:`resolve_artifact_refs` without blocking the event loop."""

    return await asyncio.to_thread(
        resolve_artifact_refs,
        args,
        workspace=workspace,
        spill_root=spill_root,
        max_bytes=max_bytes,
    )


def _resolve_value(
    value: Any,
    *,
    workspace: "TaskWorkspace | None",
    spill_root: Path | None,
    budget: list[int],
) -> Any:
    if isinstance(value, str):
        return _resolve_string(
            value, workspace=workspace, spill_root=spill_root, budget=budget
        )
    if isinstance(value, Mapping):
        return {
            key: _resolve_value(
                item, workspace=workspace, spill_root=spill_root, budget=budget
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _resolve_value(
                item, workspace=workspace, spill_root=spill_root, budget=budget
            )
            for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            _resolve_value(
                item, workspace=workspace, spill_root=spill_root, budget=budget
            )
            for item in value
        )
    return value


def _resolve_string(
    value: str,
    *,
    workspace: "TaskWorkspace | None",
    spill_root: Path | None,
    budget: list[int],
) -> str:
    if not value.startswith(ARTIFACT_REF_PREFIX):
        return value
    match = _REF_PATTERN.fullmatch(value)
    if match is None:
        raise ArtifactRefError("Invalid xagent-artifact reference")
    kind, ref_id = match.groups()
    if kind == "file":
        raw = _read_file_ref(ref_id, workspace, budget[0])
    else:
        raw = _read_spill_ref(ref_id, workspace, spill_root, budget[0])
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
