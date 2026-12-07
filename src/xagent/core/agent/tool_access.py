"""Describe connector exposure from the tools actually supplied to a run."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any


def connector_tool_facts(
    tools: Sequence[Any],
) -> tuple[dict[str, str], dict[str, str]]:
    """Read public origin metadata, never account configuration or credentials."""
    sources: dict[str, str] = {}
    identities: dict[str, str] = {}
    for tool in tools:
        metadata = getattr(tool, "metadata", None)
        name = getattr(metadata, "name", None) or getattr(tool, "name", None)
        source = getattr(metadata, "source_server", None)
        identity = getattr(metadata, "account_identity", None)
        if isinstance(name, str) and isinstance(source, str) and source:
            sources[name] = source
        if (
            isinstance(source, str)
            and source
            and isinstance(identity, str)
            and identity
        ):
            identities[source] = identity
    return sources, identities


def connector_tool_sources(tools: Sequence[Any]) -> dict[str, str]:
    return connector_tool_facts(tools)[0]


# Static: the rules for reading the connector-tool inventory. The inventory
# itself varies per sender and goes in the turn context (``tool_access_fact``),
# so this text never changes between runs of a workspace.
TOOL_ACCESS_RULES = (
    "Connector tool access: the turn context may list this call's "
    "connector-tool inventory (source -> exposed tool names). It lists only "
    "this call's tools, not all connections in the user's account, and does "
    "not prove that authorization or a request will succeed. An empty "
    "inventory means no connector-backed tool is exposed in this call. "
    "api_call, when it is a tool of this call, is a generic HTTP client, not "
    "a configured connection to the user's systems; it has no preconfigured "
    "endpoint or stored service credentials. Use supplied files or data, a "
    "relevant exposed connector, or an endpoint established by the user, "
    "configuration, documentation or tool results. A system's name or "
    "business purpose is not an endpoint. When the required source is "
    "missing, do not probe invented URLs. When ask_user_question is a tool of "
    "this call, use it to request the missing connection or uploaded/pasted "
    "data; otherwise report the missing source without claiming completion. "
    "Do not claim a connection is absent from the account just because this "
    "task cannot access it. When an inventory source is followed by a line "
    "naming the account it is connected to, that line is a connection fact "
    "supplied by the system for that source, not a tool result."
)


def tool_access_fact(
    sources: Mapping[str, str],
    tool_names: Sequence[str],
    identities: Mapping[str, str] | None = None,
) -> str:
    """Render current exposure as a fact, without claiming authorization."""
    exposed: dict[str, list[str]] = {}
    for name in tool_names:
        if name in sources:
            exposed.setdefault(sources[name], []).append(name)
    generic_http = "api_call" in tool_names and "api_call" not in sources
    if not exposed and not generic_http:
        return ""
    inventory = json.dumps(exposed, ensure_ascii=True, sort_keys=True)
    fact = (
        f"Current connector-tool inventory (source -> exposed tool names): {inventory}."
    )
    identity_lines = [
        f"{source}: {identities[source]}"
        for source in sorted(exposed)
        if identities and identities.get(source)
    ]
    if identity_lines:
        fact = f"{fact}\n" + "\n".join(identity_lines)
    return fact
