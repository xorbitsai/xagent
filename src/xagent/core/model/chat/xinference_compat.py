"""Cache lifecycle for explicitly trusted OpenAI-compatible Xinference hosts."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from hashlib import sha256
from time import monotonic
from typing import Any
from urllib.parse import quote

from openai import AsyncOpenAI

from .cache_lifecycle import agent_cache_session

_hosts: frozenset[str] = frozenset()
# Capabilities may differ by credential. Never cache the client or secret.
_Key = tuple[str, str, bytes]
_capabilities: OrderedDict[_Key, tuple[float, bool]] = OrderedDict()
_probes: set[asyncio.Task[None]] = set()


def set_cache_lifecycle_hosts(hosts: set[str]) -> None:
    """Approve API roots (including /v1) in this process before accepting work."""
    global _hosts
    _hosts = frozenset(host.rstrip("/") for host in hosts if host.rstrip("/"))
    _capabilities.clear()


def cache_lifecycle_hosts_configured() -> bool:
    return bool(_hosts)


def cache_lifecycle_host_allowed(api_root: str) -> bool:
    return api_root.rstrip("/") in _hosts


async def _probe(
    client: AsyncOpenAI, path: str, key: _Key, pending: tuple[float, bool]
) -> None:
    try:
        info = await asyncio.wait_for(
            client.get(
                path,
                cast_to=object,
                options={"timeout": 2.5, "follow_redirects": False},
            ),
            2.5,
        )
    except Exception:  # noqa: BLE001 - negative entry expires after a minute
        return
    # A late probe cannot restore an evicted entry or a revoked host.
    if _capabilities.get(key) is pending:
        enabled = (
            isinstance(info, dict)
            and info.get("supports_agent_cache_lifecycle") is True
        )
        _capabilities[key] = (monotonic() + 300, enabled)


def apply_cache_lifecycle(
    client: AsyncOpenAI, model: str, body: dict[str, Any]
) -> None:
    session = agent_cache_session.get()
    if session is None or not _hosts or "cache_session" in body:
        return
    # A wrapper's configured URL may differ from the SDK destination (Azure).
    base_url = str(client.base_url).rstrip("/")
    if not cache_lifecycle_host_allowed(base_url):
        return
    if not model or model in (".", "..") or not isinstance(client.api_key, str):
        return
    path = "/models/" + quote(model, safe="")
    key = (base_url, model, sha256(client.api_key.encode()).digest())
    expires, enabled = _capabilities.get(key, (0.0, False))
    if expires <= monotonic():
        # Never await discovery inside a configured Auto candidate's deadline.
        # The first chat proceeds without hints, even if discovery stalls.
        if len(_probes) < 32:
            pending = (monotonic() + 60, False)
            _capabilities[key] = pending
            _capabilities.move_to_end(key)
            if len(_capabilities) > 512:
                _capabilities.popitem(last=False)
            task = asyncio.create_task(_probe(client, path, key, pending))
            _probes.add(task)
            task.add_done_callback(_probes.discard)
        return
    if not enabled:
        return

    async def notify(update: dict[str, Any]) -> None:
        if base_url not in _hosts or str(client.base_url).rstrip("/") != base_url:
            return
        await client.post(
            path + "/cache_sessions",
            cast_to=object,
            body=update,
            options={"timeout": 2.5, "follow_redirects": False},
        )

    metadata = session.register(key, notify)
    if metadata is not None:
        body["cache_session"] = metadata
