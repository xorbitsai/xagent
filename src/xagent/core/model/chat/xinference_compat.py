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
# Capabilities may differ by credential. Never retain the client or secret.
_capabilities: OrderedDict[tuple[str, str, bytes], tuple[float, bool]] = OrderedDict()


def set_cache_lifecycle_hosts(hosts: set[str]) -> None:
    global _hosts
    _hosts = frozenset(host.rstrip("/") for host in hosts)
    _capabilities.clear()


async def apply_cache_lifecycle(
    client: AsyncOpenAI, base_url: str, model: str, body: dict[str, Any]
) -> None:
    session = agent_cache_session.get()
    if session is None or base_url not in _hosts or "cache_session" in body:
        return
    if not model or model in (".", "..") or not isinstance(client.api_key, str):
        return
    path = "/models/" + quote(model, safe="")
    key = (base_url, model, sha256(client.api_key.encode()).digest())
    expires, enabled = _capabilities.get(key, (0.0, False))
    if expires <= monotonic():
        # Concurrent calls proceed normally while one checks support. Cache
        # negative results too, so a failing host cannot delay every chat.
        _capabilities[key] = (monotonic() + 60, False)
        _capabilities.move_to_end(key)
        if len(_capabilities) > 512:
            _capabilities.popitem(last=False)
        try:
            info = await asyncio.wait_for(
                client.get(path, cast_to=object, options={"timeout": 2.5}), 2.5
            )
        except Exception:  # noqa: BLE001 - ordinary chat still works
            return
        enabled = (
            isinstance(info, dict)
            and info.get("supports_agent_cache_lifecycle") is True
        )
        if key in _capabilities:
            _capabilities[key] = (monotonic() + 300, enabled)
    if not enabled:
        return

    async def notify(update: dict[str, Any]) -> None:
        await client.post(
            path + "/cache_sessions",
            cast_to=object,
            body=update,
            options={"timeout": 2.5},
        )

    metadata = session.register((base_url, model), notify)
    if metadata is not None:
        body["cache_session"] = metadata
