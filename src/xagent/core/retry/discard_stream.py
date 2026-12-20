"""Carries a consumer's discard decision into the model retry and router loops.

A stream may drop after yielding chunks that never reached the user (a partial
tool-call argument, say). Only the consumer knows whether those chunks are
still invisible, so it binds a hook that the loops consult before replaying.
"""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class DiscardStreamHook:
    can_discard: Callable[[], bool]
    on_discard: Callable[[], None]


_DISCARD_STREAM_HOOK: contextvars.ContextVar[DiscardStreamHook | None] = (
    contextvars.ContextVar("xagent_discard_stream_hook", default=None)
)


def current_discard_stream_hook() -> DiscardStreamHook | None:
    return _DISCARD_STREAM_HOOK.get()


@contextlib.contextmanager
def use_discard_stream_hook(hook: DiscardStreamHook | None) -> Iterator[None]:
    token = _DISCARD_STREAM_HOOK.set(hook)
    try:
        yield
    finally:
        _DISCARD_STREAM_HOOK.reset(token)
