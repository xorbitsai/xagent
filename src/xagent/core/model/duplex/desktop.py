"""Execution-local source of ephemeral desktop previews, independent of the host."""

from collections.abc import AsyncGenerator, Callable
from typing import Protocol


class DesktopFrame(Protocol):
    """One preview from an authorized desktop tool, relative to its subscription."""

    @property
    def data(self) -> bytes: ...

    @property
    def mime_type(self) -> str: ...

    @property
    def timestamp_ms(self) -> int: ...


DesktopFrames = Callable[[], AsyncGenerator[DesktopFrame, None]]


class DuplexStartupError(Exception):
    """The native connection failed before accepting input or producing output."""
