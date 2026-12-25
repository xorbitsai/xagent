from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol

from .events import InputEvent, OutputEvent


@dataclass(frozen=True, slots=True)
class SessionConfig:
    instructions: str
    tools: tuple[dict[str, Any], ...] = ()
    history: tuple[dict[str, Any], ...] = ()
    audio_output: bool = False


class DuplexModel(Protocol):
    def stream(
        self, inputs: AsyncIterator[InputEvent], config: SessionConfig
    ) -> AsyncGenerator[OutputEvent, None]:
        """Open one session. Closing the iterator must release all provider IO."""
        ...
