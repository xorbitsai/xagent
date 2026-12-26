"""Events are transient. Only committed messages enter the execution context."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class TextInput:
    input_id: str
    text: str


@dataclass(frozen=True, slots=True)
class AudioInput:
    """Mono S16LE PCM, one complete utterance for a turn-based adapter."""

    input_id: str
    data: bytes
    sample_rate: int
    timestamp_ms: int


@dataclass(frozen=True, slots=True)
class ImageInput:
    data: bytes
    mime_type: str
    timestamp_ms: int
    frame_id: str | None = None


@dataclass(frozen=True, slots=True)
class ToolResult:
    call_id: str
    content: str
    is_error: bool = False


@dataclass(frozen=True, slots=True)
class ExternalEvent:
    event_id: str
    content: str


@dataclass(frozen=True, slots=True)
class Generate:
    """A prepared turn. Continuous models need not restart inference on receipt."""

    request: dict[str, Any]


@dataclass(frozen=True, slots=True)
class Interrupt:
    reason: str


InputEvent = (
    TextInput
    | AudioInput
    | ImageInput
    | ToolResult
    | ExternalEvent
    | Generate
    | Interrupt
)


@dataclass(frozen=True, slots=True)
class TextDelta:
    response_id: str
    text: str


@dataclass(frozen=True, slots=True)
class AudioDelta:
    response_id: str
    data: bytes
    sample_rate: int | None
    format: str = "pcm"


@dataclass(frozen=True, slots=True)
class InputTranscript:
    """A final transcript, never a partial recognition hypothesis."""

    input_id: str
    text: str


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A complete, independently actionable decision from a continuous model."""

    call_id: str
    name: str
    arguments: dict[str, Any]
    text: str = ""
    response_id: str | None = None


@dataclass(frozen=True, slots=True)
class Usage:
    """Incremental counters since the preceding usage event."""

    usage: dict[str, int]


@dataclass(frozen=True, slots=True)
class ResponseCompleted:
    """Keep the original chat envelope, including opaque provider state and batches."""

    response_id: str
    response: dict[str, Any] | str


@dataclass(frozen=True, slots=True)
class ResponseInterrupted:
    response_id: str


OutputEvent = (
    TextDelta
    | AudioDelta
    | InputTranscript
    | ToolCall
    | Usage
    | ResponseCompleted
    | ResponseInterrupted
)
