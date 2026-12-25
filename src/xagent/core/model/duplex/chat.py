"""Turn-based fallback. ReAct owns history, routing and tool execution."""

import io
import wave
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from typing import Any
from uuid import uuid4

from ..asr.base import BaseASR
from ..tts.base import BaseTTS, TTSResult
from .base import SessionConfig
from .events import (
    AudioDelta,
    AudioInput,
    Generate,
    InputEvent,
    InputTranscript,
    OutputEvent,
    ResponseCompleted,
    TextDelta,
)

ChatCall = Callable[[dict[str, Any]], Awaitable[dict[str, Any] | str]]


class ChatModelAdapter:
    """Adapt the host's existing, cancellable chat call without rebuilding messages.

    Generate contains a complete snapshot, including any text, images and tool
    results committed by the host. Streaming hosts already deliver text through
    their guarded callbacks and can disable the standalone text notification.
    """

    def __init__(
        self,
        invoke: ChatCall,
        *,
        asr: BaseASR | None = None,
        tts: BaseTTS | None = None,
        emit_text: bool = True,
    ) -> None:
        self.invoke = invoke
        self.asr = asr
        self.tts = tts
        self.emit_text = emit_text

    @staticmethod
    async def transcribe_audio(
        asr: BaseASR | None, audio: AudioInput
    ) -> InputTranscript:
        if asr is None:
            raise ValueError("Voice input requires an ASR model")
        # The batch ASR interface takes a file, not raw PCM samples.
        data = io.BytesIO()
        with wave.open(data, "wb") as wav:
            wav.setparams((1, 2, audio.sample_rate, 0, "NONE", ""))
            wav.writeframes(audio.data)
        transcript = await asr.transcribe(data.getvalue(), format="wav")
        return InputTranscript(audio.input_id, str(transcript))

    @staticmethod
    async def synthesize_audio(
        tts: BaseTTS | None, response_id: str, text: str
    ) -> AudioDelta:
        if tts is None:
            raise ValueError("Voice output requires a TTS model")
        audio = await tts.synthesize(text, format="wav")
        if isinstance(audio, TTSResult):
            return AudioDelta(response_id, audio.audio, audio.sample_rate, audio.format)
        return AudioDelta(response_id, audio, None, "wav")

    async def stream(
        self, inputs: AsyncIterator[InputEvent], config: SessionConfig
    ) -> AsyncGenerator[OutputEvent, None]:
        async for event in inputs:
            if isinstance(event, AudioInput):
                yield await self.transcribe_audio(self.asr, event)
            elif isinstance(event, Generate):
                response = await self.invoke(event.request)
                response_id = uuid4().hex
                text = (
                    response if isinstance(response, str) else response.get("content")
                )
                # Suppress preambles and provider-only content on tool turns.
                if (
                    isinstance(text, str)
                    and text
                    and (isinstance(response, str) or not response.get("tool_calls"))
                ):
                    if self.emit_text:
                        yield TextDelta(response_id, text)
                    if config.audio_output and self.tts is not None:
                        yield await self.synthesize_audio(self.tts, response_id, text)
                yield ResponseCompleted(response_id, response)
