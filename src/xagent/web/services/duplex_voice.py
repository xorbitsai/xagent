"""One signed-in WebSocket owns the transient audio of one voice call."""

import asyncio
import base64
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from ...core.model.duplex.events import (
    AudioDelta,
    AudioInput,
    Interrupt,
    OutputEvent,
    ResponseInterrupted,
)
from ...core.model.duplex.session import DuplexSession
from .speech_streams import (
    _AUDIO_FRAME_BYTES,
    _IO_TIMEOUT,
    _SESSION_SECONDS,
    _close_asr_socket,
    _log_provider_error,
    _race,
    _receive_asr_message,
    _send_asr_error,
)

MicrophoneSink = Callable[[AudioInput | Interrupt], Awaitable[None]]


class DuplexVoice:
    """Bind to DuplexOptions(on_open=voice.open, emit=voice.emit).

    The server owns model selection, authorization, usage and task execution.
    A browser can supply microphone samples and interrupt playback only.
    """

    def __init__(self, socket: WebSocket) -> None:
        self._socket = socket
        self._sink: MicrophoneSink | None = None

    async def _send(self, frame: dict[str, Any]) -> None:
        await asyncio.wait_for(self._socket.send_json(frame), _IO_TIMEOUT)

    async def open(self, session: DuplexSession) -> None:
        session.on_interrupt = self.emit
        await self.start(session.send)

    async def start(self, sink: MicrophoneSink) -> None:
        """Install a per-call receiver before permitting microphone input."""
        self._sink = sink
        await self._send({"type": "session_started"})

    async def emit(self, event: OutputEvent) -> None:
        # Never forward raw model events, reasoning, tool data, or credentials.
        if isinstance(event, ResponseInterrupted):
            await self._send({"type": "interrupted", "response_id": event.response_id})
        elif isinstance(event, AudioDelta):
            rate = event.sample_rate
            width = {"pcm": 2, "pcm_s16le": 2, "pcm_f32le": 4}.get(event.format)
            if (
                not width
                or not rate
                or not 8000 <= rate <= 48000
                or len(event.data) % width
            ):
                raise ValueError("Expected aligned mono PCM with a sample rate")
            for start in range(0, len(event.data), _AUDIO_FRAME_BYTES):
                await self._send(
                    {
                        "type": "audio_delta",
                        "response_id": event.response_id,
                        "sample_rate": rate,
                        "format": event.format,
                        "data": base64.b64encode(
                            event.data[start : start + _AUDIO_FRAME_BYTES]
                        ).decode("ascii"),
                    }
                )

    async def receive(self) -> None:
        samples = 0
        while True:
            message = await _receive_asr_message(self._socket)
            if message["type"] == "websocket.disconnect":
                raise WebSocketDisconnect()
            if self._sink is None:
                raise ValueError("Audio before session start")
            data = message.get("bytes")
            if data is None:
                if message.get("text") != "interrupt":
                    raise ValueError("Unexpected voice command")
                await self._sink(Interrupt("user_speech"))
                continue
            if not data or len(data) > _AUDIO_FRAME_BYTES or len(data) % 2:
                raise ValueError("Invalid PCM frame")
            if samples + len(data) // 2 > _SESSION_SECONDS * 16000:
                raise TimeoutError
            await self._sink(AudioInput(str(samples), data, 16000, samples // 16))
            samples += len(data) // 2


VoiceHandler = Callable[[int, DuplexVoice], Coroutine[Any, Any, None]]


async def run_duplex_voice(
    socket: WebSocket, user_id: int, handler: VoiceHandler
) -> None:
    channel = DuplexVoice(socket)
    try:
        async with asyncio.timeout(_SESSION_SECONDS):
            await _race(channel.receive(), handler(user_id, channel))
            await asyncio.wait_for(
                socket.send_json({"type": "session_finished"}), _IO_TIMEOUT
            )
    except WebSocketDisconnect:
        return
    except TimeoutError:
        await _send_asr_error(
            socket, "session_timeout", "Speech session timed out", 4008
        )
    except Exception as exc:
        _log_provider_error(None, exc)
        await _send_asr_error(socket, "voice_unavailable", "Voice call failed", 1011)
    finally:
        await _close_asr_socket(socket)
