"""Local voice transport demo. Never install these operator credentials in a shared deployment."""

import asyncio
import os
from contextlib import AsyncExitStack, aclosing
from uuid import uuid4

from xagent.core.model.asr.base import BaseASR
from xagent.core.model.asr.elevenlabs import ElevenLabsASR
from xagent.core.model.chat.basic.base import BaseLLM
from xagent.core.model.chat.basic.deepseek import DeepSeekLLM
from xagent.core.model.duplex.events import (
    AudioDelta,
    AudioInput,
    Interrupt,
    ResponseInterrupted,
)
from xagent.core.model.tts.base import BaseTTS
from xagent.core.model.tts.elevenlabs import ElevenLabsTTS
from xagent.web.services.duplex_voice import DuplexVoice


async def simulate(
    voice: DuplexVoice, asr: BaseASR, llm: BaseLLM, tts: BaseTTS
) -> None:
    """Keep recognition live while an ordinary chat model and TTS answer."""
    history = [
        {
            "role": "system",
            "content": "Give short conversational replies suitable for speech.",
        }
    ]
    response_id = ""
    active: asyncio.Task[None] | None = None

    async def answer(turn: str) -> None:
        result = await llm.chat(messages=list(history), max_tokens=256)
        text = result if isinstance(result, str) else result["content"]
        if not text:
            return
        carry = b""
        async with aclosing(
            tts.synthesize_stream(text=text, format="pcm", sample_rate=24000)
        ) as chunks:
            async for chunk in chunks:
                data = carry + chunk.audio
                size = len(data) - len(data) % 2
                carry = data[size:]
                await voice.emit(
                    AudioDelta(turn, data[:size], chunk.sample_rate, chunk.format)
                )
        if carry:
            raise ValueError("Incomplete PCM sample")
        history.append({"role": "assistant", "content": text})

    async def interrupt() -> None:
        nonlocal active
        if active is None:
            return
        task, active = active, None
        interrupted_id = response_id
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await voice.emit(ResponseInterrupted(interrupted_id))

    async with await asr.open_stream(format="pcm", sample_rate=16000, vad=True) as live:

        async def receive(event: AudioInput | Interrupt) -> None:
            if isinstance(event, Interrupt):
                await interrupt()
            else:
                await live.send_audio(event.data)

        async with asyncio.TaskGroup() as group:
            async for event in live:
                if event.type == "session_started":
                    await voice.start(receive)
                elif event.text.strip():
                    await interrupt()
                    if event.type == "final":
                        history.append({"role": "user", "content": event.text})
                        response_id = uuid4().hex
                        active = group.create_task(answer(response_id))


async def demo(user_id: int, voice: DuplexVoice) -> None:
    if user_id != int(os.environ["DUPLEX_DEMO_USER_ID"]):
        raise PermissionError
    async with AsyncExitStack() as stack:
        asr = ElevenLabsASR(
            model="scribe_v2_realtime", api_key=os.environ["ELEVENLABS_API_KEY"]
        )
        stack.push_async_callback(asr.aclose)
        tts = ElevenLabsTTS(
            model="eleven_flash_v2_5", api_key=os.environ["ELEVENLABS_API_KEY"]
        )
        stack.push_async_callback(tts.aclose)
        llm = DeepSeekLLM(api_key=os.environ["DEEPSEEK_API_KEY"])
        stack.push_async_callback(llm.close)
        await simulate(voice, asr, llm, tts)


def create_app():
    from xagent.web.app import app

    app.state.duplex_voice = demo
    return app
