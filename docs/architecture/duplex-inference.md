# Duplex inference in ReAct

The opt-in path reuses the existing ReAct loop and tool executor. The default
remains off. For a direct Core execution with a normal
chat provider, construct the pattern with `ReActPattern(use_duplex_loop=True)`.
The same flag on `AgentExecutionConfig` applies to the direct ReAct pattern.

## Connecting a model

```python
from xagent.core.agent import ReActPattern
from xagent.core.agent.pattern.react.duplex import DuplexOptions

pattern = ReActPattern(
    use_duplex_loop=True,
    tool_max_concurrency=3,
    duplex_options=DuplexOptions(
        model=duplex_model,
        emit=consume_media,
        on_open=attach_session,
    ),
)
result = await pattern.run(context=context, tools=tools, llm=chat_model)
```

The host still supplies its regular chat model for prompt preparation, routing
and auxiliary ReAct calls such as protocol repair. Leave `model` unset to run
normal chat inference. No native service or credentials are bundled. The
executable mock in `tests/core/agent/test_react_duplex.py` exercises a tool,
new input during execution, and the result on a single model stream.

- A native adapter implements `DuplexModel.stream(inputs, config)` as an async
  generator. Initialize from the prepared history and instructions once. The
  first and subsequent `Generate` events contain the current prepared request,
  including allowed tools. Treat it as a snapshot, not additional messages.
- The host's async `on_open` callback attaches the session and returns promptly.
  A producer can then await `session.send(event)`. Supply stable input IDs and
  session-relative monotonic timestamps. Audio is mono S16LE PCM. Image frames
  are ephemeral previews and grant no desktop action authority.
- Use the runner's normal admission path for durable user messages. An adapter
  receiving direct media or text must return a final `InputTranscript` with
  the same input ID to include it in history. Deltas, external notifications
  and raw media are transient. The host owns access control for the optional
  media sink. It receives live model output before a final answer is committed.
- A continuous provider can emit consecutive actions before any result arrives.
  Use a complete `ToolCall` for a standalone action,
  or a `ResponseCompleted` carrying the entire chat envelope for a batch. Do
  not emit both for the same action. Use session-unique IDs. Include the full
  text in the decision. The reader delivers media concurrently, but only
  ReAct commits decisions and advances tool checkpoints.
- Report incremental `Usage` before the decision or supply the aggregate in the
  response. The aggregate takes precedence. ReAct charges native usage once.
  The chat provider continues to own ordinary chat metering.
- On interruption emit `ResponseInterrupted` and tag late events with the same
  response ID, including tool calls. Close provider resources in a finally
  block. Task cancellation uses the normal runtime stop path. A blocked input
  producer waits for capacity. Overflow of the bounded decision channel fails
  the stream rather than silently dropping a tool call.

## Live tool scheduling

A native model can dispatch standalone `ToolCall` events for advertised work
tools while other calls run. This path ignores the chat batch switch
`tool_parallel_enabled` and requires no `concurrency_safe` declaration.
Tools sharing a resource must coordinate access themselves. Set
`tool_max_concurrency=1` to serialize calls. Otherwise, a free slot can be
reused immediately up to the configured limit. Each
additional action consumes one iteration. An adapter needing a result before
its next action must wait for the corresponding `ToolResult.call_id`.

ReAct keeps the calls in issue order in one assistant message. It checkpoints
each result in completion order before forwarding it. If B finishes before A,
the model can use B to issue C while A runs. A checkpoint taken after B only
has A pending. The model receives no extra `Generate` between these actions.

Control calls and final responses wait for outstanding work. Forced answer
turns and complete chat envelopes use the existing scheduler. Interrupting a
run cancels its active tools and reader.

Before dispatch, ReAct checkpoints the invocation in the existing tool ledger.
A planned call with no dispatch record can run on resume. A confirmed result is
reused. If an invocation may have started and its outcome is unknown, only a
tool declared `concurrency_safe` can be retried automatically. Otherwise the
run returns `interrupted` with the tool name and call ID. The host must verify
the effect before retrying. Resuming the same unresolved checkpoint alone
does not authorize a retry.

## Ordinary chat and recovery

The chat adapter uses a fresh generator per prepared request, preserving
the existing streaming callbacks, preemption, retries and tool batch order.
An optional `utterance` and `asr` transcribe one complete input before the
loop. Supplying `tts` and `emit` synthesizes the completed text answer.
This path does not provide continuous audiovisual inference.

Only committed text, tool calls, observations and existing provider metadata
are recoverable. Checkpoints without an execution mode select legacy behavior.
A duplex checkpoint restores the duplex path even if the rollout flag changed.
The host must supply the same native or chat mode at resume. Do not resubmit
a recorded utterance on resume. Disable new duplex starts and drain existing
executions on compatible workers before rolling back to an older binary.

## Browser voice transport

The signed-in composer can use a separate, authenticated WebSocket at
`/api/models/speech/duplex/stream`. The production defaults leave the existing
ASR and TTS routes in place. Widget calls are unchanged.

A host opts in by registering an asynchronous callable on
`app.state.duplex_voice` and setting `NEXT_PUBLIC_XAGENT_DUPLEX_VOICE=1` when
building the frontend. The handler receives the authenticated numeric user ID
and one `DuplexVoice` instance. Resolve the user's authorized models, tools,
usage scope and any output policy in that handler. Only attach a provider whose
raw audio is permitted for that audience. Audio is live and precedes review of
the final text. No task ID, tools or model credentials come from this socket.
The handler owns its conversation. The browser does not separately create a
chat task, submit transcripts or synthesize task results.

Pass `DuplexOptions(model=model, on_open=voice.open, emit=voice.emit)` to the
host's direct ReAct execution. Keep the handler alive for the execution and
release its resources on cancellation. The socket rejects unauthenticated
connections and deployments without a handler. It uses the existing login
revalidation and ten-minute voice limit. A disconnect cancels the handler.

After `session_started`, send 16 kHz mono signed PCM16 little-endian binary
frames (up to 64 KiB each) or the text command `interrupt`. The browser receives
`audio_delta` messages with a response ID, sample rate, PCM format and base64
data. It supports signed PCM16 and float32 little-endian samples. An
`interrupted` event fences late audio for its response. Local voice activity
can stop playback immediately. A normal `session_finished` drains queued audio.
The browser rejects a playback backlog above 15 seconds.

### Local simulator

On a private development installation, set `DUPLEX_DEMO_USER_ID` to the local
account's numeric ID and supply `ELEVENLABS_API_KEY` and `DEEPSEEK_API_KEY` in
the backend environment. These calls use operator credentials and can incur
charges. Never deploy this demo as a shared service.

```sh
uvicorn scripts.dev_duplex_voice:create_app --factory --host 127.0.0.1 --port 8000
```

In a second terminal start the frontend from `frontend/` with
`NEXT_PUBLIC_XAGENT_DUPLEX_VOICE=1` and the normal API and WebSocket URLs.
Sign in and open the composer's voice call. Speak, then interrupt the reply.
The demo streams recognition and synthesis around a turn-based DeepSeek call.
Only the current connection retains its history. It does not simulate native
continuous inference, run tools or save an ordinary task.
