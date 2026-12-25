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

## Desktop previews

For automatic selection, pass a vision-capable native adapter as
`AgentService(..., desktop_duplex_model=native)` or expose it on the selected
chat model as `desktop_duplex_model`. The service argument takes precedence.
The authorized `computer` tool must also expose a zero-argument
`desktop_frames()` method returning a fresh async generator. For example,
a tool backed by a relay environment can return `self.environment.frames()`
directly. Each frame provides JPEG bytes in `data`, a `mime_type` and a
subscription-relative `timestamp_ms`. The tool owns authorization and must
end the stream when sharing stops.

ReAct (including the ReAct child of Auto) checks that the tool is visible
in the initial request. Ordinary chat streaming alone never opens a preview.
Explicit duplex configuration takes precedence over automatic selection.

Previews start after the first native input or output. Only the latest unread
preview is retained, including while a tool runs. Previews have no durable
frame ID and are excluded from checkpoints. Tool results still travel through
the normal tool protocol. Closing the session closes the generator.

A fresh task can fall back to chat if the native connection fails before
the model consumes input or emits output. Once started, a provider error or
loss of the preview stream ends the session. Resume preserves the saved
execution mode and requires the host to supply the native adapter again for
native tasks.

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
