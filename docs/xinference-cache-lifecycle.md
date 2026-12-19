# Xinference cache lifecycle

Xagent automatically uses execution-scoped cache hints when a Xinference chat
model advertises `supports_agent_cache_lifecycle: true`. Current server support
includes vLLM >= 0.32 Xavier recurrent-hybrid GPU-prefix deployments. A single
replica with this vLLM adapter requires the hybrid mode, `enable_xavier=True` and
`xavier_gpu_cache_bytes=0`; ordinary non-hybrid single-replica deployments do not
support it. Other Xavier adapters can participate when their server advertises
the capability. Older servers and other providers continue without lifecycle
hints. There is no user switch.

Each execution gets its own cache session. Ordinary and streaming calls carry
the session metadata through the existing Xinference SDK. The runtime reports
`waiting` while tools run without an active LLM call, then `active` when work
resumes. Parallel tools keep the waiting state until the last tool finishes.
Pattern completion, errors, and runner cleanup report `finished`.

### Automatic tool wait times

The web runtime and task worker refresh a local snapshot every five minutes.
They use successful calls from the last seven days, grouped by advertised tool
name across the deployment. At least 20 samples are required. Durations are
grouped in 50 ms bins. The P50 bin midpoint estimates the return time. The
lower edge of the P10 bin and the upper edge of the P95 bin form the optional
`wait_window_ms` range. The range guides soft retention and timed LMCache
warmup. The model still receives the tool result as soon as it is ready.

At startup the reader loads the newest six hours first and fills older hours
in bounded batches. At steady state each refresh reads only the newly closed
five-minute interval using the finish-time index. The cursor trails wall time
by at least 30 seconds. Very late commits can miss a slice. Expiry drops whole
hours, oldest first. The reader keeps at most one million hourly bins and
rejects a refresh above 100,000 bins per read. No new tables or writes are
required. A failed refresh keeps the last good snapshot for up to 15 minutes.
Missing, stale or out-of-range estimates fall back to ordinary waiting.

A host can explicitly enable lifecycle discovery for trusted OpenAI-compatible
base URLs. Only a positive model capability enables updates. Discovery is
cached per endpoint, model and credential for five minutes and timed out after
2.5 seconds. Tool dispatch reads only process memory.

### Optional overrides

An explicit snapshot takes precedence for one execution, including missing names.
Use the tool names advertised to the model and integer durations in milliseconds.

```python
from xagent.core.model.chat.cache_lifecycle import xinference_tool_waits

with xinference_tool_waits({"find_events": 1250}):
    result = await pattern.run(context=context, tools=tools, llm=llm)
```

Flash and ReAct use the duration when the tool is the only pending call and
the runtime is waiting on that tool alone. An override sends just the remaining
`expected_wait_ms` to the cache endpoint. The tool name, arguments and
statistics stay out of the update. Overlapping tools revert to ordinary
`waiting` with a higher revision. Heartbeats keep the original deadline.

The host decides which durations are reliable before entering the context.
Omit a tool when only a tail percentile such as P99 is available or the
data is stale. Unknown tools and values outside the integer range 0 to
299,000 retain ordinary phase updates. Xagent makes no statistics requests
during dispatch. A runtime that understands the hint can use it to time
cache retention or warmup.

### Delivery and retention

Updates run in the background through the existing guarded HTTP session and
credentials. Each HTTP request has a 2.5-second timeout to allow for the Cloud
round trip. The sender limits each callback to 3 seconds. It coalesces pending
transitions, so slow cache control cannot delay or lose a completed tool result.
Increasing revisions let Xinference ignore delayed updates. While tools wait,
the sender refreshes `waiting` every 60 seconds using the same revision, before
the server's 300-second expiry.

A failed provider enters a 30-second cooldown. Failures produce one warning per
provider/model, including the HTTP status when available, without logging URLs,
credentials or request payloads. Warning deduplication keeps up to 256 providers.
`finished` gets one additional background retry for transient failures, then
releases the callbacks. Process shutdown or persistent failure can still lose a
hint; the server's expiry provides cleanup in that case. Hints never retry model
or tool execution.

The initial server policy adjusts the eviction order of free resident KV blocks.
It gives waiting prefixes a soft retention preference; finished or expired
sessions return to normal LRU eviction without deleting reusable shared pages.
Blocks remain allocatable. This does not promise additional GPU capacity or
remove the need for recomputation under pressure. Cache hints do not replace
`cache_salt` isolation or session-affinity routing.
