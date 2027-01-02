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

Native Xinference clients on the same event loop reuse the model's cache
lifecycle, session affinity and priority flags for 60 seconds. Concurrent
lookups for the same endpoint, model and credential share a successful
discovery. Each event loop keeps up to 512 entries and evicts the least
recently used entry first. Clients keep their own HTTP sessions and model
handles. After expiry, the next ordinary or streaming call checks all three
flags again, even on a reused handle. Idle clients do no polling.

Refreshes take at most 2.5 seconds or 10% of the shorter chat and first-token
timeout, whichever is less. If discovery fails, existing handles continue
without automatic hints and can retry after five seconds. New handles still
require successful discovery and skip this cooldown.

### Automatic tool wait times

Web and task worker processes check every five minutes for approved API
roots. With no approved root they skip local aggregation. A configured
coordinator still controls shared refreshes.
This includes shared combined hosts and split web processes running REST
previews inline. They group successful calls from the last seven days by
advertised tool name across the deployment. At least 20 samples are required. Durations are
grouped in 50 ms bins. The P50 bin midpoint estimates the return time. The
lower edge of the P10 bin and the upper edge of the P95 bin form the optional
`wait_window_ms` range. The range guides soft retention and timed LMCache
warmup. The model still receives the tool result as soon as it is ready.

When parallel tools are enabled (`XAGENT_TOOL_PARALLEL_ENABLED=true`), a
concurrent ReAct or Flash batch starts with an untimed `waiting` update.
When only one tool is still executing and no calls are queued, Xagent
can send one more update with that tool's remaining window. It subtracts the
time spent executing the tool from all three values, with a floor of zero.
For example, a 100–500 ms window with a 300 ms estimate becomes 0–300 ms
with a 100 ms estimate after 200 ms. Once the upper bound passes, the wait
stays untimed. This update requires a fresh automatic window and a session
using only approved native Xinference endpoints. Per-run overrides still
apply only to a single pending call.

On its first refresh the reader loads the latest closed five-minute interval first.
It also backfills up to six hours of older records per pass. At steady state
each refresh reads only the newly closed five-minute interval using the
finish-time index. The cursor trails wall time
by at least 30 seconds. Very late commits can miss a slice. Expiry drops whole
hours, oldest first. The reader keeps at most one million hourly bins and
limits each read to 100,000 bins. If a historical slice exceeds that limit
or times out, the reader skips it and continues publishing recent samples.
If a live read spans multiple intervals and exceeds the limit or returns a
database error, the reader retries in five-minute slices. It skips a slice
that still exceeds the size limit and stops at the first database error.
The next refresh resumes at that failed slice.
PostgreSQL reads have a one-second lock timeout and a five-second statement
timeout. A failed live read keeps the last good snapshot for up to 15 minutes.
Missing, stale or out-of-range estimates fall back to ordinary waiting.

### Approving destinations for deployment-wide timings

The allowlist defaults to empty. In every web and worker process, call
`set_cache_lifecycle_hosts` before accepting traffic. Supply the exact API
roots the operator approves to receive aggregate timings. For a native
Xinference server configured as `https://models.example.org`, include its
`/v1` API path in the allowlist.

With trace export enabled and an active span, Xagent forwards only the W3C
`traceparent` header as trace context on native `POST /v1/chat/completions`
requests to approved roots. Unlisted roots receive no trace context from
Xagent. The header contains no prompt, tool or task content.

```python
from xagent.core.model.chat.xinference_compat import set_cache_lifecycle_hosts

set_cache_lifecycle_hosts({"https://models.example.org/v1"})
```

Unlisted native servers still receive ordinary phase updates and explicit
per-run estimates when they support the protocol. They receive no automatic
estimate, range or extra revision when overlapping tools retract an
automatic estimate. OpenAI-compatible clients check the SDK destination against
the same allowlist. A cold chat proceeds without hints while the client
checks model support in the background. The probe times out after 2.5 seconds
and does not follow redirects.
The OpenAI-compatible client caches the capability per endpoint, model and
credential for five minutes and retries failed probes after one minute.
Tool dispatch reads only process memory.

The OpenAI-compatible client sends cache lifecycle hints only. It does
not add a session `routing_key`, so successive requests may reach different
replicas. The native Xinference client also sends the execution's routing
key when the server advertises session affinity.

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

After a tagged native chat has returned, the background sender gives the next
chat up to 100 ms to cover an `active` update. It skips the separate POST if
the chat returns a parsed reply or the first usable stream payload for the
same endpoint, model, credential, session and revision. If the chat is slow,
fails or never starts, the sender posts `active` while that revision is still
current. A newer phase ends the wait immediately.

A control POST must return a 2xx response. Redirects fail delivery without
forwarding the update. A failed provider enters a 30-second cooldown.
The process warns once per endpoint, model and credential digest. It remembers
up to 256 such combinations, so a different credential or an evicted entry
can trigger a new warning. Warnings include the HTTP status when available
and omit URLs, credentials and request payloads.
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
