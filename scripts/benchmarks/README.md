# Benchmarks

Optional benchmark launchers and their workload, observation and reporting helpers
live in this package. Run modules from the repository root with `PYTHONPATH=src:.`.

| Entry point | Purpose |
| --- | --- |
| `scripts.benchmarks.agent_cache_benchmark` | One real ReAct invoice audit, cache usage, resume and compaction |
| `scripts.benchmarks.agent_cache_concurrency_benchmark` | Concurrent audits and fixed-arrival foreground requests |
| `scripts.benchmarks.shared_worker_benchmark` | Dedicated PostgreSQL/shared-worker deployment and SDK workload |

See [the agent cache guide](../../docs/agent-cache-benchmark.md) for cache benchmark
commands, controls and interpretation. The shared-worker launcher's module
help describes its separate test deployment prerequisites and retained writes:

```bash
PYTHONPATH=src:. uv run --frozen python -m scripts.benchmarks.shared_worker_benchmark --help
```

Shared-worker workload, observation and report modules are launcher helpers.
Benchmarks consume the inference/deployment resources selected by the operator;
unit tests use fixtures and do not establish serving capacity.

## Diagnose one agent run

All three services emit local diagnostic events at INFO by default. To disable
a service's events, set its flag to `0` before starting the process. Capture a
short window of logs for analysis.

| Service | Default setting | Observations |
| --- | --- | --- |
| Xagent runner | `XAGENT_INFERENCE_DIAGNOSTICS=1` | Run, LLM and tool durations, first text or tool delta, prompt changes and provider usage |
| Cloud backend (optional) | `HOSTED_AGENT_DIAGNOSTICS=1` | Hosted chat preflight and reservation time for admitted requests with a hold |
| Xinference API, supervisor and workers | `XINFERENCE_AGENT_DIAGNOSTICS=1` | Replica probes, chat timings, cache resumes, LMCache warmups and available engine usage |

Collect lines containing `agent_inference ` from each process once. These records
contain random run IDs and hashed request identifiers. Keep the original service
logs private as they may contain sensitive data. From the Xagent repository run

```bash
python scripts/benchmarks/agent_inference_report.py xagent.log cloud.log inference.log
```

Omit unavailable files. Each JSON line describes one run. Match `run_id` to
`inference_run_id` on the LLM start trace event if tracing is enabled. Use
`start_ms` to see parallel calls. Their durations can overlap. Cloud admission
and engine timings are inside the LLM interval.

- `cache_hints` groups background updates by phase and outcome. A native
  response with `accepted` set to true or false counts as `accepted` or
  `rejected`. A missing or malformed acknowledgement counts as `unconfirmed`.
  `via_chat` means a successful native chat replaced a separate active POST.
  Timeouts and errors count per attempt, including terminal retries.
  `cache_hint_http_errors` breaks down HTTP errors by status. Include the
  logs after run completion to capture background updates. An accepted
  update does not establish a cache hit.
  `cache_hint_timed_attempts` and `cache_hint_total_ms` measure background
  callback attempts and their cumulative elapsed time, excluding `via_chat`,
  cooldown and backoff. Attempts can overlap the run. Native callbacks
  report success and failure. Legacy OpenAI-compatible callbacks return
  no acknowledgement on success, so only their exceptions are timed.
  Compute error rates only for traffic with complete reporting.
- `tool_wait_windows` and `tool_within_window_percent` score successful
  asynchronous tool returns with a live local window, even if no update
  was acknowledged. `tools[].wait_error_ms` measures actual minus expected
  return time, including time elapsed before refinement.
  `tool_wait_unscored` counts successful returns without a usable window.
  These include point-only or withdrawn estimates and overlapping calls.
  Only the last parallel tool can qualify, and it may finish before
  refinement, outlast the window before refinement or lack a trusted
  provider. Check coverage before comparing percentages. Errors, pauses
  for user input and cancelled or interrupted calls are excluded.
- `cache_resumes` counts chats linked by Xinference to an adjacent waiting
  revision. The server compares chat arrival with its retention window
  (early, within, late or untimed). Separate active updates, missing
  revisions and ambiguous IDs cannot establish this link. A tool can
  finish on time and the next chat can still arrive late.
  `resumes_with_cache_usage`, `resume_input_tokens`, `resume_cached_tokens`
  and `resume_cache_hit_percent` use the same token accounting as the
  overall hit rate. This includes ordinary prefix reuse. Estimating the
  incremental benefit of retention requires a matched control.
- `prefix_change` compares messages and tool definitions before tokenization.
  The routing snapshot only covers replicas that reported a prefix. Comparing
  `selected_resident_tokens` with `best_resident_tokens` can suggest a routing
  trade-off. Neither value measures reuse by the engine.
- `cache_hit_percent` weights observed cached tokens by input tokens, preferring
  engine usage over provider usage. Check `calls_with_cache_usage` and
  `engine_matches` against `llm_calls`. Missing usage, ambiguous IDs and
  unsupported measurements are excluded. A null percentage means no usable
  denominator. A zero percentage means measured misses.
- `engine.name` identifies the serving engine. All chat adapters share
  `actor_wait_ms` (time from entering chat dispatch to invoking the adapter),
  `actor_ms` (through completion) and, when streamed, `actor_first_delta_ms`
  (first text, reasoning or tool delta). These intervals can include scheduling,
  serialization and stream backpressure. Only native measurements populate
  `queue_ms` (vLLM), `prefill_ms` and `decode_ms` (vLLM or llama.cpp).
  llama.cpp reports its own prompt and prediction durations. Phase
  boundaries vary by backend.
- SGLang, TRT-LLM and MLX can supply cached tokens on supported paths.
  Transformers, llama.cpp, Strata and other adapters contribute the counters
  their chat responses expose. With disaggregated serving, `pd_prefill` and
  `engine` describe the two workers. Only the prefill worker's cache usage
  counts toward the hit rate because decode may count transferred KV.
- A missing match can mean a provider rewrote a response ID or a process did
  not emit a record. The report works on a bounded set of logs in memory.

Shared LMCache warmups span runs. Use a separate report for those counters.

```bash
python scripts/benchmarks/agent_inference_report.py --warmups inference.log
```

The report takes the latest cumulative snapshot per actor lifetime, even
across duplicated or reordered logs. It includes activity before the
capture began. Check `actors` for coverage. `attempts` excludes `skipped`
batches and includes `errors`. `read_us` sums background read time and
`read_bytes` measures logical page bytes returned across all tiers.
`reread_percent` measures the share of successful warmup reads followed
by a demand read of the same publication within 300 seconds. Each actor
tracks up to 4096 pages and credits only the last warmup once per page.
Pending reads and tracking evictions can lower this share. Other sessions
can use a shared page. A later read may still require disk access, so use
engine token counts to measure actual prompt reuse.

## Monitor agent cache outcomes with OpenTelemetry

For the Xagent web or execution worker, set `OTEL_EXPORTER_OTLP_ENDPOINT`
to the OTLP/HTTP collector base URL. The standard signal-specific
`OTEL_EXPORTER_OTLP_METRICS_ENDPOINT` and `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`
can also be set independently. A metrics-only URL enables only metrics.
`XAGENT_RUNTIME_TELEMETRY_ENABLED=false` disables both exports. A traces-only
worker logs `Agent trace OTLP export is enabled` and retains the warning
for unobserved V2 execution events when applicable.
Xagent sets `service.instance.id` to `hostname:pid`. Use
`XAGENT_OTEL_SERVICE_NAME` or `OTEL_SERVICE_NAME` for the service name.
Use collector-side configuration to override the instance ID.

Use Xinference's existing OTel setup (`xinference[otel]`,
`XINFERENCE_ENABLE_OTEL=true`, `XINFERENCE_OTLP_BASE_ENDPOINT`). Cache metrics
can export with diagnostics off. Disabling Xagent diagnostics also omits
the `xagent.run_id` and `inference_run_id` correlation fields.

Use rates of counter increments over the same interval. Sum across processes
before dividing. Leave results undefined when there is no denominator.

| Measurement | OTLP instruments |
| --- | --- |
| Tool return inside the predicted window | `xagent.cache.tool.returns` with `outcome=within` divided by the sum of `early`, `within` and `late`. Track `unscored` separately for coverage. |
| Notification latency and errors | `xagent.cache.hint.duration` histogram in ms and `xagent.cache.hint.attempts` by `state` and `outcome`. Legacy OpenAI-compatible successes are missing. Count `error` and `timeout` separately from a rejected hint. |
| Observed post-wait reuse | `xinference.agent.cache.cached_tokens` divided by `xinference.agent.cache.input_tokens`. Check `measured_resumes` against `resumes` under the same prefix by `window`. Only a confirmed transition with valid response usage contributes tokens. |
| Later demand for warmed pages | `xinference.agent.cache.warmup.reread_pages` divided by `read_pages` under the same prefix. Short intervals may include demand for earlier warmups. |
| Background work | `xinference.agent.cache.warmup.*` also exposes `attempts`, `skipped`, `errors`, `requested_pages`, `read_us` and `read_bytes`. |

Search for `xagent.run` spans and their `xagent.tool` and `xagent.llm` children.
When local diagnostics are enabled, match the span's random `xagent.run_id`
to the report's `run_id` or the LLM start event's `inference_run_id`.
Native chat calls to approved cache-lifecycle API roots propagate only the
W3C `traceparent` header. A proxy must forward that header for the sampled
Xinference HTTP span to share the trace. The existing Xinference sampler
still applies. No prompt text, tool arguments or task identifiers are added.
