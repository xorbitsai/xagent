# Execution-event readers: stage 3.3-A

Status: reader prerequisites and source audit, based on main `90660939a`.
This document distinguishes existing facts from the readers still to be built.
Production task creation remains V1. The stage 3.3-B implementation is described
below; C covers model context and D covers display/Trace below. Production routing
is stage 3.4.

## Scope and compatibility

This stage inventories the actual consumers and event payloads, adds bounded
pagination, and records an event coordinate for the existing root transcript
summary watermark. It does not implement the four readers, convert existing
tasks, create an ID mapping table, or remove compatibility writes. No database
schema changes. V1, public protocol shapes, and existing `payload.data` remain
unchanged. The stable release reference is `v0.8.1`; the integration baseline
above also includes the subsequently merged stage 3.2 writers.

Events are the source for conversation/execution content. Task ownership,
permissions, file authorization, command delivery, and interaction CAS retain
their existing business tables. A V2 reader must not silently recover missing
content by reading legacy chat/Trace/checkpoint rows.

## Actual reader inventory

Paths below are relative to `src/xagent/`. Listed functions and query sites
are source evidence, not claims that a V2 branch already exists.

| Surface | Current entry/consumer | Current content source | V2 requirement / next stage |
| --- | --- | --- | --- |
| WebSocket live | `web/services/task_event_trace_handler.py`, outbound handler in `task_execution.py` | Runtime notifications after persistence; deltas are ephemeral | Share durable event conversion with replay; retain stream identity (D) |
| WebSocket reconnect | `web/api/websocket.py` history builder | Chat rows plus Trace rows; separate max-row cache keys | Fixed event horizon, canonical message ownership, safe conversion, cache keyed by event progress and relevant business state (D) |
| Model transcript | `task_setup_snapshot.load_task_setup_snapshot_sync` → `chat_history_service.load_task_transcript_window` | Chat rows, compaction Trace, legacy watermark | Event messages and positioned summaries; preserve input exclusion, attachments, budgets (C) |
| Model execution context | Same setup → `task_execution_context_service.load_task_execution_recovery_snapshot_sync` | Tool/failure/skill Trace summaries | Event-derived context; failure represented once; reuse selected-skill business loading (C) |
| Tool-pair reconstruction candidate | `task_conversation_context_service.load_task_conversation_context_sync` | Chat + tool Trace | **Not wired into the production caller**; reuse suitable rendering rules, not its whole query pipeline (C) |
| Runner resume | `core/agent/runner.py:_load_latest_checkpoint` → `TraceCheckpointStore` → `DatabaseTraceHandler.load_latest_checkpoint` | Trace checkpoint rows and referenced blobs | State event plus later committed facts; preserve run/execution/owner fences (B) |
| Setup reconstruction | `task_setup_snapshot.load_task_reconstruction_snapshot_sync` | Trace rows and DAGExecution plan | Reconstruct equivalent inputs from events; inspect adopted DAG state, not just chat (B/C) |
| Interaction display/answer | `task_interaction_read.get_pending_interaction_question`, `task_interaction_service._resolve_read_direction_anchor` | Interaction business row plus Trace anchor, legacy question fallback | Resolve V2 state event, retain answer CAS and authorization; no V2 legacy question fallback (B/D) |
| REST V1 task snapshot | `web/api/v1/tasks.py` snapshot builder | Root Trace rows and task/interaction state | Same safe event conversion and ordering (D) |
| Conversation logs | `web/api/conversation_logs.py` list/detail builders | Chat, compaction/LLM Trace, file records | Messages, counts, activity, usage and compaction notices, not just detail text (D) |
| Monitor | `web/api/monitor.py` usage/activity queries | Root Trace events | V2 event-backed aggregation without double-counting compatibility rows; V1 retained (D) |
| Workforce/delegated detail | `web/api/workforces.py` | Trace filtered by build/source | Explicit child scope and existing authorization; avoid leaking child context into root history (D) |
| Retention/cleanup | `task_retention_purge.py`, checkpoint pruning and trace-message storage | Trace/checkpoint content and references | Verify event-referenced blobs survive compatibility cleanup; business retention still applies (B/E) |

Stage E must block legacy **content** reads across these surfaces. Continuing
to use a delivery control field is not permission to load chat text through it.
The complete removal of that control dependency belongs to stage 3.5.

## Event envelope and concrete producer contracts

All events have task-wide `sequence`, `event_id`, `scope_id`, `kind`,
`payload_version`, `payload`, occurrence/creation timestamps and nullable
run/turn/batch/attempt identities. The physical row `id` is not a task cursor.
`run_id` is not universally present: runtime writers use the current lease
when available. Recovery must check the snapshot execution identity and
business run partition; NULL does not mean “the current run”.

| Kind / family | Actual producer | Payload available to readers |
| --- | --- | --- |
| `input_accepted` | `stage_chat_message_no_commit` | Flat message: user/role/content/type/interactions/attachments/turn/delivery/source ID; acceptance run retained on handoff |
| `assistant_message` | Same writer for settlement transcript | Same flat message shape; separate from outbound events |
| Outbound messages / `final_answer_start/end/error` | `_persist_agent_outbound_event` | `data`, `protocol_event_id`; occurrence identity in metadata/envelope where supplied; no durable delta facts |
| Runtime events, including tool and LLM events | `ExecutionEventTraceAdapter` → `_save_trace_event` | `data`, `step_id`, `protocol_event_id`, `event_type`, `parent_event_id`; LLM fact complete, tool credentials redacted |
| `recovery_state` | Same adapter for readable checkpoint types | Runtime envelope; `data.snapshot` contains execution ID, context, pattern state and label; checkpoint-format/version fields remain in data |
| `input_applied` | `stage_applied_inputs_no_commit` | `turn_id` plus `recovery_event_id`; emitted alongside the state that contains that input |
| `input_delivery_changed` | `stage_delivery_fact_no_commit` | `turn_id` and status; delivery is not proof of application |
| `command_accepted` | `stage_task_command` | command ID/kind/payload/actor/target state version; request acceptance, not execution success |
| `control_state_changed` | `apply_task_control_transition` | Existing control snapshot including run/state version/status |
| `execution_settled` | Settlement, cancellation, lease recovery writers | Outer task status plus result; A2A cancellation may be outer FAILED and inner `status=cancelled` |
| `interaction_requested` | `stage_interaction_request` | interaction ID, kind/protocol/origin/request/idempotency key/expiry; current answer/slot state stays in interaction business row |
| `action_end_compact` | Runtime compaction through authoritative adapter | Summary, legacy watermark, retained context refs and compaction metadata in `data`; optional transcript event coordinate added below |

No consumer should infer the meaning of every event from a generic `content`
field. For example, `execution_settled` is not another assistant chat bubble,
and a tool's `result` is not the full context snapshot.

An actual ReAct integration regression already establishes this sequence:
`recovery_state(label=after_llm, pending_tool_calls=[...])`, then tool start,
then tool result, with the same attempt and assistant-batch identities.
That proves the saved call can be associated with its result; it does **not**
prove that every ReAct/DAG crash window is already recoverable by a new reader.

## Identity and cursor decisions

| Identity | Owner / meaning | Reader rule |
| --- | --- | --- |
| `event_id` | UUID of one durable occurrence | Store identity; never regenerate on replay |
| `sequence` | Committed position within a task | Order/filter within explicit task and scope; gaps within a scope are normal |
| `protocol_event_id` | Existing runtime/outbound protocol identity | Preserve on real-time and historical conversion; distinct from event UUID |
| `turn_id` | Accepted user-turn occurrence | Link acceptance/application/current input; do not deduplicate by text |
| `assistant_message_id` | One assistant tool-call batch | Group calls before contiguous tool results |
| `tool_attempt_id` | One execution attempt | Pair start/result, reject blind re-execution of unknown effects. A resumed tool interaction's settlement pair (`settlement_delivery`) keeps the original attempt and batch, is written by the resuming run, and supersedes the attempt's result; its start is not another call |
| `run_id`, snapshot execution ID, `scope_id` | Different lifecycle partitions | Validate together; do not substitute one for another |
| `TaskChatMessage.id` | Legacy transcript row coordinate | Remains legacy; never cast to sequence |
| `TaskInteractionRequest.resume_event_id` | Protocol identity of recovery anchor | B can resolve `payload.protocol_event_id` with task/run/execution checks; current reader still uses Trace PK |

`before_message_id` is stored in the strict internal `TaskStartPayload` and
forwarded through start consumers and setup. The same accepted command carries
`turn_id`. For create/append/channel turns with a persisted message, C can
resolve the current acceptance by turn identity and exclude it from prior
history. Empty/non-transcript and `existing` starts retain their explicit
no-cutoff semantics. Do not reinterpret or mutate old queued command payloads.

### Frozen V2 display identity (D implements this contract)

These are decisions for **new V2 tasks**, not an in-place reinterpretation of
already exposed V1 messages. V1 keeps its exact chat IDs and replay IDs. An
existing task must never switch ID namespaces during a reconnect. Migrating
previously exposed V1 history requires a separate stage 3.6 identity contract.
A does not enable a V2 endpoint or change a response today.

| Surface | V2 identity | Stability / ownership |
| --- | --- | --- |
| Conversation-log message `id` | The owning message fact's positive integer `sequence` | Task-local, scoped by the enclosing task; remains an integer. Never a chat PK or an event-table PK. Gaps are valid. Retention must not renumber retained facts. |
| User bubble | `msg-user-turn-{turn_id}` | Live acceptance and history refer to the same accepted occurrence; repeated identical text with different turns stays distinct. The accepting fact owns the log row. |
| Non-stream assistant bubble | `execution_message_{event_id}` | The owning flat `assistant_message` or visible outbound fact; no new ID on replay. |
| Stream bubble | Persisted `data.message_id` (`final_answer_…`) | Start/delta/end/error share this ID. It is **not** `stream_id`, event UUID, protocol event ID, or the tool-batch `assistant_message_id`. |
| Trace / outbound wire event `event_id` | `payload.protocol_event_id` | Preserve the original occurrence ID across live and replay; distinct stream boundary events still have distinct wire IDs. Flat message facts without a protocol event use `execution_message_{event_id}` for their synthesized replay envelope. |

The log API still lists transcript messages rather than individual stream
boundaries. A final settlement's `assistant_message` owns its integer log ID;
a stream start, delta, completion trace, or `execution_settled` does not add
another log message. Visible question outbounds already own the fact referenced
by their chat projection; that projection is not a second message. Subsequent
question/answer occurrences are not collapsed merely because their text matches.
A standalone visible outbound without a chat projection remains a live/replay
message, not a new log row; D preserves the existing log inclusion policy.

**Final stream versus settled answer:** the engine's root completion trace
stores `data.result.stream_message_id`; the companion AI trace stores the same
link. D associates that completion with the success settlement and its terminal
assistant fact within the same non-null `run_id`, root scope and settlement
interval (after the preceding `execution_settled`, through this settlement).
The single root completion's explicit stream link is the alias for that
terminal message. Display the settled answer by updating the existing stream
bubble under that same `message_id`; the assistant fact remains the log owner.
Completion/AI traces are Trace entries, not extra bubbles. A non-stream result
has no alias and uses `execution_message_{event_id}`. Live terminal notifications
carry the exact run/state-version snapshot captured by their settlement owner;
a newer task state cannot select their transcript. Pre-lease operation errors
have no execution settlement and retain their existing business-notice path.
Other streams are distinct
attempts; never merge them by text or by being the latest stream.

This association requires a unique root completion in that interval and a
matching durable stream end. Missing/ambiguous provenance is an integrity gap,
not permission to choose a similar message or assume a NULL run is current.
D must surface that condition before claiming V2 equivalence; experimental old
V2 data with insufficient provenance cannot silently use legacy rows. New V2
activation is gated by this contract. Public integer type preservation does not
claim equality with an experimental compatibility chat row's ID.

**Interrupted streams and bounded reads:** only committed start/end/error
boundaries are recoverable; deltas are ephemeral. At horizon H, a start with no
terminal boundary can restore an empty in-progress placeholder while its run
is still owned. After ownership ends it is an interrupted attempt, never a
completed answer. An error restores a failed attempt; an end restores the full
answer even if settlement is later than H. Once the matching settlement enters
a later horizon it updates that bubble rather than appending another. No partial
text can be invented on cold replay. A warm reconnect preserves text already
received and renders it alongside the interrupted label. Mutable ownership status is read separately
from H. A stream without a matching completion link never suppresses a terminal
message. D tests live/reconnect reconciliation using these exact rules.

```text
sequence  kind                    stable identity / presentation
   10     input_accepted          turn T -> msg-user-turn-T; log id 10
   11     final_answer_start      message_id S -> one provisional bubble
          delta (not stored)      S -> update that live bubble
   12     final_answer_end        S -> full answer available on replay
   13     task_completion         explicit stream_message_id S; Trace only
   14     assistant_message       same run/settlement interval -> update S;
                                  log id 14, not another bubble
   15     execution_settled       closes interval; no bubble
```

The exact numeric IDs above are examples; UUIDs and turn IDs are never parsed
into sequence numbers. Before settlement a stream has no transcript log ID.
D's converter must use the same ownership rules for live and historical input;
this table is its acceptance contract, not a claim that conversion is installed.

## Fixed committed horizon (implemented in A)

`load_task_execution_events(..., after_sequence=A, through_sequence=H)` reads
`A < sequence <= H`, within task and scope, in sequence order. The optional
bound defaults to `None`, preserving existing live-tail behavior and page-size
validation (1–100). H=0 produces an empty history. Reaching/passing H produces
an empty page. The caller obtains a committed H once and carries it over every
page; the query does not acquire ownership or secretly recapture H.

The caller must use an appropriately fresh scalar query/transaction for H,
not a stale ORM identity-map attribute. A history query returns stored rows;
existing authorization remains at the service boundary. A session with its own
uncommitted writes must not use this function to publish “committed” history.
State/permission consistency and reconnection subscription handoff remain
consumer responsibilities. The cursor bounds append-only history, not a
snapshot of mutable task/interaction business tables or concurrent deletion.

```text
Task sequence:      1 root   2 child   3 root | 4 root (later commit)
Captured H:                               3 |
Root page 1:         1
Root page 2:                           3
Live tail after H:                                  4
```

## Root transcript summary coordinate (implemented in A)

For a new root `action_end_compact` with a nonblank summary and positive integer
legacy watermark, resolve the exact same-task chat row through
`execution_event_id` while writing. Add to the fact envelope, outside `data`:

```json
{
  "data": {"summary": "Earlier conversation", "watermark_message_id": 7},
  "transcript_watermark": {
    "scope_id": "root",
    "event_id": "the-original-message-fact-uuid",
    "sequence": 19
  }
}
```

Numbers and UUID text above are illustrative. Tests deliberately make row ID
and sequence differ. The coordinate names the **transcript prefix** that the
existing watermark describes. It is not proof that all tool/runtime facts
through sequence 19 were summarized. C must separately decide the coverage of
its model-history representation; it must not discard every earlier event.

The old `data` and legacy Trace projection remain unchanged. The optional
field is additive within payload version 1; its absence on older facts is
meaningful, not interpreted as zero. No old event is rewritten. Replay reuses
the original optional coordinate (or its original absence), even after the
chat projection is gone. Existing idempotency validation still rejects a
changed source payload.

A first write whose claimed valid watermark has no same-task root fact fails
and rolls back rather than committing an invented position. Missing/invalid
watermarks or blank/no summaries produce no coordinate. Child compactions do
not inherit a root coordinate. V1 never enters this new path.

The lookup is intentionally a **transitional writer** dependency. C must carry
an event-native coverage coordinate through model setup and compaction before
stage 3.5 removes the old projection. This patch makes current summary facts
positionable without old content at read time; it does not complete C's native
context pipeline or promise every older V2 summary is usable.

## Remaining reader obligations, not hidden writer completeness claims

| ID | Finding and disposition | Required evidence before that step completes |
| --- | --- | --- |
| B1 | State and tool result facts exist; resume still loads old checkpoint and blindly repeating an existing attempt is blocked | B must reuse committed result, stop on result unknown, and cover each supported ReAct/DAG transition with crash-window tests |
| B2 | Interaction row has protocol/execution/run anchor fields, but resolver requires Trace PK and schema still links to Trace | B replaces content lookup while retaining CAS; stage 3.5 decides removal of compatibility anchor storage |
| C1 | Existing setup snapshot has no storage-version field and still returns legacy transcript watermark | C routes from the task version and transports explicit event coverage; do not silently change integer meaning |
| C2 | Compacted-input data sufficiency is characterized below; earlier application facts and accepted-turn fingerprints survive | B/C implement event selection and reconciliation; acceptance/delivery must never be treated as application |
| D1 | The V2 message/stream/log identity contract is frozen above; live/history still use legacy conversion | D implements that contract and tests endpoint/reconnect equivalence, including fixed-H incomplete streams and final overlap |
| D2 | Full event payloads include internal snapshots/LLM data; child scope queries are separate | D retains safety gates, trace size limits, file authorization and root/child isolation |
| E1 | Compatibility data is still required by control operations/anchors | E blocks legacy content reads across four consumers; stage 3.5 separately removes remaining control-storage dependence |

## Fact sufficiency evidence completed in A

The new characterization tests use real producers and database adapters on
SQLite and PostgreSQL, then delete compatibility chat/Trace content before
examining persisted facts. They do not install a test reader as production code.

| Scenario | Producer and event-only evidence | Consequence for B/C/D |
| --- | --- | --- |
| Inject two accepted turns, then compact away the first | `AgentRunner.inject_user_message` with `TraceCheckpointStore` persists each candidate context and `input_applied` together. Each application links to the earlier recovery state's UUID; compacted state retains the ordered accepted-turn fingerprints. Restoring `ExecutionContext` from the compacted fact recognizes a retry without another write. | Scanning only the newest message list is insufficient. Use prior application facts plus accepted-turn state; do not synthesize application from acceptance. |
| Adopt a two-step DAG; first step finished, second step has a tool call | Real `DAGPattern.run` persists adopted plan/dependencies, first result, active child context/pattern state, and parent/child execution frames in `dag_after_llm`. Existing `DAGPattern.load_state` restores them without calling the planner. | Recovery needs no old DAGExecution plan or Trace body for these data. B still owns the production lookup and resume integration. |
| Crash horizons before tool start, after start, after result | Pending call's batch/attempt IDs match the later durable start and complete result. Three event prefixes distinguish not-started, result-unknown and result-available. | B must stop on unknown effects and reuse a known result; available data is not proof that the future reader already does so. |
| Same DAG inside a delegated build | Run through `ExecutionEventTraceAdapter(build_id=…)`; all facts use that scope while DAG child frames retain their execution identities. | Build scope and nested DAG frame ID are different namespaces; root queries must not absorb child facts. |
| Live unfinished/failed/completed streams and terminal settlement | Real `PatternRuntime`, outbound bridge, `TraceEventCallback` and managed finalizer preserve wire IDs, stream IDs, explicit completion link and common lease run after compatibility content deletion. Two equal user texts retain separate accepted identities. | D has the durable inputs needed for the frozen identity rules; deltas are deliberately unavailable. |

No additional producer field or database schema is needed for these characterized
paths. The accepted-turn registry is bounded by the runner's existing limit;
A does not promise unlimited fingerprint replay from that registry alone.
Append-only `input_applied` facts preserve older application evidence even after
messages or registry entries are compacted/evicted. The test covers ordinary
injection before compaction, not retroactively importing a compacted V1 snapshot
into V2. In-place conversion remains unsupported here.

This closes A's data inventory and representative sufficiency checks. It does
not certify every future recovery transition: B must still test actual cold
resume, selection/fences, concurrency and failure windows through its new reader;
C/D must test their actual consumers. Any newly demonstrated missing fact must
be fixed at its producer before activation, never by rerunning an external
effect, regenerating an adopted plan or reading legacy content as a fallback.

## Focused verification

Run on SQLite and disposable PostgreSQL:

```sh
python -m pytest tests/web/services/test_task_execution_event_store.py tests/web/services/test_execution_event_read_contract.py tests/web/services/test_task_execution_event_writer.py -q
```

Set `XAGENT_TEST_POSTGRES_URL` to a disposable local server to include PostgreSQL.
The new cases cover a later commit between pages, root/child sequence gaps,
inclusive/zero horizons, unchanged live tail, exact summary boundary,
projection-independent retry, unresolved boundary rollback, older-envelope
replay, child isolation, and unchanged V1 behavior. Existing writer cases cover
real ReAct batch persistence, recovery-state/input linkage, cancellation,
atomicity, stale attempts, and complete-fact/limited-projection behavior.

The additional cases above cover compacted-turn replay, adopted DAG/child state,
tool crash horizons, and live/settled identity data after legacy-content deletion.
Passing A's tests does not certify the not-yet-implemented four readers.


## Stage 3.3-B: event-backed recovery

For V2 tasks, `ExecutionEventTraceAdapter` reads `recovery_state` instead of
legacy Trace checkpoint content. It selects the latest state in the existing
root run/execution partition or delegated build/execution scope, bounded by the
committed task sequence. The root reader retains the existing partition-widening
policy and its recheck, including terminal unknown-tool-effect verdicts; both root
and child readers verify a bound lease again
before returning, including current terminal task status: coordinator cancellation
can retain the lease identity and can commit after the captured horizon.
A completed/failed settlement after the state prevents root
resume, including cancellations recorded as failed settlements.

Before a saved state reaches the scheduler, every pending ordinary tool attempt
is checked, including active DAG steps and Auto's selected ReAct/DAG child. Auto
state with a non-empty child but no recognized decision is rejected as corrupt;
empty pre-decision and final-answer states remain readable. A committed result is reused through
the existing ReAct result application path; no second tool invocation or tool
start/result fact is emitted. A start without a confirmed result, including an
interrupted attempt, raises `UnknownToolEffectError`. Lease-expiry recovery
settles that run as FAILED through its existing fenced transaction; it does not
leave an expired RUNNING lease for endless retries. The task error and settled
fact distinguish an unknown tool effect from a generic lease-expiry failure.
This includes pausing or
stopping V2 while a tool is in flight: cancellation does not prove that an
external side effect was rolled back, so that pending attempt cannot be resumed
automatically. The context reader may show a failure observation to the model;
that observation is not confirmation of the external outcome. V1 replay behavior
is unchanged. Manual reconciliation of unknown effects is outside this stage.
A database read failure reports unavailable (retryable); an unsupported recovery
payload reports corrupt. Unavailable lease reads report an operational degradation
for the sweep. None falls
back to legacy content. Control-message retries retain their existing occurrence
identity and outbound reconciliation path.

Interaction anchors resolve the stored protocol event ID against a root recovery
fact with the same task, run and execution. Answer authorization and interaction
CAS are unchanged. The legacy Trace FK remains identity-only compatibility
control storage until stage 3.5; it is not used to load checkpoint content.
Waiting-question fallback reads outbound facts. Lease-expiry recovery eligibility
also uses state facts. Setup reconstruction uses the adopted state as its history
presence input; the runner still owns partitioned state restoration.

The focused recovery suite exercises actual `AgentRunner.resume`, root and child
ReAct/DAG crash windows, completed/failed/waiting/unknown tool outcomes, settlement,
lease replacement during a read, interaction anchors and compacted input retries.
Deleting legacy Trace/checkpoint content does not prevent these recovery reads.
An accepted input is not applied merely because its acceptance fact exists;
application and compacted retry identity remain in the saved context.

This is a recovery boundary, not whole-task isolation certification: the model setup switch is described in C below, and UI/Trace reads await D. Compatibility writers, control fields,
production defaults, checkpoint formats, database schema and V1 remain unchanged.

## Stage 3.3-C: event-backed model context

V2 setup now reads root event facts at one captured committed horizon. The
snapshot carries the task's storage version and a separate
`conversation_event_watermark`; V1 keeps `conversation_watermark` as a chat row
ID. The background runner, manager reconstruction and compatibility hydration
entry points preserve that distinction. No schema or production-default change.

Only accepted turns with an `input_applied` fact enter prior model history.
Their position is the application sequence, so an input accepted before a
summary but applied afterward survives in the suffix. The current start's
accepted turn supplies the cutoff when available. Existing queued integer
`before_message_id` values retain their meaning through an identity-only join
on `execution_event_id`; no legacy chat content is loaded. Starts that have no
transcript cutoff keep their existing no-cutoff semantics. Root queries exclude
build scopes, recovery snapshot bodies and raw LLM request/response facts.

Ordinary tool calls pair by `tool_attempt_id` and group by
`assistant_message_id`: one assistant declaration followed by contiguous tool
observations, regardless of completion order. The recent window retains eight
calls plus the rest of the boundary batch. Results use the existing runtime
sanitization, formatting and model token-compaction pipeline instead of the old
240-character Trace preview. No tool is invoked to reconstruct history. A start
without an outcome is explicitly unknown, including its external effect; this
model observation does not relax B's refusal to resume an unknown effect.
A resumed tool interaction's settlement pair carries the original attempt and
batch: its start declares nothing new, and its outcome, committed by the
resuming run, replaces the attempt's earlier `waiting_for_user` observation in
place. Settlement facts without that identity (ledgers checkpointed before the
identity was kept) are rejected rather than paired by provider call id.
Question outbounds supply their transcript content. Failed/cancelled settlements
supply one outcome instead of a safe failure placeholder plus another summary.
Normal waiting, paused and interrupted settlements do not add a failure outcome,
including after a successful continuation.
Selected-skill loading continues through the existing business loader.

The existing newest-first budget of 16 historical image references is shared by
message attachments, tool-result references and retained summary references.
File bytes still pass through the normal authorization/materialization boundary.
V1 transcript and Trace context behavior remains unchanged.

Native summaries persist `data.model_context_watermark` with root scope,
event UUID and sequence. This is the historical prefix installed at setup,
including its tool history, rather than a reinterpreted chat ID. Compaction
passes the coordinate through without inventing a later position. Consequently
current-run facts beyond that prefix remain a conservative replay suffix; the
coordinate does not claim the summary exclusively describes that prefix.
Child contexts do not inherit its root coverage claim, and request context
cannot overwrite it. The writer validates the coordinate against the same task
and root scope without consulting chat projections.

A's older `transcript_watermark` remains transcript-only: it cannot suppress
earlier tool facts. Summaries with no coordinate cannot replace a known prefix;
the reader replays facts without regenerating the summary. Malformed required
facts or invalid coverage fail explicitly, without a legacy-content fallback.
Display/Trace conversion is described in D below; whole-task isolation remains E work.

### Follow-up: bound model-context payload loading

The reader first finds the newest root summary at the fixed committed horizon
that makes a usable coverage claim, reading summaries newest first (the first
page holds one row). The model projection itself is unchanged; only the events
it receives change:

- **Native coverage** (`model_context_watermark`, floor F): every whitelisted
  root event in `(F, H]`, plus the covered facts that suffix still projects,
  fetched by identity columns in bounded `IN` batches. These are the
  `input_accepted` rows of turns applied after F, and every start and outcome
  of a tool batch with a start or outcome after F. Batch membership comes from
  the start's `assistant_message_id`, found by `tool_attempt_id` when only the
  outcome is after F. The reader also takes the latest root skill selection at
  or before F. Rows fetched and payload bytes depend on the suffix, not on how
  much history the summary covers.
- **Legacy coverage** (`transcript_watermark` only): the same suffix, plus
  every earlier root tool and `execution_settled` fact, and the latest
  pre-floor skill selection. That coordinate covers transcript facts only, so
  this part stays unbounded. Current V2 setup does not write legacy-only
  coverage; it exists only in stage-A V2 data.
- **No usable summary**: full history, as before, after one summary lookup.
  This includes a long first run, whose compactions have no coordinate yet.
  Summaries without a usable coordinate are read once more by that lookup.

Behavior change: covered facts that are not projected are no longer read, so
they are no longer validated again. That covers payload version, acceptance
shape, application anchors, older summary coordinates, tool identity, and
orphaned outcomes. Every fact the projection uses is validated in this read;
covered facts that are not projected cannot affect the output, so they are not
re-validated. Facts that are still projected keep every check. When several
facts are corrupt, the first error reported may differ.

`tests/web/services/task_event_context_reference.py` freezes the
full-history reader as an oracle. `test_task_event_context_equivalence.py`
compares both readers at every horizon and cutoff, and
`test_task_event_context_read_budget.py` checks that queries, rows and bytes
stay constant as covered history grows. The frozen oracle is removed in stage
3.7; the live comparison against a full-history projection of the same reader
stays.

Follow-up limits:

- The suffix can still grow without bound. Compactions inside one run reuse
  the floor fixed at that run's setup, so they do not shorten it, and the
  suffix read includes tool start and outcome payloads outside the
  projection's 8-call window. Bounding that suffix is separate work.
- Only client-fetched rows and bytes are bounded. Rows the database examines
  still grow with the covered prefix: the summary lookup, the skill lookup and
  the `turn_id`, `tool_attempt_id` and `assistant_message_id` `IN` lookups
  filter on non-indexed columns within the `(task_id, scope_id, sequence)`
  index range. A `(task_id, scope_id, kind, sequence)` index, or per-column
  indexes, is a conditional follow-up if measured database time exceeds its
  budget.


## Stage 3.3-D: event-backed display and Trace

New V2 tasks now use one safe event converter for live notifications and fixed-H
history. WebSocket replay, REST task steps, conversation-log messages and activity,
monitoring aggregates, and explicitly scoped delegated-agent details read execution
facts. V1 retains its existing readers and public identities; production creation
still defaults to V1. No schema change, in-place conversion, or compatibility-write
removal is part of this step.

The frozen identities above apply to both live and replayed frames. V2 envelopes
also expose `execution_sequence`, the owning fact's task-local sequence. The chat
reducer uses this coordinate to prevent an older replayed stream start/end from
replacing a newer full answer or its settled file links. Ephemeral deltas do not
carry a durable sequence and cannot append after a durable terminal frame. This
coordinate is independent of business `state_version` and transport ordering.
A stream start without an end/error restores an empty running placeholder while
its run is owned, or an explicit interrupted state after ownership ends. Completion
and companion AI traces remain timeline entries. The settlement message supplies
the final bubble, under its explicit stream alias when present. Shared-stream
reconciliation uses those same settled message facts instead of V2 `Task.output`.
It re-sends durable content to repair dropped frames, while isolating an invalid
task's display from other connected tasks. A completed interval with a stream end
requires its matching completion link; missing provenance never creates a second
answer identity.

Root views exclude child scopes. The worker inspector reads only its requested
scope after the existing task authorization checks, selects delegated occurrences
before public redaction, and retains safe failure events even when redaction
removes their source metadata. Ordinary V2 tasks expose this inspector through
`/api/chat/task/{task_id}/agent-executions/{worker_task_id}`, authorized for the
owner or an admin; workforce runs retain their existing access checks. The open
inspector refreshes an active child and stops on terminal status or close.
Business tables still own authorization, control,
interaction CAS, file records and file-byte materialization. Existing error,
checkpoint, audit-only and sensitive-tool normalization remains in the display
pipeline; recovery snapshots and raw LLM bodies are not chat content.

V2 log IDs are message sequences, counts/activity use the same message inclusion
policy, and compaction notices are ordered at their event position. Monitoring
selects V1 traces or V2 root facts once per task, excluding V2 compatibility rows.
User-scoped monitoring filters each source before the union; conversation activity
aggregates only the candidate tasks selected by the list's existing filters.
Task-level token counters remain existing business metadata. Queries page facts at
a captured horizon; total history payload loading is not claimed to be bounded
independently of lifetime history. Whole-task legacy-read isolation is stage E;
activation, removal and conversion remain stages 3.4–3.6.


## Stage 3.3-E: consumer isolation and acceptance evidence

The acceptance suite exercises V2 model setup, recovery, live/replayed display,
REST steps, conversation logs, and ordinary/workforce child inspection against
one event history. Its SQL tripwire rejects selected compatibility content:
`task_chat_messages.content/attachments/interactions`, `trace_events.data`,
`dag_executions.current_plan/skipped_steps`, `trace_message_blobs.message_data`,
and `trace_checkpoint_blobs.blob_data`. It also rejects chat-content predicates,
including aliased columns. Fresh sessions and contradictory compatibility rows
prevent an ORM identity map or matching duplicate data from hiding a dependency.
This is an acceptance-test instrument, not a production query interceptor.

Identity and control reads remain allowed: task ownership/storage version,
leases/run fences, command and delivery status, interaction CAS and checkpoint
anchors, chat/event identity joins, file authorization and bytes, and blob hashes
and sizes used to write compatibility projections. Trace `turn_id` deduplication and checkpoint kind/execution/run JSON
predicates classify old rows without fetching their content. The shared log
relationship loader may select chat content only through its explicit V1-task
subquery; monitoring permits Trace content only inside its task-joined V1 source branch.
Cached-query tests change the actual bound version to V2 and require rejection;
mixed-version aggregate tests also check that V2 compatibility rows are excluded. No business table or compatibility write is removed.


| Retained read | Entry/use | Stage 3.5 disposition |
| --- | --- | --- |
| `task_chat_messages.id`, `task_id`, `user_id`, `role`, `turn_id`, `execution_event_id`, `delivery_status` and existing identity/timestamp metadata | Delivery inspection/transition in `chat_history_service`; START/command commit reconciliation; legacy integer watermark joins in event context/writer | 3.5-A replaces V2 delivery and identity joins before 3.5-B stops these projection writes. Content always comes from the event. |
| `trace_events.id`, `event_id`, `task_id`, `build_id`, `event_type`, timestamps; `data.turn_id` identity and checkpoint-kind/execution/run JSON predicates | `trace_handlers` projection deduplication/pruning and task/interaction legacy anchor retention | 3.5-A removes the remaining compatibility-row anchor dependency; 3.5-B can then stop legacy Trace writes/pruning for V2. No selected `data` payload is allowed. |
| `trace_message_blobs.message_hash/message_bytes`; `trace_checkpoint_blobs.blob_hash/blob_kind/blob_bytes` and task IDs | Existing checkpoint codec deduplicates compatibility writes | Keep while compatibility projections are written; stop with 3.5-B. V2 recovery reads only task-local execution blobs or historical inline snapshots. |
| `tasks` owner, storage version, status/control/state version, run/runner/acquisition/lease fields, checkpoint pointers | Authorization, snapshot setup, scheduler/settlement and recovery fences | Business ownership remains authoritative; migrate only compatibility checkpoint pointers in 3.5-A. |
| `task_execution_commands` status, target run, command identity/payload and attempt/claim fields | Durable input dispatch and START/reply retry | Preserve command ownership and CAS; do not replace them with historical event state. |
| `task_interaction_requests` status/active slot, run, request/response payloads, responder/expiry and resume identity fields | Human-response validation, CAS and exact resume targeting | Request/response and CAS remain business state; remove the legacy `resume_trace_event_id` dependency before stopping compatibility writes. |
| File records/links and authorized file bytes | Upload ownership, task binding, attachment materialization and downloads | Preserve file authorization; file contents are legitimate referenced business data. |

Tests reuse real web/worker processes and the existing scripted model boundary
for create/continue/poll, WebSocket execute/reconnect, SDK/A2A replies after worker
replacement, cancellation, pause/resume, files, running input delivery, worker loss,
A2A reconnect, and workforce children. The storage-version override
and read tripwire are installed only in those test processes. Production creation
still defaults to V1. Retry and ambiguous-commit checks compare V2 accepted facts
while retaining existing delivery identities and statuses. Completed-turn output
uses the current run's assistant fact. Existing shared execute commands accept
an input fact in the same transaction as their durable command. Local existing
execution accepts the input after capturing prior history and acquiring its lease,
before calling the runtime, with the exact acquisition fence held through the
fact commit. A replaced lease or failed fact write prevents execution. Both modes
have a scheduler-level test that checks the current input is accepted exactly
once and absent from prior model history.

### Retention and failure windows

New `recovery_state` facts use `checkpoint_encoding=refs-v1`. The shared
checkpoint codec splits out messages, metadata, long system prompts and ledger
records. References resolve only in `task_execution_blobs` for the same task.
An absent encoding identifies an older inline event. Unknown formats and missing
or mismatched content fail recovery. Never fall back to the compatibility tables.

The task append lock covers blob lookup, insertion, the event, applied-input
facts and the compatibility projection in one transaction. A deployment must
install readers on all workers before writing this format. Keep V2 creation
disabled until then. Existing V2 tasks still write events even when creation
is disabled, so drain older workers before upgrading a fleet with V2 tasks.
Once references exist, rolling back to an inline-only reader is unsafe.

LLM events store the display projection under `data`. Fields changed by the
Trace size limit are recoverable through `load_llm_data` using `llm_refs`.
Lists are split per item. Unchanged fields remain inline. Task redaction and
deletion remove the blobs along with the events. Never delete a blob while
a retained fact references it.

Checkpoint history maintenance runs after the writer commits. It retires
reference bodies outside both the protected Trace window and the latest
sequence window per scope, run and execution. Pruned events retain their
identities and a digest for retry checks. Live references from any execution
of the same task protect shared content. Historical inline snapshots are
left untouched. Trace expiry by age is a separate policy.

Existing recovery tests cover committed tool outcomes before checkpoint commit,
unknown effects that must not execute again, stale leases, rejected restores,
and independent child scopes. Acceptance tests add command/input transaction
rollback, event-backed delivery retry, and poisoned-projection commit
reconciliation. Fixed-horizon paging tests verify later commits do not enter an
already captured model/display view.

### Long-history baseline and activation limit

`test_execution_event_history_baseline.py` creates 100, 1,000, and 10,000 covered
assistant messages of 8,192 ASCII bytes each, a saved summary, and one retained
answer. V1 and V2 model readers return exactly the same two messages. V2 display
returns the full history at the captured horizon. Each measurement uses separate
fresh-session passes for query/row counts, memory, and elapsed time.

Representative local results (2026-10-01):

| Database | Covered messages | V2 model queries / fetched rows | Fetched values (MiB) | Python peak (MiB) | Model time (ms) | Display peak (MiB) / time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SQLite | 100 | 5 / 104 | 0.80 | 1.72 | 1.62 | 2.77 / 5.28 |
| SQLite | 1,000 | 14 / 1,004 | 8.02 | 10.32 | 12.09 | 26.73 / 46.01 |
| SQLite | 10,000 | 104 / 10,004 | 80.23 | 96.29 | 119.22 | 266.61 / 565.76 |
| PostgreSQL | 100 | 5 / 104 | 0.80 | 1.03 | 6.64 | 2.77 / 8.75 |
| PostgreSQL | 1,000 | 14 / 1,004 | 8.03 | 9.77 | 42.05 | 26.88 / 84.33 |
| PostgreSQL | 10,000 | 104 / 10,004 | 80.31 | 97.06 | 410.14 | 268.08 / 907.02 |

V1 model reads stay at three queries/three rows (194–203 serialized bytes), about
42–44 KiB Python peak, and 0.42–1.62 ms across these cases. Fetched bytes are the
UTF-8 JSON size of fetched values, not database wire traffic. Memory is
`tracemalloc` Python allocation peak, not process RSS or database memory. Timings
are local warm measurements, not an SLO or an activation budget.

The measurements confirm the stage-C follow-up: V2 model payload reads and memory
still grow with lifetime history despite compaction. Query paging alone does not
bound total payload loading. Before broad activation, stage 3.4 must set and
validate explicit setup-memory/latency budgets or require the bounded-loading
follow-up. This step does not activate V2, migrate old tasks, remove compatibility
writes, or claim bounded history memory.

### V2 trace retention

Under the terminal task lock, trace expiry retires diagnostic payloads,
checkpoint bodies and LLM archives. It preserves event identities, conversation
messages, tool arguments and observations, summaries and business facts.
Conversation expiry removes the remaining task history.

The internal `trace_expired` event advances the cache horizon. Its sequence is
an exclusive lower bound for subsequent step queries across all scopes, even
when a new event has an older producer timestamp. Root transcript replay can
still read earlier messages. Deploy readers that honor this boundary, including
the SaaS admin trace reader, before enabling the V2 purge writer.
