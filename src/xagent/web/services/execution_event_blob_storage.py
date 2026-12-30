"""Task-local execution content. Writers hold the task lock through commit."""

from __future__ import annotations

from typing import Any, cast

from sqlalchemy import select, tuple_
from sqlalchemy.orm import Session

from ..models.task_execution_event import TaskExecutionBlob as Blob
from .trace_message_storage import (
    BlobCandidate,
    CheckpointMessageDecodeError,
    PreparedCheckpoint,
    TraceBlobLookup,
    _collect_trace_blob_refs,
    _decode_trace_event_data,
    canonical_json_hash,
    chunks,
)

Ref = tuple[str, str]


def _load(
    db: Session, task_id: int, refs: set[Ref], *, sizes: bool = False
) -> dict[Ref, Any]:
    """Read only referenced rows, staying below SQLite's bind limit."""
    found = {}
    for page in chunks(sorted(refs), 400):
        rows = db.execute(
            select(
                Blob.kind,
                Blob.content_hash,
                Blob.payload_bytes if sizes else Blob.payload,
            ).where(
                Blob.task_id == task_id, tuple_(Blob.kind, Blob.content_hash).in_(page)
            )
        )
        found.update({(kind, digest): value for kind, digest, value in rows})
    return found


def store_blobs(
    db: Session, task_id: int, candidates: dict[Ref, BlobCandidate]
) -> None:
    """The task's append lock serializes the lookup and insert with other writers."""
    existing = _load(db, task_id, set(candidates), sizes=True)
    rows = []
    for (kind, digest), candidate in candidates.items():
        if (kind, digest) in existing:
            if existing[kind, digest] != candidate.payload_bytes:
                raise ValueError("Execution blob size mismatch")
            continue
        value = candidate.data
        rows.append(
            dict(
                task_id=task_id,
                kind=kind,
                content_hash=digest,
                payload=value,
                payload_bytes=candidate.payload_bytes,
            )
        )
    if rows:
        db.execute(Blob.__table__.insert(), rows)


def store_checkpoint(db: Session, task_id: int, prepared: PreparedCheckpoint) -> None:
    candidates = dict(prepared.blobs)
    candidates.update(
        {("message", digest): value for digest, value in prepared.messages.items()}
    )
    store_blobs(db, task_id, candidates)


def decode_checkpoint(
    db: Session, task_id: int, data: dict[str, Any]
) -> dict[str, Any]:
    """Always supply a lookup so the shared codec cannot fall back to Trace rows."""
    values = _load(db, task_id, checkpoint_refs(data))
    lookup = TraceBlobLookup(
        {
            digest: value
            for (kind, digest), value in values.items()
            if kind == "message"
        },
        values,
    )
    return cast(
        dict[str, Any],
        _decode_trace_event_data(
            db, task_id=task_id, data=data, lookup=lookup, verify_blob_hashes=True
        ),
    )


def store_llm_fields(
    db: Session, task_id: int, data: dict[str, Any], preview: dict[str, Any]
) -> dict[str, list[str]]:
    """Keep the bounded display projection inline and archive changed fields losslessly.

    Lists are split by message/tool so appending a turn reuses the prior prefix.
    A scalar gets its own one-element sequence. The kind identifies its shape.
    """
    from .trace_message_storage import (
        canonical_json_bytes,
        canonical_json_hash_from_bytes,
    )

    refs: dict[str, list[str]] = {}
    candidates = {}
    for key, value in data.items():
        if key in preview and value == preview[key]:
            continue
        many = isinstance(value, list)
        kind = "llm.list" if many else "llm.value"
        hashes = refs[f"{kind}:{key}"] = []
        for item in value if many else [value]:
            encoded = canonical_json_bytes(item)
            digest = canonical_json_hash_from_bytes(encoded)
            hashes.append(digest)
            candidates[kind, digest] = BlobCandidate(item, len(encoded))
    store_blobs(db, task_id, candidates)
    return refs


def load_llm_data(db: Session, task_id: int, payload: dict[str, Any]) -> dict[str, Any]:
    """Restore full diagnostic data without exposing it to ordinary display readers."""
    data = dict(payload["data"])
    refs = payload.get("llm_refs", {})
    values = _load(
        db,
        task_id,
        {
            (field.split(":", 1)[0], digest)
            for field, hashes in refs.items()
            for digest in hashes
        },
    )
    for field, hashes in refs.items():
        kind, key = field.split(":", 1)
        items = []
        for digest in hashes:
            if (kind, digest) not in values or canonical_json_hash(
                values[kind, digest]
            ) != digest:
                raise CheckpointMessageDecodeError("Missing or corrupt LLM blob")
            items.append(values[kind, digest])
        data[key] = items if kind == "llm.list" else items[0]
    return data


def checkpoint_refs(data: dict[str, Any]) -> set[Ref]:
    """References in a checkpoint never include the separate LLM archive."""
    messages, refs = _collect_trace_blob_refs(data)
    refs.update(("message", digest) for digest in messages)
    return refs


def prune_checkpoint_bodies(
    db: Session, task_id: int, stale_trace_ids: list[int], limit: int
) -> None:
    """Retire only unprotected compatibility candidates also stale in event order.

    Trace timestamps can disagree with append order. Rank by sequence per
    scope/run/execution and preserve the newest window in *both* orders.
    Keep event identities for input_applied and summary anchors. The caller
    commits this maintenance transaction separately from the successful save.
    """
    from sqlalchemy import delete

    from ...core.agent.checkpoint import checkpoint_execution_id
    from ..models.task import TraceEvent
    from ..models.task_execution_event import TaskExecutionEvent as Event
    from .task_execution_event_store import lock_task_execution_events_no_commit

    lock_task_execution_events_no_commit(db, task_id)
    stale: set[str] = set()
    for page in chunks(stale_trace_ids, 400):
        stale.update(
            db.scalars(
                select(TraceEvent.event_id).where(
                    TraceEvent.task_id == task_id, TraceEvent.id.in_(page)
                )
            )
        )
    # A blob may be shared with a different run or a delegated child. Walk
    # reference manifests only, without loading the referenced messages.
    live: set[Ref] = set()
    retired: set[Ref] = set()
    counts: dict[tuple[str, str | None, str], int] = {}
    query = (
        select(Event)
        .where(
            Event.task_id == task_id,
            Event.kind == "recovery_state",
            Event.payload["checkpoint_encoding"].as_string().is_not(None),
        )
        .order_by(Event.sequence.desc())
        .execution_options(yield_per=100)
    )
    for event in db.scalars(query):
        envelope = cast(dict[str, Any], event.payload)
        if envelope["checkpoint_encoding"] != "refs-v1":
            # Another writer owns this format. Do not guess its live set.
            raise ValueError("Unknown checkpoint encoding during pruning")
        data = envelope["data"]
        partition = (
            str(event.scope_id),
            cast(str | None, event.run_id),
            checkpoint_execution_id(data),
        )
        counts[partition] = counts.get(partition, 0) + 1
        refs = checkpoint_refs(data)
        if counts[partition] <= limit or envelope["protocol_event_id"] not in stale:
            live.update(refs)
            continue
        retired.update(refs)
        cast(Any, event).payload = {
            "protocol_event_id": envelope["protocol_event_id"],
            "checkpoint_pruned": True,
            "original_hash": canonical_json_hash(envelope),
        }
    db.flush()
    for batch in chunks(sorted(retired - live), 400):
        db.execute(
            delete(Blob)
            .where(
                Blob.task_id == task_id, tuple_(Blob.kind, Blob.content_hash).in_(batch)
            )
            .execution_options(synchronize_session=False)
        )
