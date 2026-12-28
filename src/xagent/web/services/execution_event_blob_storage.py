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
    messages, refs = _collect_trace_blob_refs(data)
    refs.update(("message", digest) for digest in messages)
    values = _load(db, task_id, refs)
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
