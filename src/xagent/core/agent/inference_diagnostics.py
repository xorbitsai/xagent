"""Local diagnostics. Do not copy provider payloads or task IDs into logs."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from contextvars import ContextVar, Token
from typing import Any
from uuid import uuid4

from ...config import get_inference_diagnostics_enabled

logger = logging.getLogger(__name__)
_Run = tuple[str, float]
_run: ContextVar[_Run | None] = ContextVar("inference_run", default=None)
_prefix: ContextVar[tuple[str, str, int | None] | None] = ContextVar(
    "inference_prefix", default=None
)


def start_run() -> Token[_Run | None]:
    return _run.set(
        (uuid4().hex, time.perf_counter())
        if get_inference_diagnostics_enabled()
        else None
    )


def finish_run(token: Token[_Run | None]) -> None:
    try:
        run = _run.get()
        if run:
            Sample("run", run).finish(status="finished")
    finally:
        _run.reset(token)


def run_id() -> str | None:
    run = _run.get()
    return run[0] if run else None


def start(stage: str) -> Sample | None:
    run = _run.get()
    return Sample(stage, run) if run else None


def cache_hint(
    phase: str, status: str, http_status: int | None, duration_ms: float | None = None
) -> None:
    current = run_id()
    if current is None:
        return
    try:
        fields: dict[str, Any] = dict(
            stage="cache_hint", run_id=current, phase=phase, status=status
        )
        if http_status is not None:
            fields["http_status"] = http_status
        if duration_ms is not None:
            fields["duration_ms"] = round(duration_ms, 3)
        logger.info("agent_inference %s", json.dumps(fields))
    except Exception:
        logger.debug("Skipped cache hint diagnostics")


def note_prefix(observation: dict[str, Any]) -> None:
    # Scoped to the current coroutine, including concurrent DAG branches.
    current = run_id()
    if current:
        _prefix.set(
            (
                current,
                observation["change"],
                observation.get("first_changed_message_index"),
            )
        )


class Sample:
    def __init__(self, stage: str, run: _Run) -> None:
        self.started = run[1] if stage == "run" else time.perf_counter()
        self.fields: dict[str, Any] = {
            "run_id": run[0],
            "stage": stage,
            "start_ms": round((self.started - run[1]) * 1000, 3),
        }
        self.done = False
        if stage == "llm":
            prefix = _prefix.get()
            _prefix.set(None)
            if prefix and prefix[0] == run[0]:
                self.fields["prefix_change"] = prefix[1]
                index = prefix[2]
                if index is not None:
                    self.fields["first_changed_message_index"] = index

    def observe_id(self, raw: Any) -> None:
        if "inference_id" in self.fields:
            return
        try:
            value = raw.get("id") if isinstance(raw, dict) else getattr(raw, "id", None)
        except Exception:
            # A provider property must never interrupt the stream.
            return
        if isinstance(value, str) and 0 < len(value) <= 512:
            self.fields["inference_id"] = hashlib.sha256(
                value.encode(errors="replace")
            ).hexdigest()[:32]

    def first_delta(self) -> None:
        if "first_delta_ms" not in self.fields:
            self.fields["first_delta_ms"] = round(
                (time.perf_counter() - self.started) * 1000, 3
            )

    def finish(self, response: Any = None, *, status: str = "ok") -> None:
        if self.done:
            return
        self.done = True
        try:
            self.fields.update(
                status=status,
                duration_ms=round((time.perf_counter() - self.started) * 1000, 3),
            )
            if self.fields["stage"] == "llm" and isinstance(response, dict):
                raw = response.get("raw") or response
                self.observe_id(raw)
                usage = response.get("usage") or (
                    raw.get("usage") if isinstance(raw, dict) else None
                )
                if isinstance(usage, dict):
                    details = usage.get("prompt_tokens_details")
                    cached = usage.get(
                        "cached_input_tokens", usage.get("prompt_cache_hit_tokens")
                    )
                    if (
                        isinstance(details, dict)
                        and details.get("cached_tokens") is not None
                    ):
                        cached = details["cached_tokens"]
                    for key, value in (
                        (
                            "input_tokens",
                            usage.get("prompt_tokens", usage.get("input_tokens")),
                        ),
                        (
                            "output_tokens",
                            usage.get("completion_tokens", usage.get("output_tokens")),
                        ),
                        ("cached_tokens", cached),
                    ):
                        if type(value) is int and value >= 0:
                            self.fields[key] = value
            logger.info("agent_inference %s", json.dumps(self.fields, allow_nan=False))
        except Exception:
            logger.debug("Skipped inference diagnostics")
