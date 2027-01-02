"""Content-free run diagnostics for local logs and runtime telemetry."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from contextlib import AbstractContextManager, nullcontext, suppress
from contextvars import ContextVar, Token
from typing import Any, NamedTuple
from uuid import uuid4

from opentelemetry import trace

from ...config import get_inference_diagnostics_enabled
from ..runtime_performance import (
    agent_tracer,
    increment_counter,
    observe_value,
    runtime_performance,
)

logger = logging.getLogger(__name__)


class _Run(NamedTuple):
    id: str
    started: float
    log: bool
    span: trace.Span | None


def _start_span(stage: str, parent: trace.Span | None = None) -> trace.Span | None:
    with suppress(Exception):
        tracer = agent_tracer()
        if tracer is not None:
            return tracer.start_span(
                "xagent." + stage,
                context=trace.set_span_in_context(parent) if parent else None,
            )
    return None


_run: ContextVar[_Run | None] = ContextVar("inference_run", default=None)
_prefix: ContextVar[tuple[str, str, int | None] | None] = ContextVar(
    "inference_prefix", default=None
)


def start_run() -> Token[_Run | None]:
    log = get_inference_diagnostics_enabled()
    span = _start_span("run")
    if not (log or span or runtime_performance.enabled):
        return _run.set(None)
    return _run.set(_Run(uuid4().hex, time.perf_counter(), log, span))


def finish_run(token: Token[_Run | None]) -> None:
    try:
        run = _run.get()
        if run:
            Sample("run", run).finish(status="finished")
    finally:
        _run.reset(token)


def run_id() -> str | None:
    run = _run.get()
    return run.id if run and run.log else None


def start(stage: str) -> Sample | None:
    run = _run.get()
    return Sample(stage, run) if run else None


def cache_hint(
    phase: str, status: str, http_status: int | None, duration_ms: float | None = None
) -> None:
    run = _run.get()
    if run is None:
        return
    if duration_ms is not None:
        labels = {"state": phase, "outcome": status}
        increment_counter("xagent.cache.hint.attempts", attributes=labels)
        observe_value(
            "xagent.cache.hint.duration", duration_ms, unit="ms", attributes=labels
        )
    if not run.log:
        return
    try:
        fields: dict[str, Any] = dict(
            stage="cache_hint", run_id=run.id, phase=phase, status=status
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
        self.started = run.started if stage == "run" else time.perf_counter()
        self.log = run.log
        self.span = run.span if stage == "run" else _start_span(stage, run.span)
        self.fields: dict[str, Any] = {
            "run_id": run.id,
            "stage": stage,
            "start_ms": round((self.started - run.started) * 1000, 3),
        }
        self.done = False
        if stage == "llm":
            prefix = _prefix.get()
            _prefix.set(None)
            if prefix and prefix[0] == run.id:
                self.fields["prefix_change"] = prefix[1]
                index = prefix[2]
                if index is not None:
                    self.fields["first_changed_message_index"] = index

    def scope(self) -> AbstractContextManager[Any]:
        # Only attach while creating the task. An empty stream can finish its
        # sample in the child and retry in another task.
        if self.span is None:
            return nullcontext()
        return trace.use_span(
            self.span, record_exception=False, set_status_on_exception=False
        )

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
            if self.log:
                logger.info(
                    "agent_inference %s", json.dumps(self.fields, allow_nan=False)
                )
        except Exception:
            logger.debug("Skipped inference diagnostics")
        finally:
            if window := self.fields.get("wait_window"):
                increment_counter(
                    "xagent.cache.tool.returns", attributes={"outcome": window}
                )
            if self.span is not None:
                with suppress(Exception):
                    if self.log and self.fields["stage"] == "run":
                        # Same random key as the local report and LLM start event.
                        self.span.set_attribute("xagent.run_id", self.fields["run_id"])
                    for key in (
                        "status",
                        "wait_window",
                        "wait_error_ms",
                        "first_delta_ms",
                        "input_tokens",
                        "cached_tokens",
                        "output_tokens",
                        "inference_id",
                    ):
                        if key in self.fields:
                            self.span.set_attribute("xagent." + key, self.fields[key])
                    if status == "error":
                        self.span.set_status(trace.StatusCode.ERROR)
                with suppress(Exception):
                    self.span.end()
