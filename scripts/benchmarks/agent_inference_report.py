"""Join a bounded capture of Xagent, Cloud and Xinference logs by hashed ID."""

from __future__ import annotations

import argparse
import fileinput
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from typing import Any

Row = dict[str, Any]


def events(lines: Iterable[str]) -> Iterator[Row]:
    for line in lines:
        _, marker, payload = line.partition("agent_inference ")
        if marker:
            try:
                row, _ = json.JSONDecoder().raw_decode(payload)
            except (ValueError, RecursionError):
                continue
            if isinstance(row, dict) and isinstance(row.get("stage"), str):
                yield row


def percent(n: int, total: int) -> float | None:
    return round(100 * n / total, 2) if total else None


def warmup_report(lines: Iterable[str]) -> Row:
    """Shared LMCache pages cannot be attributed to a single agent run."""
    latest: dict[str, Row] = {}
    fields = (
        "attempts",
        "skipped",
        "errors",
        "requested_pages",
        "read_pages",
        "read_bytes",
        "read_us",
        "reread_pages",
    )
    for row in events(lines):
        actor = row.get("actor_id")
        if row["stage"] != "cache_warmup" or not isinstance(actor, str) or not actor:
            continue
        if not all(
            type(row.get(k)) is int and row[k] >= 0 for k in (*fields, "sequence")
        ):
            continue
        if not row["reread_pages"] <= row["read_pages"] <= row["requested_pages"]:
            continue
        if actor not in latest or row["sequence"] > latest[actor]["sequence"]:
            latest[actor] = row
    totals = {k: sum(row[k] for row in latest.values()) for k in fields}
    return {
        "actors": len(latest),
        **totals,
        "reread_percent": percent(totals["reread_pages"], totals["read_pages"]),
    }


def reports(lines: Iterable[str]) -> Iterator[Row]:
    """Do not attribute a duplicated request ID to an arbitrary retry."""
    runs: dict[str, list[Row]] = defaultdict(list)
    upstream: dict[tuple[str, str], list[Row]] = defaultdict(list)
    for row in events(lines):
        stage = row["stage"]
        if stage in ("run", "tool", "llm", "cache_hint"):
            if isinstance(row.get("run_id"), str):
                runs[row["run_id"]].append(row)
        else:
            key = row.get("response_id" if stage == "reply" else "inference_id")
            if isinstance(key, str):
                upstream[stage, key].append(row)

    def engine_key(row: Row) -> str | None:
        key = row.get("inference_id")
        if not isinstance(key, str):
            return None
        links = upstream.get(("reply", key), [])
        if not links:
            return key
        if len(links) == 1 and isinstance(links[0].get("inference_id"), str):
            return str(links[0]["inference_id"])
        return None

    references = Counter(
        engine_key(row)
        for run_rows in runs.values()
        for row in run_rows
        if row["stage"] == "llm"
    )
    for run_id, rows in runs.items():
        calls, tools = [], []
        duration = None
        hints: dict[str, Counter[str]] = defaultdict(Counter)
        errors: Counter[str] = Counter()
        windows: Counter[str] = Counter()
        hint_times: list[float] = []
        for row in rows:
            if row["stage"] == "cache_hint":
                phase, status = row.get("phase"), row.get("status")
                if isinstance(phase, str) and isinstance(status, str):
                    hints[phase][status] += 1
                    elapsed = row.get("duration_ms")
                    if (
                        status != "via_chat"
                        and type(elapsed) in (int, float)
                        and 0 <= elapsed < math.inf
                    ):
                        hint_times.append(elapsed)
                    if type(row.get("http_status")) is int:
                        errors[str(row["http_status"])] += 1
                continue
            if row["stage"] == "run":
                duration = row.get("duration_ms")
                continue
            if row["stage"] == "tool":
                if row.get("wait_window") in ("early", "within", "late", "unscored"):
                    windows[row["wait_window"]] += 1
                tools.append(
                    {
                        k: row[k]
                        for k in (
                            "duration_ms",
                            "start_ms",
                            "status",
                            "wait_window",
                            "wait_error_ms",
                        )
                        if k in row
                    }
                )
                continue
            call = {k: v for k, v in row.items() if k not in ("run_id", "stage")}
            calls.append(call)
            if "inference_id" not in row:
                continue
            key = engine_key(row)
            if key is None or references[key] > 1:
                call["ambiguous"] = True
                continue
            for stage in ("cloud", "routing", "pd_prefill", "engine", "cache_resume"):
                matches = upstream.get((stage, key), [])
                if len(matches) == 1:
                    call[stage] = {
                        k: v
                        for k, v in matches[0].items()
                        if k not in ("stage", "inference_id")
                    }
                elif matches and stage == "cache_resume":
                    # A duplicate lifecycle event does not invalidate engine usage.
                    call["cache_resume_ambiguous"] = True
                elif matches:
                    call["ambiguous"] = True
            resident = call.get("routing", {}).get("resident_tokens")
            replica = call.get("engine", {}).get("replica")
            if (
                isinstance(resident, dict)
                and str(replica) in resident
                and all(type(n) is int for n in resident.values())
            ):
                call["selected_resident_tokens"] = resident[str(replica)]
                call["best_resident_tokens"] = max(resident.values())

        # Cache hit ratio is token weighted, only over calls reporting both
        # counts. Engine and provider measurements describe the same request.
        known = hits = measured = 0
        resumed: Counter[str] = Counter()
        resume_known = resume_hits = resume_measured = 0
        for call in calls:
            if call.get("ambiguous"):
                continue
            window = call.get("cache_resume", {}).get("window")
            if window in ("early", "within", "late", "untimed"):
                resumed[window] += 1
            else:
                window = None
            usage = call.get("engine", {})
            if "pd_prefill" in call or usage.get("pd_role") == "decode":
                # Decode may count transferred KV as reused input. Only the
                # prefill worker can report the original prompt's cache hit.
                usage = call.get("pd_prefill", {})
            elif "cached_tokens" not in usage:
                usage = call
            prompt, cached = usage.get("input_tokens"), usage.get("cached_tokens")
            if type(prompt) is int and type(cached) is int and 0 <= cached <= prompt:
                measured += 1
                known += prompt
                hits += cached
                if window is not None:
                    resume_measured += 1
                    resume_known += prompt
                    resume_hits += cached
        unscored = windows.pop("unscored", 0)
        yield {
            "run_id": run_id,
            "duration_ms": duration,
            "tools": tools,
            "cache_hints": dict(hints),
            "cache_hint_http_errors": dict(errors),
            "cache_hint_timed_attempts": len(hint_times),
            "cache_hint_total_ms": round(sum(hint_times), 3) if hint_times else None,
            "tool_wait_windows": dict(windows),
            "tool_wait_unscored": unscored,
            "tool_within_window_percent": percent(
                windows["within"], sum(windows.values())
            ),
            "cache_resumes": dict(resumed),
            "resumes_with_cache_usage": resume_measured,
            "resume_input_tokens": resume_known if resume_measured else None,
            "resume_cached_tokens": resume_hits if resume_measured else None,
            "resume_cache_hit_percent": percent(resume_hits, resume_known),
            "llm_calls": len(calls),
            "engine_matches": sum("engine" in call for call in calls),
            "calls_with_cache_usage": measured,
            "measured_input_tokens": known if measured else None,
            "cached_input_tokens": hits if measured else None,
            "cache_hit_percent": percent(hits, known),
            "calls": calls,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--warmups",
        action="store_true",
        help="Show shared LMCache actor lifetime counters",
    )
    parser.add_argument("logs", nargs="+", help="Local text logs in any order")
    args = parser.parse_args()
    with fileinput.input(files=args.logs, encoding="utf-8", errors="replace") as lines:
        if args.warmups:
            print(json.dumps(warmup_report(lines)))
        else:
            for report in reports(lines):
                print(json.dumps(report, ensure_ascii=False))
