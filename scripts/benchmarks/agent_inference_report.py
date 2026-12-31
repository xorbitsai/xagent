"""Join a bounded capture of Xagent, Cloud and Xinference logs by hashed ID."""

from __future__ import annotations

import argparse
import fileinput
import json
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
        for row in rows:
            if row["stage"] == "cache_hint":
                phase, status = row.get("phase"), row.get("status")
                if isinstance(phase, str) and isinstance(status, str):
                    hints[phase][status] += 1
                    if type(row.get("http_status")) is int:
                        errors[str(row["http_status"])] += 1
                continue
            if row["stage"] == "run":
                duration = row.get("duration_ms")
                continue
            if row["stage"] == "tool":
                tools.append(
                    {
                        k: row[k]
                        for k in ("duration_ms", "start_ms", "status")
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
            for stage in ("cloud", "routing", "pd_prefill", "engine"):
                matches = upstream.get((stage, key), [])
                if len(matches) == 1:
                    call[stage] = {
                        k: v
                        for k, v in matches[0].items()
                        if k not in ("stage", "inference_id")
                    }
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
        for call in calls:
            if call.get("ambiguous"):
                continue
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
        yield {
            "run_id": run_id,
            "duration_ms": duration,
            "tools": tools,
            "cache_hints": dict(hints),
            "cache_hint_http_errors": dict(errors),
            "llm_calls": len(calls),
            "engine_matches": sum("engine" in call for call in calls),
            "calls_with_cache_usage": measured,
            "measured_input_tokens": known if measured else None,
            "cached_input_tokens": hits if measured else None,
            "cache_hit_percent": round(100 * hits / known, 2) if known else None,
            "calls": calls,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", help="Local text logs in any order")
    args = parser.parse_args()
    with fileinput.input(files=args.logs, encoding="utf-8", errors="replace") as lines:
        for report in reports(lines):
            print(json.dumps(report, ensure_ascii=False))
