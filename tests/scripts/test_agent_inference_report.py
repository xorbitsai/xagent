import json

from scripts.benchmarks.agent_inference_report import reports


def test_out_of_order_stream_and_tool_reply_no_double_count():
    rows = [
        dict(stage="run", run_id="r", duration_ms=123),
        dict(
            stage="engine",
            inference_id="a",
            input_tokens=10,
            cached_tokens=5,
            replica=1,
        ),
        dict(
            stage="llm", run_id="r", inference_id="b", input_tokens=10, cached_tokens=5
        ),
        dict(
            stage="llm", run_id="r", inference_id="c", input_tokens=30, cached_tokens=0
        ),
        dict(stage="llm", run_id="r", input_tokens=80),
        dict(stage="tool", run_id="r", duration_ms=12),
        dict(stage="routing", inference_id="a", resident_tokens={"0": 9, "1": 5}),
        dict(stage="cloud", inference_id="a", admission_ms=4),
        dict(stage="reply", inference_id="a", response_id="b"),
    ]
    (report,) = reports(
        ["noise", "agent_inference {"]
        + ["INFO agent_inference " + json.dumps(row) for row in rows]
    )
    assert report["measured_input_tokens"] == 40
    assert report["cached_input_tokens"] == 5
    assert report["cache_hit_percent"] == 12.5
    assert report["duration_ms"] == 123
    assert report["tools"] == [{"duration_ms": 12}]
    assert report["calls_with_cache_usage"] == 2 and report["llm_calls"] == 3
    assert report["engine_matches"] == 1
    call = report["calls"][0]
    assert call["cloud"]["admission_ms"] == 4
    assert call["best_resident_tokens"] == 9
    assert call["selected_resident_tokens"] == 5


def test_repeated_id_and_unknown_cache_measurement():
    line = 'agent_inference {"inference_id":"a","stage":"engine","cached_tokens":0,"input_tokens":10}'
    (report,) = reports(
        [line, line, 'agent_inference {"stage":"llm","run_id":"r","inference_id":"a"}']
    )
    assert report["calls"][0]["ambiguous"]
    assert report["engine_matches"] == 0
    assert report["cache_hit_percent"] is None


def test_shared_inference_id_is_not_credited_to_two_runs():
    rows = [
        dict(stage="reply", inference_id="a", response_id="b"),
        dict(stage="engine", inference_id="a", input_tokens=10, cached_tokens=5),
        dict(stage="llm", run_id="first", inference_id="a"),
        dict(
            stage="llm",
            run_id="second",
            inference_id="b",
            input_tokens=10,
            cached_tokens=5,
        ),
    ]
    first, second = reports("agent_inference " + json.dumps(row) for row in rows)
    for report in (first, second):
        assert report["calls"][0]["ambiguous"]
        assert report["engine_matches"] == 0
        assert report["cache_hit_percent"] is None


def test_disaggregated_chat_counts_prefill_hits_once_and_excludes_imported_kv():
    rows = [
        dict(
            stage="llm",
            run_id="r",
            inference_id="a",
            input_tokens=100,
            cached_tokens=99,
        ),
        dict(
            stage="engine",
            name="TRT-LLM",
            inference_id="a",
            pd_role="decode",
            input_tokens=100,
            cached_tokens=99,
        ),
    ]
    (missing,) = reports("agent_inference " + json.dumps(row) for row in rows)
    assert missing["cache_hit_percent"] is None
    rows.append(
        dict(
            stage="pd_prefill",
            name="SGLang",
            inference_id="a",
            input_tokens=100,
            cached_tokens=25,
        )
    )
    (report,) = reports("agent_inference " + json.dumps(row) for row in rows)
    assert report["engine_matches"] == report["llm_calls"] == 1
    assert report["cache_hit_percent"] == 25
    call = report["calls"][0]
    assert call["pd_prefill"]["name"] == "SGLang"
    assert call["engine"]["cached_tokens"] == 99
