from __future__ import annotations

import json
from collections.abc import AsyncIterator

import pytest

from xagent.core.model.chat.basic.deepseek_tool_protocol import (
    adapt_deepseek_stream,
    normalize_deepseek_response,
)
from xagent.core.model.chat.tool_protocol import (
    ToolProtocolViolation,
    get_tool_protocol_error,
    tool_protocol_error_response,
)
from xagent.core.model.chat.types import ChunkType, StreamChunk


def _tool_schema(
    name: str,
    properties: dict[str, dict[str, str]],
    *,
    additional_properties: bool = True,
) -> dict[str, object]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"Call {name}.",
            "parameters": {
                "type": "object",
                "additionalProperties": additional_properties,
                "properties": properties,
            },
        },
    }


FINAL_ANSWER_TOOL = _tool_schema(
    "final_answer",
    {
        "response_language": {"type": "string"},
        "answer": {"type": "string"},
    },
    additional_properties=False,
)
WRITE_FILE_TOOL = _tool_schema(
    "write_file",
    {
        "file_path": {"type": "string"},
        "content": {"type": "string"},
    },
)
LIST_IMAGE_MODELS_TOOL = _tool_schema(
    "list_image_models",
    {},
    additional_properties=False,
)


def test_deepseek_codec_rejects_serialized_tool_call_content() -> None:
    response = {
        "type": "text",
        "content": (
            "Let me continue.\n\n"
            "<｜｜DSML｜｜tool_calls>\n"
            '<｜｜DSML｜｜invoke name="fetch_web_content">'
        ),
        "raw": {"id": "task-722-shape"},
    }

    normalized = normalize_deepseek_response(
        response,
        tools=[FINAL_ANSWER_TOOL],
    )

    error = get_tool_protocol_error(normalized)
    assert error is not None
    assert error["provider"] == "deepseek"
    assert error["code"] == "serialized_tool_call_content"
    assert normalized["tool_calls"] == []
    assert normalized["content"] == ""


def test_deepseek_codec_rejects_same_line_serialized_tool_call_content() -> None:
    response = {
        "type": "text",
        "content": "Sure: <｜｜DSML｜｜tool_calls>",
    }

    normalized = normalize_deepseek_response(
        response,
        tools=[FINAL_ANSWER_TOOL],
    )

    error = get_tool_protocol_error(normalized)
    assert error is not None
    assert error["code"] == "serialized_tool_call_content"


def test_deepseek_codec_rejects_nested_calls_marker_in_question() -> None:
    response = {
        "type": "tool_call",
        "tool_calls": [
            {
                "id": "call_question",
                "type": "function",
                "function": {
                    "name": "ask_user_question",
                    "arguments": json.dumps(
                        {
                            "message": (
                                "Should I create the tickets?\n\n"
                                '<｜DSML｜ calls><｜DSML｜ invoke name="interactions" '
                                'string="false">[{"type":"confirm","field":"approve"}]'
                            )
                        },
                        ensure_ascii=False,
                    ),
                },
            }
        ],
    }

    normalized = normalize_deepseek_response(
        response,
        tools=[_tool_schema("ask_user_question", {"message": {"type": "string"}})],
    )

    error = get_tool_protocol_error(normalized)
    assert error is not None
    assert error["code"] == "nested_serialized_tool_call"
    assert normalized["tool_calls"] == []
    assert normalized["content"] == ""


def test_deepseek_codec_rejects_nested_work_call_in_final_answer() -> None:
    response = {
        "type": "tool_call",
        "tool_calls": [
            {
                "id": "call_malformed_final",
                "type": "function",
                "function": {
                    "name": "final_answer",
                    "arguments": json.dumps(
                        {
                            "response_language": "English",
                            "answer": (
                                "I'll write the script.\n\n"
                                "<｜｜DSML｜｜tool_calls>\n"
                                '<｜｜DSML｜｜invoke name="write_file">\n'
                                '<｜｜DSML｜｜parameter name="file_path" '
                                'string="true">podcast.md'
                            ),
                            "content": "# Podcast script",
                        },
                        ensure_ascii=False,
                    ),
                },
            }
        ],
    }

    normalized = normalize_deepseek_response(
        response,
        tools=[WRITE_FILE_TOOL, FINAL_ANSWER_TOOL],
    )

    error = get_tool_protocol_error(normalized)
    assert error is not None
    assert error["code"] == "nested_serialized_tool_call"


@pytest.mark.parametrize(
    ("tool_call", "tools", "expected_code"),
    [
        (
            {"function": {"arguments": "{}"}},
            [WRITE_FILE_TOOL],
            "malformed_tool_call",
        ),
        (
            {
                "function": {
                    "name": "write_file",
                    "arguments": '{"file_path":',
                }
            },
            [WRITE_FILE_TOOL],
            "malformed_tool_arguments",
        ),
        (
            {
                "function": {
                    "name": "fetch_web_content",
                    "arguments": "{}",
                }
            },
            [WRITE_FILE_TOOL],
            "unavailable_tool_call",
        ),
        (
            {
                "function": {
                    "name": "final_answer",
                    "arguments": json.dumps(
                        {
                            "response_language": "English",
                            "answer": "Done.",
                            "content": "unexpected",
                        }
                    ),
                }
            },
            [FINAL_ANSWER_TOOL],
            "unexpected_tool_arguments",
        ),
    ],
)
def test_deepseek_codec_reports_structured_tool_violations(
    tool_call, tools, expected_code
) -> None:
    normalized = normalize_deepseek_response(
        {"type": "tool_call", "tool_calls": [tool_call]},
        tools=tools,
    )

    error = get_tool_protocol_error(normalized)
    assert error is not None
    assert error["code"] == expected_code


def test_deepseek_codec_keeps_valid_tool_call() -> None:
    response = {
        "type": "tool_call",
        "tool_calls": [
            {
                "id": "call_write",
                "type": "function",
                "function": {
                    "name": "write_file",
                    "arguments": json.dumps(
                        {"file_path": "podcast.md", "content": "script"}
                    ),
                },
            }
        ],
    }

    assert normalize_deepseek_response(response, tools=[WRITE_FILE_TOOL]) is response


@pytest.mark.parametrize("blank", ["", "   ", "\n"])
@pytest.mark.parametrize(
    ("tool_name", "tool"),
    [
        ("list_image_models", LIST_IMAGE_MODELS_TOOL),
        # A tool with declared properties skips the `additionalProperties`
        # guard entirely rather than passing trivially against an empty set.
        ("write_file", WRITE_FILE_TOOL),
    ],
)
def test_deepseek_codec_keeps_blank_arguments_for_declared_tool(
    blank: str,
    tool_name: str,
    tool: dict[str, object],
) -> None:
    response = {
        "type": "tool_call",
        "tool_calls": [
            {
                "id": "call_blank",
                "type": "function",
                "function": {"name": tool_name, "arguments": blank},
            }
        ],
    }

    assert normalize_deepseek_response(response, tools=[tool]) is response
    assert response["tool_calls"][0]["function"]["arguments"] == blank


@pytest.mark.parametrize("blank", ["", "   "])
def test_deepseek_codec_still_rejects_unavailable_tool_with_blank_arguments(
    blank: str,
) -> None:
    """Blank arguments must not become a bypass for the unavailable-tool guard."""

    normalized = normalize_deepseek_response(
        {
            "type": "tool_call",
            "tool_calls": [
                {
                    "id": "call_ghost",
                    "type": "function",
                    "function": {"name": "fetch_web_content", "arguments": blank},
                }
            ],
        },
        tools=[WRITE_FILE_TOOL],
    )

    error = get_tool_protocol_error(normalized)
    assert error is not None
    assert error["code"] == "unavailable_tool_call"


def test_deepseek_codec_repairs_complete_malformed_tool_arguments() -> None:
    response = {
        "type": "tool_call",
        "tool_calls": [
            {
                "id": "call_final",
                "type": "function",
                "function": {
                    "name": "final_answer",
                    "arguments": (
                        "{'response_language': 'English', 'answer': 'Done.',}"
                    ),
                },
            }
        ],
    }

    normalized = normalize_deepseek_response(
        response,
        tools=[FINAL_ANSWER_TOOL],
    )

    assert normalized is response
    repaired = json.loads(response["tool_calls"][0]["function"]["arguments"])
    assert repaired == {
        "response_language": "English",
        "answer": "Done.",
    }


def test_deepseek_codec_repairs_brace_inside_single_quoted_string() -> None:
    response = {
        "type": "tool_call",
        "tool_calls": [
            {
                "id": "call_write",
                "type": "function",
                "function": {
                    "name": "write_file",
                    "arguments": (
                        "{'file_path':'artifact.txt','content':'Use {value',}"
                    ),
                },
            }
        ],
    }

    normalized = normalize_deepseek_response(
        response,
        tools=[WRITE_FILE_TOOL],
    )

    assert normalized is response
    repaired = json.loads(response["tool_calls"][0]["function"]["arguments"])
    assert repaired == {
        "file_path": "artifact.txt",
        "content": "Use {value",
    }


def test_deepseek_codec_marks_non_object_repair_as_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "xagent.core.model.chat.basic.deepseek_tool_protocol.repair_json_loads",
        lambda *_args, **_kwargs: [],
    )
    normalized = normalize_deepseek_response(
        {
            "type": "tool_call",
            "tool_calls": [
                {
                    "function": {
                        "name": "write_file",
                        "arguments": "{broken}",
                    }
                }
            ],
        },
        tools=[WRITE_FILE_TOOL],
    )

    error = get_tool_protocol_error(normalized)
    assert error is not None
    assert error["code"] == "malformed_tool_arguments"
    assert error["details"]["repair_status"] == "failed_non_dict"


def test_deepseek_codec_accepts_empty_object_repair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "xagent.core.model.chat.basic.deepseek_tool_protocol.repair_json_loads",
        lambda *_args, **_kwargs: {},
    )
    response = {
        "type": "tool_call",
        "tool_calls": [
            {
                "function": {
                    "name": "ping",
                    "arguments": "{broken}",
                }
            }
        ],
    }

    normalized = normalize_deepseek_response(
        response,
        tools=[_tool_schema("ping", {}, additional_properties=False)],
    )

    assert normalized is response
    assert response["tool_calls"][0]["function"]["arguments"] == "{}"


def test_deepseek_codec_keeps_original_arguments_when_repair_is_unsafe() -> None:
    original_arguments = '{"file_path":'

    normalized = normalize_deepseek_response(
        {
            "type": "tool_call",
            "tool_calls": [
                {
                    "function": {
                        "name": "write_file",
                        "arguments": original_arguments,
                    }
                }
            ],
        },
        tools=[WRITE_FILE_TOOL],
    )

    error = get_tool_protocol_error(normalized)
    assert error is not None
    assert error["code"] == "malformed_tool_arguments"
    assert error["details"] == {
        "original_arguments_preview": original_arguments,
        "original_arguments_length": len(original_arguments),
        "original_arguments_truncated": False,
        "json_error": "Expecting value: line 1 column 14 (char 13)",
        "repair_status": "skipped_incomplete",
    }


def test_deepseek_codec_bounds_original_argument_diagnostics() -> None:
    original_arguments = '{"answer":"' + ("x" * 5000)

    normalized = normalize_deepseek_response(
        {
            "type": "tool_call",
            "tool_calls": [
                {
                    "function": {
                        "name": "final_answer",
                        "arguments": original_arguments,
                    }
                }
            ],
        },
        tools=[FINAL_ANSWER_TOOL],
    )

    error = get_tool_protocol_error(normalized)
    assert error is not None
    details = error["details"]
    assert details["original_arguments_length"] == len(original_arguments)
    assert len(details["original_arguments_preview"]) == 4096
    assert details["original_arguments_truncated"] is True


def _unavailable_call_error(name: str, arguments: object) -> tuple[dict, dict]:
    normalized = normalize_deepseek_response(
        {
            "type": "tool_call",
            "tool_calls": [
                {
                    "id": "call_ghost",
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            ],
        },
        tools=[WRITE_FILE_TOOL],
    )
    error = get_tool_protocol_error(normalized)
    assert error is not None
    assert error["code"] == "unavailable_tool_call"
    return normalized, error


@pytest.mark.parametrize(
    "arguments",
    [{"file_path": "a"}, '{"file_path": "a"}', "", "   "],
    ids=["object", "json_string", "empty_string", "blank_string"],
)
def test_unavailable_tool_call_violation_carries_the_tool_name(
    arguments: object,
) -> None:
    """Arguments that needed no repair leave nothing but the refused name."""
    normalized, error = _unavailable_call_error("fetch_web_content", arguments)

    assert error["details"] == {"tool_name": "fetch_web_content"}
    assert normalized["tool_calls"] == []


def test_unavailable_tool_call_violation_keeps_the_argument_diagnostics() -> None:
    """A repaired argument string keeps every diagnostic key byte for byte
    and only gains tool_name."""
    original = "{'file_path': 'a', 'content': 'b',}"
    try:
        json.loads(original)
    except json.JSONDecodeError as exc:
        json_error = str(exc)
    else:  # pragma: no cover - the fixture must be invalid JSON
        raise AssertionError("fixture arguments must not be valid JSON")

    normalized, error = _unavailable_call_error("fetch_web_content", original)

    assert error["details"] == {
        "original_arguments_preview": original,
        "original_arguments_length": len(original),
        "original_arguments_truncated": False,
        "json_error": json_error,
        "repair_status": "repaired",
        "tool_name": "fetch_web_content",
    }
    assert normalized["tool_calls"] == []


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("获取网页内容", "获取网页内容"),
        ("x" * 5000, "x" * 4096),
    ],
    ids=["non_ascii", "longer_than_the_preview_limit"],
)
def test_unavailable_tool_call_violation_bounds_the_tool_name(
    name: str, expected: str
) -> None:
    normalized, error = _unavailable_call_error(name, "{}")

    assert error["details"] == {"tool_name": expected}
    assert normalized["tool_calls"] == []


@pytest.mark.parametrize(
    ("tool_call", "tools", "expected_code"),
    [
        (
            {"function": {"arguments": "{}"}},
            [WRITE_FILE_TOOL],
            "malformed_tool_call",
        ),
        (
            {
                "function": {
                    "name": "write_file",
                    "arguments": json.dumps(
                        {
                            "file_path": "a.md",
                            "content": "<｜｜DSML｜｜tool_calls>",
                        },
                        ensure_ascii=False,
                    ),
                }
            },
            [WRITE_FILE_TOOL],
            "nested_serialized_tool_call",
        ),
        (
            {
                "function": {
                    "name": "final_answer",
                    "arguments": json.dumps(
                        {
                            "response_language": "English",
                            "answer": "Done.",
                            "content": "unexpected",
                        }
                    ),
                }
            },
            [FINAL_ANSWER_TOOL],
            "unexpected_tool_arguments",
        ),
    ],
)
def test_other_tool_violations_do_not_carry_a_tool_name(
    tool_call, tools, expected_code
) -> None:
    normalized = normalize_deepseek_response(
        {"type": "tool_call", "tool_calls": [tool_call]},
        tools=tools,
    )

    error = get_tool_protocol_error(normalized)
    assert error is not None
    assert error["code"] == expected_code
    assert "tool_name" not in (error.get("details") or {})
    assert normalized["tool_calls"] == []


def test_tool_protocol_error_response_never_carries_tool_calls() -> None:
    """A protocol-error response is never mistaken for a real tool-call turn.

    react.py's guard that saves reasoning provider state only does so
    ``if tool_calls`` (see react.py's assistant-message save point); this
    response shape is the reason that guard never fires on a violation --
    ``tool_calls`` is unconditionally ``[]`` here, regardless of what the
    violating response actually contained.
    """
    violation = ToolProtocolViolation(
        provider="deepseek",
        code="malformed_tool_arguments",
        message="DeepSeek returned malformed arguments.",
    )

    response = tool_protocol_error_response(violation, raw={"tool_calls": [{"id": 1}]})

    assert response["tool_calls"] == []
    assert response["type"] == "tool_protocol_error"


def test_deepseek_codec_is_inactive_without_requested_tools() -> None:
    response = {
        "type": "text",
        "content": "A DSML tool_calls marker can be discussed as ordinary text.",
    }

    assert normalize_deepseek_response(response, tools=None) is response


@pytest.mark.asyncio
async def test_deepseek_stream_suppresses_serialized_protocol_tokens() -> None:
    async def source() -> AsyncIterator[StreamChunk]:
        yield StreamChunk(
            type=ChunkType.TOKEN,
            delta="Let me continue.\n\n<｜｜D",
        )
        yield StreamChunk(
            type=ChunkType.TOKEN,
            delta="SML｜｜tool_calls>\n<｜｜DSML｜｜invoke",
        )
        yield StreamChunk(type=ChunkType.END, finish_reason="stop")

    chunks = [
        chunk
        async for chunk in adapt_deepseek_stream(
            source(),
            tools=[FINAL_ANSWER_TOOL],
        )
    ]

    streamed_text = "".join(chunk.delta for chunk in chunks if chunk.is_token())
    assert streamed_text == "Let me continue.\n\n"
    assert "DSML" not in streamed_text
    protocol_errors = [chunk for chunk in chunks if chunk.is_protocol_error()]
    assert len(protocol_errors) == 1
    assert protocol_errors[0].protocol_error["code"] == ("serialized_tool_call_content")


@pytest.mark.asyncio
async def test_deepseek_stream_suppresses_same_line_split_marker() -> None:
    async def source() -> AsyncIterator[StreamChunk]:
        yield StreamChunk(
            type=ChunkType.TOKEN,
            delta="Sure: <｜",
        )
        yield StreamChunk(
            type=ChunkType.TOKEN,
            delta="｜DSML｜｜tool_calls>",
        )
        yield StreamChunk(type=ChunkType.END, finish_reason="stop")

    chunks = [
        chunk
        async for chunk in adapt_deepseek_stream(
            source(),
            tools=[FINAL_ANSWER_TOOL],
        )
    ]

    streamed_text = "".join(chunk.delta for chunk in chunks if chunk.is_token())
    assert streamed_text == "Sure: "
    assert len([chunk for chunk in chunks if chunk.is_protocol_error()]) == 1


@pytest.mark.asyncio
async def test_deepseek_stream_suppresses_split_calls_marker() -> None:
    async def source() -> AsyncIterator[StreamChunk]:
        yield StreamChunk(type=ChunkType.TOKEN, delta="Question? <｜DS")
        yield StreamChunk(type=ChunkType.TOKEN, delta="ML｜ calls>[")
        yield StreamChunk(type=ChunkType.END, finish_reason="stop")

    chunks = [
        chunk
        async for chunk in adapt_deepseek_stream(source(), tools=[FINAL_ANSWER_TOOL])
    ]

    assert "".join(chunk.delta for chunk in chunks if chunk.is_token()) == "Question? "
    assert [
        chunk.protocol_error["code"] for chunk in chunks if chunk.is_protocol_error()
    ] == ["serialized_tool_call_content"]


@pytest.mark.asyncio
async def test_deepseek_stream_rejects_calls_marker_inside_question_arguments() -> None:
    arguments = json.dumps(
        {"message": 'Proceed? <｜DSML｜ calls><｜DSML｜ invoke name="interactions">[]'},
        ensure_ascii=False,
    )

    async def source() -> AsyncIterator[StreamChunk]:
        yield StreamChunk(
            type=ChunkType.TOOL_CALL,
            tool_calls=[
                {
                    "id": "call_question",
                    "type": "function",
                    "function": {"name": "ask_user_question", "arguments": arguments},
                }
            ],
        )
        yield StreamChunk(type=ChunkType.END, finish_reason="tool_calls")

    chunks = [
        chunk
        async for chunk in adapt_deepseek_stream(
            source(),
            tools=[_tool_schema("ask_user_question", {"message": {"type": "string"}})],
        )
    ]

    assert not any(chunk.is_tool_call() for chunk in chunks)
    assert [
        chunk.protocol_error["code"] for chunk in chunks if chunk.is_protocol_error()
    ] == ["nested_serialized_tool_call"]


@pytest.mark.asyncio
async def test_deepseek_stream_replaces_nested_final_answer_with_protocol_error() -> (
    None
):
    malformed_arguments = json.dumps(
        {
            "response_language": "English",
            "answer": (
                "Drafting now.\n\n"
                "<｜｜DSML｜｜tool_calls>\n"
                '<｜｜DSML｜｜invoke name="write_file">'
            ),
            "content": "script",
        },
        ensure_ascii=False,
    )

    async def source() -> AsyncIterator[StreamChunk]:
        yield StreamChunk(
            type=ChunkType.TOOL_CALL,
            tool_calls=[
                {
                    "id": "call_malformed_final",
                    "type": "function",
                    "function": {
                        "name": "final_answer",
                        "arguments": malformed_arguments,
                    },
                }
            ],
        )
        yield StreamChunk(type=ChunkType.END, finish_reason="tool_calls")

    chunks = [
        chunk
        async for chunk in adapt_deepseek_stream(
            source(),
            tools=[WRITE_FILE_TOOL, FINAL_ANSWER_TOOL],
        )
    ]

    assert not any(chunk.is_tool_call() for chunk in chunks)
    protocol_errors = [chunk for chunk in chunks if chunk.is_protocol_error()]
    assert len(protocol_errors) == 1
    assert protocol_errors[0].protocol_error["code"] == ("nested_serialized_tool_call")


@pytest.mark.asyncio
async def test_deepseek_stream_forwards_accumulated_valid_tool_calls() -> None:
    async def source() -> AsyncIterator[StreamChunk]:
        yield StreamChunk(
            type=ChunkType.TOOL_CALL,
            tool_calls=[
                {
                    "index": 0,
                    "id": "call_write",
                    "type": "function",
                    "function": {
                        "name": "write_file",
                        "arguments": '{"file_path":',
                    },
                }
            ],
        )
        yield StreamChunk(
            type=ChunkType.TOOL_CALL,
            tool_calls=[
                {
                    "index": 0,
                    "id": "call_write",
                    "type": "function",
                    "function": {
                        "name": "write_file",
                        "arguments": ('{"file_path":"podcast.md","content":"script"}'),
                    },
                }
            ],
            finish_reason="tool_calls",
        )

    chunks = [
        chunk
        async for chunk in adapt_deepseek_stream(
            source(),
            tools=[WRITE_FILE_TOOL],
        )
    ]

    tool_chunks = [chunk for chunk in chunks if chunk.is_tool_call()]
    assert len(tool_chunks) == 2
    assert tool_chunks[-1].tool_calls[0]["function"]["arguments"] == (
        '{"file_path":"podcast.md","content":"script"}'
    )


@pytest.mark.parametrize("blank", ["", "   ", "\n"])
@pytest.mark.asyncio
async def test_deepseek_stream_keeps_blank_arguments_for_parameterless_tool(
    blank: str,
) -> None:
    """Blank arguments must survive both of the stream adapter's gates.

    The mid-stream gate skips them (`_arguments_are_ready_for_validation` is
    False for a non-`{...}` string), so the end-of-stream check is the one that
    reaches `_tool_call_violation` -- the production path behind #1501.
    """

    async def source() -> AsyncIterator[StreamChunk]:
        yield StreamChunk(
            type=ChunkType.TOOL_CALL,
            tool_calls=[
                {
                    "index": 0,
                    "id": "call_list",
                    "type": "function",
                    "function": {
                        "name": "list_image_models",
                        "arguments": blank,
                    },
                }
            ],
            finish_reason="tool_calls",
        )
        yield StreamChunk(type=ChunkType.END, finish_reason="tool_calls")

    chunks = [
        chunk
        async for chunk in adapt_deepseek_stream(
            source(),
            tools=[LIST_IMAGE_MODELS_TOOL],
        )
    ]

    assert not any(chunk.is_protocol_error() for chunk in chunks)
    tool_chunks = [chunk for chunk in chunks if chunk.is_tool_call()]
    assert tool_chunks
    assert tool_chunks[-1].tool_calls[0]["function"]["arguments"] == blank


@pytest.mark.asyncio
async def test_deepseek_stream_repairs_complete_malformed_tool_arguments() -> None:
    async def source() -> AsyncIterator[StreamChunk]:
        yield StreamChunk(
            type=ChunkType.TOOL_CALL,
            tool_calls=[
                {
                    "index": 0,
                    "id": "call_final",
                    "type": "function",
                    "function": {
                        "name": "final_answer",
                        "arguments": (
                            "{'response_language': 'English', 'answer': 'Done.',}"
                        ),
                    },
                }
            ],
            finish_reason="tool_calls",
        )

    chunks = [
        chunk
        async for chunk in adapt_deepseek_stream(
            source(),
            tools=[FINAL_ANSWER_TOOL],
        )
    ]

    assert not any(chunk.is_protocol_error() for chunk in chunks)
    tool_chunks = [chunk for chunk in chunks if chunk.is_tool_call()]
    assert len(tool_chunks) == 1
    repaired = json.loads(tool_chunks[0].tool_calls[0]["function"]["arguments"])
    assert repaired == {
        "response_language": "English",
        "answer": "Done.",
    }


@pytest.mark.asyncio
async def test_deepseek_stream_records_truncated_original_arguments() -> None:
    original_arguments = '{"response_language":"English","answer":'

    async def source() -> AsyncIterator[StreamChunk]:
        yield StreamChunk(
            type=ChunkType.TOOL_CALL,
            tool_calls=[
                {
                    "index": 0,
                    "id": "call_final",
                    "type": "function",
                    "function": {
                        "name": "final_answer",
                        "arguments": original_arguments,
                    },
                }
            ],
            finish_reason="tool_calls",
        )

    chunks = [
        chunk
        async for chunk in adapt_deepseek_stream(
            source(),
            tools=[FINAL_ANSWER_TOOL],
        )
    ]

    protocol_errors = [chunk for chunk in chunks if chunk.is_protocol_error()]
    assert len(protocol_errors) == 1
    details = protocol_errors[0].protocol_error["details"]
    assert details["original_arguments_preview"] == original_arguments
    assert details["original_arguments_length"] == len(original_arguments)
    assert details["repair_status"] == "skipped_incomplete"


@pytest.mark.asyncio
async def test_deepseek_stream_withholds_split_nested_marker_from_tool_args() -> None:
    async def source() -> AsyncIterator[StreamChunk]:
        yield StreamChunk(
            type=ChunkType.TOOL_CALL,
            tool_calls=[
                {
                    "index": 0,
                    "id": "call_final",
                    "type": "function",
                    "function": {
                        "name": "final_answer",
                        "arguments": (
                            '{"response_language":"English","answer":"Draft: <｜'
                        ),
                    },
                }
            ],
        )
        yield StreamChunk(
            type=ChunkType.TOOL_CALL,
            tool_calls=[
                {
                    "index": 0,
                    "id": "call_final",
                    "type": "function",
                    "function": {
                        "name": "final_answer",
                        "arguments": (
                            '{"response_language":"English",'
                            '"answer":"Draft: <｜｜DSML｜｜tool_calls>"}'
                        ),
                    },
                }
            ],
            finish_reason="tool_calls",
        )

    chunks = [
        chunk
        async for chunk in adapt_deepseek_stream(
            source(),
            tools=[FINAL_ANSWER_TOOL],
        )
    ]

    forwarded_arguments = [
        chunk.tool_calls[0]["function"]["arguments"]
        for chunk in chunks
        if chunk.is_tool_call()
    ]
    assert forwarded_arguments == ['{"response_language":"English","answer":"Draft: ']
    assert all("DSML" not in arguments for arguments in forwarded_arguments)
    protocol_errors = [chunk for chunk in chunks if chunk.is_protocol_error()]
    assert len(protocol_errors) == 1
    assert protocol_errors[0].protocol_error["code"] == ("nested_serialized_tool_call")


@pytest.mark.asyncio
async def test_duplex_fallback_preserves_deepseek_round_trip_state() -> None:
    from unittest.mock import AsyncMock

    from xagent.core.model.duplex import SessionConfig
    from xagent.core.model.duplex.chat import ChatModelAdapter
    from xagent.core.model.duplex.events import Generate, InputEvent, ResponseCompleted

    response = normalize_deepseek_response(
        {
            "tool_calls": [
                {
                    "id": "save",
                    "type": "function",
                    "function": {
                        "name": "write_file",
                        "arguments": '{"file_path":"a.md","content":"ok"}',
                    },
                }
            ],
            "_xagent_provider_state": {"deepseek": {"opaque": "exact"}},
        },
        tools=[WRITE_FILE_TOOL],
    )

    async def inputs() -> AsyncIterator[InputEvent]:
        yield Generate({"tools": [WRITE_FILE_TOOL]})

    adapter = ChatModelAdapter(AsyncMock(return_value=response))
    events = [e async for e in adapter.stream(inputs(), SessionConfig(""))]
    assert len(events) == 1 and isinstance(events[0], ResponseCompleted)
    assert events[0].response is response
    assert response["_xagent_provider_state"]["deepseek"]["opaque"] == "exact"
