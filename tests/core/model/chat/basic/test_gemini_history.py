"""Check conversation boundaries after the SDK serializes each request."""

import json
from copy import deepcopy

import httpx
import pytest
from google import genai

from xagent.core.model.chat.basic.gemini import GeminiLLM


@pytest.fixture
async def send():
    requests = []

    def capture(request):
        requests.append(json.loads(request.content))
        response = {
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": "Paris"}]},
                    "finishReason": "STOP",
                }
            ]
        }
        if request.url.params.get("alt") == "sse":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                text=f"data: {json.dumps(response)}\n\n",
            )
        return httpx.Response(200, json=response)

    llm = GeminiLLM(api_key="fake")
    client = genai.Client(
        api_key="fake",
        http_options={"async_client_args": {"transport": httpx.MockTransport(capture)}},
    )
    llm._client = client

    async def submit(method, messages, **kwargs):
        original = deepcopy(messages)
        if method == "stream_chat":
            chunks = [chunk async for chunk in llm.stream_chat(messages, **kwargs)]
            assert any(chunk.content == "Paris" for chunk in chunks)
        else:
            result = await getattr(llm, method)(messages, **kwargs)
            assert result == "Paris"
        assert messages == original
        assert len(requests) == 1
        return requests[0]

    try:
        yield submit
    finally:
        await client.aio.aclose()
        client.close()


@pytest.mark.parametrize("method", ["chat", "stream_chat", "vision_chat"])
async def test_prior_answer_keeps_its_own_model_turn(send, method):
    body = await send(
        method,
        [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Capital of Nepal?"},
            {
                "role": "assistant",
                "content": "Kathmandu.",
                "_xagent_provider_state": {},
            },
            {"role": "user", "content": "And France?"},
        ],
    )
    assert body["contents"] == [
        {"role": "user", "parts": [{"text": "Capital of Nepal?"}]},
        {"role": "model", "parts": [{"text": "Kathmandu."}]},
        {"role": "user", "parts": [{"text": "And France?"}]},
    ]
    assert body["systemInstruction"]["parts"] == [{"text": "Be concise."}]


@pytest.mark.parametrize("method", ["chat", "stream_chat"])
async def test_system_fragments_coexist_with_generation_and_tool_config(send, method):
    body = await send(
        method,
        [
            {"role": "system", "content": "Use the provided data."},
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "Answer in French."},
                    {"type": "text", "text": "Keep it short."},
                ],
            },
            {"role": "user", "content": "Capital?"},
        ],
        temperature=0,
        max_tokens=128,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Find the capital",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
    )
    assert body["contents"] == [{"role": "user", "parts": [{"text": "Capital?"}]}]
    assert body["systemInstruction"]["parts"] == [
        {"text": "Use the provided data.\nAnswer in French.\nKeep it short."}
    ]
    assert body["generationConfig"]["temperature"] == 0
    assert body["generationConfig"]["maxOutputTokens"] == 128
    assert body["tools"][0]["functionDeclarations"][0]["name"] == "lookup"


@pytest.mark.parametrize("method", ["vision_chat", "stream_chat"])
async def test_media_stays_in_its_original_turn(send, method):
    body = await send(
        method,
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Which country?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,YWJj"},
                    },
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "France"}]},
            {"role": "user", "content": "Capital?"},
        ],
    )
    assert "systemInstruction" not in body
    assert body["contents"] == [
        {
            "role": "user",
            "parts": [
                {"text": "Which country?"},
                {"inlineData": {"mimeType": "image/png", "data": "YWJj"}},
            ],
        },
        {"role": "model", "parts": [{"text": "France"}]},
        {"role": "user", "parts": [{"text": "Capital?"}]},
    ]


@pytest.mark.parametrize("method", ["chat", "stream_chat"])
async def test_empty_turns_do_not_create_spurious_model_answers(send, method):
    body = await send(
        method,
        [
            {"role": "user", "content": "Check the capital."},
            {"role": "assistant", "content": ""},
            {"role": "tool", "tool_call_id": "lookup_1", "content": "Paris"},
            {"role": "assistant", "content": []},
            {"role": "user", "content": "Confirm it."},
        ],
    )
    assert body["contents"] == [
        {"role": "user", "parts": [{"text": "Check the capital."}]},
        {"role": "user", "parts": [{"text": "Paris"}]},
        {"role": "user", "parts": [{"text": "Confirm it."}]},
    ]


@pytest.mark.parametrize("method", ["chat", "stream_chat", "vision_chat"])
async def test_system_only_history_adds_neutral_user_turn(send, method):
    body = await send(
        method,
        [
            {"role": "system", "content": "Be concise."},
        ],
    )
    assert body["systemInstruction"]["parts"] == [{"text": "Be concise."}]
    assert body["contents"] == [{"role": "user", "parts": [{"text": "Continue."}]}]


@pytest.mark.parametrize("method", ["chat", "stream_chat", "vision_chat"])
async def test_system_with_only_empty_turns_adds_neutral_user_turn(send, method):
    body = await send(
        method,
        [
            {"role": "system", "content": "Use the summary."},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": []},
        ],
    )
    assert body["systemInstruction"]["parts"] == [{"text": "Use the summary."}]
    assert body["contents"] == [{"role": "user", "parts": [{"text": "Continue."}]}]


def test_empty_history_without_system_keeps_empty_contents():
    llm = GeminiLLM(api_key="fake")
    params = llm._build_chat_request(
        [{"role": "system", "content": ""}, {"role": "assistant", "content": ""}],
        temperature=None,
        max_tokens=None,
        tools=None,
        tool_choice=None,
        response_format=None,
        output_config=None,
    )
    assert params["contents"] == []
    assert "config" not in params
