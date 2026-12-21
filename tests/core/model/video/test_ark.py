import asyncio
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from xagent.core.model.video.adapter import get_video_model_instance
from xagent.core.model.video.ark import (
    ARK_BYTEPLUS_BASE_URL,
    ARK_DOMESTIC_BASE_URL,
    ArkVideoModel,
    _size_to_seedance_params,
    seedance_duration_limits,
    validate_ark_base_url,
)
from xagent.core.utils.security import PrivateNetworkHostError


def test_dreamina_models_default_to_byteplus_base_url(monkeypatch):
    monkeypatch.delenv("ARK_BASE_URL", raising=False)
    monkeypatch.delenv("MODELARK_BASE_URL", raising=False)

    domestic = ArkVideoModel(
        model_name="doubao-seedance-2-0-fast-260128",
        api_key="test-key",
    )
    byteplus = ArkVideoModel(
        model_name="dreamina-seedance-2-0-fast-260128",
        api_key="test-key",
    )

    assert domestic.base_url == ARK_DOMESTIC_BASE_URL
    assert domestic._uses_byteplus_sdk is False
    assert byteplus.base_url == ARK_BYTEPLUS_BASE_URL
    assert byteplus._uses_byteplus_sdk is True


def test_size_to_seedance_params_uses_standard_ratios_for_near_sizes():
    assert _size_to_seedance_params("854x480") == ("16:9", "480p")
    assert _size_to_seedance_params("480x853") == ("9:16", "480p")


@pytest.mark.asyncio
async def test_generate_video_creates_and_polls_task():
    class FakeTasks:
        def __init__(self):
            self.create_calls = []
            self.get_calls = []

        def create(self, *, model, content, **kwargs):
            self.create_calls.append(
                {"model": model, "content": content, "kwargs": kwargs}
            )
            return SimpleNamespace(id="task-1")

        def get(self, *, task_id):
            self.get_calls.append(task_id)
            return {
                "id": task_id,
                "model": "doubao-seedance-2-0-fast-260128",
                "status": "succeeded",
                "content": {
                    "video_url": "https://example.com/result.mp4",
                    "last_frame_url": "https://example.com/last.png",
                },
                "seed": 42,
                "duration": 5,
                "ratio": "16:9",
            }

    class FakeArk:
        instances = []

        def __init__(self, *, base_url, api_key, http_client):
            self.base_url = base_url
            self.api_key = api_key
            self.content_generation = SimpleNamespace(tasks=FakeTasks())
            FakeArk.instances.append(self)

    model = ArkVideoModel(
        model_name="doubao-seedance-2-0-fast-260128",
        api_key="test-key",
        base_url=ARK_DOMESTIC_BASE_URL,
    )
    model._load_ark_class = lambda: FakeArk  # type: ignore[method-assign]

    result = await model.generate_video(
        prompt="A cinematic product shot",
        ratio="16:9",
        duration=5,
        generate_audio=True,
        watermark=False,
        poll_interval=0.01,
    )

    assert result["task_id"] == "task-1"
    assert result["status"] == "succeeded"
    assert result["video_url"] == "https://example.com/result.mp4"
    assert result["last_frame_url"] == "https://example.com/last.png"
    assert result["seed"] == 42

    tasks = FakeArk.instances[0].content_generation.tasks
    assert tasks.create_calls == [
        {
            "model": "doubao-seedance-2-0-fast-260128",
            "content": [
                {"type": "text", "text": "A cinematic product shot"},
            ],
            "kwargs": {
                "ratio": "16:9",
                "duration": 5,
                "generate_audio": True,
                "watermark": False,
            },
        }
    ]
    assert tasks.get_calls == ["task-1"]


@pytest.mark.asyncio
async def test_generate_video_retries_transient_polling_errors():
    class FakeTasks:
        def __init__(self):
            self.get_calls = []

        def create(self, *, model, content, **kwargs):
            return SimpleNamespace(id="task-1")

        def get(self, *, task_id):
            self.get_calls.append(task_id)
            if len(self.get_calls) == 1:
                raise RuntimeError("temporary network issue")
            return {
                "id": task_id,
                "model": "doubao-seedance-2-0-fast-260128",
                "status": "succeeded",
                "content": {"video_url": "https://example.com/result.mp4"},
            }

    class FakeArk:
        instances = []

        def __init__(self, *, base_url, api_key, http_client):
            self.content_generation = SimpleNamespace(tasks=FakeTasks())
            FakeArk.instances.append(self)

    model = ArkVideoModel(
        model_name="doubao-seedance-2-0-fast-260128",
        api_key="test-key",
        base_url=ARK_DOMESTIC_BASE_URL,
    )
    model._load_ark_class = lambda: FakeArk  # type: ignore[method-assign]

    result = await model.generate_video(
        prompt="A cinematic product shot",
        poll_interval=0.01,
        timeout=2.0,
    )

    assert result["status"] == "succeeded"
    assert result["video_url"] == "https://example.com/result.mp4"
    assert FakeArk.instances[0].content_generation.tasks.get_calls == [
        "task-1",
        "task-1",
    ]


@pytest.mark.asyncio
async def test_duration_values_are_passed_through_without_guessing():
    class FakeTasks:
        def __init__(self):
            self.create_calls = []

        def create(self, *, model, content, **kwargs):
            self.create_calls.append(
                {"model": model, "content": content, "kwargs": kwargs}
            )
            return {"id": "task-1"}

        def get(self, *, task_id):
            return {
                "id": task_id,
                "status": "succeeded",
                "content": {"video_url": "https://example.com/result.mp4"},
            }

    class FakeArk:
        instances = []

        def __init__(self, *, base_url, api_key, http_client):
            self.content_generation = SimpleNamespace(tasks=FakeTasks())
            FakeArk.instances.append(self)

    model = ArkVideoModel(
        model_name="doubao-seedance-1-5-pro-251215",
        api_key="test-key",
        base_url=ARK_DOMESTIC_BASE_URL,
    )
    model._load_ark_class = lambda: FakeArk  # type: ignore[method-assign]

    await model.generate_video(
        prompt="A short clip",
        seconds=4.5,
        ratio="16:9",
        resolution="480p",
        poll_interval=0.01,
    )

    tasks = FakeArk.instances[0].content_generation.tasks
    assert tasks.create_calls[0]["kwargs"]["duration"] == 4.5


@pytest.mark.asyncio
async def test_openai_compatible_params_are_translated_for_seedance():
    class FakeTasks:
        def __init__(self):
            self.create_calls = []

        def create(self, *, model, content, **kwargs):
            self.create_calls.append(
                {"model": model, "content": content, "kwargs": kwargs}
            )
            return {"id": "task-1"}

        def get(self, *, task_id):
            return {
                "id": task_id,
                "status": "succeeded",
                "content": {"video_url": "https://example.com/result.mp4"},
            }

    class FakeArk:
        instances = []

        def __init__(self, *, base_url, api_key, http_client):
            self.content_generation = SimpleNamespace(tasks=FakeTasks())
            FakeArk.instances.append(self)

    model = ArkVideoModel(
        model_name="doubao-seedance-2-0-fast-260128",
        api_key="test-key",
        base_url=ARK_DOMESTIC_BASE_URL,
    )
    model._load_ark_class = lambda: FakeArk  # type: ignore[method-assign]

    await model.generate_video(
        prompt="Animate this frame",
        seconds=5,
        size="720x1280",
        input_reference="https://example.com/frame.png",
        negative_prompt="blur",
        n=1,
        poll_interval=0.01,
    )

    tasks = FakeArk.instances[0].content_generation.tasks
    assert tasks.create_calls == [
        {
            "model": "doubao-seedance-2-0-fast-260128",
            "content": [
                {"type": "text", "text": "Animate this frame"},
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/frame.png"},
                    "role": "first_frame",
                },
            ],
            "kwargs": {
                "duration": 5,
                "ratio": "9:16",
                "resolution": "720p",
            },
        }
    ]


@pytest.mark.asyncio
async def test_audio_reference_requires_visual_reference():
    model = ArkVideoModel(api_key="test-key")

    with pytest.raises(ValueError, match="audio references require"):
        await model.generate_video(
            prompt="",
            reference_audio_urls=["https://example.com/audio.mp3"],
        )


@pytest.mark.parametrize(
    ("model_name", "expected"),
    [
        ("doubao-seedance-2-0-fast-260128", (4, 15)),
        ("doubao-seedance-1-5-pro-250528", (4, 12)),
        # 2.5 is not 2.0: taking the 2.0 bounds would refuse its valid clips.
        ("doubao-seedance-2-5-pro-260101", None),
        # 1.0 accepts 2 second clips, so clamping it to 4 would be wrong too.
        ("doubao-seedance-1-0-pro-250528", None),
        ("Wan2.1-t2v-14B-480p", None),
    ],
)
def test_seedance_limits_match_the_version_and_guess_nothing_else(model_name, expected):
    assert seedance_duration_limits(model_name) == expected


# --- Destination policy (xorbitsai/xagent#4131) ---------------------------------

_REFUSED_ARK_BASE_URLS = [
    "http://127.0.0.1:9997/api/v3",
    "http://localhost/api/v3",
    "http://[::1]/api/v3",
    "http://10.0.0.1/api/v3",
    "http://192.168.1.10/api/v3",
    "http://169.254.169.254/latest/meta-data",
    "http://metadata.google.internal/api/v3",
    "http://[::ffff:127.0.0.1]/api/v3",
    # A public host is refused too: the SDK's own HTTPX client follows
    # redirects and does not pin DNS answers, so only known origins are safe.
    "https://example.com/api/v3",
    "http://ark.cn-beijing.volces.com/api/v3",
    "https://ark.cn-beijing.volces.com:8443/api/v3",
    "https://ark.cn-beijing.volces.com.example.com/api/v3",
    "https://user@ark.cn-beijing.volces.com/api/v3",
    "ark.cn-beijing.volces.com/api/v3",
]


@pytest.mark.parametrize("base_url", _REFUSED_ARK_BASE_URLS)
def test_unapproved_base_url_is_refused_before_the_sdk_is_loaded(base_url):
    model = ArkVideoModel(api_key="test-key", base_url=base_url)
    model._load_ark_class = _fail_if_sdk_loaded  # type: ignore[method-assign]

    with pytest.raises(PrivateNetworkHostError):
        model.validate_configuration()
    with pytest.raises(PrivateNetworkHostError):
        model._ensure_client()
    assert model._client is None


def _fail_if_sdk_loaded():
    raise AssertionError("the Ark SDK must not be loaded for a refused base_url")


@pytest.mark.parametrize(
    "base_url",
    [
        ARK_DOMESTIC_BASE_URL,
        ARK_BYTEPLUS_BASE_URL,
        "https://ark.cn-beijing.volces.com",
        "https://ARK.cn-beijing.volces.com/api/v3/",
        "https://ark.ap-southeast.bytepluses.com.:443/api/v3",
    ],
)
def test_official_base_urls_are_accepted(base_url):
    validate_ark_base_url(base_url)


def test_operator_approved_origin_is_accepted(monkeypatch):
    monkeypatch.setenv("XAGENT_MODEL_PRIVATE_ENDPOINTS", "http://ark-gateway:8080")

    validate_ark_base_url("http://ark-gateway:8080/api/v3")
    # Approval is per exact origin: another port is not covered.
    with pytest.raises(PrivateNetworkHostError):
        validate_ark_base_url("http://ark-gateway:8081/api/v3")


def test_operator_approval_cannot_unlock_metadata_addresses(monkeypatch):
    monkeypatch.setenv("XAGENT_MODEL_PRIVATE_ENDPOINTS", "http://ark-gateway:8080")

    with pytest.raises(PrivateNetworkHostError):
        validate_ark_base_url("http://169.254.169.254/latest")


def test_env_configured_base_url_is_checked_too(monkeypatch):
    # The constructor reads this variable first; an inherited value must not win.
    monkeypatch.delenv("VOLCENGINE_ARK_BASE_URL", raising=False)
    monkeypatch.setenv("ARK_BASE_URL", "http://10.0.0.1/api/v3")

    model = ArkVideoModel(api_key="test-key")
    with pytest.raises(PrivateNetworkHostError):
        model.validate_configuration()


@pytest.mark.asyncio
async def test_saved_row_with_private_base_url_makes_no_connection():
    """The saved-model path from the issue: no request, and no retry."""
    accepted = 0

    async def on_connect(reader, writer):
        nonlocal accepted
        accepted += 1
        writer.close()

    server = await asyncio.start_server(on_connect, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    db_model = SimpleNamespace(
        model_provider="volcengine-ark",
        model_name="doubao-seedance-2-0-fast-260128",
        model_id="user-video",
        api_key="test-key",
        base_url=f"http://127.0.0.1:{port}/api/v3",
        abilities=["generate"],
        timeout=10.0,
        max_retries=3,
    )
    model = get_video_model_instance(db_model)
    attempts = 0
    inner_ensure = model._inner._ensure_client

    def counting_ensure():
        nonlocal attempts
        attempts += 1
        inner_ensure()

    model._inner._ensure_client = counting_ensure
    try:
        with pytest.raises(PrivateNetworkHostError):
            await model.get_video_task("cgt-probe")
        with pytest.raises(PrivateNetworkHostError):
            await model.create_video_task([{"type": "text", "text": "probe"}])
    finally:
        server.close()
        await server.wait_closed()

    assert accepted == 0
    # A policy refusal is terminal: the retry wrapper must not repeat it.
    assert attempts == 2


@pytest.mark.parametrize("provider", ["volcengine-ark", "byteplus-ark"])
def test_byteplus_env_fallbacks_are_checked_too(monkeypatch, provider):
    for name in ("BYTEPLUS_ARK_BASE_URL", "BYTEPLUS_BASE_URL"):
        monkeypatch.delenv("BYTEPLUS_ARK_BASE_URL", raising=False)
        monkeypatch.delenv("BYTEPLUS_BASE_URL", raising=False)
        monkeypatch.setenv(name, "http://10.0.0.1/api/v3")

        model = ArkVideoModel(
            model_name="dreamina-seedance-2-0-fast-260128",
            api_key="test-key",
            model_provider=provider,
        )
        assert model.base_url == "http://10.0.0.1/api/v3"
        with pytest.raises(PrivateNetworkHostError):
            model.validate_configuration()


@pytest.mark.asyncio
async def test_real_sdk_does_not_follow_a_redirect_from_an_approved_origin(
    monkeypatch,
):
    """An accepted origin must not be able to redirect the SDK elsewhere."""
    target_hits = 0

    class Target(BaseHTTPRequestHandler):
        def do_GET(self):
            nonlocal target_hits
            target_hits += 1
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"id": "leaked"}')

        def log_message(self, *args):
            pass

    target = ThreadingHTTPServer(("127.0.0.1", 0), Target)
    target_port = target.server_address[1]

    class Redirector(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(307)
            self.send_header("Location", f"http://127.0.0.1:{target_port}/x")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    redirector = ThreadingHTTPServer(("127.0.0.1", 0), Redirector)
    origin = f"http://127.0.0.1:{redirector.server_address[1]}"
    monkeypatch.setenv("XAGENT_MODEL_PRIVATE_ENDPOINTS", origin)
    for server in (target, redirector):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    model = ArkVideoModel(api_key="test-key", base_url=f"{origin}/api/v3")
    try:
        with pytest.raises(Exception):
            await model.get_video_task("cgt-probe")
    finally:
        for server in (target, redirector):
            server.shutdown()
            server.server_close()

    assert model._client._client.follow_redirects is False
    assert target_hits == 0
