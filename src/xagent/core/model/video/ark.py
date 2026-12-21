import asyncio
import importlib
import logging
import math
import os
import re
import time
from typing import Any, List, Optional

import httpx

from ....config import MODEL_PRIVATE_ENDPOINTS
from ...tools.core.media_errors import MediaParameterError, redact_provider_detail
from ...utils.security import PrivateNetworkHostError
from ..chat.token_context import MediaCallType
from ..media_metering import record_provider_usage
from ..network_policy import ModelNetworkPolicy
from .base import BaseVideoModel, BilledVideoTaskError, BilledVideoTaskTimeout

ARK_DOMESTIC_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
ARK_BYTEPLUS_BASE_URL = "https://ark.ap-southeast.bytepluses.com/api/v3"
ARK_VIDEO_PROVIDERS = frozenset({"volcengine-ark", "byteplus-ark"})

# The Ark SDKs send requests through their own HTTPX client, outside the
# managed model transport (docs/model-outbound-security.md). Until that client
# is replaced, a base_url is accepted only if it is one of these official
# origins or an exact origin the operator approved for model clients.
_OFFICIAL_ARK_ORIGINS = frozenset(
    {
        ("https", "ark.cn-beijing.volces.com", 443),
        ("https", "ark.ap-southeast.bytepluses.com", 443),
    }
)
_STANDARD_RATIOS = (
    ("16:9", 16 / 9),
    ("9:16", 9 / 16),
    ("21:9", 21 / 9),
    ("1:1", 1.0),
    ("4:3", 4 / 3),
    ("3:4", 3 / 4),
)
_RATIO_TOLERANCE = 0.02

# Whole seconds each Seedance family accepts, keyed by the version its provider
# model name carries: ``doubao-seedance-2-0-fast-260128`` is (2, 0),
# ``doubao-seedance-1-5-pro-250528`` is (1, 5). The bounds come from the two
# places that state them: the ``generate_video`` provider notes (xagent
# ``tools/core/video_tool.py``, "Seedance 1.5 Pro supports 4-12 seconds or -1
# for intelligent duration; Seedance 2.0 supports 4-15 seconds or -1") and the
# Ark video-generation documentation those notes follow, whose ``duration``
# field lists the same two ranges:
#   https://api.volcengine.com/api-docs/view?action=CreateContentsGenerationsTasks&serviceCode=ark&version=2024-01-01
#   https://docs.volcengine.com/docs/ark/video-generation-tutorial
# Matched on the version numbers instead of on a substring of the name: a bare
# ``seedance-2`` is also a prefix of ``doubao-seedance-2-5-...``, and 2.5 takes
# 4-30 seconds (1.0 takes 2-12), so the 2.0 bound would refuse clips the model
# accepts. A family that is not in this table has no known range here, which is
# what ``seedance_duration_limits`` reports.
SEEDANCE_DURATION_LIMITS: dict[tuple[int, int], tuple[int, int]] = {
    (1, 5): (4, 12),
    (2, 0): (4, 15),
}

_SEEDANCE_VERSION_PATTERN = re.compile(r"seedance-(\d+)-(\d+)(?!\d)")

# Terminal task states that end without a video. Ark bills only a video it
# generated successfully, and a generation that fails, for example on
# moderation, is not charged (model pricing page, video generation section):
#   https://www.volcengine.com/docs/82379/1544106
# A cancelled task (only a queued one can be cancelled) and an expired one
# (stopped by Ark) produced no video either, so none of these is charged.
_ARK_TERMINAL_FAILURE_STATUSES = frozenset({"failed", "cancelled", "expired"})

logger = logging.getLogger(__name__)


def seedance_duration_limits(model_name: str) -> Optional[tuple[int, int]]:
    """``(shortest, longest)`` whole seconds ``model_name`` accepts, or ``None``.

    Ark answers anything outside the range with a bare ``InvalidParameter``,
    so the caller clamps up to the shortest length and reports the range
    instead of letting the provider reject the request. A model whose family
    is not known here returns ``None``: the caller then leaves the length to
    the provider and reports no range, rather than a range that was guessed.
    """
    lowered = str(model_name or "").lower().replace("_", "-").replace(".", "-")
    match = _SEEDANCE_VERSION_PATTERN.search(lowered)
    if match is None:
        return None
    return SEEDANCE_DURATION_LIMITS.get((int(match.group(1)), int(match.group(2))))


def _to_plain_data(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _to_plain_data(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain_data(item) for item in value]
    if hasattr(value, "model_dump"):
        return _to_plain_data(value.model_dump())
    if hasattr(value, "dict"):
        return _to_plain_data(value.dict())
    if hasattr(value, "__dict__"):
        return {
            key: _to_plain_data(item)
            for key, item in vars(value).items()
            if not key.startswith("_")
        }
    return value


def _get_nested(value: Any, *path: str) -> Any:
    current = value
    for key in path:
        if current is None:
            return None
        if isinstance(current, dict):
            current = current.get(key)
        else:
            current = getattr(current, key, None)
    return current


def _content_has_video(content: Any) -> bool:
    """Whether a Seedance request ``content`` list carries a video item.

    Ark's content items are typed ``text``, ``image_url``, ``video_url`` or
    ``audio_url``; only ``video_url`` is a video input, whatever its role.
    """
    if not isinstance(content, list):
        return False
    return any(
        isinstance(item, dict) and item.get("type") == "video_url" for item in content
    )


def _size_to_seedance_params(
    size: Optional[str],
) -> tuple[Optional[str], Optional[str]]:
    if not size:
        return None, None
    normalized = size.lower().replace("*", "x").strip()
    if "x" not in normalized:
        return None, None
    width_text, height_text = normalized.split("x", 1)
    try:
        width = int(width_text.strip())
        height = int(height_text.strip())
    except ValueError:
        return None, None
    if width <= 0 or height <= 0:
        return None, None
    actual_ratio = width / height
    ratio = None
    for standard_ratio, expected_ratio in _STANDARD_RATIOS:
        if math.isclose(
            actual_ratio,
            expected_ratio,
            rel_tol=_RATIO_TOLERANCE,
            abs_tol=_RATIO_TOLERANCE,
        ):
            ratio = standard_ratio
            break
    if ratio is None:
        divisor = math.gcd(width, height)
        ratio = f"{width // divisor}:{height // divisor}"
    resolution = f"{min(width, height)}p"
    return ratio, resolution


def validate_ark_base_url(base_url: str) -> None:
    """Refuse an Ark ``base_url`` that is not an official or approved origin.

    Raises the non-retryable ``PrivateNetworkHostError`` the managed model
    clients use. Any path under an accepted origin is allowed.
    """
    policy = ModelNetworkPolicy()
    try:
        origin = policy.origin(base_url)
    except ValueError:
        origin = None
    if origin is not None and (
        origin in _OFFICIAL_ARK_ORIGINS or origin in policy.origins
    ):
        return
    raise PrivateNetworkHostError(
        "Ark video base_url must use an official ModelArk endpoint "
        f"({ARK_DOMESTIC_BASE_URL} or {ARK_BYTEPLUS_BASE_URL}) or an origin "
        f"approved in {MODEL_PRIVATE_ENDPOINTS}"
    )


class _NoRedirectHttpxClient(httpx.Client):
    """HTTPX client for the Ark SDK that never follows redirects.

    The SDK's own client follows them, so a redirect from an accepted origin
    could replay a request to an address ``validate_ark_base_url`` refuses;
    a redirect now fails as a status error. The SDK sends its own timeout on
    every request; the timeout and limits here match the SDK's defaults.
    """

    def __init__(self) -> None:
        super().__init__(
            timeout=httpx.Timeout(600.0, connect=60.0),
            limits=httpx.Limits(max_connections=1000, max_keepalive_connections=100),
            follow_redirects=False,
        )

    def __del__(self) -> None:
        # Same cleanup as the SDK's default client, which this replaces.
        try:
            self.close()
        except Exception:
            pass


def _first_env(*names: str) -> Optional[str]:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return None


class ArkVideoModel(BaseVideoModel):
    """Video generation client for Volcengine/BytePlus ModelArk Seedance models."""

    def __init__(
        self,
        model_name: str = "doubao-seedance-2-0-fast-260128",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 1800.0,
        abilities: Optional[List[str]] = None,
        model_provider: str = "volcengine-ark",
        model_id: str = "",
    ):
        self.model_name = model_name
        # The configured row id usage is billed under; see media_metering.
        self.model_id = model_id
        self.model_provider = model_provider.lower().strip().replace("_", "-")
        is_byteplus = self.model_provider in {
            "byteplus",
            "byteplus-ark",
        } or model_name.startswith("dreamina-")
        if is_byteplus:
            self.api_key = api_key or _first_env(
                "BYTEPLUS_ARK_API_KEY",
                "BYTEPLUS_API_KEY",
                "ARK_API_KEY",
            )
            self.base_url = (
                base_url
                or _first_env("BYTEPLUS_ARK_BASE_URL", "BYTEPLUS_BASE_URL")
                or ARK_BYTEPLUS_BASE_URL
            ).rstrip("/")
        else:
            self.api_key = api_key or _first_env(
                "VOLCENGINE_ARK_API_KEY", "ARK_API_KEY"
            )
            self.base_url = (
                base_url
                or _first_env("VOLCENGINE_ARK_BASE_URL", "ARK_BASE_URL")
                or os.getenv("MODELARK_BASE_URL")
                or ARK_DOMESTIC_BASE_URL
            ).rstrip("/")
        self.timeout = timeout
        self._abilities = abilities or ["generate"]
        self._client: Any = None

    @property
    def abilities(self) -> List[str]:
        return self._abilities

    @property
    def _uses_byteplus_sdk(self) -> bool:
        return (
            self.model_provider in {"byteplus", "byteplus-ark"}
            or "bytepluses.com" in self.base_url
            or self.model_name.startswith("dreamina-")
        )

    def _load_ark_class(self) -> Any:
        if self._uses_byteplus_sdk:
            try:
                return importlib.import_module("byteplussdkarkruntime").Ark
            except ImportError as exc:
                raise RuntimeError(
                    "BytePlus ModelArk SDK is required for this base_url/model. "
                    "Install byteplus-python-sdk-v2."
                ) from exc

        try:
            return importlib.import_module("volcenginesdkarkruntime").Ark
        except ImportError as exc:
            raise RuntimeError(
                "Volcengine Ark SDK is required for this base_url/model. "
                "Install volcengine-python-sdk[ark]."
            ) from exc

    def validate_configuration(self) -> None:
        if not self.api_key:
            raise ValueError("ModelArk API key cannot be empty")
        if not self.base_url:
            raise ValueError("Ark base_url cannot be empty")
        # Checked here, not at save time only, so rows saved before this
        # check and env-configured URLs are refused before any SDK call.
        validate_ark_base_url(self.base_url)
        self._load_ark_class()

    def _ensure_client(self) -> None:
        if self._client is not None:
            return
        self.validate_configuration()
        Ark = self._load_ark_class()
        self._client = Ark(
            base_url=self.base_url,
            api_key=self.api_key,
            http_client=_NoRedirectHttpxClient(),
        )

    def _client_create(self, content: list[dict[str, Any]], **kwargs: Any) -> Any:
        self._ensure_client()
        return self._client.content_generation.tasks.create(
            model=self.model_name,
            content=content,
            **kwargs,
        )

    def _client_get(self, task_id: str) -> Any:
        self._ensure_client()
        return self._client.content_generation.tasks.get(
            task_id=task_id,
        )

    async def create_video_task(
        self,
        content: list[dict[str, Any]],
        **kwargs: Any,
    ) -> dict[str, Any]:
        if not self.has_ability("generate"):
            raise RuntimeError("This model doesn't support video generation")
        if not content:
            raise ValueError("content must include at least one text or media item")

        response = await asyncio.to_thread(self._client_create, content, **kwargs)
        data = _to_plain_data(response)
        return {
            "task_id": _get_nested(data, "id") or getattr(response, "id", None),
            "raw_response": data,
        }

    async def get_video_task(self, task_id: str) -> dict[str, Any]:
        if not task_id:
            raise ValueError("task_id cannot be empty")

        response = await asyncio.to_thread(self._client_get, task_id)
        data = _to_plain_data(response)
        content = _get_nested(data, "content") or {}
        error = _get_nested(data, "error")
        return {
            "task_id": _get_nested(data, "id") or task_id,
            "model": _get_nested(data, "model"),
            "status": _get_nested(data, "status"),
            "error": error,
            "video_url": _get_nested(content, "video_url"),
            "last_frame_url": _get_nested(content, "last_frame_url"),
            "seed": _get_nested(data, "seed"),
            "resolution": _get_nested(data, "resolution"),
            "ratio": _get_nested(data, "ratio"),
            "duration": _get_nested(data, "duration"),
            "frames": _get_nested(data, "frames"),
            "raw_response": data,
        }

    def _build_content(
        self,
        prompt: str,
        reference_image_urls: Optional[list[str]] = None,
        reference_video_urls: Optional[list[str]] = None,
        reference_audio_urls: Optional[list[str]] = None,
        first_frame_image_url: Optional[str] = None,
        last_frame_image_url: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = []
        if prompt:
            content.append({"type": "text", "text": prompt})

        if first_frame_image_url:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": first_frame_image_url},
                    "role": "first_frame",
                }
            )
        if last_frame_image_url:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": last_frame_image_url},
                    "role": "last_frame",
                }
            )

        for url in reference_image_urls or []:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": url},
                    "role": "reference_image",
                }
            )
        for url in reference_video_urls or []:
            content.append(
                {
                    "type": "video_url",
                    "video_url": {"url": url},
                    "role": "reference_video",
                }
            )
        for url in reference_audio_urls or []:
            content.append(
                {
                    "type": "audio_url",
                    "audio_url": {"url": url},
                    "role": "reference_audio",
                }
            )
        return content

    def _record_task_usage(
        self,
        task_result: Optional[dict[str, Any]],
        *,
        input_has_video: bool,
        succeeded: bool = False,
    ) -> None:
        """Write the one usage row of a created task, at its last observation.

        Every task that was created ends here exactly once, whichever way the
        wait ends. Only a succeeded task bills its seconds; any other records
        0 seconds -- a call that happened with no produced duration.

        Tokens, which are what Seedance actually charges by, are taken from
        ``task_result`` unless its status is in
        ``_ARK_TERMINAL_FAILURE_STATUSES``: Ark does not charge such a task,
        so it records 0 tokens whatever it reported. A task still running
        when the wait ended (the deadline, or the caller cancelled) keeps
        running and is charged if it succeeds, so its row keeps the tokens of
        the observation passed here, or none when polling failed until the
        deadline.

        ``input_has_video`` says whether the submitted content contained a
        video. Ark's token count already includes an input video, but Ark
        charges such a request at its own per-token rate, so the row carries
        it. It is required, not defaulted: every exit names the request it
        belongs to. It is passed in rather than kept on the instance, which
        is reused across calls (it caches its client).
        """
        try:
            result = task_result if isinstance(task_result, dict) else {}
            usage = _get_nested(result.get("raw_response"), "usage")
            output_tokens = _get_nested(usage, "completion_tokens")
            status = result.get("status")
            if isinstance(status, str) and status in _ARK_TERMINAL_FAILURE_STATUSES:
                if output_tokens:
                    logger.warning(
                        "Ark video task %s ended with status %s but reported "
                        "%s completion tokens; recording 0, since Ark does "
                        "not bill a task that produced no video",
                        result.get("task_id"),
                        status,
                        output_tokens,
                    )
                output_tokens = 0
            resolution = result.get("resolution")
            record_provider_usage(
                self,
                MediaCallType.VIDEO,
                result.get("duration") if succeeded else 0,
                output_tokens=0 if output_tokens is None else output_tokens,
                resolution=resolution if isinstance(resolution, str) else "",
                input_has_video=input_has_video,
            )
        except Exception as e:  # noqa: BLE001 - metering never breaks the call
            logger.warning("Failed to record Ark video usage: %s", e, exc_info=True)

    async def generate_video(
        self,
        prompt: str = "",
        content: Optional[list[dict[str, Any]]] = None,
        wait_for_result: bool = True,
        poll_interval: float = 30.0,
        timeout: Optional[float] = None,
        reference_image_urls: Optional[list[str]] = None,
        reference_video_urls: Optional[list[str]] = None,
        reference_audio_urls: Optional[list[str]] = None,
        first_frame_image_url: Optional[str] = None,
        last_frame_image_url: Optional[str] = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        seconds = kwargs.pop("seconds", None)
        duration = kwargs.pop("duration", None)
        size = kwargs.pop("size", None)
        input_reference = (
            kwargs.pop("input_reference", None)
            or kwargs.pop("image_url", None)
            or kwargs.pop("image", None)
        )
        if kwargs.pop("negative_prompt", None):
            logger.debug("Ark video generation does not support negative_prompt")
        n = kwargs.pop("n", 1)
        if n not in (None, 1, "1"):
            raise MediaParameterError(
                "Seedance video generation supports one video per request",
                field="n",
                allowed_values={"n": [1]},
            )
        if duration is not None:
            kwargs["duration"] = duration
        elif seconds is not None:
            kwargs["duration"] = seconds
        if size:
            ratio, resolution = _size_to_seedance_params(str(size))
            if ratio and "ratio" not in kwargs:
                kwargs["ratio"] = ratio
            if resolution and "resolution" not in kwargs:
                kwargs["resolution"] = resolution
        if input_reference and not first_frame_image_url:
            first_frame_image_url = str(input_reference)

        request_content = content or self._build_content(
            prompt=prompt,
            reference_image_urls=reference_image_urls,
            reference_video_urls=reference_video_urls,
            reference_audio_urls=reference_audio_urls,
            first_frame_image_url=first_frame_image_url,
            last_frame_image_url=last_frame_image_url,
        )
        if reference_audio_urls and not (
            reference_image_urls
            or reference_video_urls
            or first_frame_image_url
            or last_frame_image_url
        ):
            raise ValueError(
                "Seedance audio references require at least one image or video reference"
            )

        if not wait_for_result:
            # Rejected before the task exists, so nothing is billed. A task
            # nobody polls still finishes and is charged, but its duration and
            # tokens are never read, so it could only be metered as zero.
            raise ValueError(
                "Ark video generation must wait for the task to finish; "
                "wait_for_result=False is not supported"
            )

        # Read off what is actually submitted, not off reference_video_urls: a
        # caller-supplied ``content`` replaces the reference lists entirely.
        input_has_video = _content_has_video(request_content)
        create_result = await self.create_video_task(request_content, **kwargs)
        task_id = create_result.get("task_id")
        if not task_id:
            # The create call succeeded, so a task may exist that cannot be
            # polled. Record it as unmeasured rather than leave a possible
            # charge invisible, and do not retry into a second one.
            self._record_task_usage(None, input_has_video=input_has_video)
            raise BilledVideoTaskError("Ark did not return a video generation task id")

        deadline = time.monotonic() + (timeout or self.timeout)
        observations: list[dict[str, Any]] = []
        try:
            return await self._wait_for_task(
                str(task_id),
                deadline,
                poll_interval,
                observations,
                input_has_video=input_has_video,
            )
        except asyncio.CancelledError:
            # The task exists and keeps running after the caller gives up, so
            # it may still be billed. Every other exit from the wait records
            # its own row before leaving; cancellation is the one that cannot,
            # so it records here from the last observation and propagates
            # without submitting anything new.
            self._record_task_usage(
                observations[-1] if observations else None,
                input_has_video=input_has_video,
            )
            raise

    async def _wait_for_task(
        self,
        task_id: str,
        deadline: float,
        poll_interval: float,
        observations: list[dict[str, Any]],
        *,
        input_has_video: bool,
    ) -> dict[str, Any]:
        """Poll a created task to its end, recording its row on every exit."""
        while True:
            try:
                task_result = await self.get_video_task(str(task_id))
            except Exception as exc:
                # The tool layer redacts what it reports, but this line is
                # written before the tool ever sees the exception: the SDK
                # error carries the account id and both request ids, so it
                # goes through the same redactor.
                logger.warning(
                    "Transient error polling video task %s: %s",
                    task_id,
                    redact_provider_detail(exc),
                )
                if time.monotonic() >= deadline:
                    self._record_task_usage(None, input_has_video=input_has_video)
                    raise BilledVideoTaskTimeout(
                        f"Timed out waiting for video generation task {task_id} "
                        "due to persistent polling errors"
                    ) from exc
                await asyncio.sleep(max(1.0, poll_interval))
                continue
            observations.append(task_result)
            status = task_result.get("status")
            if status == "succeeded":
                self._record_task_usage(
                    task_result, input_has_video=input_has_video, succeeded=True
                )
                return task_result
            if status in _ARK_TERMINAL_FAILURE_STATUSES:
                self._record_task_usage(task_result, input_has_video=input_has_video)
                raise BilledVideoTaskError(
                    f"Video generation task {task_id} ended with status {status}: "
                    f"{task_result.get('error')}"
                )
            if time.monotonic() >= deadline:
                self._record_task_usage(task_result, input_has_video=input_has_video)
                raise BilledVideoTaskTimeout(
                    f"Timed out waiting for video generation task {task_id}; "
                    f"last status: {status}"
                )
            await asyncio.sleep(max(1.0, poll_interval))
