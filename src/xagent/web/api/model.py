"""Model management API route handlers"""

import asyncio
import logging
import re
import time
import urllib.parse
from inspect import isawaitable
from typing import Any, List, Optional, cast

from fastapi import (
    APIRouter,
    Body,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
)
from sqlalchemy.orm import Session

from xagent.core.model.chat.basic.deepseek import DEEPSEEK_SUPPORTED_MODELS
from xagent.core.model.model import (
    ChatModelConfig,
    EmbeddingModelConfig,
    ImageModelConfig,
    ModelConfig,
    MusicModelConfig,
    RerankModelConfig,
    SoundEffectModelConfig,
    VideoModelConfig,
)
from xagent.core.model.providers import (
    ENDPOINT_KIND_OFFICIAL,
    ROUTER_PROVIDER,
    canonical_provider_name,
    default_base_url_for_provider,
    is_auto_router_model,
    is_aws_bedrock_runtime_endpoint,
    is_placeholder_api_key,
    provider_compatibility_for_provider,
    provider_endpoint_kind,
    provider_requires_base_url,
    resolve_bedrock_auth_mode,
    validate_bedrock_settings,
)
from xagent.core.utils.security import redact_sensitive_text

from ...core.model.asr.adapter import supports_batch_asr
from ...core.model.tts.adapter import get_tts_model_instance
from ..auth_dependencies import get_current_user, is_admin_user
from ..models.auto_model import AutoModelCandidate, AutoModelConfig
from ..models.database import get_db, release_db_connection_if_clean
from ..models.model import Model as DBModel
from ..models.user import User, UserDefaultModel, UserModel
from ..schemas.model import (
    AutoModelConfigResponse,
    AutoModelConfigUpdate,
    ModelConnectionTestRequest,
    ModelCreate,
    ModelTestRequest,
    ModelTestResponse,
    ModelUpdate,
    ModelWithAccessInfo,
    RouterProfileResponse,
    UserDefaultModelCreate,
    UserDefaultModelResponse,
)
from ..services.auto_model_service import (
    AutoModelConfigurationError,
    AutoModelDependencyError,
    AutoModelService,
    is_reserved_auto_router_model_id,
    list_router_profiles,
)
from ..services.db_runtime import drain_async_task_cancellation_safe
from ..services.llm_utils import (
    PLATFORM_MODEL_MANAGER,
    CoreStorage,
    is_platform_model_id,
)
from ..services.model_service import _passes_model_visibility_hook
from ..services.model_store import ModelSharingConflictError, ModelStore
from ..tracking.standalone_usage import (
    StandaloneUsageRefused,
    run_in_usage_scope,
    usage_scope,
)

logger = logging.getLogger(__name__)

# Single source of truth for the connection-test wait budget: how long this
# endpoint waits for a provider to answer before giving up, not a statement
# about the provider's own health. Shared by the per-category probes in
# ``test_model_connection`` and by ``_validate_provider_model_listing``,
# which those probes call for the "image"/"speech" categories -- passing it
# through as a parameter there keeps this the only literal, so the two
# layers of ``asyncio.wait_for`` around a listing call can never diverge.
_CONNECTION_TEST_TIMEOUT_SECONDS = 60.0
_CONNECTION_TEST_MAX_TOKENS = 16
_BEDROCK_GPT_OSS_MODEL_RE = re.compile(
    r"(?:^|[./])(?:[a-z0-9-]+\.)?openai\.gpt-oss-\d+b(?:[-:]|$)"
)


def _is_known_reasoning_model(model_name: str) -> bool:
    model_name_lower = model_name.lower()
    return (
        model_name_lower.startswith(("o1", "o3", "gpt-5"))
        or "-o1" in model_name_lower
        or "-o3" in model_name_lower
        or "-gpt-5" in model_name_lower
        or "thinking" in model_name_lower
        or "reasoner" in model_name_lower
    )


def _connection_test_chat_kwargs(
    model_provider: str, model_name: str
) -> dict[str, Any]:
    """Return the output budget override for a cheap but useful LLM probe."""

    provider = canonical_provider_name(model_provider)
    is_bedrock_gpt_oss = provider == "bedrock" and bool(
        _BEDROCK_GPT_OSS_MODEL_RE.search(model_name.lower())
    )
    if _is_known_reasoning_model(model_name) or is_bedrock_gpt_oss:
        return {}
    return {"max_tokens": _CONNECTION_TEST_MAX_TOKENS}


# ---------------------------------------------------------------------------
# Hook infrastructure for dynamic model sharing
# ---------------------------------------------------------------------------

_can_share_hook = None  # (user: User) -> bool


def set_can_share_hook(hook: Any) -> None:
    """Set a custom hook that determines whether a user can share models."""
    global _can_share_hook
    _can_share_hook = hook


def _can_user_share(user: User) -> bool:
    """Check whether *user* is allowed to share models.

    Without a hook this falls back to ``user.is_admin`` (legacy behaviour).
    """
    if _can_share_hook is not None:
        return bool(_can_share_hook(user))
    return bool(user.is_admin)


model_router = APIRouter(prefix="/api/models", tags=["models"])

MAX_TRANSCRIBE_UPLOAD_BYTES = 25 * 1024 * 1024


def _normalize_bedrock_api_key(auth_mode: str, api_key: Optional[str]) -> str:
    if auth_mode == "credentials_chain" and is_placeholder_api_key(api_key):
        return ""
    return api_key or ""


def _validate_web_bedrock_credentials(
    *, user: User, auth_mode: str, endpoint_url: Optional[str]
) -> None:
    """Keep deployment AWS credentials behind the Web administration boundary."""

    if auth_mode != "credentials_chain":
        return
    if not is_admin_user(user):
        raise HTTPException(
            status_code=403,
            detail="Only administrators can configure AWS credential-chain authentication",
        )
    if not is_aws_bedrock_runtime_endpoint(endpoint_url):
        raise HTTPException(
            status_code=400,
            detail=(
                "AWS credential-chain authentication requires an HTTPS Amazon "
                "Bedrock runtime endpoint"
            ),
        )


def _decode_model_identifier(model_id: str) -> str:
    """Decode a model identifier from the URL path."""

    return urllib.parse.unquote(model_id)


def _resolve_accessible_model(
    db: Session, user: User, model_id: str
) -> tuple[CoreStorage, DBModel, UserModel]:
    """Resolve a model and the current user's access relationship.

    Two-step lookup:
    1. Check if the user owns the model (UserModel.user_id == user.id).
    2. If not, check if any visible user shares this model.
    """

    from ..services.model_service import (
        _get_visible_user_ids,
        _passes_model_visibility_hook,
    )

    decoded_model_id = _decode_model_identifier(model_id)
    model_storage = CoreStorage(db, DBModel)
    db_model = model_storage.get_db_model(decoded_model_id)
    if not db_model:
        raise HTTPException(status_code=404, detail="Model not found")
    if not _passes_model_visibility_hook(db, int(user.id), db_model):
        raise HTTPException(status_code=404, detail="Model not found or access denied")

    # Step 1: own UserModel
    user_model = (
        db.query(UserModel)
        .filter(
            UserModel.model_id == db_model.id,
            UserModel.user_id == user.id,
            UserModel.is_owner.is_(True),
        )
        .first()
    )
    if user_model:
        return model_storage, db_model, user_model

    # Step 2: shared from visible users
    visible_ids = _get_visible_user_ids(db, int(user.id))
    shared = (
        db.query(UserModel)
        .filter(
            UserModel.model_id == db_model.id,
            UserModel.user_id.in_(visible_ids),
            UserModel.is_shared.is_(True),
        )
        .first()
    )
    if shared:
        return model_storage, db_model, shared

    raise HTTPException(status_code=404, detail="Model not found or access denied")


def _serialize_model_with_access(
    db: Session, user: User, db_model: DBModel, user_model: UserModel
) -> ModelWithAccessInfo:
    return ModelWithAccessInfo.model_validate(
        ModelStore(db).serialize_model_with_access(
            db_model, user_model, requesting_user_id=int(user.id)
        )
    )


def _normalize_provider_model_id(model_id: str) -> str:
    """Normalize provider model IDs for matching."""

    normalized = model_id.strip()
    if normalized.startswith("models/"):
        return normalized[7:]
    return normalized


def _find_provider_model(
    models: List[dict[str, Any]], target_model_name: str
) -> Optional[dict[str, Any]]:
    """Find a provider model entry by ID after normalizing provider-specific prefixes."""

    normalized_target = _normalize_provider_model_id(target_model_name)
    for model in models:
        model_id = str(model.get("id", "")).strip()
        if _normalize_provider_model_id(model_id) == normalized_target:
            return model
    return None


def _validate_requested_abilities(
    requested_abilities: Optional[List[str]], provider_model: Optional[dict[str, Any]]
) -> None:
    """Validate that the fetched provider model supports the requested abilities."""

    if not requested_abilities or not provider_model:
        return

    available_abilities = provider_model.get("abilities") or provider_model.get(
        "model_ability"
    )
    if not available_abilities:
        return

    available = {str(ability) for ability in available_abilities}
    missing = sorted(set(requested_abilities) - available)
    if missing:
        raise ValueError(
            f"Model '{provider_model.get('id', '')}' does not support abilities: {', '.join(missing)}"
        )


def _model_has_ability(model: Any, ability: str) -> bool:
    abilities = getattr(model, "abilities", None) or []
    if isinstance(abilities, str):
        return ability in abilities
    if not isinstance(abilities, (list, tuple, set)):
        return False
    return ability in {str(item) for item in abilities}


def _iter_accessible_asr_models(db: Session, user: User) -> list[DBModel]:
    from ..services.model_service import (
        _get_visible_user_ids,
        build_user_model_visibility_filter,
    )

    user_id = int(user.id)
    visible_ids = _get_visible_user_ids(db, user_id)
    rows = (
        db.query(DBModel, UserModel)
        .join(UserModel, DBModel.id == UserModel.model_id)
        .filter(
            DBModel.category == "speech",
            DBModel.is_active,
            build_user_model_visibility_filter(user_id, visible_ids),
        )
        .order_by(
            (UserModel.user_id == user_id).desc(),
            UserModel.is_owner.desc(),
            DBModel.id.asc(),
        )
        .all()
    )

    models: list[DBModel] = []
    seen_model_ids: set[int] = set()
    for db_model, _user_model in rows:
        model_pk = int(db_model.id)
        if (
            model_pk in seen_model_ids
            or not _model_has_ability(db_model, "asr")
            or not supports_batch_asr(db_model)
        ):
            continue
        seen_model_ids.add(model_pk)
        models.append(db_model)
    return models


def _resolve_asr_model_for_transcription(
    db: Session,
    user: User,
    requested_model_id: Optional[str] = None,
) -> DBModel:
    if requested_model_id:
        _, db_model, _user_model = _resolve_accessible_model(
            db, user, requested_model_id
        )
        if (
            db_model.category != "speech"
            or not _model_has_ability(db_model, "asr")
            or not supports_batch_asr(db_model)
        ):
            raise HTTPException(
                status_code=400,
                detail="Selected model does not support ASR transcription",
            )
        return db_model

    user_id = int(user.id)
    asr_default = (
        db.query(UserDefaultModel)
        .join(DBModel, UserDefaultModel.model_id == DBModel.id)
        .filter(
            UserDefaultModel.user_id == user_id,
            UserDefaultModel.config_type == "asr",
            DBModel.is_active,
        )
        .first()
    )
    default_model: Optional[DBModel] = None
    if asr_default and asr_default.model:
        default_model = cast(DBModel, asr_default.model)
        if not _model_has_ability(default_model, "asr") or not supports_batch_asr(
            default_model
        ):
            default_model = None

    if default_model:
        try:
            _resolve_accessible_model(db, user, str(default_model.model_id))
            return default_model
        except HTTPException:
            logger.warning(
                "Ignoring invisible default ASR model %s for user %s",
                default_model.model_id,
                user_id,
            )

    accessible_models = _iter_accessible_asr_models(db, user)
    if accessible_models:
        return accessible_models[0]

    raise HTTPException(status_code=404, detail="No ASR model is configured")


def _format_from_upload(file: UploadFile) -> Optional[str]:
    filename = file.filename or ""
    if "." in filename:
        suffix = filename.rsplit(".", 1)[-1].strip().lower()
        if suffix:
            return suffix

    content_type = (file.content_type or "").lower()
    if "/" in content_type:
        subtype = content_type.split("/", 1)[1].split(";", 1)[0].strip()
        if subtype:
            return "mp3" if subtype == "mpeg" else subtype
    return None


async def _read_transcribe_upload_with_size_limit(file: UploadFile) -> bytes:
    audio_bytes = await file.read(MAX_TRANSCRIBE_UPLOAD_BYTES + 1)
    if len(audio_bytes) > MAX_TRANSCRIBE_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Audio file is too large")
    return audio_bytes


def _validate_ark_video_base_url(
    category: Optional[str], provider: str, base_url: Optional[str]
) -> None:
    """Reject an Ark video endpoint at save time with a 4xx.

    The client refuses the same URL before any request; this only moves the
    error to where the user can fix it. An empty base_url uses the default.
    """
    from xagent.core.model.video.ark import (
        ARK_VIDEO_PROVIDERS,
        validate_ark_base_url,
    )

    # A stored row may still carry a provider alias such as "ark".
    provider = canonical_provider_name(provider)
    if category != "video" or provider not in ARK_VIDEO_PROVIDERS or not base_url:
        return
    try:
        validate_ark_base_url(base_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _validate_provider_model_name(provider: str, model_name: str) -> None:
    """Validate provider-specific curated model names before saving."""

    if canonical_provider_name(provider) == ROUTER_PROVIDER:
        raise HTTPException(
            status_code=400,
            detail="The router provider is managed through the Auto configuration.",
        )
    if canonical_provider_name(provider) != "deepseek":
        return

    if model_name not in DEEPSEEK_SUPPORTED_MODELS:
        supported = ", ".join(DEEPSEEK_SUPPORTED_MODELS)
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported DeepSeek model '{model_name}'. Supported models: {supported}",
        )


async def _validate_provider_model_listing(
    provider: str,
    model_name: str,
    api_key: Optional[str],
    base_url: Optional[str],
    timeout_seconds: float,
    requested_abilities: Optional[List[str]] = None,
) -> None:
    """Validate provider connectivity by fetching the provider model list.

    ``timeout_seconds`` is the caller's connection-test budget
    (``_CONNECTION_TEST_TIMEOUT_SECONDS`` in ``test_model_connection``), not
    a separate value owned by this function -- it must be threaded through
    rather than re-hardcoded here, or the outer ``wait_for`` around this call
    and this one can silently diverge. The aiohttp transport-level ``total``
    timeout inside ``fetch_models_from_provider`` (30s, in
    ``model_list_service.py``) is a different, lower-level bound and is
    unaffected by this parameter.
    """

    import asyncio

    from ..services.model_list_service import (
        PROVIDER_FETCHERS,
        fetch_models_from_provider,
    )

    provider_id = provider.lower().strip()
    if provider_id not in PROVIDER_FETCHERS:
        raise ValueError(
            f"Connection test is not supported for provider '{provider}' in this category yet"
        )

    models = await asyncio.wait_for(
        fetch_models_from_provider(provider, api_key or "", base_url),
        timeout=timeout_seconds,
    )
    # "auto" is a virtual OpenRouter model routed in-process by xrouter-llm; it is
    # not a real OpenRouter slug, so the fetch above only confirms connectivity —
    # skip the model-membership and per-model ability checks.
    if is_auto_router_model(provider, model_name):
        return
    provider_model = _find_provider_model(models, model_name)
    if provider_model is None:
        raise ValueError(f"Model '{model_name}' was not found in provider '{provider}'")

    _validate_requested_abilities(requested_abilities, provider_model)


def _is_default_config_type_compatible(model: Any, config_type: str) -> bool:
    category_by_config_type = {
        "general": "llm",
        "small_fast": "llm",
        "visual": "llm",
        "compact": "llm",
        "embedding": "embedding",
        "image": "image",
        "image_edit": "image",
        "video": "video",
        "asr": "speech",
        "tts": "speech",
        "speech": "speech",
        "sound_effect": "sound_effect",
        "music": "music",
        "rerank": "rerank",
    }

    expected_category = category_by_config_type.get(config_type)
    if expected_category is None:
        return False
    current_category = str(getattr(model, "category", ""))
    if current_category != expected_category:
        return False
    if config_type in {"asr", "speech"} and not supports_batch_asr(model):
        return False

    abilities = getattr(model, "abilities", None) or []
    if not isinstance(abilities, list):
        abilities = []

    required_abilities_by_config_type = {
        "visual": {"vision"},
        "image_edit": {"edit"},
        "video": {"generate"},
        "asr": {"asr"},
        "tts": {"tts"},
        "speech": {"asr", "tts"},
        "sound_effect": {"generate"},
        "music": {"generate"},
    }

    required_abilities = required_abilities_by_config_type.get(config_type)
    if not required_abilities:
        return True

    current_abilities = {str(ability) for ability in abilities}
    return required_abilities.issubset(current_abilities)


@model_router.post("/", response_model=ModelWithAccessInfo)
@model_router.post("/register", response_model=ModelWithAccessInfo)
async def create_model(
    model: ModelCreate,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> ModelWithAccessInfo:
    """Create a new model configuration"""

    # Debug logging
    logger.info(f"🔍 Creating model: {model.model_id}")
    logger.info(f"  Category: {model.category}")
    logger.info(f"  Provider: {model.model_provider}")
    logger.info(f"  Abilities: {model.abilities}")
    logger.info(f"  Model name: {model.model_name}")

    if is_platform_model_id(model.model_id):
        raise HTTPException(
            status_code=403,
            detail="Model IDs beginning with 'platform/' are reserved",
        )
    if is_reserved_auto_router_model_id(model.model_id):
        raise HTTPException(
            status_code=403,
            detail="Model IDs beginning with 'auto-router-' are reserved",
        )

    # Check if model_id already exists
    model_storage = CoreStorage(db, DBModel)

    if model_storage.exists(model.model_id):
        raise HTTPException(status_code=400, detail="Model ID already exists")

    # Only users with sharing permission can share models
    if model.share_with_users and not _can_user_share(user):
        raise HTTPException(
            status_code=403,
            detail="Only administrators can share models with all users",
        )

    model_provider = canonical_provider_name(model.model_provider)
    base_url = model.base_url or default_base_url_for_provider(model_provider)
    if (
        model.category == "video"
        and model_provider == "volcengine-ark"
        and not model.base_url
        and model.model_name.startswith("dreamina-")
    ):
        from xagent.core.model.video.ark import ARK_BYTEPLUS_BASE_URL

        base_url = ARK_BYTEPLUS_BASE_URL
    _validate_provider_model_name(model_provider, model.model_name)
    _validate_ark_video_base_url(model.category, model_provider, base_url)
    bedrock_api_key = model.api_key or ""
    if model_provider == "bedrock":
        if model.category != "llm":
            raise HTTPException(
                status_code=400,
                detail="Amazon Bedrock is supported only for LLM configurations",
            )
        bedrock_api_key = _normalize_bedrock_api_key(
            model.bedrock_auth_mode, model.api_key
        )
        try:
            validate_bedrock_settings(
                region=model.bedrock_region,
                auth_mode=model.bedrock_auth_mode,
                api_key=bedrock_api_key,
                endpoint_url=base_url,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _validate_web_bedrock_credentials(
            user=user,
            auth_mode=model.bedrock_auth_mode,
            endpoint_url=base_url,
        )

    if model.category == "llm":
        config: ModelConfig = ChatModelConfig(
            id=model.model_id,
            model_name=model.model_name,
            model_provider=model_provider,
            base_url=base_url,
            api_key=bedrock_api_key,
            default_temperature=model.temperature,
            context_window=model.context_window,
            openrouter_provider_only=model.openrouter_provider_only,
            openrouter_zdr=model.openrouter_zdr,
            openrouter_data_collection=model.openrouter_data_collection,
            timeout=180.0,
            abilities=model.abilities,
            description=model.description,
            bedrock_region=model.bedrock_region,
            bedrock_auth_mode=model.bedrock_auth_mode,
        )
    elif model.category == "embedding":
        config = EmbeddingModelConfig(
            id=model.model_id,
            model_name=model.model_name,
            model_provider=model_provider,
            base_url=base_url,
            api_key=model.api_key or "",
            timeout=180.0,
            abilities=model.abilities,
            description=model.description,
            dimension=model.dimension,
        )
    elif model.category == "image":
        config = ImageModelConfig(
            id=model.model_id,
            model_name=model.model_name,
            model_provider=model_provider,
            base_url=base_url,
            api_key=model.api_key or "",
            default_temperature=model.temperature,
            timeout=180.0,
            abilities=model.abilities,
            description=model.description,
        )
    elif model.category == "video":
        config = VideoModelConfig(
            id=model.model_id,
            model_name=model.model_name,
            model_provider=model_provider,
            base_url=base_url,
            api_key=model.api_key or "",
            timeout=1800.0,
            abilities=model.abilities or ["generate"],
            description=model.description,
        )
    elif model.category == "speech":
        from xagent.core.model.model import SpeechModelConfig

        config = SpeechModelConfig(
            id=model.model_id,
            model_name=model.model_name,
            model_provider=model_provider,
            base_url=base_url,
            api_key=model.api_key or "",
            timeout=180.0,
            abilities=model.abilities,
            description=model.description,
            language=model.language,
            voice=model.voice,
            format=model.format,
            sample_rate=model.sample_rate,
        )
    elif model.category == "sound_effect":
        config = SoundEffectModelConfig(
            id=model.model_id,
            model_name=model.model_name,
            model_provider=model_provider,
            base_url=base_url,
            api_key=model.api_key or "",
            timeout=180.0,
            abilities=model.abilities or ["generate"],
            description=model.description,
        )
    elif model.category == "music":
        config = MusicModelConfig(
            id=model.model_id,
            model_name=model.model_name,
            model_provider=model_provider,
            base_url=base_url,
            api_key=model.api_key or "",
            timeout=600.0,
            abilities=model.abilities or ["generate"],
            description=model.description,
        )
    elif model.category == "rerank":
        # DashScope rerank has model-family-specific endpoints; let the
        # adapter derive the correct URL when the form leaves it blank.
        from xagent.core.model.rerank.dashscope import _default_url_for

        rerank_base_url = base_url
        if model_provider == "dashscope" and model.model_name:
            rerank_base_url = _default_url_for(model.model_name)

        config = RerankModelConfig(
            id=model.model_id,
            model_name=model.model_name,
            model_provider=model_provider,
            base_url=rerank_base_url,
            api_key=model.api_key or "",
            timeout=180.0,
            abilities=model.abilities,
            description=model.description,
            top_n=model.top_n,
            instruct=model.instruct,
        )
    else:
        raise HTTPException(status_code=400, detail="Invalid model category")

    model_storage.store(config)

    db_model = model_storage.get_db_model(model.model_id)
    assert db_model

    # Create user model relationship
    is_share: bool = model.share_with_users and _can_user_share(user)
    ModelStore(db).create_user_model_link(
        user_id=int(user.id),
        model_id=int(db_model.id),
        is_shared=is_share,
    )

    # No pre-creation for other users — dynamic discovery handles visibility.

    assert db_model

    # Create response object with proper field mapping
    response_data = {
        "id": db_model.id,
        "model_id": db_model.model_id,
        "category": db_model.category,
        "model_provider": db_model.model_provider,
        "model_name": db_model.model_name,
        "base_url": db_model.base_url,
        "bedrock_region": db_model.bedrock_region,
        "bedrock_auth_mode": db_model.bedrock_auth_mode,
        "language": db_model.language,
        "voice": db_model.voice,
        "format": db_model.format,
        "sample_rate": db_model.sample_rate,
        "temperature": db_model.temperature,
        "context_window": db_model.context_window,
        "openrouter_provider_only": db_model.openrouter_provider_only,
        "openrouter_zdr": bool(db_model.openrouter_zdr),
        "openrouter_data_collection": db_model.openrouter_data_collection,
        "dimension": db_model.dimension,
        "abilities": db_model.abilities,
        "description": db_model.description,
        "created_at": db_model.created_at.isoformat() if db_model.created_at else None,
        "updated_at": db_model.updated_at.isoformat() if db_model.updated_at else None,
        "is_active": db_model.is_active,
        "is_owner": True,
        "can_edit": True,
        "can_delete": True,
        "is_shared": is_share,
    }
    return ModelWithAccessInfo.model_validate(response_data)


@model_router.get("/", response_model=List[ModelWithAccessInfo])
async def list_models(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    model_provider: Optional[str] = Query(None, description="Filter by model type"),
    category: Optional[str] = Query(
        None, description="Filter by category (llm, image)"
    ),
    is_active: Optional[bool] = Query(True, description="Filter by active status"),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> List[ModelWithAccessInfo]:
    """List all model configurations accessible to the current user"""
    return ModelStore(db).list_models(
        user_id=int(user.id),
        skip=skip,
        limit=limit,
        model_provider=model_provider,
        category=category,
        is_active=is_active,
    )


@model_router.get("/auto-config/profiles", response_model=List[RouterProfileResponse])
async def get_auto_model_profiles(
    _user: User = Depends(get_current_user),
) -> List[RouterProfileResponse]:
    """List xrouter profiles that saved LLM configurations can bind to."""

    try:
        return [
            RouterProfileResponse.model_validate(profile)
            for profile in list_router_profiles()
        ]
    except AutoModelDependencyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@model_router.get("/auto-config", response_model=AutoModelConfigResponse)
async def get_auto_model_config(
    db: Session = Depends(get_db), user: User = Depends(get_current_user)
) -> AutoModelConfigResponse:
    """Get the current user's fixed Auto model configuration."""

    service = AutoModelService(db)
    try:
        return AutoModelConfigResponse.model_validate(
            service.serialize_config(
                service.get_config(int(user.id)), user_id=int(user.id)
            )
        )
    except AutoModelConfigurationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@model_router.put("/auto-config", response_model=AutoModelConfigResponse)
async def update_auto_model_config(
    request: AutoModelConfigUpdate,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> AutoModelConfigResponse:
    """Create or replace the current user's fixed Auto model configuration."""

    service = AutoModelService(db)
    try:
        config = service.upsert_config(user_id=int(user.id), request=request)
        return AutoModelConfigResponse.model_validate(
            service.serialize_config(config, user_id=int(user.id))
        )
    except AutoModelDependencyError as exc:
        db.rollback()
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except AutoModelConfigurationError as exc:
        db.rollback()
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@model_router.get("/user-default")
async def get_user_default_models(
    db: Session = Depends(get_db), user: User = Depends(get_current_user)
) -> list:
    """Get all user's default model configurations with per-type admin fallback"""
    try:
        return ModelStore(db).get_user_default_models(user)
    except Exception as e:
        # Log the exception itself: the record factory masks its credential
        # shapes with the full [REDACTED] marker. safe_error is for the
        # response only.
        logger.error("Error getting user default models: %s", e)
        # Return an empty list even if an error occurs, instead of 404
        return []


@model_router.get("/by-id/{model_id:path}", response_model=ModelWithAccessInfo)
async def get_model_by_path(
    model_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)
) -> ModelWithAccessInfo:
    """Get a specific model configuration, including slash-containing model IDs."""

    _, db_model, user_model = _resolve_accessible_model(db, user, model_id)
    return ModelWithAccessInfo.model_validate(
        ModelStore(db).serialize_model_with_access(
            db_model, user_model, requesting_user_id=int(user.id)
        )
    )


@model_router.put("/by-id/{model_id:path}", response_model=ModelWithAccessInfo)
async def update_model_by_path(
    model_id: str,
    model_update: ModelUpdate,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> ModelWithAccessInfo:
    """Update a model configuration, including slash-containing model IDs."""

    return await update_model(model_id, model_update, db, user)


@model_router.delete("/by-id/{model_id:path}")
async def delete_model_by_path(
    model_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)
) -> dict:
    """Delete a model configuration, including slash-containing model IDs."""

    return await delete_model(model_id, db, user)


@model_router.post("/test-connection", response_model=ModelTestResponse)
async def test_model_connection(
    request: ModelConnectionTestRequest,
    user: User = Depends(get_current_user),
) -> ModelTestResponse:
    """Test connection with provided model parameters before saving."""
    from xagent.core.model.chat.basic.adapter import create_base_llm
    from xagent.core.model.embedding.adapter import create_embedding_adapter
    from xagent.core.model.image.adapter import create_image_model
    from xagent.core.model.xinference_base import BaseXinferenceModel

    start_time = time.time()
    timeout_seconds = _CONNECTION_TEST_TIMEOUT_SECONDS
    try:
        provider = canonical_provider_name(request.model_provider)
        base_url = request.base_url or default_base_url_for_provider(provider)
        if (
            request.category == "video"
            and provider == "volcengine-ark"
            and not request.base_url
            and request.model_name.startswith("dreamina-")
        ):
            from xagent.core.model.video.ark import ARK_BYTEPLUS_BASE_URL

            base_url = ARK_BYTEPLUS_BASE_URL

        if request.category == "llm":
            # For some reasoning models (like o1, o3, claude reasoning variants), temperature might be deprecated
            # and max_tokens might be replaced by max_completion_tokens. We use a more minimal test strategy here.
            is_reasoning_model = _is_known_reasoning_model(request.model_name)
            is_deepseek_model = provider == "deepseek"

            connection_api_key = request.api_key
            if provider == "bedrock":
                connection_api_key = _normalize_bedrock_api_key(
                    request.bedrock_auth_mode, request.api_key
                )

            config_kwargs: dict[str, Any] = {
                "id": "test-model",
                "model_provider": provider,
                "model_name": request.model_name,
                "api_key": connection_api_key,
                "base_url": base_url,
                "bedrock_region": request.bedrock_region,
                "bedrock_auth_mode": request.bedrock_auth_mode,
                "openrouter_provider_only": request.openrouter_provider_only,
                "openrouter_zdr": request.openrouter_zdr,
                "openrouter_data_collection": request.openrouter_data_collection,
            }

            if provider == "bedrock":
                validate_bedrock_settings(
                    region=request.bedrock_region,
                    auth_mode=request.bedrock_auth_mode,
                    api_key=connection_api_key,
                    endpoint_url=base_url,
                )
                _validate_web_bedrock_credentials(
                    user=user,
                    auth_mode=request.bedrock_auth_mode,
                    endpoint_url=base_url,
                )

            # Forward temperature only if the caller explicitly set one and
            # the model isn't a known reasoning model that rejects it.
            if not is_reasoning_model and request.temperature is not None:
                config_kwargs["default_temperature"] = request.temperature

            config = ChatModelConfig(**config_kwargs)
            llm = create_base_llm(config)

            # Keep ordinary probes cheap. Reasoning models use the adapter or
            # saved configuration's default because their reasoning and final
            # answer share the output budget; a tiny explicit cap can expire
            # before any user-visible text is produced.
            chat_kwargs = _connection_test_chat_kwargs(provider, request.model_name)
            if is_deepseek_model:
                chat_kwargs["thinking"] = {"type": "disabled"}

            await asyncio.wait_for(
                llm.chat([{"role": "user", "content": "Hello"}], **chat_kwargs),
                timeout=timeout_seconds,
            )

        elif request.category == "embedding":
            embedding_config = EmbeddingModelConfig(
                id="test-model",
                # An unsaved model has no configured id to bill under.
                billing_model_id="",
                model_provider=provider,
                model_name=request.model_name,
                api_key=request.api_key,
                base_url=base_url,
                dimension=request.dimension or 1536,
                abilities=request.abilities or ["embedding"],
            )
            embedding_model = create_embedding_adapter(embedding_config)
            # The probe is a real provider call, recorded for the operator.
            # The scope lives in the thread, which outlives a timeout.
            await asyncio.wait_for(
                asyncio.to_thread(
                    run_in_usage_scope,
                    int(user.id),
                    "model_probe",
                    (),
                    embedding_model.encode,
                    "hello",
                ),
                timeout=timeout_seconds,
            )

        elif request.category == "image":
            image_config = ImageModelConfig(
                id="test-model",
                model_provider=provider,
                model_name=request.model_name,
                api_key=request.api_key,
                base_url=base_url,
                abilities=request.abilities or ["generate"],
            )
            create_image_model(image_config)
            await asyncio.wait_for(
                _validate_provider_model_listing(
                    provider=provider,
                    model_name=request.model_name,
                    api_key=request.api_key,
                    base_url=base_url,
                    timeout_seconds=timeout_seconds,
                    requested_abilities=request.abilities,
                ),
                timeout=timeout_seconds,
            )

        elif request.category == "video":
            from xagent.core.model.video.adapter import create_video_model

            video_config = VideoModelConfig(
                id="test-model",
                model_name=request.model_name,
                model_provider=provider,
                api_key=request.api_key,
                base_url=base_url,
                abilities=request.abilities or ["generate"],
                timeout=1800.0,
            )
            video_model = create_video_model(video_config)
            validator = getattr(video_model, "validate_configuration", None)
            if callable(validator):
                validator()

        elif request.category == "speech":
            if provider not in {"xinference", "elevenlabs"}:
                raise ValueError(
                    f"Unsupported speech provider for testing: {request.model_provider}"
                )

            if provider == "elevenlabs":
                requested_abilities = request.abilities
                unsupported_abilities = sorted(
                    set(requested_abilities or []) - {"asr", "tts"}
                )
                if unsupported_abilities:
                    raise ValueError(
                        "ElevenLabs speech connection test only supports ASR/TTS abilities: "
                        + ", ".join(unsupported_abilities)
                    )
            else:
                requested_abilities = request.abilities or ["asr"]

            await asyncio.wait_for(
                _validate_provider_model_listing(
                    provider=provider,
                    model_name=request.model_name,
                    api_key=request.api_key,
                    base_url=base_url,
                    timeout_seconds=timeout_seconds,
                    requested_abilities=requested_abilities,
                ),
                timeout=timeout_seconds,
            )

            if provider == "elevenlabs":
                response_time = time.time() - start_time
                return ModelTestResponse(
                    model_id=request.model_name,
                    status="passed",
                    response_time=response_time,
                    message="Connection successful",
                    error=None,
                )

            probe_model = BaseXinferenceModel(
                model=request.model_name,
                model_uid=request.model_name,
                base_url=base_url,
                api_key=request.api_key or None,
            )
            try:
                await asyncio.wait_for(
                    probe_model._ensure_model_handle(), timeout=timeout_seconds
                )
            finally:
                await probe_model.aclose()

        elif request.category == "sound_effect":
            if provider != "elevenlabs":
                raise ValueError(
                    "Sound effect connection testing currently supports ElevenLabs"
                )
            from xagent.core.model.sound_effect import create_sound_effect_model

            sound_effect_model = create_sound_effect_model(
                SoundEffectModelConfig(
                    id="test-model",
                    model_name=request.model_name,
                    model_provider=provider,
                    api_key=request.api_key,
                    base_url=base_url,
                    abilities=request.abilities or ["generate"],
                )
            )
            try:
                await asyncio.wait_for(
                    sound_effect_model.validate_connection(), timeout=timeout_seconds
                )
            finally:
                await sound_effect_model.aclose()

        elif request.category == "music":
            if provider != "elevenlabs":
                raise ValueError(
                    "Music connection testing currently supports ElevenLabs"
                )
            from xagent.core.model.music import create_music_model

            music_model = create_music_model(
                MusicModelConfig(
                    id="test-model",
                    model_name=request.model_name,
                    model_provider=provider,
                    api_key=request.api_key,
                    base_url=base_url,
                    abilities=request.abilities or ["generate"],
                )
            )
            try:
                await asyncio.wait_for(
                    music_model.validate_connection(), timeout=timeout_seconds
                )
            finally:
                await music_model.aclose()

        elif request.category == "rerank":
            from xagent.core.model.rerank.adapter import _create_rerank_model
            from xagent.core.model.rerank.dashscope import _default_url_for

            # The DashScope rerank endpoint differs between model families
            # (qwen3-rerank uses the OpenAI-compatible URL, gte-rerank-v2
            # uses the legacy WebAPI). Derive the URL from the model name
            # so a stale ``base_url`` from the form cannot break the
            # connectivity probe.
            rerank_base_url = base_url
            if provider == "dashscope" and request.model_name:
                rerank_base_url = _default_url_for(request.model_name)

            rerank_config = RerankModelConfig(
                id="test-model",
                billing_model_id="",
                model_provider=provider,
                model_name=request.model_name,
                api_key=request.api_key,
                base_url=rerank_base_url,
                top_n=request.top_n,
                instruct=request.instruct,
            )
            rerank_model = _create_rerank_model(rerank_config)

            def _probe_rerank() -> list:
                return list(
                    rerank_model.compress(
                        documents=["hello", "world"],
                        query="hello",
                    )
                )

            await asyncio.wait_for(
                asyncio.to_thread(
                    run_in_usage_scope, int(user.id), "model_probe", (), _probe_rerank
                ),
                timeout=timeout_seconds,
            )

        else:
            raise ValueError(f"Unsupported category for testing: {request.category}")

        response_time = time.time() - start_time
        return ModelTestResponse(
            model_id=request.model_name,
            status="passed",
            response_time=response_time,
            message="Connection successful",
            error=None,
        )

    except HTTPException:
        raise
    except asyncio.TimeoutError:
        logger.error(f"Model connection test timed out for {request.model_name}")
        response_time = time.time() - start_time
        return ModelTestResponse(
            model_id=request.model_name,
            status="failed",
            response_time=response_time,
            message="Connection timed out",
            error=(
                f"The model did not respond within {int(timeout_seconds)} seconds "
                "(this application's waiting limit). Slow or reasoning-heavy "
                "models may need longer; the provider may still be healthy."
            ),
        )
    except Exception as e:
        # The response keeps the short ***suffix mask; the log line goes
        # through the record factory, which writes [REDACTED].
        safe_error = redact_sensitive_text(str(e))
        logger.error("Model connection test failed: %s", e)
        response_time = time.time() - start_time
        return ModelTestResponse(
            model_id=request.model_name,
            status="failed",
            response_time=response_time,
            message="Connection failed",
            error=safe_error,
        )


@model_router.get("/speech/voices")
async def list_speech_voices(
    model_id: str = Query(min_length=1, max_length=512),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> list[dict[str, str]]:
    """List selectable voices through an accessible configured TTS model."""
    _, config, _ = _resolve_accessible_model(db, user, model_id)
    if not config.is_active or not _passes_model_visibility_hook(
        db, int(user.id), config
    ):
        raise HTTPException(status_code=404, detail="Model not found")
    if config.category != "speech" or "tts" not in (config.abilities or []):
        raise HTTPException(status_code=400, detail="Select a speech synthesis model")
    try:
        model = get_tts_model_instance(config)
    except ValueError:
        raise HTTPException(
            status_code=400, detail="Invalid TTS model configuration"
        ) from None
    try:
        release_db_connection_if_clean(db)
        await model.get_streaming_capabilities()
        if not model.supports_voice_listing:
            raise HTTPException(
                status_code=400, detail="Voice listing is not supported"
            )
        voices = await asyncio.wait_for(model.list_available_voices(), timeout=30)
        return [
            {
                "voice_id": voice["voice_id"],
                "name": str(voice.get("name") or voice["voice_id"]),
            }
            for voice in voices
            if isinstance(voice.get("voice_id"), str)
            and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", voice["voice_id"])
        ]
    except HTTPException:
        raise
    except Exception as exc:
        key = getattr(model, "api_key", None)
        detail = str(exc).replace(key, "[REDACTED]") if key else str(exc)
        logger.warning("Speech voice listing failed: %s", redact_sensitive_text(detail))
        raise HTTPException(
            status_code=502, detail="Could not load available voices"
        ) from None
    finally:

        async def close() -> None:
            method = getattr(model, "aclose", None)
            if callable(method):
                result = method()
                if isawaitable(result):
                    await result

        await drain_async_task_cancellation_safe(asyncio.create_task(close()))


@model_router.post("/speech/transcribe")
async def transcribe_speech_input(
    file: UploadFile = File(...),
    model_id: Optional[str] = Form(None),
    language: Optional[str] = Form(None),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> dict[str, Any]:
    """Transcribe a short UI voice input clip with an accessible ASR model."""

    from xagent.core.model.asr.adapter import get_asr_model_instance

    try:
        audio_bytes = await _read_transcribe_upload_with_size_limit(file)
    finally:
        await file.close()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio file is empty")

    db_model = _resolve_asr_model_for_transcription(db, user, model_id)
    asr_model = get_asr_model_instance(db_model)
    try:
        # The provider records the transcription; this delivers it for the
        # requesting user, since no agent run is tracking it.
        async with usage_scope(
            int(user.id),
            usage_source="speech_transcribe",
            model_ids=(str(db_model.model_id),),
        ):
            result = await asyncio.wait_for(
                asr_model.transcribe(
                    audio_bytes,
                    language=language,
                    format=_format_from_upload(file),
                ),
                timeout=180.0,
            )
    except StandaloneUsageRefused:
        raise
    except asyncio.TimeoutError as exc:
        raise HTTPException(status_code=504, detail="Transcription timed out") from exc
    except Exception as exc:
        safe_error = redact_sensitive_text(str(exc))
        logger.error(
            "Speech transcription failed for model %s: %s", db_model.model_id, exc
        )
        raise HTTPException(
            status_code=500,
            detail=f"Speech transcription failed: {safe_error}",
        ) from exc
    finally:
        close = getattr(asr_model, "aclose", None)
        if callable(close):
            result_to_close = close()
            if isawaitable(result_to_close):
                await result_to_close

    text = getattr(result, "text", result)
    return {
        "text": str(text or ""),
        "model_id": db_model.model_id,
        "model_name": db_model.model_name,
    }


@model_router.post("/test", response_model=List[ModelTestResponse])
async def test_models(
    test_request: Optional[ModelTestRequest] = None,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> List[ModelTestResponse]:
    """Test model configurations"""

    from ..services.model_service import (
        _get_visible_user_ids,
        _passes_model_visibility_hook,
        build_user_model_visibility_filter,
    )

    model_storage = CoreStorage(db, DBModel)
    visible_ids = _get_visible_user_ids(db, int(user.id))

    if test_request and test_request.model_ids:
        # Test specific models that user has access to
        models = (
            db.query(DBModel)
            .join(UserModel, DBModel.id == UserModel.model_id)
            .filter(
                DBModel.model_id.in_(test_request.model_ids),
                DBModel.is_active,
                DBModel.model_provider != ROUTER_PROVIDER,
                build_user_model_visibility_filter(int(user.id), visible_ids),
            )
            .all()
        )
    else:
        # Test all active models that user has access to
        models = (
            db.query(DBModel)
            .join(UserModel, DBModel.id == UserModel.model_id)
            .filter(
                DBModel.is_active,
                DBModel.model_provider != ROUTER_PROVIDER,
                build_user_model_visibility_filter(int(user.id), visible_ids),
            )
            .all()
        )

    # A model the visibility hook hides from this user is never called on their behalf.
    models = [
        model
        for model in models
        if _passes_model_visibility_hook(db, int(user.id), model)
    ]
    if not models:
        return []

    test_results = []
    test_message = "Test message - are you working?"

    for model in models:
        start_time = time.time()

        try:
            llm = model_storage.get_llm_by_id(str(model.model_id))
            if not llm:
                test_results.append(
                    ModelTestResponse(
                        model_id=model.model_id,
                        status="failed",
                        response_time=None,
                        message="Failed to create LLM instance",
                        error="Unsupported model type",
                    )
                )
                continue

            # Test with a simple message. Keep ordinary probes cheap while
            # allowing reasoning models to use their configured/default output
            # budget so the probe reaches a final answer.
            test_messages = [{"role": "user", "content": test_message}]
            chat_kwargs = _connection_test_chat_kwargs(
                cast(str, model.model_provider), cast(str, model.model_name)
            )
            await llm.chat(test_messages, **chat_kwargs)
            response_time = time.time() - start_time

            test_results.append(
                ModelTestResponse(
                    model_id=model.model_id,
                    status="passed",
                    response_time=response_time,
                    message="Model test successful",
                    error=None,
                )
            )

        except Exception as e:
            response_time = time.time() - start_time
            safe_error = redact_sensitive_text(str(e))
            logger.error("Error testing model %s: %s", model.model_id, e)
            test_results.append(
                ModelTestResponse(
                    model_id=model.model_id,
                    status="failed",
                    response_time=response_time,
                    message="Model test failed",
                    error=safe_error,
                )
            )

    return test_results


@model_router.get("/types/available")
async def get_available_model_providers() -> dict:
    """Get available model providers"""

    return {
        "model_providers": [
            {
                "type": "openai",
                "name": "OpenAI",
                "description": "OpenAI API compatible models",
                "examples": ["gpt-4", "gpt-4o", "gpt-3.5-turbo"],
            },
            {
                "type": "zhipu",
                "name": "Zhipu AI",
                "description": "Zhipu AI models",
                "examples": ["glm-4", "glm-4-air", "glm-3-turbo"],
            },
            {
                "type": "deepseek",
                "name": "DeepSeek",
                "description": "DeepSeek v4 models with tool calling and thinking mode",
                "examples": ["deepseek-v4-flash", "deepseek-v4-pro"],
            },
        ]
    }


@model_router.get("/categories")
async def list_model_categories(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> dict:
    """List all model categories accessible to the current user"""

    from ..services.model_service import (
        _get_visible_user_ids,
        build_user_model_visibility_filter,
    )

    # Get distinct categories from user's accessible models
    visible_ids = _get_visible_user_ids(db, int(user.id))
    categories = (
        db.query(DBModel.category)
        .join(UserModel, DBModel.id == UserModel.model_id)
        .filter(build_user_model_visibility_filter(int(user.id), visible_ids))
        .filter(DBModel.is_active)
        .distinct()
        .all()
    )

    return {
        "categories": [cat[0] for cat in categories],
    }


@model_router.get("/providers")
async def list_model_providers(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> dict:
    """List all model providers accessible to the current user"""

    from ..services.model_service import (
        _get_visible_user_ids,
        build_user_model_visibility_filter,
    )

    # Get distinct providers from user's accessible models
    visible_ids = _get_visible_user_ids(db, int(user.id))
    providers = (
        db.query(DBModel.model_provider)
        .join(UserModel, DBModel.id == UserModel.model_id)
        .filter(build_user_model_visibility_filter(int(user.id), visible_ids))
        .filter(DBModel.is_active)
        .distinct()
        .all()
    )

    return {
        "providers": [prov[0] for prov in providers],
    }


@model_router.get("/abilities")
async def list_model_abilities(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> dict:
    """List all model abilities across accessible models"""

    from ..services.model_service import (
        _get_visible_user_ids,
        build_user_model_visibility_filter,
    )

    # Get all models to collect abilities
    visible_ids = _get_visible_user_ids(db, int(user.id))
    models = (
        db.query(DBModel)
        .join(UserModel, DBModel.id == UserModel.model_id)
        .filter(build_user_model_visibility_filter(int(user.id), visible_ids))
        .filter(DBModel.is_active)
        .all()
    )

    abilities_set: set[str] = set()
    for model in models:
        if model.abilities:
            abilities_set.update(model.abilities)

    return {
        "abilities": sorted(list(abilities_set)),
    }


@model_router.get("/summary")
async def get_models_summary(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> dict:
    """Get summary statistics of accessible models"""

    from ..services.model_service import (
        _get_visible_user_ids,
        build_user_model_visibility_filter,
    )

    # Get all accessible models
    visible_ids = _get_visible_user_ids(db, int(user.id))
    models = (
        db.query(DBModel)
        .join(UserModel, DBModel.id == UserModel.model_id)
        .filter(build_user_model_visibility_filter(int(user.id), visible_ids))
        .filter(DBModel.is_active)
        .all()
    )

    # Count by category
    category_counts: dict[str, int] = {}
    provider_counts: dict[str, int] = {}
    total_models = len(models)

    for model in models:
        # Count by category
        cat = str(model.category)
        prov = str(model.model_provider)
        category_counts[cat] = category_counts.get(cat, 0) + 1
        # Count by provider
        provider_counts[prov] = provider_counts.get(prov, 0) + 1

    return {
        "total_models": total_models,
        "by_category": category_counts,
        "by_provider": provider_counts,
    }


@model_router.get(
    "/default/{model_provider}", response_model=Optional[ModelWithAccessInfo]
)
async def get_default_model(
    model_provider: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> Optional[ModelWithAccessInfo]:
    """Get the default model for a specific type"""

    # Map model_provider to config_type
    config_type_map = {
        "llm": "general",
        "embedding": "embedding",
        "image": "image",
        "image_edit": "image_edit",
        "video": "video",
        "asr": "asr",
        "tts": "tts",
        "speech": "speech",
        "sound_effect": "sound_effect",
        "music": "music",
        "rerank": "rerank",
    }

    config_type = config_type_map.get(model_provider, "general")

    # Get user's default model configuration
    user_default = (
        db.query(UserDefaultModel)
        .join(DBModel, UserDefaultModel.model_id == DBModel.id)
        .filter(
            UserDefaultModel.user_id == user.id,
            UserDefaultModel.config_type == config_type,
            DBModel.is_active,
        )
        .first()
    )

    if not user_default:
        return None

    # Get user model relationship for access info (two-step: own or shared)

    from ..services.model_service import (
        _get_visible_user_ids,
        build_user_model_visibility_filter,
    )

    visible_ids = _get_visible_user_ids(db, int(user.id))
    user_model = (
        db.query(UserModel)
        .filter(
            UserModel.model_id == user_default.model_id,
            build_user_model_visibility_filter(int(user.id), visible_ids),
        )
        .first()
    )

    if not user_model:
        return None

    return _serialize_model_with_access(db, user, user_default.model, user_model)


@model_router.get("/default/general", response_model=Optional[ModelWithAccessInfo])
async def get_general_default_model(
    db: Session = Depends(get_db), user: User = Depends(get_current_user)
) -> Optional[ModelWithAccessInfo]:
    """Get the general default model (config_type='general')"""

    # Get user's default model configuration
    user_default = (
        db.query(UserDefaultModel)
        .join(DBModel, UserDefaultModel.model_id == DBModel.id)
        .filter(
            UserDefaultModel.user_id == user.id,
            UserDefaultModel.config_type == "general",
            DBModel.is_active,
        )
        .first()
    )

    if not user_default:
        return None

    # Get user model relationship for access info (two-step: own or shared)

    from ..services.model_service import (
        _get_visible_user_ids,
        build_user_model_visibility_filter,
    )

    visible_ids = _get_visible_user_ids(db, int(user.id))
    user_model = (
        db.query(UserModel)
        .filter(
            UserModel.model_id == user_default.model_id,
            build_user_model_visibility_filter(int(user.id), visible_ids),
        )
        .first()
    )

    if not user_model:
        return None

    return _serialize_model_with_access(db, user, user_default.model, user_model)


@model_router.get("/default/small-fast", response_model=Optional[ModelWithAccessInfo])
async def get_small_fast_default_model(
    db: Session = Depends(get_db), user: User = Depends(get_current_user)
) -> Optional[ModelWithAccessInfo]:
    """Get the small/fast default model (config_type='small_fast')"""

    # Get user's default model configuration
    user_default = (
        db.query(UserDefaultModel)
        .join(DBModel, UserDefaultModel.model_id == DBModel.id)
        .filter(
            UserDefaultModel.user_id == user.id,
            UserDefaultModel.config_type == "small_fast",
            DBModel.is_active,
        )
        .first()
    )

    if not user_default:
        return None

    # Get user model relationship for access info (two-step: own or shared)

    from ..services.model_service import (
        _get_visible_user_ids,
        build_user_model_visibility_filter,
    )

    visible_ids = _get_visible_user_ids(db, int(user.id))
    user_model = (
        db.query(UserModel)
        .filter(
            UserModel.model_id == user_default.model_id,
            build_user_model_visibility_filter(int(user.id), visible_ids),
        )
        .first()
    )

    if not user_model:
        return None

    return _serialize_model_with_access(db, user, user_default.model, user_model)


@model_router.get("/default/visual", response_model=Optional[ModelWithAccessInfo])
async def get_visual_default_model(
    db: Session = Depends(get_db), user: User = Depends(get_current_user)
) -> Optional[ModelWithAccessInfo]:
    """Get the visual default model (config_type='visual')"""

    # Get user's default model configuration
    user_default = (
        db.query(UserDefaultModel)
        .join(DBModel, UserDefaultModel.model_id == DBModel.id)
        .filter(
            UserDefaultModel.user_id == user.id,
            UserDefaultModel.config_type == "visual",
            DBModel.is_active,
        )
        .first()
    )

    if not user_default:
        return None

    # Get user model relationship for access info (two-step: own or shared)

    from ..services.model_service import (
        _get_visible_user_ids,
        build_user_model_visibility_filter,
    )

    visible_ids = _get_visible_user_ids(db, int(user.id))
    user_model = (
        db.query(UserModel)
        .filter(
            UserModel.model_id == user_default.model_id,
            build_user_model_visibility_filter(int(user.id), visible_ids),
        )
        .first()
    )

    if not user_model:
        return None

    return _serialize_model_with_access(db, user, user_default.model, user_model)


@model_router.get("/default/compact", response_model=Optional[ModelWithAccessInfo])
async def get_compact_default_model(
    db: Session = Depends(get_db), user: User = Depends(get_current_user)
) -> Optional[ModelWithAccessInfo]:
    """Get the compact default model (config_type='compact')"""

    # Get user's default model configuration
    user_default = (
        db.query(UserDefaultModel)
        .join(DBModel, UserDefaultModel.model_id == DBModel.id)
        .filter(
            UserDefaultModel.user_id == user.id,
            UserDefaultModel.config_type == "compact",
            DBModel.is_active,
        )
        .first()
    )

    if not user_default:
        return None

    # Get user model relationship for access info (two-step: own or shared)

    from ..services.model_service import (
        _get_visible_user_ids,
        build_user_model_visibility_filter,
    )

    visible_ids = _get_visible_user_ids(db, int(user.id))
    user_model = (
        db.query(UserModel)
        .filter(
            UserModel.model_id == user_default.model_id,
            build_user_model_visibility_filter(int(user.id), visible_ids),
        )
        .first()
    )

    if not user_model:
        return None

    return _serialize_model_with_access(db, user, user_default.model, user_model)


@model_router.get("/default/embedding", response_model=Optional[ModelWithAccessInfo])
async def get_embedding_default_model(
    db: Session = Depends(get_db), user: User = Depends(get_current_user)
) -> Optional[ModelWithAccessInfo]:
    """Get the default embedding model (config_type='embedding')"""

    # Get user's default model configuration
    user_default = (
        db.query(UserDefaultModel)
        .join(DBModel, UserDefaultModel.model_id == DBModel.id)
        .filter(
            UserDefaultModel.user_id == user.id,
            UserDefaultModel.config_type == "embedding",
            DBModel.is_active,
        )
        .first()
    )

    if not user_default:
        return None

    # Get user model relationship for access info (two-step: own or shared)

    from ..services.model_service import (
        _get_visible_user_ids,
        build_user_model_visibility_filter,
    )

    visible_ids = _get_visible_user_ids(db, int(user.id))
    user_model = (
        db.query(UserModel)
        .filter(
            UserModel.model_id == user_default.model_id,
            build_user_model_visibility_filter(int(user.id), visible_ids),
        )
        .first()
    )

    if not user_model:
        return None

    return _serialize_model_with_access(db, user, user_default.model, user_model)


# User Default Model Configuration Endpoints


@model_router.post("/user-default", response_model=UserDefaultModelResponse)
async def set_user_default_model(
    config: UserDefaultModelCreate,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> UserDefaultModelResponse:
    """Set a user's default model configuration"""

    from ..services.model_service import (
        _get_visible_user_ids,
        build_user_model_visibility_filter,
    )

    # Check if user has access to the model (own or shared from visible users)
    visible_ids = _get_visible_user_ids(db, int(user.id))
    user_model = (
        db.query(UserModel)
        .filter(
            UserModel.model_id == config.model_id,
            build_user_model_visibility_filter(int(user.id), visible_ids),
        )
        .first()
    )

    if not user_model:
        raise HTTPException(status_code=404, detail="Model not found or access denied")

    # Get the model to check its abilities
    model = db.query(DBModel).filter(DBModel.id == config.model_id).first()
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")

    # Respect the config_type selected by the client so users can choose
    # distinct defaults for multi-capability speech models.
    config_type = config.config_type

    if not _is_default_config_type_compatible(model, config_type):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Config type '{config_type}' is incompatible with model category "
                f"'{model.category}'"
            ),
        )

    user_default = ModelStore(db).set_user_default_model(
        user_id=int(user.id),
        model_id=int(config.model_id),
        config_type=config_type,
        user_model=user_model,
    )

    # A user's default embedding model has no bearing on persistent memory:
    # the memory runtime consumes only the explicit global memory embedding
    # authority, and it never reloads it online.

    return UserDefaultModelResponse.model_validate(user_default)


@model_router.get(
    "/user-default/{config_type}", response_model=Optional[UserDefaultModelResponse]
)
async def get_user_default_model(
    config_type: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> Optional[UserDefaultModelResponse]:
    """Get a user's default model configuration for a specific type"""
    return ModelStore(db).get_user_default_model(int(user.id), config_type)


@model_router.delete("/user-default/{config_type}")
async def delete_user_default_model(
    config_type: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> dict:
    """Delete a user's default model configuration"""

    user_default = ModelStore(db).delete_user_default_model(
        user_id=int(user.id), config_type=config_type
    )

    if not user_default:
        raise HTTPException(status_code=404, detail="Default configuration not found")

    return {"message": "Default configuration deleted successfully"}


# ---------------------------------------------------------------------------
# Catch-all /{model_id} routes — MUST come after all fixed-path routes to
# avoid matching "categories", "providers", "summary", etc.
# ---------------------------------------------------------------------------


@model_router.get("/{model_id}", response_model=ModelWithAccessInfo)
async def get_model(
    model_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)
) -> ModelWithAccessInfo:
    """Get a specific model configuration"""
    _, db_model, user_model = _resolve_accessible_model(db, user, model_id)
    return ModelWithAccessInfo.model_validate(
        ModelStore(db).serialize_model_with_access(
            db_model, user_model, requesting_user_id=int(user.id)
        )
    )


@model_router.put("/{model_id}", response_model=ModelWithAccessInfo)
async def update_model(
    model_id: str,
    model_update: ModelUpdate,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> ModelWithAccessInfo:
    """Update a model configuration"""
    _, db_model_ref, user_model = _resolve_accessible_model(db, user, model_id)

    category_changes = (
        model_update.category is not None
        and model_update.category != db_model_ref.category
    )
    if db_model_ref.managed_by == PLATFORM_MODEL_MANAGER and category_changes:
        raise HTTPException(
            status_code=409,
            detail="The category of a platform-managed model is immutable",
        )
    if is_platform_model_id(db_model_ref.model_id) or (
        db_model_ref.managed_by == PLATFORM_MODEL_MANAGER
    ):
        raise HTTPException(
            status_code=403,
            detail="Platform model identities cannot be mutated by users",
        )

    # Permission: only owner can edit
    if user_model.user_id != user.id or not user_model.can_edit:
        raise HTTPException(status_code=403, detail="No permission to edit this model")

    # Get the database model
    db_model = user_model.model

    model_store = ModelStore(db)

    # Constraint 2: shared models cannot change category or abilities
    is_shared = model_store.model_has_shared_visibility(int(db_model.id))
    if is_shared:
        locked = []
        if (
            model_update.category is not None
            and model_update.category != db_model.category
        ):
            locked.append("category")
        if model_update.abilities is not None and set(model_update.abilities) != set(
            db_model.abilities or []
        ):
            locked.append("abilities")
        if locked:
            raise HTTPException(
                409,
                detail=f"Cannot change {' and '.join(locked)} of a shared model. Un-share first.",
            )

    share_with_users = model_update.share_with_users
    if share_with_users and not _can_user_share(user):
        raise HTTPException(
            status_code=403, detail="Only administrators can enable global sharing"
        )

    # Update model configuration in-place
    update_data = model_update.model_dump(exclude_unset=True)
    if "model_provider" in update_data:
        update_data["model_provider"] = canonical_provider_name(
            update_data["model_provider"]
        )
    effective_provider = update_data.get("model_provider", db_model.model_provider)
    provider_changed = effective_provider != db_model.model_provider
    if effective_provider != "openrouter":
        if (
            update_data.get("openrouter_provider_only") is not None
            or update_data.get("openrouter_zdr") is True
            or update_data.get("openrouter_data_collection") is not None
        ):
            raise HTTPException(
                status_code=400,
                detail="OpenRouter routing policy requires the openrouter provider",
            )
        if provider_changed:
            update_data["openrouter_provider_only"] = None
            update_data["openrouter_zdr"] = False
            update_data["openrouter_data_collection"] = None
    if effective_provider != "bedrock":
        update_data.pop("bedrock_region", None)
        update_data.pop("bedrock_auth_mode", None)
    effective_model_name = update_data.get("model_name", db_model.model_name)
    _validate_provider_model_name(effective_provider, effective_model_name)
    # Check the merged row whenever the endpoint identity changes: changing
    # only the category or the provider can turn a stored endpoint into an Ark
    # video endpoint. Other edits stay allowed, so a row saved before this
    # check can still be disabled or fixed; the client refuses it at use time.
    if {"base_url", "category", "model_provider"} & update_data.keys():
        _validate_ark_video_base_url(
            update_data.get("category", db_model.category),
            effective_provider,
            update_data.get("base_url", db_model.base_url),
        )
    clear_bedrock_api_key = False
    if effective_provider == "bedrock":
        effective_category = update_data.get("category", db_model.category)
        if effective_category != "llm":
            raise HTTPException(
                status_code=400,
                detail="Amazon Bedrock is supported only for LLM configurations",
            )
        bedrock_settings_changed = provider_changed or any(
            field in update_data
            for field in ("bedrock_region", "bedrock_auth_mode", "api_key", "base_url")
        )
        if provider_changed and "base_url" not in update_data:
            # A provider-specific endpoint must never cross the provider boundary.
            update_data["base_url"] = None
        if bedrock_settings_changed:
            stored_auth_mode = None if provider_changed else db_model.bedrock_auth_mode
            effective_auth_mode = resolve_bedrock_auth_mode(
                update_data.get("bedrock_auth_mode", stored_auth_mode),
                default="api_key",
            )
            if effective_auth_mode == "credentials_chain":
                effective_api_key = _normalize_bedrock_api_key(
                    effective_auth_mode, update_data.get("api_key")
                )
                clear_bedrock_api_key = True
            elif provider_changed:
                effective_api_key = update_data.get("api_key") or ""
            else:
                effective_api_key = update_data.get("api_key") or db_model.api_key
            effective_region = update_data.get(
                "bedrock_region", None if provider_changed else db_model.bedrock_region
            )
            effective_endpoint = update_data.get(
                "base_url", None if provider_changed else db_model.base_url
            )
            try:
                validate_bedrock_settings(
                    region=effective_region,
                    auth_mode=effective_auth_mode,
                    api_key=effective_api_key,
                    endpoint_url=effective_endpoint,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            _validate_web_bedrock_credentials(
                user=user,
                auth_mode=effective_auth_mode,
                endpoint_url=effective_endpoint,
            )
            update_data["bedrock_auth_mode"] = effective_auth_mode
            if clear_bedrock_api_key:
                update_data["api_key"] = ""
    effective_category = update_data.get("category", db_model.category)
    identity_fields = ["model_provider", "model_name", "base_url"]
    if effective_provider == "openrouter":
        identity_fields.extend(
            (
                "openrouter_provider_only",
                "openrouter_zdr",
                "openrouter_data_collection",
            )
        )
    if effective_provider == "bedrock":
        identity_fields.extend(("bedrock_region", "bedrock_auth_mode"))
    identity_changed = any(
        field in update_data and update_data[field] != getattr(db_model, field)
        for field in identity_fields
    )
    incompatible_with_auto = (
        identity_changed
        or effective_category != "llm"
        or is_auto_router_model(effective_provider, effective_model_name)
    )
    if incompatible_with_auto:
        own_auto_reference = (
            db.query(AutoModelCandidate.id)
            .join(
                AutoModelConfig,
                AutoModelConfig.id == AutoModelCandidate.config_id,
            )
            .filter(
                AutoModelCandidate.target_model_id == db_model.id,
                AutoModelConfig.user_id == int(user.id),
            )
            .first()
        )
        if own_auto_reference is not None:
            raise HTTPException(
                409,
                detail="Remove this model from your Auto configuration before changing its identity or category.",
            )
        model_store.prune_external_auto_references(
            model_id=int(db_model.id),
            owner_user_id=int(user.id),
        )

    auto_candidates = (
        db.query(AutoModelCandidate)
        .filter(AutoModelCandidate.target_model_id == db_model.id)
        .all()
    )
    # Sequential failover takes each candidate's modalities from its saved
    # target, so only routing-mode bindings must keep matching their profile.
    routing_candidates = [
        candidate for candidate in auto_candidates if candidate.config.mode == "routing"
    ]
    if routing_candidates and "abilities" in update_data:
        from ..services.auto_model_service import (
            UnknownAutoProfileError,
            load_router_profile_catalog,
            validate_candidate_modalities,
        )

        try:
            catalog = load_router_profile_catalog()
            for candidate in routing_candidates:
                try:
                    validate_candidate_modalities(
                        catalog,
                        str(candidate.routing_model_id),
                        update_data["abilities"] or [],
                    )
                except UnknownAutoProfileError:
                    # Routing skips a binding whose profile is not in the
                    # installed catalog, so that binding does not constrain
                    # this edit. A known profile still has to match.
                    continue
        except AutoModelConfigurationError as exc:
            raise HTTPException(409, detail=str(exc)) from exc
        except AutoModelDependencyError as exc:
            raise HTTPException(503, detail=str(exc)) from exc

    for field, value in update_data.items():
        # Don't update api_key with empty string
        if field == "api_key" and value == "":
            continue
        # Skip share_with_users as it's handled separately
        if field == "share_with_users":
            continue
        # Only set fields that exist on the model
        if hasattr(db_model, field):
            setattr(db_model, field, value)

    if effective_provider == "bedrock" and clear_bedrock_api_key:
        # The generic update contract treats an empty key as "keep the current
        # secret". Switching Bedrock to the AWS credential chain is the one
        # case where retaining the explicit token is both unnecessary and
        # surprising, so clear it deliberately.
        db_model.api_key = ""
    elif effective_provider != "bedrock":
        db_model.bedrock_region = None
        db_model.bedrock_auth_mode = None

    if auto_candidates:
        model_store.refresh_auto_model_abilities(
            [int(candidate.config_id) for candidate in auto_candidates]
        )

    if share_with_users is not None:
        try:
            model_store.set_model_sharing(
                user_id=int(user.id),
                db_model=db_model,
                user_model=user_model,
                share_with_users=share_with_users,
            )
        except ModelSharingConflictError as exc:
            raise HTTPException(409, detail=str(exc)) from exc
    else:
        model_store.commit_model_update(
            user_id=int(user.id),
            db_model=db_model,
            invalidate_globally=is_shared,
        )

    # Return updated model with access info
    return ModelWithAccessInfo.model_validate(
        model_store.serialize_model_with_access(
            db_model, user_model, requesting_user_id=int(user.id)
        )
    )


@model_router.delete("/{model_id}")
async def delete_model(
    model_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)
) -> dict:
    """Delete a model configuration"""
    model_storage, db_model, user_model = _resolve_accessible_model(db, user, model_id)

    if is_platform_model_id(db_model.model_id) or (
        db_model.managed_by == PLATFORM_MODEL_MANAGER
    ):
        raise HTTPException(
            status_code=403,
            detail="Platform model identities cannot be mutated by users",
        )

    # Permission: only owner can delete
    if user_model.user_id != user.id or not user_model.can_delete:
        raise HTTPException(
            status_code=403, detail="No permission to delete this model"
        )

    # Constraint 1: owner cannot delete own default model
    owner_defaults = (
        db.query(UserDefaultModel)
        .filter(
            UserDefaultModel.model_id == user_model.model.id,
            UserDefaultModel.user_id == user.id,
        )
        .count()
    )
    if owner_defaults > 0:
        raise HTTPException(
            409,
            detail="Cannot delete: you have this model as your default. Change default first.",
        )

    auto_references = (
        db.query(AutoModelCandidate)
        .join(
            AutoModelConfig,
            AutoModelConfig.id == AutoModelCandidate.config_id,
        )
        .filter(
            AutoModelCandidate.target_model_id == user_model.model.id,
            AutoModelConfig.user_id == int(user.id),
        )
        .count()
    )
    if auto_references > 0:
        raise HTTPException(
            409,
            detail="Cannot delete: this model is used by an Auto configuration.",
        )

    model_store = ModelStore(db)
    model_store.prune_external_auto_references(
        model_id=int(user_model.model.id),
        owner_user_id=int(user.id),
    )

    model_store.delete_model(model_storage=model_storage, user_model=user_model)

    return {"message": "Model deleted successfully"}


# Public endpoints (no authentication required)


@model_router.get("/public/list")
async def list_public_models(
    category: Optional[str] = Query(None, description="Filter by category"),
    provider: Optional[str] = Query(None, description="Filter by provider"),
    limit: int = Query(50, ge=1, le=100),
    db: Session = Depends(get_db),
) -> dict:
    """List public model information (no authentication required).

    Returns only basic model information without sensitive data like API keys.
    """

    query = db.query(DBModel).filter(DBModel.is_active)

    if category:
        query = query.filter(DBModel.category == category)
    if provider:
        query = query.filter(DBModel.model_provider == provider)

    models = query.limit(limit).all()

    result = []
    for model in models:
        model_data: dict[str, Any] = {
            "id": model.id,
            "model_id": model.model_id,
            "category": model.category,
            "model_provider": model.model_provider,
            "model_name": model.model_name,
            "abilities": model.abilities,
            "description": model.description,
        }
        # Add category-specific fields
        if model.category == "llm":
            model_data["temperature"] = model.temperature
            model_data["max_tokens"] = model.max_tokens
            model_data["context_window"] = model.context_window
        elif model.category == "embedding":
            model_data["dimension"] = model.dimension

        result.append(model_data)

    return {
        "models": result,
        "count": len(result),
    }


@model_router.get("/public/categories")
async def list_public_categories(
    db: Session = Depends(get_db),
) -> dict:
    """List all available model categories (no authentication required)."""

    categories = db.query(DBModel.category).filter(DBModel.is_active).distinct().all()

    return {
        "categories": [cat[0] for cat in categories],
    }


@model_router.get("/public/providers")
async def list_public_providers(
    db: Session = Depends(get_db),
) -> dict:
    """List all available model providers (no authentication required)."""

    providers = (
        db.query(DBModel.model_provider).filter(DBModel.is_active).distinct().all()
    )

    return {
        "providers": [prov[0] for prov in providers],
    }


@model_router.get("/public/summary")
async def get_public_summary(
    db: Session = Depends(get_db),
) -> dict:
    """Get public summary of available models (no authentication required)."""

    total_models = db.query(DBModel).filter(DBModel.is_active).count()

    # Count by category
    category_counts = {}
    for cat in [
        "llm",
        "embedding",
        "rerank",
        "image",
        "video",
        "speech",
        "sound_effect",
        "music",
    ]:
        count = (
            db.query(DBModel)
            .filter(DBModel.category == cat)
            .filter(DBModel.is_active)
            .count()
        )
        category_counts[cat] = count

    return {
        "total_models": total_models,
        "by_category": category_counts,
    }


# Provider model fetching endpoints


@model_router.get("/providers/supported")
async def list_supported_providers() -> dict:
    """Get list of supported model providers with their information."""

    from ..services.model_list_service import get_supported_providers

    providers = get_supported_providers()

    return {
        "providers": providers,
    }


@model_router.post("/providers/{provider}/models")
async def fetch_provider_models(
    provider: str,
    api_key: str = Body(...),
    base_url: Optional[str] = Body(None),
    category: Optional[str] = Body(None),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> dict:
    """Fetch available models from a specific provider.

    Requires the provider's API key. For providers like Azure OpenAI,
    base_url is also required. When category helps route to the correct fetcher
    for provider+category combinations (e.g. xinference+rerank).
    """
    api_key = api_key.strip()
    base_url = base_url.strip() if base_url else base_url

    # Validate provider
    from ..services.model_list_service import (
        PROVIDER_FETCHERS,
        fetch_models_from_provider,
    )

    # Try provider+category combination first (e.g. "xinference-rerank"),
    # then fallback to base provider name
    combined_key = f"{provider}-{category}" if category else None
    if combined_key and combined_key in PROVIDER_FETCHERS:
        provider_to_use = combined_key
    elif provider.lower() not in PROVIDER_FETCHERS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported provider: {provider}. Supported providers: {list(PROVIDER_FETCHERS.keys())}",
        )
    else:
        provider_to_use = provider.lower()

    # Providers that mark base_url as mandatory (e.g. Xinference,
    # OpenAI-Compatible) must not silently fall back to a provider-side
    # default when it's omitted, and neither may providers whose endpoint is
    # built from credential fields (an Azure resource): base_url carries it.
    # Both checks read the base provider, not a provider+category fetcher key.
    if not base_url and (
        provider_endpoint_kind(provider) != ENDPOINT_KIND_OFFICIAL
        or provider_requires_base_url(provider)
    ):
        raise HTTPException(
            status_code=400,
            detail=f"base_url is required for the {provider} provider",
        )

    try:
        models = await fetch_models_from_provider(
            provider_to_use,
            api_key,
            base_url,
            raise_on_error=(
                provider_compatibility_for_provider(provider_to_use)
                == "claude_compatible"
            ),
        )

        return {
            "provider": provider,
            "models": models,
            "count": len(models),
        }
    except Exception as e:
        from ...core.model.chat.basic.claude import (
            AnthropicAuthenticationError,
            ModelCatalogUnavailableError,
        )

        if isinstance(e, ModelCatalogUnavailableError):
            return {
                "provider": provider,
                "models": [],
                "count": 0,
                "catalog_unavailable": True,
                "warning": (
                    "This compatible endpoint does not provide a model catalog. "
                    "Enter the model name manually, then test the model connection."
                ),
            }
        if isinstance(e, AnthropicAuthenticationError):
            safe_error = redact_sensitive_text(str(e))
            logger.warning("Provider %s rejected its credentials: %s", provider, e)
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "provider_auth_failed",
                    "message": safe_error,
                    "upstream_status": e.status_code,
                },
            ) from e
        safe_error = redact_sensitive_text(str(e))
        logger.error("Error fetching models from %s: %s", provider, e)
        raise HTTPException(
            status_code=502,
            detail=f"Failed to fetch models from {provider}: {safe_error}",
        ) from e


@model_router.post("/providers/fetch")
async def fetch_multiple_providers_models(
    providers: List[str],
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> dict:
    """Fetch available models from multiple providers at once.

    Uses API keys from existing model configurations in the database.
    This endpoint will use the API keys stored in your configured models
    to fetch available models from each provider.
    """

    # Get all models configured for the user (own or shared from visible users)

    from ..services.model_list_service import (
        PROVIDER_FETCHERS,
        fetch_models_from_provider,
    )
    from ..services.model_service import (
        _get_visible_user_ids,
        build_user_model_visibility_filter,
    )

    visible_ids = _get_visible_user_ids(db, int(user.id))
    user_models = (
        db.query(DBModel)
        .join(UserModel, DBModel.id == UserModel.model_id)
        .filter(build_user_model_visibility_filter(int(user.id), visible_ids))
        .filter(DBModel.is_active)
        .filter(DBModel.api_key.isnot(None))
        .all()
    )

    # Group by provider
    provider_keys: dict[str, str] = {}
    provider_base_urls: dict[str, str] = {}

    for model in user_models:
        provider = str(model.model_provider).lower()
        # Use first available API key for each provider
        if provider not in provider_keys and model.api_key:
            provider_keys[provider] = str(model.api_key)
            if model.base_url:
                provider_base_urls[provider] = str(model.base_url)

    # Filter to requested providers
    if providers:
        provider_keys = {
            k: v
            for k, v in provider_keys.items()
            if k in [p.lower() for p in providers]
        }

    results: dict[str, Any] = {}

    for provider, api_key in provider_keys.items():
        if provider not in PROVIDER_FETCHERS:
            results[provider] = {"error": "Unsupported provider", "models": []}
            continue

        base_url = provider_base_urls.get(provider)

        try:
            models = await fetch_models_from_provider(provider, api_key, base_url)
            results[provider] = {
                "models": models,
                "count": len(models),
            }
        except Exception as e:
            safe_error = redact_sensitive_text(str(e))
            logger.error("Error fetching from %s: %s", provider, e)
            results[provider] = {
                "error": safe_error,
                "models": [],
            }

    return {
        "results": results,
    }
