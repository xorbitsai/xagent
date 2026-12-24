"""The vision catalog survives real task resolution.

``resolve_llms_from_names`` puts the general model in the vision slot when no
visual default is configured. That fallback must reach ``WebToolConfig`` and
``create_vision_tools`` with the selectable catalog still open, so a permitted
vision model is advertised and usable, while ``UnavailableVisionModel`` (the
explicit opt-out) keeps the catalog shut. Exercises the real resolver and the
real catalog loaders against an in-memory database rather than hand-built
doubles.
"""

from __future__ import annotations

from typing import List
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from xagent.core.model.chat.basic.base import BaseLLM
from xagent.core.model.chat.basic.call_boundary import UnavailableVisionModel
from xagent.core.tools.adapters.vibe.vision_tool import create_vision_tools
from xagent.web import models
from xagent.web.models.model import Model
from xagent.web.models.task import TaskStatus
from xagent.web.models.user import User, UserDefaultModel, UserModel
from xagent.web.services import llm_utils, model_service
from xagent.web.services.llm_utils import UserAwareModelStorage
from xagent.web.services.task_setup_snapshot import (
    RuntimeUserFields,
    TaskModelOverride,
    TaskSetupSnapshot,
    _TaskFields,
    apply_task_model_override,
)
from xagent.web.tools.config import WebToolConfig

GENERAL = "general-text-only"
VISION = "vision-capable"
IMAGE_ARGS = {"media": "https://example.test/image.png", "question": "What's here?"}


class RecordingLLM(BaseLLM):
    """A saved-model stand-in that records vision calls and never leaves disk."""

    def __init__(self, model_id: str, abilities: List[str]) -> None:
        self._model_id = model_id
        self._abilities = list(abilities)
        self.vision_chat = AsyncMock(return_value=f"{model_id} saw the image")

    @property
    def abilities(self) -> List[str]:
        return self._abilities

    @property
    def model_name(self) -> str:
        return self._model_id

    @property
    def supports_thinking_mode(self) -> bool:
        return False

    async def chat(self, messages, **kwargs):  # type: ignore[override]
        raise AssertionError(f"{self._model_id} must not be called for chat")


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("XAGENT_STORAGE_ROOT", str(tmp_path))
    monkeypatch.setattr(model_service, "_visible_user_ids_hook", None)
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )

    @event.listens_for(engine, "connect")
    def foreign_keys(conn, _):
        conn.execute("PRAGMA foreign_keys=ON")

    models.Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    db = factory()

    # Every saved model the resolver or the catalog instantiates becomes a
    # RecordingLLM keyed by its model_id; nothing contacts a provider.
    built: dict[str, RecordingLLM] = {}

    def fake_create_base_llm(config, *args, **kwargs):
        model_id = str(getattr(config, "id", "") or "")
        if not model_id:
            raise AssertionError(f"model config without id: {config!r}")
        instance = RecordingLLM(model_id, list(getattr(config, "abilities", []) or []))
        built[model_id] = instance
        return instance

    monkeypatch.setattr(llm_utils, "create_base_llm", fake_create_base_llm)

    consumer = User(username="consumer", password_hash="unused", is_admin=False)
    db.add(consumer)
    db.commit()

    def saved(model_id: str, abilities: List[str], *, default: str | None = None):
        row = Model(
            model_id=model_id,
            category="llm",
            model_provider="openai",
            model_name=model_id,
            api_key="fake-test-key",
            base_url="https://example.invalid/v1",
            abilities=abilities,
            is_active=True,
        )
        db.add(row)
        db.flush()
        db.add(
            UserModel(
                user_id=consumer.id,
                model_id=row.id,
                is_owner=True,
                can_edit=True,
                can_delete=True,
                is_shared=False,
            )
        )
        if default:
            db.add(
                UserDefaultModel(
                    user_id=consumer.id, model_id=row.id, config_type=default
                )
            )
        db.commit()

    # A general default exists; no visual default does, although a
    # vision-capable model is visible to the user.
    saved(GENERAL, ["chat", "tool_calling"], default="general")
    saved(VISION, ["chat", "vision"])

    yield type(
        "Env",
        (),
        {"db": db, "consumer": consumer, "built": built},
    )()
    db.close()
    engine.dispose()


def _resolve(env, vision_name: str | None = None) -> tuple[BaseLLM, BaseLLM | None]:
    """Run the real task resolution for a task naming a general model."""
    general, _, vision, _ = UserAwareModelStorage(env.db).resolve_llms_from_names(
        [GENERAL, None, vision_name, None], env.consumer.id
    )
    assert general is env.built[GENERAL]
    return general, vision


def _snapshot(vision_llm, general_llm, user_id: int) -> TaskSetupSnapshot:
    return TaskSetupSnapshot(
        task=_TaskFields(
            id=42,
            user_id=user_id,
            status=TaskStatus.PENDING,
            source="external",
            agent_id=None,
            agent_config={},
            model_name=None,
            compact_model_name=None,
            execution_mode="balanced",
            agent_type="standard",
        ),
        runtime_user=RuntimeUserFields(id=user_id, is_admin=False),
        has_reconstructable_history=False,
        task_pattern="react",
        task_llm=general_llm,
        task_fast_llm=general_llm,
        task_vision_llm=vision_llm,
        task_compact_llm=general_llm,
        agent=None,
        agent_config={"tool_categories": ["vision"]},
        excluded_agent_id=None,
    )


def _config(env, snapshot: TaskSetupSnapshot) -> WebToolConfig:
    """The web tool configuration the agent service builds from the snapshot."""
    return WebToolConfig(
        db=env.db,
        request=None,
        user_id=env.consumer.id,
        vision_model=snapshot.task_vision_llm,
    )


async def _understand(cfg: WebToolConfig):
    tools = await create_vision_tools(cfg)
    return next(tool for tool in tools if tool.name == "understand_media")


@pytest.mark.asyncio
async def test_general_fallback_keeps_permitted_vision_model_selectable(env):
    general, vision_slot = _resolve(env)
    # The precondition the review described: the text-only general model sits
    # in the vision slot although a vision-capable model is visible.
    assert vision_slot is general
    assert not vision_slot.has_ability("vision")

    cfg = _config(env, _snapshot(vision_slot, general, env.consumer.id))
    assert cfg.get_vision_model() is general
    catalog = cfg.get_vision_models()
    assert set(catalog) == {VISION}
    assert catalog[VISION] is env.built[VISION]  # built by the real catalog loader

    understand = await _understand(cfg)
    assert VISION in understand.description
    assert "Supply model_id" in understand.description
    assert "Omit model_id" not in understand.description

    # Without a selection nothing can serve the call: the text-only fallback
    # must not be asked to read an image.
    without = await understand.run_json_async(dict(IMAGE_ARGS))
    assert without["success"] is False
    assert "Specify model_id" in without["error"]
    env.built[GENERAL].vision_chat.assert_not_awaited()

    selected = await understand.run_json_async({**IMAGE_ARGS, "model_id": VISION})
    assert selected["success"] is True
    assert selected["answer"] == f"{VISION} saw the image"
    env.built[VISION].vision_chat.assert_awaited_once()
    env.built[GENERAL].vision_chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_explicitly_named_vision_model_remains_authoritative(env):
    general, vision = _resolve(env, VISION)
    assert vision is env.built[VISION]
    assert vision.has_ability("vision")

    cfg = _config(env, _snapshot(vision, general, env.consumer.id))
    assert cfg.get_vision_model() is vision
    # A genuinely selected vision model is the default; no catalog is offered.
    assert cfg.get_vision_models() == {}

    understand = await _understand(cfg)
    assert "Omit model_id to use the configured default" in understand.description

    result = await understand.run_json_async(dict(IMAGE_ARGS))
    assert result["success"] is True
    assert result["answer"] == f"{VISION} saw the image"
    env.built[VISION].vision_chat.assert_awaited_once()


@pytest.mark.asyncio
async def test_unavailable_vision_sentinel_suppresses_the_catalog(env):
    general, vision_slot = _resolve(env)
    snapshot = apply_task_model_override(
        _snapshot(vision_slot, general, env.consumer.id),
        TaskModelOverride(llm=general, vision_llm=None),
    )
    assert isinstance(snapshot.task_vision_llm, UnavailableVisionModel)

    cfg = _config(env, snapshot)
    assert isinstance(cfg.get_vision_model(), UnavailableVisionModel)
    assert cfg.get_vision_models() == {}
    # Nothing can serve a call and nothing can be selected: no tool is offered,
    # even though the user can see a vision-capable model.
    assert await create_vision_tools(cfg) == []
    assert VISION not in env.built
