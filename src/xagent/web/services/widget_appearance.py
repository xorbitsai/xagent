"""Owner-set appearance of the embedded chat widget, for an agent or a workforce.

The appearance is stored as JSON in ``agents.widget_appearance`` (agent widgets)
and ``deployments.widget_appearance`` (workforce widgets). NULL, and every field
left out, means the widget's own default.

Values reach a customer's page: ``widget.js`` writes the colors into a style
sheet on the embedding page, and the chat page shows the images and the welcome
message. So every value is validated twice, once when an owner saves it
(:class:`WidgetAppearance`, which rejects the request) and once whenever it is
read back (:func:`load_appearance`, which drops a stored value that no longer
validates instead of failing the visitor's request).

Images are uploaded first (:func:`save_appearance_image`) and then named in the
appearance by the URL the upload returned. An appearance may only name an image
uploaded for the same agent or workforce, and only one that exists. An upload
that is never saved into an appearance stays on disk, like an agent logo that
is replaced before the agent is saved.
"""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal, cast

from fastapi import HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator
from sqlalchemy.orm import Session

from ...config import get_uploads_dir
from ..models.agent import Agent
from ..models.deployment import Deployment, DeploymentOwnerType
from ..models.user import User
from ..models.workforce import Workforce
from .agent_store import AgentStore
from .agent_team_scope import get_agent_team_scope
from .deployments import get_deployment
from .workforce_access import can_edit_workforce

logger = logging.getLogger(__name__)

OwnerType = Literal["agent", "workforce"]

WELCOME_MESSAGE_MAX_LENGTH = 500
MAX_IMAGE_BYTES = 1024 * 1024
IMAGE_DIR = "widget_appearance"

_HEX_COLOR = re.compile(r"^#[0-9a-f]{6}$")
# The only image URLs an appearance may name: uploads made through
# :func:`save_appearance_image`. The fixed shape also keeps the path inside the
# image directory when it is resolved for deletion.
_IMAGE_URL = re.compile(
    rf"^/uploads/{IMAGE_DIR}/(agent|workforce)_(\d+)_[0-9a-f]{{32}}\.(png|jpg|webp)$"
)
_IMAGE_TYPES: tuple[tuple[str, bytes, int], ...] = (
    # (extension, magic bytes, offset of the magic bytes)
    ("png", b"\x89PNG\r\n\x1a\n", 0),
    ("jpg", b"\xff\xd8\xff", 0),
    ("webp", b"WEBP", 8),
)


class WidgetAppearance(BaseModel):
    """The appearance an owner saves, and the one the widget is given.

    A ``PUT`` replaces the whole appearance: a field left out or ``null``
    returns to the widget's default.
    """

    model_config = ConfigDict(extra="forbid")

    welcome_message: str | None = None
    launcher_color: str | None = None
    launcher_icon_color: str | None = None
    header_color: str | None = None
    launcher_animation: Literal["none", "pulse"] | None = None
    launcher_icon_url: str | None = None
    header_logo_url: str | None = None

    @field_validator("welcome_message")
    @classmethod
    def _welcome_message(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if len(value) > WELCOME_MESSAGE_MAX_LENGTH:
            raise ValueError(f"must be at most {WELCOME_MESSAGE_MAX_LENGTH} characters")
        return value or None

    @field_validator("launcher_color", "launcher_icon_color", "header_color")
    @classmethod
    def _color(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip().lower()
        if not value:
            return None
        if not _HEX_COLOR.match(value):
            raise ValueError("must be a #rrggbb color")
        return value

    @field_validator("launcher_icon_url", "header_logo_url")
    @classmethod
    def _image_url(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        if not _IMAGE_URL.match(value):
            raise ValueError("must be an image uploaded for this widget")
        return value

    def image_urls(self) -> set[str]:
        return {url for url in (self.launcher_icon_url, self.header_logo_url) if url}


class WidgetAppearanceImageResponse(BaseModel):
    url: str


def load_appearance(raw: object) -> WidgetAppearance:
    """The stored appearance, keeping each field that still validates.

    Never raises: a stored value that does not validate (written by hand, or
    under older rules) is dropped and logged, and its field reads as the
    default.
    """
    if not isinstance(raw, dict):
        return WidgetAppearance()
    kept: dict[str, Any] = {}
    for name in WidgetAppearance.model_fields:
        if name not in raw:
            continue
        try:
            field = WidgetAppearance.model_validate({name: raw[name]})
        except ValidationError:
            logger.warning("Dropping invalid stored widget appearance field %s", name)
            continue
        kept[name] = getattr(field, name)
    return WidgetAppearance(**kept)


def _stored_value(appearance: WidgetAppearance) -> dict[str, Any] | None:
    value = appearance.model_dump(exclude_none=True)
    return value or None


def widget_owner_appearance(
    db: Session, *, agent: Agent | None = None, workforce: Workforce | None = None
) -> WidgetAppearance:
    """The appearance a visitor's widget is given, for an already-resolved
    widget owner (an agent, or a workforce through its deployment row)."""
    if agent is not None:
        return load_appearance(agent.widget_appearance)
    if workforce is not None:
        deployment = get_deployment(
            db, DeploymentOwnerType.WORKFORCE, int(cast(Any, workforce.id))
        )
        return load_appearance(deployment.widget_appearance if deployment else None)
    return WidgetAppearance()


# ===== Images =====


def _image_type(data: bytes) -> str | None:
    for extension, magic, offset in _IMAGE_TYPES:
        if data[offset : offset + len(magic)] == magic:
            if extension == "webp" and not data.startswith(b"RIFF"):
                continue
            return extension
    return None


async def read_image_upload(file: UploadFile) -> bytes:
    """The uploaded bytes, reading at most one byte past the size limit."""
    return await file.read(MAX_IMAGE_BYTES + 1)


def _image_path(url: str) -> Path | None:
    if not _IMAGE_URL.match(url):
        return None
    return get_uploads_dir() / IMAGE_DIR / url.rsplit("/", 1)[1]


def _owns_image(owner_type: OwnerType, owner_id: int, url: str) -> bool:
    match = _IMAGE_URL.match(url)
    return (
        match is not None
        and match.group(1) == owner_type
        and int(match.group(2)) == int(owner_id)
    )


def save_appearance_image(owner_type: OwnerType, owner_id: int, data: bytes) -> str:
    """Store an uploaded PNG, JPEG or WebP image and return its URL.

    The type is read from the file's own bytes, not from the name or the
    declared content type. SVG is not accepted: an SVG served from this origin
    can run script when opened directly.
    """
    if not data:
        raise HTTPException(status_code=400, detail="The image is empty")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="The image must be at most 1 MB")
    extension = _image_type(data)
    if extension is None:
        raise HTTPException(
            status_code=400, detail="The image must be a PNG, JPEG or WebP file"
        )
    directory = get_uploads_dir() / IMAGE_DIR
    directory.mkdir(parents=True, exist_ok=True)
    filename = f"{owner_type}_{int(owner_id)}_{uuid.uuid4().hex}.{extension}"
    (directory / filename).write_bytes(data)
    return f"/uploads/{IMAGE_DIR}/{filename}"


def _check_images(
    owner_type: OwnerType, owner_id: int, appearance: WidgetAppearance
) -> None:
    for url in appearance.image_urls():
        path = _image_path(url)
        if (
            not _owns_image(owner_type, owner_id, url)
            or path is None
            or not path.is_file()
        ):
            raise HTTPException(
                status_code=400,
                detail="An image must be uploaded for this widget before it is used",
            )


def appearance_image_urls(raw: object) -> frozenset[str]:
    """The images a stored appearance names, read before its row is deleted so
    they can be deleted with :func:`delete_appearance_images` once the delete
    is committed."""
    return frozenset(load_appearance(raw).image_urls())


def delete_appearance_images(urls: Iterable[str]) -> None:
    """Delete images no appearance names any longer; failures are only
    logged."""
    for url in urls:
        path = _image_path(url)
        if path is None:
            continue
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not delete widget appearance image %s", url)


# ===== Agents =====


def _owned_agent(
    db: Session, user: User, agent_id: int, *, for_update: bool = False
) -> Agent:
    """The agent if ``user`` may edit it (the agent editing rule), else 404."""
    user_id = int(cast(Any, user.id))
    agent = AgentStore(db).get_owned_agent(
        user_id,
        agent_id,
        get_agent_team_scope(db, user_id),
        for_update=for_update,
    )
    if agent is None:
        raise HTTPException(status_code=404, detail="Agent not found")
    return agent


def get_agent_appearance(db: Session, user: User, agent_id: int) -> WidgetAppearance:
    return load_appearance(_owned_agent(db, user, agent_id).widget_appearance)


def put_agent_appearance(
    db: Session, user: User, agent_id: int, appearance: WidgetAppearance
) -> WidgetAppearance:
    agent = _owned_agent(db, user, agent_id, for_update=True)
    _check_images("agent", agent_id, appearance)
    previous = load_appearance(agent.widget_appearance)
    cast(Any, agent).widget_appearance = _stored_value(appearance)
    db.commit()
    delete_appearance_images(previous.image_urls() - appearance.image_urls())
    return appearance


def upload_agent_appearance_image(
    db: Session, user: User, agent_id: int, data: bytes
) -> WidgetAppearanceImageResponse:
    _owned_agent(db, user, agent_id)
    return WidgetAppearanceImageResponse(
        url=save_appearance_image("agent", agent_id, data)
    )


# ===== Workforces =====


def _editable_workforce(db: Session, user: User, workforce_id: int) -> Workforce:
    workforce = db.get(Workforce, workforce_id)
    if workforce is None:
        raise HTTPException(status_code=404, detail="Workforce not found")
    if not can_edit_workforce(db, user, workforce):
        raise HTTPException(status_code=403, detail="Access denied")
    return workforce


def _workforce_deployment(
    db: Session, workforce_id: int, *, for_update: bool = False
) -> Deployment:
    """The workforce's widget deployment row; 404 without one (never created
    here, as the widget voice switch does not create one either)."""
    if for_update:
        deployment = (
            db.query(Deployment)
            .filter(
                Deployment.owner_type == DeploymentOwnerType.WORKFORCE.value,
                Deployment.owner_id == int(workforce_id),
            )
            .with_for_update()
            .first()
        )
    else:
        deployment = get_deployment(db, DeploymentOwnerType.WORKFORCE, workforce_id)
    if deployment is None:
        raise HTTPException(status_code=404, detail="Workforce widget not enabled")
    return deployment


def get_workforce_appearance(
    db: Session, user: User, workforce_id: int
) -> WidgetAppearance:
    """The workforce widget's appearance; every default without a deployment
    row."""
    _editable_workforce(db, user, workforce_id)
    deployment = get_deployment(db, DeploymentOwnerType.WORKFORCE, workforce_id)
    if deployment is None:
        return WidgetAppearance()
    return load_appearance(deployment.widget_appearance)


def put_workforce_appearance(
    db: Session, user: User, workforce_id: int, appearance: WidgetAppearance
) -> WidgetAppearance:
    _editable_workforce(db, user, workforce_id)
    deployment = _workforce_deployment(db, workforce_id, for_update=True)
    _check_images("workforce", workforce_id, appearance)
    previous = load_appearance(deployment.widget_appearance)
    cast(Any, deployment).widget_appearance = _stored_value(appearance)
    db.commit()
    delete_appearance_images(previous.image_urls() - appearance.image_urls())
    return appearance


def upload_workforce_appearance_image(
    db: Session, user: User, workforce_id: int, data: bytes
) -> WidgetAppearanceImageResponse:
    _editable_workforce(db, user, workforce_id)
    _workforce_deployment(db, workforce_id)
    return WidgetAppearanceImageResponse(
        url=save_appearance_image("workforce", workforce_id, data)
    )
