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

Images are uploaded first (``upload_*_appearance_image``) and then named in the
appearance by the URL the upload returned. An appearance may only name an image
uploaded for the same agent or workforce, and only one that exists.

Image files are reclaimed by a save and by an upload, inside its write
transaction, while it holds the owner's write fence (the owner row's lock, and
SQLite's single write lock): a file of this owner is deleted only when neither
the stored appearance nor the new one names it, and it has not been touched for
:data:`RETIRED_IMAGE_RETENTION_SECONDS`. A save touches each image it stops
naming, so a replaced image keeps being served while public caches may still
hold an appearance that names it, and a fresh upload is never taken from an
owner who has not saved it yet. Because a save checks the images it names under
the same fence, it either sees a file that will survive the reclaim or is
refused because the file is gone. An owner holds at most
:data:`MAX_OWNER_IMAGES` files at once, counting retired and unsaved ones until
they are reclaimed. A deleted agent or workforce has all its image files
deleted once the delete is committed (:func:`snapshot_owner_images`).
"""

from __future__ import annotations

import logging
import os
import re
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, cast

from fastapi import HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator
from sqlalchemy.orm import Session

from ...config import get_uploads_dir
from ...db.sqlite import begin_sqlite_write_transaction
from ..models.agent import Agent
from ..models.database import get_session_local
from ..models.deployment import Deployment, DeploymentOwnerType
from ..models.user import User
from ..models.workforce import Workforce
from .agent_store import AgentStore
from .agent_team_scope import get_agent_team_scope
from .db_runtime import run_db_io_cancellation_safe
from .deployments import get_deployment
from .widget_voice import release_request_connection
from .widget_voice_switch import OwnerCaller
from .workforce_access import can_edit_workforce

logger = logging.getLogger(__name__)

OwnerType = Literal["agent", "workforce"]

WELCOME_MESSAGE_MAX_LENGTH = 500
MAX_IMAGE_BYTES = 1024 * 1024
IMAGE_DIR = "widget_appearance"
# How long an image no appearance names is kept: well past the public
# appearance response's cache lifetime, and long enough for an owner to save an
# appearance after uploading its images.
RETIRED_IMAGE_RETENTION_SECONDS = 60 * 60
# Image files one agent or workforce may hold at once (named, retired and not
# yet saved ones), so repeated uploads cannot grow the disk without bound.
MAX_OWNER_IMAGES = 20

_HEX_COLOR = re.compile(r"#[0-9a-f]{6}")
# The only image URLs an appearance may name: uploads made through
# :func:`_store_image`. The fixed shape also keeps the path inside the
# image directory when it is resolved for deletion.
_IMAGE_URL = re.compile(
    rf"/uploads/{IMAGE_DIR}/(agent|workforce)_(\d+)_[0-9a-f]{{32}}\.(png|jpg|webp)"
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
        if not _HEX_COLOR.fullmatch(value):
            raise ValueError("must be a #rrggbb color")
        return value

    @field_validator("launcher_icon_url", "header_logo_url")
    @classmethod
    def _image_url(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        if not _IMAGE_URL.fullmatch(value):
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
    if not _IMAGE_URL.fullmatch(url):
        return None
    return get_uploads_dir() / IMAGE_DIR / url.rsplit("/", 1)[1]


def _owns_image(owner_type: OwnerType, owner_id: int, url: str) -> bool:
    match = _IMAGE_URL.fullmatch(url)
    return (
        match is not None
        and match.group(1) == owner_type
        and int(match.group(2)) == int(owner_id)
    )


def _image_extension(data: bytes) -> str:
    """The extension of an uploaded PNG, JPEG or WebP image, or a 4xx.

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
    return extension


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


def _owner_image_files(owner_type: OwnerType, owner_id: int) -> list[Path]:
    directory = get_uploads_dir() / IMAGE_DIR
    if not directory.is_dir():
        return []
    return [
        path
        for path in directory.glob(f"{owner_type}_{int(owner_id)}_*")
        if _owns_image(owner_type, owner_id, f"/uploads/{IMAGE_DIR}/{path.name}")
    ]


def _unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not delete widget appearance image %s", path.name)


def _reclaim_images(
    owner_type: OwnerType,
    owner_id: int,
    stored: WidgetAppearance,
    saved: WidgetAppearance,
) -> None:
    """Retire the images a save stops naming and delete this owner's expired
    unnamed files.

    Must run inside the save's write transaction, holding the owner's write
    fence. A file either appearance names is never deleted, so a failed commit
    leaves nothing it names missing.
    """
    for url in stored.image_urls() - saved.image_urls():
        path = _image_path(url)
        if path is not None and path.is_file():
            # Start its retention now, not at its upload time.
            os.utime(path)
    named = stored.image_urls() | saved.image_urls()
    cutoff = time.time() - RETIRED_IMAGE_RETENTION_SECONDS
    for path in _owner_image_files(owner_type, owner_id):
        if f"/uploads/{IMAGE_DIR}/{path.name}" in named:
            continue
        try:
            expired = path.stat().st_mtime < cutoff
        except OSError:
            continue
        if expired:
            _unlink(path)


def _store_image(
    owner_type: OwnerType, owner_id: int, stored: WidgetAppearance, data: bytes
) -> str:
    """Write an upload for this owner and return its URL.

    Must run inside a write transaction holding the owner's write fence, like
    a save: it first reclaims this owner's expired unnamed files, then refuses
    the upload while the owner already holds :data:`MAX_OWNER_IMAGES` files.
    """
    extension = _image_extension(data)
    _reclaim_images(owner_type, owner_id, stored, stored)
    if len(_owner_image_files(owner_type, owner_id)) >= MAX_OWNER_IMAGES:
        raise HTTPException(
            status_code=429,
            detail=(
                "Too many images were uploaded for this widget recently; "
                "save the appearance or try again later"
            ),
        )
    directory = get_uploads_dir() / IMAGE_DIR
    directory.mkdir(parents=True, exist_ok=True)
    filename = f"{owner_type}_{int(owner_id)}_{uuid.uuid4().hex}.{extension}"
    (directory / filename).write_bytes(data)
    return f"/uploads/{IMAGE_DIR}/{filename}"


def snapshot_owner_images(owner_type: OwnerType, owner_id: int) -> tuple[Path, ...]:
    """The image files of an agent or workforce being deleted, to remove with
    :func:`delete_image_files` once the delete is committed.

    Call inside the deleting transaction, after the owner's row delete is
    flushed: that write holds the owner's write fence, so every upload for this
    owner has either committed its file already or will find the row gone. An
    owner created after the commit can reuse the id (SQLite reuses the highest
    rowid), so the files are listed now rather than after the commit, when a
    rescan would also match the new owner's images. Failures are only logged.
    """
    try:
        return tuple(_owner_image_files(owner_type, owner_id))
    except Exception:
        logger.warning(
            "Could not list widget appearance images of %s %s",
            owner_type,
            owner_id,
            exc_info=True,
        )
        return ()


def delete_image_files(paths: tuple[Path, ...]) -> None:
    """Remove the files :func:`snapshot_owner_images` listed; call after the
    delete is committed. Failures are only logged."""
    for path in paths:
        _unlink(path)


@contextmanager
def _write_session() -> Iterator[Session]:
    """A session whose first statement takes SQLite's write lock (a no-op on
    other databases, where the owner row lock is the fence). Closed however it
    ends, waiting for the lock included."""
    with get_session_local()() as db:
        begin_sqlite_write_transaction(db)
        yield db


# ===== Agents =====


def _owned_agent(
    db: Session, user_id: int, agent_id: int, *, for_update: bool = False
) -> Agent:
    """The agent if the user may edit it (the agent editing rule), else 404."""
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
    agent = _owned_agent(db, int(cast(Any, user.id)), agent_id)
    return load_appearance(agent.widget_appearance)


def _write_agent_appearance(
    caller: OwnerCaller, agent_id: int, appearance: WidgetAppearance
) -> WidgetAppearance:
    with _write_session() as db:
        agent = _owned_agent(db, caller.user_id, agent_id, for_update=True)
        _check_images("agent", agent_id, appearance)
        stored = load_appearance(agent.widget_appearance)
        cast(Any, agent).widget_appearance = _stored_value(appearance)
        _reclaim_images("agent", agent_id, stored, appearance)
        db.commit()
    return appearance


async def put_agent_appearance(
    db: Session, user: User, agent_id: int, appearance: WidgetAppearance
) -> WidgetAppearance:
    """Replace the appearance in a worker-owned write session, after returning
    the request session's connection (the write waits for SQLite's write lock,
    which must not hold the event loop or the request's connection)."""
    caller = OwnerCaller.of(user)
    release_request_connection(db)
    return await run_db_io_cancellation_safe(
        lambda: _write_agent_appearance(caller, agent_id, appearance)
    )


def _upload_agent_image(caller: OwnerCaller, agent_id: int, data: bytes) -> str:
    with _write_session() as db:
        agent = _owned_agent(db, caller.user_id, agent_id, for_update=True)
        url = _store_image(
            "agent", agent_id, load_appearance(agent.widget_appearance), data
        )
        db.commit()
    return url


async def upload_agent_appearance_image(
    db: Session, user: User, agent_id: int, data: bytes
) -> WidgetAppearanceImageResponse:
    """Store an upload under the owner's write fence, in a worker-owned session
    (see :func:`put_agent_appearance`)."""
    caller = OwnerCaller.of(user)
    release_request_connection(db)
    url = await run_db_io_cancellation_safe(
        lambda: _upload_agent_image(caller, agent_id, data)
    )
    return WidgetAppearanceImageResponse(url=url)


# ===== Workforces =====


def _caller_user(db: Session, caller: OwnerCaller) -> User:
    user = db.get(User, caller.user_id)
    if user is None:
        # Deleted since the login check read it.
        raise HTTPException(status_code=404, detail="User not found")
    return user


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


def _write_workforce_appearance(
    caller: OwnerCaller, workforce_id: int, appearance: WidgetAppearance
) -> WidgetAppearance:
    with _write_session() as db:
        _editable_workforce(db, _caller_user(db, caller), workforce_id)
        deployment = _workforce_deployment(db, workforce_id, for_update=True)
        _check_images("workforce", workforce_id, appearance)
        stored = load_appearance(deployment.widget_appearance)
        cast(Any, deployment).widget_appearance = _stored_value(appearance)
        _reclaim_images("workforce", workforce_id, stored, appearance)
        db.commit()
    return appearance


async def put_workforce_appearance(
    db: Session, user: User, workforce_id: int, appearance: WidgetAppearance
) -> WidgetAppearance:
    """Replace the appearance in a worker-owned write session (see
    :func:`put_agent_appearance`)."""
    caller = OwnerCaller.of(user)
    release_request_connection(db)
    return await run_db_io_cancellation_safe(
        lambda: _write_workforce_appearance(caller, workforce_id, appearance)
    )


def _upload_workforce_image(caller: OwnerCaller, workforce_id: int, data: bytes) -> str:
    with _write_session() as db:
        _editable_workforce(db, _caller_user(db, caller), workforce_id)
        deployment = _workforce_deployment(db, workforce_id, for_update=True)
        url = _store_image(
            "workforce",
            workforce_id,
            load_appearance(deployment.widget_appearance),
            data,
        )
        db.commit()
    return url


async def upload_workforce_appearance_image(
    db: Session, user: User, workforce_id: int, data: bytes
) -> WidgetAppearanceImageResponse:
    """Store an upload under the owner's write fence, in a worker-owned session
    (see :func:`put_agent_appearance`)."""
    caller = OwnerCaller.of(user)
    release_request_connection(db)
    url = await run_db_io_cancellation_safe(
        lambda: _upload_workforce_image(caller, workforce_id, data)
    )
    return WidgetAppearanceImageResponse(url=url)
