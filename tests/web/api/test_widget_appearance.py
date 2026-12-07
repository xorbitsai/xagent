"""Owners set the look of their embedded widget; visitors' widgets receive it."""

# Pytest fixture imports are intentionally shadowed by test parameters.
# ruff: noqa: F811

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from xagent.web.models.agent import Agent, AgentStatus
from xagent.web.models.deployment import Deployment, DeploymentOwnerType
from xagent.web.services.widget_appearance import (
    MAX_IMAGE_BYTES,
    WELCOME_MESSAGE_MAX_LENGTH,
    WidgetAppearance,
    load_appearance,
)

from .conftest import _admin_headers, _direct_db_session, client
from .test_widget_voice_owner import (
    _new_agent,
    _new_workforce,
    _register,
    _set_agent,
    _set_deployment,
)
from .test_workforce_widget import _create_workforce, _enable_widget

pytestmark = pytest.mark.usefixtures("_test_db")

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 16
WEBP = b"RIFF\x00\x00\x00\x00WEBPVP8 " + b"\x00" * 16
SVG = b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'


@pytest.fixture(autouse=True)
def uploads_dir(monkeypatch, tmp_path) -> Path:
    monkeypatch.setenv("XAGENT_UPLOADS_DIR", str(tmp_path))
    return tmp_path


def _image_file(uploads_dir: Path, url: str) -> Path:
    return uploads_dir / url.removeprefix("/uploads/")


def _upload(path: str, headers: dict[str, str], data: bytes = PNG) -> Any:
    return client.post(
        f"{path}/images",
        headers=headers,
        files={"file": ("logo.png", data, "image/png")},
    )


def _published_agent_with_widget(owner: dict[str, str]) -> tuple[int, str]:
    agent_id = _new_agent(owner, "Appearance agent")
    _set_agent(agent_id, status=AgentStatus.PUBLISHED)
    enabled = client.put(
        f"/api/agents/{agent_id}",
        headers=owner,
        json={"widget_enabled": True, "allowed_domains": ["*"]},
    )
    assert enabled.status_code == 200, enabled.text
    db = _direct_db_session()
    try:
        return agent_id, str(db.get(Agent, agent_id).widget_key)
    finally:
        db.close()


def _stored_deployment_appearance(workforce_id: int) -> Any:
    db = _direct_db_session()
    try:
        return (
            db.query(Deployment)
            .filter_by(
                owner_type=DeploymentOwnerType.WORKFORCE.value, owner_id=workforce_id
            )
            .one()
            .widget_appearance
        )
    finally:
        db.close()


# ----- validation -----


def test_appearance_normalizes_values() -> None:
    appearance = WidgetAppearance(
        welcome_message="  Hi there  ",
        launcher_color="#A1B2C3",
        launcher_icon_color=" #ffffff ",
        header_color="",
        launcher_animation="pulse",
        launcher_icon_url="",
    )
    assert appearance.model_dump() == {
        "welcome_message": "Hi there",
        "launcher_color": "#a1b2c3",
        "launcher_icon_color": "#ffffff",
        "header_color": None,
        "launcher_animation": "pulse",
        "launcher_icon_url": None,
        "header_logo_url": None,
    }
    assert WidgetAppearance(welcome_message="   ").welcome_message is None


@pytest.mark.parametrize(
    "values",
    [
        # A color is written into a style sheet on the embedding page.
        {"launcher_color": "red"},
        {"launcher_color": "#fff"},
        {"header_color": "#000000;background:url(x)"},
        {"launcher_icon_color": "#00000g"},
        {"launcher_animation": "spin"},
        {"welcome_message": "x" * (WELCOME_MESSAGE_MAX_LENGTH + 1)},
        {"launcher_icon_url": "https://evil.example/logo.png"},
        {"header_logo_url": "/uploads/agent_logos/agent_1_abcd1234.png"},
        {"header_logo_url": "/uploads/widget_appearance/../user_1/x.png"},
        {"launcher_icon_url": f"/uploads/widget_appearance/agent_1_{'a' * 32}.svg"},
        {"unknown": "x"},
    ],
)
def test_appearance_rejects_unsafe_values(values: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        WidgetAppearance(**values)


def test_load_appearance_drops_only_invalid_stored_fields() -> None:
    stored = {
        "launcher_color": "#123456",
        "header_color": "javascript:alert(1)",
        "welcome_message": "Hello",
        "launcher_icon_url": "https://evil.example/x.png",
        "unknown": "kept out",
    }
    assert load_appearance(stored).model_dump(exclude_none=True) == {
        "launcher_color": "#123456",
        "welcome_message": "Hello",
    }
    assert load_appearance(None) == WidgetAppearance()
    assert load_appearance(["not", "a", "dict"]) == WidgetAppearance()


# ----- agent owner routes -----


def test_agent_owner_sets_appearance_with_images(uploads_dir: Path) -> None:
    owner = _register("bob")
    agent_id = _new_agent(owner)
    path = f"/api/agents/{agent_id}/widget-appearance"

    initial = client.get(path, headers=owner)
    assert initial.status_code == 200, initial.text
    assert all(value is None for value in initial.json().values())

    icon = _upload(path, owner)
    assert icon.status_code == 200, icon.text
    icon_url = icon.json()["url"]
    assert icon_url.startswith(f"/uploads/widget_appearance/agent_{agent_id}_")
    assert icon_url.endswith(".png")
    assert _image_file(uploads_dir, icon_url).read_bytes() == PNG
    logo_url = _upload(path, owner, JPEG).json()["url"]
    assert logo_url.endswith(".jpg")

    body = {
        "welcome_message": "Welcome!",
        "launcher_color": "#FF0000",
        "launcher_icon_color": "#ffffff",
        "header_color": "#112233",
        "launcher_animation": "none",
        "launcher_icon_url": icon_url,
        "header_logo_url": logo_url,
    }
    saved = client.put(path, headers=owner, json=body)
    assert saved.status_code == 200, saved.text
    assert saved.json() == {**body, "launcher_color": "#ff0000"}
    assert client.get(path, headers=owner).json() == saved.json()

    # Replacing an image deletes the one the appearance no longer names.
    new_icon_url = _upload(path, owner, WEBP).json()["url"]
    replaced = client.put(
        path, headers=owner, json={**body, "launcher_icon_url": new_icon_url}
    )
    assert replaced.status_code == 200, replaced.text
    assert not _image_file(uploads_dir, icon_url).exists()
    assert _image_file(uploads_dir, new_icon_url).exists()
    assert _image_file(uploads_dir, logo_url).exists()

    # An empty appearance stores NULL and drops every image.
    cleared = client.put(path, headers=owner, json={})
    assert cleared.status_code == 200, cleared.text
    db = _direct_db_session()
    try:
        assert db.get(Agent, agent_id).widget_appearance is None
    finally:
        db.close()
    assert not _image_file(uploads_dir, new_icon_url).exists()
    assert not _image_file(uploads_dir, logo_url).exists()


def test_agent_appearance_only_names_its_own_uploaded_images() -> None:
    owner = _register("bob")
    agent_id = _new_agent(owner, "First")
    other_agent_id = _new_agent(owner, "Second")
    path = f"/api/agents/{agent_id}/widget-appearance"
    other_url = _upload(f"/api/agents/{other_agent_id}/widget-appearance", owner)
    other_url = other_url.json()["url"]

    foreign = client.put(path, headers=owner, json={"header_logo_url": other_url})
    assert foreign.status_code == 400, foreign.text

    missing_url = f"/uploads/widget_appearance/agent_{agent_id}_{'0' * 32}.png"
    missing = client.put(path, headers=owner, json={"header_logo_url": missing_url})
    assert missing.status_code == 400, missing.text


@pytest.mark.parametrize(
    ("data", "status"),
    [
        (SVG, 400),
        (b"plain text", 400),
        (b"", 400),
        (PNG + b"\x00" * MAX_IMAGE_BYTES, 413),
    ],
)
def test_agent_image_upload_rejects_unsupported_files(
    data: bytes, status: int, uploads_dir: Path
) -> None:
    owner = _register("bob")
    agent_id = _new_agent(owner)
    response = _upload(f"/api/agents/{agent_id}/widget-appearance", owner, data)
    assert response.status_code == status, response.text
    assert not list((uploads_dir / "widget_appearance").glob("*"))


def test_agent_appearance_routes_need_edit_access(uploads_dir: Path) -> None:
    owner = _register("bob")
    other = _register("carol")
    agent_id = _new_agent(owner)
    path = f"/api/agents/{agent_id}/widget-appearance"

    for headers, status in ((other, 404), ({}, 401)):
        assert client.get(path, headers=headers).status_code == status
        assert client.put(path, headers=headers, json={}).status_code == status
        assert _upload(path, headers).status_code == status
    assert not list((uploads_dir / "widget_appearance").glob("*"))
    assert client.put(path, headers=owner, json={"bogus": 1}).status_code == 422


# ----- workforce owner routes -----


def test_workforce_appearance_routes() -> None:
    admin = _admin_headers()
    without_widget = _create_workforce("No widget yet")
    path = f"/api/workforces/{without_widget}/widget-appearance"
    defaults = client.get(path, headers=admin)
    assert defaults.status_code == 200, defaults.text
    assert all(value is None for value in defaults.json().values())
    # A write never creates the deployment row.
    assert client.put(path, headers=admin, json={}).status_code == 404
    assert _upload(path, admin).status_code == 404

    workforce_id = _new_workforce("Styled workforce")
    path = f"/api/workforces/{workforce_id}/widget-appearance"
    logo_url = _upload(path, admin).json()["url"]
    assert logo_url.startswith(f"/uploads/widget_appearance/workforce_{workforce_id}_")
    body = {"header_color": "#abcdef", "header_logo_url": logo_url}
    saved = client.put(path, headers=admin, json=body)
    assert saved.status_code == 200, saved.text
    assert _stored_deployment_appearance(workforce_id) == body
    assert client.get(path, headers=admin).json()["header_logo_url"] == logo_url

    stranger = _register("carol")
    assert client.get(path, headers=stranger).status_code == 403
    assert client.put(path, headers=stranger, json={}).status_code == 403
    assert _upload(path, stranger).status_code == 403
    missing = "/api/workforces/999999/widget-appearance"
    assert client.get(missing, headers=admin).status_code == 404


# ----- what visitors' widgets receive -----


def test_public_appearance_and_guest_auth_carry_agent_appearance() -> None:
    owner = _register("bob")
    agent_id, key = _published_agent_with_widget(owner)
    saved = client.put(
        f"/api/agents/{agent_id}/widget-appearance",
        headers=owner,
        json={"launcher_color": "#00ff00", "welcome_message": "Hello visitor"},
    )
    assert saved.status_code == 200, saved.text

    public = client.get("/api/widget/appearance", params={"widget_key": key})
    assert public.status_code == 200, public.text
    assert public.json() == saved.json()
    assert public.headers["cache-control"] == "public, max-age=60"

    auth = client.post("/api/widget/auth", json={"guest_id": "g", "widget_key": key})
    assert auth.status_code == 200, auth.text
    assert auth.json()["appearance"] == saved.json()


def test_public_appearance_drops_invalid_stored_values() -> None:
    owner = _register("bob")
    agent_id, key = _published_agent_with_widget(owner)
    _set_agent(
        agent_id,
        widget_appearance={"launcher_color": "red;}", "header_color": "#010203"},
    )
    public = client.get("/api/widget/appearance", params={"widget_key": key})
    assert public.status_code == 200, public.text
    assert public.json()["launcher_color"] is None
    assert public.json()["header_color"] == "#010203"


def test_public_appearance_refuses_unusable_keys() -> None:
    owner = _register("bob")
    agent_id, key = _published_agent_with_widget(owner)
    unknown = client.get("/api/widget/appearance", params={"widget_key": "nope"})
    assert unknown.status_code == 403
    assert "cache-control" not in unknown.headers
    assert client.get("/api/widget/appearance").status_code == 422

    _set_agent(agent_id, widget_enabled=False)
    disabled = client.get("/api/widget/appearance", params={"widget_key": key})
    assert disabled.status_code == 403

    _set_agent(agent_id, widget_enabled=True, status=AgentStatus.DRAFT)
    draft = client.get("/api/widget/appearance", params={"widget_key": key})
    assert draft.status_code == 403


def test_public_appearance_and_guest_auth_carry_workforce_appearance() -> None:
    workforce_id = _create_workforce("Public workforce")
    key = _enable_widget(workforce_id)
    _set_deployment(workforce_id, widget_appearance={"header_color": "#445566"})

    public = client.get("/api/widget/appearance", params={"widget_key": key})
    assert public.status_code == 200, public.text
    assert public.json()["header_color"] == "#445566"

    auth = client.post("/api/widget/auth", json={"guest_id": "g", "widget_key": key})
    assert auth.status_code == 200, auth.text
    assert auth.json()["appearance"]["header_color"] == "#445566"


# ----- deleting the owner deletes its images -----


def test_deleting_an_agent_deletes_its_widget_images(uploads_dir: Path) -> None:
    owner = _register("bob")
    agent_id = _new_agent(owner)
    path = f"/api/agents/{agent_id}/widget-appearance"
    url = _upload(path, owner).json()["url"]
    assert (
        client.put(path, headers=owner, json={"header_logo_url": url}).status_code
        == 200
    )

    deleted = client.delete(f"/api/agents/{agent_id}", headers=owner)
    assert deleted.status_code == 200, deleted.text
    assert not _image_file(uploads_dir, url).exists()


def test_deleting_a_workforce_deletes_its_widget_images(uploads_dir: Path) -> None:
    admin = _admin_headers()
    workforce_id = _new_workforce("Deleted workforce")
    path = f"/api/workforces/{workforce_id}/widget-appearance"
    url = _upload(path, admin).json()["url"]
    assert (
        client.put(path, headers=admin, json={"launcher_icon_url": url}).status_code
        == 200
    )

    deleted = client.delete(
        f"/api/workforces/{workforce_id}?permanent=true", headers=admin
    )
    assert deleted.status_code == 200, deleted.text
    assert not _image_file(uploads_dir, url).exists()
