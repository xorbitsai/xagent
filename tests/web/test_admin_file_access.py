import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import xagent.web.api.files as files_module
from xagent.core.file_storage.factory import get_unscoped_file_storage
from xagent.web.api import websocket as websocket_api
from xagent.web.api.auth import hash_password
from xagent.web.api.files import file_router
from xagent.web.auth_config import JWT_ALGORITHM, JWT_SECRET_KEY
from xagent.web.models.database import Base, get_db
from xagent.web.models.task import Task
from xagent.web.models.uploaded_file import UploadedFile
from xagent.web.models.user import User


@pytest.fixture(scope="function")
def test_db():
    temp_db_fd, temp_db_path = tempfile.mkstemp(suffix=".db")
    os.close(temp_db_fd)

    test_engine = create_engine(
        f"sqlite:///{temp_db_path}", connect_args={"check_same_thread": False}
    )
    TestingSessionLocal = sessionmaker(
        autocommit=False, autoflush=False, bind=test_engine
    )

    def override_get_db():
        db = None
        try:
            db = TestingSessionLocal()
            yield db
        finally:
            if db is not None:
                db.close()

    test_app = FastAPI()
    test_app.include_router(file_router)
    test_app.dependency_overrides[get_db] = override_get_db

    Base.metadata.create_all(bind=test_engine)

    session = TestingSessionLocal()
    try:
        admin_user = User(
            username="admin", password_hash=hash_password("admin"), is_admin=True
        )
        regular_user = User(
            username="regular", password_hash=hash_password("regular"), is_admin=False
        )
        session.add(admin_user)
        session.add(regular_user)
        session.commit()
        session.refresh(admin_user)
        session.refresh(regular_user)
        yield admin_user, regular_user, test_app, session
    finally:
        session.close()
        Base.metadata.drop_all(bind=test_engine)
        test_engine.dispose()
        try:
            os.unlink(temp_db_path)
        except OSError:
            pass


@pytest.fixture(scope="function")
def temp_uploads_dir(monkeypatch):
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        import xagent.web.api.files

        monkeypatch.setattr(xagent.web.api.files, "get_uploads_dir", lambda: temp_path)
        yield temp_path


def create_auth_headers(user):
    from datetime import datetime, timedelta, timezone

    import jwt

    payload = {
        "sub": user.username,
        "type": "access",
        "exp": datetime.now(timezone.utc) + timedelta(hours=1),
        "iat": datetime.now(timezone.utc),
        "user_id": user.id,
    }
    token = jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)
    return {"Authorization": f"Bearer {token}"}


def create_uploaded_file(
    session,
    uploads_dir: Path,
    user_id: int,
    task_id: int,
    filename: str,
    content: str,
) -> UploadedFile:
    user_dir = uploads_dir / f"user_{user_id}" / f"web_task_{task_id}" / "output"
    user_dir.mkdir(parents=True, exist_ok=True)
    file_path = user_dir / filename
    file_path.write_text(content)

    uploaded_file = UploadedFile(
        user_id=user_id,
        task_id=task_id,
        filename=filename,
        storage_path=str(file_path),
        mime_type="text/html",
        file_size=len(content.encode("utf-8")),
    )
    session.add(uploaded_file)
    session.commit()
    session.refresh(uploaded_file)
    return uploaded_file


@pytest.mark.parametrize("route", ["preview", "public/preview"])
def test_validation_uses_current_bytes_and_keeps_raw_download(
    test_db, temp_uploads_dir, route
):
    _admin, owner, app, session = test_db
    task = Task(user_id=owner.id, title="validation", description="validation")
    session.add(task)
    session.commit()
    file = create_uploaded_file(
        session, temp_uploads_dir, owner.id, task.id, "data.csv", "a,b\n1,2"
    )
    file_id = file.file_id
    path = Path(str(file.storage_path))
    client = TestClient(app)
    headers = create_auth_headers(owner)
    url = f"/api/files/{route}/{file_id}"
    first = client.get(url, params={"validation_only": "true"}, headers=headers)
    assert first.status_code == 200, first.text
    assert first.headers["cache-control"] == "no-store"
    assert first.headers["content-type"] == "application/vnd.xagent.validation+json"
    assert first.json()["status"] == "valid"
    assert first.json()["supported"] is True
    path.write_text('a,b\n"broken')
    second = client.get(url, params={"validation_only": "true"}, headers=headers)
    assert second.json()["status"] == "unchecked"
    assert second.json()["sha256"] != first.json()["sha256"]
    raw = client.get(url, headers=headers)
    assert raw.content == path.read_bytes()
    assert (
        client.get(f"/api/files/download/{file_id}", headers=headers).content
        == path.read_bytes()
    )


def test_validation_preserves_private_and_widget_authority(
    test_db, temp_uploads_dir, monkeypatch
):
    admin, other, app, session = test_db
    task = Task(
        user_id=admin.id,
        title="widget",
        description="validation",
        agent_config={"auth_mode": "widget", "guest_id": "guest-1"},
    )
    session.add(task)
    session.commit()
    file = create_uploaded_file(
        session, temp_uploads_dir, admin.id, task.id, "private.csv", "secret"
    )
    from unittest.mock import Mock

    validator = Mock(side_effect=AssertionError("unauthorized parser call"))
    monkeypatch.setattr(files_module, "validate_artifact", validator)
    client = TestClient(app)
    private = client.get(
        f"/api/files/preview/{file.file_id}?validation_only=true",
        headers=create_auth_headers(other),
    )
    assert private.status_code == 404
    public = client.get(
        f"/api/files/public/preview/{file.file_id}?validation_only=true"
    )
    assert public.status_code == 403
    assert "token" in public.json()["detail"].lower()
    validator.assert_not_called()


@pytest.mark.parametrize(
    "route,public", [("preview", False), ("public/preview", True), ("ticket", True)]
)
def test_validation_reports_format_support_and_public_capacity_class(
    test_db, temp_uploads_dir, monkeypatch, route, public
):
    from unittest.mock import Mock

    from xagent.core.artifact_validation.models import unchecked

    _admin, owner, app, session = test_db
    task = Task(user_id=owner.id, title="unsupported")
    session.add(task)
    session.commit()
    file = create_uploaded_file(
        session, temp_uploads_dir, owner.id, task.id, "notes.txt", "notes"
    )
    validator = Mock(
        return_value=unchecked("No validator is installed for this format.")
    )
    monkeypatch.setattr(files_module, "validate_artifact", validator)
    client = TestClient(app)
    headers = create_auth_headers(owner)
    url = f"/api/files/{route}/{file.file_id}?validation_only=true"
    if route == "ticket":
        ticket = client.get(
            f"/api/files/stream-tickets/{file.file_id}", headers=headers
        )
        assert ticket.status_code == 200
        url = ticket.json()["path"] + "&validation_only=true"
        headers = {}
    response = client.get(url, headers=headers)
    assert response.status_code == 200
    assert response.json()["supported"] is False
    assert response.json()["status"] == "unchecked"
    assert validator.call_args.kwargs["public"] is public


def test_validation_does_not_redirect_away_from_checks(
    test_db, temp_uploads_dir, monkeypatch
):
    _admin, owner, app, session = test_db
    task = Task(user_id=owner.id, title="validation", description="validation")
    session.add(task)
    session.commit()
    file = create_uploaded_file(
        session, temp_uploads_dir, owner.id, task.id, "data.csv", "a,b"
    )
    from unittest.mock import Mock

    redirect = Mock(side_effect=AssertionError("validation must not redirect"))
    monkeypatch.setattr(files_module, "_accel_redirect_response", redirect)
    monkeypatch.setattr(files_module, "_durable_redirect_response", redirect)
    response = TestClient(app).get(
        f"/api/files/preview/{file.file_id}?validation_only=true",
        headers=create_auth_headers(owner),
    )
    assert response.status_code == 200
    assert response.json()["status"] == "valid"
    redirect.assert_not_called()


class TestAdminFileAccess:
    def test_admin_access_other_user_file(self, test_db, temp_uploads_dir):
        admin_user, regular_user, test_app, session = test_db
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=78,
            user_id=regular_user_id,
            title="Test Task",
            description="Test task for file access",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "report.html",
            "test content",
        )

        client = TestClient(test_app)
        admin_headers = create_auth_headers(admin_user)
        response = client.get(
            f"/api/files/download/{uploaded_file.file_id}", headers=admin_headers
        )

        assert response.status_code == 200
        assert response.content == b"test content"

    def test_regular_user_access_own_file(self, test_db, temp_uploads_dir):
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=79,
            user_id=regular_user_id,
            title="Test Task",
            description="Test task for file access",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "my_report.html",
            "my content",
        )

        client = TestClient(test_app)
        user_headers = create_auth_headers(regular_user)
        response = client.get(
            f"/api/files/download/{uploaded_file.file_id}", headers=user_headers
        )

        assert response.status_code == 200
        assert response.content == b"my content"

    def test_regular_user_access_other_user_file_denied(
        self, test_db, temp_uploads_dir
    ):
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        another_user = User(
            username="another", password_hash=hash_password("another"), is_admin=False
        )
        session.add(another_user)
        session.commit()

        another_user_id = int(cast(Any, another_user.id))
        task = Task(
            id=80,
            user_id=another_user_id,
            title="Another User Task",
            description="Task belonging to another user",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            another_user_id,
            int(cast(Any, task.id)),
            "secret_report.html",
            "secret content",
        )

        client = TestClient(test_app)
        user_headers = create_auth_headers(regular_user)
        response = client.get(
            f"/api/files/download/{uploaded_file.file_id}", headers=user_headers
        )

        assert response.status_code == 404

    def test_regular_user_cannot_get_signed_redirect_for_other_user_file(
        self, test_db, temp_uploads_dir, monkeypatch
    ):
        from xagent.web.services.managed_file_ref import ManagedFileRef

        monkeypatch.setenv("XAGENT_FILE_DELIVERY_REDIRECT_ENABLED", "true")
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        another_user = User(
            username="signed-other",
            password_hash=hash_password("signed-other"),
            is_admin=False,
        )
        session.add(another_user)
        session.commit()

        another_user_id = int(cast(Any, another_user.id))
        task = Task(
            id=801,
            user_id=another_user_id,
            title="Signed redirect denied",
            description="other user's file",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            another_user_id,
            int(cast(Any, task.id)),
            "signed-secret.txt",
            "secret content",
        )
        uploaded_file.storage_status = "available"
        uploaded_file.storage_key = (
            f"users/{another_user_id}/uploads/{uploaded_file.file_id}/signed-secret.txt"
        )
        uploaded_file.storage_backend = "s3"
        session.commit()

        def fail_signed_access_url(self, **kwargs):
            del self, kwargs
            raise AssertionError("access check must happen before signing")

        monkeypatch.setattr(ManagedFileRef, "signed_access_url", fail_signed_access_url)

        client = TestClient(test_app)
        user_headers = create_auth_headers(regular_user)

        for path in [
            f"/api/files/download/{uploaded_file.file_id}",
            f"/api/files/preview/{uploaded_file.file_id}",
        ]:
            response = client.get(
                path,
                headers=user_headers,
                follow_redirects=False,
            )
            assert response.status_code == 404

    def test_missing_file_id_returns_404(self, test_db, temp_uploads_dir):
        admin_user, regular_user, test_app, session = test_db
        del regular_user, session, temp_uploads_dir
        client = TestClient(test_app)
        admin_headers = create_auth_headers(admin_user)
        response = client.get(
            "/api/files/download/00000000-0000-0000-0000-000000000000",
            headers=admin_headers,
        )
        assert response.status_code == 404

    def test_delete_file_by_file_id(self, test_db, temp_uploads_dir):
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=81,
            user_id=regular_user_id,
            title="Delete Task",
            description="delete test",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "delete_me.txt",
            "to delete",
        )
        file_path = Path(str(uploaded_file.storage_path))
        assert file_path.exists()

        client = TestClient(test_app)
        user_headers = create_auth_headers(regular_user)
        response = client.delete(
            f"/api/files/{uploaded_file.file_id}", headers=user_headers
        )

        assert response.status_code == 200
        assert not file_path.exists()
        assert (
            session.query(UploadedFile)
            .filter(UploadedFile.file_id == uploaded_file.file_id)
            .first()
            is None
        )

    def test_public_preview_allows_relative_asset_in_same_directory(
        self, test_db, temp_uploads_dir
    ):
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=82,
            user_id=regular_user_id,
            title="Preview Task",
            description="public preview test",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "index.html",
            "<img src='assets/pic.txt'>",
        )

        asset_dir = Path(str(uploaded_file.storage_path)).parent / "assets"
        asset_dir.mkdir(parents=True, exist_ok=True)
        asset_file = asset_dir / "pic.txt"
        asset_file.write_text("asset content")

        client = TestClient(test_app)
        response = client.get(
            f"/api/files/public/preview/{uploaded_file.file_id}",
            params={"relative_path": "assets/pic.txt"},
            headers=create_auth_headers(regular_user),
        )

        assert response.status_code == 200
        assert response.content == b"asset content"

    def test_public_preview_restores_durable_relative_asset(
        self, test_db, temp_uploads_dir, monkeypatch, tmp_path
    ):
        monkeypatch.setenv("XAGENT_FILE_STORAGE_URI", (tmp_path / "objects").as_uri())
        get_unscoped_file_storage.cache_clear()
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=85,
            user_id=regular_user_id,
            title="Preview Task",
            description="public durable preview test",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "index.html",
            "<script src='assets/app.js'></script>",
        )

        asset_path = Path(str(uploaded_file.storage_path)).parent / "assets" / "app.js"
        asset_path.parent.mkdir(parents=True, exist_ok=True)
        asset_path.write_text("console.log('asset');", encoding="utf-8")
        storage_key = (
            f"users/{regular_user_id}/tasks/{task.id}/outputs/asset-file/"
            "output/assets/app.js"
        )
        stored_object = get_unscoped_file_storage().put_file(
            asset_path,
            storage_key,
            "application/javascript",
        )
        asset_path.unlink()
        asset_record = UploadedFile(
            user_id=regular_user_id,
            task_id=int(cast(Any, task.id)),
            filename="app.js",
            storage_path=str(asset_path),
            storage_backend=stored_object.backend,
            storage_key=stored_object.key,
            storage_uri=stored_object.uri,
            checksum=stored_object.checksum,
            etag=stored_object.etag,
            storage_status="available",
            workspace_relative_path="output/assets/app.js",
            workspace_category="output",
            mime_type="application/javascript",
            file_size=len("console.log('asset');".encode("utf-8")),
        )
        session.add(asset_record)
        session.commit()

        client = TestClient(test_app)
        response = client.get(
            f"/api/files/public/preview/{uploaded_file.file_id}",
            params={"relative_path": "assets/app.js"},
            headers=create_auth_headers(regular_user),
        )

        assert response.status_code == 200
        assert response.content == b"console.log('asset');"
        assert asset_path.exists()

    def test_public_preview_blocks_parent_traversal(self, test_db, temp_uploads_dir):
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))

        task_a = Task(
            id=83,
            user_id=regular_user_id,
            title="Task A",
            description="base file",
        )
        task_b = Task(
            id=84,
            user_id=regular_user_id,
            title="Task B",
            description="secret file",
        )
        session.add(task_a)
        session.add(task_b)
        session.commit()

        base_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task_a.id)),
            "index.html",
            "base",
        )
        create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task_b.id)),
            "secret.txt",
            "top secret",
        )

        client = TestClient(test_app)
        response = client.get(
            f"/api/files/public/preview/{base_file.file_id}",
            params={"relative_path": "../../web_task_84/output/secret.txt"},
            headers=create_auth_headers(regular_user),
        )

        assert response.status_code == 403
        assert response.json()["detail"] == "Access denied"

    def test_public_preview_sets_no_store_cache_control(
        self, test_db, temp_uploads_dir
    ):
        # The public route is loaded directly as <img>/<audio>/<video> src on
        # share surfaces, which fetches automatically on render. Without this
        # header the tokened URL and its bytes could land in browser disk
        # cache and outlive the guest session.
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=85,
            user_id=regular_user_id,
            title="Cache header test",
            description="public preview cache header test",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "clip.txt",
            "media bytes",
        )

        client = TestClient(test_app)
        response = client.get(
            f"/api/files/public/preview/{uploaded_file.file_id}",
            headers=create_auth_headers(regular_user),
        )

        assert response.status_code == 200
        assert response.headers["cache-control"] == "private, no-store"

    def test_public_preview_sets_no_store_cache_control_for_rasterized_svg(
        self, test_db, temp_uploads_dir, monkeypatch, tmp_path
    ):
        # The SVG branch of _inline_preview_response returns a separate
        # FileResponse for the rasterized PNG -- the header must reach that
        # branch too, not just the generic pass-through one exercised above.
        # rasterize_svg_bytes is stubbed to avoid a hard dependency on the
        # native cairo library in this environment; the extra_headers
        # plumbing under test doesn't depend on the rasterized output.
        monkeypatch.setenv("XAGENT_STORAGE_ROOT", str(tmp_path))
        monkeypatch.setattr(
            files_module, "rasterize_svg_bytes", lambda svg_bytes: b"fake-png-bytes"
        )

        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=87,
            user_id=regular_user_id,
            title="SVG cache header test",
            description="public preview cache header test for svg",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "icon.svg",
            "<svg xmlns='http://www.w3.org/2000/svg'></svg>",
        )

        client = TestClient(test_app)
        response = client.get(
            f"/api/files/public/preview/{uploaded_file.file_id}",
            headers=create_auth_headers(regular_user),
        )

        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"
        assert response.headers["cache-control"] == "private, no-store"

    def test_authenticated_preview_keeps_default_caching(
        self, test_db, temp_uploads_dir
    ):
        # The authenticated in-app preview route must not get the public
        # route's no-store override: chat images there rely on ordinary
        # browser caching across repeated renders of the same message.
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=86,
            user_id=regular_user_id,
            title="Authenticated cache header test",
            description="authenticated preview cache header test",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "clip.txt",
            "media bytes",
        )

        client = TestClient(test_app)
        user_headers = create_auth_headers(regular_user)
        response = client.get(
            f"/api/files/preview/{uploaded_file.file_id}", headers=user_headers
        )

        assert response.status_code == 200
        # Starlette's FileResponse sets no Cache-Control by default; assert
        # that exactly, not just "not the public value" -- a regression that
        # set some other Cache-Control here would slip past a weaker check.
        assert "cache-control" not in response.headers

    def test_stream_ticket_authorizes_preview_without_bearer_header(
        self, test_db, temp_uploads_dir
    ):
        # A media element (<video>/<audio>) cannot send an Authorization
        # header, so it loads the preview URL directly using a ticket minted
        # by a Bearer-authenticated request instead.
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=90,
            user_id=regular_user_id,
            title="Stream ticket test",
            description="stream ticket test",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "clip.mp4",
            "video bytes",
        )

        client = TestClient(test_app)
        user_headers = create_auth_headers(regular_user)
        ticket_response = client.get(
            f"/api/files/stream-tickets/{uploaded_file.file_id}",
            headers=user_headers,
        )
        assert ticket_response.status_code == 200
        path = ticket_response.json()["path"]
        assert path.startswith(f"/api/files/preview/{uploaded_file.file_id}?ticket=")

        preview_response = client.get(path)

        assert preview_response.status_code == 200
        assert preview_response.content == b"video bytes"
        assert preview_response.headers["cache-control"] == "private, no-store"

    def test_stream_ticket_cannot_be_replayed_against_a_different_file(
        self, test_db, temp_uploads_dir
    ):
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=91,
            user_id=regular_user_id,
            title="Stream ticket scope test",
            description="stream ticket scope test",
        )
        session.add(task)
        session.commit()

        clip = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "clip.mp4",
            "video bytes",
        )
        other_clip = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "other.mp4",
            "other video bytes",
        )

        client = TestClient(test_app)
        user_headers = create_auth_headers(regular_user)
        ticket_response = client.get(
            f"/api/files/stream-tickets/{clip.file_id}", headers=user_headers
        )
        ticket = ticket_response.json()["path"].split("ticket=")[1]

        response = client.get(
            f"/api/files/preview/{other_clip.file_id}", params={"ticket": ticket}
        )

        assert response.status_code == 401

    def test_stream_ticket_cannot_bypass_file_ownership_check(
        self, test_db, temp_uploads_dir
    ):
        # Minting a ticket never checks ownership -- it defers to the same
        # access check the Bearer path enforces at redemption time. A ticket
        # minted for a file the caller doesn't own must still 404 rather than
        # leak the file, as if it did not exist.
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        another_user = User(
            username="another_ticket_user",
            password_hash=hash_password("another"),
            is_admin=False,
        )
        session.add(another_user)
        session.commit()

        another_user_id = int(cast(Any, another_user.id))
        task = Task(
            id=92,
            user_id=another_user_id,
            title="Owner-only file",
            description="owner-only file",
        )
        session.add(task)
        session.commit()

        owners_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            another_user_id,
            int(cast(Any, task.id)),
            "private.mp4",
            "private video bytes",
        )

        client = TestClient(test_app)
        regular_user_headers = create_auth_headers(regular_user)
        ticket_response = client.get(
            f"/api/files/stream-tickets/{owners_file.file_id}",
            headers=regular_user_headers,
        )
        assert ticket_response.status_code == 200
        ticket = ticket_response.json()["path"].split("ticket=")[1]

        response = client.get(
            f"/api/files/preview/{owners_file.file_id}", params={"ticket": ticket}
        )

        assert response.status_code == 404
        assert response.json() == {"detail": "File not found"}

    def test_stream_ticket_cannot_bypass_ownership_check_for_legacy_file_id(
        self, test_db, temp_uploads_dir, monkeypatch
    ):
        # test_stream_ticket_cannot_bypass_file_ownership_check above only
        # exercises the DB-record branch; this covers a legacy file_id with
        # no UploadedFile record at all. _resolve_file_path refuses a path
        # that leaves the caller's own uploads root, so the foreign file is
        # reported exactly like a missing one.
        import xagent.web.api.legacy_file as legacy_file_module

        monkeypatch.setattr(
            legacy_file_module, "get_uploads_dir", lambda: temp_uploads_dir
        )

        admin_user, regular_user, test_app, session = test_db
        del admin_user
        owner_id = int(cast(Any, regular_user.id))
        other_user = User(
            username="legacy-ticket-other",
            password_hash=hash_password("legacy-ticket-other"),
            is_admin=False,
        )
        session.add(other_user)
        session.commit()

        task = Task(
            id=236,
            user_id=owner_id,
            title="Owner-only legacy task",
            description="owner-only legacy task",
        )
        session.add(task)
        session.commit()

        legacy_relative_path = "web_task_236/output/private.mp4"
        legacy_file_path = temp_uploads_dir / f"user_{owner_id}" / legacy_relative_path
        legacy_file_path.parent.mkdir(parents=True, exist_ok=True)
        legacy_file_path.write_bytes(b"private legacy video bytes")

        client = TestClient(test_app)
        other_user_headers = create_auth_headers(other_user)
        ticket_response = client.get(
            f"/api/files/stream-tickets/{quote(legacy_relative_path, safe='')}",
            headers=other_user_headers,
        )
        assert ticket_response.status_code == 200
        ticket = ticket_response.json()["path"].split("ticket=")[1]

        response = client.get(
            f"/api/files/preview/{quote(legacy_relative_path, safe='')}",
            params={"ticket": ticket},
        )

        assert response.status_code == 404
        assert response.json() == {"detail": "File not found"}

    def test_stream_ticket_mint_and_redeem_for_slash_bearing_legacy_file_id(
        self, test_db, temp_uploads_dir, monkeypatch
    ):
        # A legacy file_id can be an arbitrary relative path containing
        # slashes, with no UploadedFile DB record at all -- confirm the
        # mint response's quote(..., safe='')-encoded path round-trips
        # correctly through {file_id:path} on redemption.
        import xagent.web.api.legacy_file as legacy_file_module

        # resolve_legacy_file_path resolves get_uploads_dir() through its
        # own module-local import binding, separate from the one
        # temp_uploads_dir already patches on xagent.web.api.files -- both
        # must point at the same temp directory for this filesystem-scan
        # path (unlike the DB-record path other tests exercise, which
        # stores an absolute path directly and never calls this).
        monkeypatch.setattr(
            legacy_file_module, "get_uploads_dir", lambda: temp_uploads_dir
        )

        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))

        legacy_relative_path = "web_task_235/output/clip.mp4"
        legacy_file_path = (
            temp_uploads_dir / f"user_{regular_user_id}" / legacy_relative_path
        )
        legacy_file_path.parent.mkdir(parents=True, exist_ok=True)
        legacy_file_path.write_bytes(b"legacy video bytes")

        client = TestClient(test_app)
        user_headers = create_auth_headers(regular_user)
        ticket_response = client.get(
            f"/api/files/stream-tickets/{quote(legacy_relative_path, safe='')}",
            headers=user_headers,
        )
        assert ticket_response.status_code == 200
        path = ticket_response.json()["path"]
        assert path.startswith(
            f"/api/files/preview/{quote(legacy_relative_path, safe='')}?ticket="
        )

        preview_response = client.get(path)

        assert preview_response.status_code == 200
        assert preview_response.content == b"legacy video bytes"

    def test_minted_ticket_expiry_honors_the_configured_ttl(
        self, test_db, temp_uploads_dir, monkeypatch
    ):
        # tests/core/test_config.py already covers
        # get_file_stream_ticket_ttl_seconds() parsing/validating the env
        # var in isolation; this instead confirms the mint endpoint actually
        # wires that configured value into the minted JWT's own exp claim,
        # not just some other hardcoded default.
        import time

        import jwt as pyjwt

        monkeypatch.setenv("XAGENT_FILE_STREAM_TICKET_TTL_SECONDS", "120")
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=108,
            user_id=regular_user_id,
            title="TTL config test",
            description="ttl config test",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "clip.mp4",
            "video bytes",
        )

        client = TestClient(test_app)
        user_headers = create_auth_headers(regular_user)
        ticket_response = client.get(
            f"/api/files/stream-tickets/{uploaded_file.file_id}",
            headers=user_headers,
        )
        assert ticket_response.status_code == 200
        after_mint = time.time()
        ticket = ticket_response.json()["path"].split("ticket=")[1]

        claims = pyjwt.decode(ticket, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])

        # Measure after the response: CI may leave the request queued for a
        # long time before the endpoint mints the token. PyJWT stores integer
        # seconds, so allow its one-second truncation plus a small response
        # scheduling margin while still pinning the configured 120-second TTL.
        assert 115 <= claims["exp"] - after_mint <= 120

    def test_preview_rejects_an_access_token_used_as_a_ticket(
        self, test_db, temp_uploads_dir
    ):
        # type: "access" must not be redeemable via ?ticket= -- the two
        # credential kinds must stay disjoint even though both are signed
        # with the same secret.
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=97,
            user_id=regular_user_id,
            title="Access token as ticket test",
            description="access token as ticket test",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "clip.mp4",
            "video bytes",
        )

        access_token = create_auth_headers(regular_user)["Authorization"].removeprefix(
            "Bearer "
        )

        client = TestClient(test_app)
        response = client.get(
            f"/api/files/preview/{uploaded_file.file_id}",
            params={"ticket": access_token},
        )

        assert response.status_code == 401

    def test_stream_ticket_rejected_as_a_bearer_credential(
        self, test_db, temp_uploads_dir
    ):
        # The symmetric direction: type: "file_stream_ticket" must not be
        # accepted as a plain Bearer credential either.
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=98,
            user_id=regular_user_id,
            title="Ticket as bearer test",
            description="ticket as bearer test",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "clip.mp4",
            "video bytes",
        )

        client = TestClient(test_app)
        user_headers = create_auth_headers(regular_user)
        ticket_response = client.get(
            f"/api/files/stream-tickets/{uploaded_file.file_id}",
            headers=user_headers,
        )
        ticket = ticket_response.json()["path"].split("ticket=")[1]

        response = client.get(
            f"/api/files/preview/{uploaded_file.file_id}",
            headers={"Authorization": f"Bearer {ticket}"},
        )

        assert response.status_code == 401

    def test_mint_endpoint_requires_a_bearer_credential(
        self, test_db, temp_uploads_dir
    ):
        # issue_preview_stream_ticket uses the standard get_current_user
        # dependency, same as every other authenticated file route -- no
        # special-cased auth logic to verify here beyond that it's actually
        # wired up. A garbage/expired Bearer is rejected 401 by
        # get_current_user's own code (_required_http_rejection), which is
        # deterministic regardless of FastAPI version. A completely missing
        # Authorization header is instead rejected directly by FastAPI's
        # HTTPBearer(auto_error=True) before get_current_user's body ever
        # runs, and that status code is NOT asserted here: it's 403 on the
        # project's locked fastapi==0.115.14 (uv.lock) but empirically 401
        # against fastapi==0.135.1, whatever happens to be installed in a
        # given environment -- this is the version sensitivity documented
        # at _user_from_bearer_or_stream_ticket's own "Not authenticated"
        # comment, and this endpoint has no equivalent explicit-403 guard.
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=107,
            user_id=regular_user_id,
            title="Mint auth test",
            description="mint auth test",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "clip.mp4",
            "video bytes",
        )

        client = TestClient(test_app)

        no_header_response = client.get(
            f"/api/files/stream-tickets/{uploaded_file.file_id}"
        )
        assert no_header_response.status_code in (401, 403)

        garbage_bearer_response = client.get(
            f"/api/files/stream-tickets/{uploaded_file.file_id}",
            headers={"Authorization": "Bearer not-a-real-token"},
        )
        assert garbage_bearer_response.status_code == 401

    def test_preview_rejects_ticket_signed_with_wrong_secret(
        self, test_db, temp_uploads_dir
    ):
        import jwt as pyjwt

        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=99,
            user_id=regular_user_id,
            title="Wrong secret ticket test",
            description="wrong secret ticket test",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "clip.mp4",
            "video bytes",
        )

        forged_ticket = pyjwt.encode(
            {
                "type": "file_stream_ticket",
                "sub": regular_user.username,
                "user_id": regular_user.id,
                "file_id": uploaded_file.file_id,
            },
            "not-the-real-secret",
            algorithm="HS256",
        )

        client = TestClient(test_app)
        response = client.get(
            f"/api/files/preview/{uploaded_file.file_id}",
            params={"ticket": forged_ticket},
        )

        assert response.status_code == 401

    def test_preview_rejects_ticket_for_a_deleted_user(self, test_db, temp_uploads_dir):
        import jwt as pyjwt

        from xagent.web.auth_config import JWT_ALGORITHM, JWT_SECRET_KEY

        admin_user, regular_user, test_app, session = test_db
        del admin_user, regular_user
        deleted_user = User(
            username="soon_deleted",
            password_hash=hash_password("soon_deleted"),
            is_admin=False,
        )
        session.add(deleted_user)
        session.commit()

        deleted_user_id = int(cast(Any, deleted_user.id))
        deleted_username = str(deleted_user.username)

        # _user_from_stream_ticket rejects on the user lookup alone, before
        # ever resolving a file -- no task/upload needs to exist for this
        # deleted user, which also avoids a real cascade-delete headache.
        ticket = pyjwt.encode(
            {
                "type": "file_stream_ticket",
                "sub": deleted_username,
                "user_id": deleted_user_id,
                "file_id": "irrelevant-file-id",
            },
            JWT_SECRET_KEY,
            algorithm=JWT_ALGORITHM,
        )

        session.delete(deleted_user)
        session.commit()

        client = TestClient(test_app)
        response = client.get(
            "/api/files/preview/irrelevant-file-id",
            params={"ticket": ticket},
        )

        assert response.status_code == 401

    def test_empty_ticket_query_param_falls_through_to_bearer_path(
        self, test_db, temp_uploads_dir
    ):
        # ?ticket= with an empty string must not short-circuit into the
        # ticket branch (an empty ticket would then fail JWT decoding);
        # it should behave exactly as if no ticket param were sent.
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=101,
            user_id=regular_user_id,
            title="Empty ticket test",
            description="empty ticket test",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "clip.mp4",
            "video bytes",
        )

        client = TestClient(test_app)
        user_headers = create_auth_headers(regular_user)
        response = client.get(
            f"/api/files/preview/{uploaded_file.file_id}",
            params={"ticket": ""},
            headers=user_headers,
        )

        assert response.status_code == 200
        assert response.content == b"video bytes"
        # No ticket was actually redeemed, so this must not get the
        # ticket path's no-store override.
        assert "cache-control" not in response.headers

    def test_ticket_takes_precedence_over_a_mismatched_bearer_header(
        self, test_db, temp_uploads_dir
    ):
        # _user_from_bearer_or_stream_ticket checks `if ticket:` before
        # ever looking at the Bearer header -- confirm a valid ticket for
        # one user is honored even when a *different* user's Bearer
        # header is also present, rather than the two being reconciled or
        # the Bearer header silently winning. The mismatched Bearer must
        # belong to a non-admin user with no access to the file: an admin
        # Bearer would also pass _check_file_access on its own, making a
        # 200 non-discriminating between "the ticket won" and "the admin
        # Bearer silently won instead".
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        other_user = User(
            username="precedence-other",
            password_hash=hash_password("precedence-other"),
            is_admin=False,
        )
        session.add(other_user)
        session.commit()

        task = Task(
            id=102,
            user_id=regular_user_id,
            title="Precedence test",
            description="precedence test",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "clip.mp4",
            "video bytes",
        )

        client = TestClient(test_app)
        regular_user_headers = create_auth_headers(regular_user)
        ticket_response = client.get(
            f"/api/files/stream-tickets/{uploaded_file.file_id}",
            headers=regular_user_headers,
        )
        ticket = ticket_response.json()["path"].split("ticket=")[1]

        other_user_headers = create_auth_headers(other_user)
        response = client.get(
            f"/api/files/preview/{uploaded_file.file_id}",
            params={"ticket": ticket},
            headers=other_user_headers,
        )

        assert response.status_code == 200
        assert response.content == b"video bytes"

    def test_preview_rejects_garbage_ticket_even_with_a_valid_bearer_header(
        self, test_db, temp_uploads_dir
    ):
        # Completes the precedence test above from the other direction: a
        # present-but-broken ticket short-circuits before the Bearer header
        # is ever examined, so a valid Bearer for the file's own owner does
        # NOT rescue a garbage ticket via fallthrough.
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=106,
            user_id=regular_user_id,
            title="Garbage ticket precedence test",
            description="garbage ticket precedence test",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "clip.mp4",
            "video bytes",
        )

        client = TestClient(test_app)
        user_headers = create_auth_headers(regular_user)
        response = client.get(
            f"/api/files/preview/{uploaded_file.file_id}",
            params={"ticket": "not-a-real-ticket"},
            headers=user_headers,
        )

        assert response.status_code == 401
        assert response.json()["detail"] == "Invalid or expired ticket"

    def test_ticket_authenticated_preview_can_use_accel_redirect(
        self, test_db, temp_uploads_dir, monkeypatch
    ):
        # The redirect fast paths are no longer gated on "not ticket" --
        # confirm a ticketed request actually reaches the accel-redirect
        # branch instead of being forced through the app process, and
        # still carries the no-store guard on that response.
        monkeypatch.setenv("XAGENT_FILE_DELIVERY_ACCEL_REDIRECT_ENABLED", "true")
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=103,
            user_id=regular_user_id,
            title="Ticket accel redirect test",
            description="ticket accel redirect test",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "clip.mp4",
            "video bytes",
        )

        client = TestClient(test_app)
        user_headers = create_auth_headers(regular_user)
        ticket_response = client.get(
            f"/api/files/stream-tickets/{uploaded_file.file_id}",
            headers=user_headers,
        )
        path = ticket_response.json()["path"]

        response = client.get(path, follow_redirects=False)

        assert response.status_code == 200
        assert "x-accel-redirect" in response.headers
        assert response.headers["cache-control"] == "private, no-store"

    def test_bearer_authenticated_preview_keeps_default_caching_on_accel_redirect(
        self, test_db, temp_uploads_dir, monkeypatch
    ):
        # test_authenticated_preview_keeps_default_caching only exercises
        # the direct content-serving exit; without this, a regression that
        # threaded no-store unconditionally into _accel_redirect_response
        # (instead of only via cache_headers, gated on ticket presence)
        # would pass the whole suite undetected, since no other Bearer
        # request reaches this exit.
        monkeypatch.setenv("XAGENT_FILE_DELIVERY_ACCEL_REDIRECT_ENABLED", "true")
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=109,
            user_id=regular_user_id,
            title="Bearer accel redirect caching test",
            description="bearer accel redirect caching test",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "clip.mp4",
            "video bytes",
        )

        client = TestClient(test_app)
        user_headers = create_auth_headers(regular_user)
        response = client.get(
            f"/api/files/preview/{uploaded_file.file_id}",
            headers=user_headers,
            follow_redirects=False,
        )

        assert response.status_code == 200
        assert "x-accel-redirect" in response.headers
        assert "cache-control" not in response.headers

    def test_ticket_authenticated_preview_serves_partial_content_for_range_requests(
        self, test_db, temp_uploads_dir
    ):
        # The entire point of the ticket mechanism is progressive playback
        # via HTTP Range requests -- this exercises that end-to-end on a
        # ticket-authenticated request against the direct content-serving
        # exit (Starlette's FileResponse implements Range support; the
        # accel/durable redirect exits delegate real Range serving to
        # nginx/the object store instead and are covered separately).
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=104,
            user_id=regular_user_id,
            title="Ticket range request test",
            description="ticket range request test",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "clip.mp4",
            "0123456789video bytes",
        )

        client = TestClient(test_app)
        user_headers = create_auth_headers(regular_user)
        ticket_response = client.get(
            f"/api/files/stream-tickets/{uploaded_file.file_id}",
            headers=user_headers,
        )
        path = ticket_response.json()["path"]

        response = client.get(path, headers={"Range": "bytes=0-4"})

        assert response.status_code == 206
        assert response.content == b"01234"
        assert response.headers["content-range"] == "bytes 0-4/21"
        assert response.headers["cache-control"] == "private, no-store"

    def test_ticket_authenticated_preview_can_use_durable_redirect(
        self, test_db, temp_uploads_dir, monkeypatch
    ):
        # Mirrors test_ticket_authenticated_preview_can_use_accel_redirect
        # for the other redirect fast path: the durable-object signed-URL
        # 307, which was also previously gated on "not ticket" before this
        # PR's fix and is where a real deployment would delegate Range
        # serving to the object store for large ticketed media.
        from xagent.web.services.managed_file_ref import ManagedFileRef

        monkeypatch.setenv("XAGENT_FILE_DELIVERY_REDIRECT_ENABLED", "true")
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=105,
            user_id=regular_user_id,
            title="Ticket durable redirect test",
            description="ticket durable redirect test",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "clip.mp4",
            "video bytes",
        )
        uploaded_file.storage_status = "available"
        uploaded_file.storage_key = (
            f"users/{regular_user_id}/uploads/{uploaded_file.file_id}/clip.mp4"
        )
        uploaded_file.storage_backend = "s3"
        session.commit()

        monkeypatch.setattr(
            ManagedFileRef,
            "signed_access_url",
            lambda self, **kwargs: "https://durable.example/clip.mp4?sig=abc",
        )

        client = TestClient(test_app)
        user_headers = create_auth_headers(regular_user)
        ticket_response = client.get(
            f"/api/files/stream-tickets/{uploaded_file.file_id}",
            headers=user_headers,
        )
        path = ticket_response.json()["path"]

        response = client.get(path, follow_redirects=False)

        assert response.status_code == 307
        assert (
            response.headers["location"] == "https://durable.example/clip.mp4?sig=abc"
        )
        assert response.headers["cache-control"] == "private, no-store"

    def test_bearer_authenticated_preview_keeps_default_caching_on_durable_redirect(
        self, test_db, temp_uploads_dir, monkeypatch
    ):
        # Durable-redirect counterpart to
        # test_bearer_authenticated_preview_keeps_default_caching_on_accel_redirect:
        # without this, a regression that threaded no-store unconditionally
        # into _durable_redirect_response would also pass the whole suite
        # undetected, since no other Bearer request reaches this exit either.
        from xagent.web.services.managed_file_ref import ManagedFileRef

        monkeypatch.setenv("XAGENT_FILE_DELIVERY_REDIRECT_ENABLED", "true")
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=110,
            user_id=regular_user_id,
            title="Bearer durable redirect caching test",
            description="bearer durable redirect caching test",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "clip.mp4",
            "video bytes",
        )
        uploaded_file.storage_status = "available"
        uploaded_file.storage_key = (
            f"users/{regular_user_id}/uploads/{uploaded_file.file_id}/clip.mp4"
        )
        uploaded_file.storage_backend = "s3"
        session.commit()

        monkeypatch.setattr(
            ManagedFileRef,
            "signed_access_url",
            lambda self, **kwargs: "https://durable.example/clip.mp4?sig=abc",
        )

        client = TestClient(test_app)
        user_headers = create_auth_headers(regular_user)
        response = client.get(
            f"/api/files/preview/{uploaded_file.file_id}",
            headers=user_headers,
            follow_redirects=False,
        )

        assert response.status_code == 307
        assert (
            response.headers["location"] == "https://durable.example/clip.mp4?sig=abc"
        )
        assert "cache-control" not in response.headers

    def test_preview_rejects_garbage_ticket(self, test_db, temp_uploads_dir):
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=93,
            user_id=regular_user_id,
            title="Garbage ticket test",
            description="garbage ticket test",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "clip.mp4",
            "video bytes",
        )

        client = TestClient(test_app)
        response = client.get(
            f"/api/files/preview/{uploaded_file.file_id}",
            params={"ticket": "not-a-real-jwt"},
        )

        assert response.status_code == 401

    def test_preview_rejects_expired_ticket(self, test_db, temp_uploads_dir):
        from datetime import datetime, timedelta, timezone

        import jwt as pyjwt

        from xagent.web.auth_config import JWT_ALGORITHM, JWT_SECRET_KEY

        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=94,
            user_id=regular_user_id,
            title="Expired ticket test",
            description="expired ticket test",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "clip.mp4",
            "video bytes",
        )

        expired_ticket = pyjwt.encode(
            {
                "type": "file_stream_ticket",
                "sub": regular_user.username,
                "user_id": regular_user.id,
                "file_id": uploaded_file.file_id,
                "exp": datetime.now(timezone.utc) - timedelta(minutes=1),
            },
            JWT_SECRET_KEY,
            algorithm=JWT_ALGORITHM,
        )

        client = TestClient(test_app)
        response = client.get(
            f"/api/files/preview/{uploaded_file.file_id}",
            params={"ticket": expired_ticket},
        )

        assert response.status_code == 401

    def test_preview_rejects_ticket_with_malformed_claims(
        self, test_db, temp_uploads_dir
    ):
        # A ticket signed with the real secret but carrying a string
        # user_id (instead of int) exercises the _AccessTokenRejected path
        # inside _validate_access_token_claim_bindability -- distinct from
        # the JWTError paths already covered by the garbage/expired ticket
        # tests above. This server is the sole minter today, so malformed
        # claims aren't attacker-reachable, but the shared hardening this
        # ticket path reuses from access tokens should still be verified.
        from datetime import datetime, timedelta, timezone

        import jwt as pyjwt

        from xagent.web.auth_config import JWT_ALGORITHM, JWT_SECRET_KEY

        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=96,
            user_id=regular_user_id,
            title="Malformed claim ticket test",
            description="malformed claim ticket test",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "clip.mp4",
            "video bytes",
        )

        malformed_ticket = pyjwt.encode(
            {
                "type": "file_stream_ticket",
                "sub": regular_user.username,
                "user_id": str(regular_user_id),
                "file_id": uploaded_file.file_id,
                "exp": datetime.now(timezone.utc) + timedelta(minutes=5),
            },
            JWT_SECRET_KEY,
            algorithm=JWT_ALGORITHM,
        )

        client = TestClient(test_app)
        response = client.get(
            f"/api/files/preview/{uploaded_file.file_id}",
            params={"ticket": malformed_ticket},
        )

        assert response.status_code == 401
        assert response.json()["detail"] == "Invalid or expired ticket"

    def test_preview_rejects_ticket_with_non_convertible_temporal_claim(
        self, test_db, temp_uploads_dir
    ):
        # Non-convertible NumericDates must remain a credential rejection,
        # not a 500. The shared codec owns typed temporal-claim failures.
        import jwt as pyjwt

        from xagent.web.auth_config import JWT_ALGORITHM, JWT_SECRET_KEY

        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=111,
            user_id=regular_user_id,
            title="Non-convertible temporal claim ticket test",
            description="non-convertible temporal claim ticket test",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "clip.mp4",
            "video bytes",
        )

        malformed_ticket = pyjwt.encode(
            {
                "type": "file_stream_ticket",
                "sub": regular_user.username,
                "user_id": regular_user_id,
                "file_id": uploaded_file.file_id,
                "exp": float("inf"),
            },
            JWT_SECRET_KEY,
            algorithm=JWT_ALGORITHM,
        )

        client = TestClient(test_app)
        response = client.get(
            f"/api/files/preview/{uploaded_file.file_id}",
            params={"ticket": malformed_ticket},
        )

        assert response.status_code == 401
        assert response.json()["detail"] == "Invalid or expired ticket"

    def test_preview_requires_bearer_or_ticket(self, test_db, temp_uploads_dir):
        # 403, matching this pre-existing endpoint's error contract from
        # before the ticket param existed: FastAPI's default
        # HTTPBearer(auto_error=True) raises 403 "Not authenticated" for a
        # completely absent Authorization header, not 401 (401 is reserved
        # for a credential that IS present but rejected).
        admin_user, regular_user, test_app, session = test_db
        del admin_user
        regular_user_id = int(cast(Any, regular_user.id))
        task = Task(
            id=95,
            user_id=regular_user_id,
            title="No credential test",
            description="no credential test",
        )
        session.add(task)
        session.commit()

        uploaded_file = create_uploaded_file(
            session,
            temp_uploads_dir,
            regular_user_id,
            int(cast(Any, task.id)),
            "clip.mp4",
            "video bytes",
        )

        client = TestClient(test_app)
        response = client.get(f"/api/files/preview/{uploaded_file.file_id}")

        assert response.status_code == 403


# Login credentials on the public file routes (issue #4130, step 1).
ROUTES = ["preview", "download"]


def _setup(test_db, uploads: Path, agent_config: dict[str, Any] | None = None):
    admin, owner, app, session = test_db
    task = Task(user_id=owner.id, title="t", description="d", agent_config=agent_config)
    session.add(task)
    session.commit()
    file = create_uploaded_file(
        session, uploads, int(cast(Any, owner.id)), int(cast(Any, task.id)),
        "note.txt", "owner bytes",
    )  # fmt: skip
    other = User(username="other", password_hash="x", is_admin=False)
    session.add(other)
    session.commit()
    return admin, owner, other, TestClient(app), session, file


def _stream_ticket(client: TestClient, user: User, file_id: str) -> str:
    response = client.get(
        f"/api/files/stream-tickets/{file_id}", headers=create_auth_headers(user)
    )
    assert response.status_code == 200, response.text
    return response.json()["path"].split("ticket=", 1)[1]


@pytest.mark.parametrize("route", ROUTES)
def test_bearer_requires_owner_or_admin(test_db, temp_uploads_dir, route):
    admin, owner, other, client, _s, file = _setup(test_db, temp_uploads_dir)
    url = f"/api/files/public/{route}/{file.file_id}"
    for user, status in ((owner, 200), (admin, 200), (other, 403)):
        response = client.get(url, headers=create_auth_headers(user))
        assert response.status_code == status, (user.username, response.text)


@pytest.mark.parametrize("route", ROUTES)
def test_stream_ticket_requires_owner_or_admin(test_db, temp_uploads_dir, route):
    admin, owner, other, client, _s, file = _setup(test_db, temp_uploads_dir)
    url = f"/api/files/public/{route}/{file.file_id}"
    for user, status in ((owner, 200), (admin, 200), (other, 403)):
        ticket = _stream_ticket(client, user, str(file.file_id))
        response = client.get(url, params={"ticket": ticket})
        assert response.status_code == status, (user.username, response.text)


@pytest.mark.parametrize("route", ROUTES)
def test_bad_stream_tickets_are_rejected(test_db, temp_uploads_dir, route):
    _a, owner, _o, client, session, file = _setup(test_db, temp_uploads_dir)
    url = f"/api/files/public/{route}/{file.file_id}"
    assert client.get(url, params={"ticket": "garbage"}).status_code == 401

    expired = jwt.encode(
        {
            "sub": owner.username,
            "user_id": owner.id,
            "type": "file_stream_ticket",
            "file_id": file.file_id,
            "exp": datetime.now(timezone.utc) - timedelta(seconds=5),
        },
        JWT_SECRET_KEY,
        algorithm=JWT_ALGORITHM,
    )
    assert client.get(url, params={"ticket": expired}).status_code == 401

    # Bound to one file.
    ticket = _stream_ticket(client, owner, str(file.file_id))
    other_file = f"/api/files/public/{route}/{file.file_id}x"
    assert client.get(other_file, params={"ticket": ticket}).status_code == 401

    # A revoked login no longer opens the file, by ticket or by Bearer.
    headers = create_auth_headers(owner)
    ticket = _stream_ticket(client, owner, str(file.file_id))
    owner_row = session.query(User).filter(User.id == owner.id).one()
    owner_row.session_epoch = "rotated-epoch-value-0123456789ab"
    session.commit()
    assert client.get(url, params={"ticket": ticket}).status_code == 401
    assert client.get(url, headers=headers).status_code == 401


def test_expired_login_bearer_is_rejected(test_db, temp_uploads_dir):
    _a, owner, _o, client, _s, file = _setup(test_db, temp_uploads_dir)
    expired = jwt.encode(
        {
            "sub": owner.username,
            "user_id": owner.id,
            "type": "access",
            "exp": datetime.now(timezone.utc) - timedelta(seconds=5),
        },
        JWT_SECRET_KEY,
        algorithm=JWT_ALGORITHM,
    )
    response = client.get(
        f"/api/files/public/preview/{file.file_id}",
        headers={"Authorization": f"Bearer {expired}"},
    )
    assert response.status_code == 401


@pytest.mark.parametrize("route", ROUTES)
def test_no_credential_is_refused_for_ordinary_files(test_db, temp_uploads_dir, route):
    _a, _o, _x, client, _s, file = _setup(test_db, temp_uploads_dir)
    url = f"/api/files/public/{route}/{file.file_id}"
    response = client.get(url)
    assert response.status_code == 403
    assert response.json()["detail"] == "Public file access token required"
    if route == "preview":
        asset = client.get(url, params={"relative_path": "x.png"})
        assert asset.status_code == 403


def test_public_download_is_not_cached(test_db, temp_uploads_dir):
    _a, owner, _o, client, _s, file = _setup(test_db, temp_uploads_dir)
    response = client.get(
        f"/api/files/public/download/{file.file_id}",
        headers=create_auth_headers(owner),
    )
    assert response.status_code == 200
    assert response.headers["cache-control"] == "private, no-store"


def test_guest_file_needs_guest_credential_but_owner_login_is_accepted(
    test_db, temp_uploads_dir
):
    admin, owner, other, client, _s, file = _setup(
        test_db,
        temp_uploads_dir,
        agent_config={"auth_mode": "widget", "guest_id": "guest-1"},
    )
    url = f"/api/files/public/preview/{file.file_id}"
    assert client.get(url).status_code == 403  # guest behaviour unchanged
    assert client.get(url, headers={"Authorization": "Bearer junk"}).status_code == 401
    assert client.get(url, headers=create_auth_headers(owner)).status_code == 200
    assert client.get(url, headers=create_auth_headers(admin)).status_code == 200
    assert client.get(url, headers=create_auth_headers(other)).status_code == 403
    ticket = _stream_ticket(client, owner, str(file.file_id))
    assert client.get(url, params={"ticket": ticket}).status_code == 200


def test_relative_assets_follow_the_base_file_owner(test_db, temp_uploads_dir):
    _a, owner, other, client, session, base = _setup(test_db, temp_uploads_dir)
    asset = Path(str(base.storage_path)).parent / "app.js"
    asset.write_text("console.log(1)")
    create_uploaded_file(
        session, temp_uploads_dir, int(cast(Any, owner.id)), int(cast(Any, base.task_id)),
        "app.js", "console.log(1)",
    )  # fmt: skip
    url = f"/api/files/public/preview/{base.file_id}"
    params = {"relative_path": "app.js"}
    ok = client.get(url, params=params, headers=create_auth_headers(owner))
    assert ok.status_code == 200, ok.text
    ticket = _stream_ticket(client, owner, str(base.file_id))
    assert client.get(url, params={**params, "ticket": ticket}).status_code == 200
    denied = client.get(url, params=params, headers=create_auth_headers(other))
    assert denied.status_code == 403


def test_legacy_preview_redirects_to_the_private_route(monkeypatch, test_db):
    _a, owner, app, session = test_db
    monkeypatch.setattr(
        websocket_api, "_register_legacy_preview_isolated", lambda *_: "file-123"
    )
    monkeypatch.setattr(
        websocket_api, "release_db_connection_if_clean", lambda _db: True
    )
    app = FastAPI()
    app.include_router(websocket_api.ws_router)
    app.dependency_overrides[websocket_api.get_db] = lambda: session
    response = TestClient(app).get(
        "/preview/user_1/report.pdf",
        headers=create_auth_headers(owner),
        follow_redirects=False,
    )
    assert response.status_code == 307
    assert response.headers["location"] == "/api/files/preview/file-123"


def _scoped_mint(client: TestClient, user: User, file_id: str, scope_file_id: str):
    return client.get(
        f"/api/files/stream-tickets/{file_id}",
        params={"scope_file_id": scope_file_id},
        headers=create_auth_headers(user),
    )


def _scope_files(test_db, uploads: Path):
    admin, owner, other, client, session, html = _setup(test_db, uploads)
    task = Task(user_id=other.id, title="o", description="d")
    session.add(task)
    session.commit()
    sibling = create_uploaded_file(
        session, uploads, int(cast(Any, owner.id)), int(cast(Any, html.task_id)),
        "sibling.png", "owner sibling",
    )  # fmt: skip
    foreign = create_uploaded_file(
        session, uploads, int(cast(Any, other.id)), int(cast(Any, task.id)),
        "foreign.png", "other bytes",
    )  # fmt: skip
    return admin, owner, other, client, html, sibling, foreign


def test_scoped_ticket_allows_the_authors_own_files(test_db, temp_uploads_dir):
    _admin, owner, _other, client, html, sibling, _foreign = _scope_files(
        test_db, temp_uploads_dir
    )
    assert _scoped_mint(client, owner, sibling.file_id, html.file_id).status_code == 200
    assert _scoped_mint(client, owner, html.file_id, html.file_id).status_code == 200


def test_scoped_ticket_for_admin_is_limited_to_the_documents_owner(
    test_db, temp_uploads_dir
):
    admin, _owner, _other, client, html, sibling, foreign = _scope_files(
        test_db, temp_uploads_dir
    )
    assert _scoped_mint(client, admin, sibling.file_id, html.file_id).status_code == 200
    denied = _scoped_mint(client, admin, foreign.file_id, html.file_id)
    assert denied.status_code == 403
    # The same admin can still mint it unscoped (media streaming).
    assert client.get(
        f"/api/files/stream-tickets/{foreign.file_id}",
        headers=create_auth_headers(admin),
    ).status_code == 200  # fmt: skip


def test_scoped_ticket_requires_access_to_the_scope_file(test_db, temp_uploads_dir):
    _admin, _owner, other, client, html, sibling, foreign = _scope_files(
        test_db, temp_uploads_dir
    )
    # Not the owner of the HTML: denied even for a file they own themselves.
    assert _scoped_mint(client, other, foreign.file_id, html.file_id).status_code == 403
    assert _scoped_mint(client, other, sibling.file_id, html.file_id).status_code == 403


@pytest.mark.parametrize("bad", ["not-a-uuid", "00000000-0000-0000-0000-000000000000"])
def test_scoped_ticket_rejects_unregistered_files(test_db, temp_uploads_dir, bad):
    _admin, owner, _other, client, html, _sibling, _foreign = _scope_files(
        test_db, temp_uploads_dir
    )
    assert _scoped_mint(client, owner, bad, html.file_id).status_code == 403
    assert _scoped_mint(client, owner, html.file_id, bad).status_code == 403


def test_unscoped_ticket_behaviour_is_unchanged_for_legacy_paths(
    test_db, temp_uploads_dir
):
    _admin, owner, _other, client, _html, _sibling, _foreign = _scope_files(
        test_db, temp_uploads_dir
    )
    response = client.get(
        "/api/files/stream-tickets/web_task_1/output/a.png",
        headers=create_auth_headers(owner),
    )
    assert response.status_code == 200


def test_direct_two_argument_call_stays_unscoped():
    # Deployments wrap the mint route and call the function directly with
    # (file_id, user): the new parameters must default to plain values, not
    # truthy FastAPI Query()/Depends() markers.
    import asyncio

    user = User(id=7, username="direct", password_hash="x", is_admin=False)
    result = asyncio.run(files_module.issue_preview_stream_ticket("some-file", user))
    assert result["path"].startswith("/api/files/preview/some-file?ticket=")


# A foreign file and a missing one must be indistinguishable (issue #4161).
MISSING_UUID = "00000000-0000-0000-0000-000000000000"


@pytest.mark.parametrize("route", ["download", "preview", "preview-pdf"])
def test_foreign_registered_file_matches_missing_file(test_db, temp_uploads_dir, route):
    _admin, _owner, other, client, _session, file = _setup(test_db, temp_uploads_dir)
    headers = create_auth_headers(other)
    foreign = client.get(f"/api/files/{route}/{file.file_id}", headers=headers)
    missing = client.get(f"/api/files/{route}/{MISSING_UUID}", headers=headers)
    assert foreign.status_code == missing.status_code == 404
    assert foreign.json() == missing.json() == {"detail": "File not found"}


def test_foreign_registered_file_delete_matches_missing_file(test_db, temp_uploads_dir):
    _admin, _owner, other, client, _session, file = _setup(test_db, temp_uploads_dir)
    headers = create_auth_headers(other)
    foreign = client.delete(f"/api/files/{file.file_id}", headers=headers)
    missing = client.delete(f"/api/files/{MISSING_UUID}", headers=headers)
    assert foreign.status_code == missing.status_code == 404
    assert foreign.json() == missing.json() == {"detail": "File not found"}
    assert Path(str(file.storage_path)).exists()


@pytest.mark.parametrize("route", ["download", "preview"])
def test_admin_still_reads_another_users_registered_file(
    test_db, temp_uploads_dir, route
):
    admin, _owner, _other, client, _session, file = _setup(test_db, temp_uploads_dir)
    response = client.get(
        f"/api/files/{route}/{file.file_id}", headers=create_auth_headers(admin)
    )
    assert response.status_code == 200, response.text
    assert response.content == b"owner bytes"


def test_admin_delete_removes_another_users_registered_file(test_db, temp_uploads_dir):
    admin, _owner, _other, client, _session, file = _setup(test_db, temp_uploads_dir)
    response = client.delete(
        f"/api/files/{file.file_id}", headers=create_auth_headers(admin)
    )
    assert response.status_code == 200, response.text
    assert not Path(str(file.storage_path)).exists()


def test_admin_preview_pdf_reads_another_users_pptx(
    test_db, temp_uploads_dir, monkeypatch, tmp_path
):
    admin, owner, _other, client, session, file = _setup(test_db, temp_uploads_dir)
    deck = create_uploaded_file(
        session,
        temp_uploads_dir,
        int(cast(Any, owner.id)),
        int(cast(Any, file.task_id)),
        "deck.pptx",
        "PK",
    )
    pdf = tmp_path / "deck.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    async def fake_convert(*_args, **_kwargs):
        return pdf

    monkeypatch.setattr(files_module, "_convert_pptx_to_pdf", fake_convert)
    response = client.get(
        f"/api/files/preview-pdf/{deck.file_id}", headers=create_auth_headers(admin)
    )
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "application/pdf"


def test_admin_stream_ticket_redeems_another_users_file(test_db, temp_uploads_dir):
    admin, _owner, _other, client, _session, file = _setup(test_db, temp_uploads_dir)
    ticket = _stream_ticket(client, admin, str(file.file_id))
    response = client.get(
        f"/api/files/preview/{file.file_id}", params={"ticket": ticket}
    )
    assert response.status_code == 200, response.text
    assert response.content == b"owner bytes"


LEGACY_ROUTES = ["download", "preview", "preview-pdf", "delete", "stream-ticket"]


@pytest.fixture
def legacy_uploads(temp_uploads_dir, monkeypatch):
    import xagent.web.api.legacy_file as legacy_file_module

    monkeypatch.setattr(legacy_file_module, "get_uploads_dir", lambda: temp_uploads_dir)
    return temp_uploads_dir


def _legacy_request(client: TestClient, route: str, headers: dict, path: str):
    encoded = quote(path, safe="")
    if route == "stream-ticket":
        minted = client.get(f"/api/files/stream-tickets/{encoded}", headers=headers)
        assert minted.status_code == 200, minted.text
        return client.get(minted.json()["path"])
    if route == "delete":
        return client.delete(f"/api/files/{encoded}", headers=headers)
    return client.get(f"/api/files/{route}/{encoded}", headers=headers)


@pytest.mark.parametrize("route", LEGACY_ROUTES)
def test_foreign_legacy_path_matches_missing_legacy_path(
    test_db, legacy_uploads, route
):
    uploads = legacy_uploads
    _admin, _owner, other, client, _session, file = _setup(test_db, uploads)
    # The caller's own uploads root must exist for the path to resolve at all.
    (uploads / f"user_{other.id}").mkdir()
    base = f"web_task_{file.task_id}/output"
    headers = create_auth_headers(other)
    for name in ("note.txt", "missing.txt"):
        response = _legacy_request(client, route, headers, f"{base}/{name}")
        assert response.status_code == 404
        assert response.json() == {"detail": "File not found"}


@pytest.mark.parametrize("route", LEGACY_ROUTES)
def test_foreign_legacy_traversal_matches_missing_legacy_path(
    test_db, legacy_uploads, route
):
    uploads = legacy_uploads
    _admin, _owner, other, client, _session, file = _setup(test_db, uploads)
    own_root = uploads / f"user_{other.id}"
    own_root.mkdir()
    # Same basename as the foreign request: a basename fallback would hand
    # this file back for a ".." path whose target does not exist.
    (own_root / "note.txt").write_text("caller bytes")
    base = f"../user_{file.user_id}/web_task_{file.task_id}/output"
    paths = (
        f"{base}/note.txt",  # foreign target exists
        f"{base}/missing/note.txt",  # foreign target missing, same basename
    )
    headers = create_auth_headers(other)
    for path in paths:
        response = _legacy_request(client, route, headers, path)
        assert response.status_code == 404
        assert response.json() == {"detail": "File not found"}
    assert Path(str(file.storage_path)).exists()
    assert (own_root / "note.txt").read_text() == "caller bytes"


@pytest.mark.parametrize("route", LEGACY_ROUTES)
def test_absolute_legacy_path_matches_missing_absolute_path(
    test_db, legacy_uploads, tmp_path, route
):
    uploads = legacy_uploads
    _admin, _owner, other, client, _session, _file = _setup(test_db, uploads)
    own_root = uploads / f"user_{other.id}"
    own_root.mkdir()
    (own_root / "outside.txt").write_text("caller bytes")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside uploads")
    headers = create_auth_headers(other)
    paths = (
        str(outside),  # foreign target exists
        str(tmp_path / "missing" / "outside.txt"),  # missing, same basename
    )
    for path in paths:
        response = _legacy_request(client, route, headers, path)
        assert response.status_code == 404
        assert response.json() == {"detail": "File not found"}
    assert outside.exists()
    assert (own_root / "outside.txt").read_text() == "caller bytes"


@pytest.mark.parametrize("route", ["download", "delete"])
@pytest.mark.parametrize("path_kind", ["relative", "absolute"])
def test_non_admin_still_reaches_own_legacy_path(
    test_db, legacy_uploads, route, path_kind
):
    uploads = legacy_uploads
    _admin, owner, _other, client, _session, file = _setup(test_db, uploads)
    if path_kind == "relative":
        path = f"web_task_{file.task_id}/output/note.txt"
    else:
        path = str(file.storage_path)
    response = _legacy_request(client, route, create_auth_headers(owner), path)
    assert response.status_code == 200, response.text
    if route == "download":
        assert response.content == b"owner bytes"
    else:
        assert not Path(str(file.storage_path)).exists()


@pytest.mark.parametrize("route", ["download", "delete"])
def test_non_admin_reaches_unregistered_own_legacy_file(test_db, legacy_uploads, route):
    uploads = legacy_uploads
    _admin, owner, _other, client, _session, file = _setup(test_db, uploads)
    relative = f"web_task_{file.task_id}/output/unregistered.txt"
    own = uploads / f"user_{owner.id}" / relative
    own.parent.mkdir(parents=True, exist_ok=True)
    own.write_text("unregistered bytes")
    response = _legacy_request(client, route, create_auth_headers(owner), relative)
    assert response.status_code == 200, response.text
    if route == "download":
        assert response.content == b"unregistered bytes"
    else:
        assert not own.exists()


def test_admin_still_reads_another_users_legacy_path(test_db, legacy_uploads):
    uploads = legacy_uploads
    admin, _owner, _other, client, _session, file = _setup(test_db, uploads)
    path = quote(f"web_task_{file.task_id}/output/note.txt", safe="")
    response = client.get(
        f"/api/files/download/{path}", headers=create_auth_headers(admin)
    )
    assert response.status_code == 200, response.text
    assert response.content == b"owner bytes"


def test_unscoped_stream_ticket_mint_does_not_reveal_existence(
    test_db, temp_uploads_dir
):
    _admin, _owner, other, client, _session, file = _setup(test_db, temp_uploads_dir)
    headers = create_auth_headers(other)
    foreign = client.get(f"/api/files/stream-tickets/{file.file_id}", headers=headers)
    missing = client.get(f"/api/files/stream-tickets/{MISSING_UUID}", headers=headers)
    assert foreign.status_code == missing.status_code == 200
    assert set(foreign.json()) == set(missing.json()) == {"path"}
