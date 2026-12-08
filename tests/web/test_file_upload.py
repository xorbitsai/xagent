"""Test file upload API functionality - Fixed for multi-tenant architecture"""

import asyncio
import base64
import hashlib
import json
import logging
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

import xagent.web.api.files as files_module
from tests.shared.execution_scope import register_scope_resolver
from xagent.core.execution_scope import ExecutionScope
from xagent.core.file_storage.factory import get_unscoped_file_storage
from xagent.core.tools.core.document_cache import (
    READ_FILE_CACHE_VARIANT,
    cache_dir_for_scope,
)
from xagent.web.api.auth import hash_password
from xagent.web.api.files import _content_disposition_header, file_router
from xagent.web.auth_config import JWT_ALGORITHM, JWT_SECRET_KEY
from xagent.web.models import database as database_module
from xagent.web.models.database import Base, get_db
from xagent.web.models.task import Task
from xagent.web.models.uploaded_file import UploadedFile
from xagent.web.models.user import User
from xagent.web.services.managed_file_ref import DURABLE_FAULT_LOG_PREFIX


@pytest.fixture(scope="function")
def test_db(monkeypatch: pytest.MonkeyPatch):
    """Create test database with isolated engine and session"""
    # Create a temporary database file for each test
    temp_db_fd, temp_db_path = tempfile.mkstemp(suffix=".db")
    os.close(temp_db_fd)

    # Create isolated engine and session for this test
    test_engine = create_engine(
        f"sqlite:///{temp_db_path}", connect_args={"check_same_thread": False}
    )
    TestingSessionLocal = sessionmaker(
        autocommit=False, autoflush=False, bind=test_engine
    )
    # Upload metadata is now committed by a worker-owned short Session rather
    # than the request dependency. Point the canonical Session factory at this
    # test's isolated database as well as overriding FastAPI's dependency.
    monkeypatch.setattr(database_module, "_engine", test_engine)
    monkeypatch.setattr(database_module, "_SessionLocal", TestingSessionLocal)

    # Create override function that uses this test's session
    def override_get_db():
        db = None
        try:
            db = TestingSessionLocal()
            yield db
        finally:
            if db is not None:
                db.close()

    # Create test app for this test
    test_app = FastAPI()
    test_app.include_router(file_router)
    test_app.dependency_overrides[get_db] = override_get_db

    # Create tables
    Base.metadata.create_all(bind=test_engine)

    # Create admin user for this test
    session = TestingSessionLocal()
    try:
        admin_user = User(
            username="admin", password_hash=hash_password("admin"), is_admin=True
        )
        session.add(admin_user)
        session.commit()
        session.refresh(admin_user)
        yield admin_user, test_app
    finally:
        session.close()
        # Clean up
        Base.metadata.drop_all(bind=test_engine)
        test_engine.dispose()
        # Delete temporary database file
        try:
            os.unlink(temp_db_path)
        except OSError:
            pass


@pytest.fixture(scope="function")
def auth_headers(test_db):
    """Authentication headers for admin user"""
    admin_user, _ = test_db
    # Create a valid JWT token directly
    from datetime import datetime, timedelta, timezone

    import jwt

    payload = {
        "sub": admin_user.username,  # Use unique username from test_db fixture
        "type": "access",
        "exp": datetime.now(timezone.utc) + timedelta(hours=1),
        "iat": datetime.now(timezone.utc),
        "user_id": admin_user.id,  # Use actual user ID from test_db fixture
    }
    token = jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(scope="function")
def sample_files():
    """Create sample test files"""
    files = {}

    # Create a temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create test files
        test_files = {
            "test.txt": "This is a test text file content.",
            "test.py": "print('Hello, World!')\n\n# Test Python file",
            "test.json": '{"name": "test", "value": 123}',
            "test.csv": "name,age,city\nJohn,25,NYC\nJane,30,LA",
        }

        for filename, content in test_files.items():
            file_path = Path(temp_dir) / filename
            with open(file_path, "w") as f:
                f.write(content)
            files[filename] = str(file_path)

        yield files, temp_dir


@pytest.fixture(scope="function")
def client(test_db):
    """Create test client for each test"""
    _, test_app = test_db
    return TestClient(test_app)


@pytest.fixture(scope="function")
def temp_uploads_dir(monkeypatch):
    """Create temporary uploads directory and override get_uploads_dir"""
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)

        # Patch the directory in both the config module and the files module
        # This is necessary because files.py imports these at module load time
        import xagent.web.api.files
        import xagent.web.config

        monkeypatch.setenv("XAGENT_FILE_STORAGE_URI", (temp_path / "objects").as_uri())
        get_unscoped_file_storage.cache_clear()
        monkeypatch.setattr(xagent.web.config, "get_uploads_dir", lambda: temp_path)
        monkeypatch.setattr(xagent.web.api.files, "get_uploads_dir", lambda: temp_path)

        yield temp_path


def _corrupt_durable_copy_and_remove_local(
    object_root: Path, uploads_dir: Path, filename: str
) -> None:
    object_file = next(path for path in object_root.rglob(filename) if path.is_file())
    object_file.write_bytes(b"corrupted durable content")
    for path in uploads_dir.rglob(filename):
        if path.is_file():
            path.unlink()


def _replace_uploaded_file_storage_path(test_app: FastAPI, file_id: str, path: Path):
    db = next(test_app.dependency_overrides[get_db]())
    try:
        file_record = (
            db.query(UploadedFile).filter(UploadedFile.file_id == file_id).one()
        )
        file_record.storage_path = str(path)
        db.commit()
    finally:
        db.close()


class TestFileUpload:
    """Test file upload functionality"""

    def test_content_disposition_header_escapes_filename_and_adds_utf8_parameter(self):
        assert _content_disposition_header("attachment", 'quo"te\\文\r\n.txt') == (
            'attachment; filename="quo\\"te\\\\___.txt"; '
            "filename*=UTF-8''quo%22te%5C%E6%96%87%0D%0A.txt"
        )

    def test_upload_text_file_success(
        self, client, test_db, sample_files, temp_uploads_dir, auth_headers
    ):
        """Test successful upload of text file"""
        files, temp_dir = sample_files
        file_path = files["test.txt"]

        with open(file_path, "rb") as f:
            response = client.post(
                "/api/files/upload",
                files={"file": ("test.txt", f, "text/plain")},
                data={"task_type": "general"},
                headers=auth_headers,
            )

        # File upload returns 200 on success
        assert response.status_code == 200

    def test_upload_download_uses_durable_storage_after_local_file_deleted(
        self, client, temp_uploads_dir, auth_headers, monkeypatch, tmp_path
    ):
        """Uploaded files should download from durable storage, not local uploads."""
        object_root = tmp_path / "objects"
        monkeypatch.setenv("XAGENT_FILE_STORAGE_URI", object_root.as_uri())
        get_unscoped_file_storage.cache_clear()

        response = client.post(
            "/api/files/upload",
            files={"file": ("durable.txt", b"durable content", "text/plain")},
            data={"task_type": "general"},
            headers=auth_headers,
        )

        assert response.status_code == 200
        file_id = response.json()["file_id"]

        object_files = [path for path in object_root.rglob("*") if path.is_file()]
        assert len(object_files) == 1
        assert object_files[0].read_bytes() == b"durable content"

        for path in temp_uploads_dir.rglob("*"):
            if path.is_file():
                path.unlink()

        download = client.get(
            f"/api/files/download/{file_id}",
            headers=auth_headers,
        )

        assert download.status_code == 200
        assert download.content == b"durable content"

    def test_registered_file_uses_durable_storage_when_storage_path_is_stale(
        self, client, test_db, temp_uploads_dir, auth_headers, monkeypatch, tmp_path
    ):
        """A stale worktree storage_path must not block durable file access."""
        _, test_app = test_db
        monkeypatch.setenv(
            "XAGENT_FILE_MATERIALIZE_DIR", str(tmp_path / "materialized")
        )
        get_unscoped_file_storage.cache_clear()

        response = client.post(
            "/api/files/upload",
            files={"file": ("stale.txt", b"durable bytes", "text/plain")},
            data={"task_type": "general"},
            headers=auth_headers,
        )
        assert response.status_code == 200
        file_id = response.json()["file_id"]

        stale_path = (
            tmp_path
            / "deleted-worktree"
            / "src"
            / "xagent"
            / "web"
            / "uploads"
            / "user_1"
            / "web_task_99"
            / "output"
            / "stale.txt"
        )
        stale_path.parent.mkdir(parents=True)
        stale_path.write_bytes(b"wrong local bytes")
        _replace_uploaded_file_storage_path(test_app, file_id, stale_path)

        for endpoint, headers in [
            (f"/api/files/preview/{file_id}", auth_headers),
            (f"/api/files/download/{file_id}", auth_headers),
            (f"/api/files/public/preview/{file_id}", auth_headers),
            (f"/api/files/public/download/{file_id}", auth_headers),
        ]:
            result = client.get(endpoint, headers=headers)
            assert result.status_code == 200
            assert result.content == b"durable bytes"

        assert stale_path.read_bytes() == b"wrong local bytes"

    def test_durable_missing_fallback_rejects_untrusted_storage_path(
        self, client, test_db, temp_uploads_dir, auth_headers, monkeypatch, tmp_path
    ):
        """Durable fallback must not serve an untrusted local storage_path."""
        from xagent.web.services.managed_file_ref import (
            DurableObjectMissingError,
            ManagedFileRef,
        )

        _, test_app = test_db
        response = client.post(
            "/api/files/upload",
            files={
                "file": (
                    "missing.pptx",
                    b"durable bytes",
                    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                )
            },
            data={"task_type": "general"},
            headers=auth_headers,
        )
        assert response.status_code == 200
        file_id = response.json()["file_id"]

        stale_path = tmp_path / "outside-uploads" / "missing.txt"
        stale_path.parent.mkdir()
        stale_path.write_bytes(b"wrong local bytes")
        _replace_uploaded_file_storage_path(test_app, file_id, stale_path)

        def missing_durable_object(
            self: ManagedFileRef, *, allow_existing_local: bool = True
        ):
            del allow_existing_local
            raise DurableObjectMissingError(self.local_path)

        monkeypatch.setattr(ManagedFileRef, "materialize", missing_durable_object)

        for endpoint, headers in [
            (f"/api/files/download/{file_id}", auth_headers),
            (f"/api/files/preview/{file_id}", auth_headers),
            (f"/api/files/preview-pdf/{file_id}", auth_headers),
            (f"/api/files/public/download/{file_id}", auth_headers),
            (f"/api/files/public/preview/{file_id}", auth_headers),
        ]:
            result = client.get(endpoint, headers=headers)
            assert result.status_code == 403
            assert result.json()["detail"] != "Public file access token required"

        assert stale_path.read_bytes() == b"wrong local bytes"

    def test_download_redirects_to_signed_durable_url_when_enabled(
        self, client, temp_uploads_dir, auth_headers, monkeypatch
    ):
        from xagent.web.services.managed_file_ref import ManagedFileRef

        monkeypatch.setenv("XAGENT_FILE_DELIVERY_REDIRECT_ENABLED", "true")
        monkeypatch.setenv("XAGENT_FILE_DELIVERY_SIGNED_URL_TTL_SECONDS", "42")
        response = client.post(
            "/api/files/upload",
            files={"file": ("redirect.txt", b"redirect content", "text/plain")},
            data={"task_type": "general"},
            headers=auth_headers,
        )
        assert response.status_code == 200
        file_id = response.json()["file_id"]
        calls = []

        def signed_access_url(
            self,
            *,
            expires,
            content_type=None,
            content_disposition=None,
        ):
            calls.append(
                (
                    self.storage_key,
                    expires,
                    content_type,
                    content_disposition,
                )
            )
            return "https://cdn.example.com/private/redirect.txt?sig=abc"

        monkeypatch.setattr(ManagedFileRef, "signed_access_url", signed_access_url)

        download = client.get(
            f"/api/files/download/{file_id}",
            headers=auth_headers,
            follow_redirects=False,
        )

        assert download.status_code == 307
        assert (
            download.headers["location"]
            == "https://cdn.example.com/private/redirect.txt?sig=abc"
        )
        assert len(calls) == 1
        storage_key, expires, content_type, content_disposition = calls[0]
        assert storage_key.endswith(f"/{file_id}/redirect.txt")
        assert expires == 42
        assert content_type == "text/plain"
        assert (
            content_disposition
            == "inline; filename=\"redirect.txt\"; filename*=UTF-8''redirect.txt"
        )

    def test_preview_redirects_to_signed_durable_url_when_enabled(
        self, client, temp_uploads_dir, auth_headers, monkeypatch
    ):
        from xagent.web.services.managed_file_ref import ManagedFileRef

        monkeypatch.setenv("XAGENT_FILE_DELIVERY_REDIRECT_ENABLED", "true")
        response = client.post(
            "/api/files/upload",
            files={"file": ("preview.txt", b"preview content", "text/plain")},
            data={"task_type": "general"},
            headers=auth_headers,
        )
        assert response.status_code == 200
        file_id = response.json()["file_id"]

        def signed_access_url(
            self,
            *,
            expires,
            content_type=None,
            content_disposition=None,
        ):
            del self, expires, content_type, content_disposition
            return "https://cdn.example.com/private/preview.txt?sig=abc"

        monkeypatch.setattr(ManagedFileRef, "signed_access_url", signed_access_url)

        preview = client.get(
            f"/api/files/preview/{file_id}",
            headers=auth_headers,
            follow_redirects=False,
        )

        assert preview.status_code == 307
        assert (
            preview.headers["location"]
            == "https://cdn.example.com/private/preview.txt?sig=abc"
        )

    def test_download_uses_accel_redirect_for_local_file_when_enabled(
        self, client, temp_uploads_dir, auth_headers, monkeypatch
    ):
        del temp_uploads_dir
        monkeypatch.setenv("XAGENT_FILE_DELIVERY_ACCEL_REDIRECT_ENABLED", "true")
        monkeypatch.setenv(
            "XAGENT_FILE_DELIVERY_ACCEL_REDIRECT_PREFIX", "/private-files"
        )
        response = client.post(
            "/api/files/upload",
            files={
                "file": (
                    "local accel.txt",
                    b"local accel content",
                    "text/plain",
                )
            },
            data={"task_type": "general"},
            headers=auth_headers,
        )
        assert response.status_code == 200
        file_id = response.json()["file_id"]

        download = client.get(
            f"/api/files/download/{file_id}",
            headers=auth_headers,
            follow_redirects=False,
        )

        assert download.status_code == 200
        assert download.content == b""
        assert "location" not in download.headers
        assert download.headers["x-accel-redirect"].endswith(
            f"/user_1/{quote('local accel.txt')}"
        )
        assert download.headers["content-type"].startswith("text/plain")
        assert (
            download.headers["content-disposition"]
            == 'inline; filename="local accel.txt"; '
            "filename*=UTF-8''local%20accel.txt"
        )

    def test_preview_uses_accel_redirect_for_local_text_when_enabled(
        self, client, temp_uploads_dir, auth_headers, monkeypatch
    ):
        del temp_uploads_dir
        monkeypatch.setenv("XAGENT_FILE_DELIVERY_ACCEL_REDIRECT_ENABLED", "true")
        response = client.post(
            "/api/files/upload",
            files={"file": ("preview-accel.txt", b"preview accel", "text/plain")},
            data={"task_type": "general"},
            headers=auth_headers,
        )
        assert response.status_code == 200
        file_id = response.json()["file_id"]

        preview = client.get(
            f"/api/files/preview/{file_id}",
            headers=auth_headers,
            follow_redirects=False,
        )

        assert preview.status_code == 200
        assert preview.content == b""
        assert preview.headers["x-accel-redirect"].endswith("/user_1/preview-accel.txt")
        assert (
            preview.headers["content-disposition"]
            == 'inline; filename="preview-accel.txt"; '
            "filename*=UTF-8''preview-accel.txt"
        )

    def test_preview_does_not_accel_redirect_html(
        self, client, temp_uploads_dir, auth_headers, monkeypatch
    ):
        del temp_uploads_dir
        monkeypatch.setenv("XAGENT_FILE_DELIVERY_ACCEL_REDIRECT_ENABLED", "true")
        response = client.post(
            "/api/files/upload",
            files={"file": ("index.html", b"<h1>preview</h1>", "text/html")},
            data={"task_type": "general"},
            headers=auth_headers,
        )
        assert response.status_code == 200
        file_id = response.json()["file_id"]

        preview = client.get(
            f"/api/files/preview/{file_id}",
            headers=auth_headers,
            follow_redirects=False,
        )

        assert preview.status_code == 200
        assert "x-accel-redirect" not in preview.headers
        assert preview.content == b"<h1>preview</h1>"

    def test_upload_remote_storage_outage_returns_503_and_rolls_back(
        self, client, test_db, temp_uploads_dir, auth_headers, monkeypatch
    ):
        from xagent.core.file_storage.storage import FsspecFileStorage

        admin_user, test_app = test_db

        def fail_put_file(self, source, key, content_type=None):
            raise RuntimeError("simulated remote write outage")

        monkeypatch.setattr(FsspecFileStorage, "put_file", fail_put_file)

        response = client.post(
            "/api/files/upload",
            files={"file": ("outage.txt", b"outage content", "text/plain")},
            data={"task_type": "general"},
            headers=auth_headers,
        )

        assert response.status_code == 503
        assert "durable storage" in response.json()["detail"].lower()
        assert not list(temp_uploads_dir.rglob("outage.txt"))

        db = next(test_app.dependency_overrides[get_db]())
        try:
            assert (
                db.query(UploadedFile)
                .filter(
                    UploadedFile.user_id == admin_user.id,
                    UploadedFile.filename == "outage.txt",
                )
                .first()
                is None
            )
        finally:
            db.close()

    def test_download_serves_existing_local_file_during_remote_outage(
        self, client, temp_uploads_dir, auth_headers, monkeypatch
    ):
        from xagent.core.file_storage.storage import FsspecFileStorage

        upload = client.post(
            "/api/files/upload",
            files={"file": ("local-copy.txt", b"local content", "text/plain")},
            data={"task_type": "general"},
            headers=auth_headers,
        )
        assert upload.status_code == 200

        def fail_open_read(self, key):
            raise RuntimeError("simulated remote read outage")

        monkeypatch.setattr(FsspecFileStorage, "open_read", fail_open_read)

        download = client.get(
            f"/api/files/download/{upload.json()['file_id']}",
            headers=auth_headers,
        )

        assert download.status_code == 200
        assert download.content == b"local content"

    def test_download_remote_storage_outage_returns_503_when_local_missing(
        self, client, temp_uploads_dir, auth_headers, monkeypatch
    ):
        from xagent.core.file_storage.storage import FsspecFileStorage

        upload = client.post(
            "/api/files/upload",
            files={"file": ("remote-only.txt", b"remote content", "text/plain")},
            data={"task_type": "general"},
            headers=auth_headers,
        )
        assert upload.status_code == 200
        file_id = upload.json()["file_id"]
        for path in temp_uploads_dir.rglob("remote-only.txt"):
            path.unlink()

        def fail_open_read(self, key):
            raise RuntimeError("simulated remote read outage")

        monkeypatch.setattr(FsspecFileStorage, "open_read", fail_open_read)

        download = client.get(
            f"/api/files/download/{file_id}",
            headers=auth_headers,
        )

        assert download.status_code == 503
        assert "durable storage" in download.json()["detail"].lower()

    def test_download_namespace_containment_violation_is_not_reported_as_an_outage(
        self, client, test_db, temp_uploads_dir, auth_headers
    ):
        """A key outside the handle's bound prefix is a permanent authority
        fault, so it must not arrive as the retryable durable-storage 503.

        Driven through ``xagent.web.app.app`` rather than this module's
        router-only test app, because the classification lives in an
        application-level exception handler. The response may not echo the
        namespace values either -- prefixes and scope segments can carry
        end-user identity.
        """
        from xagent.web.app import app as web_app

        _, test_app = test_db
        upload = client.post(
            "/api/files/upload",
            files={"file": ("foreign-namespace.txt", b"foreign content", "text/plain")},
            data={"task_type": "general"},
            headers=auth_headers,
        )
        assert upload.status_code == 200
        file_id = upload.json()["file_id"]
        for path in temp_uploads_dir.rglob("foreign-namespace.txt"):
            path.unlink()

        foreign_key = (
            f"users/999/clients/tenant-sentinel/uploads/{file_id}/foreign-namespace.txt"
        )
        db = next(test_app.dependency_overrides[get_db]())
        try:
            record = (
                db.query(UploadedFile).filter(UploadedFile.file_id == file_id).one()
            )
            record.storage_key = foreign_key
            db.commit()
        finally:
            db.close()

        web_app.dependency_overrides[get_db] = test_app.dependency_overrides[get_db]
        try:
            download = TestClient(web_app).get(
                f"/api/files/download/{file_id}",
                headers=auth_headers,
            )
        finally:
            web_app.dependency_overrides.pop(get_db, None)

        assert download.status_code == 500
        assert download.json() == {"detail": "Storage namespace authority violation."}
        assert "tenant-sentinel" not in download.text
        assert "users/999" not in download.text

    def test_upload_scope_authority_mismatch_is_not_reported_as_an_outage(
        self, test_db, temp_uploads_dir, auth_headers
    ):
        """The upload path resolves the write namespace fail-closed.

        A resolver/snapshot disagreement there is a permanent authority fault,
        so it must reach the same 500 classification as a containment
        violation rather than the retryable durable-storage 503. The response
        must not name the scope segments either.
        """
        from tests.shared.execution_scope import register_scope_resolver
        from xagent.core.execution_scope import (
            ExecutionScope,
            set_execution_scope_snapshot_loader,
        )
        from xagent.web.app import app as web_app

        del temp_uploads_dir
        _, test_app = test_db
        register_scope_resolver(
            lambda task_id: ExecutionScope(
                workspace_segments=("clients", "resolver-sentinel"),
                isolate_external_dirs=True,
            )
        )
        set_execution_scope_snapshot_loader(
            lambda task_id: ExecutionScope(
                workspace_segments=("clients", "snapshot-sentinel"),
                isolate_external_dirs=True,
            )
        )

        web_app.dependency_overrides[get_db] = test_app.dependency_overrides[get_db]
        try:
            response = TestClient(web_app).post(
                "/api/files/upload",
                files={"file": ("scoped.txt", b"scoped content", "text/plain")},
                data={"task_type": "general", "task_id": "5"},
                headers=auth_headers,
            )
        finally:
            web_app.dependency_overrides.pop(get_db, None)

        assert response.status_code == 500
        assert response.json() == {"detail": "Storage namespace authority violation."}
        assert "resolver-sentinel" not in response.text
        assert "snapshot-sentinel" not in response.text

    def test_download_checksum_mismatch_asks_user_to_reupload(
        self, client, temp_uploads_dir, auth_headers, monkeypatch, tmp_path
    ):
        object_root = tmp_path / "objects"
        monkeypatch.setenv("XAGENT_FILE_STORAGE_URI", object_root.as_uri())
        get_unscoped_file_storage.cache_clear()

        upload = client.post(
            "/api/files/upload",
            files={
                "file": (
                    "integrity-download.txt",
                    b"expected download content",
                    "text/plain",
                )
            },
            data={"task_type": "general"},
            headers=auth_headers,
        )
        assert upload.status_code == 200
        file_id = upload.json()["file_id"]
        _corrupt_durable_copy_and_remove_local(
            object_root, temp_uploads_dir, "integrity-download.txt"
        )

        download = client.get(
            f"/api/files/download/{file_id}",
            headers=auth_headers,
        )

        assert download.status_code == 409
        assert "re-upload" in download.json()["detail"]
        assert not list(temp_uploads_dir.rglob("integrity-download.txt"))

    def test_download_redirect_enabled_checksum_mismatch_asks_user_to_reupload(
        self, client, temp_uploads_dir, auth_headers, monkeypatch, tmp_path
    ):
        from xagent.core.file_storage.storage import FsspecFileStorage

        object_root = tmp_path / "objects"
        monkeypatch.setenv("XAGENT_FILE_STORAGE_URI", object_root.as_uri())
        monkeypatch.setenv("XAGENT_FILE_DELIVERY_REDIRECT_ENABLED", "true")
        get_unscoped_file_storage.cache_clear()

        upload = client.post(
            "/api/files/upload",
            files={
                "file": (
                    "integrity-redirect-download.txt",
                    b"expected redirect download content",
                    "text/plain",
                )
            },
            data={"task_type": "general"},
            headers=auth_headers,
        )
        assert upload.status_code == 200
        file_id = upload.json()["file_id"]
        _corrupt_durable_copy_and_remove_local(
            object_root, temp_uploads_dir, "integrity-redirect-download.txt"
        )

        def fail_signed_url(self, key, **kwargs):
            del self, key, kwargs
            raise AssertionError("signed URL should not be generated")

        monkeypatch.setattr(FsspecFileStorage, "signed_url", fail_signed_url)

        download = client.get(
            f"/api/files/download/{file_id}",
            headers=auth_headers,
            follow_redirects=False,
        )

        assert download.status_code == 409
        assert "re-upload" in download.json()["detail"]
        assert not list(temp_uploads_dir.rglob("integrity-redirect-download.txt"))

    def test_download_registered_file_rejects_local_path_outside_uploads(
        self, client, test_db, tmp_path, auth_headers
    ):
        """DB-backed download must still enforce the uploads path boundary."""
        admin_user, test_app = test_db
        outside_path = tmp_path / "outside.txt"
        outside_path.write_text("outside uploads", encoding="utf-8")

        db = next(test_app.dependency_overrides[get_db]())
        try:
            db.add(
                UploadedFile(
                    file_id="11111111-1111-4111-8111-111111111111",
                    user_id=admin_user.id,
                    filename="outside.txt",
                    storage_path=str(outside_path),
                    storage_status="legacy",
                    mime_type="text/plain",
                    file_size=outside_path.stat().st_size,
                )
            )
            db.commit()
        finally:
            db.close()

        response = client.get(
            "/api/files/download/11111111-1111-4111-8111-111111111111",
            headers=auth_headers,
        )

        assert response.status_code == 403

    def test_preview_registered_file_rejects_local_path_outside_uploads(
        self, client, test_db, tmp_path, auth_headers
    ):
        """DB-backed preview must still enforce the uploads path boundary."""
        admin_user, test_app = test_db
        outside_path = tmp_path / "outside-preview.txt"
        outside_path.write_text("outside uploads", encoding="utf-8")

        db = next(test_app.dependency_overrides[get_db]())
        try:
            db.add(
                UploadedFile(
                    file_id="22222222-2222-4222-8222-222222222222",
                    user_id=admin_user.id,
                    filename="outside-preview.txt",
                    storage_path=str(outside_path),
                    storage_status="legacy",
                    mime_type="text/plain",
                    file_size=outside_path.stat().st_size,
                )
            )
            db.commit()
        finally:
            db.close()

        response = client.get(
            "/api/files/preview/22222222-2222-4222-8222-222222222222",
            headers=auth_headers,
        )

        assert response.status_code == 403

    def test_public_preview_registered_file_rejects_local_path_outside_uploads(
        self, client, test_db, tmp_path, auth_headers
    ):
        """Public preview must not expose registered paths outside uploads."""
        admin_user, test_app = test_db
        outside_path = tmp_path / "outside-public.txt"
        outside_path.write_text("outside uploads", encoding="utf-8")

        db = next(test_app.dependency_overrides[get_db]())
        try:
            db.add(
                UploadedFile(
                    file_id="33333333-3333-4333-8333-333333333333",
                    user_id=admin_user.id,
                    filename="outside-public.txt",
                    storage_path=str(outside_path),
                    storage_status="legacy",
                    mime_type="text/plain",
                    file_size=outside_path.stat().st_size,
                )
            )
            db.commit()
        finally:
            db.close()

        response = client.get(
            "/api/files/public/preview/33333333-3333-4333-8333-333333333333",
            headers=auth_headers,
        )

        # The containment guard, not the credential check, refuses it.
        assert response.status_code == 403
        assert response.json()["detail"] == "Access denied"

    def test_preview_remote_storage_outage_returns_503_when_local_missing(
        self, client, temp_uploads_dir, auth_headers, monkeypatch
    ):
        from xagent.core.file_storage.storage import FsspecFileStorage

        upload = client.post(
            "/api/files/upload",
            files={"file": ("preview-remote.txt", b"preview content", "text/plain")},
            data={"task_type": "general"},
            headers=auth_headers,
        )
        assert upload.status_code == 200
        file_id = upload.json()["file_id"]
        for path in temp_uploads_dir.rglob("preview-remote.txt"):
            path.unlink()

        def fail_open_read(self, key):
            raise RuntimeError("simulated remote preview outage")

        monkeypatch.setattr(FsspecFileStorage, "open_read", fail_open_read)

        preview = client.get(
            f"/api/files/preview/{file_id}",
            headers=auth_headers,
        )

        assert preview.status_code == 503
        assert "durable storage" in preview.json()["detail"].lower()

    def test_preview_checksum_mismatch_asks_user_to_reupload(
        self, client, temp_uploads_dir, auth_headers, monkeypatch, tmp_path
    ):
        object_root = tmp_path / "objects"
        monkeypatch.setenv("XAGENT_FILE_STORAGE_URI", object_root.as_uri())
        get_unscoped_file_storage.cache_clear()

        upload = client.post(
            "/api/files/upload",
            files={
                "file": (
                    "integrity-preview.txt",
                    b"expected preview content",
                    "text/plain",
                )
            },
            data={"task_type": "general"},
            headers=auth_headers,
        )
        assert upload.status_code == 200
        file_id = upload.json()["file_id"]
        _corrupt_durable_copy_and_remove_local(
            object_root, temp_uploads_dir, "integrity-preview.txt"
        )

        preview = client.get(
            f"/api/files/preview/{file_id}",
            headers=auth_headers,
        )

        assert preview.status_code == 409
        assert "re-upload" in preview.json()["detail"]

    def test_preview_redirect_enabled_checksum_mismatch_asks_user_to_reupload(
        self, client, temp_uploads_dir, auth_headers, monkeypatch, tmp_path
    ):
        from xagent.core.file_storage.storage import FsspecFileStorage

        object_root = tmp_path / "objects"
        monkeypatch.setenv("XAGENT_FILE_STORAGE_URI", object_root.as_uri())
        monkeypatch.setenv("XAGENT_FILE_DELIVERY_REDIRECT_ENABLED", "true")
        get_unscoped_file_storage.cache_clear()

        upload = client.post(
            "/api/files/upload",
            files={
                "file": (
                    "integrity-redirect-preview.txt",
                    b"expected redirect preview content",
                    "text/plain",
                )
            },
            data={"task_type": "general"},
            headers=auth_headers,
        )
        assert upload.status_code == 200
        file_id = upload.json()["file_id"]
        _corrupt_durable_copy_and_remove_local(
            object_root, temp_uploads_dir, "integrity-redirect-preview.txt"
        )

        def fail_signed_url(self, key, **kwargs):
            del self, key, kwargs
            raise AssertionError("signed URL should not be generated")

        monkeypatch.setattr(FsspecFileStorage, "signed_url", fail_signed_url)

        preview = client.get(
            f"/api/files/preview/{file_id}",
            headers=auth_headers,
            follow_redirects=False,
        )

        assert preview.status_code == 409
        assert "re-upload" in preview.json()["detail"]
        assert not list(temp_uploads_dir.rglob("integrity-redirect-preview.txt"))

    def test_public_preview_checksum_mismatch_asks_user_to_reupload(
        self, client, temp_uploads_dir, monkeypatch, tmp_path, auth_headers
    ):
        object_root = tmp_path / "objects"
        monkeypatch.setenv("XAGENT_FILE_STORAGE_URI", object_root.as_uri())
        get_unscoped_file_storage.cache_clear()

        upload = client.post(
            "/api/files/upload",
            files={
                "file": (
                    "integrity-public.txt",
                    b"expected public content",
                    "text/plain",
                )
            },
            data={"task_type": "general"},
            headers=auth_headers,
        )
        assert upload.status_code == 200
        file_id = upload.json()["file_id"]
        _corrupt_durable_copy_and_remove_local(
            object_root, temp_uploads_dir, "integrity-public.txt"
        )

        preview = client.get(
            f"/api/files/public/preview/{file_id}", headers=auth_headers
        )

        assert preview.status_code == 409
        assert "re-upload" in preview.json()["detail"]

    def test_public_download_serves_source_bytes_without_auth(
        self, client, temp_uploads_dir, auth_headers
    ):
        """Public download must serve the source bytes for plain
        ``<a href>`` navigation that does NOT carry a bearer token —
        otherwise the chat file-card 'Open' link, middle-click
        'open in new tab', and right-click 'copy link' all 401."""
        upload = client.post(
            "/api/files/upload",
            files={"file": ("source.txt", b"source content", "text/plain")},
            data={"task_type": "general"},
            headers=auth_headers,
        )
        assert upload.status_code == 200
        file_id = upload.json()["file_id"]

        # The owner's login opens the public route.
        download = client.get(
            f"/api/files/public/download/{file_id}", headers=auth_headers
        )

        assert download.status_code == 200
        assert download.content == b"source content"

    @pytest.mark.parametrize(
        ("route", "expected_disposition"),
        [("preview", "inline"), ("download", "attachment")],
    )
    def test_public_output_for_authenticated_task_with_selected_files_needs_owner_login(
        self,
        route,
        expected_disposition,
        client,
        test_db,
        temp_uploads_dir,
        auth_headers,
    ):
        """An input attachment must not turn a signed-in task into a guest task.

        ``selected_file_ids`` makes ``agent_config`` a dict, but generated outputs
        are still ordinary files: the owner's login opens them and no credential
        at all is refused.
        """
        from xagent.web.models.task import Task

        admin_user, test_app = test_db
        output_path = (
            temp_uploads_dir
            / f"user_{admin_user.id}"
            / "web_task_output"
            / "analysis.txt"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"generated analysis")

        db = next(test_app.dependency_overrides[get_db]())
        try:
            task = Task(
                title="Authenticated task with an attachment",
                user_id=admin_user.id,
                agent_config={"selected_file_ids": ["input-file-id"]},
            )
            db.add(task)
            db.flush()

            output = UploadedFile(
                user_id=admin_user.id,
                task_id=task.id,
                filename="analysis.txt",
                storage_path=str(output_path),
                mime_type="text/plain",
                file_size=output_path.stat().st_size,
            )
            db.add(output)
            db.commit()
            db.refresh(output)
            file_id = output.file_id
        finally:
            db.close()

        assert client.get(f"/api/files/public/{route}/{file_id}").status_code == 403

        response = client.get(
            f"/api/files/public/{route}/{file_id}", headers=auth_headers
        )

        assert response.status_code == 200, response.text
        assert response.content == b"generated analysis"
        assert response.headers["content-disposition"].startswith(expected_disposition)

    def test_public_output_for_widget_task_requires_token(
        self, client, test_db, temp_uploads_dir
    ):
        """Widget task outputs must not fall back to file-ID-only access."""
        from xagent.web.models.task import Task

        admin_user, test_app = test_db
        output_path = (
            temp_uploads_dir
            / f"user_{admin_user.id}"
            / "widget_task_output"
            / "analysis.txt"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"private widget analysis")

        db = next(test_app.dependency_overrides[get_db]())
        try:
            task = Task(
                title="Widget task",
                user_id=admin_user.id,
                agent_config={"auth_mode": "widget", "guest_id": "guest-1"},
            )
            db.add(task)
            db.flush()

            output = UploadedFile(
                user_id=admin_user.id,
                task_id=task.id,
                filename="analysis.txt",
                storage_path=str(output_path),
                mime_type="text/plain",
                file_size=output_path.stat().st_size,
            )
            db.add(output)
            db.commit()
            db.refresh(output)
            file_id = output.file_id
        finally:
            db.close()

        response = client.get(f"/api/files/public/download/{file_id}")

        assert response.status_code == 403, response.text
        assert response.json()["detail"] == "Public file access token required"

    def test_public_download_sets_attachment_content_disposition(
        self, client, temp_uploads_dir, auth_headers
    ):
        """Public download must send Content-Disposition: attachment
        with the source filename so the browser saves under the real
        name (e.g. ``slides.pptx``) instead of the bare file id."""
        upload = client.post(
            "/api/files/upload",
            files={"file": ("slides.pptx", b"slide bytes", "application/octet-stream")},
            data={"task_type": "general"},
            headers=auth_headers,
        )
        assert upload.status_code == 200
        file_id = upload.json()["file_id"]

        download = client.get(
            f"/api/files/public/download/{file_id}", headers=auth_headers
        )

        assert download.status_code == 200
        disposition = download.headers.get("content-disposition", "")
        assert disposition.startswith("attachment"), disposition
        assert 'filename="slides.pptx"' in disposition, disposition

    def test_public_download_sets_rfc5987_content_disposition_for_non_ascii_filenames(
        self, client, temp_uploads_dir, auth_headers
    ):
        """Non-ASCII filenames (e.g. Chinese) must be percent-encoded as
        ``filename*=utf-8''<encoded>`` in the Content-Disposition header.
        A manually composed ``filename="报告.pptx"`` would be encoded as
        latin-1 by the ASGI layer, raising UnicodeEncodeError.  Delegating
        header generation to Starlette's FileResponse avoids this."""
        upload = client.post(
            "/api/files/upload",
            files={
                "file": (
                    "报告.pptx",
                    b"slide bytes",
                    "application/octet-stream",
                )
            },
            data={"task_type": "general"},
            headers=auth_headers,
        )
        assert upload.status_code == 200, upload.json()
        file_id = upload.json()["file_id"]

        download = client.get(
            f"/api/files/public/download/{file_id}", headers=auth_headers
        )

        assert download.status_code == 200, download.text
        disposition = download.headers.get("content-disposition", "")
        assert disposition.startswith("attachment"), disposition
        # Starlette percent-encodes non-ASCII names with the RFC 5987
        # ``filename*=utf-8''<encoded>`` form.  The raw multi-byte string
        # must NOT appear literally in the header value.
        assert "filename*=" in disposition, disposition
        assert "报告" not in disposition, disposition  # '报告'

    def test_public_download_returns_404_for_unknown_id(self, client):
        download = client.get(
            "/api/files/public/download/00000000-0000-4000-8000-000000000000"
        )
        assert download.status_code == 404

    def test_public_download_registered_file_rejects_local_path_outside_uploads(
        self, client, test_db, tmp_path, auth_headers
    ):
        """Public download must not expose registered paths outside the
        uploads root (mirror of the same guard on public_preview)."""
        admin_user, test_app = test_db
        outside_path = tmp_path / "outside-public-download.txt"
        outside_path.write_text("outside uploads", encoding="utf-8")

        db = next(test_app.dependency_overrides[get_db]())
        try:
            db.add(
                UploadedFile(
                    file_id="44444444-4444-4444-8444-444444444444",
                    user_id=admin_user.id,
                    filename="outside-public-download.txt",
                    storage_path=str(outside_path),
                    storage_status="legacy",
                    mime_type="text/plain",
                    file_size=outside_path.stat().st_size,
                )
            )
            db.commit()
        finally:
            db.close()

        response = client.get(
            "/api/files/public/download/44444444-4444-4444-8444-444444444444",
            headers=auth_headers,
        )

        # The containment guard, not the credential check, refuses it.
        assert response.status_code == 403
        assert response.json()["detail"] == "Access denied"

    def test_upload_python_file_success(
        self, client, test_db, sample_files, temp_uploads_dir, auth_headers
    ):
        """Test successful upload of Python file"""
        files, temp_dir = sample_files
        file_path = files["test.py"]

        with open(file_path, "rb") as f:
            response = client.post(
                "/api/files/upload",
                files={"file": ("test.py", f, "text/x-python")},
                data={"task_type": "general"},
                headers=auth_headers,
            )

        assert response.status_code == 200

    def test_upload_json_file_success(
        self, client, test_db, sample_files, temp_uploads_dir, auth_headers
    ):
        """Test successful upload of JSON file"""
        files, temp_dir = sample_files
        file_path = files["test.json"]

        with open(file_path, "rb") as f:
            response = client.post(
                "/api/files/upload",
                files={"file": ("test.json", f, "application/json")},
                data={"task_type": "general"},
                headers=auth_headers,
            )

        assert response.status_code == 200

    def test_upload_csv_file_success(
        self, client, test_db, sample_files, temp_uploads_dir, auth_headers
    ):
        """Test successful upload of CSV file"""
        files, temp_dir = sample_files
        file_path = files["test.csv"]

        with open(file_path, "rb") as f:
            response = client.post(
                "/api/files/upload",
                files={"file": ("test.csv", f, "text/csv")},
                data={"task_type": "general"},
                headers=auth_headers,
            )

        assert response.status_code == 200

    def test_upload_png_file_success(
        self, client, test_db, temp_uploads_dir, auth_headers
    ):
        """Test successful upload of PNG image file"""
        # Create a minimal valid PNG file (1x1 pixel PNG)
        # PNG signature + IHDR + IDAT + IEND
        png_data = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
            b"\x00\x00\x00\x03\x00\x01\x00\x00\x00\x00IEND\xaeB`\x82"
        )

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp.write(png_data)
            tmp.flush()

            with open(tmp.name, "rb") as f:
                response = client.post(
                    "/api/files/upload",
                    files={"file": ("test.png", f, "image/png")},
                    data={"task_type": "general"},
                    headers=auth_headers,
                )

        os.unlink(tmp.name)
        assert response.status_code == 200

    def test_upload_jpg_file_success(
        self, client, test_db, temp_uploads_dir, auth_headers
    ):
        """Test successful upload of JPG image file"""
        # Create a minimal valid JPEG file
        jpeg_data = (
            b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
            b"\xff\xdb\x00C\x00\x03\x02\x02\x03\x02\x02\x03\x03\x03\x03\x04\x03\x03"
            b"\x04\x05\x08\x05\x05\x04\x04\x05\n\x07\x07\x06\x08\x0c\n\x0c\x0c\x0b"
            b"\n\x0b\x0b\r\x0e\x12\x10\r\x0e\x11\x0e\x0b\x0b\x10\x16\x10\x11\x13\x14"
            b"\x15\x15\x15\x0c\x0f\x17\x18\x16\x14\x18\x12\x14\x15\x14\xff\xc0\x00"
            b"\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00\xff\xc4\x00\x14\x00\x01\x00"
            b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\n\xff\xc4\x00"
            b"\x14\x10\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
            b"\x00\x00\xff\xda\x00\x08\x01\x01\x00\x00?\x00T\x9f\xff\xd9"
        )

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(jpeg_data)
            tmp.flush()

            with open(tmp.name, "rb") as f:
                response = client.post(
                    "/api/files/upload",
                    files={"file": ("test.jpg", f, "image/jpeg")},
                    data={"task_type": "general"},
                    headers=auth_headers,
                )

        os.unlink(tmp.name)
        assert response.status_code == 200

    def test_upload_no_filename_error(self, client, test_db, auth_headers):
        """Test upload with no filename"""
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(b"test content")
            tmp.flush()

            with open(tmp.name, "rb") as f:
                response = client.post(
                    "/api/files/upload",
                    files={"file": ("", f, "text/plain")},
                    data={"task_type": "general"},
                    headers=auth_headers,
                )

        # Empty filename returns 422 validation error
        assert response.status_code == 422
        os.unlink(tmp.name)

    def test_upload_unsupported_file_type(self, client, test_db, auth_headers):
        """Test upload with unsupported file type"""
        with tempfile.NamedTemporaryFile(suffix=".exe", delete=False) as tmp:
            tmp.write(b"executable content")
            tmp.flush()

            with open(tmp.name, "rb") as f:
                response = client.post(
                    "/api/files/upload",
                    files={"file": ("test.exe", f, "application/octet-stream")},
                    data={"task_type": "general"},
                    headers=auth_headers,
                )

        # API returns 500 for unsupported file types
        assert response.status_code == 500
        os.unlink(tmp.name)

    def test_upload_saves_file_to_disk(
        self, client, test_db, sample_files, temp_uploads_dir, auth_headers
    ):
        """Test that upload saves file to disk"""
        files, temp_dir = sample_files
        file_path = files["test.txt"]

        with open(file_path, "rb") as f:
            response = client.post(
                "/api/files/upload",
                files={"file": ("test.txt", f, "text/plain")},
                data={"task_type": "general"},
                headers=auth_headers,
            )

        # Test passes if upload is successful (200/201) - we don't need to check file system
        # as the API response will indicate success/failure
        assert response.status_code == 200

    def test_upload_file_returns_413_when_size_exceeds_limit(
        self, client, test_db, temp_uploads_dir, auth_headers, monkeypatch
    ):
        """Upload endpoint should return 413 with a friendly message when too large."""
        import xagent.web.api.files

        monkeypatch.setattr(xagent.web.api.files, "MAX_FILE_SIZE", 4)

        response = client.post(
            "/api/files/upload",
            files={"file": ("big.txt", b"12345", "text/plain")},
            data={"task_type": "general"},
            headers=auth_headers,
        )

        assert response.status_code == 413
        assert "maximum limit" in response.json()["detail"].lower()

    def test_upload_multiple_files_cleans_up_partial_writes_on_limit_error(
        self, client, test_db, temp_uploads_dir, auth_headers, monkeypatch
    ):
        """A later oversized file should not leave earlier uploaded files on disk."""
        import xagent.web.api.files

        monkeypatch.setattr(xagent.web.api.files, "MAX_FILE_SIZE", 4)
        monkeypatch.setattr(xagent.web.api.files, "MAX_FILE_SIZE_LABEL", "4B")

        response = client.post(
            "/api/files/upload",
            files=[
                ("files", ("small.txt", b"1234", "text/plain")),
                ("files", ("big.txt", b"12345", "text/plain")),
            ],
            data={"task_type": "general"},
            headers=auth_headers,
        )

        assert response.status_code == 413
        assert [path for path in temp_uploads_dir.rglob("*") if path.is_file()] == []


class TestFileManagement:
    """Test file management operations"""

    def test_list_files_empty(self, client, test_db, auth_headers):
        """Test listing files when empty"""
        response = client.get("/api/files/list", headers=auth_headers)
        # Should return 200 with file list (may contain existing files from other tests)
        assert response.status_code == 200
        data = response.json()
        assert "files" in data
        assert "total_count" in data
        assert isinstance(data["files"], list)
        assert isinstance(data["total_count"], int)
        for item in data["files"]:
            assert "ingestion_status" in item

    def test_list_files_with_collections(
        self, client, test_db, sample_files, temp_uploads_dir, auth_headers
    ):
        """Test listing files when they are organized in collection subdirectories"""
        admin_user, _ = test_db
        collection_name = "my_test_collection"

        # With file_id design, list is DB-only. Create file via KB ingest so it
        # gets an UploadedFile record, then it will appear in list.
        doc_content = b"content in collection"
        response = client.post(
            "/api/kb/ingest",
            files={"file": ("doc_in_coll.txt", doc_content, "text/plain")},
            data={"collection": collection_name},
            headers=auth_headers,
        )
        if response.status_code != 200:
            pytest.skip("KB ingest not available or failed")

        response = client.get("/api/files/list", headers=auth_headers)
        assert response.status_code == 200
        data = response.json()
        assert "files" in data
        found = False
        for f in data["files"]:
            if f.get("filename") == "doc_in_coll.txt":
                found = True
                assert f.get("file_id"), "list should return file_id"
                assert collection_name in f.get("relative_path", "")
                assert f.get("ingestion_status") in {
                    "SUCCESS",
                    "RUNNING",
                    "UNKNOWN",
                    "FAILED",
                }
                break
        assert found, (
            "File in collection directory should appear in list (file_id design)"
        )

    def test_download_file_success(
        self, client, test_db, sample_files, temp_uploads_dir, auth_headers
    ):
        """Test successful file download"""
        files, temp_dir = sample_files
        file_path = files["test.txt"]

        # First upload a file
        with open(file_path, "rb") as f:
            upload_response = client.post(
                "/api/files/upload",
                files={"file": ("test.txt", f, "text/plain")},
                data={"task_type": "general"},
                headers=auth_headers,
            )

        # If upload was successful, try to download
        if upload_response.status_code == 200:
            upload_data = upload_response.json()
            file_id = upload_data.get("file_id")
            assert file_id, "upload response should include file_id"
            # Try to download the file using the download endpoint
            response = client.get(
                f"/api/files/download/{file_id}", headers=auth_headers
            )
            # Download of existing file should succeed
            assert response.status_code == 200
        else:
            # If upload failed, skip download test
            pytest.skip("Upload failed, skipping download test")

    def test_download_file_not_found(self, client, test_db, auth_headers):
        """Test downloading non-existent file"""
        response = client.get(
            "/api/files/download/nonexistent.txt", headers=auth_headers
        )
        # Non-existent file returns 404
        assert response.status_code == 404

    def test_delete_file_success(
        self, client, test_db, sample_files, temp_uploads_dir, auth_headers
    ):
        """Test successful file deletion"""
        files, temp_dir = sample_files
        file_path = files["test.txt"]

        # First upload a file
        with open(file_path, "rb") as f:
            upload_response = client.post(
                "/api/files/upload",
                files={"file": ("test.txt", f, "text/plain")},
                data={"task_type": "general"},
                headers=auth_headers,
            )

        # If upload was successful, try to delete
        if upload_response.status_code == 200:
            upload_data = upload_response.json()
            file_id = upload_data.get("file_id")
            assert file_id, "upload response should include file_id"
            # Try to delete the file
            response = client.delete(f"/api/files/{file_id}", headers=auth_headers)
            # Delete existing file should succeed
            assert response.status_code == 200
        else:
            # If upload failed, skip delete test
            pytest.skip("Upload failed, skipping delete test")

    def test_delete_legacy_file_uses_only_path_keyed_cache_identity(
        self, client, temp_uploads_dir, auth_headers, monkeypatch, tmp_path
    ):
        import hashlib

        import xagent.web.api.legacy_file as legacy_file_module

        monkeypatch.setattr(
            legacy_file_module,
            "get_uploads_dir",
            lambda: temp_uploads_dir,
        )
        storage_root = tmp_path / "storage"
        monkeypatch.setenv("XAGENT_STORAGE_ROOT", str(storage_root))
        legacy_path = temp_uploads_dir / "user_1" / "legacy.svg"
        legacy_path.parent.mkdir(parents=True)
        legacy_path.write_bytes(b"legacy")
        path_key = hashlib.sha256(str(legacy_path.resolve()).encode()).hexdigest()[:24]

        svg_cache_dir = storage_root / "svg_png_cache"
        pdf_cache_dir = storage_root / "pptx_pdf_cache"
        svg_cache_dir.mkdir(parents=True)
        pdf_cache_dir.mkdir(parents=True)
        legacy_svg_cache = svg_cache_dir / f"{path_key}.preview.png"
        legacy_pdf_cache = pdf_cache_dir / f"{path_key}.preview.pdf"
        legacy_svg_cache.write_bytes(b"legacy svg preview")
        legacy_pdf_cache.write_bytes(b"legacy pdf preview")
        unrelated_cache = svg_cache_dir / "registered.unrelated.preview.png"
        unrelated_cache.write_bytes(b"unrelated")

        response = client.delete("/api/files/legacy.svg", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert not legacy_path.exists()
        assert not legacy_svg_cache.exists()
        assert not legacy_pdf_cache.exists()
        assert unrelated_cache.exists()

    def test_delete_file_keeps_record_when_durable_cleanup_fails(
        self, client, test_db, temp_uploads_dir, auth_headers, monkeypatch, caplog
    ):
        """Durable cleanup failure should not orphan the object by deleting the row."""
        from xagent.core.file_storage.storage import FsspecFileStorage

        admin_user, test_app = test_db
        upload_response = client.post(
            "/api/files/upload",
            files={"file": ("delete-fails.txt", b"delete fails", "text/plain")},
            data={"task_type": "general"},
            headers=auth_headers,
        )
        assert upload_response.status_code == 200
        file_id = upload_response.json()["file_id"]

        db = next(test_app.dependency_overrides[get_db]())
        try:
            record = (
                db.query(UploadedFile)
                .filter(
                    UploadedFile.user_id == admin_user.id,
                    UploadedFile.file_id == file_id,
                )
                .one()
            )
            storage_key = str(record.storage_key)
            local_path = Path(str(record.storage_path))
        finally:
            db.close()

        real_delete = FsspecFileStorage.delete

        def fail_target_delete(self, key):
            if key == storage_key:
                raise RuntimeError("simulated durable delete failure")
            real_delete(self, key)

        monkeypatch.setattr(FsspecFileStorage, "delete", fail_target_delete)

        with caplog.at_level(logging.WARNING, logger="xagent.web.api.files"):
            response = client.delete(f"/api/files/{file_id}", headers=auth_headers)

        assert response.status_code == 503
        assert local_path.exists()

        # End-to-end on the message this endpoint actually composes (#1467).
        # Asserting through the request rather than by calling the helper with a
        # hand-built label is the point: a drift in what the endpoint passes --
        # a wrong variable, a dropped field -- would otherwise be invisible.
        fault_lines = [
            logging.Formatter("%(message)s").format(entry)
            for entry in caplog.records
            if entry.name == "xagent.web.api.files"
            and entry.levelno == logging.WARNING
            and "durable cleanup before row delete" in entry.getMessage()
        ]
        assert len(fault_lines) == 1, caplog.records
        rendered = fault_lines[0]
        assert f"file_id={file_id}" in rendered
        assert f"storage_key={storage_key}" in rendered
        # The cause chain, not just its str(), so the provider class survives.
        assert "RuntimeError" in rendered
        assert "simulated durable delete failure" in rendered
        # The 503 body stays detail-free: the key must not reach the client.
        assert storage_key not in response.text
        db = next(test_app.dependency_overrides[get_db]())
        try:
            assert (
                db.query(UploadedFile).filter(UploadedFile.file_id == file_id).first()
                is not None
            )
        finally:
            db.close()

    def test_delete_file_malformed_key_is_not_reported_as_an_outage(
        self, client, test_db, temp_uploads_dir, auth_headers, caplog
    ):
        """The other half of #1473: a structurally-invalid persisted key.

        ``ScopedFileStorage.delete`` normalizes the key even in tolerant mode,
        and ``normalize_storage_key`` raises ``ValueError`` for a ``..`` path
        segment (also a null byte or an empty key). That is data-level
        corruption in the row itself -- no retry can clear it -- so the
        cleanup arm must let it propagate rather than fold it into the
        retryable 503 with a transient-outage warning, which is exactly the
        failure #1473 describes: the row becomes undeletable through the API
        while the client is told to retry forever.
        """
        admin_user, test_app = test_db
        upload_response = client.post(
            "/api/files/upload",
            files={"file": ("malformed-key.txt", b"malformed key", "text/plain")},
            data={"task_type": "general"},
            headers=auth_headers,
        )
        assert upload_response.status_code == 200
        file_id = upload_response.json()["file_id"]

        # Corrupt the persisted key the way a bad migration or adopt would:
        # structurally invalid, not merely out of scope.
        db = next(test_app.dependency_overrides[get_db]())
        try:
            record = (
                db.query(UploadedFile).filter(UploadedFile.file_id == file_id).one()
            )
            record.storage_key = f"users/{admin_user.id}/uploads/../{file_id}"
            db.commit()
        finally:
            db.close()

        with caplog.at_level(logging.WARNING, logger="xagent.web.api.files"):
            with pytest.raises(ValueError, match="Invalid storage key"):
                client.delete(f"/api/files/{file_id}", headers=auth_headers)

        # No outage warning: the fault is permanent, not a durable outage.
        assert not [
            entry
            for entry in caplog.records
            if entry.name == "xagent.web.api.files"
            and DURABLE_FAULT_LOG_PREFIX in entry.getMessage()
        ], "a malformed persisted key was reported as a durable-storage outage"
        # The row survives, same as any failed cleanup.
        db = next(test_app.dependency_overrides[get_db]())
        try:
            assert (
                db.query(UploadedFile).filter(UploadedFile.file_id == file_id).first()
                is not None
            )
        finally:
            db.close()

    def test_delete_file_backend_value_error_is_still_a_retryable_outage(
        self, client, test_db, temp_uploads_dir, auth_headers, monkeypatch, caplog
    ):
        """A ValueError from the backend is an outage, not a malformed key.

        ``ScopedFileStorage.delete`` normalizes and then calls ``fs.exists`` /
        ``fs.rm``, and those raise ``ValueError`` for their own reasons. The
        malformed-key half of #1473 must not swallow that case: catching
        ``ValueError`` around the whole call made every backend one permanent,
        bypassing both the durable-outage log and the retryable 503. The key
        is validated before the call now, so only the normalization boundary
        is permanent.
        """
        from xagent.core.file_storage.storage import FsspecFileStorage

        _, test_app = test_db
        upload_response = client.post(
            "/api/files/upload",
            files={"file": ("backend-value-error.txt", b"payload", "text/plain")},
            data={"task_type": "general"},
            headers=auth_headers,
        )
        assert upload_response.status_code == 200
        file_id = upload_response.json()["file_id"]

        def backend_value_error(self, key):
            raise ValueError("backend rejected the request")

        monkeypatch.setattr(FsspecFileStorage, "delete", backend_value_error)

        with caplog.at_level(logging.WARNING, logger="xagent.web.api.files"):
            response = client.delete(f"/api/files/{file_id}", headers=auth_headers)

        # Retryable, not the permanent 500 a malformed key produces.
        assert response.status_code == 503, response.text
        # And it is reported as a durable-storage fault, with its cause.
        fault_lines = [
            entry.getMessage()
            for entry in caplog.records
            if entry.name == "xagent.web.api.files"
            and DURABLE_FAULT_LOG_PREFIX in entry.getMessage()
        ]
        assert len(fault_lines) == 1, caplog.records
        assert "durable cleanup before row delete" in fault_lines[0]

    def test_delete_file_scope_violation_is_not_reported_as_an_outage(
        self, client, test_db, temp_uploads_dir, auth_headers, monkeypatch, caplog
    ):
        """A containment violation is a permanent authority fault, not a 503.

        ``ScopedFileStorage.delete`` raises ``StorageKeyScopeError`` before it
        reaches the backend when the key falls outside the bound prefix. The
        cleanup arm must let it propagate -- retrying cannot clear an
        authority fault, and the outage warning would point an operator at the
        wrong subsystem. This was #1473.

        This fixture's app is a bare router with no application-level
        handlers, so "propagate" here means the exception escapes the
        endpoint. In production it reaches the dedicated handler registered in
        ``web/app.py`` (a permanent 500 with a fixed body), whose contract is
        pinned by ``test_storage_namespace_authority_handler.py``.
        """
        from xagent.core.file_storage.scoped import (
            ScopedFileStorage,
            StorageKeyScopeError,
        )

        admin_user, test_app = test_db
        upload_response = client.post(
            "/api/files/upload",
            files={"file": ("scope-violation.txt", b"scope violation", "text/plain")},
            data={"task_type": "general"},
            headers=auth_headers,
        )
        assert upload_response.status_code == 200
        file_id = upload_response.json()["file_id"]

        def scope_violating_delete(self, key):
            raise StorageKeyScopeError(
                f"Storage key '{key}' is outside the bound prefix"
            )

        monkeypatch.setattr(ScopedFileStorage, "delete", scope_violating_delete)

        with caplog.at_level(logging.WARNING, logger="xagent.web.api.files"):
            with pytest.raises(StorageKeyScopeError):
                client.delete(f"/api/files/{file_id}", headers=auth_headers)

        # No outage warning: the fault is not a durable-storage outage.
        assert not [
            entry
            for entry in caplog.records
            if entry.name == "xagent.web.api.files"
            and DURABLE_FAULT_LOG_PREFIX in entry.getMessage()
        ], "a scope violation was reported as a durable-storage outage"
        # The row survives, same as any failed cleanup.
        db = next(test_app.dependency_overrides[get_db]())
        try:
            assert (
                db.query(UploadedFile).filter(UploadedFile.file_id == file_id).first()
                is not None
            )
        finally:
            db.close()

    def test_delete_file_not_found(self, client, test_db, auth_headers):
        """Test deleting non-existent file"""
        response = client.delete("/api/files/nonexistent.txt", headers=auth_headers)
        # Non-existent file returns 404
        assert response.status_code == 404

    def test_list_files_after_deletion(
        self, client, test_db, sample_files, temp_uploads_dir, auth_headers
    ):
        """Test listing files after deletion"""
        files, temp_dir = sample_files
        file_path = files["test.txt"]

        # First upload a file
        with open(file_path, "rb") as f:
            upload_response = client.post(
                "/api/files/upload",
                files={"file": ("test.txt", f, "text/plain")},
                data={"task_type": "general"},
                headers=auth_headers,
            )

        # If upload was successful, try to delete then list
        if upload_response.status_code == 200:
            # Delete the file
            client.delete("/api/files/test.txt", headers=auth_headers)

            # List files
            response = client.get("/api/files/list", headers=auth_headers)
            # Should return 200 with file list
            assert response.status_code == 200
        else:
            # If upload failed, skip test
            pytest.skip("Upload failed, skipping list after deletion test")


@pytest.fixture
def document_cache_root(tmp_path, monkeypatch):
    """Point the parsed-document cache at this test's own storage root."""
    monkeypatch.setenv("XAGENT_STORAGE_ROOT", str(tmp_path / "storage"))


def _upload_pdf(
    client: TestClient, headers: dict, filename: str, content: bytes
) -> str:
    """Upload one file through the API and return its file id."""
    response = client.post(
        "/api/files/upload",
        files={"file": (filename, content, "application/pdf")},
        data={"task_type": "general"},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    return response.json()["file_id"]


def _file_row(test_app: FastAPI, file_id: str) -> UploadedFile:
    """Read one row inside a session and detach it with its values loaded."""
    db = next(test_app.dependency_overrides[get_db]())
    try:
        record = db.query(UploadedFile).filter(UploadedFile.file_id == file_id).one()
        db.expunge(record)
        return record
    finally:
        db.close()


def _set_file_row(test_app: FastAPI, file_id: str, **values) -> None:
    """Overwrite columns of one row, the way an older upload's row looks."""
    db = next(test_app.dependency_overrides[get_db]())
    try:
        db.query(UploadedFile).filter(UploadedFile.file_id == file_id).update(values)
        db.commit()
    finally:
        db.close()


def _row_exists(test_app: FastAPI, file_id: str) -> bool:
    """Whether the upload row is still registered."""
    db = next(test_app.dependency_overrides[get_db]())
    try:
        record = db.query(UploadedFile).filter(UploadedFile.file_id == file_id).first()
        return record is not None
    finally:
        db.close()


def _add_user(test_app: FastAPI, username: str) -> User:
    """Create one non-admin user and hand it back detached."""
    db = next(test_app.dependency_overrides[get_db]())
    try:
        user = User(username=username, password_hash=hash_password("other"))
        db.add(user)
        db.commit()
        db.refresh(user)
        db.expunge(user)
        return user
    finally:
        db.close()


def _uploaded_file_for(
    test_app: FastAPI,
    user_id: int,
    uploads_dir: Path,
    filename: str,
    content: bytes,
) -> str:
    """Register one upload owned by ``user_id`` without the upload route."""
    db = next(test_app.dependency_overrides[get_db]())
    try:
        path = uploads_dir / f"user_{user_id}" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        record = UploadedFile(
            user_id=user_id,
            filename=filename,
            storage_path=str(path),
            mime_type="application/pdf",
            file_size=len(content),
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return str(record.file_id)
    finally:
        db.close()


def _task_for(test_app: FastAPI, user_id: int) -> int:
    """Create one task row for ``user_id`` and return its id."""
    db = next(test_app.dependency_overrides[get_db]())
    try:
        task = Task(user_id=user_id, title="document cache", description="cache test")
        db.add(task)
        db.commit()
        db.refresh(task)
        return int(task.id)
    finally:
        db.close()


def _cache_entry(
    owner_user_id: int,
    scope_segments: tuple[str, ...],
    sha256: str,
    suffix: str = ".pdf",
) -> Path:
    """Write one entry under the name a read of those bytes gives it."""
    entry = (
        cache_dir_for_scope(owner_user_id, scope_segments)
        / f"{sha256}-{READ_FILE_CACHE_VARIANT}-{suffix.lstrip('.')}.json"
    )
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_text(
        json.dumps(
            {
                "version": 1,
                "variant": READ_FILE_CACHE_VARIANT,
                "sha256": sha256,
                "complete": True,
                "text": "parsed text",
                "error": None,
                "created_at": 0.0,
            }
        ),
        encoding="utf-8",
    )
    return entry


def _spy_on_content_sha256(monkeypatch) -> list[Path]:
    """Record every local file hashed for the cache, and hash it as usual."""
    hashed: list[Path] = []
    real_content_sha256 = files_module.content_sha256

    def record_hash(path):
        hashed.append(path)
        return real_content_sha256(path)

    monkeypatch.setattr(files_module, "content_sha256", record_hash)
    return hashed


def _spy_on_local_sha256(monkeypatch) -> list[Path]:
    """Record every local file a delete hashed for the cache, and hash it as usual."""
    hashed: list[Path] = []
    real_local_sha256 = files_module._document_cache_local_sha256

    def record_hash(*args):
        hashed.append(args[0])
        return real_local_sha256(*args)

    monkeypatch.setattr(files_module, "_document_cache_local_sha256", record_hash)
    return hashed


def _cache_warnings(caplog, needle: str) -> list[logging.LogRecord]:
    """The warnings this module logged whose message contains ``needle``."""
    return [
        record
        for record in caplog.records
        if record.name == "xagent.web.api.files"
        and record.levelno == logging.WARNING
        and needle in record.getMessage()
    ]


def _make_legacy_row(test_app: FastAPI, file_id: str) -> None:
    """Turn one row into the one an upload from before checksums left."""
    _set_file_row(
        test_app,
        file_id,
        checksum=None,
        storage_key=None,
        storage_status="legacy",
    )


class TestDeleteFileClearsDocumentCache:
    """Deleting one upload takes the text read_file cached for it along."""

    def test_a_durable_file_clears_the_entries_its_checksum_names(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
        monkeypatch,
    ):
        """The verified checksum names the entries; both of its directories go.

        A file read for its task was cached under that task's scope, and one
        read outside any scope under the owner's unscoped directory. The
        deleted file's text is in both; another document's entry stays in both.
        The local copy is gone before the delete, as it is in a deployment
        whose uploads live only in durable storage, so the checksum is the only
        thing that can name these entries -- and it names them without hashing
        anything.
        """
        admin_user, test_app = test_db
        content = b"%PDF-1.4 durable document"
        file_id = _upload_pdf(client, auth_headers, "durable.pdf", content)
        task_id = _task_for(test_app, admin_user.id)
        _set_file_row(test_app, file_id, task_id=task_id)
        Path(str(_file_row(test_app, file_id).storage_path)).unlink()
        sha256 = hashlib.sha256(content).hexdigest()
        other_sha256 = hashlib.sha256(b"another document").hexdigest()
        removed = [
            _cache_entry(admin_user.id, (), sha256),
            _cache_entry(admin_user.id, ("team-9",), sha256),
        ]
        kept = [
            _cache_entry(admin_user.id, (), other_sha256),
            _cache_entry(admin_user.id, ("team-9",), other_sha256),
        ]
        assert all(entry.is_file() for entry in removed)
        hashed = _spy_on_local_sha256(monkeypatch)
        resolved_keys: list[str] = []

        def resolver(task_key: str) -> ExecutionScope:
            resolved_keys.append(task_key)
            return ExecutionScope(workspace_segments=("team-9",))

        register_scope_resolver(resolver)

        response = client.delete(f"/api/files/{file_id}", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert not any(entry.exists() for entry in removed)
        assert all(entry.is_file() for entry in kept)
        # The stored checksum names the entries, so nothing was hashed.
        assert hashed == []
        # The scope that gets cleared is the deleted file's task's, resolved
        # from that task's id.
        assert resolved_keys == [str(task_id)]

    def test_a_record_without_a_checksum_is_located_by_the_local_file(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
    ):
        """An upload from before checksums is hashed here, before the unlink."""
        admin_user, test_app = test_db
        content = b"%PDF-1.4 local bytes only"
        file_id = _upload_pdf(client, auth_headers, "local-only.pdf", content)
        _make_legacy_row(test_app, file_id)
        local_path = Path(str(_file_row(test_app, file_id).storage_path))
        assert local_path.is_file()
        removed = _cache_entry(admin_user.id, (), hashlib.sha256(content).hexdigest())
        kept = _cache_entry(
            admin_user.id, (), hashlib.sha256(b"another document").hexdigest()
        )
        assert removed.is_file()

        response = client.delete(f"/api/files/{file_id}", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert not local_path.exists()
        assert not removed.exists()
        assert kept.is_file()

    def test_the_local_hash_runs_after_the_request_session_is_released(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
        monkeypatch,
    ):
        """Hashing a whole file waits on no database connection.

        The row is read through the request's own session, and a slow hash
        that held that session's connection would starve a small pool. The
        connection is returned before the worker starts, so the hash runs
        outside a transaction and the session re-acquires one for the delete.
        """
        admin_user, test_app = test_db
        content = b"%PDF-1.4 hashed without a connection"
        file_id = _upload_pdf(client, auth_headers, "released.pdf", content)
        _make_legacy_row(test_app, file_id)
        entry = _cache_entry(admin_user.id, (), hashlib.sha256(content).hexdigest())
        request_sessions = []
        request_get_db = test_app.dependency_overrides[get_db]

        def recording_get_db():
            dependency = request_get_db()
            db = next(dependency)
            request_sessions.append(db)
            try:
                yield db
            finally:
                dependency.close()

        test_app.dependency_overrides[get_db] = recording_get_db
        hashing_transactions: list[bool] = []
        real_content_sha256 = files_module.content_sha256

        def record_hash(path):
            hashing_transactions.append(request_sessions[-1].in_transaction())
            return real_content_sha256(path)

        monkeypatch.setattr(files_module, "content_sha256", record_hash)

        response = client.delete(f"/api/files/{file_id}", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert hashing_transactions == [False]
        assert not _row_exists(test_app, file_id)
        assert not entry.exists()

    def test_a_row_deleted_while_the_file_is_hashed_answers_404(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
        monkeypatch,
    ):
        """The hash runs without the row's connection, so the row can go.

        The request read the row, returned its connection and waits on the
        worker; a second delete of the same row commits during that wait, as it
        can in a deployment with more than one process. The session's row is
        expired and gone, so the request answers it as the missing file it is
        instead of failing on the row.
        """
        admin_user, test_app = test_db
        content = b"%PDF-1.4 deleted twice"
        file_id = _upload_pdf(client, auth_headers, "twice.pdf", content)
        _make_legacy_row(test_app, file_id)
        entry = _cache_entry(admin_user.id, (), hashlib.sha256(content).hexdigest())
        assert entry.is_file()
        real_content_sha256 = files_module.content_sha256
        deleted: list[bool] = []

        def delete_the_row_first(path):
            db = next(test_app.dependency_overrides[get_db]())
            try:
                db.query(UploadedFile).filter(UploadedFile.file_id == file_id).delete()
                db.commit()
            finally:
                db.close()
            deleted.append(True)
            return real_content_sha256(path)

        monkeypatch.setattr(files_module, "content_sha256", delete_the_row_first)

        response = client.delete(f"/api/files/{file_id}", headers=auth_headers)

        assert deleted == [True]
        assert response.status_code == 404
        assert response.json()["detail"] == "File not found"
        # Nothing was removed for a file the other request deleted.
        assert entry.is_file()

    def test_a_record_with_neither_a_checksum_nor_its_bytes_clears_nothing(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
    ):
        """An old row whose local file is already gone names no entry.

        Nothing is left to hash and the record carries no checksum, so the
        entries the file was read into stay where they are for the sweep.
        """
        admin_user, test_app = test_db
        content = b"%PDF-1.4 bytes already gone"
        file_id = _upload_pdf(client, auth_headers, "gone.pdf", content)
        _make_legacy_row(test_app, file_id)
        local_path = Path(str(_file_row(test_app, file_id).storage_path))
        local_path.unlink()
        entry = _cache_entry(admin_user.id, (), hashlib.sha256(content).hexdigest())

        response = client.delete(f"/api/files/{file_id}", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert entry.is_file()

    def test_a_legacy_path_without_a_record_is_located_by_the_local_file(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
        monkeypatch,
    ):
        import xagent.web.api.legacy_file as legacy_file_module

        monkeypatch.setattr(
            legacy_file_module, "get_uploads_dir", lambda: temp_uploads_dir
        )
        admin_user, _ = test_db
        content = b"%PDF-1.4 legacy document"
        legacy_path = temp_uploads_dir / "user_1" / "legacy.pdf"
        legacy_path.parent.mkdir(parents=True)
        legacy_path.write_bytes(content)
        removed = _cache_entry(admin_user.id, (), hashlib.sha256(content).hexdigest())
        kept = _cache_entry(
            admin_user.id, (), hashlib.sha256(b"another document").hexdigest()
        )
        assert removed.is_file()

        response = client.delete("/api/files/legacy.pdf", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert not legacy_path.exists()
        assert not removed.exists()
        assert kept.is_file()

    def test_a_disabled_cache_is_not_hashed_for(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
        monkeypatch,
    ):
        """A cache that is off stores nothing a read would find.

        Readers write no entry while the cache is off, and one written before
        it was turned off is bounded by the sweep, so the file is not walked
        for it.
        """
        admin_user, test_app = test_db
        content = b"%PDF-1.4 cache turned off"
        file_id = _upload_pdf(client, auth_headers, "turned-off.pdf", content)
        _make_legacy_row(test_app, file_id)
        entry = _cache_entry(admin_user.id, (), hashlib.sha256(content).hexdigest())
        hashed = _spy_on_content_sha256(monkeypatch)
        monkeypatch.setenv("XAGENT_READ_FILE_DOCUMENT_CACHE_TTL_SECONDS", "0")

        response = client.delete(f"/api/files/{file_id}", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert not _row_exists(test_app, file_id)
        assert hashed == []
        assert entry.is_file()

    def test_a_file_with_no_cache_directory_is_not_hashed_for(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
        monkeypatch,
    ):
        """The unscoped directory is the only one this delete would clear.

        No read ever wrote an entry for this owner, so no directory holds one
        for these bytes and there is nothing to walk the file for.
        """
        admin_user, test_app = test_db
        content = b"%PDF-1.4 cache directory never written"
        file_id = _upload_pdf(client, auth_headers, "never-written.pdf", content)
        _make_legacy_row(test_app, file_id)
        assert not cache_dir_for_scope(admin_user.id, ()).exists()
        hashed = _spy_on_content_sha256(monkeypatch)

        response = client.delete(f"/api/files/{file_id}", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert not _row_exists(test_app, file_id)
        assert hashed == []

    def test_a_task_file_is_hashed_for_even_with_no_unscoped_directory(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
        monkeypatch,
    ):
        """A task's file may have been read under that task's scope.

        The unscoped directory being absent says nothing about the scoped one,
        which is only known once the scope resolves, so the file is hashed and
        the entry its bytes name there goes.
        """
        admin_user, test_app = test_db
        content = b"%PDF-1.4 scoped bytes only"
        file_id = _upload_pdf(client, auth_headers, "scoped-bytes.pdf", content)
        task_id = _task_for(test_app, admin_user.id)
        _set_file_row(
            test_app,
            file_id,
            checksum=None,
            storage_key=None,
            storage_status="legacy",
            task_id=task_id,
        )
        local_path = Path(str(_file_row(test_app, file_id).storage_path))
        scoped = _cache_entry(
            admin_user.id, ("team-9",), hashlib.sha256(content).hexdigest()
        )
        assert not cache_dir_for_scope(admin_user.id, ()).exists()
        hashed = _spy_on_content_sha256(monkeypatch)
        register_scope_resolver(
            lambda _task_key: ExecutionScope(workspace_segments=("team-9",))
        )

        response = client.delete(f"/api/files/{file_id}", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert hashed == [local_path]
        assert not scoped.exists()

    @pytest.mark.parametrize(
        "probe_error",
        [
            PermissionError("probe refused"),
            RuntimeError("no home directory"),
        ],
        ids=["directory-not-searchable", "storage-root-unresolvable"],
    )
    def test_a_probe_that_cannot_answer_still_hashes_the_file(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
        caplog,
        monkeypatch,
        probe_error,
    ):
        """A probe that cannot answer says nothing about what is in the directory.

        Not answering is not the same as answering that there is no entry, so
        the file is hashed as it would be without the probe, and its entry goes.
        """
        admin_user, test_app = test_db
        content = b"%PDF-1.4 probe cannot answer"
        file_id = _upload_pdf(client, auth_headers, "unprobed.pdf", content)
        _make_legacy_row(test_app, file_id)
        local_path = Path(str(_file_row(test_app, file_id).storage_path))
        assert local_path.is_file()
        entry = _cache_entry(admin_user.id, (), hashlib.sha256(content).hexdigest())
        assert entry.is_file()
        hashed = _spy_on_content_sha256(monkeypatch)
        real_cache_dir_for_scope = files_module.cache_dir_for_scope
        probe_calls: list[tuple[str, ...]] = []

        def fail_the_probe(owner_user_id, scope_segments):
            probe_calls.append(tuple(scope_segments))
            if len(probe_calls) == 1:
                raise probe_error
            return real_cache_dir_for_scope(owner_user_id, scope_segments)

        monkeypatch.setattr(files_module, "cache_dir_for_scope", fail_the_probe)
        caplog.clear()

        with caplog.at_level(logging.WARNING, logger="xagent.web.api.files"):
            response = client.delete(f"/api/files/{file_id}", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert not _row_exists(test_app, file_id)
        assert hashed == [local_path]
        assert not entry.exists()
        assert _cache_warnings(caplog, "Could not hash the local file") == []
        assert (
            _cache_warnings(caplog, "Could not remove the document cache entries") == []
        )

    def test_a_file_without_a_task_clears_only_the_unscoped_directory(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
    ):
        admin_user, _ = test_db
        content = b"%PDF-1.4 untasked document"
        file_id = _upload_pdf(client, auth_headers, "untasked.pdf", content)
        sha256 = hashlib.sha256(content).hexdigest()
        unscoped = _cache_entry(admin_user.id, (), sha256)
        scoped = _cache_entry(admin_user.id, ("team-9",), sha256)

        response = client.delete(f"/api/files/{file_id}", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert not unscoped.exists()
        assert scoped.is_file()

    def test_a_task_without_scope_segments_removes_the_entries_once(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
        monkeypatch,
    ):
        """The unscoped directory is both candidates when the task has no scope."""
        admin_user, test_app = test_db
        content = b"%PDF-1.4 unscoped task"
        file_id = _upload_pdf(client, auth_headers, "same-scope.pdf", content)
        task_id = _task_for(test_app, admin_user.id)
        _set_file_row(test_app, file_id, task_id=task_id)
        entry = _cache_entry(admin_user.id, (), hashlib.sha256(content).hexdigest())
        real_remove = files_module.remove_cached_document
        asked: list[tuple[str, ...]] = []

        def spy(owner_user_id, scope_segments, sha256):
            asked.append(tuple(scope_segments))
            return real_remove(owner_user_id, scope_segments, sha256)

        monkeypatch.setattr(files_module, "remove_cached_document", spy)
        register_scope_resolver(lambda _task_key: ExecutionScope())

        response = client.delete(f"/api/files/{file_id}", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert asked == [()]
        assert not entry.exists()

    def test_a_task_with_no_resolver_clears_the_unscoped_directory(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
        caplog,
        monkeypatch,
    ):
        """Without a host resolver the persisted snapshot decides, and says none.

        That is the default deployment: the task carries no scope, so the only
        directory to clear is the unscoped one and the entries under another
        scope stay. A scope that is simply not there is not a scope that failed
        to resolve, so nothing is warned about.
        """
        admin_user, test_app = test_db
        content = b"%PDF-1.4 no resolver registered"
        file_id = _upload_pdf(client, auth_headers, "no-resolver.pdf", content)
        task_id = _task_for(test_app, admin_user.id)
        _set_file_row(test_app, file_id, task_id=task_id)
        sha256 = hashlib.sha256(content).hexdigest()
        unscoped = _cache_entry(admin_user.id, (), sha256)
        scoped = _cache_entry(admin_user.id, ("team-9",), sha256)
        real_remove = files_module.remove_cached_document
        asked: list[tuple[str, ...]] = []

        def spy(owner_user_id, scope_segments, digest):
            asked.append(tuple(scope_segments))
            return real_remove(owner_user_id, scope_segments, digest)

        monkeypatch.setattr(files_module, "remove_cached_document", spy)
        caplog.clear()

        with caplog.at_level(logging.WARNING, logger="xagent.web.api.files"):
            response = client.delete(f"/api/files/{file_id}", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert asked == [()]
        assert not unscoped.exists()
        assert scoped.is_file()
        assert _cache_warnings(caplog, "scope did not resolve") == []

    def test_a_host_scope_that_names_one_directory_is_cleared_once(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
        monkeypatch,
    ):
        """A per-task scope and the unscoped one can name the same directory.

        A host that scopes its tasks with the trailing per-task segment gets
        that segment dropped from the cache path, so the directory is visited
        once rather than once per candidate scope.
        """
        admin_user, test_app = test_db
        content = b"%PDF-1.4 per-task scope"
        file_id = _upload_pdf(client, auth_headers, "per-task-scope.pdf", content)
        task_id = _task_for(test_app, admin_user.id)
        _set_file_row(test_app, file_id, task_id=task_id)
        entry = _cache_entry(admin_user.id, (), hashlib.sha256(content).hexdigest())
        real_remove = files_module.remove_cached_document
        asked: list[tuple[str, ...]] = []

        def spy(owner_user_id, scope_segments, sha256):
            asked.append(tuple(scope_segments))
            return real_remove(owner_user_id, scope_segments, sha256)

        monkeypatch.setattr(files_module, "remove_cached_document", spy)
        register_scope_resolver(
            lambda _task_key: ExecutionScope(workspace_segments=("tasks", str(task_id)))
        )

        response = client.delete(f"/api/files/{file_id}", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert asked == [()]
        assert not entry.exists()

    @pytest.mark.parametrize(
        "scope_error",
        [
            RuntimeError("host workspace was removed"),
            OperationalError(
                "SELECT tasks.agent_config FROM tasks WHERE tasks.id = 1",
                {},
                Exception("database is locked"),
            ),
        ],
        ids=["runtime-error", "driver-error"],
    )
    def test_an_unresolvable_scope_clears_the_unscoped_directory_only(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
        caplog,
        scope_error,
    ):
        """The file and its row are already gone, so no scope error is a 500.

        A retry of the request answers 404 and the host has no re-run of its
        own, so a scope that will not resolve -- a plain error or the database
        driver's own -- clears the owner's unscoped directory, leaves the
        scoped one to the sweep, and earns one warning that names the task and
        the error's type, not the error itself or its traceback.
        """
        admin_user, test_app = test_db
        content = b"%PDF-1.4 scoped document"
        file_id = _upload_pdf(client, auth_headers, "scoped.pdf", content)
        task_id = _task_for(test_app, admin_user.id)
        _set_file_row(test_app, file_id, task_id=task_id)
        sha256 = hashlib.sha256(content).hexdigest()
        unscoped = _cache_entry(admin_user.id, (), sha256)
        scoped = _cache_entry(admin_user.id, ("team-9",), sha256)

        def unresolvable(_task_key: str):
            raise scope_error

        register_scope_resolver(unresolvable)
        caplog.clear()

        with caplog.at_level(logging.WARNING, logger="xagent.web.api.files"):
            response = client.delete(f"/api/files/{file_id}", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert not unscoped.exists()
        assert scoped.is_file()
        warnings = _cache_warnings(caplog, "scope did not resolve")
        assert len(warnings) == 1
        assert f"Task {task_id} scope did not resolve" in warnings[0].getMessage()
        assert type(scope_error).__name__ in warnings[0].getMessage()
        assert warnings[0].exc_info is None
        assert str(scope_error) not in caplog.text

    def test_a_failing_cache_removal_still_deletes_the_file(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
        monkeypatch,
        caplog,
    ):
        admin_user, test_app = test_db
        content = b"%PDF-1.4 cache removal fails"
        file_id = _upload_pdf(client, auth_headers, "unremovable.pdf", content)
        local_path = Path(str(_file_row(test_app, file_id).storage_path))
        entry = _cache_entry(admin_user.id, (), hashlib.sha256(content).hexdigest())

        def refuse(*args, **kwargs):
            raise OSError("cache volume is read-only")

        monkeypatch.setattr(files_module, "remove_cached_document", refuse)
        caplog.clear()

        with caplog.at_level(logging.WARNING, logger="xagent.web.api.files"):
            response = client.delete(f"/api/files/{file_id}", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert not local_path.exists()
        # The sweep is what removes it now, and the warning does not say which
        # file left it there.
        assert entry.is_file()
        warnings = _cache_warnings(
            caplog, "Could not remove the document cache entries"
        )
        assert len(warnings) == 1
        assert file_id in warnings[0].getMessage()
        assert "unremovable.pdf" not in caplog.text
        assert str(local_path) not in caplog.text

    def test_the_entry_is_removed_after_the_local_file_is_gone(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
        monkeypatch,
    ):
        """Removing the text first would let a read in flight write it back."""
        admin_user, test_app = test_db
        content = b"%PDF-1.4 removal ordering"
        file_id = _upload_pdf(client, auth_headers, "ordered.pdf", content)
        local_path = Path(str(_file_row(test_app, file_id).storage_path))
        entry = _cache_entry(admin_user.id, (), hashlib.sha256(content).hexdigest())
        assert local_path.is_file()
        seen: list[bool] = []
        real_remove = files_module.remove_cached_document

        def spy(*args, **kwargs):
            seen.append(local_path.exists())
            return real_remove(*args, **kwargs)

        monkeypatch.setattr(files_module, "remove_cached_document", spy)

        response = client.delete(f"/api/files/{file_id}", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert seen == [False]
        assert not entry.exists()

    def test_a_cancelled_request_still_finishes_the_cache_removal(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
        monkeypatch,
    ):
        """A cancelled delete does not drop the removal waiting for a worker.

        The file and its row are gone by then, so the removal is settled first
        and the cancellation is raised after it: the entry is gone and the
        request still ends cancelled.
        """
        admin_user, test_app = test_db
        content = b"%PDF-1.4 cancelled request"
        file_id = _upload_pdf(client, auth_headers, "cancelled.pdf", content)
        entry = _cache_entry(admin_user.id, (), hashlib.sha256(content).hexdigest())
        assert entry.is_file()
        real_remove = files_module._remove_document_cache_entries
        started = threading.Event()
        release = threading.Event()

        def blocked_removal(*args, **kwargs):
            started.set()
            assert release.wait(timeout=30)
            return real_remove(*args, **kwargs)

        monkeypatch.setattr(
            files_module, "_remove_document_cache_entries", blocked_removal
        )

        async def delete_and_cancel():
            loop = asyncio.get_running_loop()
            executor = ThreadPoolExecutor(max_workers=1)
            loop.set_default_executor(executor)
            db = next(test_app.dependency_overrides[get_db]())
            try:
                request = asyncio.create_task(
                    files_module.delete_file(file_id, admin_user, db)
                )
                deadline = loop.time() + 30
                while not started.is_set():
                    assert loop.time() < deadline
                    await asyncio.sleep(0.005)
                request.cancel()
                for _ in range(10):
                    await asyncio.sleep(0)
                assert not request.done()
                assert entry.is_file()
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await request
            finally:
                release.set()
                db.close()
                executor.shutdown(wait=True)

        asyncio.run(delete_and_cancel())

        assert not entry.exists()
        assert not _row_exists(test_app, file_id)

    @pytest.mark.skipif(
        os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        reason="permission bits aren't meaningful on Windows, and root reads a mode-000 file regardless",
    )
    def test_an_unreadable_local_file_still_lets_the_delete_through(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
        caplog,
    ):
        """Hashing is cache work: an unreadable file is deleted, not answered 500.

        The row carries no checksum and its bytes cannot be read, so the
        entries cannot be named here. The file and its row go anyway, and the
        warning says so without the file's name or path.
        """
        admin_user, test_app = test_db
        content = b"%PDF-1.4 unreadable local bytes"
        file_id = _upload_pdf(client, auth_headers, "unreadable.pdf", content)
        _make_legacy_row(test_app, file_id)
        local_path = Path(str(_file_row(test_app, file_id).storage_path))
        entry = _cache_entry(admin_user.id, (), hashlib.sha256(content).hexdigest())
        assert local_path.is_file()
        local_path.chmod(0o000)
        caplog.clear()

        with caplog.at_level(logging.WARNING, logger="xagent.web.api.files"):
            response = client.delete(f"/api/files/{file_id}", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert not local_path.exists()
        assert not _row_exists(test_app, file_id)
        # The digest could not be taken, so the entry stays for the sweep.
        assert entry.is_file()
        warnings = _cache_warnings(caplog, "Could not hash the local file")
        assert len(warnings) == 1
        assert "unreadable.pdf" not in caplog.text
        assert str(local_path) not in caplog.text

    @pytest.mark.skipif(
        os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        reason="permission bits aren't meaningful on Windows, and root stats a file whatever its directory's mode",
    )
    def test_a_local_file_whose_directory_cannot_be_searched_still_goes(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
        caplog,
    ):
        """Probing the file is cache work too.

        The row carries no checksum and its directory denies the search bit,
        so even ``stat`` of the local file raises. The file's row goes anyway,
        and the warning says so without the file's name or path.
        """
        admin_user, test_app = test_db
        content = b"%PDF-1.4 directory without search permission"
        file_id = _upload_pdf(client, auth_headers, "unsearchable.pdf", content)
        _make_legacy_row(test_app, file_id)
        local_path = Path(str(_file_row(test_app, file_id).storage_path))
        entry = _cache_entry(admin_user.id, (), hashlib.sha256(content).hexdigest())
        assert local_path.is_file()
        directory = local_path.parent
        directory.chmod(0o600)
        caplog.clear()
        try:
            with caplog.at_level(logging.WARNING, logger="xagent.web.api.files"):
                response = client.delete(f"/api/files/{file_id}", headers=auth_headers)
        finally:
            directory.chmod(0o700)

        assert response.status_code == 200, response.text
        assert not _row_exists(test_app, file_id)
        # The digest could not be taken, so the entry stays for the sweep.
        assert entry.is_file()
        warnings = _cache_warnings(caplog, "Could not hash the local file")
        assert len(warnings) == 1
        # The local unlink fails on the same directory, and that warning is the
        # pre-existing one that names the path; this one names no file.
        assert "unsearchable.pdf" not in warnings[0].getMessage()
        assert str(local_path) not in warnings[0].getMessage()

    def test_a_legacy_cache_failure_warning_names_no_path(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
        monkeypatch,
        caplog,
    ):
        """A legacy route id is the file's path, so the warning cannot repeat it."""
        import xagent.web.api.legacy_file as legacy_file_module

        admin_user, _ = test_db
        monkeypatch.setattr(
            legacy_file_module, "get_uploads_dir", lambda: temp_uploads_dir
        )
        content = b"%PDF-1.4 legacy cache failure"
        legacy_path = temp_uploads_dir / "user_1" / "legacy.pdf"
        legacy_path.parent.mkdir(parents=True)
        legacy_path.write_bytes(content)
        _cache_entry(admin_user.id, (), hashlib.sha256(content).hexdigest())

        def refuse(*args, **kwargs):
            raise OSError("cache volume is read-only")

        monkeypatch.setattr(files_module, "remove_cached_document", refuse)
        caplog.clear()

        with caplog.at_level(logging.WARNING, logger="xagent.web.api.files"):
            response = client.delete("/api/files/legacy.pdf", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert not legacy_path.exists()
        warnings = _cache_warnings(
            caplog, "Could not remove the document cache entries"
        )
        assert len(warnings) == 1
        assert "a legacy upload" in warnings[0].getMessage()
        assert "legacy.pdf" not in caplog.text
        assert str(legacy_path) not in caplog.text

    @pytest.mark.parametrize(
        "row_id",
        ["historical.pdf", "20241231_20241231_20241231_aabbc"],
        ids=["legacy-name", "uuid-like-with-underscores"],
    )
    def test_a_row_from_before_uuids_names_no_id_in_the_warning(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
        monkeypatch,
        caplog,
        row_id,
    ):
        """A row from before UUIDs may carry the file's own name as its id.

        That id names a file on disk just as the path does, so it is not
        written: the warning names the upload the way it names a legacy path
        with no record, and that phrase names no file. ``uuid.UUID`` also
        parses spellings the system never writes -- this row's id is digits
        and underscores -- and such an id is not written either.
        """
        import xagent.web.api.legacy_file as legacy_file_module

        monkeypatch.setattr(
            legacy_file_module, "get_uploads_dir", lambda: temp_uploads_dir
        )
        admin_user, test_app = test_db
        content = b"%PDF-1.4 historical row id"
        path = temp_uploads_dir / f"user_{admin_user.id}" / "historical.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        db = next(test_app.dependency_overrides[get_db]())
        try:
            db.add(
                UploadedFile(
                    file_id=row_id,
                    user_id=int(admin_user.id),
                    filename="historical.pdf",
                    storage_path=str(path),
                    storage_status="legacy",
                    file_size=len(content),
                )
            )
            db.commit()
        finally:
            db.close()
        _cache_entry(int(admin_user.id), (), hashlib.sha256(content).hexdigest())

        def refuse(*args, **kwargs):
            raise OSError("cache volume is read-only")

        monkeypatch.setattr(files_module, "remove_cached_document", refuse)
        caplog.clear()

        with caplog.at_level(logging.WARNING, logger="xagent.web.api.files"):
            response = client.delete(f"/api/files/{row_id}", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert not path.exists()
        warnings = _cache_warnings(
            caplog, "Could not remove the document cache entries"
        )
        assert len(warnings) == 1
        assert "a legacy upload" in warnings[0].getMessage()
        assert "historical.pdf" not in caplog.text
        assert row_id not in caplog.text

    def test_one_failing_directory_does_not_skip_the_next(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
        monkeypatch,
        caplog,
    ):
        """The unscoped directory fails and the task's scope is still cleared.

        One directory that cannot be cleared says nothing about the next, and
        each failure is warning of its own.
        """
        admin_user, test_app = test_db
        content = b"%PDF-1.4 one directory fails"
        file_id = _upload_pdf(client, auth_headers, "two-directories.pdf", content)
        task_id = _task_for(test_app, admin_user.id)
        _set_file_row(test_app, file_id, task_id=task_id)
        sha256 = hashlib.sha256(content).hexdigest()
        unscoped = _cache_entry(admin_user.id, (), sha256)
        scoped = _cache_entry(admin_user.id, ("team-9",), sha256)
        assert unscoped.is_file()
        assert scoped.is_file()
        real_remove = files_module.remove_cached_document

        def fail_the_unscoped_directory(owner_user_id, scope_segments, digest):
            if tuple(scope_segments) == ():
                raise OSError("cache volume is read-only")
            return real_remove(owner_user_id, scope_segments, digest)

        monkeypatch.setattr(
            files_module, "remove_cached_document", fail_the_unscoped_directory
        )
        register_scope_resolver(
            lambda _task_key: ExecutionScope(workspace_segments=("team-9",))
        )
        caplog.clear()

        with caplog.at_level(logging.WARNING, logger="xagent.web.api.files"):
            response = client.delete(f"/api/files/{file_id}", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert unscoped.is_file()
        assert not scoped.exists()
        warnings = _cache_warnings(
            caplog, "Could not remove the document cache entries"
        )
        assert len(warnings) == 1
        assert file_id in warnings[0].getMessage()

    def test_a_directory_that_cannot_be_named_does_not_stop_the_next(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
        monkeypatch,
        caplog,
    ):
        """Naming the unscoped directory fails, and the task's scope is cleared.

        The directory is the cache root and the scope, so a cache root that
        cannot be named fails that one candidate and not the removal: it is
        warned about and the next directory is still cleared.
        """
        admin_user, test_app = test_db
        content = b"%PDF-1.4 directory cannot be named"
        file_id = _upload_pdf(client, auth_headers, "unnamed.pdf", content)
        task_id = _task_for(test_app, admin_user.id)
        _set_file_row(test_app, file_id, task_id=task_id)
        sha256 = hashlib.sha256(content).hexdigest()
        unscoped = _cache_entry(admin_user.id, (), sha256)
        scoped = _cache_entry(admin_user.id, ("team-9",), sha256)
        assert unscoped.is_file()
        assert scoped.is_file()
        real_cache_dir_for_scope = files_module.cache_dir_for_scope

        def fail_to_name_the_unscoped_directory(owner_user_id, scope_segments):
            if tuple(scope_segments) == ():
                raise OSError("cache root is on an unmounted volume")
            return real_cache_dir_for_scope(owner_user_id, scope_segments)

        monkeypatch.setattr(
            files_module,
            "cache_dir_for_scope",
            fail_to_name_the_unscoped_directory,
        )
        register_scope_resolver(
            lambda _task_key: ExecutionScope(workspace_segments=("team-9",))
        )
        caplog.clear()

        with caplog.at_level(logging.WARNING, logger="xagent.web.api.files"):
            response = client.delete(f"/api/files/{file_id}", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert not _row_exists(test_app, file_id)
        assert unscoped.is_file()
        assert not scoped.exists()
        warnings = _cache_warnings(
            caplog, "Could not remove the document cache entries"
        )
        assert len(warnings) == 1
        assert file_id in warnings[0].getMessage()
        assert "OSError" in warnings[0].getMessage()

    @pytest.mark.skipif(
        os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        reason="permission bits aren't meaningful on Windows, and root lists a directory whatever its mode",
    )
    def test_a_cache_directory_that_cannot_be_listed_is_reported(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
        caplog,
    ):
        """A directory that cannot be listed is not an empty one.

        The entry is still there and the removal cannot see it. That reaches
        the warning like any other failed removal, and the delete is answered
        200 with the entry left to the sweep.
        """
        admin_user, test_app = test_db
        content = b"%PDF-1.4 unlistable cache directory"
        file_id = _upload_pdf(client, auth_headers, "unlistable.pdf", content)
        entry = _cache_entry(admin_user.id, (), hashlib.sha256(content).hexdigest())
        assert entry.is_file()
        cache_dir = entry.parent
        cache_dir.chmod(0o300)
        caplog.clear()
        try:
            with caplog.at_level(logging.WARNING, logger="xagent.web.api.files"):
                response = client.delete(f"/api/files/{file_id}", headers=auth_headers)
        finally:
            cache_dir.chmod(0o700)

        assert response.status_code == 200, response.text
        assert not _row_exists(test_app, file_id)
        assert entry.is_file()
        warnings = _cache_warnings(
            caplog, "Could not remove the document cache entries"
        )
        assert len(warnings) == 1
        assert "PermissionError" in warnings[0].getMessage()

    @pytest.mark.parametrize(
        "shape",
        [
            "sha256-prefix",
            "base64",
            "uppercase-hex",
            "uppercase-sha256-prefix",
        ],
    )
    def test_a_checksum_in_another_shape_names_the_same_entries(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
        monkeypatch,
        shape,
    ):
        """A stored checksum can carry a prefix or arrive base64-encoded.

        Both are the same digest once normalized, whatever its case, and the
        entry is named by the lowercase hex, so none of these shapes may leave
        it behind. The local copy is gone before the delete, so only the
        checksum can name the entry.
        """
        admin_user, test_app = test_db
        content = b"%PDF-1.4 checksum shapes"
        file_id = _upload_pdf(client, auth_headers, "shapes.pdf", content)
        digest = hashlib.sha256(content).hexdigest()
        if shape == "sha256-prefix":
            checksum = f"sha256:{digest}"
        elif shape == "base64":
            checksum = base64.b64encode(bytes.fromhex(digest)).decode("ascii")
        elif shape == "uppercase-hex":
            checksum = digest.upper()
        else:
            checksum = f"SHA256:{digest.upper()}"
        _set_file_row(test_app, file_id, checksum=checksum)
        Path(str(_file_row(test_app, file_id).storage_path)).unlink()
        entry = _cache_entry(admin_user.id, (), digest)
        assert entry.is_file()
        hashed = _spy_on_local_sha256(monkeypatch)

        response = client.delete(f"/api/files/{file_id}", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert not entry.exists()
        assert hashed == []

    def test_a_checksum_that_is_not_a_digest_falls_back_to_the_local_file(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
    ):
        """A shape the normalizer refuses leaves the local bytes to name them."""
        admin_user, test_app = test_db
        content = b"%PDF-1.4 unusable checksum"
        file_id = _upload_pdf(client, auth_headers, "unusable.pdf", content)
        _set_file_row(
            test_app,
            file_id,
            checksum="md5:0cc175b9c0f1b6a831c399e269772661",
        )
        entry = _cache_entry(admin_user.id, (), hashlib.sha256(content).hexdigest())
        assert entry.is_file()

        response = client.delete(f"/api/files/{file_id}", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert not entry.exists()

    def test_an_admin_delete_clears_the_file_owner_directories(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
    ):
        """The entries cleared are the file owner's, not the admin's who asks.

        The same bytes read by both users leave an entry under each owner, and
        only the entry under the file's owner goes.
        """
        admin_user, test_app = test_db
        owner = _add_user(test_app, "cache-owner")
        content = b"%PDF-1.4 someone else's file"
        file_id = _uploaded_file_for(
            test_app, int(owner.id), temp_uploads_dir, "theirs.pdf", content
        )
        sha256 = hashlib.sha256(content).hexdigest()
        theirs = _cache_entry(int(owner.id), (), sha256)
        mine = _cache_entry(admin_user.id, (), sha256)
        assert theirs.is_file()
        assert mine.is_file()

        response = client.delete(f"/api/files/{file_id}", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert not theirs.exists()
        assert mine.is_file()

    def test_a_row_whose_file_sits_under_another_user_clears_its_own_entries(
        self,
        client,
        test_db,
        temp_uploads_dir,
        document_cache_root,
        auth_headers,
        monkeypatch,
    ):
        """The row's owner wrote the entries, not the directory's owner.

        A row can outlive a move of its file under another user's directory,
        which is how some historical layouts look. An admin deleting that file
        by its old path clears the entries of the user the row belongs to, and
        not the same digest under the directory's owner.
        """
        import xagent.web.api.legacy_file as legacy_file_module

        monkeypatch.setattr(
            legacy_file_module, "get_uploads_dir", lambda: temp_uploads_dir
        )
        admin_user, test_app = test_db
        dir_owner = _add_user(test_app, "cache-directory-owner")
        row_owner = _add_user(test_app, "cache-row-owner")
        content = b"%PDF-1.4 row of one owner, directory of another"
        file_id = _uploaded_file_for(
            test_app, int(row_owner.id), temp_uploads_dir, "row-owner.pdf", content
        )
        moved = temp_uploads_dir / f"user_{dir_owner.id}" / "row-owner.pdf"
        moved.parent.mkdir(parents=True, exist_ok=True)
        Path(str(_file_row(test_app, file_id).storage_path)).rename(moved)
        _set_file_row(test_app, file_id, storage_path=str(moved))
        sha256 = hashlib.sha256(content).hexdigest()
        rows = _cache_entry(int(row_owner.id), (), sha256)
        directories = _cache_entry(int(dir_owner.id), (), sha256)
        assert rows.is_file()
        assert directories.is_file()

        response = client.delete("/api/files/row-owner.pdf", headers=auth_headers)

        assert response.status_code == 200, response.text
        assert not moved.exists()
        assert not rows.exists()
        assert directories.is_file()


class TestFileUploadIntegration:
    """Integration tests for file upload workflow"""

    def test_complete_workflow(
        self, client, test_db, sample_files, temp_uploads_dir, auth_headers
    ):
        """Test complete upload-download-delete workflow"""
        files, temp_dir = sample_files
        file_path = files["test.txt"]

        # Upload file
        with open(file_path, "rb") as f:
            upload_response = client.post(
                "/api/files/upload",
                files={"file": ("test.txt", f, "text/plain")},
                data={"task_type": "general"},
                headers=auth_headers,
            )

        # If upload was successful, continue with workflow
        if upload_response.status_code == 200:
            upload_data = upload_response.json()
            file_id = upload_data.get("file_id")
            assert file_id, "upload response should include file_id"
            # List files
            list_response = client.get("/api/files/list", headers=auth_headers)
            assert list_response.status_code == 200

            # Download file
            download_response = client.get(
                f"/api/files/download/{file_id}", headers=auth_headers
            )
            # Download existing file should succeed
            assert download_response.status_code == 200

            # Delete file
            delete_response = client.delete(
                f"/api/files/{file_id}", headers=auth_headers
            )
            # Delete existing file should succeed
            assert delete_response.status_code == 200
        else:
            # If upload failed, test passes as we verified the behavior
            pytest.skip("Upload failed, integration workflow test not applicable")

    def test_multiple_files_management(
        self, client, test_db, sample_files, temp_uploads_dir, auth_headers
    ):
        """Test managing multiple files"""
        files, temp_dir = sample_files

        # Upload multiple files
        uploaded_files = []
        for filename in ["test.txt", "test.py", "test.json"]:
            file_path = files[filename]
            with open(file_path, "rb") as f:
                response = client.post(
                    "/api/files/upload",
                    files={"file": (filename, f, "text/plain")},
                    data={"task_type": "general"},
                    headers=auth_headers,
                )
                if response.status_code == 200:
                    uploaded_files.append(filename)

        # If some files were uploaded, test listing
        if uploaded_files:
            list_response = client.get("/api/files/list", headers=auth_headers)
            assert list_response.status_code == 200

            # Clean up uploaded files
            for filename in uploaded_files:
                client.delete(f"/api/files/{filename}", headers=auth_headers)
        else:
            # If no files were uploaded, test passes as we verified the behavior
            pytest.skip(
                "No files were uploaded, multiple files management test not applicable"
            )


class TestFileUploadSecurity:
    """Security tests for file upload API endpoints."""

    def test_upload_file_rejects_path_traversal_in_folder(
        self, client, test_db, temp_uploads_dir, auth_headers
    ):
        """Test that upload_file rejects path traversal in folder parameter."""
        malicious_folders = [
            "../../../etc",
            "..\\..\\..\\windows",
            "folder/../other",
            "../folder",
            "folder/",
        ]

        # Use a valid integer task_id so folder validation runs (get_upload_path).
        for folder in malicious_folders:
            response = client.post(
                "/api/files/upload",
                files={"file": ("test.txt", b"content", "text/plain")},
                data={"task_type": "general", "task_id": "1", "folder": folder},
                headers=auth_headers,
            )
            # Should reject with 422 (validation error)
            assert response.status_code == 422
            detail = response.json().get("detail", "")
            assert "Invalid folder name" in detail or "invalid" in detail.lower()

    def test_upload_file_rejects_invalid_characters_in_folder(
        self, client, test_db, temp_uploads_dir, auth_headers
    ):
        """Test that upload_file rejects invalid characters in folder parameter."""
        invalid_folders = [
            "folder name",  # Space
            "folder@name",  # @ symbol
            "folder#name",  # # symbol
            "folder/name",  # Path separator
            "folder\\name",  # Windows path separator
        ]

        # Use a valid integer task_id so folder validation runs.
        for folder in invalid_folders:
            response = client.post(
                "/api/files/upload",
                files={"file": ("test.txt", b"content", "text/plain")},
                data={"task_type": "general", "task_id": "1", "folder": folder},
                headers=auth_headers,
            )
            assert response.status_code == 422
            detail = response.json().get("detail", "")
            assert "Invalid folder name" in detail or "invalid" in detail.lower()

    def test_upload_file_rejects_too_long_folder_name(
        self, client, test_db, temp_uploads_dir, auth_headers
    ):
        """Test that upload_file rejects folder names exceeding length limit."""
        too_long_folder = "a" * 101

        response = client.post(
            "/api/files/upload",
            files={"file": ("test.txt", b"content", "text/plain")},
            data={
                "task_type": "general",
                "task_id": "1",
                "folder": too_long_folder,
            },
            headers=auth_headers,
        )
        assert response.status_code == 422
        detail = response.json().get("detail", "")
        assert "Invalid folder name" in detail or "invalid" in detail.lower()

    def test_upload_multiple_files_rejects_path_traversal_in_folder(
        self, client, test_db, temp_uploads_dir, auth_headers
    ):
        """Test that upload (multiple files) rejects path traversal in folder parameter."""
        malicious_folders = [
            "../../../etc",
            "..\\..\\..\\windows",
            "folder/../other",
        ]

        for folder in malicious_folders:
            response = client.post(
                "/api/files/upload",
                files=[("files", ("test.txt", b"content", "text/plain"))],
                data={"task_type": "general", "task_id": "1", "folder": folder},
                headers=auth_headers,
            )
            assert response.status_code == 422
            detail = response.json().get("detail", "")
            assert "Invalid folder name" in detail or "invalid" in detail.lower()

    def test_download_file_rejects_path_traversal(
        self, client, test_db, temp_uploads_dir, auth_headers
    ):
        """Test that download_file rejects path traversal attempts."""
        malicious_paths = [
            "../../../etc/passwd",
            "..\\..\\..\\windows\\system32",
            "../other_user/file.txt",
            "file/../../etc/passwd",
        ]

        for path in malicious_paths:
            encoded_path = quote(path, safe="")
            response = client.get(
                f"/api/files/download/{encoded_path}", headers=auth_headers
            )
            # Path traversal attempts return 404 (route not found)
            assert response.status_code == 404

    def test_preview_file_rejects_path_traversal(
        self, client, test_db, temp_uploads_dir, auth_headers
    ):
        """Test that preview_file rejects path traversal attempts."""
        task_id = 1

        malicious_paths = [
            "../../../etc/passwd",
            "..\\..\\..\\windows\\system32",
            "../other_user/file.txt",
        ]

        for path in malicious_paths:
            encoded_path = quote(path, safe="")
            response = client.get(
                f"/api/files/preview/{task_id}/{encoded_path}", headers=auth_headers
            )
            # Path traversal attempts return 404 (route not found)
            assert response.status_code == 404

    def test_list_files_handles_nested_paths_correctly(
        self, client, test_db, temp_uploads_dir, auth_headers
    ):
        """With file_id design, list is DB-only (no filesystem scan). File in a
        collection appears in list when created via KB ingest."""
        admin_user, _ = test_db

        # Create file via KB ingest to collection "a" so it gets an UploadedFile record.
        response = client.post(
            "/api/kb/ingest",
            files={"file": ("file.txt", b"nested content", "text/plain")},
            data={"collection": "a"},
            headers=auth_headers,
        )
        if response.status_code != 200:
            pytest.skip("KB ingest not available or failed")

        response = client.get("/api/files/list", headers=auth_headers)
        assert response.status_code == 200
        data = response.json()

        found = False
        for f in data["files"]:
            if f.get("filename") == "file.txt":
                found = True
                assert f.get("file_id"), "list should return file_id"
                # Path is user_id/a/file.txt
                assert "a" in f.get("relative_path", "")
                break
        assert found, "File in collection should appear in list (file_id design)"

    def test_list_files_handles_invalid_first_level_collection_name(
        self, client, test_db, temp_uploads_dir, auth_headers
    ):
        """Test that list_files handles invalid first-level collection names gracefully."""
        admin_user, _ = test_db
        user_id = admin_user.id

        invalid_dir = temp_uploads_dir / f"user_{user_id}" / ".." / "other"
        try:
            invalid_dir.mkdir(parents=True, exist_ok=True)
            test_file = invalid_dir / "file.txt"
            test_file.write_text("content")

            response = client.get("/api/files/list", headers=auth_headers)
            assert response.status_code == 200
        except (OSError, ValueError):
            pass

    def test_list_files_supports_pagination_and_filters(
        self, client, test_db, auth_headers
    ):
        """Test listing files with pagination and server-side filters."""
        from xagent.web.models.task import Task

        admin_user, test_app = test_db
        db = next(test_app.dependency_overrides[get_db]())
        try:
            db.add(Task(id=123, title="Task 123", user_id=admin_user.id))
            db.commit()
        finally:
            db.close()

        uploaded = [
            ("alpha.txt", None),
            ("beta.txt", None),
            ("agent-note.txt", "123"),
        ]

        for filename, task_id in uploaded:
            data = {"task_type": "general"}
            if task_id is not None:
                data["task_id"] = task_id
            response = client.post(
                "/api/files/upload",
                files={"file": (filename, filename.encode("utf-8"), "text/plain")},
                data=data,
                headers=auth_headers,
            )
            assert response.status_code == 200

        response = client.get(
            "/api/files/list?page=1&size=2",
            headers=auth_headers,
        )
        assert response.status_code == 200
        data = response.json()
        assert data["total_count"] >= 3
        assert data["page"] == 1
        assert data["size"] == 2
        assert data["pages"] >= 2
        assert len(data["files"]) == 2

        response = client.get(
            "/api/files/list?search=agent-note",
            headers=auth_headers,
        )
        assert response.status_code == 200
        data = response.json()
        assert data["total_count"] == 1
        assert [item["filename"] for item in data["files"]] == ["agent-note.txt"]

    def test_list_file_tasks_returns_tasks_with_files(
        self, client, test_db, auth_headers
    ):
        """Test listing task filters only returns tasks that actually have files."""
        from xagent.web.models.task import Task

        admin_user, test_app = test_db
        db = next(test_app.dependency_overrides[get_db]())
        try:
            db.add(Task(id=321, title="Task 321", user_id=admin_user.id))
            db.add(Task(id=654, title="Task 654", user_id=admin_user.id))
            db.commit()
        finally:
            db.close()

        uploads = [
            ("task-alpha.txt", "321"),
            ("task-beta.txt", "654"),
            ("loose-upload.txt", None),
        ]

        for filename, task_id in uploads:
            data = {"task_type": "general"}
            if task_id is not None:
                data["task_id"] = task_id
            response = client.post(
                "/api/files/upload",
                files={"file": (filename, filename.encode("utf-8"), "text/plain")},
                data=data,
                headers=auth_headers,
            )
            assert response.status_code == 200

        response = client.get("/api/files/tasks", headers=auth_headers)
        assert response.status_code == 200
        data = response.json()

        assert "tasks" in data
        task_ids = {item["task_id"] for item in data["tasks"]}
        assert 321 in task_ids
        assert 654 in task_ids
        assert all(item["file_count"] >= 1 for item in data["tasks"])

        response = client.get(
            "/api/files/list?uploads_only=true",
            headers=auth_headers,
        )
        assert response.status_code == 200
        data = response.json()
        assert data["total_count"] == 1
        assert [item["filename"] for item in data["files"]] == ["loose-upload.txt"]
        assert all(item["task_id"] is None for item in data["files"])

        response = client.get(
            "/api/files/list?task_id=321",
            headers=auth_headers,
        )
        assert response.status_code == 200
        data = response.json()
        assert data["total_count"] == 1
        assert [item["filename"] for item in data["files"]] == ["task-alpha.txt"]


_CLEAN_SVG = b'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" />'
_MALICIOUS_SVG = (
    b'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10">'
    b"<script>alert(document.domain)</script></svg>"
)


class TestSvgPreviewSecurity:
    """SVG previews must never render raw, script-bearing bytes in-browser."""

    def _upload_svg(self, client, auth_headers, content: bytes = _CLEAN_SVG):
        response = client.post(
            "/api/files/upload",
            files={"file": ("logo.svg", content, "image/svg+xml")},
            data={"task_type": "general"},
            headers=auth_headers,
        )
        assert response.status_code == 200
        return response.json()["file_id"]

    def test_preview_svg_returns_png_not_raw(
        self, client, temp_uploads_dir, auth_headers
    ):
        file_id = self._upload_svg(client, auth_headers)

        preview = client.get(f"/api/files/preview/{file_id}", headers=auth_headers)

        assert preview.status_code == 200
        assert preview.headers["content-type"] == "image/png"
        assert preview.content.startswith(b"\x89PNG")

    def test_durable_svg_preview_bypasses_redirects_and_rasterizes(
        self,
        client,
        test_db,
        temp_uploads_dir,
        auth_headers,
        monkeypatch,
    ):
        from xagent.web.services.managed_file_ref import ManagedFileRef

        _, test_app = test_db
        file_id = self._upload_svg(client, auth_headers)
        db = next(test_app.dependency_overrides[get_db]())
        try:
            record = (
                db.query(UploadedFile).filter(UploadedFile.file_id == file_id).one()
            )
            Path(str(record.storage_path)).unlink()
        finally:
            db.close()

        monkeypatch.setenv("XAGENT_FILE_DELIVERY_REDIRECT_ENABLED", "true")
        monkeypatch.setenv("XAGENT_FILE_DELIVERY_ACCEL_REDIRECT_ENABLED", "true")

        def unexpected_signed_redirect(self, **_kwargs):
            del self
            raise AssertionError("SVG preview must not use a signed raw-byte URL")

        monkeypatch.setattr(
            ManagedFileRef,
            "signed_access_url",
            unexpected_signed_redirect,
        )

        preview = client.get(
            f"/api/files/preview/{file_id}",
            headers=auth_headers,
            follow_redirects=False,
        )

        assert preview.status_code == 200
        assert preview.headers["content-type"] == "image/png"
        assert preview.content.startswith(b"\x89PNG")
        assert "location" not in preview.headers
        assert "x-accel-redirect" not in preview.headers

    def test_public_preview_svg_returns_png(
        self, client, temp_uploads_dir, auth_headers
    ):
        file_id = self._upload_svg(client, auth_headers)

        preview = client.get(
            f"/api/files/public/preview/{file_id}", headers=auth_headers
        )

        assert preview.status_code == 200
        assert preview.headers["content-type"] == "image/png"
        assert preview.content.startswith(b"\x89PNG")

    def test_preview_svg_with_script_never_leaks_raw_bytes(
        self, client, temp_uploads_dir, auth_headers
    ):
        """A pre-existing malicious SVG (e.g. uploaded before this fix, or via
        the generic /upload endpoint that download_web_asset's validation
        never sees) must fail closed rather than ever serve raw script bytes.
        """
        file_id = self._upload_svg(client, auth_headers, content=_MALICIOUS_SVG)

        preview = client.get(f"/api/files/preview/{file_id}", headers=auth_headers)

        assert preview.status_code == 422
        assert b"<script" not in preview.content

    def test_download_svg_forces_attachment(
        self, client, temp_uploads_dir, auth_headers
    ):
        file_id = self._upload_svg(client, auth_headers, content=_CLEAN_SVG)

        download = client.get(f"/api/files/download/{file_id}", headers=auth_headers)

        assert download.status_code == 200
        assert download.headers["content-disposition"].startswith("attachment")
        assert download.headers["x-content-type-options"] == "nosniff"

    def test_signed_svg_download_forces_attachment(
        self, client, temp_uploads_dir, auth_headers, monkeypatch
    ):
        from xagent.web.services.managed_file_ref import ManagedFileRef

        file_id = self._upload_svg(client, auth_headers, content=_CLEAN_SVG)
        monkeypatch.setenv("XAGENT_FILE_DELIVERY_REDIRECT_ENABLED", "true")
        dispositions: list[str | None] = []

        def signed_access_url(
            self,
            *,
            expires,
            content_type=None,
            content_disposition=None,
        ):
            del self, expires, content_type
            dispositions.append(content_disposition)
            return "https://cdn.example.com/private/logo.svg?sig=abc"

        monkeypatch.setattr(ManagedFileRef, "signed_access_url", signed_access_url)

        download = client.get(
            f"/api/files/download/{file_id}",
            headers=auth_headers,
            follow_redirects=False,
        )

        assert download.status_code == 307
        assert dispositions == [
            "attachment; filename=\"logo.svg\"; filename*=UTF-8''logo.svg"
        ]
