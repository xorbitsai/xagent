"""Authentication dependency contract tests."""

import ast
import logging
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.exc import TimeoutError as SQLAlchemyTimeoutError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import QueuePool

from tests.web.auth_token_cases import (
    REJECTED_ACCESS_TOKEN_CASES,
    RejectedAccessTokenCase,
)
from tests.web.auth_token_cases import build_access_token as _access_token
from xagent.web import auth_dependencies, browser_idle
from xagent.web.app import global_exception_handler
from xagent.web.auth_dependencies import (
    get_current_user,
    get_current_user_optional,
    get_user_from_token,
    get_user_from_websocket_token,
)
from xagent.web.models.database import Base
from xagent.web.models.user import User


@pytest.fixture
def db_session() -> Session:
    """Provide a SQLite session with one matching user."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    session.add(
        User(
            id=1,
            username="existing-user",
            email="existing@example.com",
            password_hash="not-used-by-auth-dependencies",
        )
    )
    session.commit()
    session.info["user_query_count"] = 0

    def count_user_queries(*_args: object) -> None:
        session.info["user_query_count"] += 1

    event.listen(engine, "before_cursor_execute", count_user_queries)
    try:
        yield session
    finally:
        event.remove(engine, "before_cursor_execute", count_user_queries)
        session.close()
        Base.metadata.drop_all(engine)
        engine.dispose()


@pytest.mark.parametrize("case", REJECTED_ACCESS_TOKEN_CASES, ids=lambda case: case.id)
def test_access_token_rejection_matrix_preserves_required_http_contract(
    db_session: Session, case: RejectedAccessTokenCase
) -> None:
    """Required HTTP auth returns the generic credential rejection contract."""
    credentials = HTTPAuthorizationCredentials(
        scheme="Bearer", credentials=case.build_token()
    )

    with pytest.raises(HTTPException) as raised:
        get_current_user(credentials, db_session)

    assert raised.value.status_code == 401
    assert raised.value.detail == "Could not validate credentials"
    assert raised.value.headers == case.expected_headers


def test_rejected_access_token_details_do_not_reveal_the_failed_step(
    db_session: Session,
) -> None:
    """Every non-idle rejection reason shares one response body and status."""
    responses: dict[str, tuple[str, str]] = {}
    for case in REJECTED_ACCESS_TOKEN_CASES:
        credentials = HTTPAuthorizationCredentials(
            scheme="Bearer", credentials=case.build_token()
        )
        with pytest.raises(HTTPException) as raised:
            get_current_user(credentials, db_session)
        assert raised.value.status_code == 401
        responses[case.id] = (
            raised.value.detail,
            raised.value.headers["Error-Type"],
        )

    assert {detail for detail, _ in responses.values()} == {
        "Could not validate credentials"
    }
    assert {case_id: error_type for case_id, (_, error_type) in responses.items()} == {
        "expired": "TokenExpired",
        "invalid-signature": "InvalidToken",
        "wrong-type": "InvalidToken",
        "invalid-claims": "InvalidToken",
        "user-not-found": "InvalidToken",
    }


def _reject_through_entry_point(entry_point: str, token: str, db: Session) -> None:
    """Call one access-token entry point and assert its rejection contract."""
    credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)
    if entry_point == "required":
        with pytest.raises(HTTPException) as raised:
            get_current_user(credentials, db)
        assert raised.value.status_code == 401
    elif entry_point == "optional":
        assert get_current_user_optional(credentials, db) is None
    elif entry_point == "token":
        assert get_user_from_token(token, db) is None
    else:
        assert get_user_from_websocket_token(token, db) is None


@pytest.mark.parametrize("entry_point", ("required", "optional", "token", "websocket"))
@pytest.mark.parametrize("case", REJECTED_ACCESS_TOKEN_CASES, ids=lambda case: case.id)
def test_every_rejection_entry_point_logs_the_reason_without_the_credential(
    db_session: Session,
    case: RejectedAccessTokenCase,
    entry_point: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Each entry point logs the reason server-side, but never the token itself."""
    token = case.build_token()
    caplog.set_level(logging.INFO, logger=auth_dependencies.__name__)

    _reject_through_entry_point(entry_point, token, db_session)

    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == auth_dependencies.__name__
    ]
    assert messages == [f"Access token rejected: {case.expected_rejection_reason}"]
    assert token not in caplog.text


def test_idle_expired_rejection_keeps_its_response_and_is_logged(
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The idle policy keeps its distinct 401 while logging its own reason."""
    monkeypatch.setenv("XAGENT_BROWSER_IDLE_TIMEOUT_ENABLED", "true")
    sid = browser_idle.new_browser_session_id()
    browser_idle.add_browser_session(
        db_session,
        1,
        sid,
        now=datetime.now(timezone.utc) - timedelta(minutes=31),
    )
    db_session.commit()
    token = _access_token(sid=sid)
    credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)
    caplog.set_level(logging.INFO, logger=auth_dependencies.__name__)

    with pytest.raises(HTTPException) as raised:
        get_current_user(credentials, db_session)

    assert raised.value.status_code == 401
    assert raised.value.detail == "Session expired due to inactivity"
    assert raised.value.headers == {
        "WWW-Authenticate": "Bearer",
        "Error-Type": "SessionIdleExpired",
    }
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == auth_dependencies.__name__
    ]
    assert messages == ["Access token rejected: idle_expired"]
    assert token not in caplog.text


@pytest.mark.parametrize("case", REJECTED_ACCESS_TOKEN_CASES, ids=lambda case: case.id)
def test_optional_auth_rejects_every_credential_reason(
    db_session: Session, case: RejectedAccessTokenCase
) -> None:
    """Optional authentication suppresses every typed credential rejection."""
    credentials = HTTPAuthorizationCredentials(
        scheme="Bearer", credentials=case.build_token()
    )

    assert get_current_user_optional(credentials, db_session) is None


@pytest.mark.parametrize(
    ("claims", "remove_claims"),
    (
        ({}, ("sub",)),
        ({}, ("user_id",)),
        ({"user_id": None}, ()),
        ({"user_id": "1"}, ()),
        ({"user_id": True}, ()),
    ),
    ids=(
        "absent-sub",
        "absent-user-id",
        "null-user-id",
        "wrong-type-user-id",
        "bool-user-id",
    ),
)
def test_malformed_identity_claim_shapes_are_rejected_before_any_user_query(
    db_session: Session,
    claims: dict[str, object],
    remove_claims: tuple[str, ...],
) -> None:
    """Identity claims with non-bindable types stay credential rejections."""
    credentials = HTTPAuthorizationCredentials(
        scheme="Bearer",
        credentials=_access_token(remove_claims=remove_claims, **claims),
    )

    with pytest.raises(HTTPException) as raised:
        get_current_user(credentials, db_session)

    assert raised.value.status_code == 401
    assert raised.value.detail == "Could not validate credentials"
    assert raised.value.headers == {
        "WWW-Authenticate": "Bearer",
        "Error-Type": "InvalidToken",
    }
    assert db_session.info["user_query_count"] == 0


@pytest.mark.parametrize("sub", (None, 123, True), ids=("null", "integer", "boolean"))
def test_present_non_string_subject_preserves_invalid_token_http_contract(
    db_session: Session, sub: object
) -> None:
    credentials = HTTPAuthorizationCredentials(
        scheme="Bearer", credentials=_access_token(sub=sub)
    )

    with pytest.raises(HTTPException) as raised:
        get_current_user(credentials, db_session)

    assert raised.value.status_code == 401
    assert raised.value.detail == "Could not validate credentials"
    assert raised.value.headers == {
        "WWW-Authenticate": "Bearer",
        "Error-Type": "InvalidToken",
    }
    assert db_session.info["user_query_count"] == 0


@pytest.mark.parametrize("claim", ("exp", "nbf", "iat"))
@pytest.mark.parametrize(
    "value",
    ([], {}, None, float("inf"), float("-inf")),
    ids=("list", "dict", "null", "positive-infinity", "negative-infinity"),
)
def test_malformed_temporal_claims_are_rejected_before_any_user_query(
    db_session: Session, claim: str, value: object
) -> None:
    """Dependency conversion failures in signed temporal claims are credentials."""
    token = _access_token(**{claim: value})
    credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)

    with pytest.raises(HTTPException) as raised:
        get_current_user(credentials, db_session)

    assert raised.value.status_code == 401
    assert raised.value.detail == "Could not validate credentials"
    assert raised.value.headers == {
        "WWW-Authenticate": "Bearer",
        "Error-Type": "InvalidToken",
    }
    assert db_session.info["user_query_count"] == 0


def test_bad_signature_with_malformed_expiry_is_invalid_token(db_session):
    token = auth_dependencies.jwt.encode(
        {"sub": "existing-user", "user_id": 1, "type": "access", "exp": None},
        "wrong-signing-secret-with-at-least-32-bytes",
        algorithm="HS256",
    )
    credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)
    with pytest.raises(HTTPException) as raised:
        get_current_user(credentials, db_session)
    assert raised.value.detail == "Could not validate credentials"
    assert raised.value.headers["Error-Type"] == "InvalidToken"
    assert db_session.info["user_query_count"] == 0


def test_unrelated_jwt_error_context_cannot_change_rejection(db_session, monkeypatch):
    try:
        raise TypeError("unrelated internal conversion")
    except TypeError:
        error = auth_dependencies.jwt.JWTError("invalid token")
        try:
            raise error from None
        except auth_dependencies.jwt.JWTError:
            pass
    assert isinstance(error.__context__, TypeError)

    def reject(*args, **kwargs):
        raise error

    monkeypatch.setattr(auth_dependencies.jwt, "decode", reject)
    token = _access_token()
    with pytest.raises(HTTPException) as raised:
        get_current_user(
            HTTPAuthorizationCredentials(scheme="Bearer", credentials=token), db_session
        )
    assert raised.value.detail == "Could not validate credentials"
    assert raised.value.headers["Error-Type"] == "InvalidToken"
    assert db_session.info["user_query_count"] == 0


@pytest.mark.parametrize(
    "claims",
    (
        {"iat": [], "exp": float("inf")},
        {"iat": float("inf"), "exp": []},
    ),
    ids=("type-error-before-overflow-error", "overflow-error-before-type-error"),
)
def test_mixed_malformed_temporal_claims_are_rejected_before_any_user_query(
    db_session: Session, claims: dict[str, object]
) -> None:
    """A later mixed temporal claim cannot defeat the original error proof."""
    token = _access_token(**claims)
    credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)

    with pytest.raises(HTTPException) as raised:
        get_current_user(credentials, db_session)

    assert raised.value.status_code == 401
    assert raised.value.detail == "Could not validate credentials"
    assert raised.value.headers == {
        "WWW-Authenticate": "Bearer",
        "Error-Type": "InvalidToken",
    }
    assert db_session.info["user_query_count"] == 0


@pytest.mark.parametrize(
    "claims",
    (
        {"iat": [], "exp": "not-a-number"},
        {"iat": float("inf"), "exp": "not-a-number"},
    ),
    ids=("type-error-before-value-error", "overflow-error-before-value-error"),
)
def test_mixed_temporal_claims_preserve_original_error_proof_after_value_error(
    db_session: Session, claims: dict[str, object]
) -> None:
    """A dependency-handled temporal ValueError cannot replace the original error."""
    token = _access_token(**claims)
    credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)

    with pytest.raises(HTTPException) as raised:
        get_current_user(credentials, db_session)

    assert raised.value.status_code == 401
    assert raised.value.detail == "Could not validate credentials"
    assert raised.value.headers == {
        "WWW-Authenticate": "Bearer",
        "Error-Type": "InvalidToken",
    }
    assert db_session.info["user_query_count"] == 0


@pytest.mark.parametrize("claim", ("exp", "nbf", "iat"))
def test_numeric_temporal_claims_keep_the_library_accepted_behavior(
    db_session: Session, claim: str
) -> None:
    """Integer NumericDate values continue through verified token validation."""
    now = int(datetime.now(timezone.utc).timestamp())
    value = now + 300 if claim == "exp" else now - 300
    token = _access_token(**{claim: value})
    credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)

    user = get_current_user(credentials, db_session)

    assert user.username == "existing-user"
    assert db_session.info["user_query_count"] == 1


@pytest.mark.parametrize(
    ("username", "user_id"),
    (
        ("", 0),
        ("long-" * 20, -1),
        ("sqlite\x00nul", 2**31),
        ("中文-😀", 2**63 - 1),
        ("signed-64-minimum", -(2**63)),
    ),
    ids=("empty", "long", "nul", "unicode-and-signed-64-max", "signed-64-min"),
)
def test_sqlite_bindable_claims_reach_matching_persisted_users(
    db_session: Session, username: str, user_id: int
) -> None:
    """SQLite-compatible claims preserve real persisted user identities."""
    db_session.add(
        User(
            id=user_id,
            username=username,
            email=f"sqlite-{user_id}@example.com",
            password_hash="not-used-by-auth-dependencies",
        )
    )
    db_session.commit()
    db_session.info["user_query_count"] = 0
    token = _access_token(sub=username, user_id=user_id)
    credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)

    user = get_current_user(credentials, db_session)

    assert user.id == user_id
    assert user.username == username
    assert db_session.info["user_query_count"] == 1


@pytest.mark.parametrize(
    "claims",
    (
        {"user_id": 2**63},
        {"user_id": -(2**63) - 1},
        {"sub": "\ud800"},
    ),
    ids=("above-signed-64", "below-signed-64", "lone-surrogate"),
)
def test_sqlite_unbindable_claims_are_rejected_without_a_user_query(
    db_session: Session, claims: dict[str, object]
) -> None:
    """SQLite claim values outside the driver's bindability contract are rejected."""
    token = _access_token(**claims)
    credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)

    with pytest.raises(HTTPException) as raised:
        get_current_user(credentials, db_session)

    assert raised.value.detail == "Could not validate credentials"
    assert db_session.info["user_query_count"] == 0


class _DialectSession:
    """A query-counting Session shape with an already-bound dialect."""

    def __init__(self, dialect_name: str, user: User | None = None) -> None:
        self._bind = SimpleNamespace(dialect=SimpleNamespace(name=dialect_name))
        self._user = user
        self.bind_count = 0
        self.query_count = 0

    def get_bind(self) -> SimpleNamespace:
        self.bind_count += 1
        return self._bind

    def query(self, _model: type[User]) -> "_DialectSession":
        self.query_count += 1
        return self

    def filter(self, *_conditions: object) -> "_DialectSession":
        return self

    def first(self) -> User | None:
        return self._user


def test_wrong_type_user_id_is_rejected_before_reading_database_binding() -> None:
    db = _DialectSession("sqlite")
    credentials = HTTPAuthorizationCredentials(
        scheme="Bearer", credentials=_access_token(user_id="1")
    )

    with pytest.raises(HTTPException):
        get_current_user(credentials, db)  # type: ignore[arg-type]

    assert db.bind_count == 0
    assert db.query_count == 0


@pytest.mark.parametrize(
    "claims",
    (
        {"user_id": 2**31},
        {"user_id": -(2**31) - 1},
        {"sub": "postgresql\x00nul"},
        {"sub": "\udfff"},
    ),
    ids=("above-signed-32", "below-signed-32", "nul", "lone-surrogate"),
)
def test_postgresql_unbindable_claims_are_rejected_without_a_user_query(
    claims: dict[str, object],
) -> None:
    """PostgreSQL-specific unbindable claims do not enter the User query."""
    db = _DialectSession("postgresql")
    token = _access_token(**claims)
    credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)

    with pytest.raises(HTTPException) as raised:
        get_current_user(credentials, db)  # type: ignore[arg-type]

    assert raised.value.detail == "Could not validate credentials"
    assert db.query_count == 0


@pytest.mark.parametrize("username", ("", "long-" * 20))
def test_postgresql_empty_and_long_claims_remain_queryable(username: str) -> None:
    """PostgreSQL does not impose unsupported empty or length claim rules."""
    expected = User(
        id=2**31 - 1,
        username=username,
        email="postgresql@example.com",
        password_hash="not-used-by-auth-dependencies",
    )
    db = _DialectSession("postgresql", expected)
    token = _access_token(sub=username, user_id=2**31 - 1)
    credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)

    assert get_current_user(credentials, db) is expected  # type: ignore[arg-type]
    assert db.query_count == 1


def test_unrecognized_dialect_runs_the_query_and_propagates_backend_failure() -> None:
    """Unknown dialects retain operational behavior instead of invented limits."""
    original = RuntimeError("backend-specific failure")

    class FailingDialectSession(_DialectSession):
        def query(self, _model: type[User]) -> "_DialectSession":
            self.query_count += 1
            raise original

    db = FailingDialectSession("unrecognized")
    token = _access_token(sub="\x00still-queryable", user_id=2**63)
    credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)

    with pytest.raises(RuntimeError) as raised:
        get_current_user(credentials, db)  # type: ignore[arg-type]

    assert raised.value is original
    assert db.query_count == 1


@pytest.mark.parametrize(
    "adapter",
    (
        lambda credentials, db: get_current_user(credentials, db),
        lambda credentials, db: get_current_user_optional(credentials, db),
        lambda credentials, db: get_user_from_token(credentials.credentials, db),
        lambda credentials, db: get_user_from_websocket_token(
            credentials.credentials, db
        ),
    ),
    ids=("required", "optional", "token", "websocket-token-alias"),
)
def test_auth_adapters_propagate_database_pool_timeout_by_identity(
    adapter: object,
) -> None:
    """Operational database failures never become an authentication absence."""
    original = SQLAlchemyTimeoutError("auth pool timeout", None, None)

    class TimeoutSession(_DialectSession):
        def query(self, _model: type[User]) -> "_DialectSession":
            self.query_count += 1
            raise original

    db = TimeoutSession("sqlite")
    credentials = HTTPAuthorizationCredentials(
        scheme="Bearer", credentials=_access_token()
    )

    with pytest.raises(SQLAlchemyTimeoutError) as raised:
        adapter(credentials, db)  # type: ignore[operator,arg-type]

    assert raised.value is original
    assert db.query_count == 1


def test_token_adapter_propagates_real_queue_pool_checkout_timeout() -> None:
    """A real exhausted pool stays on the operational exception channel."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=QueuePool,
        pool_size=1,
        max_overflow=0,
        pool_timeout=0.01,
    )
    held_connection = engine.connect()
    session = sessionmaker(bind=engine)()
    try:
        with pytest.raises(SQLAlchemyTimeoutError):
            get_user_from_token(_access_token(), session)
    finally:
        session.close()
        held_connection.close()
        engine.dispose()


def test_optional_direct_none_returns_none(db_session: Session) -> None:
    """The optional helper preserves its direct no-credential contract."""
    assert get_current_user_optional(None, db_session) is None


@pytest.mark.parametrize(
    ("dependency_kind", "credential_kind", "expected_status"),
    (
        ("required", "missing", (401, 403)),
        ("required", "empty-bearer", (401, 403)),
        ("required", "basic", (401, 403)),
        ("optional", "missing", (200,)),
        ("optional", "empty-bearer", (200,)),
        ("optional", "basic", (200,)),
        ("required", "valid", (500,)),
        ("optional", "valid", (500,)),
    ),
)
def test_fastapi_auth_dependencies_preserve_framework_rejection_and_safe_pool_failure(
    dependency_kind: str,
    credential_kind: str,
    expected_status: tuple[int, ...],
) -> None:
    driver_message = "database pool driver detail"

    class TimeoutSession(_DialectSession):
        def query(self, _model: type[User]) -> "_DialectSession":
            self.query_count += 1
            raise SQLAlchemyTimeoutError(driver_message, None, None)

    app = FastAPI()
    app.add_exception_handler(Exception, global_exception_handler)

    @app.get("/optional")
    def optional_endpoint(
        user: User | None = Depends(get_current_user_optional),
    ) -> dict[str, int | None]:
        return {"user_id": user.id if user is not None else None}

    @app.get("/required")
    def required_endpoint(user: User = Depends(get_current_user)) -> dict[str, int]:
        return {"user_id": user.id}

    app.dependency_overrides[auth_dependencies.get_db] = lambda: TimeoutSession(
        "sqlite"
    )

    headers = {
        "missing": {},
        "empty-bearer": {"Authorization": "Bearer "},
        "basic": {"Authorization": "Basic abc"},
        "valid": {"Authorization": f"Bearer {_access_token()}"},
    }[credential_kind]
    path = f"/{dependency_kind}"
    response = TestClient(app, raise_server_exceptions=False).get(path, headers=headers)

    assert response.status_code in expected_status
    if dependency_kind == "optional" and credential_kind != "valid":
        assert response.json() == {"user_id": None}
    if credential_kind == "valid":
        assert driver_message not in response.text
        assert "Traceback" not in response.text


@pytest.mark.parametrize("helper", (get_user_from_token, get_user_from_websocket_token))
@pytest.mark.parametrize("token", ("", "not-a-jwt"), ids=("empty", "garbage"))
def test_direct_token_helpers_reject_malformed_input_without_query(
    db_session: Session, helper: object, token: str
) -> None:
    assert helper(token, db_session) is None  # type: ignore[operator]
    assert db_session.info["user_query_count"] == 0


@pytest.mark.parametrize(
    "adapter",
    (
        lambda credentials, db: get_current_user(credentials, db),
        lambda credentials, db: get_current_user_optional(credentials, db),
        lambda credentials, db: get_user_from_token(
            f"Bearer {credentials.credentials}", db
        ),
        lambda credentials, db: get_user_from_websocket_token(
            credentials.credentials, db
        ),
    ),
    ids=("required", "optional", "token-bearer-prefix", "websocket-token-alias"),
)
def test_valid_access_token_returns_matching_user_across_adapters(
    db_session: Session, adapter: object
) -> None:
    """All public access-token adapters share the same successful resolution."""
    credentials = HTTPAuthorizationCredentials(
        scheme="Bearer", credentials=_access_token()
    )

    user = adapter(credentials, db_session)  # type: ignore[operator]

    assert user is not None
    assert user.id == 1
    assert user.username == "existing-user"


@pytest.mark.parametrize("epoch", [None, "", 123, [], {}, "old", "é", "\ud800"])
def test_invalid_session_epoch_is_a_credential_rejection(db_session, epoch):
    user = db_session.get(User, 1)
    user.session_epoch = "current-session-generation"
    db_session.commit()
    token = _access_token(session_epoch=epoch)
    credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)

    with pytest.raises(HTTPException) as raised:
        get_current_user(credentials, db_session)
    assert raised.value.status_code == 401
    assert get_current_user_optional(credentials, db_session) is None
    assert get_user_from_token(token, db_session) is None
    assert get_user_from_websocket_token(token, db_session) is None


def test_revoked_session_keeps_the_generic_401_and_logs_session_revoked(
    db_session: Session, caplog: pytest.LogCaptureFixture
) -> None:
    """A rotated session epoch is indistinguishable on HTTP, logged apart."""
    user = db_session.get(User, 1)
    user.session_epoch = "rotated-session-generation"
    db_session.commit()
    token = _access_token(session_epoch="previous-session-generation")
    credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)
    caplog.set_level(logging.INFO, logger=auth_dependencies.__name__)

    with pytest.raises(HTTPException) as raised:
        get_current_user(credentials, db_session)

    assert raised.value.status_code == 401
    assert raised.value.detail == "Could not validate credentials"
    assert raised.value.headers == {
        "WWW-Authenticate": "Bearer",
        "Error-Type": "InvalidToken",
    }
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == auth_dependencies.__name__
    ]
    assert messages == ["Access token rejected: session_revoked"]
    assert token not in caplog.text


def test_current_session_epoch_authenticates(db_session):
    user = db_session.get(User, 1)
    user.session_epoch = "current-session-generation"
    db_session.commit()
    assert (
        get_user_from_token(_access_token(session_epoch=user.session_epoch), db_session)
        is user
    )


def test_invalid_claims_read_the_bound_dialect_without_pool_checkout() -> None:
    """Pre-query rejection inspects Session binding without acquiring a connection."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=QueuePool,
        pool_size=1,
        max_overflow=0,
        pool_timeout=0.01,
    )
    held_connection = engine.connect()
    session = sessionmaker(bind=engine)()
    credentials = HTTPAuthorizationCredentials(
        scheme="Bearer", credentials=_access_token(user_id=2**63)
    )
    try:
        with pytest.raises(HTTPException) as raised:
            get_current_user(credentials, session)
    finally:
        session.close()
        held_connection.close()
        engine.dispose()

    assert raised.value.detail == "Could not validate credentials"


def test_auth_consumer_topology_is_closed_across_source_tree() -> None:
    """Authentication consumers stay within the reviewed ownership topology."""
    tracked = {
        "_authenticate_access_token",
        "_load_websocket_principal_sync",
        "_resolve_access_token_user",
        "get_current_user",
        "get_current_user_optional",
        "get_user_from_token",
        "get_user_from_websocket_token",
        "get_authenticated_user",
    }
    auth_file = "web/auth_dependencies.py"
    websocket_file = "web/api/websocket.py"
    rejected = ("_AccessTokenRejected",)
    terminated = ("_WebSocketAuthenticationTerminated",)
    expected = (
        (auth_file, "get_current_user", "_resolve_access_token_user", rejected),
        (
            auth_file,
            "get_current_user_optional",
            "_resolve_access_token_user",
            rejected,
        ),
        (auth_file, "get_user_from_token", "_resolve_access_token_user", rejected),
        (
            auth_file,
            "_resolve_access_token_user",
            "_authenticate_access_token",
            rejected,
        ),
        (
            auth_file,
            "get_user_from_websocket_token",
            "_resolve_access_token_user",
            rejected,
        ),
        (
            "web/api/websocket_auth.py",
            "_load_websocket_principal_sync",
            "get_user_from_websocket_token",
            # Browser idle rejection closes an open socket with its own code.
            ("WebSocketSessionIdleRejected",),
        ),
        (
            websocket_file,
            "websocket_chat_endpoint",
            "get_authenticated_user",
            terminated,
        ),
        (
            websocket_file,
            "websocket_builder_chat_endpoint",
            "get_authenticated_user",
            terminated,
        ),
        (
            websocket_file,
            "websocket_build_preview_endpoint",
            "get_authenticated_user",
            terminated,
        ),
        (
            "web/api/progress_ws.py",
            "progress_websocket_endpoint",
            "get_authenticated_user",
            terminated,
        ),
        (
            "web/api/speech.py",
            "stream_duplex",
            "get_authenticated_user",
            terminated,
        ),
        (
            "web/api/speech.py",
            "stream_asr",
            "get_authenticated_user",
            terminated,
        ),
        (
            "web/api/files.py",
            "_user_from_bearer_or_stream_ticket",
            "get_current_user",
            (),
        ),
        (
            "web/api/files.py",
            "_public_file_credential",
            "get_current_user",
            (),
        ),
        ("web/api/auth.py", "_generic_oauth_login", "get_user_from_token", ()),
        (
            "web/api/websocket_auth.py",
            "revalidate_websocket_session.guarded.monitor",
            "_load_websocket_principal_sync",
            ("OperationalError", "SQLAlchemyTimeoutError", "Exception"),
        ),
        (
            "web/api/websocket_auth.py",
            "get_authenticated_user",
            "_load_websocket_principal_sync",
            ("Exception",),
        ),
        (
            websocket_file,
            "websocket_chat_endpoint",
            "get_authenticated_user",
            (
                "WebSocketDisconnect",
                "_WebSocketAuthenticationTerminated",
                "DurableObjectIntegrityError",
                "DurableStorageOperationError",
                "ConnectionError",
                "RuntimeError",
                "Exception",
            ),
        ),
        *(
            (
                websocket_file,
                endpoint,
                "get_authenticated_user",
                (
                    "WebSocketDisconnect",
                    "_WebSocketAuthenticationTerminated",
                    "ConnectionError",
                    "RuntimeError",
                    "Exception",
                ),
            )
            for endpoint in (
                "websocket_builder_chat_endpoint",
                "websocket_build_preview_endpoint",
            )
        ),
        (
            "web/api/progress_ws.py",
            "progress_websocket_endpoint",
            "get_authenticated_user",
            ("WebSocketDisconnect", "_WebSocketAuthenticationTerminated", "Exception"),
        ),
        # run_asr_stream handles what this call raises; that mapping is covered
        # by the parametrized tests in tests/web/api/test_speech_stream_runners.py.
        (
            "web/api/speech.py",
            "stream_asr.prepare",
            "get_authenticated_user",
            (),
        ),
    )
    modules = {"xagent.web.auth_dependencies", "xagent.web.api.websocket_auth"}
    source_root = Path(auth_dependencies.__file__).parents[1]
    actual: Counter[tuple[str, str, str, tuple[str, ...]]] = Counter()
    lines: dict[tuple[str, str, str, tuple[str, ...]], list[int]] = {}
    escapes: list[tuple[tuple[str, str, str, tuple[str, ...]], int]] = []

    def handler_names(node: ast.expr | None) -> tuple[str, ...]:
        if node is None:
            return ("<bare>",)
        if isinstance(node, ast.Tuple):
            return tuple(name for item in node.elts for name in handler_names(item))
        return (node.id if isinstance(node, ast.Name) else node.attr,)

    def module_path(node: ast.expr, bases: dict[str, str]) -> str | None:
        if isinstance(node, ast.Name):
            return bases.get(node.id)
        if isinstance(node, ast.Attribute):
            base = module_path(node.value, bases)
            return f"{base}.{node.attr}" if base else None
        return None

    for source_path in source_root.rglob("*.py"):
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        parents = {
            child: parent
            for parent in ast.walk(tree)
            for child in ast.iter_child_nodes(parent)
        }
        relative_path = source_path.relative_to(source_root).as_posix()
        names = {
            node.name
            for node in tree.body
            if relative_path
            in {"web/auth_dependencies.py", "web/api/websocket_auth.py"}
            and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in tracked
        }
        bases: dict[str, str] = {}
        for node in ast.walk(tree):
            if node in tree.body:
                continue
            if isinstance(node, ast.ImportFrom):
                leaf = (node.module or "").rsplit(".", 1)[-1]
                for alias in node.names:
                    tracked_symbol = (
                        leaf in {"auth_dependencies", "websocket_auth"}
                        and alias.name in tracked
                    )
                    tracked_module = alias.name in {
                        "auth_dependencies",
                        "websocket_auth",
                    } and (
                        node.level > 0
                        or node.module in {"xagent.web", "xagent.web.api"}
                    )
                    if tracked_symbol or tracked_module:
                        escapes.append(
                            (
                                (
                                    relative_path,
                                    "<local import>",
                                    alias.name,
                                    (),
                                ),
                                alias.lineno,
                            )
                        )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in modules:
                        escapes.append(
                            (
                                (
                                    relative_path,
                                    "<local import>",
                                    alias.name,
                                    (),
                                ),
                                alias.lineno,
                            )
                        )
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                leaf = (node.module or "").rsplit(".", 1)[-1]
                for alias in node.names:
                    if (
                        leaf in {"auth_dependencies", "websocket_auth"}
                        and alias.name in tracked
                    ):
                        if alias.asname:
                            escapes.append(
                                (
                                    (relative_path, "<module>", alias.name, ()),
                                    alias.lineno,
                                )
                            )
                        else:
                            names.add(alias.name)
                    if node.level > 0 and alias.name in {
                        "auth_dependencies",
                        "websocket_auth",
                    }:
                        if alias.asname:
                            escapes.append(
                                (
                                    (relative_path, "<module>", alias.name, ()),
                                    alias.lineno,
                                )
                            )
                        else:
                            bases[alias.name] = (
                                "xagent.web.auth_dependencies"
                                if alias.name == "auth_dependencies"
                                else "xagent.web.api.websocket_auth"
                            )
                    elif node.module in {
                        "xagent.web",
                        "xagent.web.api",
                    } and alias.name in {"auth_dependencies", "websocket_auth"}:
                        bases[alias.asname or alias.name] = (
                            f"{node.module}.{alias.name}"
                        )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in modules:
                        bases[alias.asname or alias.name.split(".")[0]] = (
                            alias.name if alias.asname else alias.name.split(".")[0]
                        )

        for node in ast.walk(tree):
            callee = (
                node.id if isinstance(node, ast.Name) and node.id in names else None
            )
            if (
                isinstance(node, ast.Attribute)
                and module_path(node.value, bases) in modules
                and node.attr in tracked
            ):
                callee = node.attr
            if callee is None:
                continue
            chain = [node]
            while parent := parents.get(chain[-1]):
                chain.append(parent)
            scope = (
                ".".join(
                    ancestor.name
                    for ancestor in reversed(chain)
                    if isinstance(
                        ancestor, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                    )
                )
                or "<module>"
            )
            catch_policy = ()
            for child, ancestor in zip(chain, chain[1:]):
                if (
                    isinstance(ancestor, (ast.Try, ast.TryStar))
                    and child in ancestor.body
                ):
                    catch_policy = tuple(
                        name
                        for handler in ancestor.handlers
                        for name in handler_names(handler.type)
                    )
                    break
            fact = (relative_path, scope, callee, catch_policy)
            parent = parents.get(node)
            safe_depends = (
                callee == "get_current_user"
                and isinstance(parent, ast.Call)
                and isinstance(parent.func, ast.Name)
                and parent.func.id == "Depends"
                and bool(parent.args)
                and parent.args[0] is node
            )
            if safe_depends:
                continue
            if isinstance(parent, ast.Call) and parent.func is node:
                actual[fact] += 1
                lines.setdefault(fact, []).append(node.lineno)
            else:
                escapes.append((fact, node.lineno))

    assert not escapes, f"unreviewed first-class callable escapes: {escapes}"
    assert actual == Counter(expected), (
        "authentication consumer facts differ: "
        f"actual={actual}; expected={Counter(expected)}; lines={lines}"
    )
