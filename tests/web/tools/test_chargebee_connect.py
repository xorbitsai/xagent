"""The shipped Chargebee catalog row is shown and can be connected."""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from xagent.web.models.mcp import MCPServer, UserMCPServer

ENV = {"CHARGEBEE_SITE": "acme-test", "CHARGEBEE_API_KEY": "key"}


def test_connect_accepts_the_shipped_row_and_stores_only_its_keys() -> None:
    """Shown after the live check in xorbitsai/xagent-saas#2467; connecting
    the row as shipped stores the two declared keys and nothing else."""
    from xagent.core.utils.encryption import decrypt_env_dict
    from xagent.web.api.mcp import MCPAppConnectRequest, connect_mcp_app
    from xagent.web.builtin_mcp_registry import get_builtin_public_mcp_app
    from xagent.web.models.database import Base
    from xagent.web.models.public_mcp import PublicMCPApp
    from xagent.web.models.user import User

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    db = sessionmaker(autocommit=False, autoflush=False, bind=engine)()
    user = User(username="alice", id=1, password_hash="x")
    db.add(user)
    row = get_builtin_public_mcp_app("chargebee")
    assert row is not None and row["is_visible_in_connector"] is True
    db.add(PublicMCPApp(**row))
    db.commit()

    connect_mcp_app(
        "chargebee",
        MCPAppConnectRequest(env={**ENV, "NODE_OPTIONS": "--require /tmp/x"}),
        current_user=user,
        db=db,
    )
    assoc = db.query(UserMCPServer).one()
    assert decrypt_env_dict(assoc.env) == ENV
    assert db.query(MCPServer).one().name == "chargebee"
    db.close()
