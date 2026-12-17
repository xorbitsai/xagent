"""How long each executed tool call took.

One row per tool call that actually ran and finished. Percentiles and success
rates per tool are computed from these rows. There are no columns for
arguments, results, error text, user, team or task.
"""

from sqlalchemy import BigInteger, Boolean, Column, DateTime, Index, Integer, String

from .database import Base


class ToolCallDuration(Base):  # type: ignore
    __tablename__ = "tool_call_durations"
    __table_args__ = (
        # Both the statistics window and the expiry of old rows filter by
        # ``finished_at``.
        Index(
            "ix_tool_call_durations_finished_at_tool_name", "finished_at", "tool_name"
        ),
    )

    # SQLite assigns row ids only to a column declared INTEGER.
    id = Column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True)
    # The name the model called, which is how callers look a tool up.
    tool_name = Column(String(255), nullable=False)
    duration_ms = Column(Integer, nullable=False)
    success = Column(Boolean, nullable=False)
    finished_at = Column(DateTime(timezone=True), nullable=False)
