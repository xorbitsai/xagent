"""How long each executed tool call took.

One row per tool call that actually ran and finished. Percentiles and success
rates per tool are computed from these rows. There are no columns for
arguments, results, error text, user or team.

``task_id`` names the task the call ran for, so a row lives no longer than that
task's execution records. The one exception is a rolling upgrade: a delete run
by a release that does not know the column misses these rows, and they stay
until the 30-day retention expires them. A row without a ``task_id`` (written
before the column existed, or by a release that does not know it) is deleted by
the next successful prune.

The column is deliberately not a foreign key: on PostgreSQL a foreign key makes
the upgrade and the writer take the table and ``tasks`` locks in opposite
orders, which can deadlock. Every path that deletes all of a task's
``trace_events`` therefore deletes its rows here too, and a new such path must
do the same, or the rows stay until the retention expires them.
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
    # Nullable so a release that does not write it can still insert rows.
    task_id = Column(Integer, nullable=True, index=True)
