from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.sql import func

from .database import Base


class KBWebRecrawlSchedule(Base):  # type: ignore
    """Replay settings of one knowledge base's latest successful website import.

    At most one row per collection name. The parameter columns come from the
    latest manual website import; the schedule columns are owned by the
    settings endpoint and the scan, so each writer touches its own columns.
    ``storage_user_id`` names the account the parameters were recorded for: a
    row whose account differs from the one currently resolved for the
    collection does not count.
    """

    __tablename__ = "kb_web_recrawl_schedules"
    __table_args__ = (
        UniqueConstraint("collection", name="uq_kb_web_recrawl_schedules_collection"),
        Index("ix_kb_web_recrawl_schedules_due", "frequency", "next_run_at"),
    )

    id = Column(Integer, primary_key=True, index=True)
    collection = Column(String(255), nullable=False)
    storage_user_id = Column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    frequency = Column(String(16), nullable=False, default="off")
    # The user whose edit access, quota and job ownership a scheduled run
    # uses. NULL once that user is deleted: the row and its recorded import
    # stay, and the scan turns the schedule off as lost access.
    enabled_by_user_id = Column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    start_url = Column(Text, nullable=True)
    crawl_config = Column(JSON, nullable=False)
    ingestion_config = Column(JSON, nullable=False)
    source_job_id = Column(
        String(36), ForeignKey("background_jobs.id", ondelete="SET NULL"), nullable=True
    )
    next_run_at = Column(DateTime(timezone=True), nullable=True)
    last_job_id = Column(
        String(36), ForeignKey("background_jobs.id", ondelete="SET NULL"), nullable=True
    )
    disabled_reason = Column(String(64), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    def __repr__(self) -> str:
        return (
            f"<KBWebRecrawlSchedule(collection={self.collection!r}, "
            f"frequency={self.frequency!r})>"
        )
