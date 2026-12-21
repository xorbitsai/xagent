"""Celery entrypoint for community deployment reporting."""

from ...config import get_celery_enabled
from ..services.community_telemetry import report_once
from .celery_app import COMMUNITY_TELEMETRY_TASK, celery_app


@celery_app.task(name=COMMUNITY_TELEMETRY_TASK, ignore_result=True, acks_late=False)
def report() -> None:
    # Old queued jobs respect both the Celery switch and the reporter settings.
    if get_celery_enabled():
        report_once()
