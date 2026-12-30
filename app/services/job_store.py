"""Async-safe job tracking store for Layer 4 render jobs.

Uses an in-memory dictionary behind an `asyncio.Lock` for clean local/single-worker
Render.com deployment. Replace `InMemoryJobStore` with Redis or Postgres for
multi-instance horizontal scaling.
"""

import asyncio
from datetime import datetime, timezone
from typing import Optional

from app.schemas.pipeline import (
    ContinuityBrief,
    ExtractedFrameInfo,
    JobStatus,
    JobStatusResponse,
    RenderEngine,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class InMemoryJobStore:
    """Thread/task-safe in-memory render job store."""

    def __init__(self, max_jobs: int = 500) -> None:
        self._jobs: dict[str, JobStatusResponse] = {}
        self._lock = asyncio.Lock()
        self._max_jobs = max_jobs

    async def create(
        self,
        *,
        job_id: str,
        session_id: str,
        scene_index: int,
        engine: RenderEngine,
        continuity_brief: Optional[ContinuityBrief],
        is_mock: bool,
    ) -> JobStatusResponse:
        now = _utc_now_iso()
        record = JobStatusResponse(
            job_id=job_id,
            session_id=session_id,
            scene_index=scene_index,
            engine=engine,
            status="queued",
            progress=0,
            message="Queued",
            continuity_brief=continuity_brief,
            is_mock=is_mock,
            created_at=now,
            updated_at=now,
        )
        async with self._lock:
            # Evict oldest completed/failed jobs if store exceeds bound
            if len(self._jobs) >= self._max_jobs:
                oldest_key = next(iter(self._jobs))
                self._jobs.pop(oldest_key, None)
            self._jobs[job_id] = record
        return record.model_copy(deep=True)

    async def get(self, job_id: str) -> Optional[JobStatusResponse]:
        async with self._lock:
            record = self._jobs.get(job_id)
            return record.model_copy(deep=True) if record else None

    async def update(
        self,
        job_id: str,
        *,
        status: Optional[JobStatus] = None,
        progress: Optional[int] = None,
        message: Optional[str] = None,
        video_url: Optional[str] = None,
        last_frame: Optional[ExtractedFrameInfo] = None,
        provider_job_id: Optional[str] = None,
        error: Optional[str] = None,
        is_mock: Optional[bool] = None,
    ) -> Optional[JobStatusResponse]:
        async with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None

            updates: dict[str, object] = {"updated_at": _utc_now_iso()}
            if status is not None:
                updates["status"] = status
            if progress is not None:
                updates["progress"] = max(0, min(100, progress))
            if message is not None:
                updates["message"] = message
            if video_url is not None:
                updates["video_url"] = video_url
            if last_frame is not None:
                updates["last_frame"] = last_frame
            if provider_job_id is not None:
                updates["provider_job_id"] = provider_job_id
            if error is not None:
                updates["error"] = error
            if is_mock is not None:
                updates["is_mock"] = is_mock

            updated = record.model_copy(update=updates)
            self._jobs[job_id] = updated
            return updated.model_copy(deep=True)
