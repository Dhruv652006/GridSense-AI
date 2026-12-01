"""Asynchronous background job runner persisted to the database."""

from __future__ import annotations

import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional

from sqlalchemy.orm import Session, sessionmaker

from backend.core.config import settings
from backend.core.logging import logger
from backend.db.models import BackgroundJob
from backend.db.session import SessionLocal, db_session_scope


class JobManager:
    """Thread-pool job runner with DB-persisted progress and non-blocking submission."""

    def __init__(self, max_workers: int = settings.max_worker_threads) -> None:
        self._max_workers = max_workers
        self._db_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="gs-job")

    def ensure_started(self) -> None:
        if getattr(self._executor, "_shutdown", False):
            self._executor = ThreadPoolExecutor(
                max_workers=self._max_workers, thread_name_prefix="gs-job"
            )

    def create_job(
        self,
        db: Session,
        job_type: str,
        dataset_id: Optional[int] = None,
        stage: str = "Queued",
    ) -> BackgroundJob:
        job_id = f"{job_type}-{uuid.uuid4().hex[:12]}"
        now = datetime.now(timezone.utc)
        job = BackgroundJob(
            job_id=job_id,
            dataset_id=dataset_id,
            job_type=job_type,
            status="PENDING",
            progress_pct=0,
            stage=stage,
            created_at=now,
            updated_at=now,
        )
        db.add(job)
        db.commit()
        db.refresh(job)
        return job

    def update_progress(
        self,
        session_factory: sessionmaker,
        job_id: str,
        progress_pct: int,
        stage: str,
        status: str = "RUNNING",
    ) -> None:
        with self._db_lock:
            with db_session_scope(session_factory) as db:
                job = db.get(BackgroundJob, job_id)
                if job is not None:
                    job.status = status
                    job.progress_pct = max(0, min(100, int(progress_pct)))
                    job.stage = stage
                    job.updated_at = datetime.now(timezone.utc)

    def submit(
        self,
        db: Session,
        job_type: str,
        dataset_id: Optional[int],
        worker_fn: Callable[[Session, Callable[[int, str], None]], Dict[str, Any]],
        session_factory: Optional[sessionmaker] = None,
    ) -> BackgroundJob:
        factory = session_factory or SessionLocal
        job = self.create_job(db=db, job_type=job_type, dataset_id=dataset_id)
        job_id = job.job_id

        def _runner() -> None:
            def _progress(pct: int, stage: str) -> None:
                self.update_progress(factory, job_id, pct, stage, status="RUNNING")

            _progress(5, "Starting background task")
            try:
                with db_session_scope(factory) as worker_db:
                    result = worker_fn(worker_db, _progress)
                safe_result = json.loads(json.dumps(result, default=str))
                with self._db_lock:
                    with db_session_scope(factory) as finish_db:
                        db_job = finish_db.get(BackgroundJob, job_id)
                        if db_job is not None:
                            db_job.status = "COMPLETED"
                            db_job.progress_pct = 100
                            db_job.stage = "Completed"
                            db_job.result_json = safe_result
                            db_job.updated_at = datetime.now(timezone.utc)
                logger.info(
                    "Background job completed",
                    extra={"job_id": job_id, "dataset_id": dataset_id},
                )
            except Exception as exc:
                logger.exception(
                    "Background job failed: %s",
                    exc,
                    extra={"job_id": job_id, "dataset_id": dataset_id},
                )
                with db_session_scope(factory) as err_db:
                    db_job = err_db.get(BackgroundJob, job_id)
                    if db_job is not None:
                        db_job.status = "FAILED"
                        db_job.stage = "Failed"
                        db_job.error_message = str(exc)
                        db_job.updated_at = datetime.now(timezone.utc)

        self.ensure_started()
        self._executor.submit(_runner)
        return job

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True)


job_manager = JobManager()
