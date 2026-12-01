"""Background job status polling endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.core.security import get_current_user
from backend.db.models import BackgroundJob
from backend.db.session import get_db
from backend.schemas.common import JobStatusResponse

router = APIRouter(prefix="/api/v1/jobs", tags=["Jobs"], dependencies=[Depends(get_current_user)])


@router.get("/{job_id}", response_model=JobStatusResponse)
def get_job_status(job_id: str, db: Session = Depends(get_db)) -> JobStatusResponse:
    job = db.get(BackgroundJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return JobStatusResponse(
        job_id=job.job_id,
        dataset_id=job.dataset_id,
        job_type=job.job_type,
        status=job.status,
        progress_pct=job.progress_pct,
        stage=job.stage,
        result=job.result_json,
        error=job.error_message,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )
