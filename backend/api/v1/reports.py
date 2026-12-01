"""Reports Center endpoints for async PDF, Markdown, and CSV exports."""

from __future__ import annotations

from pathlib import Path
from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session, sessionmaker

from backend.core.jobs import job_manager
from backend.core.security import get_current_user, require_roles
from backend.db.models import GeneratedReport
from backend.db.repositories import get_dataset_or_none, list_reports
from backend.db.session import get_db, get_session_factory
from backend.schemas.common import JobAcceptedResponse
from backend.schemas.phase4 import ReportGenerateRequest, ReportOut
from backend.services.reporting_service import generate_report_artifact

router = APIRouter(
    prefix="/api/v1",
    tags=["Reports Center"],
    dependencies=[Depends(get_current_user)],
)


@router.post(
    "/datasets/{dataset_id}/reports/generate",
    response_model=JobAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_roles("Admin", "Operator"))],
)
def enqueue_report_generation(
    dataset_id: int,
    payload: ReportGenerateRequest,
    db: Session = Depends(get_db),
    session_factory: sessionmaker = Depends(get_session_factory),
) -> JobAcceptedResponse:
    ds = get_dataset_or_none(db, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")

    def _worker(worker_db: Session, progress_cb):
        ds_inner = get_dataset_or_none(worker_db, dataset_id)
        if ds_inner is None:
            raise ValueError(f"Dataset {dataset_id} not found.")
        return generate_report_artifact(worker_db, ds_inner, payload.report_type, progress_cb=progress_cb)

    job = job_manager.submit(
        db=db,
        job_type=f"report_{payload.report_type}",
        dataset_id=dataset_id,
        worker_fn=_worker,
        session_factory=session_factory,
    )
    return JobAcceptedResponse(
        job_id=job.job_id,
        status=job.status,
        job_type=job.job_type,
        dataset_id=dataset_id,
    )


@router.get("/datasets/{dataset_id}/reports", response_model=List[ReportOut])
def get_dataset_reports(dataset_id: int, db: Session = Depends(get_db)) -> List[ReportOut]:
    ds = get_dataset_or_none(db, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")
    return [
        ReportOut(
            id=r.id,
            dataset_id=r.dataset_id,
            report_type=r.report_type,
            title=r.title,
            file_size_bytes=r.file_size_bytes,
            created_at=r.created_at,
        )
        for r in list_reports(db, dataset_id)
    ]


@router.get("/reports/{report_id}/download")
def download_report(report_id: int, db: Session = Depends(get_db)) -> FileResponse:
    rec = db.get(GeneratedReport, report_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Report {report_id} not found.")
    path = Path(rec.file_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Report file missing from storage.")
    media = (
        "application/pdf"
        if rec.report_type == "pdf"
        else ("text/markdown" if rec.report_type == "markdown" else "text/csv")
    )
    return FileResponse(path=str(path), media_type=media, filename=path.name)
