"""Optimization Studio endpoints (SciPy HiGHS solver + schedule retrieval)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session, sessionmaker

from backend.core.jobs import job_manager
from backend.core.security import get_current_user, require_roles
from backend.db.repositories import get_dataset_or_none, get_latest_optimization_run
from backend.db.session import get_db, get_session_factory
from backend.schemas.common import JobAcceptedResponse
from backend.schemas.phase4 import OptimizationRequest, OptimizationResponse
from backend.services.optimization_service import (
    serialize_optimization_run,
    solve_and_persist_optimization,
)

router = APIRouter(
    prefix="/api/v1/datasets",
    tags=["Optimization Studio"],
    dependencies=[Depends(get_current_user)],
)


@router.post(
    "/{dataset_id}/optimization/solve",
    response_model=JobAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_roles("Admin", "Operator"))],
)
def enqueue_optimization(
    dataset_id: int,
    payload: OptimizationRequest,
    db: Session = Depends(get_db),
    session_factory: sessionmaker = Depends(get_session_factory),
) -> JobAcceptedResponse:
    ds = get_dataset_or_none(db, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")

    def _worker(worker_db: Session, progress_cb):
        return solve_and_persist_optimization(worker_db, dataset_id, payload, progress_cb=progress_cb)

    job = job_manager.submit(
        db=db,
        job_type="optimization_solve",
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


@router.get("/{dataset_id}/optimization/latest", response_model=OptimizationResponse)
def get_latest_optimization(
    dataset_id: int, db: Session = Depends(get_db)
) -> OptimizationResponse:
    ds = get_dataset_or_none(db, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")
    run = get_latest_optimization_run(db, dataset_id)
    if run is None:
        raise HTTPException(status_code=404, detail="No optimization runs found for this dataset.")
    return OptimizationResponse(**serialize_optimization_run(run))
