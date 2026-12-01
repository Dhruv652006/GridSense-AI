"""Forecasting endpoints with async background model training."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session, sessionmaker

from backend.core.jobs import job_manager
from backend.core.security import get_current_user, require_roles
from backend.db.repositories import get_dataset_or_none
from backend.db.session import get_db, get_session_factory
from backend.schemas.common import JobAcceptedResponse
from backend.schemas.ml import ForecastViewResponse, TrainForecastRequest
from backend.services.ml_pipeline import train_and_persist_models
from backend.services.observatory_service import get_forecast_view

router = APIRouter(
    prefix="/api/v1/datasets",
    tags=["Forecasting"],
    dependencies=[Depends(get_current_user)],
)


@router.post(
    "/{dataset_id}/forecasts/train",
    response_model=JobAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_roles("Admin", "Operator"))],
)
def enqueue_forecast_training(
    dataset_id: int,
    payload: TrainForecastRequest,
    db: Session = Depends(get_db),
    session_factory: sessionmaker = Depends(get_session_factory),
) -> JobAcceptedResponse:
    ds = get_dataset_or_none(db, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")

    def _worker(worker_db: Session, progress_cb):
        ds_inner = get_dataset_or_none(worker_db, dataset_id)
        if ds_inner is None:
            raise ValueError(f"Dataset {dataset_id} no longer exists.")
        return train_and_persist_models(worker_db, ds_inner, payload, progress_cb=progress_cb)

    job = job_manager.submit(
        db=db,
        job_type="forecast_train",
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


@router.get("/{dataset_id}/forecasts", response_model=ForecastViewResponse)
def read_forecasts(
    dataset_id: int,
    model_type: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
) -> ForecastViewResponse:
    ds = get_dataset_or_none(db, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")
    return ForecastViewResponse(**get_forecast_view(db, dataset_id, model_type=model_type))
