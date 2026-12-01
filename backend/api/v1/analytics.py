"""Command Center Overview & Energy Analytics endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.core.security import get_current_user
from backend.db.repositories import get_dataset_or_none
from backend.db.session import get_db
from backend.schemas.analytics import CommandOverviewResponse, EnergyAnalyticsResponse
from backend.services.analytics_service import build_command_overview, build_energy_analytics

router = APIRouter(
    prefix="/api/v1/datasets",
    tags=["Analytics"],
    dependencies=[Depends(get_current_user)],
)


@router.get("/{dataset_id}/overview", response_model=CommandOverviewResponse)
def get_overview(dataset_id: int, db: Session = Depends(get_db)) -> CommandOverviewResponse:
    ds = get_dataset_or_none(db, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")
    return CommandOverviewResponse(**build_command_overview(db, ds))


@router.get("/{dataset_id}/analytics", response_model=EnergyAnalyticsResponse)
def get_analytics(dataset_id: int, db: Session = Depends(get_db)) -> EnergyAnalyticsResponse:
    ds = get_dataset_or_none(db, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")
    return EnergyAnalyticsResponse(**build_energy_analytics(db, ds))
