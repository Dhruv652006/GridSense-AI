"""Carbon Intelligence configuration & emissions ledger endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.core.security import get_current_user, require_roles
from backend.db.repositories import get_dataset_or_none
from backend.db.session import get_db
from backend.schemas.carbon import CarbonConfigUpdate, CarbonReportResponse
from backend.services.carbon_service import compute_carbon_report, update_carbon_configuration

router = APIRouter(
    prefix="/api/v1/datasets",
    tags=["Carbon Intelligence"],
    dependencies=[Depends(get_current_user)],
)


@router.get("/{dataset_id}/carbon", response_model=CarbonReportResponse)
def get_carbon_report(dataset_id: int, db: Session = Depends(get_db)) -> CarbonReportResponse:
    ds = get_dataset_or_none(db, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")
    return CarbonReportResponse(**compute_carbon_report(db, dataset_id))


@router.put("/{dataset_id}/carbon/config", response_model=CarbonReportResponse, dependencies=[Depends(require_roles("Admin"))])
def put_carbon_config(
    dataset_id: int,
    payload: CarbonConfigUpdate,
    db: Session = Depends(get_db),
) -> CarbonReportResponse:
    ds = get_dataset_or_none(db, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")
    update_carbon_configuration(db, dataset_id, payload)
    return CarbonReportResponse(**compute_carbon_report(db, dataset_id))
