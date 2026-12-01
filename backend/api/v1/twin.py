"""Digital Twin topology, state inspection, and what-if simulation endpoints."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.core.security import get_current_user, require_roles
from backend.db.repositories import get_dataset_or_none
from backend.db.session import get_db
from backend.schemas.twin import (
    TwinSimulationRequest,
    TwinSimulationResponse,
    TwinStateResponse,
)
from backend.services.twin_service import get_twin_state, simulate_twin_scenario

router = APIRouter(
    prefix="/api/v1/datasets",
    tags=["Digital Twin"],
    dependencies=[Depends(get_current_user)],
)


@router.get("/{dataset_id}/twin", response_model=TwinStateResponse)
def read_twin_state(
    dataset_id: int,
    timestamp_index: Optional[int] = Query(default=None, ge=0),
    db: Session = Depends(get_db),
) -> TwinStateResponse:
    ds = get_dataset_or_none(db, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")
    return TwinStateResponse(**get_twin_state(db, ds, timestamp_index=timestamp_index))


@router.post("/{dataset_id}/twin/simulate", response_model=TwinSimulationResponse, dependencies=[Depends(require_roles("Admin", "Operator"))])
def run_twin_simulation(
    dataset_id: int,
    payload: TwinSimulationRequest,
    db: Session = Depends(get_db),
) -> TwinSimulationResponse:
    ds = get_dataset_or_none(db, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")
    return TwinSimulationResponse(**simulate_twin_scenario(db, ds, payload))
