"""Model Observatory endpoints for versions, benchmarks, and drift monitoring."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.core.security import get_current_user
from backend.db.session import get_db
from backend.schemas.ml import ModelObservatoryResponse
from backend.services.observatory_service import get_observatory_summary

router = APIRouter(
    prefix="/api/v1/models",
    tags=["Model Observatory"],
    dependencies=[Depends(get_current_user)],
)


@router.get("", response_model=ModelObservatoryResponse)
def list_model_observatory(
    dataset_id: Optional[int] = Query(default=None),
    db: Session = Depends(get_db),
) -> ModelObservatoryResponse:
    return ModelObservatoryResponse(**get_observatory_summary(db, dataset_id=dataset_id))
