"""Health & readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from backend.core.config import settings
from backend.db.models import Dataset
from backend.db.repositories import count_active_jobs
from backend.db.session import get_db
from backend.schemas.common import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    db_ok = False
    dataset_count = 0
    active_jobs = 0
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
        dataset_count = int(db.scalar(select(func.count()).select_from(Dataset)) or 0)
        active_jobs = count_active_jobs(db)
    except Exception:
        db_ok = False
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        version=settings.app_version,
        db_ok=db_ok,
        active_jobs=active_jobs,
        dataset_count=dataset_count,
        auth_enabled=settings.auth_enabled,
    )
