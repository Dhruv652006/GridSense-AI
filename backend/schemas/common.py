"""Common schemas for jobs, errors, health, and pagination."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Generic, List, Optional, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: Dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    error: ErrorDetail


class HealthResponse(BaseModel):
    status: str
    version: str
    db_ok: bool
    active_jobs: int
    dataset_count: int
    auth_enabled: bool = True


class JobAcceptedResponse(BaseModel):
    job_id: str
    status: str
    job_type: str
    dataset_id: Optional[int] = None


class JobStatusResponse(BaseModel):
    job_id: str
    dataset_id: Optional[int] = None
    job_type: str
    status: str
    progress_pct: int
    stage: str
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class PaginatedResponse(BaseModel, Generic[T]):
    items: List[T]
    total: int
    page: int
    page_size: int
    total_pages: int
