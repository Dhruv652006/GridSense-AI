"""Schemas for dataset ingestion, simulation, and telemetry queries."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class SimulateDatasetRequest(BaseModel):
    name: Optional[str] = Field(default=None, max_length=120)
    days: int = Field(default=60, ge=7, le=180)
    interval_minutes: int = Field(default=60)
    base_load_kw: float = Field(default=145.0, ge=10.0, le=5000.0)
    include_zones: bool = True
    anomaly_rate: float = Field(default=0.03, ge=0.005, le=0.15)
    seed: int = Field(default=42, ge=1, le=999999)


class DatasetSummaryOut(BaseModel):
    id: int
    name: str
    source_type: str
    created_at: datetime
    raw_rows: int
    cleaned_rows: int
    unique_timestamps: int
    start_ts: datetime
    end_ts: datetime
    has_zone: bool
    has_equipment: bool
    interval_hours: float
    summary: Dict[str, Any]


class ReadingRowOut(BaseModel):
    id: int
    timestamp: datetime
    building_zone: Optional[str] = None
    equipment: Optional[str] = None
    energy_kwh: float
    power_kw: float
    outdoor_temp_c: Optional[float] = None
    occupancy_pct: Optional[float] = None
    hour: int
    is_weekend: bool


class DatasetIngestResponse(BaseModel):
    dataset: DatasetSummaryOut
    ingestion_report: Dict[str, Any]
