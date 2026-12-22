"""Pydantic schemas for Smart Energy Alert System."""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class AlertThresholdConfigOut(BaseModel):
    dataset_id: int
    max_kwh_threshold: Optional[float] = None
    max_kw_threshold: Optional[float] = None
    sudden_increase_pct: float = 45.0
    cooldown_hours: int = 3
    enabled: bool = True
    suggested_kwh_threshold: Optional[float] = None
    updated_at: datetime


class AlertThresholdConfigUpdate(BaseModel):
    max_kwh_threshold: Optional[float] = Field(default=None, gt=0, le=1000000)
    max_kw_threshold: Optional[float] = Field(default=None, gt=0, le=1000000)
    sudden_increase_pct: float = Field(default=45.0, ge=10.0, le=500.0)
    cooldown_hours: int = Field(default=3, ge=1, le=24)
    enabled: bool = True


class SmartEnergyAlertOut(BaseModel):
    id: int
    dataset_id: int
    source_anomaly_id: Optional[int] = None
    alert_time: datetime
    first_seen_at: datetime
    last_seen_at: datetime
    occurrence_count: int
    consumption_kwh: float
    power_kw: float
    threshold_kwh: Optional[float] = None
    baseline_kwh: Optional[float] = None
    increase_pct: Optional[float] = None
    severity: str
    status: str
    alert_type: str
    reason: str
    explanation: str
    affected_floor: Optional[str] = None
    affected_zone: Optional[str] = None
    affected_equipment: Optional[str] = None
    location_reliable: bool = False
    operator_note: Optional[str] = None
    updated_by: Optional[str] = None
    updated_at: datetime
    resolved_at: Optional[datetime] = None


class SmartAlertStatusUpdateRequest(BaseModel):
    status: str = Field(pattern="^(Open|Investigating|Resolved)$")
    operator_note: Optional[str] = Field(default=None, max_length=1000)


class SmartAlertsOverviewResponse(BaseModel):
    dataset_id: int
    threshold_config: AlertThresholdConfigOut
    total_alerts: int
    active_count: int
    high_priority_count: int
    status_counts: Dict[str, int]
    severity_counts: Dict[str, int]
    duplicates_prevented_count: int = 0
    active_alerts: List[SmartEnergyAlertOut]
    high_priority_alerts: List[SmartEnergyAlertOut]
    recent_history: List[SmartEnergyAlertOut]
