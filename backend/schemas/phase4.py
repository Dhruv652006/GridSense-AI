"""Pydantic schemas for Optimization Studio, AI Energy Copilot, and Reports Center."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class OptimizationRequest(BaseModel):
    peak_cap_kw: Optional[float] = Field(default=None, ge=10.0, le=10000.0)
    peak_rate_usd: float = Field(default=0.22, ge=0.02, le=2.0)
    mid_rate_usd: float = Field(default=0.14, ge=0.02, le=2.0)
    offpeak_rate_usd: float = Field(default=0.08, ge=0.01, le=2.0)
    demand_charge_usd_per_kw: float = Field(default=15.0, ge=0.0, le=100.0)
    bess_capacity_kwh: float = Field(default=220.0, ge=0.0, le=5000.0)
    bess_max_power_kw: float = Field(default=65.0, ge=0.0, le=1000.0)
    bess_efficiency: float = Field(default=0.92, ge=0.70, le=0.99)
    shiftable_load_pct: float = Field(default=18.0, ge=0.0, le=45.0)
    hvac_curtailment_pct: float = Field(default=12.0, ge=0.0, le=30.0)


class OptimizationResponse(BaseModel):
    id: int
    dataset_id: int
    created_at: datetime
    solver_status: str
    constraints: Dict[str, Any]
    baseline_cost_usd: float
    optimized_cost_usd: float
    cost_savings_usd: float
    cost_savings_pct: float
    baseline_peak_kw: float
    optimized_peak_kw: float
    peak_reduction_kw: float
    total_savings_kwh: float
    carbon_saved_kg: float
    schedule: List[Dict[str, Any]]
    actions: List[Dict[str, Any]]


class CopilotAskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1200)


class CopilotMessageOut(BaseModel):
    id: int
    role: str
    content: str
    citations: List[Dict[str, Any]]
    structured_data: Dict[str, Any]
    created_at: datetime


class ReportGenerateRequest(BaseModel):
    report_type: str = Field(
        pattern="^(pdf|markdown|csv_anomalies|csv_forecasts|csv_series|csv_optimization)$"
    )


class ReportOut(BaseModel):
    id: int
    dataset_id: int
    report_type: str
    title: str
    file_size_bytes: int
    created_at: datetime
