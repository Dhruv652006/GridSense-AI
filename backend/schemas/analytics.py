"""Pydantic schemas for Command Center overview and Energy Analytics."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class SankeyNode(BaseModel):
    label: str
    color: str


class SankeyLink(BaseModel):
    source: int
    target: int
    value: float
    label: str = ""


class OverviewKPIs(BaseModel):
    total_kwh: float
    avg_daily_kwh: float
    mean_kw: float
    peak_kw: float
    peak_timestamp: str
    load_factor_pct: float
    predicted_horizon_kwh: Optional[float] = None
    horizon_hours: Optional[int] = None
    efficiency_score: float
    anomaly_count: int
    critical_anomaly_count: int
    estimated_cost_usd: float
    carbon_emissions_kg: float
    building_status: str
    trend_label: str
    trend_pct: float


class CommandOverviewResponse(BaseModel):
    dataset_id: int
    dataset_name: str
    kpis: OverviewKPIs
    sankey_nodes: List[SankeyNode]
    sankey_links: List[SankeyLink]
    demand_series: List[Dict[str, Any]]
    zone_snapshot: List[Dict[str, Any]] = []
    insights: List[Dict[str, str]]
    recent_alerts: List[Dict[str, Any]]


class EnergyAnalyticsResponse(BaseModel):
    dataset_id: int
    hourly_profile: List[Dict[str, Any]]
    daily_series: List[Dict[str, Any]]
    weekly_series: List[Dict[str, Any]]
    monthly_series: List[Dict[str, Any]]
    heatmap: Dict[str, Any]
    load_duration_curve: List[Dict[str, Any]]
    zone_comparison: List[Dict[str, Any]]
    equipment_comparison: List[Dict[str, Any]]
    period_comparison: Dict[str, Any]
