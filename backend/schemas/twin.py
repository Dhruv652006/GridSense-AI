"""Pydantic schemas for 3D Digital Twin state and interactive simulations."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TwinSimulationRequest(BaseModel):
    ambient_temp_delta_c: float = Field(default=0.0, ge=-12.0, le=15.0)
    occupancy_multiplier: float = Field(default=1.0, ge=0.1, le=2.0)
    hvac_setpoint_c: float = Field(default=22.5, ge=18.0, le=28.0)
    lighting_dim_pct: float = Field(default=0.0, ge=0.0, le=60.0)
    solar_pv_kw: float = Field(default=0.0, ge=0.0, le=500.0)
    selected_zone_code: Optional[str] = None
    timestamp_index: Optional[int] = None


class TwinStateResponse(BaseModel):
    dataset_id: int
    selected_timestamp: str
    timestamp_index: int
    total_timestamps: int
    building_status: str
    total_kw: float
    total_rated_kw: float
    utilization_pct: float
    outdoor_temp_c: Optional[float] = None
    occupancy_pct: Optional[float] = None
    floors: List[int]
    zones: List[Dict[str, Any]]
    recent_timestamps: List[str]


class TwinSimulationResponse(BaseModel):
    dataset_id: int
    baseline_total_kw: float
    simulated_gross_kw: float
    solar_pv_offset_kw: float
    simulated_net_grid_kw: float
    delta_kw: float
    delta_pct: float
    hourly_cost_delta_usd: float
    hourly_carbon_delta_kg: float
    comfort_index: str
    zone_impacts: List[Dict[str, Any]]
