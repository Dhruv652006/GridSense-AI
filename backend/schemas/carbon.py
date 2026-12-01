"""Pydantic schemas for Carbon Intelligence configuration and calculations."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class CarbonConfigUpdate(BaseModel):
    grid_factor_kg_per_kwh: float = Field(ge=0.01, le=2.0)
    renewable_offset_pct: float = Field(ge=0.0, le=100.0)
    accounting_method: str = Field(default="Location-Based")
    region_name: str = Field(default="Custom Grid Mix", max_length=120)
    use_hourly_profile: bool = True


class CarbonReportResponse(BaseModel):
    dataset_id: int
    config: Dict[str, Any]
    presets: List[Dict[str, Any]]
    gross_emissions_kg: float
    renewable_abated_kg: float
    net_emissions_kg: float
    net_emissions_tonnes: float
    effective_factor_kg_per_kwh: float
    intensity_kg_per_sqm: float
    optimization_abatement_kg: float
    formulas: List[Dict[str, str]]
    daily_emissions: List[Dict[str, Any]]
    hourly_intensity: List[Dict[str, Any]]
    zone_emissions: List[Dict[str, Any]]
