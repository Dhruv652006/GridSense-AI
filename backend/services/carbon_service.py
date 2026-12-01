"""Carbon Intelligence service with configurable emission factors and transparent formulas."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List

import pandas as pd
from sqlalchemy.orm import Session

from backend.core.cache import compute_cache
from backend.db.models import CarbonConfig
from backend.db.repositories import (
    get_latest_optimization_run,
    get_or_create_carbon_config,
    load_building_series_df,
    load_readings_df,
    load_zones_and_equipment,
)
from backend.schemas.carbon import CarbonConfigUpdate

GRID_PRESETS: List[Dict[str, Any]] = [
    {"region": "US-WECC Grid Mix", "factor_kg_per_kwh": 0.417, "note": "EPA eGRID WECC regional average"},
    {"region": "US-ERCOT Texas", "factor_kg_per_kwh": 0.373, "note": "High wind + natural gas grid"},
    {"region": "EU-27 Average", "factor_kg_per_kwh": 0.251, "note": "EEA 2024 electricity intensity"},
    {"region": "UK National Grid", "factor_kg_per_kwh": 0.207, "note": "DESNZ UK conversion factor"},
    {"region": "India National Grid", "factor_kg_per_kwh": 0.716, "note": "CEA CO2 baseline weighted avg"},
    {"region": "Nordic Hydro-Dominated", "factor_kg_per_kwh": 0.048, "note": "High hydro/nuclear share"},
]


def _build_hourly_profile(base_factor: float) -> Dict[str, float]:
    return {
        str(h): round(
            base_factor * (0.86 if 10 <= h <= 16 else (1.14 if 17 <= h <= 21 else 0.96)),
            4,
        )
        for h in range(24)
    }


def update_carbon_configuration(
    db: Session, dataset_id: int, payload: CarbonConfigUpdate
) -> CarbonConfig:
    cfg = get_or_create_carbon_config(db, dataset_id)
    cfg.grid_factor_kg_per_kwh = float(payload.grid_factor_kg_per_kwh)
    cfg.renewable_offset_pct = float(payload.renewable_offset_pct)
    cfg.accounting_method = payload.accounting_method
    cfg.region_name = payload.region_name
    cfg.hourly_factors_json = (
        _build_hourly_profile(payload.grid_factor_kg_per_kwh)
        if payload.use_hourly_profile
        else {str(h): round(float(payload.grid_factor_kg_per_kwh), 4) for h in range(24)}
    )
    cfg.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(cfg)
    compute_cache.invalidate_dataset(dataset_id)
    return cfg


def compute_carbon_report(db: Session, dataset_id: int) -> Dict[str, Any]:
    """Compute transparent Scope 2 carbon emissions, hourly marginal curve, and zone attribution."""
    cfg = get_or_create_carbon_config(db, dataset_id)
    series_df = load_building_series_df(db, dataset_id)
    readings_df = load_readings_df(db, dataset_id)
    zones = load_zones_and_equipment(db, dataset_id)
    opt_run = get_latest_optimization_run(db, dataset_id)

    total_area_sqm = sum(float(z.get("area_sqm", 500.0)) for z in zones) or 4000.0
    hourly_map = {int(k): float(v) for k, v in (cfg.hourly_factors_json or {}).items()}
    if not hourly_map:
        hourly_map = {h: float(cfg.grid_factor_kg_per_kwh) for h in range(24)}

    if series_df.empty:
        return {
            "dataset_id": dataset_id,
            "config": {
                "grid_factor_kg_per_kwh": cfg.grid_factor_kg_per_kwh,
                "renewable_offset_pct": cfg.renewable_offset_pct,
                "accounting_method": cfg.accounting_method,
                "region_name": cfg.region_name,
            },
            "presets": GRID_PRESETS,
            "gross_emissions_kg": 0.0,
            "renewable_abated_kg": 0.0,
            "net_emissions_kg": 0.0,
            "net_emissions_tonnes": 0.0,
            "effective_factor_kg_per_kwh": cfg.grid_factor_kg_per_kwh,
            "intensity_kg_per_sqm": 0.0,
            "optimization_abatement_kg": 0.0,
            "formulas": [],
            "daily_emissions": [],
            "hourly_intensity": [],
            "zone_emissions": [],
        }

    df = series_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["factor"] = df["hour"].map(lambda h: hourly_map.get(int(h), float(cfg.grid_factor_kg_per_kwh)))
    df["gross_kg"] = df["energy_consumption"] * df["factor"]

    offset_ratio = (
        float(cfg.renewable_offset_pct) / 100.0
        if cfg.accounting_method == "Market-Based"
        else float(cfg.renewable_offset_pct) / 100.0 * 0.5
    )
    df["net_kg"] = df["gross_kg"] * (1.0 - offset_ratio)

    total_kwh = float(df["energy_consumption"].sum())
    gross_kg = float(df["gross_kg"].sum())
    net_kg = float(df["net_kg"].sum())
    abated_kg = gross_kg - net_kg
    eff_factor = (net_kg / total_kwh) if total_kwh > 0 else float(cfg.grid_factor_kg_per_kwh)

    df["date"] = df["timestamp"].dt.strftime("%Y-%m-%d")
    daily_df = (
        df.groupby("date", as_index=False)
        .agg(
            energy_kwh=("energy_consumption", "sum"),
            gross_kg=("gross_kg", "sum"),
            net_kg=("net_kg", "sum"),
        )
        .sort_values("date")
    )

    hourly_curve = [
        {
            "hour": h,
            "label": f"{h:02d}:00",
            "factor_kg_per_kwh": round(hourly_map.get(h, float(cfg.grid_factor_kg_per_kwh)), 4),
        }
        for h in range(24)
    ]

    zone_emissions: List[Dict[str, Any]] = []
    if not readings_df.empty and readings_df["building_zone"].notna().any():
        rdf = readings_df.dropna(subset=["building_zone"]).copy()
        rdf["factor"] = rdf["hour"].map(lambda h: hourly_map.get(int(h), float(cfg.grid_factor_kg_per_kwh)))
        rdf["gross_kg"] = rdf["energy_consumption"] * rdf["factor"]
        rdf["net_kg"] = rdf["gross_kg"] * (1.0 - offset_ratio)
        z_agg = (
            rdf.groupby("building_zone", as_index=False)
            .agg(energy_kwh=("energy_consumption", "sum"), gross_kg=("gross_kg", "sum"), net_kg=("net_kg", "sum"))
            .sort_values("net_kg", ascending=False)
        )
        for r in z_agg.itertuples(index=False):
            zone_emissions.append(
                {
                    "zone": str(r.building_zone),
                    "energy_kwh": round(float(r.energy_kwh), 2),
                    "gross_kg": round(float(r.gross_kg), 2),
                    "net_kg": round(float(r.net_kg), 2),
                    "share_pct": round((float(r.net_kg) / net_kg * 100.0) if net_kg > 0 else 0.0, 1),
                }
            )

    opt_abatement_kg = float(opt_run.carbon_saved_kg) if opt_run else 0.0

    formulas = [
        {
            "metric": "Gross Scope 2 Emissions",
            "formula": "Σ (Interval kWh × Hourly Grid Carbon Factor kgCO2e/kWh)",
            "result": f"{total_kwh:,.1f} kWh × {gross_kg / max(total_kwh, 1e-6):.4f} avg kg/kWh = {gross_kg:,.2f} kgCO2e",
        },
        {
            "metric": f"Renewable / PPA Abatement ({cfg.accounting_method})",
            "formula": "Gross Emissions × Effective Renewable Offset Ratio",
            "result": f"{gross_kg:,.2f} kg × {offset_ratio * 100:.1f}% = {abated_kg:,.2f} kgCO2e abated",
        },
        {
            "metric": "Net Reported Carbon Footprint",
            "formula": "Gross Emissions − Renewable Abatement",
            "result": f"{net_kg:,.2f} kgCO2e ({net_kg / 1000.0:.3f} tCO2e)",
        },
        {
            "metric": "Building Carbon Intensity",
            "formula": "Net Emissions / Total Conditioned Floor Area",
            "result": f"{net_kg:,.2f} kg / {total_area_sqm:,.0f} m² = {net_kg / total_area_sqm:.2f} kgCO2e/m²",
        },
    ]

    return {
        "dataset_id": dataset_id,
        "config": {
            "grid_factor_kg_per_kwh": round(float(cfg.grid_factor_kg_per_kwh), 4),
            "renewable_offset_pct": round(float(cfg.renewable_offset_pct), 1),
            "accounting_method": cfg.accounting_method,
            "region_name": cfg.region_name,
        },
        "presets": GRID_PRESETS,
        "gross_emissions_kg": round(gross_kg, 2),
        "renewable_abated_kg": round(abated_kg, 2),
        "net_emissions_kg": round(net_kg, 2),
        "net_emissions_tonnes": round(net_kg / 1000.0, 3),
        "effective_factor_kg_per_kwh": round(eff_factor, 4),
        "intensity_kg_per_sqm": round(net_kg / total_area_sqm, 2),
        "optimization_abatement_kg": round(opt_abatement_kg, 2),
        "formulas": formulas,
        "daily_emissions": [
            {
                "date": r.date,
                "energy_kwh": round(float(r.energy_kwh), 2),
                "gross_kg": round(float(r.gross_kg), 2),
                "net_kg": round(float(r.net_kg), 2),
            }
            for r in daily_df.itertuples(index=False)
        ],
        "hourly_intensity": hourly_curve,
        "zone_emissions": zone_emissions,
    }
