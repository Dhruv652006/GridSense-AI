"""Interactive Digital Twin state & physics-informed what-if simulation service."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
from sqlalchemy.orm import Session

from backend.core.config import settings
from backend.db.models import Dataset
from backend.db.repositories import (
    get_or_create_carbon_config,
    load_building_series_df,
    load_readings_df,
    load_zones_and_equipment,
)
from backend.schemas.twin import TwinSimulationRequest


def get_twin_state(
    db: Session, dataset: Dataset, timestamp_index: Optional[int] = None
) -> Dict[str, Any]:
    """Return multi-floor, multi-zone, equipment-level Digital Twin snapshot at a given timestamp."""
    series_df = load_building_series_df(db, dataset.id)
    readings_df = load_readings_df(db, dataset.id)
    zones_meta = load_zones_and_equipment(db, dataset.id)

    if series_df.empty:
        raise ValueError(f"Dataset {dataset.id} contains no telemetry.")

    series_df["timestamp"] = pd.to_datetime(series_df["timestamp"])
    series_df = series_df.sort_values("timestamp").reset_index(drop=True)
    n_ts = len(series_df)
    idx = (n_ts - 1) if timestamp_index is None else max(0, min(int(timestamp_index), n_ts - 1))

    row = series_df.iloc[idx]
    selected_ts = pd.Timestamp(row["timestamp"])
    total_kw = float(row["power_kw"])
    outdoor_temp = None if pd.isna(row["outdoor_temp_c"]) else round(float(row["outdoor_temp_c"]), 1)
    occupancy_pct = None if pd.isna(row["occupancy_pct"]) else round(float(row["occupancy_pct"]), 1)

    p75_kw = float(series_df["power_kw"].quantile(0.75))
    p90_kw = float(series_df["power_kw"].quantile(0.90))
    if total_kw >= p90_kw:
        building_status = "Peak Stress"
    elif total_kw >= p75_kw:
        building_status = "Elevated Load"
    else:
        building_status = "Optimal"

    has_zone_readings = not readings_df.empty and readings_df["building_zone"].notna().any()
    if has_zone_readings:
        readings_df["timestamp"] = pd.to_datetime(readings_df["timestamp"])
        ts_slice = readings_df[readings_df["timestamp"] == selected_ts]
        hist_window = readings_df[
            readings_df["timestamp"].isin(series_df["timestamp"].iloc[max(0, idx - 47) : idx + 1])
        ]
    else:
        ts_slice = pd.DataFrame()
        hist_window = pd.DataFrame()

    zone_outputs: List[Dict[str, Any]] = []
    total_rated_kw = 0.0

    for z in zones_meta:
        rated_kw = float(z["rated_kw"])
        total_rated_kw += rated_kw
        if has_zone_readings:
            z_now = ts_slice[ts_slice["building_zone"] == z["code"]]
            z_kw = float(z_now["power_kw"].sum()) if not z_now.empty else 0.0
            z_kwh = float(z_now["energy_consumption"].sum()) if not z_now.empty else 0.0
            eq_breakdown = []
            for eq in z["equipment"]:
                e_rows = z_now[z_now["equipment"] == eq["name"]] if not z_now.empty else pd.DataFrame()
                eq_kw = float(e_rows["power_kw"].sum()) if not e_rows.empty else round(
                    z_kw * (eq["rated_kw"] / max(rated_kw, 1.0)), 2
                )
                eq_breakdown.append(
                    {
                        "name": eq["name"],
                        "category": eq["category"],
                        "rated_kw": eq["rated_kw"],
                        "current_kw": round(eq_kw, 2),
                        "is_shiftable": eq["is_shiftable"],
                        "utilization_pct": round(min(140.0, eq_kw / max(eq["rated_kw"], 0.1) * 100.0), 1),
                    }
                )
            z_hist_df = (
                hist_window[hist_window["building_zone"] == z["code"]]
                .groupby("timestamp", as_index=False)["power_kw"]
                .sum()
                .sort_values("timestamp")
            )
            history = [
                {"timestamp": pd.Timestamp(r.timestamp).strftime("%m-%d %H:%M"), "kw": round(float(r.power_kw), 2)}
                for r in z_hist_df.itertuples(index=False)
            ]
        else:
            z_kw = total_kw / max(1, len(zones_meta))
            z_kwh = float(row["energy_consumption"]) / max(1, len(zones_meta))
            eq_breakdown = [
                {
                    "name": eq["name"],
                    "category": eq["category"],
                    "rated_kw": eq["rated_kw"],
                    "current_kw": round(z_kw, 2),
                    "is_shiftable": eq["is_shiftable"],
                    "utilization_pct": round(min(140.0, z_kw / max(eq["rated_kw"], 0.1) * 100.0), 1),
                }
                for eq in z["equipment"]
            ]
            hist_slice = series_df.iloc[max(0, idx - 47) : idx + 1]
            history = [
                {"timestamp": pd.Timestamp(r.timestamp).strftime("%m-%d %H:%M"), "kw": round(float(r.power_kw), 2)}
                for r in hist_slice.itertuples(index=False)
            ]

        util_pct = round(z_kw / max(rated_kw, 0.1) * 100.0, 1)
        if util_pct >= 88.0:
            z_status = "Critical"
        elif util_pct >= 72.0:
            z_status = "Elevated"
        elif util_pct >= 30.0:
            z_status = "Nominal"
        else:
            z_status = "Eco-Standby"

        # Estimated zone indoor temperature proxy (°C)
        base_indoor = 22.2 + (util_pct - 50.0) * 0.025 + ((outdoor_temp - 22.0) * 0.04 if outdoor_temp else 0.0)

        zone_outputs.append(
            {
                "code": z["code"],
                "name": z["name"],
                "floor_number": z["floor_number"],
                "area_sqm": z["area_sqm"],
                "rated_kw": rated_kw,
                "current_kw": round(z_kw, 2),
                "current_kwh": round(z_kwh, 2),
                "utilization_pct": util_pct,
                "status": z_status,
                "indoor_temp_c": round(base_indoor, 1),
                "position": z["position"],
                "equipment": eq_breakdown,
                "history": history,
            }
        )

    floors = sorted({int(z["floor_number"]) for z in zone_outputs})
    recent_tail = series_df.tail(min(96, n_ts))
    recent_timestamps = [pd.Timestamp(t).strftime("%Y-%m-%d %H:%M") for t in recent_tail["timestamp"]]

    return {
        "dataset_id": dataset.id,
        "selected_timestamp": selected_ts.strftime("%Y-%m-%d %H:%M"),
        "timestamp_index": idx,
        "total_timestamps": n_ts,
        "building_status": building_status,
        "total_kw": round(total_kw, 2),
        "total_rated_kw": round(total_rated_kw, 2),
        "utilization_pct": round(total_kw / max(total_rated_kw, 1.0) * 100.0, 1),
        "outdoor_temp_c": outdoor_temp,
        "occupancy_pct": occupancy_pct,
        "floors": floors,
        "zones": zone_outputs,
        "recent_timestamps": recent_timestamps,
    }


def simulate_twin_scenario(
    db: Session, dataset: Dataset, req: TwinSimulationRequest
) -> Dict[str, Any]:
    """Run physics-informed Digital Twin what-if simulation across zones and equipment."""
    state = get_twin_state(db, dataset, timestamp_index=req.timestamp_index)
    carbon_cfg = get_or_create_carbon_config(db, dataset.id)

    # Setpoint sensitivity: +1°C above 22.5°C cuts HVAC load ~6%, -1°C adds ~6.5%
    setpoint_diff = req.hvac_setpoint_c - 22.5
    hvac_setpoint_mult = max(0.68, min(1.38, 1.0 - setpoint_diff * 0.06))
    ambient_hvac_mult = max(0.75, min(1.45, 1.0 + req.ambient_temp_delta_c * 0.025))
    lighting_mult = max(0.35, 1.0 - req.lighting_dim_pct / 100.0)
    occ_mult = 0.35 + 0.65 * req.occupancy_multiplier

    zone_impacts: List[Dict[str, Any]] = []
    baseline_total = 0.0
    sim_gross_total = 0.0

    for z in state["zones"]:
        z_base = float(z["current_kw"])
        baseline_total += z_base
        apply_zone = (req.selected_zone_code is None) or (req.selected_zone_code == z["code"])

        if not apply_zone:
            z_sim = z_base
        else:
            z_sim = 0.0
            for eq in z["equipment"]:
                eq_kw = float(eq["current_kw"])
                cat = str(eq["category"]).lower()
                if any(k in cat for k in ("hvac", "chiller", "cooling", "ventilation", "pump")):
                    z_sim += eq_kw * hvac_setpoint_mult * ambient_hvac_mult * (0.65 + 0.35 * req.occupancy_multiplier)
                elif "light" in cat:
                    z_sim += eq_kw * lighting_mult * occ_mult
                elif any(k in cat for k in ("it_compute",)):
                    # IT compute baseload stays relatively insensitive to occupancy
                    z_sim += eq_kw * (0.92 + 0.08 * req.occupancy_multiplier)
                else:
                    z_sim += eq_kw * occ_mult

        sim_gross_total += z_sim
        delta_z = z_sim - z_base
        zone_impacts.append(
            {
                "code": z["code"],
                "name": z["name"],
                "floor_number": z["floor_number"],
                "baseline_kw": round(z_base, 2),
                "simulated_kw": round(z_sim, 2),
                "delta_kw": round(delta_z, 2),
                "delta_pct": round((delta_z / z_base * 100.0) if z_base > 0 else 0.0, 1),
            }
        )

    net_grid_kw = max(0.0, sim_gross_total - req.solar_pv_kw)
    delta_kw = net_grid_kw - baseline_total
    delta_pct = (delta_kw / baseline_total * 100.0) if baseline_total > 0 else 0.0

    comfort = "Optimal Thermal Band"
    if req.hvac_setpoint_c > 25.5:
        comfort = "Warm Drift Risk (>25.5°C)"
    elif req.hvac_setpoint_c < 19.5:
        comfort = "Overcooling Penalty (<19.5°C)"
    elif req.lighting_dim_pct > 45:
        comfort = "Low Illuminance Warning"

    return {
        "dataset_id": dataset.id,
        "baseline_total_kw": round(baseline_total, 2),
        "simulated_gross_kw": round(sim_gross_total, 2),
        "solar_pv_offset_kw": round(min(sim_gross_total, req.solar_pv_kw), 2),
        "simulated_net_grid_kw": round(net_grid_kw, 2),
        "delta_kw": round(delta_kw, 2),
        "delta_pct": round(delta_pct, 1),
        "hourly_cost_delta_usd": round(delta_kw * settings.default_electricity_rate_usd, 2),
        "hourly_carbon_delta_kg": round(delta_kw * float(carbon_cfg.grid_factor_kg_per_kwh), 2),
        "comfort_index": comfort,
        "zone_impacts": zone_impacts,
    }
