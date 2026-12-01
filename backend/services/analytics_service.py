"""Command Center overview, Sankey energy flows, and Energy Analytics service."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from backend.core.cache import compute_cache
from backend.core.config import settings
from backend.db.models import Dataset
from backend.db.repositories import (
    get_active_model_version,
    get_anomalies_paginated,
    get_forecast_points_for_model,
    load_building_series_df,
    load_readings_df,
    load_zones_and_equipment,
)
from backend.services.carbon_service import compute_carbon_report


def _compute_efficiency_score(
    series_df: pd.DataFrame, anomaly_count: int, total_intervals: int
) -> float:
    """Compute transparent 0-100 Energy Efficiency Score from operational telemetry."""
    if series_df.empty:
        return 0.0
    mean_kw = float(series_df["power_kw"].mean())
    peak_kw = float(series_df["power_kw"].max())
    load_factor = (mean_kw / peak_kw) if peak_kw > 0 else 0.5

    # Night setback efficiency (ratio of night avg to day avg; lower night baseload is better)
    night = series_df[(series_df["hour"] >= 22) | (series_df["hour"] < 6)]["power_kw"]
    day = series_df[(series_df["hour"] >= 8) & (series_df["hour"] <= 18)]["power_kw"]
    if not night.empty and not day.empty and float(day.mean()) > 0:
        night_ratio = float(night.mean()) / float(day.mean())
        setback_score = float(np.clip(1.0 - max(0.0, night_ratio - 0.38) * 1.2, 0.25, 1.0))
    else:
        setback_score = 0.7

    anom_rate = anomaly_count / max(1, total_intervals)
    reliability_score = float(np.clip(1.0 - anom_rate * 8.0, 0.2, 1.0))

    score = 100.0 * (0.40 * min(1.0, load_factor * 1.35) + 0.35 * setback_score + 0.25 * reliability_score)
    return round(float(np.clip(score, 15.0, 99.0)), 1)


def _estimate_energy_cost_usd(series_df: pd.DataFrame, peak_kw: float) -> float:
    """Compute realistic TOU energy + demand charge estimate from hourly intervals."""
    if series_df.empty:
        return 0.0
    # Peak TOU (14:00-20:00 weekdays): $0.21/kWh, Mid: $0.14/kWh, Off-peak (22:00-06:00): $0.09/kWh
    hours = series_df["hour"]
    is_wknd = series_df["is_weekend"] == 1
    rates = np.where(
        (hours >= 14) & (hours <= 20) & (~is_wknd),
        0.21,
        np.where((hours >= 22) | (hours < 6), 0.09, settings.default_electricity_rate_usd),
    )
    energy_cost = float((series_df["energy_consumption"].values * rates).sum())
    days_span = max(1.0, (series_df["timestamp"].max() - series_df["timestamp"].min()).total_seconds() / 86400.0)
    months_factor = days_span / 30.0
    demand_charge = peak_kw * settings.default_demand_charge_usd_per_kw * months_factor
    return round(energy_cost + demand_charge, 2)


def build_command_overview(db: Session, dataset: Dataset) -> Dict[str, Any]:
    """Build Command Center KPIs, Sankey energy flows, demand chart, and insights."""
    return compute_cache.get_or_compute(
        dataset.id,
        "command_overview",
        lambda: _compute_command_overview(db, dataset),
    )


def _compute_command_overview(db: Session, dataset: Dataset) -> Dict[str, Any]:
    series_df = load_building_series_df(db, dataset.id)
    readings_df = load_readings_df(db, dataset.id)
    zones_meta = load_zones_and_equipment(db, dataset.id)
    anomalies, total_anomalies = get_anomalies_paginated(db, dataset.id, page=1, page_size=200)
    active_model = get_active_model_version(db, dataset.id)
    carbon = compute_carbon_report(db, dataset.id)

    if series_df.empty:
        raise ValueError(f"Dataset {dataset.id} has no building series rows.")

    series_df["timestamp"] = pd.to_datetime(series_df["timestamp"])
    total_kwh = float(series_df["energy_consumption"].sum())
    mean_kw = float(series_df["power_kw"].mean())
    peak_idx = series_df["power_kw"].idxmax()
    peak_kw = float(series_df.loc[peak_idx, "power_kw"])
    peak_ts = pd.Timestamp(series_df.loc[peak_idx, "timestamp"]).strftime("%Y-%m-%d %H:%M")
    days_span = max(1.0, (series_df["timestamp"].max() - series_df["timestamp"].min()).total_seconds() / 86400.0)
    avg_daily_kwh = total_kwh / days_span
    load_factor_pct = (mean_kw / peak_kw * 100.0) if peak_kw > 0 else 0.0

    # Building status & recent trend
    latest_kwh = float(series_df.iloc[-1]["energy_consumption"])
    latest_ts = pd.Timestamp(series_df.iloc[-1]["timestamp"])
    p75 = float(series_df["energy_consumption"].quantile(0.75))
    p90 = float(series_df["energy_consumption"].quantile(0.90))
    latest_anom = any(pd.Timestamp(a.timestamp) == latest_ts for a in anomalies)
    if latest_anom:
        building_status = "Anomaly Alert"
    elif latest_kwh >= p90:
        building_status = "Peak Stress"
    elif latest_kwh >= p75:
        building_status = "Elevated Load"
    else:
        building_status = "Normal Load"

    win = max(4, min(24, len(series_df) // 4))
    recent_mean = float(series_df["energy_consumption"].iloc[-win:].mean())
    prior_slice = series_df["energy_consumption"].iloc[-2 * win : -win]
    prior_mean = float(prior_slice.mean()) if not prior_slice.empty else float(series_df["energy_consumption"].mean())
    trend_pct = ((recent_mean - prior_mean) / prior_mean * 100.0) if prior_mean > 0 else 0.0
    trend_label = "Rising" if trend_pct > 5.0 else ("Declining" if trend_pct < -5.0 else "Stable")

    critical_count = sum(1 for a in anomalies if a.severity in ("High", "Critical") and a.status != "Resolved")
    efficiency_score = _compute_efficiency_score(series_df, total_anomalies, len(series_df))
    estimated_cost = _estimate_energy_cost_usd(series_df, peak_kw)

    # Forecast alignment
    pred_horizon_kwh = None
    horizon_hours = None
    demand_series: List[Dict[str, Any]] = []
    if active_model is not None:
        pts = get_forecast_points_for_model(db, active_model.id)
        future_pts = [p for p in pts if p.is_future]
        if future_pts:
            pred_horizon_kwh = round(sum(float(p.predicted_kwh) for p in future_pts), 2)
            horizon_hours = active_model.horizon_hours
        for p in pts[-192:]:
            demand_series.append(
                {
                    "timestamp": p.timestamp.strftime("%Y-%m-%d %H:%M"),
                    "actual_kwh": round(float(p.actual_kwh), 3) if p.actual_kwh is not None else None,
                    "predicted_kwh": round(float(p.predicted_kwh), 3),
                    "lower_ci_kwh": round(float(p.lower_ci_kwh), 3) if p.lower_ci_kwh is not None else None,
                    "upper_ci_kwh": round(float(p.upper_ci_kwh), 3) if p.upper_ci_kwh is not None else None,
                    "baseline_kwh": round(float(p.baseline_kwh), 3) if p.baseline_kwh is not None else None,
                    "is_future": bool(p.is_future),
                }
            )
    else:
        for row in series_df.tail(168).itertuples(index=False):
            demand_series.append(
                {
                    "timestamp": pd.Timestamp(row.timestamp).strftime("%Y-%m-%d %H:%M"),
                    "actual_kwh": round(float(row.energy_consumption), 3),
                    "predicted_kwh": None,
                    "lower_ci_kwh": None,
                    "upper_ci_kwh": None,
                    "baseline_kwh": None,
                    "is_future": False,
                }
            )

    # Sankey Energy Flow: Grid Supply + Renewable Offset -> Floors -> Equipment Categories
    sankey_nodes: List[Dict[str, str]] = []
    sankey_links: List[Dict[str, Any]] = []
    offset_pct = float(carbon["config"].get("renewable_offset_pct", 15.0)) / 100.0
    renewable_kwh = round(total_kwh * offset_pct, 1)
    grid_kwh = round(max(0.0, total_kwh - renewable_kwh), 1)

    if not readings_df.empty and readings_df["building_zone"].notna().any():
        floor_lookup = {z["code"]: f"Floor {z['floor_number']}" for z in zones_meta}
        cat_lookup = {}
        for z in zones_meta:
            for eq in z["equipment"]:
                cat_lookup[eq["name"]] = eq["category"]

        rdf = readings_df.dropna(subset=["building_zone"]).copy()
        rdf["floor_label"] = rdf["building_zone"].map(lambda z: floor_lookup.get(z, "Building Floor 1"))
        rdf["eq_cat"] = rdf["equipment"].map(lambda e: cat_lookup.get(str(e), str(e or "General Load")))

        floors = sorted(rdf["floor_label"].unique().tolist())
        cats = sorted(rdf["eq_cat"].unique().tolist())

        sankey_nodes = (
            [{"label": "Utility Grid Supply", "color": "#00E5FF"}, {"label": "Solar / PPA Offset", "color": "#10F59E"}]
            + [{"label": fl, "color": "#14B8A6"} for fl in floors]
            + [{"label": ct, "color": "#38BDF8"} for ct in cats]
        )
        idx_map = {n["label"]: i for i, n in enumerate(sankey_nodes)}

        floor_totals = rdf.groupby("floor_label")["energy_consumption"].sum().to_dict()
        for fl, val in floor_totals.items():
            f_val = float(val)
            g_share = round(f_val * (1.0 - offset_pct), 1)
            r_share = round(f_val * offset_pct, 1)
            if g_share > 0:
                sankey_links.append({"source": 0, "target": idx_map[fl], "value": g_share, "label": "Grid"})
            if r_share > 0:
                sankey_links.append({"source": 1, "target": idx_map[fl], "value": r_share, "label": "Clean"})

        fl_cat = rdf.groupby(["floor_label", "eq_cat"])["energy_consumption"].sum().reset_index()
        for row in fl_cat.itertuples(index=False):
            val = round(float(row.energy_consumption), 1)
            if val > 0:
                sankey_links.append(
                    {"source": idx_map[row.floor_label], "target": idx_map[row.eq_cat], "value": val, "label": row.eq_cat}
                )
    else:
        sankey_nodes = [
            {"label": "Utility Grid Supply", "color": "#00E5FF"},
            {"label": "Solar / PPA Offset", "color": "#10F59E"},
            {"label": "Whole Building Main Meter", "color": "#14B8A6"},
        ]
        if grid_kwh > 0:
            sankey_links.append({"source": 0, "target": 2, "value": grid_kwh, "label": "Grid"})
        if renewable_kwh > 0:
            sankey_links.append({"source": 1, "target": 2, "value": renewable_kwh, "label": "Clean"})

    # Data-grounded insights
    hourly = series_df.groupby("hour")["power_kw"].mean()
    peak_hr = int(hourly.idxmax())
    night_kw = float(series_df[(series_df["hour"] >= 22) | (series_df["hour"] < 6)]["power_kw"].mean() or 0.0)
    insights = [
        {
            "title": "Peak Demand Window",
            "category": "Load Profile",
            "detail": f"Average building demand peaks around {peak_hr:02d}:00 ({hourly.max():.1f} kW), with an absolute maximum of {peak_kw:.1f} kW recorded at {peak_ts}.",
        },
        {
            "title": "Off-Hours Baseload Ratio",
            "category": "Efficiency",
            "detail": f"Overnight baseload (22:00–06:00) averages {night_kw:.1f} kW ({(night_kw / max(mean_kw, 1e-6) * 100):.0f}% of overall mean load), indicating potential HVAC/plug-load setback opportunity.",
        },
        {
            "title": "Forecast & Reliability Posture",
            "category": "Intelligence",
            "detail": (
                f"Active {active_model.model_type} model achieves R²={active_model.r2:.3f} (MAE={active_model.mae:.2f} kWh) with {total_anomalies} ensemble anomalies flagged ({critical_count} open high/critical)."
                if active_model
                else f"{total_anomalies} anomalies detected across {len(series_df)} intervals. Train a forecast model in AI Forecast Lab for predictive demand curves."
            ),
        },
    ]

    recent_alerts = [
        {
            "id": a.id,
            "timestamp": a.timestamp.strftime("%Y-%m-%d %H:%M"),
            "severity": a.severity,
            "status": a.status,
            "anomaly_type": a.anomaly_type,
            "actual_kwh": round(a.actual_kwh, 2),
            "explanation": a.explanation,
        }
        for a in anomalies[:8]
    ]

    # Live zone snapshot for Command Center floor/zone matrix
    zone_snapshot: List[Dict[str, Any]] = []
    if not readings_df.empty and readings_df["building_zone"].notna().any():
        readings_df["timestamp"] = pd.to_datetime(readings_df["timestamp"])
        latest_r = readings_df[readings_df["timestamp"] == latest_ts]
        for z in zones_meta:
            z_latest = latest_r[latest_r["building_zone"] == z["code"]]
            z_kw = float(z_latest["power_kw"].sum()) if not z_latest.empty else 0.0
            rated = float(z["rated_kw"]) or 25.0
            util = round(z_kw / rated * 100.0, 1)
            zone_snapshot.append(
                {
                    "code": z["code"],
                    "name": z["name"],
                    "floor_number": z["floor_number"],
                    "current_kw": round(z_kw, 2),
                    "rated_kw": rated,
                    "utilization_pct": util,
                    "status": "Critical" if util >= 88 else ("Elevated" if util >= 72 else "Nominal"),
                }
            )

    return {
        "dataset_id": dataset.id,
        "dataset_name": dataset.name,
        "kpis": {
            "total_kwh": round(total_kwh, 1),
            "avg_daily_kwh": round(avg_daily_kwh, 1),
            "mean_kw": round(mean_kw, 2),
            "peak_kw": round(peak_kw, 2),
            "peak_timestamp": peak_ts,
            "load_factor_pct": round(load_factor_pct, 1),
            "predicted_horizon_kwh": pred_horizon_kwh,
            "horizon_hours": horizon_hours,
            "efficiency_score": efficiency_score,
            "anomaly_count": total_anomalies,
            "critical_anomaly_count": critical_count,
            "estimated_cost_usd": estimated_cost,
            "carbon_emissions_kg": carbon["net_emissions_kg"],
            "building_status": building_status,
            "trend_label": trend_label,
            "trend_pct": round(trend_pct, 1),
        },
        "sankey_nodes": sankey_nodes,
        "sankey_links": sankey_links,
        "demand_series": demand_series,
        "zone_snapshot": zone_snapshot,
        "insights": insights,
        "recent_alerts": recent_alerts,
    }


def build_energy_analytics(db: Session, dataset: Dataset) -> Dict[str, Any]:
    """Compute hourly, daily, weekly, monthly, heatmap, LDC, zone, and equipment analytics."""
    return compute_cache.get_or_compute(
        dataset.id,
        "energy_analytics",
        lambda: _compute_energy_analytics(db, dataset),
    )


def _compute_energy_analytics(db: Session, dataset: Dataset) -> Dict[str, Any]:
    series_df = load_building_series_df(db, dataset.id)
    readings_df = load_readings_df(db, dataset.id)
    zones_meta = load_zones_and_equipment(db, dataset.id)
    area_map = {z["code"]: float(z["area_sqm"]) for z in zones_meta}

    series_df["timestamp"] = pd.to_datetime(series_df["timestamp"])
    series_df = series_df.sort_values("timestamp")

    hourly_df = (
        series_df.groupby("hour", as_index=False)
        .agg(
            avg_kwh=("energy_consumption", "mean"),
            avg_kw=("power_kw", "mean"),
            peak_kw=("power_kw", "max"),
            min_kw=("power_kw", "min"),
        )
        .sort_values("hour")
    )

    series_df["date_str"] = series_df["timestamp"].dt.strftime("%Y-%m-%d")
    daily_df = (
        series_df.groupby("date_str", as_index=False)
        .agg(total_kwh=("energy_consumption", "sum"), avg_kw=("power_kw", "mean"), peak_kw=("power_kw", "max"))
        .sort_values("date_str")
    )

    weekly_df = (
        series_df.set_index("timestamp")["energy_consumption"]
        .resample("W")
        .agg(["sum", "mean", "max"])
        .reset_index()
    )
    monthly_df = (
        series_df.set_index("timestamp")["energy_consumption"]
        .resample("ME")
        .agg(["sum", "mean", "max"])
        .reset_index()
    )

    # Heatmap: day_of_week (0=Mon..6=Sun) x hour (0..23)
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    piv = series_df.pivot_table(index="day_of_week", columns="hour", values="power_kw", aggfunc="mean")
    piv = piv.reindex(index=range(7), columns=range(24)).fillna(0.0)
    heatmap = {
        "days": day_names,
        "hours": [f"{h:02d}:00" for h in range(24)],
        "z": [[round(float(v), 2) for v in row] for row in piv.values],
    }

    # Load Duration Curve (sorted descending kW vs exceedance %)
    sorted_kw = np.sort(series_df["power_kw"].values)[::-1]
    n_pts = len(sorted_kw)
    step = max(1, n_pts // 120)
    ldc = [
        {"exceedance_pct": round((i / max(1, n_pts - 1)) * 100.0, 1), "power_kw": round(float(sorted_kw[i]), 2)}
        for i in range(0, n_pts, step)
    ]

    # Zone & Equipment comparisons
    zone_comparison: List[Dict[str, Any]] = []
    equipment_comparison: List[Dict[str, Any]] = []
    total_building_kwh = float(series_df["energy_consumption"].sum())

    if not readings_df.empty and readings_df["building_zone"].notna().any():
        z_df = (
            readings_df.dropna(subset=["building_zone"])
            .groupby("building_zone", as_index=False)
            .agg(
                total_kwh=("energy_consumption", "sum"),
                avg_kw=("power_kw", "mean"),
                peak_kw=("power_kw", "max"),
            )
            .sort_values("total_kwh", ascending=False)
        )
        for r in z_df.itertuples(index=False):
            area = area_map.get(str(r.building_zone), 500.0)
            zone_comparison.append(
                {
                    "zone": str(r.building_zone),
                    "total_kwh": round(float(r.total_kwh), 2),
                    "avg_kw": round(float(r.avg_kw), 2),
                    "peak_kw": round(float(r.peak_kw), 2),
                    "share_pct": round(float(r.total_kwh) / max(total_building_kwh, 1e-6) * 100.0, 1),
                    "eui_kwh_per_sqm": round(float(r.total_kwh) / max(area, 1.0), 2),
                }
            )

    if not readings_df.empty and readings_df["equipment"].notna().any():
        e_df = (
            readings_df.dropna(subset=["equipment"])
            .groupby("equipment", as_index=False)
            .agg(
                total_kwh=("energy_consumption", "sum"),
                avg_kw=("power_kw", "mean"),
                peak_kw=("power_kw", "max"),
            )
            .sort_values("total_kwh", ascending=False)
        )
        for r in e_df.itertuples(index=False):
            equipment_comparison.append(
                {
                    "equipment": str(r.equipment),
                    "total_kwh": round(float(r.total_kwh), 2),
                    "avg_kw": round(float(r.avg_kw), 2),
                    "peak_kw": round(float(r.peak_kw), 2),
                    "share_pct": round(float(r.total_kwh) / max(total_building_kwh, 1e-6) * 100.0, 1),
                }
            )

    # Period comparison (second half vs first half + weekday vs weekend)
    mid = len(series_df) // 2
    first_half_kwh = float(series_df.iloc[:mid]["energy_consumption"].sum()) if mid > 0 else 0.0
    second_half_kwh = float(series_df.iloc[mid:]["energy_consumption"].sum()) if mid > 0 else total_building_kwh
    half_delta_pct = ((second_half_kwh - first_half_kwh) / first_half_kwh * 100.0) if first_half_kwh > 0 else 0.0

    wkday_kw = float(series_df[series_df["is_weekend"] == 0]["power_kw"].mean() or 0.0)
    wknd_kw = float(series_df[series_df["is_weekend"] == 1]["power_kw"].mean() or 0.0)

    return {
        "dataset_id": dataset.id,
        "hourly_profile": [
            {
                "hour": int(r.hour),
                "label": f"{int(r.hour):02d}:00",
                "avg_kwh": round(float(r.avg_kwh), 2),
                "avg_kw": round(float(r.avg_kw), 2),
                "peak_kw": round(float(r.peak_kw), 2),
                "min_kw": round(float(r.min_kw), 2),
            }
            for r in hourly_df.itertuples(index=False)
        ],
        "daily_series": [
            {
                "date": r.date_str,
                "total_kwh": round(float(r.total_kwh), 2),
                "avg_kw": round(float(r.avg_kw), 2),
                "peak_kw": round(float(r.peak_kw), 2),
            }
            for r in daily_df.itertuples(index=False)
        ],
        "weekly_series": [
            {
                "week": pd.Timestamp(r.timestamp).strftime("%Y-%m-%d"),
                "total_kwh": round(float(r.sum), 2),
                "avg_kwh": round(float(r.mean), 2),
                "peak_kwh": round(float(r.max), 2),
            }
            for r in weekly_df.itertuples(index=False)
        ],
        "monthly_series": [
            {
                "month": pd.Timestamp(r.timestamp).strftime("%Y-%m"),
                "total_kwh": round(float(r.sum), 2),
                "avg_kwh": round(float(r.mean), 2),
                "peak_kwh": round(float(r.max), 2),
            }
            for r in monthly_df.itertuples(index=False)
        ],
        "heatmap": heatmap,
        "load_duration_curve": ldc,
        "zone_comparison": zone_comparison,
        "equipment_comparison": equipment_comparison,
        "period_comparison": {
            "first_half_kwh": round(first_half_kwh, 2),
            "second_half_kwh": round(second_half_kwh, 2),
            "half_delta_pct": round(half_delta_pct, 1),
            "weekday_avg_kw": round(wkday_kw, 2),
            "weekend_avg_kw": round(wknd_kw, 2),
            "weekend_to_weekday_ratio_pct": round((wknd_kw / wkday_kw * 100.0) if wkday_kw > 0 else 0.0, 1),
        },
    }
