"""Software-based Building Energy Digital Twin module for GridSense AI."""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd


def build_digital_twin_state(
    readings_df: pd.DataFrame,
    building_series_df: pd.DataFrame,
    anomalies_df: Optional[pd.DataFrame] = None,
    interval_hours: float = 1.0,
) -> Dict[str, Any]:
    """Construct the software-based Digital Twin representation from stored energy data.

    Note: This is an analytical software twin powered by uploaded, sample, or simulated
    readings rather than live physical IoT hardware.
    """
    if building_series_df.empty:
        return {}

    series = building_series_df.sort_values("timestamp").copy()
    series["timestamp"] = pd.to_datetime(series["timestamp"])

    latest_row = series.iloc[-1]
    latest_ts = latest_row["timestamp"]
    latest_kwh = float(latest_row["energy_consumption"])
    latest_kw = float(latest_row["power_kw"])

    mean_kwh = float(series["energy_consumption"].mean())
    mean_kw = float(series["power_kw"].mean())
    peak_kwh = float(series["energy_consumption"].max())
    peak_kw = float(series["power_kw"].max())
    total_kwh = float(series["energy_consumption"].sum())
    load_factor = (mean_kw / peak_kw) if peak_kw > 0 else 0.0

    p75 = float(series["energy_consumption"].quantile(0.75))
    p90 = float(series["energy_consumption"].quantile(0.90))

    latest_is_anomaly = False
    if anomalies_df is not None and not anomalies_df.empty:
        anom_ts = pd.to_datetime(anomalies_df["timestamp"])
        latest_is_anomaly = bool((anom_ts == latest_ts).any())

    if latest_is_anomaly:
        building_status = "Anomaly Alert"
    elif latest_kwh >= p90:
        building_status = "Peak Stress"
    elif latest_kwh >= p75:
        building_status = "Elevated Load"
    else:
        building_status = "Normal Load"

    delta_vs_avg_pct = ((latest_kwh - mean_kwh) / mean_kwh * 100.0) if mean_kwh > 0 else 0.0

    # Trend direction comparing last 24h (or last 20% window) against prior window
    window_n = max(4, min(24, len(series) // 4))
    recent_mean = float(series["energy_consumption"].iloc[-window_n:].mean())
    prior_slice = series["energy_consumption"].iloc[-2 * window_n : -window_n]
    prior_mean = float(prior_slice.mean()) if not prior_slice.empty else mean_kwh
    trend_pct = ((recent_mean - prior_mean) / prior_mean * 100.0) if prior_mean > 0 else 0.0
    if trend_pct > 5.0:
        trend_label = "Rising"
    elif trend_pct < -5.0:
        trend_label = "Declining"
    else:
        trend_label = "Stable"

    # Hourly profile (0..23)
    hourly_profile = (
        series.groupby("hour", as_index=False)
        .agg(
            avg_kwh=("energy_consumption", "mean"),
            avg_kw=("power_kw", "mean"),
            peak_kw=("power_kw", "max"),
        )
        .sort_values("hour")
    )

    # Daily, weekly, monthly aggregations
    series["date"] = series["timestamp"].dt.date
    daily_df = (
        series.groupby("date", as_index=False)
        .agg(
            total_kwh=("energy_consumption", "sum"),
            avg_kw=("power_kw", "mean"),
            peak_kw=("power_kw", "max"),
        )
        .sort_values("date")
    )
    daily_df["date"] = pd.to_datetime(daily_df["date"])

    weekly_df = (
        series.set_index("timestamp")
        .resample("W")["energy_consumption"]
        .agg(["sum", "mean", "max"])
        .reset_index()
        .rename(columns={"sum": "total_kwh", "mean": "avg_kwh", "max": "peak_kwh"})
    )

    monthly_df = (
        series.set_index("timestamp")
        .resample("ME")["energy_consumption"]
        .agg(["sum", "mean", "max"])
        .reset_index()
        .rename(columns={"sum": "total_kwh", "mean": "avg_kwh", "max": "peak_kwh"})
    )
    monthly_df["month_label"] = monthly_df["timestamp"].dt.strftime("%Y-%m")

    # Weekday vs Weekend summary
    day_type_df = (
        series.groupby("is_weekend", as_index=False)
        .agg(
            avg_kwh=("energy_consumption", "mean"),
            avg_kw=("power_kw", "mean"),
            total_kwh=("energy_consumption", "sum"),
        )
    )
    day_type_df["day_type"] = day_type_df["is_weekend"].map({0: "Weekday", 1: "Weekend"})

    # Zone-wise consumption (optional)
    zone_summary = pd.DataFrame()
    if (
        not readings_df.empty
        and "building_zone" in readings_df.columns
        and readings_df["building_zone"].notna().any()
    ):
        zone_clean = readings_df.dropna(subset=["building_zone"]).copy()
        zone_summary = (
            zone_clean.groupby("building_zone", as_index=False)
            .agg(
                total_kwh=("energy_consumption", "sum"),
                avg_kw=("power_kw", "mean"),
                peak_kw=("power_kw", "max"),
                readings_count=("energy_consumption", "count"),
            )
            .sort_values("total_kwh", ascending=False)
        )
        zone_total = zone_summary["total_kwh"].sum()
        zone_summary["share_pct"] = (
            (zone_summary["total_kwh"] / zone_total * 100.0).round(2) if zone_total > 0 else 0.0
        )

    # Equipment-wise consumption (optional)
    equipment_summary = pd.DataFrame()
    if (
        not readings_df.empty
        and "equipment" in readings_df.columns
        and readings_df["equipment"].notna().any()
    ):
        eq_clean = readings_df.dropna(subset=["equipment"]).copy()
        equipment_summary = (
            eq_clean.groupby("equipment", as_index=False)
            .agg(
                total_kwh=("energy_consumption", "sum"),
                avg_kw=("power_kw", "mean"),
                peak_kw=("power_kw", "max"),
                readings_count=("energy_consumption", "count"),
            )
            .sort_values("total_kwh", ascending=False)
        )
        eq_total = equipment_summary["total_kwh"].sum()
        equipment_summary["share_pct"] = (
            (equipment_summary["total_kwh"] / eq_total * 100.0).round(2) if eq_total > 0 else 0.0
        )

    return {
        "building_status": building_status,
        "latest_timestamp": latest_ts,
        "latest_kwh": round(latest_kwh, 2),
        "latest_kw": round(latest_kw, 2),
        "delta_vs_avg_pct": round(delta_vs_avg_pct, 1),
        "total_kwh": round(total_kwh, 2),
        "mean_kwh": round(mean_kwh, 2),
        "mean_kw": round(mean_kw, 2),
        "peak_kwh": round(peak_kwh, 2),
        "peak_kw": round(peak_kw, 2),
        "load_factor_pct": round(load_factor * 100.0, 1),
        "trend_label": trend_label,
        "trend_pct": round(trend_pct, 1),
        "interval_hours": interval_hours,
        "hourly_profile": hourly_profile,
        "daily_df": daily_df,
        "weekly_df": weekly_df,
        "monthly_df": monthly_df,
        "day_type_df": day_type_df,
        "zone_summary": zone_summary,
        "equipment_summary": equipment_summary,
    }
