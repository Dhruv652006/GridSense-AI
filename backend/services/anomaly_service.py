"""Ensemble Anomaly Intelligence: Isolation Forest + Robust MAD Z-Score + Forecast Residuals."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sqlalchemy import delete
from sqlalchemy.orm import Session

from backend.core.cache import compute_cache
from backend.db.models import Anomaly
from backend.db.repositories import (
    get_active_model_version,
    get_forecast_points_for_model,
    load_building_series_df,
)


def detect_and_persist_anomalies(
    db: Session,
    dataset_id: int,
    contamination: float = 0.03,
    z_threshold: float = 3.0,
) -> Dict[str, Any]:
    """Run ensemble anomaly detection and persist explainable alerts."""
    series_df = load_building_series_df(db, dataset_id)
    if series_df.empty or len(series_df) < 12:
        return {"total_flagged": 0, "severity_counts": {}}

    df = series_df.sort_values("timestamp").copy().reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Contextual expected range & Robust MAD Z-Score per (hour, is_weekend)
    stats_map: Dict[tuple, tuple] = {}
    global_med = float(df["energy_consumption"].median())
    global_mad = float(np.median(np.abs(df["energy_consumption"] - global_med))) * 1.4826 or 1.0

    for key, vals in df.groupby(["hour", "is_weekend"])["energy_consumption"]:
        if len(vals) >= 4:
            q10 = float(vals.quantile(0.10))
            med = float(vals.median())
            q90 = float(vals.quantile(0.90))
            iqr = float(vals.quantile(0.75) - vals.quantile(0.25))
            mad = float(np.median(np.abs(vals - med))) * 1.4826
            mad = max(mad, 0.08 * med, 0.5)
            exp_min = max(0.0, round(min(q10, med - 1.3 * max(iqr, 0.1 * med)), 2))
            exp_max = round(max(q90, med + 1.5 * max(iqr, 0.12 * med)), 2)
        else:
            med = global_med
            mad = global_mad
            exp_min = max(0.0, round(med - 2.0 * mad, 2))
            exp_max = round(med + 2.2 * mad, 2)
        stats_map[key] = (exp_min, med, exp_max, mad)

    exp_mins, medians, exp_maxs, z_scores = [], [], [], []
    for row in df.itertuples(index=False):
        e_min, med, e_max, mad = stats_map[(int(row.hour), int(row.is_weekend))]
        exp_mins.append(e_min)
        medians.append(med)
        exp_maxs.append(e_max)
        z_scores.append((float(row.energy_consumption) - med) / max(mad, 0.5))

    df["expected_min_kwh"] = exp_mins
    df["expected_median_kwh"] = medians
    df["expected_max_kwh"] = exp_maxs
    df["z_score"] = np.round(z_scores, 3)

    # Isolation Forest
    contamination = float(np.clip(contamination, 0.005, 0.15))
    feat_cols = ["energy_consumption", "hour", "is_weekend", "z_score"]
    iso = IsolationForest(n_estimators=160, contamination=contamination, random_state=42)
    df["iso_pred"] = iso.fit_predict(df[feat_cols])
    df["iso_score"] = np.round(-iso.decision_function(df[feat_cols]), 4)

    # Optional forecast residual check
    resid_map: Dict[pd.Timestamp, float] = {}
    active_model = get_active_model_version(db, dataset_id)
    if active_model is not None:
        pts = get_forecast_points_for_model(db, active_model.id)
        for p in pts:
            if not p.is_future and p.actual_kwh is not None:
                resid_map[pd.Timestamp(p.timestamp)] = p.actual_kwh - p.predicted_kwh

    iso_flag = (df["iso_pred"] == -1) & (
        (df["energy_consumption"] > df["expected_max_kwh"])
        | (df["energy_consumption"] < df["expected_min_kwh"] * 0.65)
    )
    stat_flag = df["z_score"].abs() >= z_threshold
    combined_mask = iso_flag | stat_flag

    if not combined_mask.any() and (df["iso_pred"] == -1).any():
        combined_mask = df["iso_pred"] == -1

    flagged = df[combined_mask].copy()

    # Clear existing anomalies for dataset and insert fresh ensemble results
    db.execute(delete(Anomaly).where(Anomaly.dataset_id == dataset_id))

    records: List[Dict[str, Any]] = []
    sev_counts: Dict[str, int] = {"Critical": 0, "High": 0, "Medium": 0, "Low": 0}

    for row in flagged.itertuples(index=False):
        actual = float(row.energy_consumption)
        power_kw = float(row.power_kw)
        e_min = float(row.expected_min_kwh)
        e_max = float(row.expected_max_kwh)
        med = float(row.expected_median_kwh)
        z_val = float(row.z_score)
        iso_hit = bool(row.iso_pred == -1)
        stat_hit = abs(z_val) >= z_threshold
        ts = pd.Timestamp(row.timestamp)
        resid_val = resid_map.get(ts)

        sources = []
        if iso_hit:
            sources.append("IsolationForest")
        if stat_hit:
            sources.append("MAD-ZScore")
        if resid_val is not None and abs(resid_val) > max(10.0, 0.2 * med):
            sources.append("ForecastResidual")
        detector_source = "+".join(sources) if sources else "IsolationForest"

        pct_diff = ((actual - med) / med * 100.0) if med > 0 else 0.0
        hour = int(row.hour)
        is_wknd = bool(row.is_weekend)
        day_lbl = "weekend" if is_wknd else "weekday"

        if actual > e_max:
            excess_ratio = (actual - e_max) / max(e_max, 1.0)
            if hour < 6 or hour >= 22 or is_wknd:
                a_type = "Off-Hours Spike"
                severity = "Critical" if (excess_ratio > 0.55 or abs(z_val) > 5.0) else ("High" if excess_ratio > 0.25 else "Medium")
            else:
                a_type = "Peak Demand Surge"
                severity = "Critical" if excess_ratio > 0.6 else ("High" if excess_ratio > 0.30 else "Medium")
            explanation = (
                f"{a_type} on {day_lbl} at {hour:02d}:00: {actual:.2f} kWh ({power_kw:.2f} kW) "
                f"exceeded expected normal band {e_min:.2f}–{e_max:.2f} kWh ({pct_diff:+.1f}% vs typical median, Z={z_val:+.2f})."
            )
        elif actual < e_min:
            a_type = "Unexpected Load Drop"
            severity = "Medium" if actual < e_min * 0.55 else "Low"
            explanation = (
                f"Abnormal load drop on {day_lbl} at {hour:02d}:00: {actual:.2f} kWh ({power_kw:.2f} kW) "
                f"fell below expected band {e_min:.2f}–{e_max:.2f} kWh ({pct_diff:+.1f}%, Z={z_val:+.2f})."
            )
        else:
            a_type = "Contextual Outlier"
            severity = "Low"
            explanation = (
                f"Multivariate outlier detected by {detector_source} at {hour:02d}:00: "
                f"{actual:.2f} kWh vs expected median {med:.2f} kWh (Z={z_val:+.2f})."
            )

        sev_counts[severity] = sev_counts.get(severity, 0) + 1
        # Composite score combining IsolationForest & |Z|
        comp_score = round(max(0.0, float(row.iso_score)) + min(1.5, abs(z_val) / 5.0), 4)

        records.append(
            {
                "dataset_id": dataset_id,
                "timestamp": ts.to_pydatetime(),
                "actual_kwh": round(actual, 3),
                "power_kw": round(power_kw, 3),
                "expected_min_kwh": e_min,
                "expected_max_kwh": e_max,
                "anomaly_score": comp_score,
                "z_score": round(z_val, 3),
                "detector_source": detector_source,
                "anomaly_type": a_type,
                "severity": severity,
                "status": "Open",
                "explanation": explanation,
                "drivers_json": {
                    "expected_median_kwh": round(med, 2),
                    "deviation_pct": round(pct_diff, 1),
                    "z_score": round(z_val, 2),
                    "iso_score": round(float(row.iso_score), 4),
                    "forecast_residual_kwh": round(float(resid_val), 2) if resid_val is not None else None,
                    "hour": hour,
                    "is_weekend": is_wknd,
                },
            }
        )

    if records:
        db.bulk_insert_mappings(Anomaly, records)
    db.commit()
    try:
        from backend.services.alert_service import evaluate_and_sync_alerts

        evaluate_and_sync_alerts(db, dataset_id)
    except Exception:
        pass
    compute_cache.invalidate_dataset(dataset_id)
    return {"total_flagged": len(records), "severity_counts": sev_counts}
