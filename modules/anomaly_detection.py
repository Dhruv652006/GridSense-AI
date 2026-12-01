"""Anomaly detection module using Isolation Forest and contextual hourly bounds."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from utils.helpers import MODELS_DIR, ensure_directories


def detect_anomalies(
    building_series_df: pd.DataFrame,
    contamination: float = 0.03,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Detect unusual electricity consumption readings using Isolation Forest.

    Computes contextual expected normal ranges per (hour, is_weekend) so every
    flagged reading includes a clear, data-backed explanation.
    """
    ensure_directories()
    if building_series_df.empty or len(building_series_df) < 12:
        return pd.DataFrame(), {"total_checked": len(building_series_df), "anomaly_count": 0}

    df = building_series_df.sort_values("timestamp").copy().reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Compute contextual normal profile per (hour, is_weekend)
    grouped = df.groupby(["hour", "is_weekend"])["energy_consumption"]
    stats_map = {}
    overall_median = float(df["energy_consumption"].median())
    overall_q25 = float(df["energy_consumption"].quantile(0.25))
    overall_q75 = float(df["energy_consumption"].quantile(0.75))
    overall_iqr = max(1.0, overall_q75 - overall_q25)

    for key, vals in grouped:
        if len(vals) >= 4:
            q10 = float(vals.quantile(0.10))
            q50 = float(vals.median())
            q90 = float(vals.quantile(0.90))
            iqr = float(vals.quantile(0.75) - vals.quantile(0.25))
            # Allow natural operational envelope around 10th-90th percentile
            exp_min = max(0.0, round(min(q10, q50 - 1.25 * max(iqr, 0.1 * q50)), 2))
            exp_max = round(max(q90, q50 + 1.5 * max(iqr, 0.12 * q50)), 2)
        else:
            exp_min = max(0.0, round(overall_q25 - 0.5 * overall_iqr, 2))
            exp_max = round(overall_q75 + 1.5 * overall_iqr, 2)
            q50 = overall_median
        stats_map[key] = (exp_min, q50, exp_max, max(1.0, exp_max - q50))

    exp_mins, medians, exp_maxs, deviations = [], [], [], []
    for _, row in df.iterrows():
        key = (int(row["hour"]), int(row["is_weekend"]))
        e_min, med, e_max, scale = stats_map[key]
        exp_mins.append(e_min)
        medians.append(med)
        exp_maxs.append(e_max)
        deviations.append((float(row["energy_consumption"]) - med) / scale)

    df["expected_min_kwh"] = exp_mins
    df["expected_median_kwh"] = medians
    df["expected_max_kwh"] = exp_maxs
    df["context_deviation"] = deviations

    # Fit Isolation Forest on consumption + time context + contextual deviation
    feature_cols = ["energy_consumption", "hour", "is_weekend", "context_deviation"]
    contamination = float(np.clip(contamination, 0.005, 0.15))

    iso_model = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=42,
    )
    preds = iso_model.fit_predict(df[feature_cols])
    # decision_function: lower (more negative) means more anomalous
    scores = iso_model.decision_function(df[feature_cols])

    df["iso_pred"] = preds
    df["anomaly_score"] = np.round(-scores, 4)  # higher positive = more anomalous

    # Keep flagged readings where Isolation Forest flags -1 AND consumption lies meaningfully
    # outside contextual range (or top anomalous scores), avoiding noisy false alarms on normal ticks
    flagged_mask = (df["iso_pred"] == -1) & (
        (df["energy_consumption"] > df["expected_max_kwh"])
        | (df["energy_consumption"] < df["expected_min_kwh"] * 0.65)
        | (df["anomaly_score"] > df["anomaly_score"].quantile(0.98))
    )

    # Ensure if IsolationForest found anomalies, at least genuine spikes are captured
    if not flagged_mask.any() and (df["iso_pred"] == -1).any():
        flagged_mask = df["iso_pred"] == -1

    flagged = df[flagged_mask].copy()

    anomalies_records = []
    for _, row in flagged.iterrows():
        actual = float(row["energy_consumption"])
        power_kw = float(row["power_kw"])
        e_min = float(row["expected_min_kwh"])
        e_max = float(row["expected_max_kwh"])
        med = float(row["expected_median_kwh"])
        hour = int(row["hour"])
        is_wknd = bool(row["is_weekend"])
        day_label = "weekend" if is_wknd else "weekday"
        pct_diff = ((actual - med) / med * 100.0) if med > 0 else 0.0

        if actual > e_max:
            excess_ratio = (actual - e_max) / max(e_max, 1.0)
            if hour < 6 or hour >= 22 or is_wknd:
                status = "Off-Hours Spike"
                severity = "High" if excess_ratio > 0.35 else "Medium"
                explanation = (
                    f"Unusual {day_label} off-hours usage at {hour:02d}:00: "
                    f"{actual:.2f} kWh ({power_kw:.2f} kW) exceeded expected normal range "
                    f"of {e_min:.2f}–{e_max:.2f} kWh (+{pct_diff:.1f}% above typical median)."
                )
            else:
                status = "Consumption Spike"
                severity = "High" if excess_ratio > 0.35 else "Medium"
                explanation = (
                    f"Unexpected daytime demand spike at {hour:02d}:00 on {day_label}: "
                    f"{actual:.2f} kWh ({power_kw:.2f} kW) exceeded normal envelope "
                    f"{e_min:.2f}–{e_max:.2f} kWh (+{pct_diff:.1f}% above typical median)."
                )
        elif actual < e_min:
            status = "Unusual Drop"
            severity = "Low"
            explanation = (
                f"Unusually low consumption at {hour:02d}:00 on {day_label}: "
                f"{actual:.2f} kWh ({power_kw:.2f} kW) fell below expected range "
                f"{e_min:.2f}–{e_max:.2f} kWh ({pct_diff:.1f}% vs median); check for outage or meter gap."
            )
        else:
            status = "Pattern Anomaly"
            severity = "Medium"
            explanation = (
                f"Multivariate Isolation Forest outlier at {hour:02d}:00 on {day_label}: "
                f"{actual:.2f} kWh ({power_kw:.2f} kW) deviated from combined time-load pattern "
                f"(typical median {med:.2f} kWh)."
            )

        anomalies_records.append(
            {
                "timestamp": row["timestamp"],
                "actual_kwh": round(actual, 3),
                "power_kw": round(power_kw, 3),
                "expected_min_kwh": round(e_min, 2),
                "expected_max_kwh": round(e_max, 2),
                "anomaly_score": round(float(row["anomaly_score"]), 4),
                "status": status,
                "severity": severity,
                "explanation": explanation,
            }
        )

    anomalies_df = pd.DataFrame(anomalies_records)
    model_path = MODELS_DIR / "isolation_forest.joblib"
    joblib.dump(iso_model, model_path)

    spike_excess_kwh = 0.0
    if not anomalies_df.empty:
        high_spikes = anomalies_df[anomalies_df["actual_kwh"] > anomalies_df["expected_max_kwh"]]
        spike_excess_kwh = float(
            (high_spikes["actual_kwh"] - high_spikes["expected_max_kwh"]).sum()
        )

    summary = {
        "total_checked": int(len(df)),
        "anomaly_count": int(len(anomalies_df)),
        "anomaly_rate_pct": round((len(anomalies_df) / len(df) * 100.0), 2),
        "high_severity_count": int((anomalies_df["severity"] == "High").sum())
        if not anomalies_df.empty
        else 0,
        "total_spike_excess_kwh": round(spike_excess_kwh, 2),
        "model_path": str(model_path),
    }
    return anomalies_df, summary
