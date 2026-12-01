"""Data preprocessing & feature engineering module for GridSense AI."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def preprocess_energy_data(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Clean raw electricity data, engineer time & lag features, and aggregate building series.

    Returns:
        cleaned_detailed_df: Cleaned row-level records (preserving zone/equipment if present).
        building_series_df: Chronologically sorted building-level time series with lag & scaled features.
        stats: Dictionary summarizing cleaning steps and dataset characteristics.
    """
    df = raw_df.copy()
    raw_rows = int(len(df))

    # Normalize column casing if passed directly
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    # 1. Timestamp conversion
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    invalid_ts_count = int(df["timestamp"].isna().sum())
    df = df.dropna(subset=["timestamp"])

    # 2. Numeric conversion & invalid-value checking (missing, NaN, inf, <= 0)
    df["energy_consumption"] = pd.to_numeric(df["energy_consumption"], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    missing_energy_count = int(df["energy_consumption"].isna().sum())
    df = df.dropna(subset=["energy_consumption"])

    invalid_negative_count = int((df["energy_consumption"] <= 0).sum())
    df = df[df["energy_consumption"] > 0].copy()

    # Clean optional categorical columns
    has_zone = "building_zone" in df.columns and df["building_zone"].notna().any()
    has_equipment = "equipment" in df.columns and df["equipment"].notna().any()

    if "building_zone" not in df.columns:
        df["building_zone"] = None
    else:
        df["building_zone"] = df["building_zone"].astype("string").str.strip()
        df.loc[df["building_zone"].isin(["", "nan", "None", "<NA>"]), "building_zone"] = None

    if "equipment" not in df.columns:
        df["equipment"] = None
    else:
        df["equipment"] = df["equipment"].astype("string").str.strip()
        df.loc[df["equipment"].isin(["", "nan", "None", "<NA>"]), "equipment"] = None

    # 3. Duplicate detection and removal
    dup_subset = ["timestamp"]
    if has_zone:
        dup_subset.append("building_zone")
    if has_equipment:
        dup_subset.append("equipment")

    duplicates_removed = int(df.duplicated(subset=dup_subset).sum())
    df = df.drop_duplicates(subset=dup_subset, keep="first")

    # 4. Chronological sorting
    df = df.sort_values("timestamp").reset_index(drop=True)
    if df.empty:
        raise ValueError("No valid rows remained after cleaning the dataset.")

    # 5. Aggregate to building-level series (summing across zones/equipment at same timestamp)
    building_series = (
        df.groupby("timestamp", as_index=False)["energy_consumption"]
        .sum()
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    # Determine median sampling interval in hours for accurate kWh -> kW power conversion
    if len(building_series) >= 2:
        deltas_hours = building_series["timestamp"].diff().dropna().dt.total_seconds() / 3600.0
        positive_deltas = deltas_hours[deltas_hours > 0]
        interval_hours = float(positive_deltas.median()) if not positive_deltas.empty else 1.0
    else:
        interval_hours = 1.0
    interval_hours = max(0.05, round(interval_hours, 4))

    # 6. Handle missing intermediate intervals via gentle linear interpolation if timestamps are mostly regular
    interpolated_gaps = 0
    if len(building_series) >= 10 and interval_hours in (0.25, 0.5, 1.0):
        freq_str = f"{int(round(interval_hours * 60))}min"
        full_index = pd.date_range(
            start=building_series["timestamp"].min(),
            end=building_series["timestamp"].max(),
            freq=freq_str,
        )
        # Only reindex if gaps are small (< 15% missing) so sparse daily logs aren't inflated
        if len(full_index) <= len(building_series) * 1.15 and len(full_index) > len(building_series):
            interpolated_gaps = int(len(full_index) - len(building_series))
            building_series = (
                building_series.set_index("timestamp")
                .reindex(full_index)
                .rename_axis("timestamp")
                .reset_index()
            )
            building_series["energy_consumption"] = (
                building_series["energy_consumption"].interpolate(method="linear").bfill().ffill()
            )

    # Power (kW) = Energy (kWh) / Interval duration (h)
    df["power_kw"] = (df["energy_consumption"] / interval_hours).round(4)
    building_series["power_kw"] = (building_series["energy_consumption"] / interval_hours).round(4)

    # 7. Time-based feature engineering for both tables
    for frame in (df, building_series):
        frame["hour"] = frame["timestamp"].dt.hour
        frame["day"] = frame["timestamp"].dt.day
        frame["day_of_week"] = frame["timestamp"].dt.dayofweek
        frame["month"] = frame["timestamp"].dt.month
        frame["is_weekend"] = (frame["day_of_week"] >= 5).astype(int)

    # 8. Lag features & rolling average on building time series
    steps_per_day = max(1, int(round(24.0 / interval_hours)))
    building_series["lag_1"] = building_series["energy_consumption"].shift(1)
    building_series["lag_2"] = building_series["energy_consumption"].shift(2)
    building_series["lag_24"] = building_series["energy_consumption"].shift(steps_per_day)
    building_series["rolling_mean_24"] = (
        building_series["energy_consumption"]
        .shift(1)
        .rolling(window=steps_per_day, min_periods=1)
        .mean()
    )

    # Fill initial lag NaNs cleanly with backward fill only for summary table display;
    # ML models will drop or handle initial lag rows properly.
    building_series["lag_1"] = building_series["lag_1"].bfill()
    building_series["lag_2"] = building_series["lag_2"].bfill()
    building_series["lag_24"] = building_series["lag_24"].bfill()
    building_series["rolling_mean_24"] = building_series["rolling_mean_24"].bfill()

    # 9. Feature scaling (0-1 normalized consumption load index)
    scaler = MinMaxScaler()
    building_series["scaled_consumption"] = scaler.fit_transform(
        building_series[["energy_consumption"]]
    ).round(4)

    stats = {
        "raw_rows": raw_rows,
        "cleaned_rows": int(len(df)),
        "unique_timestamps": int(len(building_series)),
        "invalid_timestamps_removed": invalid_ts_count,
        "missing_values_removed": missing_energy_count,
        "negative_or_zero_removed": invalid_negative_count,
        "duplicates_removed": duplicates_removed,
        "interpolated_gaps": interpolated_gaps,
        "start_ts": building_series["timestamp"].min().strftime("%Y-%m-%d %H:%M:%S"),
        "end_ts": building_series["timestamp"].max().strftime("%Y-%m-%d %H:%M:%S"),
        "interval_hours": interval_hours,
        "steps_per_day": steps_per_day,
        "has_zone": bool(has_zone),
        "has_equipment": bool(has_equipment),
        "total_kwh": round(float(building_series["energy_consumption"].sum()), 2),
        "mean_kwh": round(float(building_series["energy_consumption"].mean()), 2),
        "mean_kw": round(float(building_series["power_kw"].mean()), 2),
        "peak_kwh": round(float(building_series["energy_consumption"].max()), 2),
        "peak_kw": round(float(building_series["power_kw"].max()), 2),
        "min_kwh": round(float(building_series["energy_consumption"].min()), 2),
        "std_kwh": round(float(building_series["energy_consumption"].std(ddof=0)), 2),
    }

    return df, building_series, stats
