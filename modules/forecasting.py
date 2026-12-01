"""Machine Learning Energy Forecasting module using Random Forest & Chronological Validation."""

from __future__ import annotations

import json
from datetime import timedelta
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from utils.helpers import MODELS_DIR, ensure_directories


FEATURE_COLUMNS: List[str] = [
    "hour",
    "day",
    "day_of_week",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "lag_1",
    "lag_2",
    "lag_24",
    "rolling_mean_24",
]


class ForecastingError(ValueError):
    """Raised when the dataset is too small or invalid for forecasting."""


def _build_ml_features(series_df: pd.DataFrame, steps_per_day: int) -> pd.DataFrame:
    """Create strict chronological lag and cyclical features without data leakage."""
    df = series_df[["timestamp", "energy_consumption"]].sort_values("timestamp").copy()
    df["hour"] = df["timestamp"].dt.hour
    df["day"] = df["timestamp"].dt.day
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["month"] = df["timestamp"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["hour_sin"] = np.sin(2.0 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * df["hour"] / 24.0)

    df["lag_1"] = df["energy_consumption"].shift(1)
    df["lag_2"] = df["energy_consumption"].shift(2)
    df["lag_24"] = df["energy_consumption"].shift(steps_per_day)
    df["rolling_mean_24"] = (
        df["energy_consumption"]
        .shift(1)
        .rolling(window=steps_per_day, min_periods=max(1, steps_per_day // 2))
        .mean()
    )
    return df.dropna().reset_index(drop=True)


def train_and_forecast(
    building_series_df: pd.DataFrame,
    horizon_hours: int = 24,
    interval_hours: float = 1.0,
    n_estimators: int = 150,
    max_depth: int = 12,
) -> Dict[str, Any]:
    """Train Random Forest Regressor with chronological train/test split and predict future demand.

    Compares Random Forest against a training-set Hour-of-Day + Weekend baseline.
    Returns forecast dataframe (test validation + future horizon), evaluation metrics, and feature importances.
    """
    ensure_directories()
    if building_series_df.empty:
        raise ForecastingError("No building energy series available for forecasting.")

    series = building_series_df[["timestamp", "energy_consumption"]].sort_values("timestamp").copy()
    series["timestamp"] = pd.to_datetime(series["timestamp"])
    steps_per_day = max(1, int(round(24.0 / interval_hours)))

    # Fall back to smaller lag window if dataset is short but still >= 30 rows
    effective_lag_day = steps_per_day if len(series) > steps_per_day + 24 else min(6, max(1, len(series) // 5))
    ml_df = _build_ml_features(series, steps_per_day=effective_lag_day)

    if len(ml_df) < 25:
        raise ForecastingError(
            f"At least 25 valid intervals after lag creation are required for forecasting (found {len(ml_df)})."
        )

    # Strict chronological 80/20 split (no random shuffling to prevent time-series leakage)
    split_idx = int(len(ml_df) * 0.8)
    split_idx = max(15, min(split_idx, len(ml_df) - 5))

    train_df = ml_df.iloc[:split_idx].copy()
    test_df = ml_df.iloc[split_idx:].copy()

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["energy_consumption"].values
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["energy_consumption"].values

    # 1. Train Random Forest Regressor
    rf_model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)
    rf_test_pred = np.maximum(0.0, rf_model.predict(X_test))

    # 2. Baseline Forecast: Mean per (hour, is_weekend) computed strictly on training data
    train_hourly_mean = (
        train_df.groupby(["hour", "is_weekend"])["energy_consumption"]
        .mean()
        .to_dict()
    )
    global_train_mean = float(train_df["energy_consumption"].mean())
    baseline_test_pred = np.array(
        [
            train_hourly_mean.get((int(r["hour"]), int(r["is_weekend"])), global_train_mean)
            for _, r in test_df.iterrows()
        ],
        dtype=float,
    )

    # 3. Evaluation metrics on held-out chronological test set
    rf_mae = float(mean_absolute_error(y_test, rf_test_pred))
    rf_rmse = float(root_mean_squared_error(y_test, rf_test_pred))
    base_mae = float(mean_absolute_error(y_test, baseline_test_pred))
    base_rmse = float(root_mean_squared_error(y_test, baseline_test_pred))

    mae_improvement_pct = ((base_mae - rf_mae) / base_mae * 100.0) if base_mae > 0 else 0.0

    # Refit model on full cleaned series before rolling multi-step future forecast
    rf_full = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    rf_full.fit(ml_df[FEATURE_COLUMNS], ml_df["energy_consumption"].values)

    full_hourly_mean = (
        ml_df.groupby(["hour", "is_weekend"])["energy_consumption"]
        .mean()
        .to_dict()
    )
    full_global_mean = float(ml_df["energy_consumption"].mean())

    # 4. Iterative recursive future forecasting
    future_steps = max(1, int(round(horizon_hours / interval_hours)))
    step_delta = timedelta(minutes=int(round(interval_hours * 60)))

    history_values = series["energy_consumption"].tolist()
    last_ts = series["timestamp"].iloc[-1]

    future_rows = []
    for step_idx in range(1, future_steps + 1):
        next_ts = last_ts + step_delta * step_idx
        hour = next_ts.hour
        day = next_ts.day
        dow = next_ts.dayofweek
        month = next_ts.month
        is_weekend = 1 if dow >= 5 else 0

        lag_1 = history_values[-1]
        lag_2 = history_values[-2] if len(history_values) >= 2 else lag_1
        lag_24 = (
            history_values[-effective_lag_day]
            if len(history_values) >= effective_lag_day
            else lag_1
        )
        rolling_mean_24 = float(np.mean(history_values[-effective_lag_day:]))

        row_features = pd.DataFrame(
            [
                {
                    "hour": hour,
                    "day": day,
                    "day_of_week": dow,
                    "month": month,
                    "is_weekend": is_weekend,
                    "hour_sin": np.sin(2.0 * np.pi * hour / 24.0),
                    "hour_cos": np.cos(2.0 * np.pi * hour / 24.0),
                    "lag_1": lag_1,
                    "lag_2": lag_2,
                    "lag_24": lag_24,
                    "rolling_mean_24": rolling_mean_24,
                }
            ]
        )
        pred_kwh = max(0.0, float(rf_full.predict(row_features[FEATURE_COLUMNS])[0]))
        base_kwh = float(full_hourly_mean.get((hour, is_weekend), full_global_mean))

        history_values.append(pred_kwh)
        future_rows.append(
            {
                "timestamp": next_ts,
                "actual_kwh": np.nan,
                "predicted_kwh": round(pred_kwh, 3),
                "baseline_kwh": round(base_kwh, 3),
                "is_future": True,
            }
        )

    test_out = pd.DataFrame(
        {
            "timestamp": test_df["timestamp"].values,
            "actual_kwh": np.round(y_test, 3),
            "predicted_kwh": np.round(rf_test_pred, 3),
            "baseline_kwh": np.round(baseline_test_pred, 3),
            "is_future": False,
        }
    )
    future_out = pd.DataFrame(future_rows)
    combined_df = pd.concat([test_out, future_out], ignore_index=True)

    feature_importances = (
        pd.DataFrame(
            {
                "feature": FEATURE_COLUMNS,
                "importance": np.round(rf_full.feature_importances_, 4),
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    metrics = {
        "mae": round(rf_mae, 3),
        "rmse": round(rf_rmse, 3),
        "baseline_mae": round(base_mae, 3),
        "baseline_rmse": round(base_rmse, 3),
        "mae_improvement_pct": round(mae_improvement_pct, 1),
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "horizon_hours": int(horizon_hours),
        "future_total_kwh": round(float(future_out["predicted_kwh"].sum()), 2),
        "future_avg_kwh": round(float(future_out["predicted_kwh"].mean()), 2),
        "future_peak_kwh": round(float(future_out["predicted_kwh"].max()), 2),
        "future_peak_kw": round(float(future_out["predicted_kwh"].max() / interval_hours), 2),
    }

    # Persist trained model & metadata
    model_path = MODELS_DIR / "rf_forecaster.joblib"
    meta_path = MODELS_DIR / "rf_metadata.json"
    joblib.dump(rf_full, model_path)
    meta_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return {
        "forecast_df": combined_df,
        "test_df": test_out,
        "future_df": future_out,
        "metrics": metrics,
        "feature_importances": feature_importances,
        "model_name": "RandomForestRegressor",
        "model_path": str(model_path),
    }
