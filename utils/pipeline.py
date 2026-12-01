"""End-to-end processing pipeline orchestrator for GridSense AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from database.database import (
    get_latest_dataset_id,
    load_dataset_bundle,
    save_anomalies,
    save_dataset_and_readings,
    save_forecasts,
    save_recommendations,
)
from modules.anomaly_detection import detect_anomalies
from modules.data_loader import load_sample_dataset
from modules.digital_twin import build_digital_twin_state
from modules.forecasting import ForecastingError, train_and_forecast
from modules.optimization import generate_recommendations
from modules.preprocessing import preprocess_energy_data
from utils.helpers import DB_PATH


def run_full_pipeline(
    raw_df: pd.DataFrame,
    dataset_name: str,
    source_type: str,
    horizon_hours: int = 24,
    contamination: float = 0.03,
    db_path: Path = DB_PATH,
) -> Dict[str, Any]:
    """Run COLLECT -> CLEAN -> PERSIST -> PREDICT -> DETECT -> OPTIMIZE -> REPRESENT."""
    cleaned_df, building_series_df, stats = preprocess_energy_data(raw_df)

    dataset_id = save_dataset_and_readings(
        name=dataset_name,
        source_type=source_type,
        cleaned_df=cleaned_df,
        building_series_df=building_series_df,
        summary_stats=stats,
        db_path=db_path,
    )

    # Anomaly detection
    anomalies_df, _ = detect_anomalies(building_series_df, contamination=contamination)
    save_anomalies(dataset_id, anomalies_df, db_path=db_path)

    # Forecasting (handle small datasets gracefully)
    forecast_result: Optional[Dict[str, Any]] = None
    forecast_error: Optional[str] = None
    try:
        forecast_result = train_and_forecast(
            building_series_df=building_series_df,
            horizon_hours=horizon_hours,
            interval_hours=float(stats["interval_hours"]),
        )
        save_forecasts(
            dataset_id=dataset_id,
            forecast_df=forecast_result["forecast_df"],
            horizon_hours=horizon_hours,
            model_name=forecast_result["model_name"],
            metrics=forecast_result["metrics"],
            db_path=db_path,
        )
    except ForecastingError as exc:
        forecast_error = str(exc)

    forecast_df = forecast_result["forecast_df"] if forecast_result else pd.DataFrame()
    recommendations = generate_recommendations(
        building_series_df=building_series_df,
        readings_df=cleaned_df,
        anomalies_df=anomalies_df,
        forecast_df=forecast_df,
        interval_hours=float(stats["interval_hours"]),
    )
    save_recommendations(dataset_id, recommendations, db_path=db_path)

    bundle = load_dataset_bundle(dataset_id, db_path=db_path)
    bundle["twin_state"] = build_digital_twin_state(
        readings_df=bundle["readings_df"],
        building_series_df=bundle["building_series_df"],
        anomalies_df=bundle["anomalies_df"],
        interval_hours=float(stats["interval_hours"]),
    )
    bundle["forecast_result"] = forecast_result
    bundle["forecast_error"] = forecast_error
    return bundle


def ensure_active_dataset(db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    """Load the latest persisted dataset from SQLite, or bootstrap the sample dataset on first run."""
    latest_id = get_latest_dataset_id(db_path=db_path)
    if latest_id is None:
        raw_df, _ = load_sample_dataset()
        return run_full_pipeline(
            raw_df=raw_df,
            dataset_name="sample_energy_data.csv",
            source_type="sample",
            horizon_hours=24,
            contamination=0.03,
            db_path=db_path,
        )

    bundle = load_dataset_bundle(latest_id, db_path=db_path)
    if bundle is None:
        return None
    bundle["twin_state"] = build_digital_twin_state(
        readings_df=bundle["readings_df"],
        building_series_df=bundle["building_series_df"],
        anomalies_df=bundle["anomalies_df"],
        interval_hours=float(bundle["meta"]["interval_hours"]),
    )
    return bundle
