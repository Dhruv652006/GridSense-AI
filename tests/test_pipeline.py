"""End-to-end verification tests for GridSense AI."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database.database import get_latest_dataset_id, load_dataset_bundle
from modules.data_loader import (
    DataValidationError,
    generate_simulated_data,
    load_sample_dataset,
    validate_and_load_csv,
)
from modules.forecasting import train_and_forecast
from modules.reporting import dataframe_to_csv_bytes, generate_markdown_report
from utils.pipeline import run_full_pipeline


def test_invalid_csv_validation() -> None:
    bad_csv = io.BytesIO(b"time_col,power\n2026-01-01,10\n")
    try:
        validate_and_load_csv(bad_csv, "bad.csv")
        raise AssertionError("Expected DataValidationError for missing columns")
    except DataValidationError:
        pass


def test_full_sample_pipeline_and_persistence(tmp_db: Path) -> None:
    raw_df, info = load_sample_dataset()
    assert not raw_df.empty
    assert info["has_zone"] and info["has_equipment"]

    bundle = run_full_pipeline(
        raw_df=raw_df,
        dataset_name="sample_energy_data.csv",
        source_type="sample",
        horizon_hours=168,
        contamination=0.03,
        db_path=tmp_db,
    )
    assert bundle["meta"]["cleaned_rows"] > 0
    assert not bundle["anomalies_df"].empty
    assert not bundle["forecasts_df"].empty
    assert len(bundle["recommendations"]) >= 3

    # Verify persistence across simulated app restart
    latest_id = get_latest_dataset_id(db_path=tmp_db)
    assert latest_id == bundle["meta"]["id"]
    reloaded = load_dataset_bundle(latest_id, db_path=tmp_db)
    assert reloaded is not None
    assert len(reloaded["building_series_df"]) == len(bundle["building_series_df"])
    assert len(reloaded["forecasts_df"]) == len(bundle["forecasts_df"])

    # Verify reporting exports
    csv_bytes = dataframe_to_csv_bytes(reloaded["anomalies_df"])
    assert len(csv_bytes) > 0
    report_md = generate_markdown_report(
        dataset_meta=reloaded["meta"],
        twin_state=bundle["twin_state"],
        forecast_metrics=bundle["forecast_result"]["metrics"],
        anomalies_df=reloaded["anomalies_df"],
        recommendations=reloaded["recommendations"],
    )
    assert "Random Forest Test MAE" in report_md


def test_minimal_two_column_csv_and_dirty_rows(tmp_db: Path) -> None:
    sim_df, _ = generate_simulated_data(days=15, interval_minutes=60, include_zones=False, seed=7)
    # Inject a duplicate, a negative value, and an invalid timestamp to verify preprocessing
    dirty_rows = pd.DataFrame(
        [
            sim_df.iloc[0].to_dict(),  # duplicate
            {"timestamp": "2026-10-01 00:00:00", "energy_consumption": -15.0},
            {"timestamp": "not-a-date", "energy_consumption": 25.0},
        ]
    )
    dirty_df = pd.concat([sim_df, dirty_rows], ignore_index=True)

    bundle = run_full_pipeline(
        raw_df=dirty_df,
        dataset_name="two_col_dirty.csv",
        source_type="csv_upload",
        horizon_hours=24,
        db_path=tmp_db,
    )
    summary = bundle["meta"]["summary"]
    assert summary["duplicates_removed"] >= 1
    assert summary["negative_or_zero_removed"] >= 1
    assert summary["invalid_timestamps_removed"] >= 1
    assert bundle["twin_state"]["zone_summary"].empty
    assert bundle["twin_state"]["equipment_summary"].empty

    # Verify 24h forecast works
    fc_res = train_and_forecast(bundle["building_series_df"], horizon_hours=24)
    assert fc_res["metrics"]["mae"] >= 0
    assert fc_res["metrics"]["rmse"] >= fc_res["metrics"]["mae"] - 1e-6


if __name__ == "__main__":
    test_db = PROJECT_ROOT / "data" / "test_verify.db"
    if test_db.exists():
        test_db.unlink()
    try:
        test_invalid_csv_validation()
        test_full_sample_pipeline_and_persistence(test_db)
        test_minimal_two_column_csv_and_dirty_rows(test_db)
        print("ALL PIPELINE TESTS PASSED")
    finally:
        if test_db.exists():
            test_db.unlink()
