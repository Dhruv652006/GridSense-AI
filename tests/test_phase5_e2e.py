"""Phase 5 E2E tests: Frontend view imports, Three.js asset integrity, and ML leakage checks."""

from __future__ import annotations

import importlib
import pandas as pd

from backend.core.config import Settings
from backend.services.ingestion_service import generate_simulated_dataset, preprocess_energy_dataframe
from backend.services.ml_pipeline import build_ml_features
from frontend.components.threejs_twin import THREE_JS_PATH


def test_postgres_url_normalization_and_prod_launcher() -> None:
    s1 = Settings(database_url="postgres://u:p@db.example.com:5432/gridsense")
    assert s1.resolved_database_url == "postgresql+psycopg://u:p@db.example.com:5432/gridsense"
    s2 = Settings(database_url="postgresql://u:p@db.example.com:5432/gridsense")
    assert s2.resolved_database_url == "postgresql+psycopg://u:p@db.example.com:5432/gridsense"
    mod = importlib.import_module("scripts.start_production")
    assert hasattr(mod, "main")


def test_threejs_vendored_asset_present() -> None:
    assert THREE_JS_PATH.exists(), "Vendored three.min.js is missing"
    assert THREE_JS_PATH.stat().st_size > 400_000


def test_all_ten_frontend_views_import_cleanly() -> None:
    view_modules = [
        "frontend.views.command_center",
        "frontend.views.digital_twin_studio",
        "frontend.views.energy_analytics",
        "frontend.views.ai_forecast_lab",
        "frontend.views.anomaly_intelligence",
        "frontend.views.optimization_studio",
        "frontend.views.ai_energy_copilot",
        "frontend.views.carbon_intelligence",
        "frontend.views.model_observatory",
        "frontend.views.reports_center",
        "frontend.views.access_control",
        "frontend.views.bill_scanner",
        "frontend.views.energy_insights",
        "frontend.views.save_energy",
    ]
    for mod_name in view_modules:
        mod = importlib.import_module(mod_name)
        assert hasattr(mod, "render"), f"{mod_name} missing render()"


def test_ml_feature_engineering_no_leakage() -> None:
    raw_df, _ = generate_simulated_dataset(days=10, interval_minutes=60, include_zones=False, seed=5)
    _, series_df, _ = preprocess_energy_dataframe(raw_df)
    ml_df, feature_cols = build_ml_features(series_df, steps_per_day=24)
    assert not ml_df.empty
    assert "lag_1" in feature_cols and "lag_24" in feature_cols

    # Verify lag_1 at row t strictly equals previous timestamp's energy_consumption
    ts_to_val = dict(zip(pd.to_datetime(series_df["timestamp"]), series_df["energy_consumption"]))
    for i in range(1, min(10, len(ml_df))):
        prev_ts = pd.Timestamp(ml_df.loc[i, "timestamp"]) - pd.Timedelta(hours=1)
        assert abs(ml_df.loc[i, "lag_1"] - ts_to_val[prev_ts]) < 1e-6
