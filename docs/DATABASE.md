# GridSense AI — Database Schema & Relationships

Persistence is powered by **SQLAlchemy 2.0** (`backend/db/models.py`, `backend/db/session.py`), configured for **SQLite (WAL mode + foreign keys + 15s busy timeout)** by default and portable to **PostgreSQL** via `GRIDSENSE_DATABASE_URL`.

## Tables & Foreign Key Topology
- **`datasets`** (root entity): Dataset metadata, sampling interval, row counts, and cleaning summary JSON.
- **`zones`** (`dataset_id → datasets.id` CASCADE): Spatial floors (`1..N`), area (`m²`), rated kW, and 3D coordinates (`position_json`).
- **`equipment`** (`zone_id → zones.id` CASCADE): Equipment inventory, category, rated kW, and `is_shiftable` capability.
- **`telemetry_readings`** (`dataset_id → datasets.id` CASCADE): Cleaned sub-meter telemetry rows with outdoor temperature & occupancy.
  - Indexes: `idx_readings_dataset_ts(dataset_id, timestamp)`, `idx_readings_dataset_zone(dataset_id, building_zone)`.
- **`building_series`** (`dataset_id → datasets.id` CASCADE): Aggregated building time-series with lag & scaled features.
  - Index: `idx_series_dataset_ts(dataset_id, timestamp)`.
- **`model_versions`** (`dataset_id → datasets.id` CASCADE): Versioned ML runs (`MAE`, `RMSE`, `R²`, `MAPE`, `drift_json`, `shap_json`, `.joblib` artifact path).
  - Index: `idx_models_dataset_type(dataset_id, model_type, trained_at)`.
- **`forecast_points`** (`model_version_id → model_versions.id` CASCADE): Validation + future horizon forecasts with 90% confidence bounds.
  - Index: `idx_forecast_model_ts(model_version_id, timestamp)`.
- **`anomalies`** (`dataset_id → datasets.id` CASCADE): Ensemble anomaly alerts with contextual bounds, Z-score, drivers JSON, triage `status`, and `operator_note`.
  - Indexes: `idx_anomalies_dataset_ts(dataset_id, timestamp)`, `idx_anomalies_dataset_sev(dataset_id, severity, status)`.
- **`optimization_runs`** (`dataset_id → datasets.id` CASCADE): HiGHS solver runs, constraints JSON, cost/peak savings, and 24h dispatch schedule.
- **`carbon_configs`** (`dataset_id → datasets.id` CASCADE, unique): Grid carbon factor, renewable offset %, accounting method, and hourly intensity curve.
- **`copilot_messages`** (`dataset_id → datasets.id` CASCADE): Persisted Copilot chat history with source citations and structured data payloads.
- **`generated_reports`** (`dataset_id → datasets.id` CASCADE): Exported PDF, Markdown, and CSV artifact paths and byte sizes.
- **`background_jobs`**: Persistent async job queue tracking status, progress %, stage, and result/error JSON.
