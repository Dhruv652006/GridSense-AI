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
- **`bill_submissions`** (`user_id → users.id` CASCADE): Encrypted electricity bill submissions, duplicate SHA-256 & bill fingerprints, processing/confirmation statuses, data quality, and verified monthly summary fields.
- **`bill_extractions`** (`submission_id → bill_submissions.id` CASCADE, unique): Masked OCR text, preprocessing metadata, extracted JSON, user-reviewed JSON, validation warnings, and overall confidence.
- **`bill_field_verifications`** (`submission_id → bill_submissions.id` CASCADE): Per-field extracted/verified values, evidence snippets, confidence, and verification status.
- **`bill_audit_logs`** (`submission_id → bill_submissions.id` CASCADE): Immutable audit trail of uploads, OCR runs, AI extractions, user edits, and confirmations.
- **`bill_provider_configs`**: Prioritized Indian (`BESCOM`, `MESCOM`, `HESCOM`, `GESCOM`, `CESC_KA`) and international provider configurations.
- **`alert_threshold_configs`** (`dataset_id → datasets.id` CASCADE, unique): Configurable max kWh/kW thresholds, sudden increase trigger %, and duplicate suppression cooldown hours.
- **`smart_energy_alerts`** (`dataset_id → datasets.id` CASCADE, optional `source_anomaly_id → anomalies.id` SET NULL): Persisted Smart Energy Alerts with ongoing-episode deduplication (`alert_fingerprint`, `occurrence_count`), `Open`/`Investigating`/`Resolved` status, plain-English reason/explanation, and reliable-only `affected_floor`/`affected_zone`/`affected_equipment`.
- **`provider_tariff_configs`**: Configurable provider-specific slab rates, fixed charges, and tax % (prioritizing `BESCOM`, `MESCOM`, `HESCOM`, `GESCOM`, `CESC_KA`).
