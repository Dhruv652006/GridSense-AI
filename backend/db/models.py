"""SQLAlchemy 2.0 ORM models and composite indexes for GridSense AI."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Dataset(Base):
    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    source_type: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    raw_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    cleaned_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    unique_timestamps: Mapped[int] = mapped_column(Integer, nullable=False)
    start_ts: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)
    end_ts: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)
    has_zone: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    has_equipment: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    interval_hours: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    summary_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    zones: Mapped[List["Zone"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan"
    )
    readings: Mapped[List["TelemetryReading"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan"
    )
    building_series: Mapped[List["BuildingSeries"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan"
    )
    model_versions: Mapped[List["ModelVersion"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan"
    )
    anomalies: Mapped[List["Anomaly"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan"
    )
    optimization_runs: Mapped[List["OptimizationRun"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan"
    )
    carbon_config: Mapped[Optional["CarbonConfig"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan", uselist=False
    )
    copilot_messages: Mapped[List["CopilotMessage"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan"
    )
    reports: Mapped[List["GeneratedReport"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan"
    )


class Zone(Base):
    __tablename__ = "zones"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False
    )
    code: Mapped[str] = mapped_column(String(120), nullable=False)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    floor_number: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    area_sqm: Mapped[float] = mapped_column(Float, default=450.0, nullable=False)
    rated_kw: Mapped[float] = mapped_column(Float, default=25.0, nullable=False)
    position_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    dataset: Mapped["Dataset"] = relationship(back_populates="zones")
    equipment_items: Mapped[List["Equipment"]] = relationship(
        back_populates="zone", cascade="all, delete-orphan"
    )

    __table_args__ = (Index("idx_zones_dataset_code", "dataset_id", "code"),)


class Equipment(Base):
    __tablename__ = "equipment"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    zone_id: Mapped[int] = mapped_column(
        ForeignKey("zones.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    category: Mapped[str] = mapped_column(String(80), nullable=False)
    rated_kw: Mapped[float] = mapped_column(Float, default=10.0, nullable=False)
    is_shiftable: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    zone: Mapped["Zone"] = relationship(back_populates="equipment_items")


class TelemetryReading(Base):
    __tablename__ = "telemetry_readings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False
    )
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)
    building_zone: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    equipment: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    energy_kwh: Mapped[float] = mapped_column(Float, nullable=False)
    power_kw: Mapped[float] = mapped_column(Float, nullable=False)
    outdoor_temp_c: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    occupancy_pct: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    hour: Mapped[int] = mapped_column(Integer, nullable=False)
    day: Mapped[int] = mapped_column(Integer, nullable=False)
    day_of_week: Mapped[int] = mapped_column(Integer, nullable=False)
    month: Mapped[int] = mapped_column(Integer, nullable=False)
    is_weekend: Mapped[bool] = mapped_column(Boolean, nullable=False)

    dataset: Mapped["Dataset"] = relationship(back_populates="readings")

    __table_args__ = (
        Index("idx_readings_dataset_ts", "dataset_id", "timestamp"),
        Index("idx_readings_dataset_zone", "dataset_id", "building_zone"),
    )


class BuildingSeries(Base):
    __tablename__ = "building_series"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False
    )
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)
    energy_kwh: Mapped[float] = mapped_column(Float, nullable=False)
    power_kw: Mapped[float] = mapped_column(Float, nullable=False)
    outdoor_temp_c: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    occupancy_pct: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    hour: Mapped[int] = mapped_column(Integer, nullable=False)
    day: Mapped[int] = mapped_column(Integer, nullable=False)
    day_of_week: Mapped[int] = mapped_column(Integer, nullable=False)
    month: Mapped[int] = mapped_column(Integer, nullable=False)
    is_weekend: Mapped[bool] = mapped_column(Boolean, nullable=False)
    lag_1: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    lag_2: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    lag_24: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    rolling_mean_24: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    scaled_consumption: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    dataset: Mapped["Dataset"] = relationship(back_populates="building_series")

    __table_args__ = (Index("idx_series_dataset_ts", "dataset_id", "timestamp"),)


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False
    )
    model_type: Mapped[str] = mapped_column(String(64), nullable=False)
    version_tag: Mapped[str] = mapped_column(String(64), nullable=False)
    artifact_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    horizon_hours: Mapped[int] = mapped_column(Integer, default=24, nullable=False)
    mae: Mapped[float] = mapped_column(Float, nullable=False)
    rmse: Mapped[float] = mapped_column(Float, nullable=False)
    r2: Mapped[float] = mapped_column(Float, nullable=False)
    mape: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    baseline_mae: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    baseline_rmse: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    hyperparams_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    drift_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    shap_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    dataset: Mapped["Dataset"] = relationship(back_populates="model_versions")
    forecast_points: Mapped[List["ForecastPoint"]] = relationship(
        back_populates="model_version", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("idx_models_dataset_type", "dataset_id", "model_type", "trained_at"),
    )


class ForecastPoint(Base):
    __tablename__ = "forecast_points"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_version_id: Mapped[int] = mapped_column(
        ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False
    )
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)
    actual_kwh: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    predicted_kwh: Mapped[float] = mapped_column(Float, nullable=False)
    lower_ci_kwh: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    upper_ci_kwh: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    baseline_kwh: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    is_future: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    model_version: Mapped["ModelVersion"] = relationship(back_populates="forecast_points")

    __table_args__ = (Index("idx_forecast_model_ts", "model_version_id", "timestamp"),)


class Anomaly(Base):
    __tablename__ = "anomalies"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False
    )
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)
    actual_kwh: Mapped[float] = mapped_column(Float, nullable=False)
    power_kw: Mapped[float] = mapped_column(Float, nullable=False)
    expected_min_kwh: Mapped[float] = mapped_column(Float, nullable=False)
    expected_max_kwh: Mapped[float] = mapped_column(Float, nullable=False)
    anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)
    z_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    detector_source: Mapped[str] = mapped_column(String(80), default="ensemble", nullable=False)
    anomaly_type: Mapped[str] = mapped_column(String(80), nullable=False)
    severity: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="Open", nullable=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    drivers_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    operator_note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    detected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    dataset: Mapped["Dataset"] = relationship(back_populates="anomalies")

    __table_args__ = (
        Index("idx_anomalies_dataset_ts", "dataset_id", "timestamp"),
        Index("idx_anomalies_dataset_sev", "dataset_id", "severity", "status"),
    )


class OptimizationRun(Base):
    __tablename__ = "optimization_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    solver_status: Mapped[str] = mapped_column(String(64), default="Optimal", nullable=False)
    constraints_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    baseline_cost_usd: Mapped[float] = mapped_column(Float, nullable=False)
    optimized_cost_usd: Mapped[float] = mapped_column(Float, nullable=False)
    baseline_peak_kw: Mapped[float] = mapped_column(Float, nullable=False)
    optimized_peak_kw: Mapped[float] = mapped_column(Float, nullable=False)
    peak_reduction_kw: Mapped[float] = mapped_column(Float, nullable=False)
    total_savings_kwh: Mapped[float] = mapped_column(Float, nullable=False)
    carbon_saved_kg: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    schedule_json: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    actions_json: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)

    dataset: Mapped["Dataset"] = relationship(back_populates="optimization_runs")

    __table_args__ = (Index("idx_opt_dataset_created", "dataset_id", "created_at"),)


class CarbonConfig(Base):
    __tablename__ = "carbon_configs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    grid_factor_kg_per_kwh: Mapped[float] = mapped_column(Float, default=0.417, nullable=False)
    renewable_offset_pct: Mapped[float] = mapped_column(Float, default=15.0, nullable=False)
    accounting_method: Mapped[str] = mapped_column(String(64), default="Location-Based", nullable=False)
    region_name: Mapped[str] = mapped_column(String(120), default="US-WECC Grid Mix", nullable=False)
    hourly_factors_json: Mapped[Dict[str, float]] = mapped_column(JSON, default=dict, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    dataset: Mapped["Dataset"] = relationship(back_populates="carbon_config")


class CopilotMessage(Base):
    __tablename__ = "copilot_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False
    )
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    citations_json: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    structured_data_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    dataset: Mapped["Dataset"] = relationship(back_populates="copilot_messages")

    __table_args__ = (Index("idx_copilot_dataset_created", "dataset_id", "created_at"),)


class GeneratedReport(Base):
    __tablename__ = "generated_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False
    )
    report_type: Mapped[str] = mapped_column(String(32), nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    file_path: Mapped[str] = mapped_column(String(512), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    dataset: Mapped["Dataset"] = relationship(back_populates="reports")

    __table_args__ = (Index("idx_reports_dataset_created", "dataset_id", "created_at"),)


class BackgroundJob(Base):
    __tablename__ = "background_jobs"

    job_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    job_type: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="PENDING", nullable=False)
    progress_pct: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    stage: Mapped[str] = mapped_column(String(160), default="Queued", nullable=False)
    result_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    __table_args__ = (Index("idx_jobs_status_updated", "status", "updated_at"),)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[Optional[str]] = mapped_column(String(160), nullable=True)
    role: Mapped[str] = mapped_column(String(32), default="Viewer", nullable=False)
    password_hash: Mapped[str] = mapped_column(String(256), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    last_login_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (Index("idx_users_username", "username"),)


class BillSubmission(Base):
    """Electricity bill submission metadata, status, and verified summary columns."""

    __tablename__ = "bill_submissions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    owner_username: Mapped[str] = mapped_column(String(64), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(64), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    secure_file_ref: Mapped[str] = mapped_column(String(255), nullable=False)
    file_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    bill_fingerprint: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    is_duplicate: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    duplicate_of_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    job_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)

    status: Mapped[str] = mapped_column(String(32), default="Uploaded", nullable=False)
    data_quality: Mapped[str] = mapped_column(String(32), default="Needs attention", nullable=False)

    # Verified / latest summary fields (confirmed bills feed monthly billing analytics)
    provider_name: Mapped[Optional[str]] = mapped_column(String(160), nullable=True)
    country: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    state_region: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    tariff_category: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    bill_id_masked: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    billing_start_date: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    billing_end_date: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    billing_days: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    total_kwh: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    total_amount: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    currency: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)

    ocr_engine: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    ai_engine: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    submitted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    confirmed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    confirmed_by_user_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    extraction: Mapped[Optional["BillExtraction"]] = relationship(
        back_populates="submission", cascade="all, delete-orphan", uselist=False
    )
    field_verifications: Mapped[List["BillFieldVerification"]] = relationship(
        back_populates="submission", cascade="all, delete-orphan"
    )
    audit_logs: Mapped[List["BillAuditLog"]] = relationship(
        back_populates="submission", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("idx_bills_user_submitted", "user_id", "submitted_at"),
        Index("idx_bills_sha256", "file_sha256"),
        Index("idx_bills_fingerprint", "bill_fingerprint"),
        Index("idx_bills_status", "status"),
    )


class BillExtraction(Base):
    """Stores masked/encrypted OCR output, structured AI extraction JSON & user review edits."""

    __tablename__ = "bill_extractions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    submission_id: Mapped[int] = mapped_column(
        ForeignKey("bill_submissions.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    masked_ocr_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    preprocessing_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    extracted_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    reviewed_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    validation_warnings_json: Mapped[List[str]] = mapped_column(JSON, default=list, nullable=False)
    overall_confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    submission: Mapped["BillSubmission"] = relationship(back_populates="extraction")


class BillFieldVerification(Base):
    """Field-level extraction confidence, evidence, and verification status."""

    __tablename__ = "bill_field_verifications"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    submission_id: Mapped[int] = mapped_column(
        ForeignKey("bill_submissions.id", ondelete="CASCADE"), nullable=False
    )
    section: Mapped[str] = mapped_column(String(32), nullable=False)
    field_name: Mapped[str] = mapped_column(String(64), nullable=False)
    extracted_value: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    verified_value: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    evidence: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    verification_status: Mapped[str] = mapped_column(String(32), default="missing", nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    submission: Mapped["BillSubmission"] = relationship(back_populates="field_verifications")

    __table_args__ = (Index("idx_bill_fields_sub", "submission_id", "section"),)


class BillAuditLog(Base):
    """Immutable audit log for bill uploads, OCR/AI runs, corrections, and confirmations."""

    __tablename__ = "bill_audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    submission_id: Mapped[int] = mapped_column(
        ForeignKey("bill_submissions.id", ondelete="CASCADE"), nullable=False
    )
    actor_user_id: Mapped[int] = mapped_column(Integer, nullable=False)
    actor_username: Mapped[str] = mapped_column(String(64), nullable=False)
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    details_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    submission: Mapped["BillSubmission"] = relationship(back_populates="audit_logs")

    __table_args__ = (Index("idx_bill_audit_sub", "submission_id", "created_at"),)


class BillProviderConfig(Base):
    """Configurable electricity provider registry (Indian DISCOMs prioritized + global)."""

    __tablename__ = "bill_provider_configs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    provider_code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(160), nullable=False)
    country: Mapped[str] = mapped_column(String(80), nullable=False)
    state_region: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    default_currency: Mapped[str] = mapped_column(String(16), default="INR", nullable=False)
    priority_order: Mapped[int] = mapped_column(Integer, default=100, nullable=False)
    is_enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class AlertThresholdConfig(Base):
    """Configurable Smart Energy Alert thresholds and deduplication window per dataset."""

    __tablename__ = "alert_threshold_configs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    max_kwh_threshold: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    max_kw_threshold: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    sudden_increase_pct: Mapped[float] = mapped_column(Float, default=45.0, nullable=False)
    cooldown_hours: Mapped[int] = mapped_column(Integer, default=3, nullable=False)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class SmartEnergyAlert(Base):
    """Persisted smart energy alerts with episode deduplication and optional location attribution."""

    __tablename__ = "smart_energy_alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False
    )
    source_anomaly_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("anomalies.id", ondelete="SET NULL"), nullable=True
    )
    alert_fingerprint: Mapped[str] = mapped_column(String(160), nullable=False)
    alert_time: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)
    occurrence_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)

    consumption_kwh: Mapped[float] = mapped_column(Float, nullable=False)
    power_kw: Mapped[float] = mapped_column(Float, nullable=False)
    threshold_kwh: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    baseline_kwh: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    increase_pct: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    severity: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="Open", nullable=False)
    alert_type: Mapped[str] = mapped_column(String(80), nullable=False)
    reason: Mapped[str] = mapped_column(String(255), nullable=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)

    affected_floor: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    affected_zone: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    affected_equipment: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)

    operator_note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    updated_by: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    resolved_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("idx_smart_alerts_dataset_status", "dataset_id", "status", "alert_time"),
        Index("idx_smart_alerts_fingerprint", "dataset_id", "alert_fingerprint"),
    )


class ProviderTariffConfig(Base):
    """Provider-specific electricity tariff schedules (prioritizing Karnataka DISCOMs)."""

    __tablename__ = "provider_tariff_configs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    provider_code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(160), nullable=False)
    tariff_category: Mapped[str] = mapped_column(String(120), nullable=False)
    country: Mapped[str] = mapped_column(String(80), nullable=False)
    state_region: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    currency: Mapped[str] = mapped_column(String(16), default="INR", nullable=False)
    slab_rates_json: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    fixed_charge: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    tax_pct: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    priority_order: Mapped[int] = mapped_column(Integer, default=100, nullable=False)
    source_note: Mapped[str] = mapped_column(String(255), default="Configured utility tariff", nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
