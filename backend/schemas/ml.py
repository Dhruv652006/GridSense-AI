"""Pydantic schemas for ML Forecasting Lab, Model Observatory, and Anomaly Intelligence."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TrainForecastRequest(BaseModel):
    model_types: List[str] = Field(default=["RandomForest", "XGBoost", "SeasonalETS"])
    horizon_hours: int = Field(default=48, ge=12, le=168)
    rf_n_estimators: int = Field(default=150, ge=50, le=500)
    rf_max_depth: int = Field(default=12, ge=3, le=30)
    xgb_n_estimators: int = Field(default=180, ge=50, le=500)
    xgb_max_depth: int = Field(default=6, ge=2, le=12)
    xgb_learning_rate: float = Field(default=0.06, ge=0.01, le=0.5)


class ModelSummaryOut(BaseModel):
    id: int
    dataset_id: int
    model_type: str
    version_tag: str
    horizon_hours: int
    mae: float
    rmse: float
    r2: float
    mape: float
    baseline_mae: float
    baseline_rmse: float
    mae_improvement_pct: float
    hyperparams: Dict[str, Any]
    drift: Dict[str, Any]
    shap_importance: List[Dict[str, Any]]
    is_active: bool
    trained_at: datetime


class ForecastViewResponse(BaseModel):
    dataset_id: int
    active_model: Optional[ModelSummaryOut] = None
    models: List[ModelSummaryOut]
    series: List[Dict[str, Any]]
    all_model_curves: Dict[str, List[Dict[str, Any]]] = {}


class ModelObservatoryResponse(BaseModel):
    versions: List[ModelSummaryOut]
    comparisons: List[Dict[str, Any]]
    drift_summary: List[Dict[str, Any]]
    recent_jobs: List[Dict[str, Any]]


class AnomalyDetectRequest(BaseModel):
    contamination: float = Field(default=0.03, ge=0.005, le=0.15)
    z_threshold: float = Field(default=3.0, ge=2.0, le=5.0)


class AnomalyOut(BaseModel):
    id: int
    timestamp: datetime
    actual_kwh: float
    power_kw: float
    expected_min_kwh: float
    expected_max_kwh: float
    anomaly_score: float
    z_score: float
    detector_source: str
    anomaly_type: str
    severity: str
    status: str
    explanation: str
    drivers: Dict[str, Any]
    operator_note: Optional[str] = None


class AnomalyUpdateRequest(BaseModel):
    status: str = Field(pattern="^(Open|Investigating|Resolved)$")
    operator_note: Optional[str] = Field(default=None, max_length=1000)


class AnomalyOverviewResponse(BaseModel):
    dataset_id: int
    total: int
    page: int
    page_size: int
    total_pages: int
    severity_counts: Dict[str, int]
    status_counts: Dict[str, int]
    items: List[AnomalyOut]
    timeline_series: List[Dict[str, Any]]
