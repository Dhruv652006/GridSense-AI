"""Model Observatory service: versions, benchmarks, drift reports, and job history."""

from __future__ import annotations

from typing import Any, Dict, List

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend.db.models import BackgroundJob, ModelVersion
from backend.db.repositories import (
    get_active_model_version,
    get_forecast_points_for_model,
    get_latest_models_by_type,
)


def serialize_model_version(mv: ModelVersion) -> Dict[str, Any]:
    imp_pct = (
        ((mv.baseline_mae - mv.mae) / mv.baseline_mae * 100.0)
        if mv.baseline_mae > 0
        else 0.0
    )
    return {
        "id": mv.id,
        "dataset_id": mv.dataset_id,
        "model_type": mv.model_type,
        "version_tag": mv.version_tag,
        "horizon_hours": mv.horizon_hours,
        "mae": round(mv.mae, 3),
        "rmse": round(mv.rmse, 3),
        "r2": round(mv.r2, 3),
        "mape": round(mv.mape, 2),
        "baseline_mae": round(mv.baseline_mae, 3),
        "baseline_rmse": round(mv.baseline_rmse, 3),
        "mae_improvement_pct": round(imp_pct, 1),
        "hyperparams": mv.hyperparams_json or {},
        "drift": mv.drift_json or {},
        "shap_importance": (mv.shap_json or {}).get("importance", []),
        "is_active": mv.is_active,
        "trained_at": mv.trained_at,
    }


def get_forecast_view(
    db: Session, dataset_id: int, model_type: str | None = None
) -> Dict[str, Any]:
    """Return latest models for dataset and forecast series for selected/active model."""
    latest_models = get_latest_models_by_type(db, dataset_id)
    selected = None
    if model_type:
        selected = next((m for m in latest_models if m.model_type == model_type), None)
    if selected is None:
        selected = get_active_model_version(db, dataset_id) or (latest_models[0] if latest_models else None)

    series: List[Dict[str, Any]] = []
    if selected is not None:
        pts = get_forecast_points_for_model(db, selected.id)
        series = [
            {
                "timestamp": p.timestamp.strftime("%Y-%m-%d %H:%M"),
                "actual_kwh": p.actual_kwh,
                "predicted_kwh": p.predicted_kwh,
                "lower_ci_kwh": p.lower_ci_kwh,
                "upper_ci_kwh": p.upper_ci_kwh,
                "baseline_kwh": p.baseline_kwh,
                "is_future": p.is_future,
            }
            for p in pts
        ]

    all_model_curves: Dict[str, List[Dict[str, Any]]] = {}
    for m in latest_models:
        m_pts = get_forecast_points_for_model(db, m.id)
        all_model_curves[m.model_type] = [
            {
                "timestamp": p.timestamp.strftime("%Y-%m-%d %H:%M"),
                "actual_kwh": p.actual_kwh,
                "predicted_kwh": p.predicted_kwh,
                "is_future": p.is_future,
            }
            for p in m_pts[-140:]
        ]

    return {
        "dataset_id": dataset_id,
        "active_model": serialize_model_version(selected) if selected else None,
        "models": [serialize_model_version(m) for m in latest_models],
        "series": series,
        "all_model_curves": all_model_curves,
    }


def get_observatory_summary(db: Session, dataset_id: int | None = None) -> Dict[str, Any]:
    """Return all model versions, evaluation comparisons, drift alerts, and training jobs."""
    stmt = select(ModelVersion).order_by(desc(ModelVersion.trained_at), desc(ModelVersion.id))
    if dataset_id is not None:
        stmt = stmt.where(ModelVersion.dataset_id == dataset_id)
    versions = list(db.scalars(stmt.limit(60)).all())

    serialized = [serialize_model_version(v) for v in versions]
    comparisons = [
        {
            "version_tag": v["version_tag"],
            "model_type": v["model_type"],
            "dataset_id": v["dataset_id"],
            "mae": v["mae"],
            "rmse": v["rmse"],
            "r2": v["r2"],
            "mape": v["mape"],
            "baseline_mae": v["baseline_mae"],
            "is_active": v["is_active"],
            "trained_at": v["trained_at"].strftime("%Y-%m-%d %H:%M"),
        }
        for v in serialized
    ]

    drift_summary = [
        {
            "model_type": v["model_type"],
            "version_tag": v["version_tag"],
            "status": v["drift"].get("status", "Healthy"),
            "psi": v["drift"].get("psi", 0.0),
            "ks_pvalue": v["drift"].get("ks_pvalue", 1.0),
            "error_drift_ratio": v["drift"].get("error_drift_ratio", 1.0),
        }
        for v in serialized[:10]
    ]

    job_stmt = select(BackgroundJob).order_by(desc(BackgroundJob.created_at)).limit(20)
    jobs = list(db.scalars(job_stmt).all())
    recent_jobs = [
        {
            "job_id": j.job_id,
            "job_type": j.job_type,
            "dataset_id": j.dataset_id,
            "status": j.status,
            "progress_pct": j.progress_pct,
            "stage": j.stage,
            "updated_at": j.updated_at.strftime("%Y-%m-%d %H:%M:%S"),
        }
        for j in jobs
    ]

    return {
        "versions": serialized,
        "comparisons": comparisons,
        "drift_summary": drift_summary,
        "recent_jobs": recent_jobs,
    }
