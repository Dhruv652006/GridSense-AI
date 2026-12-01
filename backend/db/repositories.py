"""Database repository helpers and paginated query utilities."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from backend.db.models import (
    Anomaly,
    BackgroundJob,
    BuildingSeries,
    CarbonConfig,
    CopilotMessage,
    Dataset,
    Equipment,
    ForecastPoint,
    GeneratedReport,
    ModelVersion,
    OptimizationRun,
    TelemetryReading,
    Zone,
)


def get_dataset_or_none(db: Session, dataset_id: int) -> Optional[Dataset]:
    return db.get(Dataset, dataset_id)


def list_datasets_paginated(
    db: Session, page: int = 1, page_size: int = 20
) -> Tuple[List[Dataset], int]:
    total = int(db.scalar(select(func.count()).select_from(Dataset)) or 0)
    offset = max(0, (page - 1) * page_size)
    rows = db.scalars(
        select(Dataset).order_by(desc(Dataset.created_at), desc(Dataset.id)).offset(offset).limit(page_size)
    ).all()
    return list(rows), total


def get_readings_paginated(
    db: Session,
    dataset_id: int,
    page: int = 1,
    page_size: int = 50,
    zone: Optional[str] = None,
    equipment: Optional[str] = None,
) -> Tuple[List[TelemetryReading], int]:
    stmt = select(TelemetryReading).where(TelemetryReading.dataset_id == dataset_id)
    count_stmt = select(func.count()).select_from(TelemetryReading).where(
        TelemetryReading.dataset_id == dataset_id
    )
    if zone:
        stmt = stmt.where(TelemetryReading.building_zone == zone)
        count_stmt = count_stmt.where(TelemetryReading.building_zone == zone)
    if equipment:
        stmt = stmt.where(TelemetryReading.equipment == equipment)
        count_stmt = count_stmt.where(TelemetryReading.equipment == equipment)

    total = int(db.scalar(count_stmt) or 0)
    offset = max(0, (page - 1) * page_size)
    rows = db.scalars(
        stmt.order_by(desc(TelemetryReading.timestamp)).offset(offset).limit(page_size)
    ).all()
    return list(rows), total


def load_building_series_df(db: Session, dataset_id: int) -> pd.DataFrame:
    rows = db.scalars(
        select(BuildingSeries)
        .where(BuildingSeries.dataset_id == dataset_id)
        .order_by(BuildingSeries.timestamp)
    ).all()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(
        [
            {
                "timestamp": r.timestamp,
                "energy_consumption": r.energy_kwh,
                "power_kw": r.power_kw,
                "outdoor_temp_c": r.outdoor_temp_c,
                "occupancy_pct": r.occupancy_pct,
                "hour": r.hour,
                "day": r.day,
                "day_of_week": r.day_of_week,
                "month": r.month,
                "is_weekend": int(r.is_weekend),
                "lag_1": r.lag_1,
                "lag_2": r.lag_2,
                "lag_24": r.lag_24,
                "rolling_mean_24": r.rolling_mean_24,
                "scaled_consumption": r.scaled_consumption,
            }
            for r in rows
        ]
    )


def load_readings_df(db: Session, dataset_id: int) -> pd.DataFrame:
    rows = db.scalars(
        select(TelemetryReading)
        .where(TelemetryReading.dataset_id == dataset_id)
        .order_by(TelemetryReading.timestamp)
    ).all()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(
        [
            {
                "timestamp": r.timestamp,
                "building_zone": r.building_zone,
                "equipment": r.equipment,
                "energy_consumption": r.energy_kwh,
                "power_kw": r.power_kw,
                "outdoor_temp_c": r.outdoor_temp_c,
                "occupancy_pct": r.occupancy_pct,
                "hour": r.hour,
                "day": r.day,
                "day_of_week": r.day_of_week,
                "month": r.month,
                "is_weekend": int(r.is_weekend),
            }
            for r in rows
        ]
    )


def load_zones_and_equipment(db: Session, dataset_id: int) -> List[Dict[str, Any]]:
    zones = db.scalars(
        select(Zone).where(Zone.dataset_id == dataset_id).order_by(Zone.floor_number, Zone.id)
    ).all()
    result = []
    for z in zones:
        eqs = db.scalars(select(Equipment).where(Equipment.zone_id == z.id).order_by(Equipment.id)).all()
        result.append(
            {
                "id": z.id,
                "code": z.code,
                "name": z.name,
                "floor_number": z.floor_number,
                "area_sqm": z.area_sqm,
                "rated_kw": z.rated_kw,
                "position": z.position_json,
                "equipment": [
                    {
                        "id": e.id,
                        "name": e.name,
                        "category": e.category,
                        "rated_kw": e.rated_kw,
                        "is_shiftable": e.is_shiftable,
                    }
                    for e in eqs
                ],
            }
        )
    return result


def get_active_model_version(
    db: Session, dataset_id: int, model_type: Optional[str] = None
) -> Optional[ModelVersion]:
    stmt = select(ModelVersion).where(
        ModelVersion.dataset_id == dataset_id, ModelVersion.is_active.is_(True)
    )
    if model_type:
        stmt = stmt.where(ModelVersion.model_type == model_type)
    return db.scalars(stmt.order_by(desc(ModelVersion.trained_at), desc(ModelVersion.id))).first()


def get_latest_models_by_type(db: Session, dataset_id: int) -> List[ModelVersion]:
    rows = db.scalars(
        select(ModelVersion)
        .where(ModelVersion.dataset_id == dataset_id)
        .order_by(desc(ModelVersion.trained_at), desc(ModelVersion.id))
    ).all()
    seen = set()
    latest: List[ModelVersion] = []
    for row in rows:
        if row.model_type not in seen:
            seen.add(row.model_type)
            latest.append(row)
    return latest


def get_forecast_points_for_model(db: Session, model_version_id: int) -> List[ForecastPoint]:
    return list(
        db.scalars(
            select(ForecastPoint)
            .where(ForecastPoint.model_version_id == model_version_id)
            .order_by(ForecastPoint.timestamp)
        ).all()
    )


def get_anomalies_paginated(
    db: Session,
    dataset_id: int,
    page: int = 1,
    page_size: int = 50,
    severity: Optional[str] = None,
    status: Optional[str] = None,
) -> Tuple[List[Anomaly], int]:
    stmt = select(Anomaly).where(Anomaly.dataset_id == dataset_id)
    count_stmt = select(func.count()).select_from(Anomaly).where(Anomaly.dataset_id == dataset_id)
    if severity:
        stmt = stmt.where(Anomaly.severity == severity)
        count_stmt = count_stmt.where(Anomaly.severity == severity)
    if status:
        stmt = stmt.where(Anomaly.status == status)
        count_stmt = count_stmt.where(Anomaly.status == status)
    total = int(db.scalar(count_stmt) or 0)
    offset = max(0, (page - 1) * page_size)
    rows = db.scalars(
        stmt.order_by(desc(Anomaly.anomaly_score), desc(Anomaly.timestamp))
        .offset(offset)
        .limit(page_size)
    ).all()
    return list(rows), total


def get_latest_optimization_run(db: Session, dataset_id: int) -> Optional[OptimizationRun]:
    return db.scalars(
        select(OptimizationRun)
        .where(OptimizationRun.dataset_id == dataset_id)
        .order_by(desc(OptimizationRun.created_at), desc(OptimizationRun.id))
    ).first()


def get_or_create_carbon_config(db: Session, dataset_id: int) -> CarbonConfig:
    cfg = db.scalars(select(CarbonConfig).where(CarbonConfig.dataset_id == dataset_id)).first()
    if cfg is not None:
        return cfg
    cfg = CarbonConfig(dataset_id=dataset_id)
    db.add(cfg)
    db.commit()
    db.refresh(cfg)
    return cfg


def get_copilot_history(db: Session, dataset_id: int, limit: int = 40) -> List[CopilotMessage]:
    rows = db.scalars(
        select(CopilotMessage)
        .where(CopilotMessage.dataset_id == dataset_id)
        .order_by(CopilotMessage.created_at, CopilotMessage.id)
        .limit(limit)
    ).all()
    return list(rows)


def list_reports(db: Session, dataset_id: int) -> List[GeneratedReport]:
    return list(
        db.scalars(
            select(GeneratedReport)
            .where(GeneratedReport.dataset_id == dataset_id)
            .order_by(desc(GeneratedReport.created_at), desc(GeneratedReport.id))
        ).all()
    )


def count_active_jobs(db: Session) -> int:
    return int(
        db.scalar(
            select(func.count())
            .select_from(BackgroundJob)
            .where(BackgroundJob.status.in_(["PENDING", "RUNNING"]))
        )
        or 0
    )


def total_pages(total: int, page_size: int) -> int:
    return max(1, math.ceil(total / max(1, page_size)))
