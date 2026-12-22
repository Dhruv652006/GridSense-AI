"""Dataset management, CSV upload, simulation, and paginated readings endpoints."""

from __future__ import annotations

from typing import Optional

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy.orm import Session

from backend.core.cache import compute_cache
from backend.core.security import get_current_user, require_roles
from backend.db.models import Dataset
from backend.db.repositories import (
    get_dataset_or_none,
    get_readings_paginated,
    list_datasets_paginated,
    total_pages,
)
from backend.db.session import get_db
from backend.schemas.common import PaginatedResponse
from backend.schemas.datasets import (
    DatasetIngestResponse,
    DatasetSummaryOut,
    ManualDatasetRequest,
    ReadingRowOut,
    SimulateDatasetRequest,
)
from backend.schemas.ml import TrainForecastRequest
from backend.schemas.phase4 import OptimizationRequest
from backend.services.anomaly_service import detect_and_persist_anomalies
from backend.services.ingestion_service import (
    DataValidationError,
    generate_simulated_dataset,
    persist_ingested_dataset,
    validate_csv_bytes,
    validate_dataframe,
)
from backend.services.ml_pipeline import train_and_persist_models
from backend.services.optimization_service import solve_and_persist_optimization

router = APIRouter(
    prefix="/api/v1/datasets",
    tags=["Datasets"],
    dependencies=[Depends(get_current_user)],
)


def _to_dataset_out(ds: Dataset) -> DatasetSummaryOut:
    return DatasetSummaryOut(
        id=ds.id,
        name=ds.name,
        source_type=ds.source_type,
        created_at=ds.created_at,
        raw_rows=ds.raw_rows,
        cleaned_rows=ds.cleaned_rows,
        unique_timestamps=ds.unique_timestamps,
        start_ts=ds.start_ts,
        end_ts=ds.end_ts,
        has_zone=ds.has_zone,
        has_equipment=ds.has_equipment,
        interval_hours=ds.interval_hours,
        summary=ds.summary_json or {},
    )


@router.get("", response_model=PaginatedResponse[DatasetSummaryOut])
def list_datasets(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> PaginatedResponse[DatasetSummaryOut]:
    rows, total = list_datasets_paginated(db, page=page, page_size=page_size)
    return PaginatedResponse(
        items=[_to_dataset_out(r) for r in rows],
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages(total, page_size),
    )


@router.get("/{dataset_id}", response_model=DatasetSummaryOut)
def get_dataset(dataset_id: int, db: Session = Depends(get_db)) -> DatasetSummaryOut:
    ds = get_dataset_or_none(db, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")
    return _to_dataset_out(ds)


@router.post("/upload", response_model=DatasetIngestResponse, status_code=status.HTTP_201_CREATED, dependencies=[Depends(require_roles("Admin"))])
async def upload_dataset(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> DatasetIngestResponse:
    raw_bytes = await file.read()
    filename = file.filename or "uploaded_dataset.csv"
    try:
        raw_df, validation_info = validate_csv_bytes(raw_bytes, source_name=filename)
        ds = persist_ingested_dataset(db, name=filename, source_type="csv_upload", raw_df=raw_df)
    except DataValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    compute_cache.invalidate_dataset(ds.id)
    return DatasetIngestResponse(dataset=_to_dataset_out(ds), ingestion_report=validation_info)


@router.post("/simulate", response_model=DatasetIngestResponse, status_code=status.HTTP_201_CREATED, dependencies=[Depends(require_roles("Admin"))])
def simulate_dataset(
    payload: SimulateDatasetRequest,
    db: Session = Depends(get_db),
) -> DatasetIngestResponse:
    try:
        raw_df, info = generate_simulated_dataset(
            days=payload.days,
            interval_minutes=payload.interval_minutes,
            base_load_kw=payload.base_load_kw,
            include_zones=payload.include_zones,
            anomaly_rate=payload.anomaly_rate,
            seed=payload.seed,
        )
        name = payload.name or f"simulated_{payload.days}d_{payload.interval_minutes}m.csv"
        ds = persist_ingested_dataset(db, name=name, source_type="simulated", raw_df=raw_df)
    except DataValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    compute_cache.invalidate_dataset(ds.id)
    return DatasetIngestResponse(dataset=_to_dataset_out(ds), ingestion_report=info)


@router.post("/manual", response_model=DatasetIngestResponse, status_code=status.HTTP_201_CREATED)
def create_manual_dataset(
    payload: ManualDatasetRequest,
    db: Session = Depends(get_db),
) -> DatasetIngestResponse:
    """Allow any signed-in user (including Viewers) to enter readings directly without a CSV file."""
    rows = [r.model_dump() for r in payload.readings]
    raw_df = pd.DataFrame(rows)
    clean_name = payload.name.strip() or "My_Building_Readings"
    try:
        validated_df, validation_info = validate_dataframe(raw_df, source_name=clean_name)
        ds = persist_ingested_dataset(db, name=clean_name, source_type="manual", raw_df=validated_df)
    except DataValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if payload.auto_analyze:
        try:
            if ds.unique_timestamps >= 12:
                detect_and_persist_anomalies(db, ds.id, contamination=0.05, z_threshold=2.8)
        except Exception:
            pass
        try:
            if ds.unique_timestamps >= 32:
                train_and_persist_models(
                    db,
                    ds,
                    TrainForecastRequest(model_types=["RandomForest"], horizon_hours=24),
                )
        except Exception:
            pass
        try:
            solve_and_persist_optimization(db, ds.id, OptimizationRequest())
        except Exception:
            pass

    compute_cache.invalidate_dataset(ds.id)
    return DatasetIngestResponse(dataset=_to_dataset_out(ds), ingestion_report=validation_info)


@router.delete("/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT, dependencies=[Depends(require_roles("Admin"))])
def delete_dataset(dataset_id: int, db: Session = Depends(get_db)) -> None:
    ds = get_dataset_or_none(db, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")
    db.delete(ds)
    db.commit()
    compute_cache.invalidate_dataset(dataset_id)


@router.get("/{dataset_id}/readings", response_model=PaginatedResponse[ReadingRowOut])
def get_dataset_readings(
    dataset_id: int,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=500),
    zone: Optional[str] = Query(default=None),
    equipment: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
) -> PaginatedResponse[ReadingRowOut]:
    ds = get_dataset_or_none(db, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")
    rows, total = get_readings_paginated(
        db, dataset_id=dataset_id, page=page, page_size=page_size, zone=zone, equipment=equipment
    )
    items = [
        ReadingRowOut(
            id=r.id,
            timestamp=r.timestamp,
            building_zone=r.building_zone,
            equipment=r.equipment,
            energy_kwh=r.energy_kwh,
            power_kw=r.power_kw,
            outdoor_temp_c=r.outdoor_temp_c,
            occupancy_pct=r.occupancy_pct,
            hour=r.hour,
            is_weekend=r.is_weekend,
        )
        for r in rows
    ]
    return PaginatedResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages(total, page_size),
    )
