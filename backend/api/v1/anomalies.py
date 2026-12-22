"""Anomaly Intelligence endpoints: ensemble detection, timeline, and triage updates."""

from __future__ import annotations

from typing import Optional

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.core.cache import compute_cache
from backend.core.security import get_current_user, require_roles
from backend.db.models import Anomaly, SmartEnergyAlert
from backend.db.repositories import (
    get_anomalies_paginated,
    get_dataset_or_none,
    load_building_series_df,
    total_pages,
)
from backend.db.session import get_db
from backend.schemas.ml import (
    AnomalyDetectRequest,
    AnomalyOut,
    AnomalyOverviewResponse,
    AnomalyUpdateRequest,
)
from backend.services.anomaly_service import detect_and_persist_anomalies

router = APIRouter(
    prefix="/api/v1",
    tags=["Anomalies"],
    dependencies=[Depends(get_current_user)],
)


def _to_anomaly_out(a: Anomaly) -> AnomalyOut:
    return AnomalyOut(
        id=a.id,
        timestamp=a.timestamp,
        actual_kwh=a.actual_kwh,
        power_kw=a.power_kw,
        expected_min_kwh=a.expected_min_kwh,
        expected_max_kwh=a.expected_max_kwh,
        anomaly_score=a.anomaly_score,
        z_score=a.z_score,
        detector_source=a.detector_source,
        anomaly_type=a.anomaly_type,
        severity=a.severity,
        status=a.status,
        explanation=a.explanation,
        drivers=a.drivers_json or {},
        operator_note=a.operator_note,
    )


@router.post("/datasets/{dataset_id}/anomalies/detect", dependencies=[Depends(require_roles("Admin", "Operator"))])
def run_anomaly_detection(
    dataset_id: int,
    payload: AnomalyDetectRequest,
    db: Session = Depends(get_db),
):
    ds = get_dataset_or_none(db, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")
    return detect_and_persist_anomalies(
        db=db,
        dataset_id=dataset_id,
        contamination=payload.contamination,
        z_threshold=payload.z_threshold,
    )


@router.get("/datasets/{dataset_id}/anomalies", response_model=AnomalyOverviewResponse)
def list_anomalies(
    dataset_id: int,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=200),
    severity: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
) -> AnomalyOverviewResponse:
    ds = get_dataset_or_none(db, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")

    rows, total = get_anomalies_paginated(
        db, dataset_id=dataset_id, page=page, page_size=page_size, severity=severity, status=status
    )

    all_anoms = list(db.scalars(select(Anomaly).where(Anomaly.dataset_id == dataset_id)).all())
    sev_counts: dict[str, int] = {"Critical": 0, "High": 0, "Medium": 0, "Low": 0}
    stat_counts: dict[str, int] = {"Open": 0, "Investigating": 0, "Resolved": 0}
    anom_map = {}
    for a in all_anoms:
        sev_counts[a.severity] = sev_counts.get(a.severity, 0) + 1
        stat_counts[a.status] = stat_counts.get(a.status, 0) + 1
        anom_map[pd.Timestamp(a.timestamp)] = a

    series_df = load_building_series_df(db, dataset_id)
    timeline = []
    if not series_df.empty:
        # Compute contextual envelope per (hour, is_weekend) so the timeline renders full shaded normal bounds
        env_stats = (
            series_df.groupby(["hour", "is_weekend"])["energy_consumption"]
            .agg(
                q10=lambda s: float(s.quantile(0.10)),
                med="median",
                q90=lambda s: float(s.quantile(0.90)),
            )
            .to_dict("index")
        )
        for row in series_df.tail(240).itertuples(index=False):
            ts = pd.Timestamp(row.timestamp)
            a_hit = anom_map.get(ts)
            st_row = env_stats.get((int(row.hour), int(row.is_weekend)), {})
            med_val = float(st_row.get("med", row.energy_consumption))
            env_min = round(max(0.0, float(st_row.get("q10", med_val * 0.8)) * 0.92), 2)
            env_max = round(float(st_row.get("q90", med_val * 1.2)) * 1.12, 2)
            timeline.append(
                {
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M"),
                    "hour": int(row.hour),
                    "actual_kwh": round(float(row.energy_consumption), 2),
                    "is_anomaly": a_hit is not None,
                    "severity": a_hit.severity if a_hit else None,
                    "expected_min": a_hit.expected_min_kwh if a_hit else env_min,
                    "expected_max": a_hit.expected_max_kwh if a_hit else env_max,
                }
            )

    return AnomalyOverviewResponse(
        dataset_id=dataset_id,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages(total, page_size),
        severity_counts=sev_counts,
        status_counts=stat_counts,
        items=[_to_anomaly_out(r) for r in rows],
        timeline_series=timeline,
    )


@router.patch("/anomalies/{anomaly_id}", response_model=AnomalyOut, dependencies=[Depends(require_roles("Admin", "Operator"))])
def update_anomaly_triage(
    anomaly_id: int,
    payload: AnomalyUpdateRequest,
    db: Session = Depends(get_db),
) -> AnomalyOut:
    anom = db.get(Anomaly, anomaly_id)
    if anom is None:
        raise HTTPException(status_code=404, detail=f"Anomaly {anomaly_id} not found.")
    anom.status = payload.status
    if payload.operator_note is not None:
        anom.operator_note = payload.operator_note
    linked_alerts = list(
        db.scalars(select(SmartEnergyAlert).where(SmartEnergyAlert.source_anomaly_id == anomaly_id)).all()
    )
    for sa in linked_alerts:
        sa.status = payload.status
        if payload.operator_note is not None:
            sa.operator_note = payload.operator_note
    db.commit()
    db.refresh(anom)
    compute_cache.invalidate_dataset(anom.dataset_id)
    return _to_anomaly_out(anom)
