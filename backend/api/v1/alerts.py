"""FastAPI routes for Smart Energy Alert System: evaluation, thresholds, and triage."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.core.security import get_current_user, require_roles
from backend.db.repositories import get_dataset_or_none
from backend.db.session import get_db
from backend.schemas.alerts import (
    AlertThresholdConfigUpdate,
    SmartAlertsOverviewResponse,
    SmartAlertStatusUpdateRequest,
    SmartEnergyAlertOut,
)
from backend.services.alert_service import (
    evaluate_and_sync_alerts,
    get_smart_alerts_overview,
    update_alert_config,
    update_smart_alert_status,
)
from backend.services.anomaly_service import detect_and_persist_anomalies

router = APIRouter(
    prefix="/api/v1",
    tags=["Smart Energy Alerts"],
    dependencies=[Depends(get_current_user)],
)


@router.get("/datasets/{dataset_id}/alerts", response_model=SmartAlertsOverviewResponse)
def read_dataset_alerts(
    dataset_id: int,
    db: Session = Depends(get_db),
) -> SmartAlertsOverviewResponse:
    return SmartAlertsOverviewResponse(**get_smart_alerts_overview(db, dataset_id))


@router.post(
    "/datasets/{dataset_id}/alerts/evaluate",
    dependencies=[Depends(require_roles("Admin", "Operator"))],
)
def run_alert_evaluation(
    dataset_id: int,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    ds = get_dataset_or_none(db, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")
    anom_res = detect_and_persist_anomalies(db, dataset_id)
    alert_res = evaluate_and_sync_alerts(db, dataset_id)
    return {"anomalies": anom_res, "alerts": alert_res}


@router.put(
    "/datasets/{dataset_id}/alerts/config",
    dependencies=[Depends(require_roles("Admin", "Operator"))],
)
def save_alert_config(
    dataset_id: int,
    payload: AlertThresholdConfigUpdate,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    return update_alert_config(db, dataset_id, payload)


@router.patch(
    "/alerts/{alert_id}",
    response_model=SmartEnergyAlertOut,
    dependencies=[Depends(require_roles("Admin", "Operator"))],
)
def patch_alert_status(
    alert_id: int,
    payload: SmartAlertStatusUpdateRequest,
    current_user: Any = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SmartEnergyAlertOut:
    actor = str(getattr(current_user, "username", "operator"))
    return SmartEnergyAlertOut(
        **update_smart_alert_status(
            db=db,
            alert_id=alert_id,
            new_status=payload.status,
            operator_note=payload.operator_note,
            actor_username=actor,
        )
    )
