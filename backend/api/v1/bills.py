"""FastAPI routes for AI Electricity Bill Scanner, review, confirmation, and billing analytics."""

from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from backend.core.config import settings
from backend.core.security import get_current_user, require_roles
from backend.db.models import BillProviderConfig
from backend.db.session import get_db, get_session_factory
from backend.schemas.bills import (
    BillConfirmRequest,
    BillExtractionResponse,
    BillHistoryResponse,
    BillPredictionRequest,
    BillPredictionResponse,
    BillProviderConfigOut,
    BillReviewRequest,
    BillSettingsUpdateRequest,
    BillStatusResponse,
    BillUploadResponse,
    ProviderTariffOut,
    ProviderTariffUpdateRequest,
)
from backend.services.bill_prediction_service import (
    list_provider_tariffs,
    predict_upcoming_bill,
    update_provider_tariff,
)
from backend.services.bill_security import BillSecurityError
from backend.services.bill_service import (
    apply_bill_review,
    apply_retention_cleanup,
    confirm_bill_submission,
    create_and_process_bill_submission,
    get_bill_extraction_detail,
    get_bill_preview_png,
    get_bill_status_info,
    get_verified_billing_analytics,
    list_bill_history,
    seed_bill_providers,
)

router = APIRouter(
    prefix="/api/v1/bills",
    tags=["Electricity Bills"],
    dependencies=[Depends(get_current_user)],
)


@router.post("/upload", response_model=BillUploadResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload_bill(
    file: UploadFile = File(...),
    current_user: Any = Depends(get_current_user),
    db: Session = Depends(get_db),
    session_factory: sessionmaker = Depends(get_session_factory),
) -> BillUploadResponse:
    raw_bytes = await file.read()
    filename = file.filename or "electricity_bill"
    try:
        sub = create_and_process_bill_submission(
            db=db,
            current_user=current_user,
            filename=filename,
            content_bytes=raw_bytes,
            content_type=file.content_type,
            session_factory=session_factory,
        )
    except BillSecurityError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    dup_warn = (
        f"Warning: This bill matches an earlier submission (#{sub.duplicate_of_id})."
        if sub.is_duplicate and sub.duplicate_of_id
        else None
    )
    return BillUploadResponse(
        bill_id=sub.id,
        job_id=sub.job_id,
        status=sub.status,
        is_duplicate=sub.is_duplicate,
        duplicate_of_id=sub.duplicate_of_id,
        duplicate_warning=dup_warn,
        message="Bill uploaded securely and extraction started.",
    )


@router.get("/history", response_model=BillHistoryResponse)
def read_bill_history(
    current_user: Any = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BillHistoryResponse:
    return BillHistoryResponse(**list_bill_history(db, current_user=current_user))


@router.get("/analytics/summary")
def read_verified_billing_analytics(
    current_user: Any = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    return get_verified_billing_analytics(db, current_user=current_user)


@router.get(
    "/settings/providers",
    response_model=List[BillProviderConfigOut],
    dependencies=[Depends(require_roles("Admin"))],
)
def list_provider_configs(db: Session = Depends(get_db)) -> List[BillProviderConfigOut]:
    seed_bill_providers(db)
    rows = list(db.scalars(select(BillProviderConfig).order_by(BillProviderConfig.priority_order)).all())
    return [
        BillProviderConfigOut(
            id=r.id,
            provider_code=r.provider_code,
            display_name=r.display_name,
            country=r.country,
            state_region=r.state_region,
            default_currency=r.default_currency,
            priority_order=r.priority_order,
            is_enabled=r.is_enabled,
        )
        for r in rows
    ]


@router.put("/settings", dependencies=[Depends(require_roles("Admin"))])
def update_bill_settings(
    payload: BillSettingsUpdateRequest,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    settings.bill_retention_days = int(payload.retention_days)
    settings.bill_max_file_mb = int(payload.max_file_mb)
    purged = apply_retention_cleanup(db, retention_days=int(payload.retention_days))
    return {
        "retention_days": settings.bill_retention_days,
        "max_file_mb": settings.bill_max_file_mb,
        "purged_expired_bills": purged,
    }


@router.get("/tariffs", response_model=List[ProviderTariffOut])
def read_provider_tariffs(db: Session = Depends(get_db)) -> List[ProviderTariffOut]:
    return [ProviderTariffOut(**row) for row in list_provider_tariffs(db)]


@router.put(
    "/tariffs/{provider_code}",
    response_model=ProviderTariffOut,
    dependencies=[Depends(require_roles("Admin", "Operator"))],
)
def save_provider_tariff(
    provider_code: str,
    payload: ProviderTariffUpdateRequest,
    db: Session = Depends(get_db),
) -> ProviderTariffOut:
    return ProviderTariffOut(**update_provider_tariff(db, provider_code, payload))


@router.post("/predict", response_model=BillPredictionResponse)
def generate_bill_prediction(
    payload: BillPredictionRequest,
    current_user: Any = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BillPredictionResponse:
    return predict_upcoming_bill(db, current_user=current_user, req=payload)


@router.get("/{bill_id}/status", response_model=BillStatusResponse)
def read_bill_status(
    bill_id: int,
    current_user: Any = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BillStatusResponse:
    return BillStatusResponse(**get_bill_status_info(db, bill_id=bill_id, current_user=current_user))


@router.get("/{bill_id}/extraction", response_model=BillExtractionResponse)
def read_bill_extraction(
    bill_id: int,
    current_user: Any = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BillExtractionResponse:
    return BillExtractionResponse(**get_bill_extraction_detail(db, bill_id=bill_id, current_user=current_user))


@router.put("/{bill_id}/review", response_model=BillExtractionResponse)
def review_bill_extraction(
    bill_id: int,
    payload: BillReviewRequest,
    current_user: Any = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BillExtractionResponse:
    return BillExtractionResponse(
        **apply_bill_review(db, bill_id=bill_id, review=payload, current_user=current_user)
    )


@router.post("/{bill_id}/confirm", response_model=BillExtractionResponse)
def confirm_bill(
    bill_id: int,
    payload: BillConfirmRequest,
    current_user: Any = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BillExtractionResponse:
    return BillExtractionResponse(
        **confirm_bill_submission(db, bill_id=bill_id, req=payload, current_user=current_user)
    )


@router.get("/{bill_id}/document")
def preview_bill_document(
    bill_id: int,
    current_user: Any = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    png_bytes = get_bill_preview_png(db, bill_id=bill_id, current_user=current_user)
    return Response(content=png_bytes, media_type="image/png")
