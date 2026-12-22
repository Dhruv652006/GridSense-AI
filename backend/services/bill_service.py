"""Electricity Bill Scanner service: upload, OCR pipeline, review, confirm, RBAC & analytics."""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import HTTPException, status
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session, sessionmaker

from backend.core.config import settings
from backend.core.jobs import job_manager
from backend.db.models import (
    BackgroundJob,
    BillAuditLog,
    BillExtraction,
    BillFieldVerification,
    BillProviderConfig,
    BillSubmission,
    User,
)
from backend.schemas.bills import (
    BillConfirmRequest,
    BillReviewRequest,
    ExtractedBillPayload,
    ExtractedField,
)
from backend.services.bill_ai_extractor import (
    PROVIDER_CATALOG,
    extract_structured_bill,
    validate_bill_consistency,
)
from backend.services.bill_preprocess import load_bill_pages, render_first_page_preview_png
from backend.services.bill_security import (
    compute_sha256,
    delete_stored_bill,
    encrypt_and_store_bill,
    load_decrypted_bill,
    mask_sensitive_identifier,
    validate_and_scan_bill_bytes,
)
from backend.services.ocr_service import run_ocr_on_pages


DEFAULT_PROVIDERS = [
    ("BESCOM", "BESCOM (Bangalore Electricity Supply Company)", "India", "Karnataka", "INR", 1),
    ("MESCOM", "MESCOM (Mangalore Electricity Supply Company)", "India", "Karnataka", "INR", 2),
    ("HESCOM", "HESCOM (Hubli Electricity Supply Company)", "India", "Karnataka", "INR", 3),
    ("GESCOM", "GESCOM (Gulbarga Electricity Supply Company)", "India", "Karnataka", "INR", 4),
    ("CESC_KA", "CESC Karnataka (Chamundeshwari Electricity Supply Corp.)", "India", "Karnataka", "INR", 5),
    ("GENERIC_INDIA", "Other Indian Electricity Providers", "India", "All States", "INR", 20),
    ("GENERIC_INTL", "International Electricity Providers", "Global", "All Regions", "USD", 30),
]


def seed_bill_providers(db: Session) -> None:
    """Seed prioritized Indian & international electricity provider configs if empty."""
    existing = int(db.scalar(select(func.count()).select_from(BillProviderConfig)) or 0)
    if existing > 0:
        return
    for code, name, country, state, curr, prio in DEFAULT_PROVIDERS:
        db.add(
            BillProviderConfig(
                provider_code=code,
                display_name=name,
                country=country,
                state_region=state,
                default_currency=curr,
                priority_order=prio,
                is_enabled=True,
            )
        )
    db.commit()


def _resolve_actor_user_id(db: Session, current_user: Any) -> int:
    uid = int(getattr(current_user, "id", 0) or 0)
    if uid > 0:
        return uid
    fallback = db.scalars(select(User).order_by(User.id)).first()
    return int(fallback.id) if fallback else 1


def _assert_bill_access(bill: BillSubmission, current_user: Any, write: bool = False) -> None:
    """Enforce server-side ownership & RBAC checks."""
    role = str(getattr(current_user, "role", "Viewer"))
    uid = int(getattr(current_user, "id", 0) or 0)
    if role == "Admin":
        return
    if role == "Operator":
        # Operators can view and review flagged/all submissions
        return
    # Viewer: strictly own submissions only
    if bill.user_id != uid:
        action_word = "modify" if write else "view"
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"You can only {action_word} your own electricity bill submissions.",
        )


def _compute_bill_fingerprint(
    provider: Optional[str], bill_id: Optional[str], start_date: Optional[str], end_date: Optional[str]
) -> Optional[str]:
    if not provider or not (bill_id or (start_date and end_date)):
        return None
    raw = f"{str(provider).strip().lower()}|{str(bill_id or '').strip().lower()}|{start_date or ''}|{end_date or ''}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _sync_field_verifications(db: Session, submission_id: int, payload: ExtractedBillPayload) -> None:
    existing = db.scalars(
        select(BillFieldVerification).where(BillFieldVerification.submission_id == submission_id)
    ).all()
    for row in existing:
        db.delete(row)

    for section_name in ("provider", "meter", "energy", "financial"):
        sec = getattr(payload, section_name)
        for fname in type(sec).model_fields:
            f: ExtractedField = getattr(sec, fname)
            val_str = None if f.value is None else str(f.value)[:250]
            db.add(
                BillFieldVerification(
                    submission_id=submission_id,
                    section=section_name,
                    field_name=fname,
                    extracted_value=val_str,
                    verified_value=val_str if f.verification_status in ("corrected", "confirmed") else None,
                    evidence=f.evidence[:250] if f.evidence else None,
                    confidence=float(f.confidence),
                    verification_status=f.verification_status,
                )
            )


def _add_audit(
    db: Session, submission_id: int, user_id: int, username: str, action: str, details: Dict[str, Any]
) -> None:
    db.add(
        BillAuditLog(
            submission_id=submission_id,
            actor_user_id=user_id,
            actor_username=username,
            action=action,
            details_json=details,
        )
    )


def create_and_process_bill_submission(
    db: Session,
    current_user: Any,
    filename: str,
    content_bytes: bytes,
    content_type: Optional[str],
    session_factory: sessionmaker,
) -> BillSubmission:
    """Validate, encrypt, detect duplicates, store submission, and launch async OCR+AI job."""
    safe_name, ext, mime_type = validate_and_scan_bill_bytes(
        filename=filename, content_bytes=content_bytes, content_type=content_type
    )
    sha256 = compute_sha256(content_bytes)

    dup_existing = db.scalars(
        select(BillSubmission)
        .where(BillSubmission.file_sha256 == sha256)
        .order_by(BillSubmission.id)
    ).first()

    secure_ref = encrypt_and_store_bill(content_bytes, ext=ext)
    actor_uid = _resolve_actor_user_id(db, current_user)
    actor_name = str(getattr(current_user, "username", "user"))

    submission = BillSubmission(
        user_id=actor_uid,
        owner_username=actor_name,
        original_filename=safe_name,
        mime_type=mime_type,
        file_size_bytes=len(content_bytes),
        secure_file_ref=secure_ref,
        file_sha256=sha256,
        is_duplicate=dup_existing is not None,
        duplicate_of_id=dup_existing.id if dup_existing is not None else None,
        status="Uploaded",
        data_quality="Needs attention",
    )
    db.add(submission)
    db.commit()
    db.refresh(submission)

    _add_audit(
        db,
        submission.id,
        actor_uid,
        actor_name,
        "uploaded",
        {"filename": safe_name, "size_bytes": len(content_bytes), "is_duplicate": submission.is_duplicate},
    )
    db.commit()

    sub_id = submission.id

    def _worker(worker_db: Session, progress_cb: Callable[[int, str], None]) -> Dict[str, Any]:
        return process_bill_extraction_sync(worker_db, sub_id, progress_cb=progress_cb)

    job = job_manager.submit(
        db=db,
        job_type="bill_scan",
        dataset_id=None,
        worker_fn=_worker,
        session_factory=session_factory,
    )
    submission.job_id = job.job_id
    db.commit()
    db.refresh(submission)
    return submission


def process_bill_extraction_sync(
    db: Session,
    submission_id: int,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> Dict[str, Any]:
    """Run PDF/image preprocessing -> OCR -> AI structured extraction -> DB persistence."""
    sub = db.get(BillSubmission, submission_id)
    if sub is None:
        raise ValueError(f"Bill submission {submission_id} not found.")

    try:
        sub.status = "Processing"
        sub.updated_at = datetime.now(timezone.utc)
        db.commit()

        if progress_cb:
            progress_cb(20, "Reading your bill")

        raw_bytes = load_decrypted_bill(sub.secure_file_ref)
        ext = Path(sub.original_filename).suffix.lower() or ".png"
        pages_bgr, native_texts, pre_meta = load_bill_pages(raw_bytes, ext=ext)

        ocr_res = run_ocr_on_pages(pages_bgr, native_texts=native_texts)
        sub.ocr_engine = ocr_res["ocr_engine"]
        _add_audit(
            db,
            sub.id,
            sub.user_id,
            sub.owner_username,
            "ocr_completed",
            {"ocr_engine": ocr_res["ocr_engine"], "avg_confidence": ocr_res["avg_ocr_confidence"]},
        )

        if progress_cb:
            progress_cb(55, "Identifying electricity information")

        ai_res = extract_structured_bill(
            raw_ocr_text=ocr_res["text"],
            avg_ocr_confidence=ocr_res["avg_ocr_confidence"],
            blur_warning=bool(pre_meta.get("blur_warning", False)),
        )
        payload: ExtractedBillPayload = ai_res["payload"]

        if progress_cb:
            progress_cb(80, "Checking extracted values")

        sub.ai_engine = ai_res["ai_engine"]
        sub.provider_name = _str_or_none(payload.provider.electricity_provider.value)
        sub.country = _str_or_none(payload.provider.country.value)
        sub.state_region = _str_or_none(payload.provider.state_region.value)
        sub.tariff_category = _str_or_none(payload.provider.tariff_category.value)
        sub.bill_id_masked = _str_or_none(payload.provider.bill_id_number.value)
        sub.billing_start_date = _str_or_none(payload.energy.billing_start_date.value)
        sub.billing_end_date = _str_or_none(payload.energy.billing_end_date.value)
        sub.billing_days = _int_or_none(payload.energy.billing_days.value)
        sub.total_kwh = _float_or_none(payload.energy.total_kwh.value)
        sub.total_amount = _float_or_none(payload.financial.total_bill_amount.value)
        sub.currency = _str_or_none(payload.financial.currency.value)
        sub.data_quality = ai_res["data_quality"]

        # Semantic duplicate detection using provider + bill_id + billing period
        fp = _compute_bill_fingerprint(
            sub.provider_name, sub.bill_id_masked, sub.billing_start_date, sub.billing_end_date
        )
        sub.bill_fingerprint = fp
        if fp and not sub.is_duplicate:
            prev_fp = db.scalars(
                select(BillSubmission)
                .where(BillSubmission.bill_fingerprint == fp, BillSubmission.id != sub.id)
                .order_by(BillSubmission.id)
            ).first()
            if prev_fp is not None:
                sub.is_duplicate = True
                sub.duplicate_of_id = prev_fp.id

        # Status progression: Extraction complete -> Needs correction or Awaiting confirmation
        sub.status = "Extraction complete"
        db.flush()
        sub.status = ai_res["recommended_status"]
        sub.updated_at = datetime.now(timezone.utc)

        ext_row = db.scalars(select(BillExtraction).where(BillExtraction.submission_id == sub.id)).first()
        if ext_row is None:
            ext_row = BillExtraction(submission_id=sub.id)
            db.add(ext_row)
        ext_row.masked_ocr_text = ai_res["masked_ocr_text"]
        ext_row.preprocessing_json = pre_meta
        ext_row.extracted_json = payload.model_dump()
        ext_row.validation_warnings_json = ai_res["validation_warnings"]
        ext_row.overall_confidence = ai_res["overall_confidence"]
        ext_row.updated_at = datetime.now(timezone.utc)

        _sync_field_verifications(db, sub.id, payload)
        _add_audit(
            db,
            sub.id,
            sub.user_id,
            sub.owner_username,
            "ai_extracted",
            {"status": sub.status, "data_quality": sub.data_quality, "confidence": ext_row.overall_confidence},
        )
        db.commit()

        if progress_cb:
            progress_cb(98, "Preparing your results")
        return {"bill_id": sub.id, "status": sub.status, "data_quality": sub.data_quality}
    except Exception as exc:
        db.rollback()
        failed = db.get(BillSubmission, submission_id)
        if failed is not None:
            failed.status = "Failed"
            failed.error_message = str(exc)
            failed.updated_at = datetime.now(timezone.utc)
            _add_audit(
                db,
                failed.id,
                failed.user_id,
                failed.owner_username,
                "failed",
                {"error": str(exc)},
            )
            db.commit()
        raise


def get_bill_status_info(db: Session, bill_id: int, current_user: Any) -> Dict[str, Any]:
    sub = db.get(BillSubmission, bill_id)
    if sub is None:
        raise HTTPException(status_code=404, detail=f"Bill {bill_id} not found.")
    _assert_bill_access(sub, current_user, write=False)

    progress_pct = 100 if sub.status in ("Needs correction", "Awaiting confirmation", "Confirmed") else 10
    stage = sub.status
    if sub.job_id:
        job = db.get(BackgroundJob, sub.job_id)
        if job is not None and sub.status in ("Uploaded", "Processing"):
            progress_pct = job.progress_pct
            stage = job.stage

    return {
        "bill_id": sub.id,
        "job_id": sub.job_id,
        "status": sub.status,
        "progress_pct": progress_pct,
        "stage": stage,
        "data_quality": sub.data_quality,
        "is_duplicate": sub.is_duplicate,
        "duplicate_of_id": sub.duplicate_of_id,
        "error_message": sub.error_message,
        "updated_at": sub.updated_at,
    }


def get_bill_extraction_detail(db: Session, bill_id: int, current_user: Any) -> Dict[str, Any]:
    sub = db.get(BillSubmission, bill_id)
    if sub is None:
        raise HTTPException(status_code=404, detail=f"Bill {bill_id} not found.")
    _assert_bill_access(sub, current_user, write=False)

    ext_row = db.scalars(select(BillExtraction).where(BillExtraction.submission_id == sub.id)).first()
    if ext_row is None:
        payload = ExtractedBillPayload()
        warnings: List[str] = []
        pre_info: Dict[str, Any] = {}
        masked_preview = ""
        overall_conf = 0.0
    else:
        raw_dict = ext_row.reviewed_json or ext_row.extracted_json or {}
        payload = ExtractedBillPayload.model_validate(raw_dict)
        warnings = list(ext_row.validation_warnings_json or [])
        pre_info = dict(ext_row.preprocessing_json or {})
        masked_preview = ext_row.masked_ocr_text or ""
        overall_conf = float(ext_row.overall_confidence or 0.0)

    dup_msg = (
        f"Possible duplicate of bill submission #{sub.duplicate_of_id}."
        if sub.is_duplicate and sub.duplicate_of_id
        else None
    )

    return {
        "bill_id": sub.id,
        "original_filename": sub.original_filename,
        "mime_type": sub.mime_type,
        "status": sub.status,
        "data_quality": sub.data_quality,
        "overall_confidence": overall_conf,
        "is_duplicate": sub.is_duplicate,
        "duplicate_of_id": sub.duplicate_of_id,
        "duplicate_warning": dup_msg,
        "ocr_engine": sub.ocr_engine,
        "ai_engine": sub.ai_engine,
        "preprocessing_info": pre_info,
        "masked_ocr_preview": masked_preview,
        "extracted": payload,
        "validation_warnings": warnings,
        "owner_username": sub.owner_username,
        "submitted_at": sub.submitted_at,
        "confirmed_at": sub.confirmed_at,
    }


def apply_bill_review(
    db: Session, bill_id: int, review: BillReviewRequest, current_user: Any
) -> Dict[str, Any]:
    """Apply user edits to extracted fields, re-run consistency checks, and persist review."""
    sub = db.get(BillSubmission, bill_id)
    if sub is None:
        raise HTTPException(status_code=404, detail=f"Bill {bill_id} not found.")
    _assert_bill_access(sub, current_user, write=True)

    ext_row = db.scalars(select(BillExtraction).where(BillExtraction.submission_id == sub.id)).first()
    if ext_row is None:
        raise HTTPException(status_code=400, detail="Bill extraction has not completed yet.")

    current_dict = ext_row.reviewed_json or ext_row.extracted_json or {}
    payload = ExtractedBillPayload.model_validate(current_dict)

    mapping = {
        "provider": ("electricity_provider", "country", "state_region", "tariff_category", "bill_id_number"),
        "meter": ("meter_number", "previous_reading", "current_reading", "reading_dates", "meter_multiplier"),
        "energy": ("total_kwh", "billing_start_date", "billing_end_date", "billing_days", "previous_period_kwh", "exported_kwh"),
        "financial": ("currency", "total_bill_amount", "energy_charges", "fixed_charges", "taxes", "additional_charges", "payment_due_date"),
    }

    review_data = review.model_dump(exclude_unset=True)
    changed_fields: List[str] = []

    for section_name, field_names in mapping.items():
        sec = getattr(payload, section_name)
        for fname in field_names:
            if fname in review_data:
                new_val = review_data[fname]
                if fname in ("bill_id_number", "meter_number") and isinstance(new_val, str):
                    new_val = mask_sensitive_identifier(new_val)
                old_field: ExtractedField = getattr(sec, fname)
                if old_field.value != new_val:
                    changed_fields.append(fname)
                    setattr(
                        sec,
                        fname,
                        ExtractedField(
                            value=new_val,
                            evidence="User reviewed/edited" if new_val is not None else None,
                            confidence=1.0 if new_val is not None else 0.0,
                            verification_status="corrected" if new_val is not None else "missing",
                        ),
                    )

    validated, warnings, data_quality, overall_conf, next_status = validate_bill_consistency(
        payload, blur_warning=bool((ext_row.preprocessing_json or {}).get("blur_warning", False))
    )

    ext_row.reviewed_json = validated.model_dump()
    ext_row.validation_warnings_json = warnings
    ext_row.overall_confidence = overall_conf
    ext_row.updated_at = datetime.now(timezone.utc)

    sub.provider_name = _str_or_none(validated.provider.electricity_provider.value)
    sub.country = _str_or_none(validated.provider.country.value)
    sub.state_region = _str_or_none(validated.provider.state_region.value)
    sub.tariff_category = _str_or_none(validated.provider.tariff_category.value)
    sub.bill_id_masked = _str_or_none(validated.provider.bill_id_number.value)
    sub.billing_start_date = _str_or_none(validated.energy.billing_start_date.value)
    sub.billing_end_date = _str_or_none(validated.energy.billing_end_date.value)
    sub.billing_days = _int_or_none(validated.energy.billing_days.value)
    sub.total_kwh = _float_or_none(validated.energy.total_kwh.value)
    sub.total_amount = _float_or_none(validated.financial.total_bill_amount.value)
    sub.currency = _str_or_none(validated.financial.currency.value)
    sub.data_quality = data_quality
    sub.status = next_status
    sub.updated_at = datetime.now(timezone.utc)

    _sync_field_verifications(db, sub.id, validated)
    actor_uid = _resolve_actor_user_id(db, current_user)
    actor_name = str(getattr(current_user, "username", "user"))
    _add_audit(db, sub.id, actor_uid, actor_name, "reviewed", {"changed_fields": changed_fields, "status": sub.status})
    db.commit()

    return get_bill_extraction_detail(db, sub.id, current_user)


def confirm_bill_submission(
    db: Session, bill_id: int, req: BillConfirmRequest, current_user: Any
) -> Dict[str, Any]:
    """Verify required fields and lock bill submission into the Confirmed billing ledger."""
    sub = db.get(BillSubmission, bill_id)
    if sub is None:
        raise HTTPException(status_code=404, detail=f"Bill {bill_id} not found.")
    _assert_bill_access(sub, current_user, write=True)

    if not req.confirm_accurate:
        raise HTTPException(status_code=400, detail="Please confirm the bill information before saving.")

    ext_row = db.scalars(select(BillExtraction).where(BillExtraction.submission_id == sub.id)).first()
    if ext_row is None:
        raise HTTPException(status_code=400, detail="Cannot confirm before OCR extraction completes.")

    raw_dict = ext_row.reviewed_json or ext_row.extracted_json or {}
    payload = ExtractedBillPayload.model_validate(raw_dict)
    validated, warnings, data_quality, overall_conf, _ = validate_bill_consistency(payload)

    missing_req = []
    if not validated.provider.electricity_provider.value:
        missing_req.append("Electricity provider")
    if not validated.energy.total_kwh.value or float(validated.energy.total_kwh.value) <= 0:
        missing_req.append("Total electricity consumption (kWh)")
    if not validated.energy.billing_start_date.value:
        missing_req.append("Billing start date")
    if not validated.energy.billing_end_date.value:
        missing_req.append("Billing end date")

    if missing_req:
        raise HTTPException(
            status_code=422,
            detail=f"Please review and fill required field(s) before confirming: {', '.join(missing_req)}.",
        )

    # Reject invalid date ordering or negative readings
    if validated.energy.billing_end_date.verification_status == "invalid" or validated.meter.current_reading.verification_status == "invalid":
        raise HTTPException(
            status_code=422,
            detail="Please fix invalid billing dates or meter readings before confirming.",
        )

    for section_name in ("provider", "meter", "energy", "financial"):
        sec = getattr(validated, section_name)
        for fname in type(sec).model_fields:
            f: ExtractedField = getattr(sec, fname)
            if f.value is not None:
                f.verification_status = "confirmed"

    ext_row.reviewed_json = validated.model_dump()
    ext_row.validation_warnings_json = warnings
    ext_row.overall_confidence = overall_conf
    ext_row.updated_at = datetime.now(timezone.utc)

    actor_uid = _resolve_actor_user_id(db, current_user)
    actor_name = str(getattr(current_user, "username", "user"))
    now = datetime.now(timezone.utc)

    sub.status = "Confirmed"
    sub.data_quality = "Complete" if data_quality != "Needs attention" else "Partially complete"
    sub.confirmed_at = now
    sub.confirmed_by_user_id = actor_uid
    sub.updated_at = now

    _sync_field_verifications(db, sub.id, validated)
    _add_audit(
        db,
        sub.id,
        actor_uid,
        actor_name,
        "confirmed",
        {"note": req.note, "total_kwh": sub.total_kwh, "total_amount": sub.total_amount},
    )
    db.commit()
    return get_bill_extraction_detail(db, sub.id, current_user)


def list_bill_history(db: Session, current_user: Any) -> Dict[str, Any]:
    """List submissions scoped by RBAC (Viewer sees own; Operator/Admin see all)."""
    role = str(getattr(current_user, "role", "Viewer"))
    uid = int(getattr(current_user, "id", 0) or 0)

    stmt = select(BillSubmission).order_by(desc(BillSubmission.submitted_at), desc(BillSubmission.id))
    if role == "Viewer":
        stmt = stmt.where(BillSubmission.user_id == uid)
    rows = list(db.scalars(stmt.limit(100)).all())
    items = [
        {
            "bill_id": r.id,
            "user_id": r.user_id,
            "owner_username": r.owner_username,
            "original_filename": r.original_filename,
            "provider_name": r.provider_name,
            "country": r.country,
            "billing_start_date": r.billing_start_date,
            "billing_end_date": r.billing_end_date,
            "total_kwh": r.total_kwh,
            "total_amount": r.total_amount,
            "currency": r.currency,
            "status": r.status,
            "data_quality": r.data_quality,
            "is_duplicate": r.is_duplicate,
            "submitted_at": r.submitted_at,
            "confirmed_at": r.confirmed_at,
        }
        for r in rows
    ]
    return {"items": items, "total": len(items)}


def get_bill_preview_png(db: Session, bill_id: int, current_user: Any) -> bytes:
    """Decrypt stored private document and render first page PNG for authenticated user."""
    sub = db.get(BillSubmission, bill_id)
    if sub is None:
        raise HTTPException(status_code=404, detail=f"Bill {bill_id} not found.")
    _assert_bill_access(sub, current_user, write=False)

    raw_bytes = load_decrypted_bill(sub.secure_file_ref)
    ext = Path(sub.original_filename).suffix.lower() or ".png"
    return render_first_page_preview_png(raw_bytes, ext=ext)


def get_verified_billing_analytics(db: Session, current_user: Any) -> Dict[str, Any]:
    """Compute verified monthly billing analytics strictly separated from hourly telemetry.

    Only CONFIRMED bill submissions enter this ledger; Viewers see their own confirmed bills,
    while Operators/Admins see organization-wide confirmed bills.
    """
    role = str(getattr(current_user, "role", "Viewer"))
    uid = int(getattr(current_user, "id", 0) or 0)

    stmt = (
        select(BillSubmission)
        .where(BillSubmission.status == "Confirmed")
        .order_by(BillSubmission.billing_start_date, BillSubmission.id)
    )
    if role == "Viewer":
        stmt = stmt.where(BillSubmission.user_id == uid)

    confirmed = list(db.scalars(stmt).all())
    if not confirmed:
        return {
            "confirmed_bill_count": 0,
            "total_billed_kwh": 0.0,
            "total_cost_by_currency": {},
            "estimated_carbon_kg": 0.0,
            "avg_daily_kwh": 0.0,
            "period_over_period_pct": None,
            "periods": [],
            "providers": [],
            "note": "No verified electricity bills confirmed yet.",
        }

    total_kwh = 0.0
    total_days = 0
    cost_by_curr: Dict[str, float] = {}
    carbon_kg = 0.0
    provider_totals: Dict[str, float] = {}
    periods = []

    for b in confirmed:
        kwh = float(b.total_kwh or 0.0)
        days = int(b.billing_days or 30)
        amt = float(b.total_amount or 0.0)
        curr = b.currency or ("INR" if (b.country or "").lower() == "india" else "USD")
        factor = 0.716 if (b.country or "").lower() == "india" else settings.default_carbon_factor_kg_per_kwh

        total_kwh += kwh
        total_days += max(1, days)
        if amt > 0:
            cost_by_curr[curr] = round(cost_by_curr.get(curr, 0.0) + amt, 2)
        carbon_kg += kwh * factor
        prov = b.provider_name or "Unknown Provider"
        provider_totals[prov] = round(provider_totals.get(prov, 0.0) + kwh, 2)

        periods.append(
            {
                "bill_id": b.id,
                "provider": prov,
                "period_label": f"{b.billing_start_date or '?'} → {b.billing_end_date or '?'}",
                "billing_start_date": b.billing_start_date,
                "billing_end_date": b.billing_end_date,
                "billing_days": days,
                "total_kwh": round(kwh, 2),
                "daily_avg_kwh": round(kwh / max(1, days), 2),
                "total_amount": round(amt, 2) if amt > 0 else None,
                "currency": curr,
                "carbon_kg": round(kwh * factor, 2),
                "owner_username": b.owner_username,
            }
        )

    pct_change = None
    if len(periods) >= 2 and periods[-2]["total_kwh"] > 0:
        pct_change = round(
            ((periods[-1]["total_kwh"] - periods[-2]["total_kwh"]) / periods[-2]["total_kwh"]) * 100.0,
            1,
        )

    return {
        "confirmed_bill_count": len(confirmed),
        "total_billed_kwh": round(total_kwh, 2),
        "total_cost_by_currency": cost_by_curr,
        "estimated_carbon_kg": round(carbon_kg, 2),
        "avg_daily_kwh": round(total_kwh / max(1, total_days), 2),
        "period_over_period_pct": pct_change,
        "periods": periods,
        "providers": [{"provider": k, "total_kwh": v} for k, v in provider_totals.items()],
        "note": "Verified monthly billing ledger (strictly separate from hourly interval telemetry).",
    }


def apply_retention_cleanup(db: Session, retention_days: int) -> int:
    """Delete unconfirmed/expired stored bill files older than configured retention window."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=retention_days)
    old_rows = list(
        db.scalars(select(BillSubmission).where(BillSubmission.submitted_at < cutoff)).all()
    )
    removed = 0
    for r in old_rows:
        delete_stored_bill(r.secure_file_ref)
        db.delete(r)
        removed += 1
    db.commit()
    return removed


def _str_or_none(v: Any) -> Optional[str]:
    if v is None:
        return None
    s = str(v).strip()
    return s if s else None


def _float_or_none(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _int_or_none(v: Any) -> Optional[int]:
    if v is None:
        return None
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None
