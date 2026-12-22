"""Electricity Bill Prediction Service.

Estimates upcoming consumption and utility bills using verified scanned bills,
historical building telemetry (kept strictly separate from monthly bills),
provider-specific tariff configurations (prioritizing Karnataka DISCOMs:
BESCOM, MESCOM, HESCOM, GESCOM, CESC Karnataka), and existing optimization savings.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from fastapi import HTTPException
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend.db.models import (
    BillExtraction,
    BillProviderConfig,
    BillSubmission,
    Dataset,
    OptimizationRun,
    ProviderTariffConfig,
)
from backend.db.repositories import (
    get_active_model_version,
    get_dataset_or_none,
    get_forecast_points_for_model,
    get_latest_optimization_run,
    load_building_series_df,
)
from backend.schemas.bills import (
    BillComparisonItem,
    BillPredictionFactor,
    BillPredictionRequest,
    BillPredictionResponse,
    ProviderTariffUpdateRequest,
    RecommendationSavingsEstimate,
)
from backend.services.bill_ai_extractor import PROVIDER_CATALOG


def normalize_provider_code(raw_name: Optional[str]) -> Optional[str]:
    """Map provider display names or aliases onto canonical provider codes."""
    if not raw_name:
        return None
    text = str(raw_name).strip()
    if not text:
        return None
    upper = text.upper()
    for entry in PROVIDER_CATALOG:
        if entry["code"].upper() == upper:
            return entry["code"]
    for entry in PROVIDER_CATALOG:
        if entry["code"].upper() in upper or entry["name"].upper() in upper:
            return entry["code"]
    # Check CESC Karnataka specifically vs generic
    if "CESC" in upper and ("KARNATAKA" in upper or "MYSOR" in upper or "CHAMUNDESHWARI" in upper):
        return "CESC_KA"
    return None

# Prioritized Karnataka DISCOM default configurable tariff schedules (editable by Admin/Operator)
DEFAULT_TARIFF_SCHEDULES: List[Dict[str, Any]] = [
    {
        "provider_code": "BESCOM",
        "display_name": "BESCOM (Bangalore Electricity Supply Company)",
        "tariff_category": "LT-2 / LT-3 Karnataka Configurable Schedule",
        "country": "India",
        "state_region": "Karnataka",
        "currency": "INR",
        "slab_rates_json": [
            {"upto_kwh": 100.0, "rate_per_kwh": 4.75},
            {"upto_kwh": 200.0, "rate_per_kwh": 6.75},
            {"upto_kwh": None, "rate_per_kwh": 8.20},
        ],
        "fixed_charge": 210.0,
        "tax_pct": 9.0,
        "priority_order": 1,
        "source_note": "Configured BESCOM tariff schedule (editable in tariff settings)",
    },
    {
        "provider_code": "MESCOM",
        "display_name": "MESCOM (Mangalore Electricity Supply Company)",
        "tariff_category": "LT-2 / LT-3 Karnataka Configurable Schedule",
        "country": "India",
        "state_region": "Karnataka",
        "currency": "INR",
        "slab_rates_json": [
            {"upto_kwh": 100.0, "rate_per_kwh": 4.65},
            {"upto_kwh": 200.0, "rate_per_kwh": 6.65},
            {"upto_kwh": None, "rate_per_kwh": 8.05},
        ],
        "fixed_charge": 195.0,
        "tax_pct": 9.0,
        "priority_order": 2,
        "source_note": "Configured MESCOM tariff schedule (editable in tariff settings)",
    },
    {
        "provider_code": "HESCOM",
        "display_name": "HESCOM (Hubli Electricity Supply Company)",
        "tariff_category": "LT-2 / LT-3 Karnataka Configurable Schedule",
        "country": "India",
        "state_region": "Karnataka",
        "currency": "INR",
        "slab_rates_json": [
            {"upto_kwh": 100.0, "rate_per_kwh": 4.60},
            {"upto_kwh": 200.0, "rate_per_kwh": 6.60},
            {"upto_kwh": None, "rate_per_kwh": 8.00},
        ],
        "fixed_charge": 190.0,
        "tax_pct": 9.0,
        "priority_order": 3,
        "source_note": "Configured HESCOM tariff schedule (editable in tariff settings)",
    },
    {
        "provider_code": "GESCOM",
        "display_name": "GESCOM (Gulbarga Electricity Supply Company)",
        "tariff_category": "LT-2 / LT-3 Karnataka Configurable Schedule",
        "country": "India",
        "state_region": "Karnataka",
        "currency": "INR",
        "slab_rates_json": [
            {"upto_kwh": 100.0, "rate_per_kwh": 4.55},
            {"upto_kwh": 200.0, "rate_per_kwh": 6.55},
            {"upto_kwh": None, "rate_per_kwh": 7.95},
        ],
        "fixed_charge": 185.0,
        "tax_pct": 9.0,
        "priority_order": 4,
        "source_note": "Configured GESCOM tariff schedule (editable in tariff settings)",
    },
    {
        "provider_code": "CESC_KA",
        "display_name": "CESC Karnataka (Chamundeshwari Electricity Supply Corp.)",
        "tariff_category": "LT-2 / LT-3 Karnataka Configurable Schedule",
        "country": "India",
        "state_region": "Karnataka",
        "currency": "INR",
        "slab_rates_json": [
            {"upto_kwh": 100.0, "rate_per_kwh": 4.70},
            {"upto_kwh": 200.0, "rate_per_kwh": 6.70},
            {"upto_kwh": None, "rate_per_kwh": 8.10},
        ],
        "fixed_charge": 200.0,
        "tax_pct": 9.0,
        "priority_order": 5,
        "source_note": "Configured CESC Karnataka tariff schedule (editable in tariff settings)",
    },
]


def seed_provider_tariffs(db: Session) -> None:
    """Ensure prioritized Karnataka electricity provider tariff schedules exist."""
    existing = set(db.scalars(select(ProviderTariffConfig.provider_code)).all())
    added = False
    for row in DEFAULT_TARIFF_SCHEDULES:
        if row["provider_code"] not in existing:
            db.add(ProviderTariffConfig(**row))
            added = True
    if added:
        db.commit()


def _serialize_tariff(t: ProviderTariffConfig) -> Dict[str, Any]:
    return {
        "provider_code": t.provider_code,
        "display_name": t.display_name,
        "tariff_category": t.tariff_category,
        "country": t.country,
        "state_region": t.state_region,
        "currency": t.currency,
        "slab_rates": t.slab_rates_json or [],
        "fixed_charge": float(t.fixed_charge),
        "tax_pct": float(t.tax_pct),
        "priority_order": int(t.priority_order),
        "source_note": t.source_note,
        "updated_at": t.updated_at,
    }


def list_provider_tariffs(db: Session) -> List[Dict[str, Any]]:
    seed_provider_tariffs(db)
    rows = list(
        db.scalars(
            select(ProviderTariffConfig).order_by(
                ProviderTariffConfig.priority_order, ProviderTariffConfig.provider_code
            )
        ).all()
    )
    return [_serialize_tariff(r) for r in rows]


def update_provider_tariff(
    db: Session, provider_code: str, payload: ProviderTariffUpdateRequest
) -> Dict[str, Any]:
    seed_provider_tariffs(db)
    code = normalize_provider_code(provider_code) or provider_code.strip().upper()
    row = db.scalars(
        select(ProviderTariffConfig).where(ProviderTariffConfig.provider_code == code)
    ).first()
    slabs = [s.model_dump() for s in payload.slab_rates]

    if row is None:
        prov_cfg = db.scalars(
            select(BillProviderConfig).where(BillProviderConfig.provider_code == code)
        ).first()
        row = ProviderTariffConfig(
            provider_code=code,
            display_name=prov_cfg.display_name if prov_cfg else code,
            tariff_category=payload.tariff_category or "Configured Custom Tariff",
            country=prov_cfg.country if prov_cfg else "India",
            state_region=prov_cfg.state_region if prov_cfg else None,
            currency=prov_cfg.default_currency if prov_cfg else "INR",
            slab_rates_json=slabs,
            fixed_charge=float(payload.fixed_charge),
            tax_pct=float(payload.tax_pct),
            priority_order=prov_cfg.priority_order if prov_cfg else 50,
            source_note=payload.source_note or "Operator/Admin configured tariff schedule",
        )
        db.add(row)
    else:
        if payload.tariff_category:
            row.tariff_category = payload.tariff_category
        row.slab_rates_json = slabs
        row.fixed_charge = float(payload.fixed_charge)
        row.tax_pct = float(payload.tax_pct)
        row.source_note = payload.source_note or "Operator/Admin configured tariff schedule"
        row.updated_at = datetime.now(timezone.utc)

    db.commit()
    db.refresh(row)
    return _serialize_tariff(row)


def _compute_charges_from_slabs(
    kwh: float,
    slabs: List[Dict[str, Any]],
    fixed_charge: float,
    tax_pct: float,
) -> Tuple[float, float, float, float]:
    """Compute progressive tiered slab energy charges + fixed charges + percentage taxes."""
    remaining = max(0.0, float(kwh))
    prev_cap = 0.0
    energy_charges = 0.0

    # Sort capped slabs ascending, keeping uncapped (None) last
    capped = sorted(
        [s for s in slabs if s.get("upto_kwh") is not None],
        key=lambda x: float(x["upto_kwh"]),
    )
    uncapped = [s for s in slabs if s.get("upto_kwh") is None]

    for slab in capped:
        if remaining <= 0:
            break
        cap = float(slab["upto_kwh"])
        band_width = max(0.0, cap - prev_cap)
        units = min(remaining, band_width)
        energy_charges += units * float(slab["rate_per_kwh"])
        remaining -= units
        prev_cap = cap

    if remaining > 0 and uncapped:
        energy_charges += remaining * float(uncapped[0]["rate_per_kwh"])
    elif remaining > 0 and capped:
        energy_charges += remaining * float(capped[-1]["rate_per_kwh"])

    fixed = max(0.0, float(fixed_charge))
    taxes = (energy_charges + fixed) * (max(0.0, float(tax_pct)) / 100.0)
    total = energy_charges + fixed + taxes
    return round(energy_charges, 2), round(fixed, 2), round(taxes, 2), round(total, 2)


def _extract_verified_bill_financials(ext: Optional[BillExtraction]) -> Dict[str, Optional[float]]:
    if ext is None:
        return {"energy_charges": None, "fixed_charges": None, "taxes": None, "tariff_category": None}
    raw = ext.reviewed_json or ext.extracted_json or {}
    fin = raw.get("financial") or {}
    prov = raw.get("provider") or {}

    def _num(d: Dict[str, Any], key: str) -> Optional[float]:
        val = (d.get(key) or {}).get("value")
        try:
            return float(val) if val is not None else None
        except (TypeError, ValueError):
            return None

    return {
        "energy_charges": _num(fin, "energy_charges"),
        "fixed_charges": _num(fin, "fixed_charges"),
        "taxes": _num(fin, "taxes"),
        "tariff_category": (prov.get("tariff_category") or {}).get("value"),
    }


def predict_upcoming_bill(
    db: Session,
    current_user: Any,
    req: BillPredictionRequest,
) -> BillPredictionResponse:
    """Predict next cycle electricity consumption & bill from verified bills, telemetry, and tariffs."""
    seed_provider_tariffs(db)

    role = str(getattr(current_user, "role", "Viewer"))
    uid = int(getattr(current_user, "id", 0) or 0)

    # Fetch user's (or org's) strictly CONFIRMED bills ordered chronologically
    stmt = (
        select(BillSubmission)
        .where(BillSubmission.status == "Confirmed")
        .order_by(BillSubmission.billing_start_date, BillSubmission.id)
    )
    if role == "Viewer":
        stmt = stmt.where(BillSubmission.user_id == uid)
    confirmed_bills = list(db.scalars(stmt).all())

    # Resolve target provider (prefer explicit request -> latest confirmed bill -> BESCOM)
    requested_code: Optional[str] = None
    requested_display: Optional[str] = None
    if req.provider_code and req.provider_code.strip():
        raw_p = req.provider_code.strip()
        requested_code = normalize_provider_code(raw_p) or raw_p.upper()
        requested_display = raw_p
    elif confirmed_bills:
        latest_prov = confirmed_bills[-1].provider_name
        if latest_prov:
            requested_code = normalize_provider_code(latest_prov) or latest_prov.upper()
            requested_display = latest_prov
    if not requested_code:
        requested_code = "BESCOM"
        requested_display = "BESCOM (Bangalore Electricity Supply Company)"

    tariff_row = db.scalars(
        select(ProviderTariffConfig).where(ProviderTariffConfig.provider_code == requested_code)
    ).first()
    provider_display = tariff_row.display_name if tariff_row else (requested_display or requested_code)

    # Match confirmed bills for this provider if available; else use all confirmed bills as consumption context
    provider_bills = [
        b
        for b in confirmed_bills
        if (normalize_provider_code(b.provider_name) or (b.provider_name or "").upper()) == requested_code
    ]
    consumption_bills = provider_bills if provider_bills else confirmed_bills

    # Optional dataset telemetry (strictly kept separate from monthly bill totals)
    target_ds: Optional[Dataset] = None
    if req.dataset_id is not None:
        target_ds = get_dataset_or_none(db, req.dataset_id)
    else:
        target_ds = db.scalars(select(Dataset).order_by(desc(Dataset.id))).first()

    series_df = load_building_series_df(db, target_ds.id) if target_ds is not None else pd.DataFrame()
    telemetry_daily_kwh: Optional[float] = None
    telemetry_trend_ratio: float = 1.0
    if not series_df.empty:
        series_df["timestamp"] = pd.to_datetime(series_df["timestamp"])
        span_days = max(
            1.0,
            (series_df["timestamp"].max() - series_df["timestamp"].min()).total_seconds() / 86400.0,
        )
        telemetry_daily_kwh = float(series_df["energy_consumption"].sum()) / span_days
        win = max(6, min(72, len(series_df) // 4))
        if len(series_df) >= 2 * win:
            rec_mean = float(series_df["energy_consumption"].iloc[-win:].mean())
            pri_mean = float(series_df["energy_consumption"].iloc[-2 * win : -win].mean())
            if pri_mean > 0:
                telemetry_trend_ratio = float(np.clip(rec_mean / pri_mean, 0.85, 1.15))

    # Active forecast horizon daily average if trained
    forecast_daily_kwh: Optional[float] = None
    if target_ds is not None:
        active_m = get_active_model_version(db, target_ds.id)
        if active_m is not None:
            pts = [p for p in get_forecast_points_for_model(db, active_m.id) if p.is_future]
            if pts and active_m.horizon_hours > 0:
                forecast_daily_kwh = sum(float(p.predicted_kwh) for p in pts) / (active_m.horizon_hours / 24.0)

    factors: List[BillPredictionFactor] = []
    warnings: List[str] = []
    separation_notice = (
        "Verified monthly utility bills and building hourly telemetry are kept strictly separate. "
        "Monthly bill totals are never converted into hourly consumption readings."
    )

    # Build previous actual bills comparison & expenditure trend
    comparison_rows: List[BillComparisonItem] = []
    for b in consumption_bills:
        if b.total_kwh is None and b.total_amount is None:
            continue
        p_label = f"{b.billing_start_date or '?'} → {b.billing_end_date or '?'}"
        comparison_rows.append(
            BillComparisonItem(
                label=f"Bill #{b.id} ({b.provider_name or requested_code})",
                period_label=p_label,
                provider=b.provider_name or requested_code,
                is_predicted=False,
                kind="Actual Verified Bill",
                kwh=round(float(b.total_kwh), 2) if b.total_kwh is not None else None,
                amount=round(float(b.total_amount), 2) if b.total_amount is not None else None,
                currency=b.currency,
                billing_days=b.billing_days,
                data_source=f"Verified Bill #{b.id} ({b.owner_username})",
            )
        )

    # Step 1: Estimate upcoming consumption (never invent if neither verified bills nor dataset telemetry exist)
    valid_kwh_bills = [b for b in consumption_bills if b.total_kwh is not None and b.total_kwh > 0]
    predicted_kwh: Optional[float] = None
    predicted_low: Optional[float] = None
    predicted_high: Optional[float] = None
    consumption_source = "Unavailable"

    if valid_kwh_bills:
        daily_rates = [float(b.total_kwh) / max(1, int(b.billing_days or 30)) for b in valid_kwh_bills]
        weights = np.arange(1, len(daily_rates) + 1, dtype=float)
        weighted_daily = float(np.average(daily_rates, weights=weights))

        # Period-over-period growth if >= 2 confirmed bills
        bill_trend_mult = 1.0
        if len(daily_rates) >= 2 and daily_rates[-2] > 0:
            raw_growth = (daily_rates[-1] - daily_rates[-2]) / daily_rates[-2]
            bounded_growth = float(np.clip(raw_growth * 0.5, -0.20, 0.25))
            bill_trend_mult = 1.0 + bounded_growth
            factors.append(
                BillPredictionFactor(
                    factor="Verified Billing Trend",
                    impact=f"{raw_growth * 100.0:+.1f}% change across confirmed bills",
                    explanation=(
                        f"Your latest confirmed bill averaged {daily_rates[-1]:.1f} kWh/day vs "
                        f"{daily_rates[-2]:.1f} kWh/day previously; a bounded {bounded_growth * 100.0:+.1f}% trend adjustment was applied."
                    ),
                )
            )
        else:
            factors.append(
                BillPredictionFactor(
                    factor="Verified Bill Baseline",
                    impact=f"{weighted_daily:.1f} kWh/day from confirmed bill",
                    explanation=f"Based on your verified bill consumption ({valid_kwh_bills[-1].total_kwh:.1f} kWh over {valid_kwh_bills[-1].billing_days or 30} days).",
                )
            )

        # Optional bounded telemetry trend context (never replaces verified bills or splits monthly into hourly)
        if telemetry_trend_ratio != 1.0 and target_ds is not None:
            tel_adj = 1.0 + (telemetry_trend_ratio - 1.0) * 0.25
            factors.append(
                BillPredictionFactor(
                    factor="Building Telemetry Pattern",
                    impact=f"{(telemetry_trend_ratio - 1.0) * 100.0:+.1f}% recent load shift",
                    explanation=(
                        f"Historical hourly telemetry in '{target_ds.name}' shows a {(telemetry_trend_ratio - 1.0) * 100.0:+.1f}% recent shift, "
                        "applied lightly alongside your verified monthly billing baseline."
                    ),
                )
            )
            bill_trend_mult *= tel_adj

        predicted_kwh = round(max(0.0, weighted_daily * bill_trend_mult * req.billing_days), 2)
        spread = float(np.std(daily_rates) / max(weighted_daily, 1e-6)) if len(daily_rates) >= 2 else 0.08
        spread = float(np.clip(spread, 0.06, 0.20))
        predicted_low = round(predicted_kwh * (1.0 - spread), 2)
        predicted_high = round(predicted_kwh * (1.0 + spread), 2)
        consumption_source = f"Verified Bills ({len(valid_kwh_bills)} confirmed)"

    elif telemetry_daily_kwh is not None and target_ds is not None:
        base_daily = telemetry_daily_kwh
        if forecast_daily_kwh is not None:
            base_daily = 0.65 * telemetry_daily_kwh + 0.35 * forecast_daily_kwh
            factors.append(
                BillPredictionFactor(
                    factor="ML Demand Forecast + Telemetry",
                    impact=f"{base_daily:.1f} kWh/day projected",
                    explanation=(
                        f"Combines historical daily usage ({telemetry_daily_kwh:.1f} kWh/day) in '{target_ds.name}' "
                        f"with trained forecast output ({forecast_daily_kwh:.1f} kWh/day)."
                    ),
                )
            )
        else:
            factors.append(
                BillPredictionFactor(
                    factor="Historical Building Telemetry",
                    impact=f"{base_daily:.1f} kWh/day average",
                    explanation=f"Estimated from '{target_ds.name}' interval usage over {req.billing_days} billing days (no confirmed bills uploaded yet).",
                )
            )
        predicted_kwh = round(max(0.0, base_daily * req.billing_days), 2)
        predicted_low = round(predicted_kwh * 0.90, 2)
        predicted_high = round(predicted_kwh * 1.12, 2)
        consumption_source = f"Historical Telemetry ({target_ds.name})"
        warnings.append(
            "No verified electricity bills have been confirmed yet. Consumption is estimated from building historical telemetry."
        )
    else:
        return BillPredictionResponse(
            status="insufficient_data",
            provider_code=requested_code,
            provider_name=provider_display,
            tariff_category=tariff_row.tariff_category if tariff_row else None,
            tariff_available=tariff_row is not None,
            tariff_source=tariff_row.source_note if tariff_row else None,
            currency=tariff_row.currency if tariff_row else None,
            billing_days=req.billing_days,
            consumption_source="Unavailable",
            verified_bills_used=0,
            historical_dataset_used=target_ds.name if target_ds else None,
            comparison_rows=comparison_rows,
            monthly_expenditure_trend=comparison_rows,
            recommendation_savings=RecommendationSavingsEstimate(
                available=False,
                note="Need historical usage data or confirmed bills before predicting savings.",
            ),
            factors=[
                BillPredictionFactor(
                    factor="Missing Historical Consumption",
                    impact="Prediction unavailable",
                    explanation="Confirm an electricity bill in the AI Bill Scanner or upload a dataset first. GridSense AI never invents consumption values.",
                )
            ],
            separation_notice=separation_notice,
            warnings=["Insufficient consumption data: confirm a bill or load a dataset to predict upcoming bills."],
        )

    factors.append(
        BillPredictionFactor(
            factor="Billing Period Length",
            impact=f"{req.billing_days} days",
            explanation=f"Projection covers a {req.billing_days}-day billing cycle.",
        )
    )

    # Step 2: Determine applicable tariff (never invent missing tariff rates!)
    tariff_available = False
    tariff_source: Optional[str] = None
    tariff_category: Optional[str] = None
    currency: Optional[str] = None
    slabs: List[Dict[str, Any]] = []
    fixed_charge = 0.0
    tax_pct = 0.0

    # Check if latest confirmed bill for this provider carries verified financial tariff data
    verified_bill_tariff_ready = False
    verified_bill_rate: Optional[float] = None
    verified_fixed: float = 0.0
    verified_tax_pct: float = 0.0
    verified_curr: Optional[str] = None
    verified_cat: Optional[str] = None
    verified_bill_ref_id: Optional[int] = None

    if provider_bills:
        latest_pb = provider_bills[-1]
        ext = db.scalars(
            select(BillExtraction).where(BillExtraction.submission_id == latest_pb.id)
        ).first()
        fin = _extract_verified_bill_financials(ext)
        if latest_pb.total_kwh and latest_pb.total_kwh > 0:
            if fin["energy_charges"] is not None:
                verified_bill_rate = fin["energy_charges"] / float(latest_pb.total_kwh)
                verified_fixed = float(fin["fixed_charges"] or 0.0)
                base_amt = fin["energy_charges"] + verified_fixed
                if fin["taxes"] is not None and base_amt > 0:
                    verified_tax_pct = (fin["taxes"] / base_amt) * 100.0
                verified_bill_tariff_ready = True
            elif latest_pb.total_amount is not None and latest_pb.total_amount > 0:
                verified_bill_rate = float(latest_pb.total_amount) / float(latest_pb.total_kwh)
                verified_fixed = 0.0
                verified_tax_pct = 0.0
                verified_bill_tariff_ready = True
            verified_curr = latest_pb.currency
            verified_cat = fin.get("tariff_category") or latest_pb.tariff_category
            verified_bill_ref_id = latest_pb.id

    if req.use_verified_bill_tariff_if_available and verified_bill_tariff_ready and verified_bill_rate is not None and tariff_row is None:
        tariff_available = True
        currency = verified_curr or "INR"
        tariff_category = verified_cat or "Verified Bill Effective Tariff"
        slabs = [{"upto_kwh": None, "rate_per_kwh": round(verified_bill_rate, 4)}]
        fixed_charge = round(verified_fixed, 2)
        tax_pct = round(verified_tax_pct, 2)
        tariff_source = f"Derived from Verified Bill #{verified_bill_ref_id}"
    elif tariff_row is not None:
        tariff_available = True
        currency = tariff_row.currency
        tariff_category = verified_cat or tariff_row.tariff_category
        slabs = list(tariff_row.slab_rates_json or [])
        fixed_charge = float(tariff_row.fixed_charge)
        tax_pct = float(tariff_row.tax_pct)
        tariff_source = tariff_row.source_note
        if verified_bill_tariff_ready and verified_bill_rate is not None and req.use_verified_bill_tariff_if_available:
            # Reuse verified bill tariff structure when user's verified bill explicitly extracted charges
            slabs = [{"upto_kwh": None, "rate_per_kwh": round(verified_bill_rate, 4)}]
            fixed_charge = round(verified_fixed, 2)
            tax_pct = round(verified_tax_pct, 2)
            tariff_source = f"Reused from Verified Bill #{verified_bill_ref_id} ({tariff_row.provider_code})"
    elif req.use_verified_bill_tariff_if_available and verified_bill_tariff_ready and verified_bill_rate is not None:
        tariff_available = True
        currency = verified_curr or "INR"
        tariff_category = verified_cat or "Verified Bill Effective Tariff"
        slabs = [{"upto_kwh": None, "rate_per_kwh": round(verified_bill_rate, 4)}]
        fixed_charge = round(verified_fixed, 2)
        tax_pct = round(verified_tax_pct, 2)
        tariff_source = f"Derived from Verified Bill #{verified_bill_ref_id}"
    else:
        tariff_available = False
        warnings.append(
            f"No tariff configuration found for '{provider_display}'. Configure its tariff rates or confirm a bill with charges to calculate bill cost."
        )
        factors.append(
            BillPredictionFactor(
                factor="Tariff Configuration Missing",
                impact="Cost calculation paused",
                explanation=f"Tariff rates for {provider_display} are not configured yet; GridSense AI will not invent missing tariff rates.",
            )
        )

    pred_energy_amt: Optional[float] = None
    pred_fixed_amt: Optional[float] = None
    pred_tax_amt: Optional[float] = None
    pred_total_amt: Optional[float] = None

    if tariff_available and predicted_kwh is not None:
        pred_energy_amt, pred_fixed_amt, pred_tax_amt, pred_total_amt = _compute_charges_from_slabs(
            predicted_kwh, slabs, fixed_charge, tax_pct
        )
        eff_rate = round(pred_energy_amt / max(predicted_kwh, 1.0), 2)
        factors.append(
            BillPredictionFactor(
                factor=f"{requested_code} Tariff Schedule",
                impact=f"~{currency} {eff_rate:.2f}/kWh + fixed & {tax_pct:.1f}% tax",
                explanation=f"Applied {tariff_source}. Fixed charges: {currency} {pred_fixed_amt:.2f}, taxes: {currency} {pred_tax_amt:.2f}.",
            )
        )

    # Step 3: Compare predicted vs previous actual bill
    prev_actual_kwh: Optional[float] = None
    prev_actual_amt: Optional[float] = None
    delta_kwh: Optional[float] = None
    delta_amt: Optional[float] = None
    delta_pct: Optional[float] = None

    if consumption_bills:
        last_b = consumption_bills[-1]
        prev_actual_kwh = round(float(last_b.total_kwh), 2) if last_b.total_kwh is not None else None
        prev_actual_amt = round(float(last_b.total_amount), 2) if last_b.total_amount is not None else None
        if prev_actual_kwh is not None and predicted_kwh is not None:
            delta_kwh = round(predicted_kwh - prev_actual_kwh, 2)
            if prev_actual_kwh > 0:
                delta_pct = round((delta_kwh / prev_actual_kwh) * 100.0, 1)
        if prev_actual_amt is not None and pred_total_amt is not None:
            delta_amt = round(pred_total_amt - prev_actual_amt, 2)
            if delta_pct is None and prev_actual_amt > 0:
                delta_pct = round((delta_amt / prev_actual_amt) * 100.0, 1)

    predicted_item = BillComparisonItem(
        label=f"Predicted Next Bill ({requested_code})",
        period_label=f"Next {req.billing_days} days (Predicted)",
        provider=provider_display,
        is_predicted=True,
        kind="Predicted Upcoming Bill",
        kwh=predicted_kwh,
        amount=pred_total_amt,
        currency=currency,
        billing_days=req.billing_days,
        data_source=consumption_source,
    )
    trend_rows = comparison_rows + [predicted_item]

    # Step 4: Potential savings from existing energy-saving recommendations (OptimizationRun)
    opt_run: Optional[OptimizationRun] = (
        get_latest_optimization_run(db, target_ds.id) if target_ds is not None else None
    )
    rec_savings = RecommendationSavingsEstimate(
        available=False,
        note="Run the energy-saving plan in Save Energy to estimate potential bill savings.",
    )
    if opt_run is not None and predicted_kwh is not None:
        daily_saved_kwh = max(0.0, float(opt_run.total_savings_kwh or 0.0))
        opt_cost_pct = (
            max(0.0, (opt_run.baseline_cost_usd - opt_run.optimized_cost_usd) / opt_run.baseline_cost_usd)
            if opt_run.baseline_cost_usd > 0
            else 0.0
        )
        cycle_saved_kwh = round(min(predicted_kwh * 0.35, daily_saved_kwh * req.billing_days), 2)
        saved_amt: Optional[float] = None
        after_amt: Optional[float] = None
        saved_pct: Optional[float] = None

        if tariff_available and pred_total_amt is not None and pred_total_amt > 0:
            if cycle_saved_kwh > 0:
                reduced_kwh = max(0.0, predicted_kwh - cycle_saved_kwh)
                _, _, _, after_energy_bill = _compute_charges_from_slabs(
                    reduced_kwh, slabs, fixed_charge, tax_pct
                )
                saved_amt = round(max(0.0, pred_total_amt - after_energy_bill), 2)
                after_amt = round(max(0.0, pred_total_amt - saved_amt), 2)
                saved_pct = round((saved_amt / pred_total_amt) * 100.0, 1)
            elif opt_cost_pct > 0:
                bounded_pct = min(0.25, opt_cost_pct)
                saved_amt = round(pred_total_amt * bounded_pct, 2)
                after_amt = round(max(0.0, pred_total_amt - saved_amt), 2)
                saved_pct = round(bounded_pct * 100.0, 1)

        if cycle_saved_kwh > 0 or (saved_amt is not None and saved_amt > 0):
            rec_savings = RecommendationSavingsEstimate(
                available=True,
                optimization_run_id=opt_run.id,
                estimated_kwh_saved=cycle_saved_kwh,
                estimated_cost_saved=saved_amt,
                predicted_bill_after_savings=after_amt,
                savings_pct=saved_pct,
                currency=currency,
                actions=list(opt_run.actions_json or []),
                note=(
                    f"Estimated using your saved Energy-Saving Plan (#{opt_run.id}) scaled over {req.billing_days} days"
                    + (f" at {requested_code} tariff rates." if tariff_available else ".")
                ),
            )
            factors.append(
                BillPredictionFactor(
                    factor="Energy-Saving Recommendations",
                    impact=(
                        f"-{cycle_saved_kwh:.1f} kWh"
                        + (f" (-{currency} {saved_amt:,.2f})" if saved_amt is not None else "")
                    ),
                    explanation="Applying existing Save Energy recommendations (HVAC setback & load shifting) can lower your next bill.",
                )
            )

    status_str = "ready" if tariff_available else "partial_no_tariff"

    return BillPredictionResponse(
        status=status_str,
        provider_code=requested_code,
        provider_name=provider_display,
        tariff_category=tariff_category,
        tariff_available=tariff_available,
        tariff_source=tariff_source,
        currency=currency,
        billing_days=req.billing_days,
        consumption_source=consumption_source,
        verified_bills_used=len(valid_kwh_bills),
        historical_dataset_used=target_ds.name if target_ds else None,
        predicted_kwh=predicted_kwh,
        predicted_kwh_low=predicted_low,
        predicted_kwh_high=predicted_high,
        predicted_energy_charges=pred_energy_amt,
        predicted_fixed_charges=pred_fixed_amt,
        predicted_taxes=pred_tax_amt,
        predicted_total_amount=pred_total_amt,
        previous_actual_kwh=prev_actual_kwh,
        previous_actual_amount=prev_actual_amt,
        delta_kwh=delta_kwh,
        delta_amount=delta_amt,
        delta_pct=delta_pct,
        comparison_rows=trend_rows,
        monthly_expenditure_trend=trend_rows,
        recommendation_savings=rec_savings,
        factors=factors,
        separation_notice=separation_notice,
        warnings=warnings,
    )
