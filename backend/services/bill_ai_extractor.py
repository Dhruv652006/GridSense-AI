"""Structured AI bill extractor (configurable LLM + deterministic Indian/global fallback + validation)."""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import httpx

from backend.core.config import settings
from backend.schemas.bills import (
    DataQualityLabel,
    EnergyInfo,
    ExtractedBillPayload,
    ExtractedField,
    FinancialInfo,
    MeterInfo,
    ProviderInfo,
)
from backend.services.bill_security import mask_pii_in_text, mask_sensitive_identifier


# Prioritized provider rules: BESCOM first, then MESCOM, HESCOM, GESCOM, CESC Karnataka, then other Indian/global
PROVIDER_CATALOG: List[Dict[str, Any]] = [
    {
        "code": "BESCOM",
        "name": "BESCOM (Bangalore Electricity Supply Company)",
        "country": "India",
        "state": "Karnataka",
        "currency": "INR",
        "patterns": [r"\bBESCOM\b", r"Bangalore\s+Electricity\s+Supply"],
    },
    {
        "code": "MESCOM",
        "name": "MESCOM (Mangalore Electricity Supply Company)",
        "country": "India",
        "state": "Karnataka",
        "currency": "INR",
        "patterns": [r"\bMESCOM\b", r"Mangalore\s+Electricity\s+Supply"],
    },
    {
        "code": "HESCOM",
        "name": "HESCOM (Hubli Electricity Supply Company)",
        "country": "India",
        "state": "Karnataka",
        "currency": "INR",
        "patterns": [r"\bHESCOM\b", r"Hubli\s+Electricity\s+Supply"],
    },
    {
        "code": "GESCOM",
        "name": "GESCOM (Gulbarga Electricity Supply Company)",
        "country": "India",
        "state": "Karnataka",
        "currency": "INR",
        "patterns": [r"\bGESCOM\b", r"Gulbarga\s+Electricity\s+Supply", r"Kalaburagi"],
    },
    {
        "code": "CESC_KA",
        "name": "CESC Karnataka (Chamundeshwari Electricity Supply Corp.)",
        "country": "India",
        "state": "Karnataka",
        "currency": "INR",
        "patterns": [r"\bCESC\b(?=.*(?:Karnataka|Mysore|Mysuru|Chamundeshwari))", r"Chamundeshwari\s+Electricity", r"\bCESCOM\b"],
    },
    # Other major Indian providers
    {"code": "MSEDCL", "name": "MSEDCL (Mahavitaran)", "country": "India", "state": "Maharashtra", "currency": "INR", "patterns": [r"\bMSEDCL\b", r"Mahavitaran"]},
    {"code": "TANGEDCO", "name": "TANGEDCO", "country": "India", "state": "Tamil Nadu", "currency": "INR", "patterns": [r"\bTANGEDCO\b", r"\bTNEB\b"]},
    {"code": "KSEB", "name": "KSEB (Kerala State Electricity Board)", "country": "India", "state": "Kerala", "currency": "INR", "patterns": [r"\bKSEB\b", r"Kerala\s+State\s+Electricity"]},
    {"code": "TPDDL", "name": "Tata Power-DDL", "country": "India", "state": "Delhi", "currency": "INR", "patterns": [r"\bTPDDL\b", r"Tata\s+Power[\s\-]+DDL"]},
    {"code": "BSES", "name": "BSES Rajdhani / Yamuna Power", "country": "India", "state": "Delhi", "currency": "INR", "patterns": [r"\bBSES\b"]},
    {"code": "TATA_POWER", "name": "Tata Power", "country": "India", "state": "Maharashtra", "currency": "INR", "patterns": [r"Tata\s+Power"]},
    {"code": "ADANI_ELEC", "name": "Adani Electricity", "country": "India", "state": "Maharashtra", "currency": "INR", "patterns": [r"Adani\s+Electricity"]},
    {"code": "TSSPDCL", "name": "TGSPDCL / TSSPDCL", "country": "India", "state": "Telangana", "currency": "INR", "patterns": [r"\bTSSPDCL\b", r"\bTGSPDCL\b"]},
    {"code": "UPPCL", "name": "UPPCL", "country": "India", "state": "Uttar Pradesh", "currency": "INR", "patterns": [r"\bUPPCL\b"]},
    # International providers
    {"code": "PGE", "name": "PG&E (Pacific Gas and Electric)", "country": "United States", "state": "California", "currency": "USD", "patterns": [r"PG&E", r"Pacific\s+Gas\s+and\s+Electric"]},
    {"code": "CONED", "name": "Con Edison", "country": "United States", "state": "New York", "currency": "USD", "patterns": [r"Con\s*Edison", r"\bConEd\b"]},
    {"code": "DUKE", "name": "Duke Energy", "country": "United States", "state": None, "currency": "USD", "patterns": [r"Duke\s+Energy"]},
    {"code": "OCTOPUS", "name": "Octopus Energy", "country": "United Kingdom", "state": None, "currency": "GBP", "patterns": [r"Octopus\s+Energy"]},
    {"code": "EDF", "name": "EDF Energy", "country": "United Kingdom", "state": None, "currency": "GBP", "patterns": [r"\bEDF\s+Energy\b", r"\bEDF\b"]},
    {"code": "DEWA", "name": "DEWA (Dubai Electricity & Water Authority)", "country": "UAE", "state": "Dubai", "currency": "AED", "patterns": [r"\bDEWA\b", r"Dubai\s+Electricity"]},
    {"code": "SP_GROUP", "name": "SP Group", "country": "Singapore", "state": "Singapore", "currency": "SGD", "patterns": [r"\bSP\s+Group\b", r"SP\s+Services"]},
]


def _make_field(
    value: Any = None,
    evidence: Optional[str] = None,
    confidence: float = 0.0,
    status: Optional[str] = None,
) -> ExtractedField:
    if value is None or (isinstance(value, str) and not value.strip()):
        return ExtractedField(value=None, evidence=None, confidence=0.0, verification_status="missing")
    conf = max(0.0, min(1.0, round(float(confidence), 3)))
    if status is None:
        status = "low_confidence" if conf < 0.65 else "extracted"
    return ExtractedField(value=value, evidence=evidence[:180] if evidence else None, confidence=conf, verification_status=status)  # type: ignore[arg-type]


def parse_flexible_date(raw: Optional[str], prefer_day_first: bool = True) -> Optional[str]:
    """Parse common Indian (DD/MM/YYYY) and ISO/US date formats into YYYY-MM-DD."""
    if not raw:
        return None
    s = str(raw).strip()
    s = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", s, flags=re.IGNORECASE)
    formats_day_first = [
        "%Y-%m-%d",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%d.%m.%Y",
        "%d-%b-%Y",
        "%d %b %Y",
        "%d-%B-%Y",
        "%d %B %Y",
        "%d/%m/%y",
        "%d-%m-%y",
        "%m/%d/%Y",
        "%b %d, %Y",
        "%B %d, %Y",
    ]
    formats_month_first = [
        "%Y-%m-%d",
        "%m/%d/%Y",
        "%m-%d-%Y",
        "%b %d, %Y",
        "%B %d, %Y",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%d-%b-%Y",
        "%d %b %Y",
    ]
    fmts = formats_day_first if prefer_day_first else formats_month_first
    for fmt in fmts:
        try:
            dt = datetime.strptime(s, fmt)
            if 1995 <= dt.year <= 2050:
                return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def _parse_number(raw: Optional[str]) -> Optional[float]:
    if not raw:
        return None
    cleaned = re.sub(r"[,₹$€£\s]", "", str(raw))
    m = re.search(r"-?\d+(?:\.\d+)?", cleaned)
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def _detect_currency(text: str, default_curr: Optional[str] = None) -> ExtractedField:
    checks = [
        (r"(?:₹|Rs\.?|INR)\s*[\d,]", "INR", 0.94),
        (r"\bINR\b", "INR", 0.92),
        (r"\$\s*[\d,]", "USD", 0.90),
        (r"\bUSD\b", "USD", 0.92),
        (r"€\s*[\d,]", "EUR", 0.92),
        (r"\bEUR\b", "EUR", 0.92),
        (r"£\s*[\d,]", "GBP", 0.92),
        (r"\bGBP\b", "GBP", 0.92),
        (r"\bAED\b", "AED", 0.92),
        (r"\bSGD\b", "SGD", 0.92),
    ]
    for pat, code, conf in checks:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            return _make_field(code, m.group(0), conf)
    if default_curr:
        return _make_field(default_curr, "Inferred from provider region", 0.72)
    return _make_field(None)


def _match_line(lines: List[str], patterns: List[str]) -> Tuple[Optional[str], Optional[str]]:
    """Return (captured_group_or_match, full_evidence_line) across bill lines."""
    for pat in patterns:
        rx = re.compile(pat, flags=re.IGNORECASE)
        for line in lines:
            m = rx.search(line)
            if m:
                val = m.group(1).strip() if m.lastindex and m.lastindex >= 1 else m.group(0).strip()
                return val, line.strip()
    return None, None


def extract_bill_deterministic(
    masked_text: str,
    avg_ocr_confidence: float = 0.85,
) -> ExtractedBillPayload:
    """Provider-aware + generic electricity bill field extractor.

    Never fabricates missing fields; returns verification_status='missing' for absent items.
    """
    lines = [ln.strip() for ln in masked_text.splitlines() if ln.strip() and not ln.startswith("--- Page")]
    full_text = "\n".join(lines)
    base_conf = max(0.55, min(0.97, float(avg_ocr_confidence or 0.85)))

    # 1. Provider detection (BESCOM -> MESCOM -> HESCOM -> GESCOM -> CESC Karnataka -> other)
    matched_prov = None
    prov_evidence = None
    for item in PROVIDER_CATALOG:
        for pat in item["patterns"]:
            m = re.search(pat, full_text, flags=re.IGNORECASE)
            if m:
                matched_prov = item
                prov_evidence = m.group(0)
                break
        if matched_prov:
            break

    if matched_prov:
        provider_f = _make_field(matched_prov["name"], prov_evidence, min(0.98, base_conf + 0.08))
        country_f = _make_field(matched_prov["country"], prov_evidence, min(0.96, base_conf + 0.05))
        state_f = _make_field(matched_prov["state"], prov_evidence, min(0.93, base_conf + 0.02)) if matched_prov["state"] else _make_field(None)
        prefer_day_first = matched_prov["country"] != "United States"
        default_curr = matched_prov["currency"]
    else:
        # Generic fallback provider line detection
        gen_prov, gen_ev = _match_line(
            lines,
            [
                r"(?:electricity\s+provider|utility\s+provider|utility|supplier|board|discom)\s*[:\-]\s*([A-Za-z0-9 &.,()\-]{3,60})",
                r"^([A-Z][A-Za-z0-9 &\.\-]{3,50}(?:Power|Electric|Electricity|Energy|Utility|Corp|Supply)\b[A-Za-z0-9 &\.\-]*)",
            ],
        )
        provider_f = _make_field(gen_prov, gen_ev, base_conf * 0.82) if gen_prov else _make_field(None)
        # Country / State fallback
        in_hint = re.search(r"\b(India|Karnataka|Maharashtra|Tamil\s+Nadu|Kerala|Delhi|Telangana|Rs\.?|INR|₹)\b", full_text, re.IGNORECASE)
        us_hint = re.search(r"\b(USA|United\s+States|kWh\s+charge|USD|\$)\b", full_text, re.IGNORECASE)
        uk_hint = re.search(r"\b(United\s+Kingdom|\bUK\b|GBP|£|Ofgem)\b", full_text, re.IGNORECASE)
        if in_hint:
            country_f = _make_field("India", in_hint.group(0), 0.78)
            state_match = re.search(r"\b(Karnataka|Maharashtra|Tamil\s+Nadu|Kerala|Delhi|Telangana|Gujarat)\b", full_text, re.IGNORECASE)
            state_f = _make_field(state_match.group(1).title(), state_match.group(0), 0.80) if state_match else _make_field(None)
            prefer_day_first = True
            default_curr = "INR"
        elif uk_hint:
            country_f = _make_field("United Kingdom", uk_hint.group(0), 0.78)
            state_f = _make_field(None)
            prefer_day_first = True
            default_curr = "GBP"
        elif us_hint:
            country_f = _make_field("United States", us_hint.group(0), 0.76)
            state_f = _make_field(None)
            prefer_day_first = False
            default_curr = "USD"
        else:
            country_f = _make_field(None)
            state_f = _make_field(None)
            prefer_day_first = True
            default_curr = None

    tariff_val, tariff_ev = _match_line(
        lines,
        [
            r"(?:tariff\s*(?:category|plan|code)?|rate\s*(?:category|schedule|plan)|category)\s*[:\-]\s*([A-Za-z0-9\-\(\)/\.\s]{2,32})",
            r"\b(LT[\-\s]*[1-7][A-Za-z\(\)0-9]*|HT[\-\s]*[1-4][A-Za-z\(\)0-9]*)\b",
        ],
    )
    bill_id_val, bill_id_ev = _match_line(
        lines,
        [
            r"(?:bill\s*(?:no|number|id)|invoice\s*(?:no|number|id)|receipt\s*no)\s*[:\-#]*\s*([A-Za-z0-9\-\/]{4,30})",
        ],
    )

    # 2. Meter info
    meter_no_val, meter_no_ev = _match_line(
        lines,
        [
            r"(?:meter\s*(?:no|number|id|sr\.?\s*no)|sl\.?\s*no)\s*[:\-#]*\s*([A-Za-z0-9\-\/]{4,24})",
        ],
    )
    prev_rd_raw, prev_rd_ev = _match_line(
        lines,
        [
            r"(?:prev(?:ious)?\s*(?:meter\s*)?reading|opening\s*reading|initial\s*reading|old\s*reading)\s*[:\-]*\s*([\d,]+(?:\.\d+)?)",
        ],
    )
    curr_rd_raw, curr_rd_ev = _match_line(
        lines,
        [
            r"(?:curr(?:ent)?\s*(?:meter\s*)?reading|present\s*reading|closing\s*reading|final\s*reading|new\s*reading)\s*[:\-]*\s*([\d,]+(?:\.\d+)?)",
        ],
    )
    rd_dates_val, rd_dates_ev = _match_line(
        lines,
        [
            r"(?:reading\s*date[s]?|meter\s*read(?:ing)?\s*date)\s*[:\-]\s*([A-Za-z0-9,\-\/\.\s]{6,45})",
        ],
    )
    mult_raw, mult_ev = _match_line(
        lines,
        [
            r"(?:meter\s*multiplier|multiplying\s*factor|mf|ct\s*ratio)\s*[:\-]*\s*([\d]+(?:\.\d+)?)",
        ],
    )

    # 3. Energy info
    total_kwh_raw, total_kwh_ev = _match_line(
        lines,
        [
            r"(?:total\s*(?:electricity\s*)?(?:consumption|energy|units\s*consumed|units)|units\s*consumed|net\s*consumption|billed\s*units|consumption)\s*[:\-]*\s*([\d,]+(?:\.\d+)?)\s*(?:kwh|units)?",
            r"\b([\d,]+(?:\.\d+)?)\s*kWh\b",
        ],
    )
    # Billing dates (explicit start/end OR period "DD/MM/YYYY to DD/MM/YYYY")
    start_raw, start_ev = _match_line(
        lines,
        [
            r"(?:billing\s*start\s*date|bill\s*from|period\s*from|from\s*date|start\s*date)\s*[:\-]\s*([A-Za-z0-9,\-\/\. ]{6,24})",
        ],
    )
    end_raw, end_ev = _match_line(
        lines,
        [
            r"(?:billing\s*end\s*date|bill\s*to|period\s*to|to\s*date|end\s*date)\s*[:\-]\s*([A-Za-z0-9,\-\/\. ]{6,24})",
        ],
    )
    if not start_raw or not end_raw:
        period_val, period_ev = _match_line(
            lines,
            [
                r"(?:billing\s*period|bill\s*period|service\s*period|period)\s*[:\-]\s*([A-Za-z0-9,\-\/\. ]+\s+(?:to|\-|–)\s+[A-Za-z0-9,\-\/\. ]+)",
            ],
        )
        if period_val:
            parts = re.split(r"\s+(?:to|\-|–)\s+", period_val, maxsplit=1, flags=re.IGNORECASE)
            if len(parts) == 2:
                start_raw = start_raw or parts[0].strip()
                end_raw = end_raw or parts[1].strip()
                start_ev = start_ev or period_ev
                end_ev = end_ev or period_ev

    start_iso = parse_flexible_date(start_raw, prefer_day_first=prefer_day_first)
    end_iso = parse_flexible_date(end_raw, prefer_day_first=prefer_day_first)

    days_raw, days_ev = _match_line(
        lines,
        [
            r"(?:number\s*of\s*billing\s*days|billing\s*days|no\.?\s*of\s*days|days\s*billed)\s*[:\-]*\s*(\d{1,3})",
            r"\b(\d{1,3})\s*days\b",
        ],
    )
    billing_days_val = int(days_raw) if days_raw and days_raw.isdigit() else None
    if billing_days_val is None and start_iso and end_iso:
        try:
            diff_d = (datetime.strptime(end_iso, "%Y-%m-%d") - datetime.strptime(start_iso, "%Y-%m-%d")).days
            if 1 <= diff_d <= 400:
                billing_days_val = diff_d
                days_ev = "Calculated from billing start and end dates"
        except ValueError:
            pass

    prev_period_kwh_raw, prev_period_kwh_ev = _match_line(
        lines,
        [
            r"(?:previous[\s\-]*period\s*(?:consumption|kwh|units)|last\s*(?:month|bill)\s*(?:consumption|units))\s*[:\-]*\s*([\d,]+(?:\.\d+)?)",
        ],
    )
    exported_kwh_raw, exported_kwh_ev = _match_line(
        lines,
        [
            r"(?:exported\s*(?:to\s*grid|energy|kwh)|solar\s*export|grid\s*export|export\s*units)\s*[:\-]*\s*([\d,]+(?:\.\d+)?)",
        ],
    )

    # 4. Financial info
    curr_f = _detect_currency(full_text, default_curr=default_curr)
    total_amt_raw, total_amt_ev = _match_line(
        lines,
        [
            r"(?:total\s*(?:bill\s*)?amount(?:\s*due|\s*payable)?|net\s*(?:amount\s*)?payable|amount\s*payable|grand\s*total|total\s*due)\s*[:\-]*\s*(?:₹|Rs\.?|INR|\$|USD|€|EUR|£|GBP|AED|SGD)?\s*([\d,]+(?:\.\d+)?)",
        ],
    )
    energy_chg_raw, energy_chg_ev = _match_line(
        lines,
        [
            r"(?:energy\s*charges?|consumption\s*charges?|electricity\s*charges?|usage\s*charges?)\s*[:\-]*\s*(?:₹|Rs\.?|INR|\$|USD|€|EUR|£|GBP|AED|SGD)?\s*([\d,]+(?:\.\d+)?)",
        ],
    )
    fixed_chg_raw, fixed_chg_ev = _match_line(
        lines,
        [
            r"(?:fixed\s*charges?|standing\s*charges?|basic\s*service\s*charge|customer\s*charge|demand\s*charges?)\s*[:\-]*\s*(?:₹|Rs\.?|INR|\$|USD|€|EUR|£|GBP|AED|SGD)?\s*([\d,]+(?:\.\d+)?)",
        ],
    )
    taxes_raw, taxes_ev = _match_line(
        lines,
        [
            r"(?:electricity\s*(?:tax|duty)|govt\.?\s*duty|\btax(?:es)?\b|\bvat\b|\bgst\b)\s*[:\-]*\s*(?:₹|Rs\.?|INR|\$|USD|€|EUR|£|GBP|AED|SGD)?\s*([\d,]+(?:\.\d+)?)",
        ],
    )
    add_chg_raw, add_chg_ev = _match_line(
        lines,
        [
            r"(?:additional\s*charges?|fppca|fuel\s*(?:adjustment|surcharge)|surcharge|meter\s*rent|other\s*charges?)\s*[:\-]*\s*(?:₹|Rs\.?|INR|\$|USD|€|EUR|£|GBP|AED|SGD)?\s*([\d,]+(?:\.\d+)?)",
        ],
    )
    due_raw, due_ev = _match_line(
        lines,
        [
            r"(?:payment\s*due\s*date|due\s*date|pay\s*by)\s*[:\-]\s*([A-Za-z0-9,\-\/\. ]{6,24})",
        ],
    )
    due_iso = parse_flexible_date(due_raw, prefer_day_first=prefer_day_first)

    return ExtractedBillPayload(
        provider=ProviderInfo(
            electricity_provider=provider_f,
            country=country_f,
            state_region=state_f,
            tariff_category=_make_field(tariff_val, tariff_ev, base_conf * 0.9),
            bill_id_number=_make_field(mask_sensitive_identifier(bill_id_val), bill_id_ev, base_conf * 0.92),
        ),
        meter=MeterInfo(
            meter_number=_make_field(mask_sensitive_identifier(meter_no_val), meter_no_ev, base_conf * 0.92),
            previous_reading=_make_field(_parse_number(prev_rd_raw), prev_rd_ev, base_conf * 0.94),
            current_reading=_make_field(_parse_number(curr_rd_raw), curr_rd_ev, base_conf * 0.94),
            reading_dates=_make_field(rd_dates_val, rd_dates_ev, base_conf * 0.85),
            meter_multiplier=_make_field(_parse_number(mult_raw), mult_ev, base_conf * 0.9),
        ),
        energy=EnergyInfo(
            total_kwh=_make_field(_parse_number(total_kwh_raw), total_kwh_ev, base_conf * 0.97),
            billing_start_date=_make_field(start_iso, start_ev, base_conf * 0.92),
            billing_end_date=_make_field(end_iso, end_ev, base_conf * 0.92),
            billing_days=_make_field(billing_days_val, days_ev, base_conf * 0.9),
            previous_period_kwh=_make_field(_parse_number(prev_period_kwh_raw), prev_period_kwh_ev, base_conf * 0.88),
            exported_kwh=_make_field(_parse_number(exported_kwh_raw), exported_kwh_ev, base_conf * 0.88),
        ),
        financial=FinancialInfo(
            currency=curr_f,
            total_bill_amount=_make_field(_parse_number(total_amt_raw), total_amt_ev, base_conf * 0.96),
            energy_charges=_make_field(_parse_number(energy_chg_raw), energy_chg_ev, base_conf * 0.92),
            fixed_charges=_make_field(_parse_number(fixed_chg_raw), fixed_chg_ev, base_conf * 0.92),
            taxes=_make_field(_parse_number(taxes_raw), taxes_ev, base_conf * 0.9),
            additional_charges=_make_field(_parse_number(add_chg_raw), add_chg_ev, base_conf * 0.86),
            payment_due_date=_make_field(due_iso, due_ev, base_conf * 0.92),
        ),
    )


def _extract_with_llm(masked_text: str) -> Optional[ExtractedBillPayload]:
    """Call configurable external LLM API with structured JSON output on PII-masked text."""
    if not settings.llm_api_key:
        return None

    system_prompt = (
        "You are an electricity bill extraction engine. Extract ONLY values explicitly present in the OCR text. "
        "NEVER invent or guess missing readings, dates, units, or money amounts. Return null if absent. "
        "Mask customer personal identifiers. Return strict JSON matching keys: "
        "provider {electricity_provider, country, state_region, tariff_category, bill_id_number}, "
        "meter {meter_number, previous_reading, current_reading, reading_dates, meter_multiplier}, "
        "energy {total_kwh, billing_start_date, billing_end_date, billing_days, previous_period_kwh, exported_kwh}, "
        "financial {currency, total_bill_amount, energy_charges, fixed_charges, taxes, additional_charges, payment_due_date}. "
        "Each field must be {\"value\": ..., \"evidence\": \"short quote\", \"confidence\": 0.0-1.0, \"verification_status\": \"extracted\"|\"low_confidence\"|\"missing\"}. "
        "Use ISO YYYY-MM-DD for dates."
    )
    url = settings.llm_api_base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.llm_api_key}",
        "Content-Type": "application/json",
    }
    body = {
        "model": settings.llm_model,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"OCR Bill Text (PII Masked):\n{masked_text[:10000]}"},
        ],
    }
    try:
        with httpx.Client(timeout=float(settings.llm_timeout_seconds)) as client:
            resp = client.post(url, headers=headers, json=body)
            if resp.status_code >= 400:
                return None
            data = resp.json()
            raw_content = data["choices"][0]["message"]["content"]
            parsed_json = json.loads(raw_content)
            return ExtractedBillPayload.model_validate(parsed_json)
    except Exception:
        return None


def _merge_llm_and_fallback(
    llm_res: ExtractedBillPayload, fallback: ExtractedBillPayload
) -> ExtractedBillPayload:
    """Fill missing LLM fields from deterministic extractor without fabricating values."""
    for section_name in ("provider", "meter", "energy", "financial"):
        sec_llm = getattr(llm_res, section_name)
        sec_fb = getattr(fallback, section_name)
        for fname in type(sec_llm).model_fields:
            f_llm: ExtractedField = getattr(sec_llm, fname)
            f_fb: ExtractedField = getattr(sec_fb, fname)
            if f_llm.value is None and f_fb.value is not None:
                setattr(sec_llm, fname, f_fb)
    return llm_res


def validate_bill_consistency(
    payload: ExtractedBillPayload,
    blur_warning: bool = False,
) -> Tuple[ExtractedBillPayload, List[str], DataQualityLabel, float, str]:
    """Validate dates, meter readings, units, and charges; compute data quality & confidence."""
    warnings: List[str] = []
    has_invalid = False

    if blur_warning:
        warnings.append("Image appeared blurry or low-contrast; please double-check extracted numbers carefully.")

    # 1. Date validation
    s_date = payload.energy.billing_start_date.value
    e_date = payload.energy.billing_end_date.value
    if isinstance(s_date, str) and isinstance(e_date, str):
        try:
            d_s = datetime.strptime(s_date, "%Y-%m-%d")
            d_e = datetime.strptime(e_date, "%Y-%m-%d")
            if d_e < d_s:
                warnings.append(f"Billing end date ({e_date}) is earlier than start date ({s_date}).")
                payload.energy.billing_end_date.verification_status = "invalid"
                has_invalid = True
            else:
                calc_days = (d_e - d_s).days
                stated_days = payload.energy.billing_days.value
                if isinstance(stated_days, (int, float)) and calc_days > 0 and abs(calc_days - int(stated_days)) > 3:
                    warnings.append(
                        f"Stated billing days ({int(stated_days)}) differs from date range ({calc_days} days)."
                    )
                    payload.energy.billing_days.verification_status = "invalid"
                    has_invalid = True
        except ValueError:
            warnings.append("Billing dates could not be parsed cleanly as YYYY-MM-DD.")
            has_invalid = True

    # 2. Meter reading vs total_kwh consistency
    prev_r = payload.meter.previous_reading.value
    curr_r = payload.meter.current_reading.value
    mult = payload.meter.meter_multiplier.value or 1.0
    total_kwh = payload.energy.total_kwh.value

    if isinstance(prev_r, (int, float)) and isinstance(curr_r, (int, float)):
        if float(curr_r) < float(prev_r):
            warnings.append(
                f"Current meter reading ({curr_r}) is less than previous reading ({prev_r})."
            )
            payload.meter.current_reading.verification_status = "invalid"
            has_invalid = True
        elif isinstance(total_kwh, (int, float)) and float(total_kwh) > 0:
            expected_kwh = (float(curr_r) - float(prev_r)) * float(mult)
            if abs(expected_kwh - float(total_kwh)) > max(5.0, 0.08 * float(total_kwh)):
                warnings.append(
                    f"Meter reading difference ({expected_kwh:.1f} kWh) does not match stated total consumption ({float(total_kwh):.1f} kWh)."
                )
                payload.energy.total_kwh.verification_status = "invalid"
                has_invalid = True

    if isinstance(total_kwh, (int, float)) and float(total_kwh) <= 0:
        warnings.append("Total kWh consumption must be greater than zero.")
        payload.energy.total_kwh.verification_status = "invalid"
        has_invalid = True

    # 3. Financial sum consistency
    tot_amt = payload.financial.total_bill_amount.value
    charge_parts = [
        payload.financial.energy_charges.value,
        payload.financial.fixed_charges.value,
        payload.financial.taxes.value,
        payload.financial.additional_charges.value,
    ]
    present_parts = [float(x) for x in charge_parts if isinstance(x, (int, float))]
    if isinstance(tot_amt, (int, float)) and len(present_parts) >= 2:
        parts_sum = sum(present_parts)
        if parts_sum > float(tot_amt) + max(5.0, 0.08 * float(tot_amt)):
            warnings.append(
                f"Sum of extracted charges ({parts_sum:.2f}) exceeds total bill amount ({float(tot_amt):.2f})."
            )
            payload.financial.total_bill_amount.verification_status = "invalid"
            has_invalid = True

    # 4. Required field & data quality checks
    required_vals = [
        payload.provider.electricity_provider.value,
        payload.energy.total_kwh.value,
        payload.energy.billing_start_date.value,
        payload.energy.billing_end_date.value,
    ]
    missing_req = sum(1 for v in required_vals if v is None)

    all_fields: List[ExtractedField] = []
    for sec in (payload.provider, payload.meter, payload.energy, payload.financial):
        for fname in type(sec).model_fields:
            all_fields.append(getattr(sec, fname))

    present_confs = [f.confidence for f in all_fields if f.value is not None]
    overall_conf = round(float(sum(present_confs) / len(present_confs)), 3) if present_confs else 0.0
    low_conf_count = sum(1 for f in all_fields if f.verification_status == "low_confidence")
    present_count = sum(1 for f in all_fields if f.value is not None)

    if has_invalid or missing_req > 0 or present_count < 4:
        data_quality: DataQualityLabel = "Needs attention"
        next_status = "Needs correction"
    elif low_conf_count > 0 or present_count < 10 or warnings:
        data_quality = "Partially complete"
        next_status = "Awaiting confirmation"
    else:
        data_quality = "Complete"
        next_status = "Awaiting confirmation"

    return payload, warnings, data_quality, overall_conf, next_status


def extract_structured_bill(
    raw_ocr_text: str,
    avg_ocr_confidence: float = 0.85,
    blur_warning: bool = False,
) -> Dict[str, Any]:
    """Run PII masking, LLM structured extraction (with deterministic fallback), and validation."""
    masked_text = mask_pii_in_text(raw_ocr_text)
    fallback_payload = extract_bill_deterministic(masked_text, avg_ocr_confidence=avg_ocr_confidence)

    llm_payload = _extract_with_llm(masked_text)
    if llm_payload is not None:
        payload = _merge_llm_and_fallback(llm_payload, fallback_payload)
        ai_engine = f"LLM ({settings.llm_model}) + Rule Validation"
    else:
        payload = fallback_payload
        ai_engine = "Deterministic Provider Extractor (LLM Fallback)"

    validated, warnings, data_quality, overall_conf, next_status = validate_bill_consistency(
        payload, blur_warning=blur_warning
    )

    return {
        "ai_engine": ai_engine,
        "masked_ocr_text": masked_text,
        "payload": validated,
        "validation_warnings": warnings,
        "data_quality": data_quality,
        "overall_confidence": overall_conf,
        "recommended_status": next_status,
    }
