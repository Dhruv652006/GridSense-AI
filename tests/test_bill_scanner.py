"""Comprehensive tests for AI Electricity Bill Scanner, OCR, extraction accuracy, RBAC, security & dashboard integration."""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.core.security import seed_default_users
from backend.db.models import Base, BillSubmission
from backend.db.session import create_db_engine, get_db, get_session_factory, init_db
from backend.main import create_app
from backend.services.bill_ai_extractor import extract_structured_bill
from backend.services.bill_preprocess import load_bill_pages
from backend.services.bill_security import BillSecurityError, mask_pii_in_text, validate_and_scan_bill_bytes
from backend.services.bill_service import seed_bill_providers
from backend.services.ocr_service import run_ocr_on_pages


def _make_pdf_bytes(pages_lines: List[List[str]]) -> bytes:
    """Create a realistic selectable-text or multi-page PDF bill via PyMuPDF."""
    doc = pymupdf.open()
    for lines in pages_lines:
        page = doc.new_page(width=595, height=842)
        y = 60
        for ln in lines:
            page.insert_text((50, y), ln, fontsize=11)
            y += 22
    data = doc.tobytes()
    doc.close()
    return data


def _make_image_bill_bytes(
    lines: List[str],
    ext: str = ".png",
    blur: bool = False,
    rotate_deg: float = 0.0,
) -> bytes:
    """Render a crisp, blurry, or rotated electricity bill image for real RapidOCR + OpenCV testing."""
    h = max(360, 80 + len(lines) * 44)
    img = np.full((h, 1100, 3), 255, dtype=np.uint8)
    y = 60
    for ln in lines:
        cv2.putText(img, ln, (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (15, 15, 15), 2, cv2.LINE_AA)
        y += 42

    if abs(rotate_deg) > 0.1:
        center = (img.shape[1] / 2.0, img.shape[0] / 2.0)
        mat = cv2.getRotationMatrix2D(center, rotate_deg, 1.0)
        img = cv2.warpAffine(img, mat, (img.shape[1], img.shape[0]), borderValue=(255, 255, 255))

    if blur:
        img = cv2.GaussianBlur(img, (5, 5), 1.1)

    encode_ext = ".jpg" if ext in (".jpg", ".jpeg") else ".png"
    ok, buf = cv2.imencode(encode_ext, img)
    assert ok
    return buf.tobytes()


@pytest.fixture()
def bill_client(tmp_path: Path, monkeypatch):
    from backend.core.config import settings

    monkeypatch.setattr(settings, "bills_dir", tmp_path / "bills_private")
    settings.ensure_directories()

    db_file = tmp_path / "test_bills.db"
    test_engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(test_engine)
    TestingSessionLocal = sessionmaker(
        bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    with TestingSessionLocal() as db:
        seed_default_users(db)
        seed_bill_providers(db)

    app = create_app()

    def _override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_session_factory] = lambda: TestingSessionLocal
    with TestClient(app) as client:
        yield client, TestingSessionLocal

    Base.metadata.drop_all(bind=test_engine)
    test_engine.dispose()


def _login(client: TestClient, username: str, password: str) -> Dict[str, str]:
    r = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert r.status_code == 200
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def _wait_bill_ready(client: TestClient, headers: Dict[str, str], bill_id: int) -> Dict:
    for _ in range(80):
        r = client.get(f"/api/v1/bills/{bill_id}/status", headers=headers)
        assert r.status_code == 200
        st = r.json()
        if st["status"] in ("Needs correction", "Awaiting confirmation", "Confirmed", "Failed"):
            return st
        time.sleep(0.1)
    raise AssertionError("Bill extraction did not finish in time")


def test_security_file_validation_and_pii_masking() -> None:
    # Unsupported format
    with pytest.raises(BillSecurityError):
        validate_and_scan_bill_bytes("malware.exe", b"MZ" + b"0" * 100)
    with pytest.raises(BillSecurityError):
        validate_and_scan_bill_bytes("notes.txt", b"plain text bill" * 10)

    # Spoofed PDF header
    with pytest.raises(BillSecurityError):
        validate_and_scan_bill_bytes("fake.pdf", b"NOT_A_PDF_FILE_" * 10)

    # Malicious PDF containing active /JavaScript
    with pytest.raises(BillSecurityError):
        validate_and_scan_bill_bytes("bad.pdf", b"%PDF-1.4\n1 0 obj\n<< /JavaScript (alert(1)) >>\nendobj\n")

    # Corrupted PNG image
    with pytest.raises(BillSecurityError):
        validate_and_scan_bill_bytes("broken.png", b"\x89PNG\r\n\x1a\n" + b"corrupt_bytes" * 10)

    # PII masking removes name/address/email and keeps only last 4 of account ID
    raw = "Consumer Name: Rahul Sharma\nAddress: 12 MG Road Bengaluru\nAccount ID: 9988776655\nEmail: rahul@example.com\nBESCOM Total Consumption: 320 kWh"
    masked = mask_pii_in_text(raw)
    assert "Rahul Sharma" not in masked
    assert "12 MG Road" not in masked
    assert "rahul@example.com" not in masked
    assert "******6655" in masked
    assert "320 kWh" in masked


def test_verified_providers_and_accuracy_benchmark() -> None:
    """Test BESCOM, MESCOM, HESCOM, GESCOM, CESC Karnataka, other Indian & International extraction accuracy."""
    ground_truth_cases = [
        {
            "name": "BESCOM",
            "text": (
                "BESCOM Bangalore Electricity Supply Company\n"
                "Tariff Category: LT2(a)\nBill Number: BSC2026110045\nMeter Number: MTR778899\n"
                "Previous Reading: 1200\nCurrent Reading: 1550\nMeter Multiplier: 1\n"
                "Total Consumption: 350 kWh\nBilling Start Date: 01/10/2026\nBilling End Date: 31/10/2026\n"
                "Billing Days: 30\nEnergy Charges: Rs. 2450.00\nFixed Charges: Rs. 320.00\n"
                "Electricity Tax: Rs. 180.00\nTotal Bill Amount: Rs. 2950.00\nPayment Due Date: 15/11/2026"
            ),
            "expected": {
                "electricity_provider": "BESCOM",
                "country": "India",
                "tariff_category": "LT2(a)",
                "total_kwh": 350.0,
                "billing_start_date": "2026-10-01",
                "billing_end_date": "2026-10-31",
                "currency": "INR",
                "total_bill_amount": 2950.0,
            },
        },
        {
            "name": "MESCOM",
            "text": (
                "MESCOM Mangalore Electricity Supply Company\nTariff Category: LT3\nBill No: MSC992211\n"
                "Total Consumption: 480 kWh\nBilling Period: 01-09-2026 to 01-10-2026\n"
                "Energy Charges: INR 3600\nFixed Charges: INR 400\nTotal Bill Amount: INR 4180\nDue Date: 16-10-2026"
            ),
            "expected": {
                "electricity_provider": "MESCOM",
                "country": "India",
                "tariff_category": "LT3",
                "total_kwh": 480.0,
                "billing_start_date": "2026-09-01",
                "billing_end_date": "2026-10-01",
                "currency": "INR",
                "total_bill_amount": 4180.0,
            },
        },
        {
            "name": "HESCOM",
            "text": (
                "HESCOM Hubli Electricity Supply Company\nTariff Category: LT5\nBill Number: HSC445566\n"
                "Previous Reading: 4000\nCurrent Reading: 4600\nTotal Consumption: 600 kWh\n"
                "Billing Start Date: 05/08/2026\nBilling End Date: 04/09/2026\nTotal Amount: Rs. 5240.50"
            ),
            "expected": {
                "electricity_provider": "HESCOM",
                "country": "India",
                "tariff_category": "LT5",
                "total_kwh": 600.0,
                "billing_start_date": "2026-08-05",
                "billing_end_date": "2026-09-04",
                "currency": "INR",
                "total_bill_amount": 5240.5,
            },
        },
        {
            "name": "GESCOM",
            "text": (
                "GESCOM Gulbarga Electricity Supply Company\nTariff Category: LT2(b)\nBill No: GSC112233\n"
                "Total Consumption: 275 kWh\nBilling Start Date: 01/11/2026\nBilling End Date: 30/11/2026\n"
                "Total Bill Amount: Rs. 2110"
            ),
            "expected": {
                "electricity_provider": "GESCOM",
                "country": "India",
                "tariff_category": "LT2(b)",
                "total_kwh": 275.0,
                "billing_start_date": "2026-11-01",
                "billing_end_date": "2026-11-30",
                "currency": "INR",
                "total_bill_amount": 2110.0,
            },
        },
        {
            "name": "CESC_KA",
            "text": (
                "CESC Karnataka Chamundeshwari Electricity Supply\nTariff Category: LT2(a)\nBill Number: CES778800\n"
                "Total Consumption: 410 kWh\nBilling Start Date: 10/10/2026\nBilling End Date: 09/11/2026\n"
                "Total Bill Amount: Rs. 3420"
            ),
            "expected": {
                "electricity_provider": "CESC Karnataka",
                "country": "India",
                "tariff_category": "LT2(a)",
                "total_kwh": 410.0,
                "billing_start_date": "2026-10-10",
                "billing_end_date": "2026-11-09",
                "currency": "INR",
                "total_bill_amount": 3420.0,
            },
        },
        {
            "name": "MSEDCL_India",
            "text": (
                "MSEDCL Mahavitaran Maharashtra\nTariff Category: LT-I\nBill No: MSD884422\n"
                "Total Consumption: 520 kWh\nBilling Start Date: 01/10/2026\nBilling End Date: 31/10/2026\n"
                "Total Bill Amount: ₹ 4890.00"
            ),
            "expected": {
                "electricity_provider": "MSEDCL",
                "country": "India",
                "tariff_category": "LT-I",
                "total_kwh": 520.0,
                "billing_start_date": "2026-10-01",
                "billing_end_date": "2026-10-31",
                "currency": "INR",
                "total_bill_amount": 4890.0,
            },
        },
        {
            "name": "PGE_International_USD",
            "text": (
                "Pacific Gas and Electric (PG&E)\nTariff Category: E-TOU-C\nBill Number: PGE20269911\n"
                "Previous Reading: 10200\nCurrent Reading: 11120\nTotal Consumption: 920 kWh\n"
                "Billing Start Date: 10/01/2026\nBilling End Date: 10/31/2026\nBilling Days: 30\n"
                "Energy Charges: $240.50\nFixed Charges: $15.00\nTaxes: $18.20\nTotal Bill Amount: $273.70"
            ),
            "expected": {
                "electricity_provider": "PG&E",
                "country": "United States",
                "tariff_category": "E-TOU-C",
                "total_kwh": 920.0,
                "billing_start_date": "2026-10-01",
                "billing_end_date": "2026-10-31",
                "currency": "USD",
                "total_bill_amount": 273.7,
            },
        },
        {
            "name": "Octopus_International_GBP",
            "text": (
                "Octopus Energy UK\nTariff Category: Flexible Octopus\nInvoice Number: OCT553311\n"
                "Total Consumption: 380 kWh\nBilling Start Date: 01/11/2026\nBilling End Date: 30/11/2026\n"
                "Total Bill Amount: £114.60"
            ),
            "expected": {
                "electricity_provider": "Octopus Energy",
                "country": "United Kingdom",
                "tariff_category": "Flexible Octopus",
                "total_kwh": 380.0,
                "billing_start_date": "2026-11-01",
                "billing_end_date": "2026-11-30",
                "currency": "GBP",
                "total_bill_amount": 114.6,
            },
        },
    ]

    total_checks = 0
    matched_checks = 0
    for case in ground_truth_cases:
        res = extract_structured_bill(case["text"], avg_ocr_confidence=0.95)
        p = res["payload"]
        actual_map = {
            "electricity_provider": p.provider.electricity_provider.value,
            "country": p.provider.country.value,
            "tariff_category": p.provider.tariff_category.value,
            "total_kwh": p.energy.total_kwh.value,
            "billing_start_date": p.energy.billing_start_date.value,
            "billing_end_date": p.energy.billing_end_date.value,
            "currency": p.financial.currency.value,
            "total_bill_amount": p.financial.total_bill_amount.value,
        }
        for k, exp_v in case["expected"].items():
            total_checks += 1
            act_v = actual_map[k]
            if isinstance(exp_v, str):
                if act_v and exp_v.lower() in str(act_v).lower():
                    matched_checks += 1
            elif act_v is not None and abs(float(act_v) - float(exp_v)) < 0.01:
                matched_checks += 1

    accuracy = matched_checks / total_checks
    print(f"Verified extraction accuracy: {matched_checks}/{total_checks} ({accuracy:.1%})")
    assert accuracy >= 0.95


def test_missing_fields_incorrect_readings_and_dates() -> None:
    # Missing fields must remain None (never fabricated)
    sparse = extract_structured_bill("BESCOM Electricity Bill\nTotal Consumption: 150 kWh")
    sp_p = sparse["payload"]
    assert sp_p.energy.total_kwh.value == 150.0
    assert sp_p.financial.total_bill_amount.value is None
    assert sp_p.energy.billing_start_date.verification_status == "missing"
    assert sparse["data_quality"] == "Needs attention"

    # Incorrect meter readings (current < previous) + invalid dates (end < start)
    bad = extract_structured_bill(
        "BESCOM\nPrevious Reading: 2000\nCurrent Reading: 1800\nTotal Consumption: 250 kWh\n"
        "Billing Start Date: 20/11/2026\nBilling End Date: 01/11/2026\nTotal Bill Amount: Rs. 1900"
    )
    assert bad["recommended_status"] == "Needs correction"
    assert len(bad["validation_warnings"]) >= 2
    assert bad["payload"].meter.current_reading.verification_status == "invalid"
    assert bad["payload"].energy.billing_end_date.verification_status == "invalid"


def test_pdf_multipage_image_blurry_and_rotated_ocr() -> None:
    # Multi-page PDF extraction
    pdf_bytes = _make_pdf_bytes([
        ["BESCOM Bangalore Electricity Supply Company", "Bill Number: BSC20267711", "Total Consumption: 415 kWh", "Billing Start Date: 01/10/2026", "Billing End Date: 31/10/2026"],
        ["Energy Charges: Rs. 3100.00", "Fixed Charges: Rs. 250.00", "Taxes: Rs. 150.00", "Total Bill Amount: Rs. 3500.00"],
    ])
    pages, native_txt, meta = load_bill_pages(pdf_bytes, ".pdf")
    assert meta["total_pages"] == 2
    ocr_res = run_ocr_on_pages(pages, native_txt)
    ext = extract_structured_bill(ocr_res["text"], ocr_res["avg_ocr_confidence"])
    assert ext["payload"].energy.total_kwh.value == 415.0
    assert ext["payload"].financial.total_bill_amount.value == 3500.0

    # Crisp PNG + Blurry JPEG + Rotated PNG OCR pipeline
    lines = ["BESCOM", "Total Consumption: 310 kWh", "Total Bill Amount: Rs. 2400"]
    for img_bytes, ext_name, is_blur, rot in [
        (_make_image_bill_bytes(lines, ".png", blur=False, rotate_deg=0.0), ".png", False, 0.0),
        (_make_image_bill_bytes(lines, ".jpg", blur=True, rotate_deg=0.0), ".jpg", True, 0.0),
        (_make_image_bill_bytes(lines, ".png", blur=False, rotate_deg=6.0), ".png", False, 6.0),
    ]:
        p_imgs, n_txt, p_meta = load_bill_pages(img_bytes, ext_name)
        o_res = run_ocr_on_pages(p_imgs, n_txt)
        assert len(o_res["text"]) > 10
        assert "BESCOM" in o_res["text"].upper()
        if is_blur:
            assert p_meta["blur_score_before"] < 500.0
        if rot:
            assert p_imgs[0].shape[0] > 0


def test_full_workflow_rbac_duplicates_persistence_and_dashboard_integration(bill_client) -> None:
    client, SessionTesting = bill_client
    viewer_hdr = _login(client, "viewer", "Viewer@2026")
    op_hdr = _login(client, "operator", "Operator@2026")
    admin_hdr = _login(client, "admin", "GridSense@2026")

    # Viewer uploads BESCOM PDF bill
    bescom_pdf = _make_pdf_bytes([
        [
            "BESCOM Bangalore Electricity Supply Company",
            "Tariff Category: LT2(a)",
            "Bill Number: BSC20268899",
            "Meter Number: KA01MTR4455",
            "Previous Reading: 5000",
            "Current Reading: 5450",
            "Total Consumption: 450 kWh",
            "Billing Start Date: 01/11/2026",
            "Billing End Date: 30/11/2026",
            "Billing Days: 29",
            "Energy Charges: Rs. 3200.00",
            "Fixed Charges: Rs. 350.00",
            "Taxes: Rs. 200.00",
            "Total Bill Amount: Rs. 3750.00",
        ]
    ])
    up_r = client.post(
        "/api/v1/bills/upload",
        headers=viewer_hdr,
        files={"file": ("bescom_nov.pdf", bescom_pdf, "application/pdf")},
    )
    assert up_r.status_code == 202
    bill_id = up_r.json()["bill_id"]

    st_res = _wait_bill_ready(client, viewer_hdr, bill_id)
    assert st_res["status"] == "Awaiting confirmation"

    # Before confirmation, verified billing analytics must NOT contain unconfirmed bill
    pre_an = client.get("/api/v1/bills/analytics/summary", headers=viewer_hdr).json()
    assert pre_an["confirmed_bill_count"] == 0

    # Duplicate upload detection
    dup_r = client.post(
        "/api/v1/bills/upload",
        headers=viewer_hdr,
        files={"file": ("bescom_nov_copy.pdf", bescom_pdf, "application/pdf")},
    )
    assert dup_r.status_code == 202
    assert dup_r.json()["is_duplicate"] is True
    assert dup_r.json()["duplicate_of_id"] == bill_id

    # Viewer edits & confirms their own bill
    rev_r = client.put(
        f"/api/v1/bills/{bill_id}/review",
        headers=viewer_hdr,
        json={"total_kwh": 450.0, "billing_days": 30},
    )
    assert rev_r.status_code == 200
    assert rev_r.json()["extracted"]["energy"]["billing_days"]["value"] == 30

    conf_r = client.post(
        f"/api/v1/bills/{bill_id}/confirm",
        headers=viewer_hdr,
        json={"confirm_accurate": True},
    )
    assert conf_r.status_code == 200
    assert conf_r.json()["status"] == "Confirmed"

    # Private document preview works for owner
    doc_r = client.get(f"/api/v1/bills/{bill_id}/document", headers=viewer_hdr)
    assert doc_r.status_code == 200
    assert doc_r.headers["content-type"] == "image/png"

    # Verified billing analytics now reflects confirmed bill AND keeps hourly telemetry separate
    post_an = client.get("/api/v1/bills/analytics/summary", headers=viewer_hdr).json()
    assert post_an["confirmed_bill_count"] == 1
    assert post_an["total_billed_kwh"] == 450.0
    assert post_an["total_cost_by_currency"]["INR"] == 3750.0

    # Second Viewer must NOT view or edit the first Viewer's bill (403), and Viewer blocked from Admin settings
    reg = client.post(
        "/api/v1/auth/register",
        json={"username": "viewer_two", "full_name": "Viewer Two", "password": "Password123"},
    )
    v2_hdr = {"Authorization": f"Bearer {reg.json()['access_token']}"}
    assert client.get(f"/api/v1/bills/{bill_id}/extraction", headers=v2_hdr).status_code == 403
    assert client.put(f"/api/v1/bills/{bill_id}/review", headers=v2_hdr, json={"total_kwh": 999.0}).status_code == 403
    assert client.get("/api/v1/bills/settings/providers", headers=viewer_hdr).status_code == 403
    assert len(client.get("/api/v1/bills/history", headers=v2_hdr).json()["items"]) == 0

    # Operator can see broader history, blocked from Admin settings
    op_hist = client.get("/api/v1/bills/history", headers=op_hdr)
    assert op_hist.status_code == 200
    assert op_hist.json()["total"] >= 2
    assert client.put("/api/v1/bills/settings", headers=op_hdr, json={"retention_days": 180, "max_file_mb": 10}).status_code == 403

    # Admin can access provider settings & retention config
    provs = client.get("/api/v1/bills/settings/providers", headers=admin_hdr)
    assert provs.status_code == 200
    assert provs.json()[0]["provider_code"] == "BESCOM"
    assert client.put("/api/v1/bills/settings", headers=admin_hdr, json={"retention_days": 180, "max_file_mb": 10}).status_code == 200

    # Database persistence check in fresh session
    with SessionTesting() as db:
        saved = db.get(BillSubmission, bill_id)
        assert saved is not None
        assert saved.status == "Confirmed"
        assert saved.total_kwh == 450.0
