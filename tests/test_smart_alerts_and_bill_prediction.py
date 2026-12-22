"""Automated tests for Smart Energy Alert System and Electricity Bill Prediction."""

from __future__ import annotations

import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, List

import pandas as pd
import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

from backend.core.security import get_current_user, seed_default_users
from backend.db.models import Anomaly, Base, BuildingSeries, SmartEnergyAlert, User
from backend.db.session import create_db_engine, get_db, get_session_factory, init_db
from backend.main import create_app
from backend.services.bill_prediction_service import seed_provider_tariffs
from backend.services.bill_service import seed_bill_providers


def _make_pdf_bytes(lines: List[str]) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    y = 60
    for ln in lines:
        page.insert_text((50, y), ln, fontsize=11)
        y += 22
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture()
def feature_client(tmp_path: Path, monkeypatch):
    from backend.core.config import settings

    monkeypatch.setattr(settings, "bills_dir", tmp_path / "bills_private")
    settings.ensure_directories()

    db_file = tmp_path / "test_features.db"
    test_engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(test_engine)
    TestingSessionLocal = sessionmaker(
        bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    with TestingSessionLocal() as db:
        seed_default_users(db)
        seed_bill_providers(db)
        seed_provider_tariffs(db)
        users = list(db.scalars(select(User).order_by(User.id)).all())
        admin_user = next(u for u in users if u.role == "Admin")
        viewer_user = next(u for u in users if u.role == "Viewer")

    actor_holder: dict[str, Any] = {"user": admin_user}
    app = create_app()

    def _override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_session_factory] = lambda: TestingSessionLocal
    app.dependency_overrides[get_current_user] = lambda: actor_holder["user"]

    with TestClient(app) as client:
        yield client, actor_holder, admin_user, viewer_user, TestingSessionLocal

    Base.metadata.drop_all(bind=test_engine)
    test_engine.dispose()


def _upload_and_confirm_pdf_bill(client: TestClient, lines: List[str], filename: str) -> int:
    pdf_bytes = _make_pdf_bytes(lines)
    up = client.post(
        "/api/v1/bills/upload",
        files={"file": (filename, pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 202, up.text
    bill_id = up.json()["bill_id"]

    for _ in range(80):
        st = client.get(f"/api/v1/bills/{bill_id}/status").json()
        if st["status"] in ("Needs correction", "Awaiting confirmation", "Failed"):
            break
        time.sleep(0.1)

    ext = client.get(f"/api/v1/bills/{bill_id}/extraction").json()
    assert ext["status"] in ("Needs correction", "Awaiting confirmation"), ext

    conf = client.post(
        f"/api/v1/bills/{bill_id}/confirm",
        json={"confirm_accurate": True, "note": "Verified for prediction"},
    )
    assert conf.status_code == 200, conf.text
    assert conf.json()["status"] == "Confirmed"
    return bill_id


# ==============================================================================
# 1. SMART ENERGY ALERT SYSTEM TESTS
# ==============================================================================


def test_smart_alerts_thresholds_dedup_triage_and_reliable_location(feature_client) -> None:
    client, actor_holder, admin_user, viewer_user, SessionLocal = feature_client

    # Case A: Upload 2-column CSV WITHOUT zone/equipment columns + an ongoing 3-hour spike
    start = datetime(2026, 5, 1, 0, 0)
    rows = []
    for h in range(48):
        ts = start + timedelta(hours=h)
        kwh = 42.0 + (h % 6) * 2.0
        # 3 consecutive hours of ongoing spike exceeding threshold & sudden jump
        if h in (30, 31, 32):
            kwh = 165.0 + h
        rows.append({"timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"), "energy_consumption": kwh})

    csv_bytes = pd.DataFrame(rows).to_csv(index=False).encode("utf-8")
    up = client.post("/api/v1/datasets/upload", files={"file": ("no_zone_spikes.csv", csv_bytes, "text/csv")})
    assert up.status_code == 201, up.text
    ds_no_zone_id = up.json()["dataset"]["id"]

    # Configure threshold = 120 kWh and 45% surge limit with 3h cooldown
    cfg_res = client.put(
        f"/api/v1/datasets/{ds_no_zone_id}/alerts/config",
        json={"max_kwh_threshold": 120.0, "sudden_increase_pct": 45.0, "cooldown_hours": 3, "enabled": True},
    )
    assert cfg_res.status_code == 200, cfg_res.text

    alerts_res = client.get(f"/api/v1/datasets/{ds_no_zone_id}/alerts")
    assert alerts_res.status_code == 200, alerts_res.text
    data = alerts_res.json()

    # The 3 consecutive spike hours (h=30,31,32) MUST collapse into 1 alert episode (no duplicates!)
    matching_spike_alerts = [a for a in data["recent_history"] if a["consumption_kwh"] >= 150.0]
    assert len(matching_spike_alerts) == 1, f"Expected 1 grouped alert, got {len(matching_spike_alerts)}"
    spike_alert = matching_spike_alerts[0]
    assert spike_alert["occurrence_count"] == 3
    assert data["duplicates_prevented_count"] >= 2
    assert spike_alert["severity"] in ("High", "Critical")
    assert spike_alert["status"] == "Open"
    assert "exceeded" in spike_alert["reason"].lower()

    # Must NOT invent floor/zone/equipment when dataset lacks zone/equipment metadata
    assert spike_alert["location_reliable"] is False
    assert spike_alert["affected_floor"] is None
    assert spike_alert["affected_zone"] is None
    assert spike_alert["affected_equipment"] is None

    # Re-evaluating idempotently must NOT duplicate existing alerts
    before_count = data["total_alerts"]
    re_eval = client.post(f"/api/v1/datasets/{ds_no_zone_id}/alerts/evaluate")
    assert re_eval.status_code == 200
    assert re_eval.json()["alerts"]["generated"] == 0
    after_data = client.get(f"/api/v1/datasets/{ds_no_zone_id}/alerts").json()
    assert after_data["total_alerts"] == before_count

    # Triage status Open -> Investigating -> Resolved (Admin/Operator)
    p1 = client.patch(
        f"/api/v1/alerts/{spike_alert['id']}",
        json={"status": "Investigating", "operator_note": "Checking compressor cycle"},
    )
    assert p1.status_code == 200
    assert p1.json()["status"] == "Investigating"

    p2 = client.patch(
        f"/api/v1/alerts/{spike_alert['id']}",
        json={"status": "Resolved", "operator_note": "Setpoint restored"},
    )
    assert p2.status_code == 200
    assert p2.json()["status"] == "Resolved"
    assert p2.json()["resolved_at"] is not None

    # Re-evaluating again preserves Resolved status instead of duplicating or reopening
    client.post(f"/api/v1/datasets/{ds_no_zone_id}/alerts/evaluate")
    after_resolved = client.get(f"/api/v1/datasets/{ds_no_zone_id}/alerts").json()
    assert after_resolved["total_alerts"] == before_count
    rechecked = next(a for a in after_resolved["recent_history"] if a["id"] == spike_alert["id"])
    assert rechecked["status"] == "Resolved"

    # Viewer RBAC: Viewer can READ alerts but gets 403 on config/evaluate/patch
    actor_holder["user"] = viewer_user
    assert client.get(f"/api/v1/datasets/{ds_no_zone_id}/alerts").status_code == 200
    assert client.patch(
        f"/api/v1/alerts/{spike_alert['id']}",
        json={"status": "Open"},
    ).status_code == 403
    assert client.put(
        f"/api/v1/datasets/{ds_no_zone_id}/alerts/config",
        json={"sudden_increase_pct": 50.0, "cooldown_hours": 3},
    ).status_code == 403
    actor_holder["user"] = admin_user

    # Case B: Simulated dataset WITH zones & equipment attributes affected floor/zone/equipment reliably
    sim = client.post(
        "/api/v1/datasets/simulate",
        json={"name": "zoned_alerts.csv", "days": 14, "interval_minutes": 60, "include_zones": True, "anomaly_rate": 0.05, "seed": 19},
    )
    assert sim.status_code == 201
    ds_zoned_id = sim.json()["dataset"]["id"]
    client.post(f"/api/v1/datasets/{ds_zoned_id}/alerts/evaluate")
    zoned_alerts = client.get(f"/api/v1/datasets/{ds_zoned_id}/alerts").json()
    assert zoned_alerts["total_alerts"] >= 1
    assert any(a["location_reliable"] and a["affected_floor"] and a["affected_zone"] for a in zoned_alerts["recent_history"])


# ==============================================================================
# 2. ELECTRICITY BILL PREDICTION TESTS
# ==============================================================================


def test_bill_prediction_prioritizes_karnataka_reuses_verified_bills_and_savings(feature_client) -> None:
    client, _actor_holder, _admin_user, _viewer_user, SessionLocal = feature_client

    # Verify prioritized Karnataka DISCOM order
    tariffs_res = client.get("/api/v1/bills/tariffs")
    assert tariffs_res.status_code == 200
    codes = [t["provider_code"] for t in tariffs_res.json()]
    assert codes[:5] == ["BESCOM", "MESCOM", "HESCOM", "GESCOM", "CESC_KA"]

    # Scenario 1: Insufficient data (no dataset & no confirmed bills) -> NEVER fabricates consumption
    insuff = client.post("/api/v1/bills/predict", json={"provider_code": "BESCOM", "billing_days": 30})
    assert insuff.status_code == 200, insuff.text
    insuff_data = insuff.json()
    assert insuff_data["status"] == "insufficient_data"
    assert insuff_data["predicted_kwh"] is None
    assert insuff_data["predicted_total_amount"] is None

    # Create simulated telemetry dataset + Optimization Run
    sim = client.post(
        "/api/v1/datasets/simulate",
        json={"name": "campus_for_bills.csv", "days": 21, "interval_minutes": 60, "include_zones": True, "seed": 22},
    )
    assert sim.status_code == 201
    ds_id = sim.json()["dataset"]["id"]

    opt_job = client.post(f"/api/v1/datasets/{ds_id}/optimization/solve", json={})
    assert opt_job.status_code == 202
    opt_jid = opt_job.json()["job_id"]
    for _ in range(60):
        st = client.get(f"/api/v1/jobs/{opt_jid}").json()
        if st["status"] in ("COMPLETED", "FAILED"):
            break
        time.sleep(0.1)
    assert st["status"] == "COMPLETED"

    with SessionLocal() as db:
        hourly_rows_before = int(
            db.scalar(select(func.count()).select_from(BuildingSeries).where(BuildingSeries.dataset_id == ds_id)) or 0
        )

    # Confirm 2 verified BESCOM monthly bills in the existing AI Electricity Bill Scanner
    _upload_and_confirm_pdf_bill(
        client,
        [
            "BESCOM - Bangalore Electricity Supply Company Limited",
            "State: Karnataka, India  Tariff: LT-3 Commercial",
            "Bill No: BES-2026-011  Meter No: KA-MTR-4401",
            "Billing Period: 01/03/2026 to 31/03/2026",
            "Previous Reading: 10000  Current Reading: 11200",
            "Total Consumption: 1200 kWh",
            "Energy Charges: Rs. 8880.00  Fixed Charges: Rs. 400.00  Taxes: Rs. 799.20",
            "Total Amount Payable: Rs. 10079.20",
        ],
        "bescom_mar.pdf",
    )
    _upload_and_confirm_pdf_bill(
        client,
        [
            "BESCOM - Bangalore Electricity Supply Company Limited",
            "State: Karnataka, India  Tariff: LT-3 Commercial",
            "Bill No: BES-2026-022  Meter No: KA-MTR-4401",
            "Billing Period: 01/04/2026 to 30/04/2026",
            "Previous Reading: 11200  Current Reading: 12550",
            "Total Consumption: 1350 kWh",
            "Energy Charges: Rs. 9990.00  Fixed Charges: Rs. 400.00  Taxes: Rs. 899.10",
            "Total Amount Payable: Rs. 11289.10",
        ],
        "bescom_apr.pdf",
    )

    # Verify monthly bills NEVER polluted hourly telemetry
    with SessionLocal() as db:
        hourly_rows_after = int(
            db.scalar(select(func.count()).select_from(BuildingSeries).where(BuildingSeries.dataset_id == ds_id)) or 0
        )
    assert hourly_rows_after == hourly_rows_before

    # Predict next BESCOM bill
    pred_res = client.post(
        "/api/v1/bills/predict",
        json={"provider_code": "BESCOM", "dataset_id": ds_id, "billing_days": 30, "use_verified_bill_tariff_if_available": True},
    )
    assert pred_res.status_code == 200, pred_res.text
    pred = pred_res.json()

    assert pred["status"] == "ready"
    assert pred["provider_code"] == "BESCOM"
    assert pred["verified_bills_used"] == 2
    assert pred["tariff_available"] is True
    assert pred["currency"] == "INR"
    assert pred["predicted_kwh"] is not None and pred["predicted_kwh"] > 1000
    assert pred["predicted_total_amount"] is not None and pred["predicted_total_amount"] > 5000
    assert pred["previous_actual_kwh"] == 1350.0
    assert pred["previous_actual_amount"] == 11289.10
    assert pred["delta_kwh"] is not None and pred["delta_amount"] is not None

    # Monthly trend must include actual verified bills + clearly tagged predicted upcoming bill
    actual_rows = [r for r in pred["monthly_expenditure_trend"] if not r["is_predicted"]]
    pred_rows = [r for r in pred["monthly_expenditure_trend"] if r["is_predicted"]]
    assert len(actual_rows) == 2
    assert len(pred_rows) == 1
    assert actual_rows[0]["kind"] == "Actual Verified Bill"
    assert pred_rows[0]["kind"] == "Predicted Upcoming Bill"

    # Reuses existing Save Energy optimization savings
    assert pred["recommendation_savings"]["available"] is True
    assert pred["recommendation_savings"]["estimated_cost_saved"] > 0
    assert pred["recommendation_savings"]["predicted_bill_after_savings"] < pred["predicted_total_amount"]
    assert len(pred["factors"]) >= 3

    # Scenario 2: Unconfigured provider with no confirmed bills -> MUST NOT invent tariff!
    no_tar_res = client.post(
        "/api/v1/bills/predict",
        json={"provider_code": "UNCONFIGURED_TEST_UTIL", "dataset_id": ds_id, "billing_days": 30},
    )
    assert no_tar_res.status_code == 200
    no_tar = no_tar_res.json()
    assert no_tar["status"] == "partial_no_tariff"
    assert no_tar["tariff_available"] is False
    assert no_tar["predicted_total_amount"] is None

    # Admin can configure tariff rates for a provider
    put_t = client.put(
        "/api/v1/bills/tariffs/MESCOM",
        json={
            "slab_rates": [{"upto_kwh": 100.0, "rate_per_kwh": 5.0}, {"upto_kwh": None, "rate_per_kwh": 7.5}],
            "fixed_charge": 225.0,
            "tax_pct": 9.0,
        },
    )
    assert put_t.status_code == 200
    assert put_t.json()["fixed_charge"] == 225.0
