"""Phase 4 tests: SciPy MILP/LP Optimization Studio, Grounded AI Copilot, and PDF/CSV/MD Reports."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.core.security import get_current_user
from backend.db.models import Base
from backend.db.session import create_db_engine, get_db, get_session_factory, init_db
from backend.main import create_app


@pytest.fixture()
def api_client_p4(tmp_path: Path):
    db_file = tmp_path / "test_phase4.db"
    test_engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(test_engine)
    TestingSessionLocal = sessionmaker(
        bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )

    app = create_app()

    def _override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_session_factory] = lambda: TestingSessionLocal
    app.dependency_overrides[get_current_user] = lambda: type("U", (), {"id": 1, "username": "test_admin", "role": "Admin", "is_active": True})()
    with TestClient(app) as client:
        sim_res = client.post(
            "/api/v1/datasets/simulate",
            json={"name": "phase4_tower.csv", "days": 14, "interval_minutes": 60, "include_zones": True, "seed": 99},
        )
        assert sim_res.status_code == 201
        ds_id = sim_res.json()["dataset"]["id"]
        client.post(f"/api/v1/datasets/{ds_id}/anomalies/detect", json={"contamination": 0.04, "z_threshold": 2.8})
        yield client, ds_id

    Base.metadata.drop_all(bind=test_engine)
    test_engine.dispose()


def _poll_job(client: TestClient, job_id: str) -> dict:
    for _ in range(60):
        res = client.get(f"/api/v1/jobs/{job_id}")
        assert res.status_code == 200
        body = res.json()
        if body["status"] in ("COMPLETED", "FAILED"):
            return body
        time.sleep(0.15)
    raise AssertionError(f"Job {job_id} did not finish in time")


def test_optimization_solver_feasibility_and_savings(api_client_p4) -> None:
    client, ds_id = api_client_p4

    opt_res = client.post(
        f"/api/v1/datasets/{ds_id}/optimization/solve",
        json={
            "peak_rate_usd": 0.24,
            "mid_rate_usd": 0.14,
            "offpeak_rate_usd": 0.08,
            "demand_charge_usd_per_kw": 16.0,
            "bess_capacity_kwh": 200.0,
            "bess_max_power_kw": 60.0,
            "shiftable_load_pct": 20.0,
            "hvac_curtailment_pct": 12.0,
        },
    )
    assert opt_res.status_code == 202
    job = _poll_job(client, opt_res.json()["job_id"])
    assert job["status"] == "COMPLETED", job.get("error")

    latest = client.get(f"/api/v1/datasets/{ds_id}/optimization/latest")
    assert latest.status_code == 200
    data = latest.json()
    assert data["optimized_cost_usd"] <= data["baseline_cost_usd"]
    assert data["optimized_peak_kw"] <= data["baseline_peak_kw"] + 1e-4
    assert len(data["schedule"]) == 24
    assert len(data["actions"]) >= 3


def test_grounded_copilot_queries_and_history(api_client_p4) -> None:
    client, ds_id = api_client_p4

    q1 = client.post(
        f"/api/v1/datasets/{ds_id}/copilot/ask",
        json={"question": "What anomalies were detected and what is the highest spike?"},
    )
    assert q1.status_code == 200
    assert "Anomaly" in q1.json()["content"]
    assert len(q1.json()["citations"]) >= 1

    q2 = client.post(
        f"/api/v1/datasets/{ds_id}/copilot/ask",
        json={"question": "What is our carbon footprint and zone breakdown?"},
    )
    assert q2.status_code == 200
    assert "kgCO2e" in q2.json()["content"]

    hist = client.get(f"/api/v1/datasets/{ds_id}/copilot/history")
    assert hist.status_code == 200
    assert len(hist.json()) == 4


def test_pdf_and_csv_report_generation_and_download(api_client_p4) -> None:
    client, ds_id = api_client_p4

    for r_type, expected_magic in [("pdf", b"%PDF"), ("csv_anomalies", b"timestamp"), ("markdown", b"# GridSense")]:
        gen = client.post(
            f"/api/v1/datasets/{ds_id}/reports/generate",
            json={"report_type": r_type},
        )
        assert gen.status_code == 202
        job = _poll_job(client, gen.json()["job_id"])
        assert job["status"] == "COMPLETED", job.get("error")
        report_id = job["result"]["report_id"]

        dl = client.get(f"/api/v1/reports/{report_id}/download")
        assert dl.status_code == 200
        assert dl.content.startswith(expected_magic) or expected_magic in dl.content[:120]

    rep_list = client.get(f"/api/v1/datasets/{ds_id}/reports")
    assert rep_list.status_code == 200
    assert len(rep_list.json()) == 3
