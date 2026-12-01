"""Phase 3 tests: ML Forecasting Lab (RF, XGBoost, SeasonalETS), SHAP, Observatory & Anomaly Ensemble."""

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
def api_client_ml(tmp_path: Path):
    db_file = tmp_path / "test_phase3.db"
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
            json={"name": "phase3_ml.csv", "days": 21, "interval_minutes": 60, "include_zones": True, "seed": 77},
        )
        assert sim_res.status_code == 201
        ds_id = sim_res.json()["dataset"]["id"]
        yield client, ds_id

    Base.metadata.drop_all(bind=test_engine)
    test_engine.dispose()


def test_async_ml_training_shap_and_observatory(api_client_ml) -> None:
    client, ds_id = api_client_ml

    train_res = client.post(
        f"/api/v1/datasets/{ds_id}/forecasts/train",
        json={
            "model_types": ["RandomForest", "XGBoost", "SeasonalETS"],
            "horizon_hours": 24,
            "rf_n_estimators": 60,
            "xgb_n_estimators": 60,
        },
    )
    assert train_res.status_code == 202, train_res.text
    job_id = train_res.json()["job_id"]

    # Poll until job finishes
    job_data = None
    for _ in range(60):
        poll = client.get(f"/api/v1/jobs/{job_id}")
        assert poll.status_code == 200
        job_data = poll.json()
        if job_data["status"] in ("COMPLETED", "FAILED"):
            break
        time.sleep(0.2)

    assert job_data is not None
    assert job_data["status"] == "COMPLETED", f"Job failed: {job_data.get('error')}"

    fc = client.get(f"/api/v1/datasets/{ds_id}/forecasts")
    assert fc.status_code == 200
    fc_data = fc.json()
    assert fc_data["active_model"] is not None
    assert len(fc_data["models"]) == 3
    assert len(fc_data["series"]) > 24

    for pt in fc_data["series"]:
        if pt["lower_ci_kwh"] is not None and pt["upper_ci_kwh"] is not None:
            assert pt["lower_ci_kwh"] <= pt["predicted_kwh"] <= pt["upper_ci_kwh"]

    # Check XGBoost SHAP values
    xgb_fc = client.get(f"/api/v1/datasets/{ds_id}/forecasts?model_type=XGBoost").json()
    assert len(xgb_fc["active_model"]["shap_importance"]) >= 5

    # Check Model Observatory
    obs = client.get(f"/api/v1/models?dataset_id={ds_id}")
    assert obs.status_code == 200
    obs_data = obs.json()
    assert len(obs_data["versions"]) == 3
    assert len(obs_data["drift_summary"]) == 3
    assert obs_data["drift_summary"][0]["status"] in ("Healthy", "Monitor", "Drift Detected")


def test_anomaly_ensemble_and_triage(api_client_ml) -> None:
    client, ds_id = api_client_ml

    det = client.post(
        f"/api/v1/datasets/{ds_id}/anomalies/detect",
        json={"contamination": 0.04, "z_threshold": 2.8},
    )
    assert det.status_code == 200, det.text
    assert det.json()["total_flagged"] >= 3

    lst = client.get(f"/api/v1/datasets/{ds_id}/anomalies?page=1&page_size=10")
    assert lst.status_code == 200
    items = lst.json()["items"]
    assert len(items) >= 1
    first_id = items[0]["id"]

    patch = client.patch(
        f"/api/v1/anomalies/{first_id}",
        json={"status": "Investigating", "operator_note": "Checking Chiller #1 current spike"},
    )
    assert patch.status_code == 200
    assert patch.json()["status"] == "Investigating"
    assert "Chiller #1" in patch.json()["operator_note"]
