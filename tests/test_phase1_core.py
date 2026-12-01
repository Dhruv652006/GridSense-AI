"""Phase 1 tests: Database, ingestion, pagination, validation, and FastAPI health/datasets."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.core.cache import ComputeCache
from backend.core.security import get_current_user
from backend.db.models import Base
from backend.db.session import create_db_engine, get_db, init_db
from backend.main import create_app
from backend.services.ingestion_service import generate_simulated_dataset


@pytest.fixture()
def api_client(tmp_path: Path):
    db_file = tmp_path / "test_phase1.db"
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
    app.dependency_overrides[get_current_user] = lambda: type("U", (), {"id": 1, "username": "test_admin", "role": "Admin", "is_active": True})()
    with TestClient(app) as client:
        yield client

    Base.metadata.drop_all(bind=test_engine)
    test_engine.dispose()


def test_health_endpoint(api_client: TestClient) -> None:
    res = api_client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["db_ok"] is True


def test_simulate_list_readings_and_delete(api_client: TestClient) -> None:
    sim_res = api_client.post(
        "/api/v1/datasets/simulate",
        json={
            "name": "phase1_sim.csv",
            "days": 14,
            "interval_minutes": 60,
            "base_load_kw": 120.0,
            "include_zones": True,
            "anomaly_rate": 0.03,
            "seed": 11,
        },
    )
    assert sim_res.status_code == 201, sim_res.text
    ds = sim_res.json()["dataset"]
    ds_id = ds["id"]
    assert ds["has_zone"] is True
    assert ds["unique_timestamps"] == 14 * 24

    list_res = api_client.get("/api/v1/datasets?page=1&page_size=10")
    assert list_res.status_code == 200
    assert any(item["id"] == ds_id for item in list_res.json()["items"])

    readings_res = api_client.get(f"/api/v1/datasets/{ds_id}/readings?page=1&page_size=25")
    assert readings_res.status_code == 200
    r_data = readings_res.json()
    assert len(r_data["items"]) == 25
    assert r_data["total"] > 25

    del_res = api_client.delete(f"/api/v1/datasets/{ds_id}")
    assert del_res.status_code == 204
    assert api_client.get(f"/api/v1/datasets/{ds_id}").status_code == 404


def test_csv_upload_and_validation_errors(api_client: TestClient) -> None:
    bad_csv = io.BytesIO(b"time_col,watts\n2026-01-01 00:00:00,100\n")
    bad_res = api_client.post(
        "/api/v1/datasets/upload",
        files={"file": ("bad.csv", bad_csv, "text/csv")},
    )
    assert bad_res.status_code == 422

    df, _ = generate_simulated_dataset(days=10, interval_minutes=60, include_zones=False, seed=3)
    good_bytes = df.to_csv(index=False).encode("utf-8")
    good_res = api_client.post(
        "/api/v1/datasets/upload",
        files={"file": ("good_2col.csv", io.BytesIO(good_bytes), "text/csv")},
    )
    assert good_res.status_code == 201
    assert good_res.json()["dataset"]["has_zone"] is False
    assert good_res.json()["dataset"]["unique_timestamps"] == 240


def test_compute_cache_invalidation() -> None:
    cache = ComputeCache(default_ttl_seconds=60)
    val = cache.get_or_compute(1, "overview", lambda: {"total": 123.4}, params={"a": 1})
    assert val["total"] == 123.4
    assert cache.get(1, "overview", params={"a": 1}) is not None
    removed = cache.invalidate_dataset(1)
    assert removed == 1
    assert cache.get(1, "overview", params={"a": 1}) is None
