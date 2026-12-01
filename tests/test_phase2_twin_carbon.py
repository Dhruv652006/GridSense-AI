"""Phase 2 tests: Command Overview, Energy Analytics, 3D Digital Twin, and Carbon Intelligence."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.core.security import get_current_user
from backend.db.models import Base
from backend.db.session import create_db_engine, get_db, init_db
from backend.main import create_app


@pytest.fixture()
def api_client_with_sim(tmp_path: Path):
    db_file = tmp_path / "test_phase2.db"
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
        sim_res = client.post(
            "/api/v1/datasets/simulate",
            json={"name": "phase2_campus.csv", "days": 14, "interval_minutes": 60, "include_zones": True, "seed": 21},
        )
        assert sim_res.status_code == 201
        ds_id = sim_res.json()["dataset"]["id"]
        yield client, ds_id

    Base.metadata.drop_all(bind=test_engine)
    test_engine.dispose()


def test_overview_and_analytics_endpoints(api_client_with_sim) -> None:
    client, ds_id = api_client_with_sim

    ov = client.get(f"/api/v1/datasets/{ds_id}/overview")
    assert ov.status_code == 200, ov.text
    ov_data = ov.json()
    assert ov_data["kpis"]["total_kwh"] > 0
    assert 0 <= ov_data["kpis"]["efficiency_score"] <= 100
    assert len(ov_data["sankey_nodes"]) >= 5
    assert len(ov_data["sankey_links"]) >= 4
    assert len(ov_data["insights"]) >= 3

    an = client.get(f"/api/v1/datasets/{ds_id}/analytics")
    assert an.status_code == 200, an.text
    an_data = an.json()
    assert len(an_data["hourly_profile"]) == 24
    assert len(an_data["heatmap"]["z"]) == 7
    assert len(an_data["zone_comparison"]) == 8
    assert len(an_data["equipment_comparison"]) >= 8
    assert len(an_data["load_duration_curve"]) > 10


def test_digital_twin_state_and_simulation(api_client_with_sim) -> None:
    client, ds_id = api_client_with_sim

    twin = client.get(f"/api/v1/datasets/{ds_id}/twin?timestamp_index=100")
    assert twin.status_code == 200, twin.text
    t_data = twin.json()
    assert t_data["floors"] == [1, 2, 3, 4]
    assert len(t_data["zones"]) == 8
    assert t_data["timestamp_index"] == 100

    # Raising cooling setpoint + adding solar PV should reduce net grid kW
    sim = client.post(
        f"/api/v1/datasets/{ds_id}/twin/simulate",
        json={
            "ambient_temp_delta_c": 0.0,
            "occupancy_multiplier": 1.0,
            "hvac_setpoint_c": 25.0,
            "lighting_dim_pct": 25.0,
            "solar_pv_kw": 35.0,
            "timestamp_index": 100,
        },
    )
    assert sim.status_code == 200, sim.text
    s_data = sim.json()
    assert s_data["simulated_net_grid_kw"] < s_data["baseline_total_kw"]
    assert s_data["delta_kw"] < 0


def test_carbon_intelligence_math_and_config_update(api_client_with_sim) -> None:
    client, ds_id = api_client_with_sim

    c1 = client.get(f"/api/v1/datasets/{ds_id}/carbon")
    assert c1.status_code == 200
    d1 = c1.json()
    assert d1["gross_emissions_kg"] > d1["net_emissions_kg"] > 0

    # Switch to India grid factor (0.716) with 0% offset -> net should equal gross and increase
    c2 = client.put(
        f"/api/v1/datasets/{ds_id}/carbon/config",
        json={
            "grid_factor_kg_per_kwh": 0.716,
            "renewable_offset_pct": 0.0,
            "accounting_method": "Location-Based",
            "region_name": "India National Grid",
            "use_hourly_profile": False,
        },
    )
    assert c2.status_code == 200
    d2 = c2.json()
    assert abs(d2["gross_emissions_kg"] - d2["net_emissions_kg"]) < 1e-2
    assert d2["net_emissions_kg"] > d1["net_emissions_kg"]
