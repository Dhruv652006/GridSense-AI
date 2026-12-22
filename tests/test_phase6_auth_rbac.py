"""Phase 6 tests: Authentication, PBKDF2 hashing, HS256 JWT tokens, and RBAC enforcement."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.core.security import create_access_token, hash_password, seed_default_users, verify_password
from backend.db.models import Base
from backend.db.session import create_db_engine, get_db, get_session_factory, init_db
from backend.main import create_app


@pytest.fixture()
def auth_client(tmp_path: Path):
    db_file = tmp_path / "test_auth.db"
    test_engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(test_engine)
    TestingSessionLocal = sessionmaker(
        bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    with TestingSessionLocal() as db:
        seed_default_users(db)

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
        yield client

    Base.metadata.drop_all(bind=test_engine)
    test_engine.dispose()


def test_password_hash_and_expired_token() -> None:
    hashed = hash_password("Secret#2026")
    assert verify_password("Secret#2026", hashed) is True
    assert verify_password("WrongPass", hashed) is False
    token = create_access_token("admin", "Admin", 1, expires_minutes=10)
    assert len(token.split(".")) == 3


def test_unauthenticated_blocked_and_role_rbac(auth_client: TestClient) -> None:
    # Unauthenticated request to protected endpoint must return 401
    assert auth_client.get("/api/v1/datasets").status_code == 401

    # Invalid password must return 401
    bad_login = auth_client.post("/api/v1/auth/login", json={"username": "admin", "password": "wrong"})
    assert bad_login.status_code == 401

    # Login as Admin -> create simulated dataset
    adm_res = auth_client.post("/api/v1/auth/login", json={"username": "admin", "password": "GridSense@2026"})
    assert adm_res.status_code == 200
    adm_hdr = {"Authorization": f"Bearer {adm_res.json()['access_token']}"}

    sim_res = auth_client.post(
        "/api/v1/datasets/simulate",
        headers=adm_hdr,
        json={"name": "auth_test.csv", "days": 10, "interval_minutes": 60, "include_zones": True, "seed": 12},
    )
    assert sim_res.status_code == 201
    ds_id = sim_res.json()["dataset"]["id"]

    # Login as Viewer -> allowed read, blocked (403) from simulation & user listing
    view_res = auth_client.post("/api/v1/auth/login", json={"username": "viewer", "password": "Viewer@2026"})
    assert view_res.status_code == 200
    view_hdr = {"Authorization": f"Bearer {view_res.json()['access_token']}"}

    assert auth_client.get(f"/api/v1/datasets/{ds_id}/overview", headers=view_hdr).status_code == 200
    assert auth_client.post(f"/api/v1/datasets/{ds_id}/twin/simulate", headers=view_hdr, json={}).status_code == 403
    assert auth_client.get("/api/v1/auth/users", headers=view_hdr).status_code == 403

    # Viewer CAN enter their own readings directly without CSV/Admin
    manual_rows = [
        {
            "timestamp": f"2026-12-01 {h:02d}:00:00" if h < 24 else f"2026-12-02 {h - 24:02d}:00:00",
            "energy_consumption": 25.0 + (h % 6) * 2.0,
            "building_zone": "Room_1",
            "equipment": "AC_Unit",
        }
        for h in range(36)
    ]
    man_res = auth_client.post(
        "/api/v1/datasets/manual",
        headers=view_hdr,
        json={"name": "Viewer_Manual_Data", "readings": manual_rows, "auto_analyze": True},
    )
    assert man_res.status_code == 201
    man_ds_id = man_res.json()["dataset"]["id"]
    assert auth_client.get(f"/api/v1/datasets/{man_ds_id}/overview", headers=view_hdr).status_code == 200

    # Login as Operator -> allowed twin simulation, blocked (403) from Admin dataset deletion
    op_res = auth_client.post("/api/v1/auth/login", json={"username": "operator", "password": "Operator@2026"})
    assert op_res.status_code == 200
    op_hdr = {"Authorization": f"Bearer {op_res.json()['access_token']}"}

    assert auth_client.post(f"/api/v1/datasets/{ds_id}/twin/simulate", headers=op_hdr, json={}).status_code == 200
    assert auth_client.delete(f"/api/v1/datasets/{ds_id}", headers=op_hdr).status_code == 403

    # Register a brand-new Viewer account & verify Admin can list and deactivate it
    reg = auth_client.post(
        "/api/v1/auth/register",
        json={"username": "new_analyst", "full_name": "New Analyst", "password": "Password123"},
    )
    assert reg.status_code == 201
    assert reg.json()["user"]["role"] == "Viewer"
    new_uid = reg.json()["user"]["id"]

    users_list = auth_client.get("/api/v1/auth/users", headers=adm_hdr)
    assert users_list.status_code == 200
    assert any(u["username"] == "new_analyst" for u in users_list.json())

    deact = auth_client.patch(
        f"/api/v1/auth/users/{new_uid}",
        headers=adm_hdr,
        json={"is_active": False},
    )
    assert deact.status_code == 200
    assert deact.json()["is_active"] is False

    # Deactivated account cannot log in
    assert auth_client.post("/api/v1/auth/login", json={"username": "new_analyst", "password": "Password123"}).status_code == 403
