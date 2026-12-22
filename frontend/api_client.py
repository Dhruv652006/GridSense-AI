"""Typed HTTPX API client with JWT Bearer auth & Streamlit TTL caching."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import httpx
import streamlit as st

API_BASE_URL = os.environ.get("GRIDSENSE_API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


class APIClientError(RuntimeError):
    """Raised when the FastAPI backend returns an error or is unreachable."""


def _auth_headers() -> Dict[str, str]:
    token = st.session_state.get("gs_access_token")
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


def _client() -> httpx.Client:
    return httpx.Client(base_url=API_BASE_URL, timeout=30.0, headers=_auth_headers())


def _handle(resp: httpx.Response) -> Any:
    if resp.status_code == 401:
        st.session_state.pop("gs_access_token", None)
        st.session_state.pop("gs_user", None)
    if resp.status_code >= 400:
        try:
            body = resp.json()
            msg = body.get("detail") or body.get("error", {}).get("message") or resp.text
        except Exception:
            msg = resp.text
        raise APIClientError(f"API {resp.status_code}: {msg}")
    if resp.status_code == 204:
        return None
    return resp.json()


def get_cache_version() -> int:
    return int(st.session_state.get("gs_cache_version", 1))


def bump_cache_version() -> None:
    st.session_state["gs_cache_version"] = get_cache_version() + 1


def check_health() -> Dict[str, Any]:
    with httpx.Client(base_url=API_BASE_URL, timeout=5.0) as c:
        return _handle(c.get("/health"))


# --- Authentication & User Management ---
def login_user(username: str, password: str) -> Dict[str, Any]:
    with httpx.Client(base_url=API_BASE_URL, timeout=15.0) as c:
        res = _handle(c.post("/api/v1/auth/login", json={"username": username, "password": password}))
    bump_cache_version()
    return res


def register_viewer(username: str, full_name: str, email: Optional[str], password: str) -> Dict[str, Any]:
    with httpx.Client(base_url=API_BASE_URL, timeout=15.0) as c:
        res = _handle(
            c.post(
                "/api/v1/auth/register",
                json={"username": username, "full_name": full_name, "email": email or None, "password": password},
            )
        )
    bump_cache_version()
    return res


def fetch_me() -> Dict[str, Any]:
    with _client() as c:
        return _handle(c.get("/api/v1/auth/me"))


def fetch_users() -> List[Dict[str, Any]]:
    with _client() as c:
        return _handle(c.get("/api/v1/auth/users"))


def create_user(payload: Dict[str, Any]) -> Dict[str, Any]:
    with _client() as c:
        return _handle(c.post("/api/v1/auth/users", json=payload))


def update_user(user_id: int, payload: Dict[str, Any]) -> Dict[str, Any]:
    with _client() as c:
        return _handle(c.patch(f"/api/v1/auth/users/{user_id}", json=payload))


# --- Telemetry, Twin, ML, Optimization & Reports ---
@st.cache_data(ttl=45, show_spinner=False)
def _cached_get(path: str, params_items: tuple, token_tag: str, cache_ver: int) -> Any:
    headers = {"Authorization": f"Bearer {token_tag}"} if token_tag else {}
    with httpx.Client(base_url=API_BASE_URL, timeout=30.0, headers=headers) as c:
        return _handle(c.get(path, params=dict(params_items)))


def _token_tag() -> str:
    return str(st.session_state.get("gs_access_token") or "")


def fetch_datasets(cache_ver: int, page: int = 1, page_size: int = 50) -> Dict[str, Any]:
    return _cached_get("/api/v1/datasets", (("page", page), ("page_size", page_size)), _token_tag(), cache_ver)


def fetch_overview(dataset_id: int, cache_ver: int) -> Dict[str, Any]:
    return _cached_get(f"/api/v1/datasets/{dataset_id}/overview", (), _token_tag(), cache_ver)


def fetch_analytics(dataset_id: int, cache_ver: int) -> Dict[str, Any]:
    return _cached_get(f"/api/v1/datasets/{dataset_id}/analytics", (), _token_tag(), cache_ver)


def fetch_twin_state(dataset_id: int, timestamp_index: Optional[int], cache_ver: int) -> Dict[str, Any]:
    params = (("timestamp_index", timestamp_index),) if timestamp_index is not None else ()
    return _cached_get(f"/api/v1/datasets/{dataset_id}/twin", params, _token_tag(), cache_ver)


def simulate_twin(dataset_id: int, payload: Dict[str, Any]) -> Dict[str, Any]:
    with _client() as c:
        return _handle(c.post(f"/api/v1/datasets/{dataset_id}/twin/simulate", json=payload))


def fetch_forecasts(dataset_id: int, model_type: Optional[str], cache_ver: int) -> Dict[str, Any]:
    params = (("model_type", model_type),) if model_type else ()
    return _cached_get(f"/api/v1/datasets/{dataset_id}/forecasts", params, _token_tag(), cache_ver)


def enqueue_forecast_training(dataset_id: int, payload: Dict[str, Any]) -> Dict[str, Any]:
    with _client() as c:
        return _handle(c.post(f"/api/v1/datasets/{dataset_id}/forecasts/train", json=payload))


def fetch_observatory(dataset_id: Optional[int], cache_ver: int) -> Dict[str, Any]:
    params = (("dataset_id", dataset_id),) if dataset_id is not None else ()
    return _cached_get("/api/v1/models", params, _token_tag(), cache_ver)


def fetch_anomalies(
    dataset_id: int,
    page: int,
    page_size: int,
    severity: Optional[str],
    status: Optional[str],
    cache_ver: int,
) -> Dict[str, Any]:
    params: list[tuple[str, Any]] = [("page", page), ("page_size", page_size)]
    if severity and severity != "All":
        params.append(("severity", severity))
    if status and status != "All":
        params.append(("status", status))
    return _cached_get(f"/api/v1/datasets/{dataset_id}/anomalies", tuple(params), _token_tag(), cache_ver)


def run_anomaly_detection(dataset_id: int, contamination: float, z_threshold: float) -> Dict[str, Any]:
    with _client() as c:
        res = _handle(
            c.post(
                f"/api/v1/datasets/{dataset_id}/anomalies/detect",
                json={"contamination": contamination, "z_threshold": z_threshold},
            )
        )
    bump_cache_version()
    return res


def update_anomaly_status(anomaly_id: int, status: str, operator_note: Optional[str]) -> Dict[str, Any]:
    with _client() as c:
        res = _handle(
            c.patch(
                f"/api/v1/anomalies/{anomaly_id}",
                json={"status": status, "operator_note": operator_note},
            )
        )
    bump_cache_version()
    return res


def enqueue_optimization(dataset_id: int, payload: Dict[str, Any]) -> Dict[str, Any]:
    with _client() as c:
        return _handle(c.post(f"/api/v1/datasets/{dataset_id}/optimization/solve", json=payload))


def fetch_latest_optimization(dataset_id: int) -> Optional[Dict[str, Any]]:
    with _client() as c:
        resp = c.get(f"/api/v1/datasets/{dataset_id}/optimization/latest")
        if resp.status_code == 404:
            return None
        return _handle(resp)


def fetch_carbon(dataset_id: int, cache_ver: int) -> Dict[str, Any]:
    return _cached_get(f"/api/v1/datasets/{dataset_id}/carbon", (), _token_tag(), cache_ver)


def update_carbon_config(dataset_id: int, payload: Dict[str, Any]) -> Dict[str, Any]:
    with _client() as c:
        res = _handle(c.put(f"/api/v1/datasets/{dataset_id}/carbon/config", json=payload))
    bump_cache_version()
    return res


def ask_copilot(dataset_id: int, question: str) -> Dict[str, Any]:
    with _client() as c:
        return _handle(c.post(f"/api/v1/datasets/{dataset_id}/copilot/ask", json={"question": question}))


def fetch_copilot_history(dataset_id: int) -> List[Dict[str, Any]]:
    with _client() as c:
        return _handle(c.get(f"/api/v1/datasets/{dataset_id}/copilot/history"))


def upload_csv_dataset(filename: str, content_bytes: bytes) -> Dict[str, Any]:
    with _client() as c:
        res = _handle(
            c.post(
                "/api/v1/datasets/upload",
                files={"file": (filename, content_bytes, "text/csv")},
                timeout=60.0,
            )
        )
    bump_cache_version()
    return res


def simulate_new_dataset(payload: Dict[str, Any]) -> Dict[str, Any]:
    with _client() as c:
        res = _handle(c.post("/api/v1/datasets/simulate", json=payload, timeout=60.0))
    bump_cache_version()
    return res


def submit_manual_dataset(payload: Dict[str, Any]) -> Dict[str, Any]:
    with _client() as c:
        res = _handle(c.post("/api/v1/datasets/manual", json=payload, timeout=60.0))
    bump_cache_version()
    return res


def delete_dataset(dataset_id: int) -> None:
    with _client() as c:
        _handle(c.delete(f"/api/v1/datasets/{dataset_id}"))
    bump_cache_version()


def enqueue_report(dataset_id: int, report_type: str) -> Dict[str, Any]:
    with _client() as c:
        return _handle(
            c.post(
                f"/api/v1/datasets/{dataset_id}/reports/generate",
                json={"report_type": report_type},
            )
        )


def fetch_reports(dataset_id: int) -> List[Dict[str, Any]]:
    with _client() as c:
        return _handle(c.get(f"/api/v1/datasets/{dataset_id}/reports"))


def download_report_bytes(report_id: int) -> bytes:
    with _client() as c:
        resp = c.get(f"/api/v1/reports/{report_id}/download", timeout=60.0)
        if resp.status_code >= 400:
            raise APIClientError(f"Download failed ({resp.status_code})")
        return resp.content


def fetch_job(job_id: str) -> Dict[str, Any]:
    with _client() as c:
        return _handle(c.get(f"/api/v1/jobs/{job_id}"))


# --- AI Electricity Bill Scanner ---
def upload_bill_document(filename: str, content_bytes: bytes, content_type: str = "application/octet-stream") -> Dict[str, Any]:
    with _client() as c:
        res = _handle(
            c.post(
                "/api/v1/bills/upload",
                files={"file": (filename, content_bytes, content_type)},
                timeout=60.0,
            )
        )
    bump_cache_version()
    return res


def fetch_bill_status(bill_id: int) -> Dict[str, Any]:
    with _client() as c:
        return _handle(c.get(f"/api/v1/bills/{bill_id}/status"))


def fetch_bill_extraction(bill_id: int) -> Dict[str, Any]:
    with _client() as c:
        return _handle(c.get(f"/api/v1/bills/{bill_id}/extraction"))


def review_bill_extraction(bill_id: int, payload: Dict[str, Any]) -> Dict[str, Any]:
    with _client() as c:
        res = _handle(c.put(f"/api/v1/bills/{bill_id}/review", json=payload))
    bump_cache_version()
    return res


def confirm_bill_submission(bill_id: int, confirm_accurate: bool = True, note: Optional[str] = None) -> Dict[str, Any]:
    with _client() as c:
        res = _handle(
            c.post(
                f"/api/v1/bills/{bill_id}/confirm",
                json={"confirm_accurate": confirm_accurate, "note": note},
            )
        )
    bump_cache_version()
    return res


def fetch_bill_history(cache_ver: int) -> Dict[str, Any]:
    return _cached_get("/api/v1/bills/history", (), _token_tag(), cache_ver)


def fetch_bill_preview_bytes(bill_id: int) -> bytes:
    with _client() as c:
        resp = c.get(f"/api/v1/bills/{bill_id}/document", timeout=30.0)
        if resp.status_code >= 400:
            raise APIClientError(f"Preview unavailable ({resp.status_code})")
        return resp.content


def fetch_verified_billing_analytics(cache_ver: int) -> Dict[str, Any]:
    return _cached_get("/api/v1/bills/analytics/summary", (), _token_tag(), cache_ver)


def fetch_bill_providers() -> List[Dict[str, Any]]:
    with _client() as c:
        return _handle(c.get("/api/v1/bills/settings/providers"))


def update_bill_settings(payload: Dict[str, Any]) -> Dict[str, Any]:
    with _client() as c:
        res = _handle(c.put("/api/v1/bills/settings", json=payload))
    bump_cache_version()
    return res


# --- Smart Energy Alert System ---
def fetch_smart_alerts(dataset_id: int, cache_ver: int) -> Dict[str, Any]:
    return _cached_get(f"/api/v1/datasets/{dataset_id}/alerts", (), _token_tag(), cache_ver)


def evaluate_smart_alerts(dataset_id: int) -> Dict[str, Any]:
    with _client() as c:
        res = _handle(c.post(f"/api/v1/datasets/{dataset_id}/alerts/evaluate"))
    bump_cache_version()
    return res


def update_smart_alert_config(dataset_id: int, payload: Dict[str, Any]) -> Dict[str, Any]:
    with _client() as c:
        res = _handle(c.put(f"/api/v1/datasets/{dataset_id}/alerts/config", json=payload))
    bump_cache_version()
    return res


def update_smart_alert_status(alert_id: int, status: str, operator_note: Optional[str]) -> Dict[str, Any]:
    with _client() as c:
        res = _handle(
            c.patch(
                f"/api/v1/alerts/{alert_id}",
                json={"status": status, "operator_note": operator_note},
            )
        )
    bump_cache_version()
    return res


# --- Electricity Bill Prediction & Tariffs ---
def fetch_provider_tariffs(cache_ver: int) -> List[Dict[str, Any]]:
    return _cached_get("/api/v1/bills/tariffs", (), _token_tag(), cache_ver)


def update_provider_tariff(provider_code: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    with _client() as c:
        res = _handle(c.put(f"/api/v1/bills/tariffs/{provider_code}", json=payload))
    bump_cache_version()
    return res


def predict_electricity_bill(payload: Dict[str, Any]) -> Dict[str, Any]:
    with _client() as c:
        return _handle(c.post("/api/v1/bills/predict", json=payload, timeout=30.0))
