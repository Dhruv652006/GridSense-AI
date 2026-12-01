"""Unified launcher for GridSense AI (FastAPI backend + Streamlit frontend)."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def wait_for_backend(url: str, timeout_s: float = 60.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            r = httpx.get(f"{url}/health", timeout=2.0)
            if r.status_code == 200 and r.json().get("db_ok"):
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Backend did not become healthy at {url} within {timeout_s}s.")


def main() -> None:
    py = sys.executable
    api_url = os.environ.get("GRIDSENSE_API_BASE_URL", "http://127.0.0.1:8000")

    print("[GridSense AI] Starting FastAPI backend on http://127.0.0.1:8000 ...")
    backend_proc = subprocess.Popen(
        [py, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(PROJECT_ROOT),
    )

    try:
        wait_for_backend(api_url, timeout_s=90.0)
        print("[GridSense AI] Backend healthy. Launching Streamlit UI on http://127.0.0.1:8501 ...")
        frontend_proc = subprocess.Popen(
            [py, "-m", "streamlit", "run", "frontend/app.py", "--server.port", "8501", "--server.headless", "true"],
            cwd=str(PROJECT_ROOT),
        )
        frontend_proc.wait()
    except KeyboardInterrupt:
        print("\n[GridSense AI] Shutting down...")
    finally:
        backend_proc.terminate()
        try:
            backend_proc.wait(timeout=5)
        except Exception:
            backend_proc.kill()


if __name__ == "__main__":
    main()
