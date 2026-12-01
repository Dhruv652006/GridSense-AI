"""Cloud production entrypoint running FastAPI + Streamlit inside one container."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def wait_for_backend(url: str, timeout_s: float = 120.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            r = httpx.get(f"{url}/health", timeout=3.0)
            if r.status_code == 200 and r.json().get("db_ok"):
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Backend failed to become healthy at {url} within {timeout_s}s.")


def main() -> None:
    py = sys.executable
    default_port = "7860" if os.environ.get("SPACE_ID") else "8501"
    ui_port = str(os.environ.get("PORT", default_port))
    api_url = os.environ.get("GRIDSENSE_API_BASE_URL", "http://127.0.0.1:8000")

    print(f"[GridSense AI] Booting FastAPI backend on 127.0.0.1:8000 ...")
    backend_proc = subprocess.Popen(
        [py, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(PROJECT_ROOT),
    )

    frontend_proc = None

    def _shutdown(*_args) -> None:
        if frontend_proc is not None and frontend_proc.poll() is None:
            frontend_proc.terminate()
        if backend_proc.poll() is None:
            backend_proc.terminate()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    try:
        wait_for_backend(api_url, timeout_s=120.0)
        print(f"[GridSense AI] Backend ready. Starting Streamlit UI on 0.0.0.0:{ui_port} ...")
        frontend_proc = subprocess.Popen(
            [
                py,
                "-m",
                "streamlit",
                "run",
                "frontend/app.py",
                "--server.address",
                "0.0.0.0",
                "--server.port",
                ui_port,
                "--server.headless",
                "true",
                "--browser.gatherUsageStats",
                "false",
                "--server.enableCORS",
                "false",
                "--server.enableXsrfProtection",
                "false",
            ],
            cwd=str(PROJECT_ROOT),
        )
        while True:
            b_rc = backend_proc.poll()
            f_rc = frontend_proc.poll()
            if b_rc is not None:
                raise SystemExit(f"Backend exited with code {b_rc}")
            if f_rc is not None:
                raise SystemExit(f"Frontend exited with code {f_rc}")
            time.sleep(2.0)
    finally:
        _shutdown()


if __name__ == "__main__":
    main()
