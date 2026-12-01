# GridSense AI — System Architecture & Design System

## 1. Layered Architecture
GridSense AI separates presentation from compute and persistence:

- **Frontend (`frontend/`)**: Thin Streamlit shell (`app.py`), typed `httpx` API client (`api_client.py`) with dataset-versioned TTL caching, Plotly dark telemetry figures (`components/charts.py`), vendored offline-safe **Three.js** 3D Digital Twin (`components/threejs_twin.py`), and 10 modular workspaces (`views/`).
- **Backend (`backend/`)**: FastAPI application (`main.py`) with:
  - **Configuration (`core/config.py`)**: `pydantic-settings` with `GRIDSENSE_*` environment overrides.
  - **Structured Logging (`core/logging.py`)**: Single-line JSON logs with `X-Request-ID` correlation IDs and request duration timings.
  - **Computation Cache (`core/cache.py`)**: Thread-safe TTL cache partitioned by `dataset_id` with automatic invalidation on ingestion, carbon updates, ML training, anomaly triage, and optimization solves.
  - **Background Job Manager (`core/jobs.py`)**: `ThreadPoolExecutor` backed by the `background_jobs` table (`PENDING` → `RUNNING` with progress % → `COMPLETED`/`FAILED`), ensuring ML training, optimization, and PDF generation never block the UI.
  - **Domain Services (`backend/services/`)**: Pure modular services for ingestion, analytics, 3D Digital Twin simulation, ML pipeline, Model Observatory, ensemble anomaly detection, SciPy HiGHS optimization, carbon accounting, grounded Copilot, and ReportLab PDF generation.

## 2. Frontend Design System ("Industrial Telemetry Dark")
- **Palette**:
  - Canvas: `#060B14` | Surface: `#0D1524` | Elevated: `#131F33` | Border: `#1E2D45`
  - Primary Accent: Cyan `#00E5FF` | Secondary: Teal `#14B8A6` | Optimal/Savings: Electric Green `#10F59E`
  - Warning: Amber `#F59E0B` | Critical: Coral `#FF4D6D`
- **Typography**: `Space Grotesk` headings, `Inter` body text, `JetBrains Mono` with `tabular-nums` for telemetry metrics.
- **3D Digital Twin**: Vendored `frontend/static/three.min.js` renders 4 structural floor slabs, 8 load-colored translucent zone prisms, rotating equipment nodes, click raycasting, floor filtering, and exploded floor mode with zero external CDN dependencies.
