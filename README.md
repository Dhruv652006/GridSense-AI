# GridSense AI — Energy Intelligence Command Center

GridSense AI is a commercial-grade Smart Building Digital Twin, ML Forecasting, Ensemble Anomaly Intelligence, and MILP Optimization platform built with **FastAPI**, **SQLAlchemy 2.0**, **Scikit-learn**, **XGBoost**, **SHAP**, **Statsmodels**, **SciPy**, **Streamlit**, **Plotly**, and **Three.js**.

---

## Core Platform Workspaces (10 Modules)
1. **Command Center** — Executive KPI telemetry strip, interactive Plotly Sankey energy topology, Actual vs. Predicted demand curve, building status, AI operational insights, and live alert feed.
2. **Digital Twin Studio** — Interactive **Three.js 3D multi-floor building twin** (4 floors, 8 zones, 16 equipment systems) with floor isolation, exploded view, raycast zone inspection, historical playback, and physics-informed thermal/occupancy/PV simulation.
3. **Energy Analytics** — Hourly/daily/weekly/monthly trends, 7×24 demand intensity heatmap, Load Duration Curve, zone EUI (`kWh/m²`), and equipment end-use breakdowns.
4. **AI Forecast Lab** — Chronological training & comparison across **Random Forest**, **XGBoost**, **Seasonal ETS (Holt-Winters)**, and **Hourly-Weekend Baseline** with 90% prediction intervals and **SHAP** attributions.
5. **Anomaly Intelligence** — Ensemble **Isolation Forest + Contextual MAD Z-Score + Forecast Residual** detection, severity classification, explainable drivers, and operator investigation triage (`Open` / `Investigating` / `Resolved`).
6. **Optimization Studio** — Constraint-based **SciPy HiGHS LP** solver for peak demand shaving, TOU tariff arbitrage, BESS charge/discharge scheduling, and HVAC setback modulation.
7. **AI Energy Copilot** — Conversational assistant grounded strictly in persisted telemetry, trained ML metrics, SHAP drivers, anomalies, carbon ledger, and optimization schedules.
8. **Carbon Intelligence** — Configurable Scope 2 grid emission factors (`Location-Based` / `Market-Based`), regional presets, hourly marginal intensity curve, and transparent formula audit.
9. **Model Observatory** — Version registry, evaluation history (`MAE`, `RMSE`, `R²`, `MAPE`), **PSI & Kolmogorov-Smirnov** drift indicators, and async background job telemetry.
10. **Reports Center** — CSV upload & validation, synthetic campus simulator, and non-blocking background exports to **PDF**, **CSV**, and **Markdown**.
11. **Access & Users (Admin)** — JWT + RBAC authentication portal with starter/custom accounts and role management (`Admin` / `Operator` / `Viewer`).

---

## Starter Login Credentials
When the platform starts, 3 role-based accounts are automatically seeded (can be toggled off with `$env:GRIDSENSE_AUTH_ENABLED="false"`):
- **Admin:** `admin` / `GridSense@2026`
- **Operator:** `operator` / `Operator@2026`
- **Viewer:** `viewer` / `Viewer@2026`

---

## Quick Start (Windows PowerShell)

### 1. Create & Activate Virtual Environment
```powershell
cd C:\Users\dhruv\.gemini\antigravity\scratch\gridsense-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Launch Full Stack (FastAPI + Streamlit)
```powershell
python scripts/run_gridsense.py
```
- **Frontend UI:** `http://127.0.0.1:8501`
- **Backend API & Swagger Docs:** `http://127.0.0.1:8000/docs`

### 3. Optional PostgreSQL Configuration
Set `GRIDSENSE_DATABASE_URL` before launching:
```powershell
$env:GRIDSENSE_DATABASE_URL="postgresql+psycopg://user:password@localhost:5432/gridsense"
python scripts/run_gridsense.py
```

---

## Documentation Index
- [Architecture & Design System](docs/ARCHITECTURE.md)
- [REST API Specification](docs/API.md)
- [Database Schema & Indexing](docs/DATABASE.md)
- [Testing & Verification Guide](docs/TESTING.md)
