# GridSense AI — Testing & Verification Guide

## Test Suites (`tests/`)
- `tests/test_phase1_core.py`: Health endpoint, dataset simulation/listing/pagination/deletion, CSV upload validation errors (`422`), and TTL computation cache invalidation.
- `tests/test_phase2_twin_carbon.py`: Command Center overview KPIs & Sankey topology, Energy Analytics aggregations/heatmap/LDC, 3D Digital Twin snapshot & thermal/PV simulation, and Carbon Intelligence factor math.
- `tests/test_phase3_ml_anomalies.py`: Async background training (`202` → `COMPLETED`) for Random Forest, XGBoost, and Seasonal ETS; 90% prediction interval ordering; SHAP drivers; Model Observatory PSI/KS drift checks; and Ensemble Anomaly detection & triage persistence.
- `tests/test_phase4_opt_copilot_reports.py`: SciPy HiGHS LP optimization cost & peak reduction feasibility, grounded AI Energy Copilot citations, and background PDF/CSV/Markdown report generation & download.
- `tests/test_phase5_e2e.py`: Vendored Three.js asset integrity, all 10 frontend workspace imports, and strict chronological ML feature non-leakage verification.

## Running Automated Tests
```powershell
cd C:\Users\dhruv\.gemini\antigravity\scratch\gridsense-ai
.\.venv\Scripts\python.exe -m pytest tests/test_phase1_core.py tests/test_phase2_twin_carbon.py tests/test_phase3_ml_anomalies.py tests/test_phase4_opt_copilot_reports.py tests/test_phase5_e2e.py -v
```
