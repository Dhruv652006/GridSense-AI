# GridSense AI — Testing & Verification Guide

## Test Suites (`tests/`)
- `tests/test_phase1_core.py`: Health endpoint, dataset simulation/listing/pagination/deletion, CSV upload validation errors (`422`), and TTL computation cache invalidation.
- `tests/test_phase2_twin_carbon.py`: Command Center overview KPIs & Sankey topology, Energy Analytics aggregations/heatmap/LDC, 3D Digital Twin snapshot & thermal/PV simulation, and Carbon Intelligence factor math.
- `tests/test_phase3_ml_anomalies.py`: Async background training (`202` → `COMPLETED`) for Random Forest, XGBoost, and Seasonal ETS; 90% prediction interval ordering; SHAP drivers; Model Observatory PSI/KS drift checks; and Ensemble Anomaly detection & triage persistence.
- `tests/test_phase4_opt_copilot_reports.py`: SciPy HiGHS LP optimization cost & peak reduction feasibility, grounded AI Energy Copilot citations, and background PDF/CSV/Markdown report generation & download.
- `tests/test_phase5_e2e.py`: Vendored Three.js asset integrity, all frontend workspace imports, and strict chronological ML feature non-leakage verification.
- `tests/test_bill_scanner.py`: AI Electricity Bill Scanner end-to-end tests (BESCOM/MESCOM/HESCOM/GESCOM/CESC Karnataka/Indian/International extraction accuracy, PDF/multi-page PDF/PNG/JPG/blurry/rotated preprocessing & OCR, duplicate/invalid/missing field validation, encryption & PII masking, Viewer/Operator/Admin RBAC, and verified monthly billing separation).
- `tests/test_smart_alerts_and_bill_prediction.py`: Smart Energy Alert System (threshold breaches, sudden surge detection, ongoing anomaly deduplication, `Open`/`Investigating`/`Resolved` triage, RBAC, reliable-only floor/zone/equipment attribution) and Electricity Bill Prediction (Karnataka DISCOM priority, verified bill reuse, tariff config, optimization savings integration, no missing data fabrication).

## Running Automated Tests
```powershell
cd C:\Users\dhruv\.gemini\antigravity\scratch\gridsense-ai
.\.venv\Scripts\python.exe -m pytest tests/test_phase1_core.py tests/test_phase2_twin_carbon.py tests/test_phase3_ml_anomalies.py tests/test_phase4_opt_copilot_reports.py tests/test_phase5_e2e.py -v
```
