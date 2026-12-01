# GridSense AI — REST API Reference (`/api/v1`)

Interactive OpenAPI/Swagger documentation is available at `http://127.0.0.1:8000/docs` when the backend is running.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness check returning DB connectivity, active background jobs, dataset count, and `auth_enabled` |
| `POST` | `/api/v1/auth/login` | Authenticate user and receive HS256 JWT Bearer token |
| `POST` | `/api/v1/auth/register` | Register a new `Viewer` account and receive JWT token |
| `GET` | `/api/v1/auth/me` | Return current authenticated user profile |
| `GET` | `/api/v1/auth/users` | (`Admin`) List all platform users |
| `POST` | `/api/v1/auth/users` | (`Admin`) Provision user with `Admin` / `Operator` / `Viewer` role |
| `PATCH` | `/api/v1/auth/users/{user_id}` | (`Admin`) Update user role or active status |
| `GET` | `/api/v1/datasets` | Paginated list of registered datasets |
| `GET` | `/api/v1/datasets/{id}` | Retrieve metadata for a specific dataset |
| `POST` | `/api/v1/datasets/upload` | Upload and validate CSV (`timestamp`, `energy_consumption`, optional zone/equipment/weather) |
| `POST` | `/api/v1/datasets/simulate` | Generate multi-floor synthetic building dataset |
| `DELETE` | `/api/v1/datasets/{id}` | Delete dataset and cascade child telemetry, models, anomalies, and reports |
| `GET` | `/api/v1/datasets/{id}/readings` | Paginated telemetry rows with optional `zone` & `equipment` filters |
| `GET` | `/api/v1/datasets/{id}/overview` | Command Center KPIs, Sankey flows, demand curve, insights, and alerts |
| `GET` | `/api/v1/datasets/{id}/analytics` | Hourly/daily/weekly/monthly profiles, 7×24 heatmap, LDC, zone & equipment benchmarks |
| `GET` | `/api/v1/datasets/{id}/twin` | Multi-floor Digital Twin state at latest or selected `timestamp_index` |
| `POST` | `/api/v1/datasets/{id}/twin/simulate` | What-if thermal, occupancy, lighting, and solar PV simulation |
| `POST` | `/api/v1/datasets/{id}/forecasts/train` | Async (`202`) training of Random Forest, XGBoost, and/or Seasonal ETS + SHAP |
| `GET` | `/api/v1/datasets/{id}/forecasts` | Active/selected model metrics, prediction intervals, and SHAP feature drivers |
| `GET` | `/api/v1/models` | Model Observatory: version registry, benchmarks, PSI/KS drift, and job history |
| `POST` | `/api/v1/datasets/{id}/anomalies/detect` | Run ensemble Isolation Forest + MAD Z-Score + Forecast Residual detector |
| `GET` | `/api/v1/datasets/{id}/anomalies` | Paginated anomalies filtered by `severity` & `status` plus timeline |
| `PATCH` | `/api/v1/anomalies/{anomaly_id}` | Update triage `status` (`Open`/`Investigating`/`Resolved`) and `operator_note` |
| `POST` | `/api/v1/datasets/{id}/optimization/solve` | Async (`202`) 24-hour SciPy HiGHS LP optimization for TOU/demand/BESS/HVAC |
| `GET` | `/api/v1/datasets/{id}/optimization/latest` | Latest optimization schedule, savings, and control actions |
| `GET` | `/api/v1/datasets/{id}/carbon` | Scope 2 carbon report, hourly intensity curve, zone emissions, and formula audit |
| `PUT` | `/api/v1/datasets/{id}/carbon/config` | Update grid emission factor, renewable offset %, and accounting method |
| `POST` | `/api/v1/datasets/{id}/copilot/ask` | Submit grounded analytical query to AI Energy Copilot |
| `GET` | `/api/v1/datasets/{id}/copilot/history` | Fetch Copilot conversation history for dataset |
| `POST` | `/api/v1/datasets/{id}/reports/generate` | Async (`202`) generation of PDF, Markdown, or CSV exports |
| `GET` | `/api/v1/datasets/{id}/reports` | List generated report artifacts |
| `GET` | `/api/v1/reports/{report_id}/download` | Download generated report file |
| `GET` | `/api/v1/jobs/{job_id}` | Poll asynchronous background job status, progress %, and result |
