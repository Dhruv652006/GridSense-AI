"""FastAPI entrypoint for GridSense AI Energy Intelligence Platform."""

from __future__ import annotations

import threading
import time
import uuid
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select

from backend.api.v1 import (
    alerts,
    analytics,
    anomalies,
    auth,
    bills,
    carbon,
    copilot,
    datasets,
    forecasts,
    health,
    jobs,
    observatory,
    optimization,
    reports,
    twin,
)
from backend.core.config import settings
from backend.core.jobs import job_manager
from backend.core.logging import logger, request_id_ctx
from backend.core.security import seed_default_users
from backend.db.models import Anomaly, Dataset, ModelVersion, OptimizationRun, SmartEnergyAlert
from backend.db.session import SessionLocal, init_db
from backend.schemas.ml import TrainForecastRequest
from backend.schemas.phase4 import OptimizationRequest
from backend.services.alert_service import evaluate_and_sync_alerts
from backend.services.anomaly_service import detect_and_persist_anomalies
from backend.services.bill_prediction_service import seed_provider_tariffs
from backend.services.bill_service import seed_bill_providers
from backend.services.ingestion_service import (
    ensure_sample_csv_exists,
    persist_ingested_dataset,
)
from backend.services.ml_pipeline import train_and_persist_models
from backend.services.optimization_service import solve_and_persist_optimization


def bootstrap_initial_dataset() -> None:
    """Ensure sample dataset, starter users, anomalies, ML models, and optimization exist."""
    ensure_sample_csv_exists()
    with SessionLocal() as db:
        seed_default_users(db)
        seed_bill_providers(db)
        seed_provider_tariffs(db)
        ds = db.scalars(select(Dataset).order_by(Dataset.id)).first()
        if ds is None and settings.sample_csv_path.exists():
            raw_df = pd.read_csv(settings.sample_csv_path)
            ds = persist_ingested_dataset(
                db=db,
                name="Apex_Tower_60d_Campus.csv",
                source_type="sample",
                raw_df=raw_df,
            )

        if ds is not None:
            anom_count = int(
                db.scalar(select(func.count()).select_from(Anomaly).where(Anomaly.dataset_id == ds.id)) or 0
            )
            if anom_count == 0:
                detect_and_persist_anomalies(db, ds.id, contamination=0.03, z_threshold=3.0)

            alert_count = int(
                db.scalar(
                    select(func.count()).select_from(SmartEnergyAlert).where(SmartEnergyAlert.dataset_id == ds.id)
                )
                or 0
            )
            if alert_count == 0:
                evaluate_and_sync_alerts(db, ds.id)

            model_count = int(
                db.scalar(select(func.count()).select_from(ModelVersion).where(ModelVersion.dataset_id == ds.id)) or 0
            )
            if model_count == 0:
                try:
                    train_and_persist_models(
                        db,
                        ds,
                        TrainForecastRequest(model_types=["RandomForest", "XGBoost", "SeasonalETS"], horizon_hours=48),
                    )
                except Exception as exc:
                    logger.warning("Full bootstrap ML training fell back to RandomForest: %s", exc)
                    train_and_persist_models(
                        db,
                        ds,
                        TrainForecastRequest(model_types=["RandomForest"], horizon_hours=48),
                    )

            opt_count = int(
                db.scalar(select(func.count()).select_from(OptimizationRun).where(OptimizationRun.dataset_id == ds.id)) or 0
            )
            if opt_count == 0:
                solve_and_persist_optimization(db, ds.id, OptimizationRequest())

            logger.info("Bootstrapped initial sample dataset with ML & optimization", extra={"dataset_id": ds.id})


def _bootstrap_in_background() -> None:
    try:
        bootstrap_initial_dataset()
    except Exception as exc:
        logger.exception("Background dataset bootstrap failed: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    job_manager.ensure_started()
    init_db()
    with SessionLocal() as db:
        seed_default_users(db)
        seed_bill_providers(db)
        seed_provider_tariffs(db)
    threading.Thread(target=_bootstrap_in_background, daemon=True).start()
    logger.info("GridSense AI backend started")
    yield
    job_manager.shutdown()
    logger.info("GridSense AI backend stopped")


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Commercial Smart Building Digital Twin, ML Forecasting, Anomaly & Optimization API",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        token = request_id_ctx.set(req_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            response.headers["X-Request-ID"] = req_id
            logger.info(
                "HTTP request",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": duration_ms,
                },
            )
            return response
        finally:
            request_id_ctx.reset(token)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception):
        logger.exception("Unhandled server exception: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "INTERNAL_SERVER_ERROR",
                    "message": "An unexpected error occurred on the server.",
                    "details": {"type": type(exc).__name__},
                }
            },
        )

    settings.ensure_directories()
    if settings.static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(settings.static_dir)), name="static")

    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(datasets.router)
    app.include_router(bills.router)
    app.include_router(jobs.router)
    app.include_router(analytics.router)
    app.include_router(alerts.router)
    app.include_router(twin.router)
    app.include_router(carbon.router)
    app.include_router(forecasts.router)
    app.include_router(observatory.router)
    app.include_router(anomalies.router)
    app.include_router(optimization.router)
    app.include_router(copilot.router)
    app.include_router(reports.router)

    return app

app = create_app()
