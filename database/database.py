"""SQLite persistence layer for GridSense AI."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import pandas as pd

from utils.helpers import DB_PATH, ensure_directories


@contextmanager
def get_connection(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with foreign keys enabled, committing and closing on exit."""
    ensure_directories()
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    """Create all required tables if they do not exist."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                source_type TEXT NOT NULL,
                uploaded_at TEXT NOT NULL,
                raw_rows INTEGER NOT NULL,
                cleaned_rows INTEGER NOT NULL,
                unique_timestamps INTEGER NOT NULL,
                start_ts TEXT NOT NULL,
                end_ts TEXT NOT NULL,
                has_zone INTEGER NOT NULL,
                has_equipment INTEGER NOT NULL,
                interval_hours REAL NOT NULL,
                summary_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS readings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                energy_consumption REAL NOT NULL,
                power_kw REAL NOT NULL,
                building_zone TEXT,
                equipment TEXT,
                hour INTEGER NOT NULL,
                day INTEGER NOT NULL,
                day_of_week INTEGER NOT NULL,
                month INTEGER NOT NULL,
                is_weekend INTEGER NOT NULL,
                FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS building_series (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                energy_consumption REAL NOT NULL,
                power_kw REAL NOT NULL,
                hour INTEGER NOT NULL,
                day INTEGER NOT NULL,
                day_of_week INTEGER NOT NULL,
                month INTEGER NOT NULL,
                is_weekend INTEGER NOT NULL,
                lag_1 REAL,
                lag_2 REAL,
                lag_24 REAL,
                rolling_mean_24 REAL,
                scaled_consumption REAL,
                FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS forecasts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                actual_kwh REAL,
                predicted_kwh REAL NOT NULL,
                baseline_kwh REAL,
                is_future INTEGER NOT NULL,
                horizon_hours INTEGER NOT NULL,
                model_name TEXT NOT NULL,
                mae REAL,
                rmse REAL,
                baseline_mae REAL,
                baseline_rmse REAL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS anomalies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                actual_kwh REAL NOT NULL,
                power_kw REAL NOT NULL,
                expected_min_kwh REAL NOT NULL,
                expected_max_kwh REAL NOT NULL,
                anomaly_score REAL NOT NULL,
                status TEXT NOT NULL,
                severity TEXT NOT NULL,
                explanation TEXT NOT NULL,
                FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS recommendations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER NOT NULL,
                category TEXT NOT NULL,
                priority TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                rationale TEXT NOT NULL,
                estimated_savings_kwh REAL NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_readings_ds ON readings(dataset_id, timestamp);
            CREATE INDEX IF NOT EXISTS idx_series_ds ON building_series(dataset_id, timestamp);
            CREATE INDEX IF NOT EXISTS idx_forecasts_ds ON forecasts(dataset_id, timestamp);
            CREATE INDEX IF NOT EXISTS idx_anomalies_ds ON anomalies(dataset_id, timestamp);
            """
        )


def save_dataset_and_readings(
    name: str,
    source_type: str,
    cleaned_df: pd.DataFrame,
    building_series_df: pd.DataFrame,
    summary_stats: Dict[str, Any],
    db_path: Path = DB_PATH,
) -> int:
    """Persist dataset metadata, cleaned readings, and aggregated building series."""
    init_db(db_path)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO datasets (
                name, source_type, uploaded_at, raw_rows, cleaned_rows,
                unique_timestamps, start_ts, end_ts, has_zone, has_equipment,
                interval_hours, summary_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                name,
                source_type,
                now_iso,
                int(summary_stats["raw_rows"]),
                int(summary_stats["cleaned_rows"]),
                int(summary_stats["unique_timestamps"]),
                str(summary_stats["start_ts"]),
                str(summary_stats["end_ts"]),
                int(bool(summary_stats["has_zone"])),
                int(bool(summary_stats["has_equipment"])),
                float(summary_stats["interval_hours"]),
                json.dumps(summary_stats),
            ),
        )
        dataset_id = int(cur.lastrowid)

        readings_rows = [
            (
                dataset_id,
                row["timestamp"].strftime("%Y-%m-%d %H:%M:%S"),
                float(row["energy_consumption"]),
                float(row["power_kw"]),
                None if pd.isna(row.get("building_zone")) else str(row["building_zone"]),
                None if pd.isna(row.get("equipment")) else str(row["equipment"]),
                int(row["hour"]),
                int(row["day"]),
                int(row["day_of_week"]),
                int(row["month"]),
                int(row["is_weekend"]),
            )
            for _, row in cleaned_df.iterrows()
        ]
        conn.executemany(
            """
            INSERT INTO readings (
                dataset_id, timestamp, energy_consumption, power_kw,
                building_zone, equipment, hour, day, day_of_week, month, is_weekend
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            readings_rows,
        )

        series_rows = [
            (
                dataset_id,
                row["timestamp"].strftime("%Y-%m-%d %H:%M:%S"),
                float(row["energy_consumption"]),
                float(row["power_kw"]),
                int(row["hour"]),
                int(row["day"]),
                int(row["day_of_week"]),
                int(row["month"]),
                int(row["is_weekend"]),
                None if pd.isna(row["lag_1"]) else float(row["lag_1"]),
                None if pd.isna(row["lag_2"]) else float(row["lag_2"]),
                None if pd.isna(row["lag_24"]) else float(row["lag_24"]),
                None if pd.isna(row["rolling_mean_24"]) else float(row["rolling_mean_24"]),
                None if pd.isna(row["scaled_consumption"]) else float(row["scaled_consumption"]),
            )
            for _, row in building_series_df.iterrows()
        ]
        conn.executemany(
            """
            INSERT INTO building_series (
                dataset_id, timestamp, energy_consumption, power_kw,
                hour, day, day_of_week, month, is_weekend,
                lag_1, lag_2, lag_24, rolling_mean_24, scaled_consumption
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            series_rows,
        )
    return dataset_id


def save_forecasts(
    dataset_id: int,
    forecast_df: pd.DataFrame,
    horizon_hours: int,
    model_name: str,
    metrics: Dict[str, float],
    db_path: Path = DB_PATH,
) -> None:
    """Replace and persist forecast rows for a dataset."""
    init_db(db_path)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM forecasts WHERE dataset_id = ?", (dataset_id,))
        rows = [
            (
                dataset_id,
                pd.Timestamp(row["timestamp"]).strftime("%Y-%m-%d %H:%M:%S"),
                None if pd.isna(row.get("actual_kwh")) else float(row["actual_kwh"]),
                float(row["predicted_kwh"]),
                None if pd.isna(row.get("baseline_kwh")) else float(row["baseline_kwh"]),
                int(bool(row["is_future"])),
                int(horizon_hours),
                model_name,
                float(metrics.get("mae", 0.0)),
                float(metrics.get("rmse", 0.0)),
                float(metrics.get("baseline_mae", 0.0)),
                float(metrics.get("baseline_rmse", 0.0)),
                now_iso,
            )
            for _, row in forecast_df.iterrows()
        ]
        conn.executemany(
            """
            INSERT INTO forecasts (
                dataset_id, timestamp, actual_kwh, predicted_kwh, baseline_kwh,
                is_future, horizon_hours, model_name, mae, rmse,
                baseline_mae, baseline_rmse, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def save_anomalies(dataset_id: int, anomalies_df: pd.DataFrame, db_path: Path = DB_PATH) -> None:
    """Replace and persist anomaly detection rows for a dataset."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM anomalies WHERE dataset_id = ?", (dataset_id,))
        if anomalies_df.empty:
            return
        rows = [
            (
                dataset_id,
                pd.Timestamp(row["timestamp"]).strftime("%Y-%m-%d %H:%M:%S"),
                float(row["actual_kwh"]),
                float(row["power_kw"]),
                float(row["expected_min_kwh"]),
                float(row["expected_max_kwh"]),
                float(row["anomaly_score"]),
                str(row["status"]),
                str(row["severity"]),
                str(row["explanation"]),
            )
            for _, row in anomalies_df.iterrows()
        ]
        conn.executemany(
            """
            INSERT INTO anomalies (
                dataset_id, timestamp, actual_kwh, power_kw,
                expected_min_kwh, expected_max_kwh, anomaly_score,
                status, severity, explanation
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def save_recommendations(
    dataset_id: int,
    recommendations: List[Dict[str, Any]],
    db_path: Path = DB_PATH,
) -> None:
    """Replace and persist energy optimization recommendations for a dataset."""
    init_db(db_path)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM recommendations WHERE dataset_id = ?", (dataset_id,))
        rows = [
            (
                dataset_id,
                str(rec["category"]),
                str(rec["priority"]),
                str(rec["title"]),
                str(rec["description"]),
                str(rec["rationale"]),
                float(rec["estimated_savings_kwh"]),
                now_iso,
            )
            for rec in recommendations
        ]
        conn.executemany(
            """
            INSERT INTO recommendations (
                dataset_id, category, priority, title, description,
                rationale, estimated_savings_kwh, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def list_datasets(db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    """Return all stored datasets sorted newest first."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM datasets ORDER BY id DESC"
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["summary"] = json.loads(item["summary_json"])
        result.append(item)
    return result


def get_latest_dataset_id(db_path: Path = DB_PATH) -> Optional[int]:
    """Return the most recently saved dataset ID, or None if DB is empty."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT id FROM datasets ORDER BY id DESC LIMIT 1").fetchone()
    return int(row["id"]) if row else None


def load_dataset_bundle(dataset_id: int, db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    """Load complete dataset, readings, building_series, forecasts, anomalies, and recommendations."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        ds_row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        if ds_row is None:
            return None

        dataset_meta = dict(ds_row)
        dataset_meta["summary"] = json.loads(dataset_meta["summary_json"])

        readings_df = pd.read_sql_query(
            "SELECT * FROM readings WHERE dataset_id = ? ORDER BY timestamp ASC",
            conn,
            params=(dataset_id,),
        )
        if not readings_df.empty:
            readings_df["timestamp"] = pd.to_datetime(readings_df["timestamp"])

        series_df = pd.read_sql_query(
            "SELECT * FROM building_series WHERE dataset_id = ? ORDER BY timestamp ASC",
            conn,
            params=(dataset_id,),
        )
        if not series_df.empty:
            series_df["timestamp"] = pd.to_datetime(series_df["timestamp"])

        forecasts_df = pd.read_sql_query(
            "SELECT * FROM forecasts WHERE dataset_id = ? ORDER BY timestamp ASC",
            conn,
            params=(dataset_id,),
        )
        if not forecasts_df.empty:
            forecasts_df["timestamp"] = pd.to_datetime(forecasts_df["timestamp"])

        anomalies_df = pd.read_sql_query(
            "SELECT * FROM anomalies WHERE dataset_id = ? ORDER BY timestamp ASC",
            conn,
            params=(dataset_id,),
        )
        if not anomalies_df.empty:
            anomalies_df["timestamp"] = pd.to_datetime(anomalies_df["timestamp"])

        rec_rows = conn.execute(
            "SELECT * FROM recommendations WHERE dataset_id = ? ORDER BY id ASC",
            (dataset_id,),
        ).fetchall()
        recommendations = [dict(r) for r in rec_rows]

    return {
        "meta": dataset_meta,
        "readings_df": readings_df,
        "building_series_df": series_df,
        "forecasts_df": forecasts_df,
        "anomalies_df": anomalies_df,
        "recommendations": recommendations,
    }


def delete_dataset(dataset_id: int, db_path: Path = DB_PATH) -> None:
    """Delete a dataset and all associated records via cascading delete."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
