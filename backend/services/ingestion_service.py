"""Data ingestion, validation, cleaning, feature engineering, and building simulation."""

from __future__ import annotations

import io
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sqlalchemy.orm import Session

from backend.core.config import settings
from backend.db.models import (
    BuildingSeries,
    CarbonConfig,
    Dataset,
    Equipment,
    TelemetryReading,
    Zone,
)


class DataValidationError(ValueError):
    """Raised when uploaded CSV or simulation parameters fail validation."""


REQUIRED_COLUMNS = {"timestamp", "energy_consumption"}

# Default rich multi-floor campus building topology for simulation & sample data
BUILDING_TOPOLOGY: List[Dict[str, Any]] = [
    {
        "code": "Lobby_Atrium",
        "name": "Lobby & Atrium",
        "floor": 1,
        "area_sqm": 620.0,
        "rated_kw": 28.0,
        "position": {"x": -1.6, "z": -1.2, "w": 2.8, "d": 2.2},
        "equipment": [
            {"name": "Atrium_LED_Grid", "category": "Lighting", "rated_kw": 12.0, "shiftable": False},
            {"name": "Main_AHU_1A", "category": "HVAC", "rated_kw": 16.0, "shiftable": False},
        ],
        "weight": 0.08,
        "profile": "commercial",
    },
    {
        "code": "EV_Charging_Bay",
        "name": "EV Fleet & Charging Bay",
        "floor": 1,
        "area_sqm": 480.0,
        "rated_kw": 44.0,
        "position": {"x": 1.6, "z": -1.2, "w": 2.8, "d": 2.2},
        "equipment": [
            {"name": "EV_Fast_Chargers", "category": "EV_Charging", "rated_kw": 36.0, "shiftable": True},
            {"name": "Bay_Ventilation", "category": "Ventilation", "rated_kw": 8.0, "shiftable": False},
        ],
        "weight": 0.10,
        "profile": "ev",
    },
    {
        "code": "Lecture_Hall_East",
        "name": "Lecture Hall East",
        "floor": 2,
        "area_sqm": 700.0,
        "rated_kw": 38.0,
        "position": {"x": -1.6, "z": 1.2, "w": 2.8, "d": 2.2},
        "equipment": [
            {"name": "AHU_2A_Cooling", "category": "HVAC", "rated_kw": 26.0, "shiftable": False},
            {"name": "Hall_AV_Lighting", "category": "Lighting", "rated_kw": 12.0, "shiftable": False},
        ],
        "weight": 0.13,
        "profile": "daytime",
    },
    {
        "code": "Innovation_Studios",
        "name": "Innovation Studios",
        "floor": 2,
        "area_sqm": 650.0,
        "rated_kw": 34.0,
        "position": {"x": 1.6, "z": 1.2, "w": 2.8, "d": 2.2},
        "equipment": [
            {"name": "VRF_HVAC_2B", "category": "HVAC", "rated_kw": 20.0, "shiftable": False},
            {"name": "Studio_Workstations", "category": "Plug_Load", "rated_kw": 14.0, "shiftable": True},
        ],
        "weight": 0.12,
        "profile": "daytime",
    },
    {
        "code": "Engineering_Labs",
        "name": "Engineering & Robotics Labs",
        "floor": 3,
        "area_sqm": 720.0,
        "rated_kw": 52.0,
        "position": {"x": -1.6, "z": -1.2, "w": 2.8, "d": 2.2},
        "equipment": [
            {"name": "Lab_Test_Benches", "category": "Process", "rated_kw": 32.0, "shiftable": True},
            {"name": "Precision_Cooling_3A", "category": "HVAC", "rated_kw": 20.0, "shiftable": False},
        ],
        "weight": 0.16,
        "profile": "lab",
    },
    {
        "code": "Data_Center_Core",
        "name": "Data Center & NOC",
        "floor": 3,
        "area_sqm": 380.0,
        "rated_kw": 48.0,
        "position": {"x": 1.6, "z": -1.2, "w": 2.8, "d": 2.2},
        "equipment": [
            {"name": "Compute_Server_Racks", "category": "IT_Compute", "rated_kw": 34.0, "shiftable": False},
            {"name": "CRAC_Precision_Unit", "category": "Cooling", "rated_kw": 14.0, "shiftable": False},
        ],
        "weight": 0.17,
        "profile": "baseload",
    },
    {
        "code": "Executive_Offices",
        "name": "Executive & Analytics Suite",
        "floor": 4,
        "area_sqm": 560.0,
        "rated_kw": 28.0,
        "position": {"x": -1.6, "z": 1.2, "w": 2.8, "d": 2.2},
        "equipment": [
            {"name": "AHU_4A_Perimeter", "category": "HVAC", "rated_kw": 18.0, "shiftable": False},
            {"name": "Smart_Daylight_LED", "category": "Lighting", "rated_kw": 10.0, "shiftable": False},
        ],
        "weight": 0.09,
        "profile": "commercial",
    },
    {
        "code": "Central_Chiller_Plant",
        "name": "Central Chiller & Mechanical Plant",
        "floor": 4,
        "area_sqm": 520.0,
        "rated_kw": 65.0,
        "position": {"x": 1.6, "z": 1.2, "w": 2.8, "d": 2.2},
        "equipment": [
            {"name": "Centrifugal_Chiller_1", "category": "Chiller_Plant", "rated_kw": 48.0, "shiftable": False},
            {"name": "Condenser_Water_Pumps", "category": "Pumps", "rated_kw": 17.0, "shiftable": True},
        ],
        "weight": 0.15,
        "profile": "thermal",
    },
]


def _normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    alias_map = {
        "time": "timestamp",
        "datetime": "timestamp",
        "date_time": "timestamp",
        "ts": "timestamp",
        "consumption": "energy_consumption",
        "energy_kwh": "energy_consumption",
        "kwh": "energy_consumption",
        "zone": "building_zone",
        "zone_name": "building_zone",
        "temp": "outdoor_temp_c",
        "temperature": "outdoor_temp_c",
        "outdoor_temp": "outdoor_temp_c",
        "occupancy": "occupancy_pct",
    }
    renamed = {}
    for col in df.columns:
        clean_col = str(col).strip().lower().replace(" ", "_")
        renamed[col] = alias_map.get(clean_col, clean_col)
    return df.rename(columns=renamed)


def validate_csv_bytes(raw_bytes: bytes, source_name: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Decode and validate an uploaded CSV byte buffer."""
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except UnicodeDecodeError as exc:
        raise DataValidationError(
            f"Could not decode '{source_name}' as UTF-8 CSV."
        ) from exc
    except Exception as exc:
        raise DataValidationError(f"Failed to parse CSV '{source_name}': {exc}") from exc

    return validate_dataframe(df, source_name=source_name)


def validate_dataframe(df: pd.DataFrame, source_name: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate required columns, timestamps, and energy readings."""
    if df.empty:
        raise DataValidationError(f"Dataset '{source_name}' contains zero rows.")

    df = _normalize_column_names(df)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise DataValidationError(
            f"Missing required column(s): {', '.join(sorted(missing))}. "
            "Required: 'timestamp', 'energy_consumption'. Optional: 'building_zone', 'equipment', 'outdoor_temp_c', 'occupancy_pct'."
        )

    parsed_ts = pd.to_datetime(df["timestamp"], errors="coerce")
    if int(parsed_ts.notna().sum()) == 0:
        raise DataValidationError("Column 'timestamp' contains no parseable timestamps.")

    parsed_energy = pd.to_numeric(df["energy_consumption"], errors="coerce")
    if int((parsed_energy > 0).sum()) < 10:
        raise DataValidationError(
            "Dataset must contain at least 10 valid positive 'energy_consumption' readings."
        )

    info = {
        "source_name": source_name,
        "raw_rows": int(len(df)),
        "columns": list(df.columns),
        "has_zone": "building_zone" in df.columns and bool(df["building_zone"].notna().any()),
        "has_equipment": "equipment" in df.columns and bool(df["equipment"].notna().any()),
        "unparseable_timestamps": int(parsed_ts.isna().sum()),
        "non_numeric_energy": int(parsed_energy.isna().sum()),
    }
    return df, info


def preprocess_energy_dataframe(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Clean telemetry rows, compute kW power, engineer lags, and aggregate building series."""
    df = _normalize_column_names(raw_df.copy())
    raw_rows = int(len(df))

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    invalid_ts_count = int(df["timestamp"].isna().sum())
    df = df.dropna(subset=["timestamp"])

    df["energy_consumption"] = pd.to_numeric(df["energy_consumption"], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    missing_energy_count = int(df["energy_consumption"].isna().sum())
    df = df.dropna(subset=["energy_consumption"])

    negative_zero_count = int((df["energy_consumption"] <= 0).sum())
    df = df[df["energy_consumption"] > 0].copy()

    for opt_num in ("outdoor_temp_c", "occupancy_pct"):
        if opt_num in df.columns:
            df[opt_num] = pd.to_numeric(df[opt_num], errors="coerce")
        else:
            df[opt_num] = np.nan

    has_zone = "building_zone" in df.columns and bool(df["building_zone"].notna().any())
    has_equipment = "equipment" in df.columns and bool(df["equipment"].notna().any())

    if "building_zone" not in df.columns:
        df["building_zone"] = None
    else:
        df["building_zone"] = df["building_zone"].astype("string").str.strip()
        df.loc[df["building_zone"].isin(["", "nan", "None", "<NA>"]), "building_zone"] = None

    if "equipment" not in df.columns:
        df["equipment"] = None
    else:
        df["equipment"] = df["equipment"].astype("string").str.strip()
        df.loc[df["equipment"].isin(["", "nan", "None", "<NA>"]), "equipment"] = None

    dup_subset = ["timestamp"]
    if has_zone:
        dup_subset.append("building_zone")
    if has_equipment:
        dup_subset.append("equipment")

    duplicates_removed = int(df.duplicated(subset=dup_subset).sum())
    df = df.drop_duplicates(subset=dup_subset, keep="first")
    df = df.sort_values("timestamp").reset_index(drop=True)
    if df.empty:
        raise DataValidationError("No valid telemetry rows remained after data cleaning.")

    agg_dict: Dict[str, Any] = {"energy_consumption": "sum"}
    if df["outdoor_temp_c"].notna().any():
        agg_dict["outdoor_temp_c"] = "mean"
    if df["occupancy_pct"].notna().any():
        agg_dict["occupancy_pct"] = "mean"

    building_series = (
        df.groupby("timestamp", as_index=False)
        .agg(agg_dict)
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    if "outdoor_temp_c" not in building_series.columns:
        building_series["outdoor_temp_c"] = np.nan
    if "occupancy_pct" not in building_series.columns:
        building_series["occupancy_pct"] = np.nan

    if len(building_series) >= 2:
        deltas_h = building_series["timestamp"].diff().dropna().dt.total_seconds() / 3600.0
        pos_deltas = deltas_h[deltas_h > 0]
        interval_hours = float(pos_deltas.median()) if not pos_deltas.empty else 1.0
    else:
        interval_hours = 1.0
    interval_hours = max(0.05, round(interval_hours, 4))

    # Gentle linear interpolation for minor regular interval gaps
    interpolated_gaps = 0
    if len(building_series) >= 10 and interval_hours in (0.25, 0.5, 1.0):
        freq_str = f"{int(round(interval_hours * 60))}min"
        full_index = pd.date_range(
            start=building_series["timestamp"].min(),
            end=building_series["timestamp"].max(),
            freq=freq_str,
        )
        if len(building_series) < len(full_index) <= len(building_series) * 1.15:
            interpolated_gaps = int(len(full_index) - len(building_series))
            building_series = (
                building_series.set_index("timestamp")
                .reindex(full_index)
                .rename_axis("timestamp")
                .reset_index()
            )
            for col in ("energy_consumption", "outdoor_temp_c", "occupancy_pct"):
                if building_series[col].notna().any():
                    building_series[col] = building_series[col].interpolate("linear").bfill().ffill()

    df["power_kw"] = (df["energy_consumption"] / interval_hours).round(4)
    building_series["power_kw"] = (building_series["energy_consumption"] / interval_hours).round(4)

    for frame in (df, building_series):
        frame["hour"] = frame["timestamp"].dt.hour
        frame["day"] = frame["timestamp"].dt.day
        frame["day_of_week"] = frame["timestamp"].dt.day_of_week
        frame["month"] = frame["timestamp"].dt.month
        frame["is_weekend"] = (frame["day_of_week"] >= 5).astype(int)

    steps_per_day = max(1, int(round(24.0 / interval_hours)))
    building_series["lag_1"] = building_series["energy_consumption"].shift(1)
    building_series["lag_2"] = building_series["energy_consumption"].shift(2)
    building_series["lag_24"] = building_series["energy_consumption"].shift(steps_per_day)
    building_series["rolling_mean_24"] = (
        building_series["energy_consumption"]
        .shift(1)
        .rolling(window=steps_per_day, min_periods=1)
        .mean()
    )

    scaler = MinMaxScaler()
    building_series["scaled_consumption"] = scaler.fit_transform(
        building_series[["energy_consumption"]]
    ).round(6)

    stats: Dict[str, Any] = {
        "raw_rows": raw_rows,
        "cleaned_rows": int(len(df)),
        "unique_timestamps": int(len(building_series)),
        "invalid_timestamps_removed": invalid_ts_count,
        "missing_values_removed": missing_energy_count,
        "negative_or_zero_removed": negative_zero_count,
        "duplicates_removed": duplicates_removed,
        "interpolated_gaps": interpolated_gaps,
        "has_zone": has_zone,
        "has_equipment": has_equipment,
        "interval_hours": interval_hours,
        "start_ts": building_series["timestamp"].min().strftime("%Y-%m-%d %H:%M:%S"),
        "end_ts": building_series["timestamp"].max().strftime("%Y-%m-%d %H:%M:%S"),
        "total_kwh": round(float(building_series["energy_consumption"].sum()), 2),
        "mean_kwh": round(float(building_series["energy_consumption"].mean()), 2),
        "peak_kw": round(float(building_series["power_kw"].max()), 2),
    }
    return df, building_series, stats


def generate_simulated_dataset(
    days: int = 60,
    interval_minutes: int = 60,
    base_load_kw: float = 145.0,
    include_zones: bool = True,
    anomaly_rate: float = 0.03,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Generate realistic multi-floor commercial building telemetry with weather, occupancy, and anomalies."""
    if days < 7 or days > 180:
        raise DataValidationError("days must be between 7 and 180.")
    if interval_minutes not in (15, 30, 60):
        raise DataValidationError("interval_minutes must be 15, 30, or 60.")

    rng = np.random.default_rng(seed)
    interval_hours = interval_minutes / 60.0
    total_steps = int((days * 24 * 60) / interval_minutes)

    end_dt = datetime.now().replace(minute=0, second=0, microsecond=0)
    start_dt = end_dt - timedelta(minutes=interval_minutes * (total_steps - 1))
    timestamps = [start_dt + timedelta(minutes=i * interval_minutes) for i in range(total_steps)]

    n_anomalies = max(2, int(total_steps * anomaly_rate))
    anomaly_indices = set(rng.choice(total_steps, size=n_anomalies, replace=False).tolist())

    records: List[Dict[str, Any]] = []
    for idx, ts in enumerate(timestamps):
        hour = ts.hour + ts.minute / 60.0
        is_weekend = ts.weekday() >= 5

        # Outdoor temperature (°C): diurnal + multi-day weather wave
        weather_wave = 3.5 * np.sin(2.0 * np.pi * idx / (11 * 24 / interval_hours))
        outdoor_temp_c = 22.0 + 6.5 * np.sin(2.0 * np.pi * (hour - 9.0) / 24.0) + weather_wave + rng.normal(0, 0.5)

        if is_weekend:
            occupancy_pct = float(np.clip(14.0 + 16.0 * np.exp(-((hour - 13.5) ** 2) / 16.0) + rng.normal(0, 2.0), 4.0, 45.0))
        else:
            morning = 48.0 * np.exp(-((hour - 11.0) ** 2) / 13.0)
            afternoon = 55.0 * np.exp(-((hour - 15.0) ** 2) / 11.0)
            occupancy_pct = float(np.clip(10.0 + morning + afternoon + rng.normal(0, 3.0), 6.0, 98.0))

        cooling_degree = max(0.0, outdoor_temp_c - 20.0) / 12.0
        occ_factor = occupancy_pct / 100.0
        spike_mult = float(rng.uniform(2.6, 3.8)) if idx in anomaly_indices else 1.0

        if include_zones:
            target_z = idx % len(BUILDING_TOPOLOGY)
            for z_idx, z in enumerate(BUILDING_TOPOLOGY):
                for eq_idx, eq in enumerate(z["equipment"]):
                    share = eq["rated_kw"] / max(1.0, z["rated_kw"])
                    zone_base = base_load_kw * z["weight"] * share

                    profile = z["profile"]
                    if profile == "baseload":
                        mult = 0.88 + 0.14 * occ_factor + 0.08 * cooling_degree
                    elif profile == "ev":
                        ev_peak = np.exp(-((hour - 10.0) ** 2) / 10.0) + 0.9 * np.exp(-((hour - 18.0) ** 2) / 10.0)
                        mult = 0.25 + (0.95 if not is_weekend else 0.45) * ev_peak
                    elif profile == "thermal":
                        mult = 0.42 + 0.52 * occ_factor + 0.55 * cooling_degree
                    elif profile == "lab":
                        mult = 0.48 + 0.72 * occ_factor
                    else:
                        mult = 0.34 + 0.78 * occ_factor + 0.22 * cooling_degree

                    power_kw = zone_base * mult
                    if idx in anomaly_indices and z_idx in (target_z, (target_z + 1) % len(BUILDING_TOPOLOGY)):
                        power_kw *= spike_mult

                    noise = float(rng.normal(1.0, 0.04))
                    energy_kwh = max(0.15, power_kw * interval_hours * noise)
                    records.append(
                        {
                            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                            "energy_consumption": round(energy_kwh, 3),
                            "building_zone": z["code"],
                            "equipment": eq["name"],
                            "outdoor_temp_c": round(float(outdoor_temp_c), 2),
                            "occupancy_pct": round(float(occupancy_pct), 1),
                        }
                    )
        else:
            mult = 0.42 + 0.65 * occ_factor + 0.25 * cooling_degree
            energy_kwh = max(0.5, base_load_kw * mult * spike_mult * interval_hours * float(rng.normal(1.0, 0.04)))
            records.append(
                {
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "energy_consumption": round(energy_kwh, 3),
                    "outdoor_temp_c": round(float(outdoor_temp_c), 2),
                    "occupancy_pct": round(float(occupancy_pct), 1),
                }
            )

    df = pd.DataFrame(records)
    info = {
        "source_name": f"simulated_{days}d_{interval_minutes}m",
        "raw_rows": int(len(df)),
        "columns": list(df.columns),
        "has_zone": include_zones,
        "has_equipment": include_zones,
        "unparseable_timestamps": 0,
        "non_numeric_energy": 0,
    }
    return df, info


def ensure_sample_csv_exists() -> None:
    """Create the bundled 60-day multi-floor sample dataset CSV if missing."""
    settings.ensure_directories()
    if not settings.sample_csv_path.exists():
        df, _ = generate_simulated_dataset(
            days=60,
            interval_minutes=60,
            base_load_kw=145.0,
            include_zones=True,
            anomaly_rate=0.03,
            seed=42,
        )
        df.to_csv(settings.sample_csv_path, index=False)


def persist_ingested_dataset(
    db: Session,
    name: str,
    source_type: str,
    raw_df: pd.DataFrame,
) -> Dataset:
    """Clean, feature-engineer, and persist a dataset along with zone/equipment topology."""
    cleaned_df, series_df, stats = preprocess_energy_dataframe(raw_df)

    dataset = Dataset(
        name=name,
        source_type=source_type,
        raw_rows=stats["raw_rows"],
        cleaned_rows=stats["cleaned_rows"],
        unique_timestamps=stats["unique_timestamps"],
        start_ts=series_df["timestamp"].min().to_pydatetime(),
        end_ts=series_df["timestamp"].max().to_pydatetime(),
        has_zone=bool(stats["has_zone"]),
        has_equipment=bool(stats["has_equipment"]),
        interval_hours=float(stats["interval_hours"]),
        summary_json=stats,
    )
    db.add(dataset)
    db.flush()

    # Build spatial zones & equipment topology
    topo_map = {z["code"]: z for z in BUILDING_TOPOLOGY}
    if stats["has_zone"]:
        zone_codes = [str(z) for z in cleaned_df["building_zone"].dropna().unique().tolist()]
    else:
        zone_codes = ["Whole_Building_Core"]

    for idx, code in enumerate(zone_codes):
        meta = topo_map.get(code)
        if meta:
            floor_num = int(meta["floor"])
            zone_name = str(meta["name"])
            area_sqm = float(meta["area_sqm"])
            rated_kw = float(meta["rated_kw"])
            pos = meta["position"]
            eq_defs = meta["equipment"]
        else:
            floor_num = (idx // 2) + 1
            zone_name = code.replace("_", " ")
            zone_subset = cleaned_df[cleaned_df["building_zone"] == code] if stats["has_zone"] else cleaned_df
            peak_z_kw = float(zone_subset["power_kw"].max()) if not zone_subset.empty else 30.0
            area_sqm = 500.0
            rated_kw = round(max(10.0, peak_z_kw * 1.15), 2)
            col_i = idx % 2
            row_i = (idx // 2) % 2
            pos = {"x": -1.6 + col_i * 3.2, "z": -1.2 + row_i * 2.4, "w": 2.8, "d": 2.2}
            if stats["has_equipment"] and stats["has_zone"]:
                eq_names = cleaned_df[cleaned_df["building_zone"] == code]["equipment"].dropna().unique().tolist()
            elif stats["has_equipment"]:
                eq_names = cleaned_df["equipment"].dropna().unique().tolist()
            else:
                eq_names = [f"{code}_Main_Meter"]
            eq_defs = [
                {
                    "name": str(eq_n),
                    "category": "HVAC" if "hvac" in str(eq_n).lower() or "chiller" in str(eq_n).lower() else "General",
                    "rated_kw": round(rated_kw / max(1, len(eq_names)), 2),
                    "shiftable": "ev" in str(eq_n).lower() or "pump" in str(eq_n).lower(),
                }
                for eq_n in eq_names
            ]

        zone_obj = Zone(
            dataset_id=dataset.id,
            code=code,
            name=zone_name,
            floor_number=floor_num,
            area_sqm=area_sqm,
            rated_kw=rated_kw,
            position_json=pos,
        )
        db.add(zone_obj)
        db.flush()

        for eq in eq_defs:
            db.add(
                Equipment(
                    zone_id=zone_obj.id,
                    name=str(eq["name"]),
                    category=str(eq["category"]),
                    rated_kw=float(eq["rated_kw"]),
                    is_shiftable=bool(eq.get("shiftable", False)),
                )
            )

    # Default CarbonConfig
    db.add(
        CarbonConfig(
            dataset_id=dataset.id,
            grid_factor_kg_per_kwh=settings.default_carbon_factor_kg_per_kwh,
            renewable_offset_pct=15.0,
            accounting_method="Location-Based",
            region_name="US-WECC Grid Mix",
            hourly_factors_json={
                str(h): round(
                    settings.default_carbon_factor_kg_per_kwh
                    * (0.86 if 10 <= h <= 16 else (1.14 if 17 <= h <= 21 else 0.96)),
                    4,
                )
                for h in range(24)
            },
        )
    )

    # Bulk insert telemetry_readings & building_series
    reading_dicts = [
        {
            "dataset_id": dataset.id,
            "timestamp": row.timestamp.to_pydatetime(),
            "building_zone": None if pd.isna(row.building_zone) else str(row.building_zone),
            "equipment": None if pd.isna(row.equipment) else str(row.equipment),
            "energy_kwh": float(row.energy_consumption),
            "power_kw": float(row.power_kw),
            "outdoor_temp_c": None if pd.isna(row.outdoor_temp_c) else float(row.outdoor_temp_c),
            "occupancy_pct": None if pd.isna(row.occupancy_pct) else float(row.occupancy_pct),
            "hour": int(row.hour),
            "day": int(row.day),
            "day_of_week": int(row.day_of_week),
            "month": int(row.month),
            "is_weekend": bool(row.is_weekend),
        }
        for row in cleaned_df.itertuples(index=False)
    ]
    db.bulk_insert_mappings(TelemetryReading, reading_dicts)

    series_dicts = [
        {
            "dataset_id": dataset.id,
            "timestamp": row.timestamp.to_pydatetime(),
            "energy_kwh": float(row.energy_consumption),
            "power_kw": float(row.power_kw),
            "outdoor_temp_c": None if pd.isna(row.outdoor_temp_c) else float(row.outdoor_temp_c),
            "occupancy_pct": None if pd.isna(row.occupancy_pct) else float(row.occupancy_pct),
            "hour": int(row.hour),
            "day": int(row.day),
            "day_of_week": int(row.day_of_week),
            "month": int(row.month),
            "is_weekend": bool(row.is_weekend),
            "lag_1": None if pd.isna(row.lag_1) else float(row.lag_1),
            "lag_2": None if pd.isna(row.lag_2) else float(row.lag_2),
            "lag_24": None if pd.isna(row.lag_24) else float(row.lag_24),
            "rolling_mean_24": None if pd.isna(row.rolling_mean_24) else float(row.rolling_mean_24),
            "scaled_consumption": None if pd.isna(row.scaled_consumption) else float(row.scaled_consumption),
        }
        for row in series_df.itertuples(index=False)
    ]
    db.bulk_insert_mappings(BuildingSeries, series_dicts)
    db.commit()
    db.refresh(dataset)
    return dataset
