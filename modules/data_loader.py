"""Data collection module: CSV upload validation, sample dataset loading, and simulation."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import IO, Any, Dict, Tuple, Union

import numpy as np
import pandas as pd

from utils.helpers import SAMPLE_CSV_PATH


REQUIRED_COLUMNS = {"timestamp", "energy_consumption"}
OPTIONAL_COLUMNS = {"building_zone", "equipment"}


class DataValidationError(ValueError):
    """Raised when uploaded CSV data fails structural or semantic validation."""


def _normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and lowercase column names, mapping common aliases."""
    renamed = {}
    alias_map = {
        "time": "timestamp",
        "datetime": "timestamp",
        "date_time": "timestamp",
        "consumption": "energy_consumption",
        "energy_kwh": "energy_consumption",
        "kwh": "energy_consumption",
        "zone": "building_zone",
    }
    for col in df.columns:
        clean_col = str(col).strip().lower().replace(" ", "_")
        renamed[col] = alias_map.get(clean_col, clean_col)
    return df.rename(columns=renamed)


def validate_and_load_csv(
    source: Union[str, IO[bytes], Any],
    source_name: str = "uploaded_dataset.csv",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Read and validate an electricity dataset CSV file.

    Raises DataValidationError with user-friendly explanations if invalid.
    """
    try:
        df = pd.read_csv(source)
    except UnicodeDecodeError as exc:
        raise DataValidationError(
            f"Could not decode '{source_name}' as UTF-8 CSV. Please save it as standard CSV (UTF-8)."
        ) from exc
    except Exception as exc:
        raise DataValidationError(f"Failed to read CSV file '{source_name}': {exc}") from exc

    if df.empty:
        raise DataValidationError(f"The file '{source_name}' contains no rows.")

    df = _normalize_column_names(df)
    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        raise DataValidationError(
            "Missing required column(s): "
            f"{', '.join(sorted(missing_cols))}. "
            "Your CSV must include 'timestamp' and 'energy_consumption' columns "
            "(optional: 'building_zone', 'equipment')."
        )

    parsed_ts = pd.to_datetime(df["timestamp"], errors="coerce")
    valid_ts_count = int(parsed_ts.notna().sum())
    if valid_ts_count == 0:
        raise DataValidationError(
            "No valid timestamps could be parsed in column 'timestamp'. "
            "Use standard formats such as '2026-09-01 14:00:00'."
        )

    parsed_energy = pd.to_numeric(df["energy_consumption"], errors="coerce")
    valid_energy_count = int(parsed_energy.notna().sum())
    if valid_energy_count == 0:
        raise DataValidationError(
            "Column 'energy_consumption' does not contain any valid numeric values."
        )

    positive_energy_count = int((parsed_energy > 0).sum())
    if positive_energy_count < 10:
        raise DataValidationError(
            "Dataset must contain at least 10 valid positive electricity consumption readings "
            "to build the Digital Twin and ML models."
        )

    info = {
        "source_name": source_name,
        "raw_rows": int(len(df)),
        "columns": list(df.columns),
        "has_zone": "building_zone" in df.columns and df["building_zone"].notna().any(),
        "has_equipment": "equipment" in df.columns and df["equipment"].notna().any(),
        "unparseable_timestamps": int(parsed_ts.isna().sum()),
        "non_numeric_energy": int(parsed_energy.isna().sum()),
    }
    return df, info


def load_sample_dataset() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load the bundled sample building electricity dataset."""
    if not SAMPLE_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Sample dataset not found at {SAMPLE_CSV_PATH}. Please regenerate or upload a CSV."
        )
    return validate_and_load_csv(str(SAMPLE_CSV_PATH), source_name="sample_energy_data.csv")


def generate_simulated_data(
    days: int = 30,
    interval_minutes: int = 60,
    base_load_kw: float = 38.0,
    include_zones: bool = True,
    anomaly_rate: float = 0.03,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Generate realistic simulated building electricity consumption readings.

    Produces hourly or sub-hourly data with weekday/weekend occupancy patterns,
    afternoon HVAC cooling peaks, equipment profiles, and occasional injected anomalies.
    """
    if days < 7 or days > 180:
        raise DataValidationError("Simulated days must be between 7 and 180.")
    if interval_minutes not in (15, 30, 60):
        raise DataValidationError("Interval must be 15, 30, or 60 minutes.")

    rng = np.random.default_rng(seed)
    interval_hours = interval_minutes / 60.0
    total_steps = int((days * 24 * 60) / interval_minutes)

    end_dt = datetime.now().replace(minute=0, second=0, microsecond=0)
    start_dt = end_dt - timedelta(minutes=interval_minutes * (total_steps - 1))
    timestamps = [start_dt + timedelta(minutes=i * interval_minutes) for i in range(total_steps)]

    zone_configs = [
        ("Academic_Block_A", "HVAC_Chiller", 0.42),
        ("Engineering_Labs", "Lab_Workstations", 0.28),
        ("Library_Admin", "LED_Lighting", 0.16),
        ("Data_Center", "Server_Racks", 0.14),
    ]

    records = []
    # Pre-select anomalous timestamps for realistic building-wide or zone spikes
    n_anomalies = max(1, int(total_steps * anomaly_rate))
    anomaly_indices = set(rng.choice(total_steps, size=n_anomalies, replace=False).tolist())

    for idx, ts in enumerate(timestamps):
        hour = ts.hour + ts.minute / 60.0
        is_weekend = ts.weekday() >= 5

        # Smooth diurnal building occupancy curve
        if is_weekend:
            occupancy_factor = 0.45 + 0.18 * np.exp(-((hour - 13.5) ** 2) / 18.0)
        else:
            morning_ramp = 0.55 * np.exp(-((hour - 11.0) ** 2) / 14.0)
            afternoon_peak = 0.65 * np.exp(-((hour - 15.0) ** 2) / 12.0)
            occupancy_factor = 0.38 + morning_ramp + afternoon_peak

        # Slight day-to-day weather/temperature drift
        seasonal_drift = 1.0 + 0.08 * np.sin(2 * np.pi * idx / (7 * 24 / interval_hours))
        building_power_kw = base_load_kw * occupancy_factor * seasonal_drift

        spike_multiplier = 1.0
        if idx in anomaly_indices:
            spike_multiplier = float(rng.uniform(1.65, 2.35))

        if include_zones:
            for z_idx, (zone, equipment, weight) in enumerate(zone_configs):
                # Server racks stay flatter across 24h; HVAC varies more
                if zone == "Data_Center":
                    zone_power = base_load_kw * weight * (0.9 + 0.1 * occupancy_factor)
                else:
                    zone_power = building_power_kw * weight * 1.15
                if idx in anomaly_indices and z_idx == (idx % len(zone_configs)):
                    zone_power *= spike_multiplier
                noise = rng.normal(1.0, 0.045)
                energy_kwh = max(0.25, zone_power * interval_hours * noise)
                records.append(
                    {
                        "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                        "energy_consumption": round(float(energy_kwh), 3),
                        "building_zone": zone,
                        "equipment": equipment,
                    }
                )
        else:
            noise = rng.normal(1.0, 0.045)
            energy_kwh = max(0.5, building_power_kw * spike_multiplier * interval_hours * noise)
            records.append(
                {
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "energy_consumption": round(float(energy_kwh), 3),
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
