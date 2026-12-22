"""Smart Energy Alert System: threshold monitoring, sudden surge detection, anomaly integration,
reliable location attribution, episode deduplication, and Open/Investigating/Resolved triage."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from fastapi import HTTPException
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend.core.cache import compute_cache
from backend.core.logging import logger
from backend.db.models import AlertThresholdConfig, Anomaly, Dataset, SmartEnergyAlert
from backend.db.repositories import (
    get_dataset_or_none,
    load_building_series_df,
    load_readings_df,
    load_zones_and_equipment,
)
from backend.schemas.alerts import AlertThresholdConfigUpdate

_SEVERITY_RANK = {"Critical": 4, "High": 3, "Medium": 2, "Low": 1}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _suggested_kwh_threshold(series_df: pd.DataFrame) -> Optional[float]:
    if series_df.empty:
        return None
    p95 = float(series_df["energy_consumption"].quantile(0.95))
    return round(max(1.0, p95 * 1.1), 2)


def get_or_create_alert_config(db: Session, dataset_id: int) -> AlertThresholdConfig:
    cfg = db.scalars(
        select(AlertThresholdConfig).where(AlertThresholdConfig.dataset_id == dataset_id)
    ).first()
    if cfg is not None:
        return cfg
    cfg = AlertThresholdConfig(
        dataset_id=dataset_id,
        max_kwh_threshold=None,
        max_kw_threshold=None,
        sudden_increase_pct=45.0,
        cooldown_hours=3,
        enabled=True,
    )
    db.add(cfg)
    db.commit()
    db.refresh(cfg)
    return cfg


def serialize_alert_config(
    cfg: AlertThresholdConfig, series_df: Optional[pd.DataFrame] = None
) -> Dict[str, Any]:
    suggested = _suggested_kwh_threshold(series_df) if series_df is not None else None
    return {
        "dataset_id": cfg.dataset_id,
        "max_kwh_threshold": cfg.max_kwh_threshold,
        "max_kw_threshold": cfg.max_kw_threshold,
        "sudden_increase_pct": cfg.sudden_increase_pct,
        "cooldown_hours": cfg.cooldown_hours,
        "enabled": cfg.enabled,
        "suggested_kwh_threshold": suggested,
        "updated_at": cfg.updated_at,
    }


def update_alert_config(
    db: Session, dataset_id: int, payload: AlertThresholdConfigUpdate
) -> Dict[str, Any]:
    ds = get_dataset_or_none(db, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")

    cfg = get_or_create_alert_config(db, dataset_id)
    cfg.max_kwh_threshold = payload.max_kwh_threshold
    cfg.max_kw_threshold = payload.max_kw_threshold
    cfg.sudden_increase_pct = float(payload.sudden_increase_pct)
    cfg.cooldown_hours = int(payload.cooldown_hours)
    cfg.enabled = bool(payload.enabled)
    cfg.updated_at = _utcnow()
    db.commit()
    db.refresh(cfg)

    eval_res = evaluate_and_sync_alerts(db, dataset_id)
    series_df = load_building_series_df(db, dataset_id)
    compute_cache.invalidate_dataset(dataset_id)
    return {
        "config": serialize_alert_config(cfg, series_df),
        "evaluation": eval_res,
    }


def _attribute_location(
    ts: pd.Timestamp,
    dataset: Dataset,
    readings_by_ts: Dict[pd.Timestamp, pd.DataFrame],
    zone_lookup: Dict[str, Dict[str, Any]],
    zone_medians: Dict[str, float],
    eq_medians: Dict[str, float],
) -> Tuple[Optional[str], Optional[str], Optional[str], bool]:
    """Identify affected floor, zone, or equipment ONLY when reliable breakdown data exists."""
    if not (dataset.has_zone or dataset.has_equipment):
        return None, None, None, False
    slice_df = readings_by_ts.get(ts)
    if slice_df is None or slice_df.empty:
        return None, None, None, False

    affected_floor: Optional[str] = None
    affected_zone: Optional[str] = None
    affected_equipment: Optional[str] = None

    if dataset.has_zone and slice_df["building_zone"].notna().any():
        z_totals = slice_df.dropna(subset=["building_zone"]).groupby("building_zone")["energy_consumption"].sum()
        if len(z_totals) == 1:
            z_code = str(z_totals.index[0])
            z_meta = zone_lookup.get(z_code)
            affected_zone = z_meta["name"] if z_meta else z_code
            if z_meta and z_meta.get("floor_number") is not None:
                affected_floor = f"Floor {z_meta['floor_number']}"
        elif len(z_totals) > 1:
            ratios: List[Tuple[str, float, float]] = []
            total_at_ts = float(z_totals.sum()) or 1.0
            for z_code, val in z_totals.items():
                med = max(zone_medians.get(str(z_code), 1.0), 0.5)
                ratios.append((str(z_code), float(val) / med, float(val) / total_at_ts))
            ratios.sort(key=lambda x: x[1], reverse=True)
            top_code, top_ratio, top_share = ratios[0]
            second_ratio = ratios[1][1] if len(ratios) > 1 else 1.0
            if top_ratio >= 1.25 and (top_ratio >= second_ratio * 1.12 or top_share >= 0.45):
                z_meta = zone_lookup.get(top_code)
                affected_zone = z_meta["name"] if z_meta else top_code
                if z_meta and z_meta.get("floor_number") is not None:
                    affected_floor = f"Floor {z_meta['floor_number']}"

    if dataset.has_equipment and slice_df["equipment"].notna().any():
        e_totals = slice_df.dropna(subset=["equipment"]).groupby("equipment")["energy_consumption"].sum()
        if len(e_totals) == 1:
            affected_equipment = str(e_totals.index[0])
        elif len(e_totals) > 1:
            eq_ratios: List[Tuple[str, float]] = []
            for eq_name, val in e_totals.items():
                med = max(eq_medians.get(str(eq_name), 1.0), 0.5)
                eq_ratios.append((str(eq_name), float(val) / med))
            eq_ratios.sort(key=lambda x: x[1], reverse=True)
            top_eq, top_eq_ratio = eq_ratios[0]
            second_eq_ratio = eq_ratios[1][1] if len(eq_ratios) > 1 else 1.0
            if top_eq_ratio >= 1.30 and top_eq_ratio >= second_eq_ratio * 1.12:
                affected_equipment = top_eq

    reliable = any(x is not None for x in (affected_floor, affected_zone, affected_equipment))
    return affected_floor, affected_zone, affected_equipment, reliable


def evaluate_and_sync_alerts(db: Session, dataset_id: int) -> Dict[str, Any]:
    """Detect threshold breaches, sudden consumption surges, and ensemble anomalies,
    deduplicate ongoing episodes, and persist SmartEnergyAlert rows."""
    ds = get_dataset_or_none(db, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")

    cfg = get_or_create_alert_config(db, dataset_id)
    series_df = load_building_series_df(db, dataset_id)
    if series_df.empty:
        return {"generated": 0, "updated": 0, "duplicates_prevented": 0, "active_alerts": 0}

    df = series_df.sort_values("timestamp").copy().reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    overall_median = float(df["energy_consumption"].median()) or 1.0

    # Prepare optional telemetry breakdown for reliable attribution
    readings_df = load_readings_df(db, dataset_id) if (ds.has_zone or ds.has_equipment) else pd.DataFrame()
    readings_by_ts: Dict[pd.Timestamp, pd.DataFrame] = {}
    zone_medians: Dict[str, float] = {}
    eq_medians: Dict[str, float] = {}
    if not readings_df.empty:
        readings_df["timestamp"] = pd.to_datetime(readings_df["timestamp"])
        for ts_key, grp in readings_df.groupby("timestamp"):
            readings_by_ts[pd.Timestamp(ts_key)] = grp
        if readings_df["building_zone"].notna().any():
            zt = readings_df.dropna(subset=["building_zone"]).groupby(["timestamp", "building_zone"])["energy_consumption"].sum()
            zone_medians = {str(k): float(v) for k, v in zt.groupby(level=1).median().items()}
        if readings_df["equipment"].notna().any():
            et = readings_df.dropna(subset=["equipment"]).groupby(["timestamp", "equipment"])["energy_consumption"].sum()
            eq_medians = {str(k): float(v) for k, v in et.groupby(level=1).median().items()}

    zones_meta = load_zones_and_equipment(db, dataset_id)
    zone_lookup = {z["code"]: z for z in zones_meta}

    anomalies = list(
        db.scalars(
            select(Anomaly).where(Anomaly.dataset_id == dataset_id).order_by(Anomaly.timestamp)
        ).all()
    )
    anomaly_by_ts: Dict[pd.Timestamp, Anomaly] = {pd.Timestamp(a.timestamp): a for a in anomalies}

    candidates: List[Dict[str, Any]] = []
    if cfg.enabled:
        vals = df["energy_consumption"].astype(float).tolist()
        powers = df["power_kw"].astype(float).tolist()
        timestamps = [pd.Timestamp(t) for t in df["timestamp"].tolist()]

        for idx, ts in enumerate(timestamps):
            actual_kwh = vals[idx]
            power_kw = powers[idx]
            prior_vals = vals[max(0, idx - 3) : idx]
            baseline_kwh = float(np.median(prior_vals)) if prior_vals else overall_median
            increase_pct = (
                ((actual_kwh - baseline_kwh) / baseline_kwh * 100.0)
                if baseline_kwh > 0
                else 0.0
            )

            reasons: List[str] = []
            severity = "Low"
            alert_type_parts: List[str] = []
            threshold_used: Optional[float] = None
            source_anom: Optional[Anomaly] = anomaly_by_ts.get(ts)

            # 1. Configurable kWh or kW threshold checks
            if cfg.max_kwh_threshold is not None and actual_kwh > cfg.max_kwh_threshold:
                threshold_used = float(cfg.max_kwh_threshold)
                over_pct = ((actual_kwh - threshold_used) / max(threshold_used, 0.1)) * 100.0
                reasons.append(
                    f"Usage ({actual_kwh:.2f} kWh) exceeded your limit of {threshold_used:.2f} kWh by {over_pct:.1f}%"
                )
                alert_type_parts.append("Threshold Exceeded")
                severity = "Critical" if over_pct >= 30.0 else "High"

            if cfg.max_kw_threshold is not None and power_kw > cfg.max_kw_threshold:
                kwt = float(cfg.max_kw_threshold)
                over_kw_pct = ((power_kw - kwt) / max(kwt, 0.1)) * 100.0
                reasons.append(
                    f"Power demand ({power_kw:.2f} kW) exceeded your {kwt:.2f} kW threshold by {over_kw_pct:.1f}%"
                )
                if "Threshold Exceeded" not in alert_type_parts:
                    alert_type_parts.append("Threshold Exceeded")
                if _SEVERITY_RANK["High"] > _SEVERITY_RANK[severity]:
                    severity = "Critical" if over_kw_pct >= 30.0 else "High"

            # 2. Sudden consumption increase check (must also be meaningfully above typical load)
            if (
                prior_vals
                and increase_pct >= float(cfg.sudden_increase_pct)
                and actual_kwh > overall_median * 1.15
            ):
                reasons.append(
                    f"Sudden jump of {increase_pct:+.1f}% compared to recent hours ({baseline_kwh:.1f} kWh)"
                )
                alert_type_parts.append("Sudden Increase")
                surge_sev = (
                    "Critical"
                    if increase_pct >= max(90.0, cfg.sudden_increase_pct * 1.8)
                    else ("High" if increase_pct >= max(65.0, cfg.sudden_increase_pct * 1.3) else "Medium")
                )
                if _SEVERITY_RANK[surge_sev] > _SEVERITY_RANK[severity]:
                    severity = surge_sev

            # 3. Existing ensemble anomaly integration
            if source_anom is not None:
                alert_type_parts.append("Unusual Pattern")
                reasons.append(f"Flagged by anomaly detector ({source_anom.anomaly_type})")
                if _SEVERITY_RANK.get(source_anom.severity, 1) > _SEVERITY_RANK[severity]:
                    severity = source_anom.severity

            if not reasons:
                continue

            floor_lbl, zone_lbl, eq_lbl, loc_reliable = _attribute_location(
                ts, ds, readings_by_ts, zone_lookup, zone_medians, eq_medians
            )
            scope_key = f"{zone_lbl or 'building'}|{eq_lbl or 'all'}"
            primary_type = (
                "Threshold & Surge Alert"
                if len(alert_type_parts) > 1 and "Threshold Exceeded" in alert_type_parts
                else (alert_type_parts[0] if alert_type_parts else "Unusual Consumption")
            )

            loc_sentence = ""
            if loc_reliable:
                loc_bits = [x for x in (floor_lbl, zone_lbl, eq_lbl) if x]
                loc_sentence = f" Most affected area: {', '.join(loc_bits)}."

            explanation = (
                f"At {ts.strftime('%Y-%m-%d %H:%M')}, electricity usage reached {actual_kwh:.2f} kWh "
                f"({power_kw:.2f} kW). " + "; ".join(reasons) + "." + loc_sentence
            )
            if source_anom is not None and source_anom.explanation:
                explanation = explanation + f" Pattern detail: {source_anom.explanation}"

            candidates.append(
                {
                    "timestamp": ts.to_pydatetime(),
                    "consumption_kwh": round(actual_kwh, 3),
                    "power_kw": round(power_kw, 3),
                    "threshold_kwh": threshold_used,
                    "baseline_kwh": round(baseline_kwh, 3),
                    "increase_pct": round(increase_pct, 1) if prior_vals else None,
                    "severity": severity,
                    "alert_type": primary_type,
                    "reason": "; ".join(reasons)[:250],
                    "explanation": explanation,
                    "source_anomaly_id": source_anom.id if source_anom else None,
                    "affected_floor": floor_lbl,
                    "affected_zone": zone_lbl,
                    "affected_equipment": eq_lbl,
                    "scope_key": scope_key,
                    "initial_status": source_anom.status if source_anom else "Open",
                    "operator_note": source_anom.operator_note if source_anom else None,
                }
            )

    # Collapse ongoing consecutive readings within cooldown_hours for the same scope
    cooldown = timedelta(hours=max(1, int(cfg.cooldown_hours)))
    candidates.sort(key=lambda c: c["timestamp"])

    episodes: List[Dict[str, Any]] = []
    duplicates_prevented = 0
    for cand in candidates:
        matched_ep = None
        for ep in reversed(episodes):
            if ep["scope_key"] == cand["scope_key"] and (cand["timestamp"] - ep["last_seen_at"]) <= cooldown:
                matched_ep = ep
                break
        if matched_ep is not None:
            duplicates_prevented += 1
            matched_ep["last_seen_at"] = cand["timestamp"]
            matched_ep["occurrence_count"] += 1
            if cand["consumption_kwh"] > matched_ep["consumption_kwh"]:
                matched_ep["alert_time"] = cand["timestamp"]
                matched_ep["consumption_kwh"] = cand["consumption_kwh"]
                matched_ep["power_kw"] = cand["power_kw"]
                matched_ep["reason"] = cand["reason"]
                matched_ep["explanation"] = cand["explanation"]
            if _SEVERITY_RANK[cand["severity"]] > _SEVERITY_RANK[matched_ep["severity"]]:
                matched_ep["severity"] = cand["severity"]
            if cand["threshold_kwh"] is not None:
                matched_ep["threshold_kwh"] = cand["threshold_kwh"]
            if matched_ep["source_anomaly_id"] is None and cand["source_anomaly_id"] is not None:
                matched_ep["source_anomaly_id"] = cand["source_anomaly_id"]
        else:
            episodes.append(
                {
                    **cand,
                    "alert_time": cand["timestamp"],
                    "first_seen_at": cand["timestamp"],
                    "last_seen_at": cand["timestamp"],
                    "occurrence_count": 1,
                }
            )

    # Sync episodes with persisted SmartEnergyAlert rows using deterministic fingerprints & ongoing window
    existing_rows = list(
        db.scalars(
            select(SmartEnergyAlert).where(SmartEnergyAlert.dataset_id == dataset_id)
        ).all()
    )
    by_fingerprint: Dict[str, SmartEnergyAlert] = {r.alert_fingerprint: r for r in existing_rows}

    created_count = 0
    updated_count = 0

    for ep in episodes:
        if ep["occurrence_count"] > 1:
            ep["explanation"] = (
                f"{ep['explanation']} (Grouped {ep['occurrence_count']} consecutive unusual readings "
                f"between {ep['first_seen_at'].strftime('%Y-%m-%d %H:%M')} and "
                f"{ep['last_seen_at'].strftime('%H:%M')} into one alert to avoid duplicates.)"
            )

        fp = f"{dataset_id}:{ep['scope_key']}:{ep['first_seen_at'].strftime('%Y%m%d%H%M')}"
        existing = by_fingerprint.get(fp)

        # Also check if an active (Open/Investigating) alert for the same scope already covers this window
        if existing is None:
            for r in existing_rows:
                r_scope = f"{r.affected_zone or 'building'}|{r.affected_equipment or 'all'}"
                if (
                    r.status in ("Open", "Investigating")
                    and r_scope == ep["scope_key"]
                    and abs((ep["first_seen_at"] - r.last_seen_at).total_seconds()) <= cooldown.total_seconds()
                ):
                    existing = r
                    duplicates_prevented += 1
                    break

        if existing is not None:
            # Update telemetry figures while preserving Open/Investigating/Resolved triage & notes
            existing.alert_time = ep["alert_time"]
            existing.last_seen_at = ep["last_seen_at"]
            existing.occurrence_count = ep["occurrence_count"]
            existing.consumption_kwh = ep["consumption_kwh"]
            existing.power_kw = ep["power_kw"]
            existing.threshold_kwh = ep["threshold_kwh"]
            existing.baseline_kwh = ep["baseline_kwh"]
            existing.increase_pct = ep["increase_pct"]
            existing.severity = ep["severity"]
            existing.alert_type = ep["alert_type"]
            existing.reason = ep["reason"]
            existing.explanation = ep["explanation"]
            existing.affected_floor = ep["affected_floor"]
            existing.affected_zone = ep["affected_zone"]
            existing.affected_equipment = ep["affected_equipment"]
            if ep["source_anomaly_id"] is not None:
                existing.source_anomaly_id = ep["source_anomaly_id"]
            existing.updated_at = _utcnow()
            updated_count += 1
        else:
            row = SmartEnergyAlert(
                dataset_id=dataset_id,
                source_anomaly_id=ep["source_anomaly_id"],
                alert_fingerprint=fp,
                alert_time=ep["alert_time"],
                first_seen_at=ep["first_seen_at"],
                last_seen_at=ep["last_seen_at"],
                occurrence_count=ep["occurrence_count"],
                consumption_kwh=ep["consumption_kwh"],
                power_kw=ep["power_kw"],
                threshold_kwh=ep["threshold_kwh"],
                baseline_kwh=ep["baseline_kwh"],
                increase_pct=ep["increase_pct"],
                severity=ep["severity"],
                status=ep["initial_status"],
                alert_type=ep["alert_type"],
                reason=ep["reason"],
                explanation=ep["explanation"],
                affected_floor=ep["affected_floor"],
                affected_zone=ep["affected_zone"],
                affected_equipment=ep["affected_equipment"],
                operator_note=ep["operator_note"],
            )
            db.add(row)
            existing_rows.append(row)
            by_fingerprint[fp] = row
            created_count += 1

    db.commit()
    compute_cache.invalidate_dataset(dataset_id)

    active_cnt = sum(1 for r in existing_rows if r.status in ("Open", "Investigating"))
    logger.info(
        "Evaluated smart alerts for dataset %s: created=%s updated=%s dedup=%s",
        dataset_id,
        created_count,
        updated_count,
        duplicates_prevented,
    )
    return {
        "generated": created_count,
        "updated": updated_count,
        "duplicates_prevented": duplicates_prevented,
        "active_alerts": active_cnt,
    }


def _serialize_alert(a: SmartEnergyAlert) -> Dict[str, Any]:
    loc_reliable = any(
        v is not None for v in (a.affected_floor, a.affected_zone, a.affected_equipment)
    )
    return {
        "id": a.id,
        "dataset_id": a.dataset_id,
        "source_anomaly_id": a.source_anomaly_id,
        "alert_time": a.alert_time,
        "first_seen_at": a.first_seen_at,
        "last_seen_at": a.last_seen_at,
        "occurrence_count": a.occurrence_count,
        "consumption_kwh": a.consumption_kwh,
        "power_kw": a.power_kw,
        "threshold_kwh": a.threshold_kwh,
        "baseline_kwh": a.baseline_kwh,
        "increase_pct": a.increase_pct,
        "severity": a.severity,
        "status": a.status,
        "alert_type": a.alert_type,
        "reason": a.reason,
        "explanation": a.explanation,
        "affected_floor": a.affected_floor,
        "affected_zone": a.affected_zone,
        "affected_equipment": a.affected_equipment,
        "location_reliable": loc_reliable,
        "operator_note": a.operator_note,
        "updated_by": a.updated_by,
        "updated_at": a.updated_at,
        "resolved_at": a.resolved_at,
    }


def get_smart_alerts_overview(
    db: Session,
    dataset_id: int,
    auto_sync_if_empty: bool = True,
) -> Dict[str, Any]:
    ds = get_dataset_or_none(db, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")

    cfg = get_or_create_alert_config(db, dataset_id)
    series_df = load_building_series_df(db, dataset_id)

    alerts = list(
        db.scalars(
            select(SmartEnergyAlert)
            .where(SmartEnergyAlert.dataset_id == dataset_id)
            .order_by(desc(SmartEnergyAlert.alert_time), desc(SmartEnergyAlert.id))
        ).all()
    )

    if auto_sync_if_empty and not alerts and not series_df.empty:
        evaluate_and_sync_alerts(db, dataset_id)
        alerts = list(
            db.scalars(
                select(SmartEnergyAlert)
                .where(SmartEnergyAlert.dataset_id == dataset_id)
                .order_by(desc(SmartEnergyAlert.alert_time), desc(SmartEnergyAlert.id))
            ).all()
        )

    status_counts = {"Open": 0, "Investigating": 0, "Resolved": 0}
    severity_counts = {"Critical": 0, "High": 0, "Medium": 0, "Low": 0}
    dup_prevented = 0
    for a in alerts:
        status_counts[a.status] = status_counts.get(a.status, 0) + 1
        severity_counts[a.severity] = severity_counts.get(a.severity, 0) + 1
        if a.occurrence_count > 1:
            dup_prevented += a.occurrence_count - 1

    active = [a for a in alerts if a.status in ("Open", "Investigating")]
    active.sort(key=lambda a: (_SEVERITY_RANK.get(a.severity, 0), a.alert_time), reverse=True)
    high_priority = [a for a in active if a.severity in ("Critical", "High")]

    return {
        "dataset_id": dataset_id,
        "threshold_config": serialize_alert_config(cfg, series_df),
        "total_alerts": len(alerts),
        "active_count": len(active),
        "high_priority_count": len(high_priority),
        "status_counts": status_counts,
        "severity_counts": severity_counts,
        "duplicates_prevented_count": dup_prevented,
        "active_alerts": [_serialize_alert(a) for a in active[:20]],
        "high_priority_alerts": [_serialize_alert(a) for a in high_priority[:10]],
        "recent_history": [_serialize_alert(a) for a in alerts[:30]],
    }


def update_smart_alert_status(
    db: Session,
    alert_id: int,
    new_status: str,
    operator_note: Optional[str],
    actor_username: str,
) -> Dict[str, Any]:
    alert = db.get(SmartEnergyAlert, alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail=f"Smart Energy Alert {alert_id} not found.")

    alert.status = new_status
    if operator_note is not None:
        alert.operator_note = operator_note
    alert.updated_by = actor_username
    alert.updated_at = _utcnow()
    alert.resolved_at = _utcnow() if new_status == "Resolved" else None

    if alert.source_anomaly_id is not None:
        linked = db.get(Anomaly, alert.source_anomaly_id)
        if linked is not None:
            linked.status = new_status
            if operator_note is not None:
                linked.operator_note = operator_note

    db.commit()
    db.refresh(alert)
    compute_cache.invalidate_dataset(alert.dataset_id)
    return _serialize_alert(alert)
