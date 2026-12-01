"""Data-driven Energy Optimization Recommendations module for GridSense AI."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd


def generate_recommendations(
    building_series_df: pd.DataFrame,
    readings_df: pd.DataFrame,
    anomalies_df: Optional[pd.DataFrame] = None,
    forecast_df: Optional[pd.DataFrame] = None,
    interval_hours: float = 1.0,
) -> List[Dict[str, Any]]:
    """Generate actionable energy-saving recommendations strictly grounded in observed data.

    Estimated savings (in kWh) are conservative analytical estimates derived from
    measured excess consumption (e.g., anomaly spike excess, non-working-hour excess,
    and peak-shaving targets) and never fabricated cost claims.
    """
    if building_series_df.empty:
        return []

    series = building_series_df.copy()
    series["timestamp"] = pd.to_datetime(series["timestamp"])
    recommendations: List[Dict[str, Any]] = []

    # 1. Anomaly spike investigation
    if anomalies_df is not None and not anomalies_df.empty:
        spikes = anomalies_df[anomalies_df["actual_kwh"] > anomalies_df["expected_max_kwh"]]
        if not spikes.empty:
            excess_kwh = float((spikes["actual_kwh"] - spikes["expected_max_kwh"]).sum())
            recoverable_kwh = round(excess_kwh * 0.70, 2)
            worst = spikes.sort_values("actual_kwh", ascending=False).iloc[0]
            recommendations.append(
                {
                    "category": "Anomaly Remediation",
                    "priority": "High",
                    "title": "Investigate Unexpected Consumption Spikes",
                    "description": (
                        f"Inspect equipment operation and fault logs around the {len(spikes)} "
                        "flagged high-consumption anomaly events, starting with the largest spike."
                    ),
                    "rationale": (
                        f"Detected {len(spikes)} spike(s) exceeding expected normal bounds, totaling "
                        f"{excess_kwh:.2f} kWh of excess consumption. Largest spike occurred at "
                        f"{pd.Timestamp(worst['timestamp']).strftime('%Y-%m-%d %H:%M')} "
                        f"({worst['actual_kwh']:.2f} kWh vs expected max {worst['expected_max_kwh']:.2f} kWh). "
                        "Resolving ~70% of recurring spike excess yields the estimated kWh reduction."
                    ),
                    "estimated_savings_kwh": recoverable_kwh,
                }
            )

    # 2. Non-working / Night hours excess consumption (22:00 to 05:59)
    night_df = series[(series["hour"] >= 22) | (series["hour"] < 6)]
    if not night_df.empty:
        night_avg = float(night_df["energy_consumption"].mean())
        night_p25 = float(night_df["energy_consumption"].quantile(0.25))
        night_excess_per_interval = max(0.0, night_avg - night_p25)
        total_night_excess = night_excess_per_interval * len(night_df)
        if total_night_excess > 0:
            recoverable_night = round(total_night_excess * 0.40, 2)
            recommendations.append(
                {
                    "category": "Off-Hours Baseload",
                    "priority": "High" if night_avg > series["energy_consumption"].mean() * 0.55 else "Medium",
                    "title": "Reduce Unnecessary Night & Non-Working Hour Loads",
                    "description": (
                        "Audit HVAC setbacks, non-essential lighting, and idle workstation power "
                        "between 22:00 and 06:00 using automated shutdown schedules or occupancy timers."
                    ),
                    "rationale": (
                        f"Average off-hours consumption (22:00–06:00) is {night_avg:.2f} kWh/interval, "
                        f"whereas the lowest-quartile night baseline is {night_p25:.2f} kWh/interval "
                        f"(total gap of {total_night_excess:.2f} kWh across {len(night_df)} intervals). "
                        "Trimming 40% of this above-baseline night drift gives the estimated savings."
                    ),
                    "estimated_savings_kwh": recoverable_night,
                }
            )

    # 3. Weekend operational scheduling
    weekday_df = series[series["is_weekend"] == 0]
    weekend_df = series[series["is_weekend"] == 1]
    if not weekday_df.empty and not weekend_df.empty:
        wkday_avg = float(weekday_df["energy_consumption"].mean())
        wknd_avg = float(weekend_df["energy_consumption"].mean())
        wknd_ratio = (wknd_avg / wkday_avg) if wkday_avg > 0 else 0.0
        if wknd_ratio > 0.55:
            wknd_p20 = float(weekend_df["energy_consumption"].quantile(0.20))
            wknd_excess = max(0.0, (wknd_avg - wknd_p20) * len(weekend_df))
            recoverable_wknd = round(wknd_excess * 0.30, 2)
            recommendations.append(
                {
                    "category": "Schedule Optimization",
                    "priority": "Medium",
                    "title": "Enforce Weekend Equipment & HVAC Setback Schedules",
                    "description": (
                        "Review weekend operating schedules for classrooms, labs, and administrative "
                        "wings to ensure non-critical HVAC and lighting remain in standby mode."
                    ),
                    "rationale": (
                        f"Weekend average consumption ({wknd_avg:.2f} kWh/interval) is {wknd_ratio * 100:.1f}% "
                        f"of the weekday average ({wkday_avg:.2f} kWh/interval), leaving {wknd_excess:.2f} kWh "
                        "above the weekend 20th-percentile baseline. Capturing 30% of that gap yields the estimate."
                    ),
                    "estimated_savings_kwh": recoverable_wknd,
                }
            )

    # 4. Peak demand shaving & flexible load shifting
    p85_kwh = float(series["energy_consumption"].quantile(0.85))
    peak_rows = series[series["energy_consumption"] >= p85_kwh]
    if not peak_rows.empty:
        peak_hours = peak_rows["hour"].value_counts().head(3).index.tolist()
        peak_hours_str = ", ".join(f"{int(h):02d}:00" for h in sorted(peak_hours))
        peak_excess = float((peak_rows["energy_consumption"] - p85_kwh).sum())
        shiftable_kwh = round(peak_excess * 0.25, 2)
        recommendations.append(
            {
                "category": "Peak Demand Management",
                "priority": "Medium",
                "title": "Shift Flexible Loads Outside Peak-Demand Hours",
                "description": (
                    f"Reschedule deferrable tasks (batch equipment, charging, or pre-cooling) away from "
                    f"recurring peak hours ({peak_hours_str}) to flatten building peak power demand (kW)."
                ),
                "rationale": (
                    f"The top 15% demand intervals (>= {p85_kwh:.2f} kWh, max {series['power_kw'].max():.2f} kW) "
                    f"cluster around {peak_hours_str}, accumulating {peak_excess:.2f} kWh above the 85th percentile. "
                    "Shifting/trimming 25% of that peak overhang reduces peak stress."
                ),
                "estimated_savings_kwh": shiftable_kwh,
            }
        )

    # 5. Forecast-driven proactive advisory
    if forecast_df is not None and not forecast_df.empty:
        future_part = forecast_df[forecast_df["is_future"] == True]
        if not future_part.empty:
            hist_p85 = float(series["energy_consumption"].quantile(0.85))
            high_pred = future_part[future_part["predicted_kwh"] >= hist_p85]
            if not high_pred.empty:
                max_pred_row = high_pred.sort_values("predicted_kwh", ascending=False).iloc[0]
                predicted_excess = float((high_pred["predicted_kwh"] - hist_p85).sum())
                recommendations.append(
                    {
                        "category": "Predictive Optimization",
                        "priority": "High" if len(high_pred) >= 4 else "Medium",
                        "title": "Pre-Cool & Stage Loads Ahead of Forecasted Demand Peak",
                        "description": (
                            "Use the upcoming forecast window to stagger chiller/HVAC start times and "
                            "pre-condition high-occupancy zones before predicted peak hours."
                        ),
                        "rationale": (
                            f"The Random Forest forecast predicts {len(high_pred)} upcoming interval(s) above "
                            f"the historical 85th percentile ({hist_p85:.2f} kWh), peaking at "
                            f"{max_pred_row['predicted_kwh']:.2f} kWh around "
                            f"{pd.Timestamp(max_pred_row['timestamp']).strftime('%Y-%m-%d %H:%M')}."
                        ),
                        "estimated_savings_kwh": round(max(0.0, predicted_excess * 0.25), 2),
                    }
                )

    # 6. Zone / Equipment hotspot recommendation (if zone or equipment columns exist)
    if (
        not readings_df.empty
        and "building_zone" in readings_df.columns
        and readings_df["building_zone"].notna().any()
    ):
        zone_totals = (
            readings_df.dropna(subset=["building_zone"])
            .groupby("building_zone")["energy_consumption"]
            .sum()
            .sort_values(ascending=False)
        )
        if not zone_totals.empty:
            top_zone = str(zone_totals.index[0])
            top_zone_kwh = float(zone_totals.iloc[0])
            total_all_zones = float(zone_totals.sum())
            share_pct = (top_zone_kwh / total_all_zones * 100.0) if total_all_zones > 0 else 0.0
            recommendations.append(
                {
                    "category": "Zone Targeting",
                    "priority": "Medium",
                    "title": f"Prioritize Efficiency Audit in High-Load Zone ({top_zone})",
                    "description": (
                        f"Focus sub-metering checks, thermostat calibration, and lighting retrofits on "
                        f"'{top_zone}', which accounts for the largest share of building electricity use."
                    ),
                    "rationale": (
                        f"Zone '{top_zone}' consumed {top_zone_kwh:,.2f} kWh ({share_pct:.1f}% of total "
                        f"monitored consumption across {len(zone_totals)} zones). A conservative 5% operational "
                        "efficiency improvement in this single zone yields the estimated savings."
                    ),
                    "estimated_savings_kwh": round(top_zone_kwh * 0.05, 2),
                }
            )

    return recommendations
