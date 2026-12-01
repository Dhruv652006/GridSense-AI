"""Reporting and export module for GridSense AI."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

import pandas as pd


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convert a DataFrame to UTF-8 CSV bytes for Streamlit download buttons."""
    if df is None or df.empty:
        return b""
    return df.to_csv(index=False).encode("utf-8")


def generate_markdown_report(
    dataset_meta: Dict[str, Any],
    twin_state: Dict[str, Any],
    forecast_metrics: Dict[str, Any],
    anomalies_df: pd.DataFrame,
    recommendations: List[Dict[str, Any]],
) -> str:
    """Generate a comprehensive, human-readable Energy Analysis Report in Markdown."""
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    name = dataset_meta.get("name", "Active Dataset")
    source_type = dataset_meta.get("source_type", "unknown")
    summary = dataset_meta.get("summary", {})

    lines = [
        "# GridSense AI – Building Energy Analysis Report",
        "",
        f"**Generated:** {generated_at}  ",
        f"**Dataset:** {name} (`{source_type}`)  ",
        f"**Monitoring Period:** {summary.get('start_ts', 'N/A')} to {summary.get('end_ts', 'N/A')}  ",
        f"**Sampling Interval:** {summary.get('interval_hours', 1.0)} hour(s)  ",
        "",
        "---",
        "",
        "## 1. Executive Energy Summary",
        "",
        f"- **Digital Twin Status:** {twin_state.get('building_status', 'N/A')}",
        f"- **Total Electricity Consumption:** {twin_state.get('total_kwh', 0):,.2f} kWh",
        f"- **Average Consumption per Interval:** {twin_state.get('mean_kwh', 0):,.2f} kWh ({twin_state.get('mean_kw', 0):,.2f} kW avg power)",
        f"- **Peak Electricity Demand:** {twin_state.get('peak_kw', 0):,.2f} kW ({twin_state.get('peak_kwh', 0):,.2f} kWh peak interval)",
        f"- **Building Load Factor:** {twin_state.get('load_factor_pct', 0):.1f}%",
        f"- **Recent Consumption Trend:** {twin_state.get('trend_label', 'N/A')} ({twin_state.get('trend_pct', 0):+.1f}%)",
        "",
        "## 2. Data Preprocessing Summary",
        "",
        f"- **Raw Rows Ingested:** {summary.get('raw_rows', 0):,}",
        f"- **Cleaned Rows Retained:** {summary.get('cleaned_rows', 0):,}",
        f"- **Unique Building Timestamps:** {summary.get('unique_timestamps', 0):,}",
        f"- **Invalid Timestamps Removed:** {summary.get('invalid_timestamps_removed', 0):,}",
        f"- **Missing / Non-Numeric Values Removed:** {summary.get('missing_values_removed', 0):,}",
        f"- **Negative / Zero Values Removed:** {summary.get('negative_or_zero_removed', 0):,}",
        f"- **Duplicates Removed:** {summary.get('duplicates_removed', 0):,}",
        "",
        "## 3. Machine Learning Forecasting Performance",
        "",
    ]

    if forecast_metrics:
        lines.extend(
            [
                "- **Primary Model:** Random Forest Regressor (chronological 80/20 split)",
                f"- **Forecast Horizon:** Next {forecast_metrics.get('horizon_hours', 24)} hours",
                f"- **Predicted Horizon Total:** {forecast_metrics.get('future_total_kwh', 0):,.2f} kWh",
                f"- **Random Forest Test MAE:** {forecast_metrics.get('mae', 0):.3f} kWh",
                f"- **Random Forest Test RMSE:** {forecast_metrics.get('rmse', 0):.3f} kWh",
                f"- **Baseline (Hour-of-Day Mean) Test MAE:** {forecast_metrics.get('baseline_mae', 0):.3f} kWh",
                f"- **Baseline Test RMSE:** {forecast_metrics.get('baseline_rmse', 0):.3f} kWh",
                f"- **MAE Improvement vs Baseline:** {forecast_metrics.get('mae_improvement_pct', 0):+.1f}%",
                "",
            ]
        )
    else:
        lines.extend(["- Forecast metrics are not yet available for this dataset.", ""])

    lines.extend(["## 4. Anomaly Detection Summary (Isolation Forest)", ""])
    if anomalies_df is not None and not anomalies_df.empty:
        lines.append(f"- **Total Anomalies Detected:** {len(anomalies_df)}")
        lines.append("")
        lines.append("| Timestamp | Actual (kWh) | Power (kW) | Expected Range (kWh) | Status | Severity |")
        lines.append("|---|---:|---:|---|---|---|")
        for _, row in anomalies_df.head(15).iterrows():
            ts_str = pd.Timestamp(row["timestamp"]).strftime("%Y-%m-%d %H:%M")
            lines.append(
                f"| {ts_str} | {row['actual_kwh']:.2f} | {row['power_kw']:.2f} | "
                f"{row['expected_min_kwh']:.2f}–{row['expected_max_kwh']:.2f} | "
                f"{row['status']} | {row['severity']} |"
            )
        lines.append("")
    else:
        lines.extend(["- No anomalies detected in the current dataset.", ""])

    lines.extend(["## 5. Energy Optimization Recommendations", ""])
    if recommendations:
        total_est_savings = sum(float(r.get("estimated_savings_kwh", 0.0)) for r in recommendations)
        lines.append(
            f"- **Total Analytical Estimated Potential Savings:** {total_est_savings:,.2f} kWh "
            "(derived conservatively from observed excess load and anomaly spikes)"
        )
        lines.append("")
        for idx, rec in enumerate(recommendations, start=1):
            lines.extend(
                [
                    f"### {idx}. {rec['title']} (`{rec['priority']} Priority`)",
                    f"- **Category:** {rec['category']}",
                    f"- **Estimated Potential Savings:** {float(rec['estimated_savings_kwh']):,.2f} kWh",
                    f"- **Action:** {rec['description']}",
                    f"- **Data Rationale:** {rec['rationale']}",
                    "",
                ]
            )
    else:
        lines.extend(["- No recommendations generated yet.", ""])

    return "\n".join(lines)
