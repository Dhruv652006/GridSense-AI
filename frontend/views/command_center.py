"""Workspace 1: Overview — Simple Home Dashboard for Building Energy, Alerts & Bills."""

from __future__ import annotations

import html
import streamlit as st

from frontend.api_client import (
    enqueue_forecast_training,
    fetch_overview,
    fetch_verified_billing_analytics,
    get_cache_version,
)
from frontend.components.charts import build_forecast_figure
from frontend.components.ui import (
    render_empty_state,
    render_telemetry_strip,
    render_workspace_header,
    status_pill_html,
    wait_for_job_ui,
)


def render(dataset: dict) -> None:
    ds_id = int(dataset["id"])
    ov = fetch_overview(ds_id, get_cache_version())
    bill_summary = fetch_verified_billing_analytics(get_cache_version())
    k = ov["kpis"]
    user = st.session_state.get("gs_user") or {}
    is_privileged = str(user.get("role", "Viewer")) in ("Admin", "Operator")

    badge_var = "crit" if "anomaly" in k["building_status"].lower() or "stress" in k["building_status"].lower() else (
        "warn" if "elevated" in k["building_status"].lower() else "ok"
    )
    render_workspace_header(
        "Overview",
        f"Simple electricity summary for {ov['dataset_name']} · Recent Trend: {k['trend_label']} ({k['trend_pct']:+.1f}%)",
        badge_text=f"Status: {k['building_status']}",
        badge_variant=badge_var,
    )

    series = ov["demand_series"]
    actual_spark = [float(s["actual_kwh"]) for s in series if s.get("actual_kwh") is not None][-24:]
    pred_spark = [float(s["predicted_kwh"]) for s in series if s.get("predicted_kwh") is not None][-24:]

    pred_val = f"{k['predicted_horizon_kwh']:,.1f} kWh" if k["predicted_horizon_kwh"] is not None else "Not Trained"
    pred_sub = f"Next {k['horizon_hours']}h prediction" if k["horizon_hours"] else "Ready to train"

    render_telemetry_strip(
        [
            {"label": "Total Energy Used", "value": f"{k['total_kwh']:,.1f} kWh", "sub": f"Avg {k['avg_daily_kwh']:,.0f} kWh/day", "accent": "cyan", "sparkline": actual_spark},
            {"label": "Predicted Usage", "value": pred_val, "sub": pred_sub, "accent": "teal", "sparkline": pred_spark},
            {"label": "Highest Power", "value": f"{k['peak_kw']:.2f} kW", "sub": f"At {k['peak_timestamp']}", "accent": "amber"},
            {"label": "Unusuality Detected", "value": f"{k['anomaly_count']}", "sub": f"{k['critical_anomaly_count']} need attention", "accent": "coral" if k["critical_anomaly_count"] > 0 else "teal"},
            {"label": "Energy-Saving Score", "value": f"{k['efficiency_score']:.1f} / 100", "sub": f"Est. CO2: {k['carbon_emissions_kg']:,.0f} kg", "accent": "green"},
        ]
    )

    if k["predicted_horizon_kwh"] is None and is_privileged:
        c_msg, c_btn = st.columns([8, 4])
        c_msg.info("No prediction model is trained for this dataset yet.")
        if c_btn.button("Train Prediction Model Now", type="primary", use_container_width=True):
            job = enqueue_forecast_training(
                ds_id, {"model_types": ["RandomForest", "XGBoost", "SeasonalETS"], "horizon_hours": 48}
            )
            if wait_for_job_ui(job["job_id"], label="Training AI prediction models"):
                st.rerun()

    # Verified Monthly Billing Summary (kept strictly separate from hourly telemetry)
    if bill_summary.get("confirmed_bill_count", 0) > 0:
        cost_str = ", ".join(f"{c} {v:,.2f}" for c, v in bill_summary["total_cost_by_currency"].items()) or "N/A"
        st.success(
            f"**Verified Monthly Bills ({bill_summary['confirmed_bill_count']} confirmed):** "
            f"{bill_summary['total_billed_kwh']:,.1f} kWh total · Spend: {cost_str} · "
            f"Est. CO2: {bill_summary['estimated_carbon_kg']:,.1f} kg  "
            "*(Monthly bill totals are tracked separately from hourly building predictions.)*"
        )

    c_dem, c_tips = st.columns([8, 4], gap="medium")
    with c_dem:
        win_choice = st.radio("Chart Time Window", ["Last 48 hrs", "Last 96 hrs", "All Data"], horizontal=True, index=1, label_visibility="collapsed")
        sliced = series[-48:] if win_choice == "Last 48 hrs" else (series[-96:] if win_choice == "Last 96 hrs" else series)
        st.plotly_chart(
            build_forecast_figure(sliced, title="Actual vs. Predicted Electricity Usage", height=365),
            use_container_width=True,
        )
    with c_tips:
        st.markdown('<div class="gs-panel"><div class="gs-panel-title">Energy-Saving Summary</div>', unsafe_allow_html=True)
        for ins in ov["insights"][:3]:
            st.markdown(
                f'<div class="gs-insight-item">'
                f'<div class="gs-insight-head">{html.escape(ins["category"])} · {html.escape(ins["title"])}</div>'
                f'<div class="gs-insight-body">{html.escape(ins["detail"])}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="gs-panel"><div class="gs-panel-title">Recent Unusuality Detected</div>', unsafe_allow_html=True)
    alerts = ov["recent_alerts"]
    if not alerts:
        render_empty_state("All Clear", "No unusual power spikes or drops were found in this data.")
    else:
        for a in alerts[:5]:
            pill = status_pill_html(a["severity"])
            st.markdown(
                f'<div class="gs-alert-row">'
                f'<div style="padding-right:0.75rem;">'
                f'<div class="gs-alert-title">{html.escape(a["anomaly_type"])} · <span class="gs-alert-ts">{html.escape(a["timestamp"])}</span></div>'
                f'<div class="gs-alert-sub">{html.escape(a["explanation"])}</div>'
                f"</div>"
                f'<div style="white-space:nowrap;">{pill}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
    st.markdown("</div>", unsafe_allow_html=True)
