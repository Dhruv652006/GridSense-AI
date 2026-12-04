"""Workspace 1: Command Center — Executive Energy Intelligence Overview."""

from __future__ import annotations

import html
import streamlit as st

from frontend.api_client import enqueue_forecast_training, fetch_overview, get_cache_version
from frontend.components.charts import (
    build_efficiency_gauges,
    build_forecast_figure,
    build_sankey_figure,
)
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
    k = ov["kpis"]

    badge_var = "crit" if "anomaly" in k["building_status"].lower() or "stress" in k["building_status"].lower() else (
        "warn" if "elevated" in k["building_status"].lower() else "ok"
    )
    render_workspace_header(
        "Home Dashboard",
        f"Live energy summary for {ov['dataset_name']} · Recent Trend: {k['trend_label']} ({k['trend_pct']:+.1f}%)",
        badge_text=f"Status: {k['building_status']}",
        badge_variant=badge_var,
    )

    series = ov["demand_series"]
    actual_spark = [float(s["actual_kwh"]) for s in series if s.get("actual_kwh") is not None][-24:]
    pred_spark = [float(s["predicted_kwh"]) for s in series if s.get("predicted_kwh") is not None][-24:]

    pred_val = f"{k['predicted_horizon_kwh']:,.1f} kWh" if k["predicted_horizon_kwh"] is not None else "Not Trained"
    pred_sub = f"Next {k['horizon_hours']}h AI prediction" if k["horizon_hours"] else "Train in Future Predictions"

    render_telemetry_strip(
        [
            {"label": "Total Energy Used", "value": f"{k['total_kwh']:,.1f} kWh", "sub": f"Avg {k['avg_daily_kwh']:,.0f} kWh/day", "accent": "cyan", "sparkline": actual_spark},
            {"label": "Predicted Usage", "value": pred_val, "sub": pred_sub, "accent": "teal", "sparkline": pred_spark},
            {"label": "Highest Power", "value": f"{k['peak_kw']:.2f} kW", "sub": f"At {k['peak_timestamp']}", "accent": "amber"},
            {"label": "Energy Score", "value": f"{k['efficiency_score']:.1f} / 100", "sub": f"Power steadiness {k['load_factor_pct']:.1f}%", "accent": "green"},
            {"label": "Unusuality Detected", "value": f"{k['anomaly_count']}", "sub": f"{k['critical_anomaly_count']} need attention", "accent": "coral" if k["critical_anomaly_count"] > 0 else "teal"},
            {"label": "Est. Bill & CO2", "value": f"${k['estimated_cost_usd']:,.0f}", "sub": f"{k['carbon_emissions_kg']:,.0f} kg CO2", "accent": "cyan"},
        ]
    )

    if k["predicted_horizon_kwh"] is None:
        c_msg, c_btn = st.columns([8, 4])
        c_msg.info("No prediction model is trained for this dataset yet. Click the button to train it now.")
        if c_btn.button("Train Prediction Model Now", type="primary", use_container_width=True):
            job = enqueue_forecast_training(
                ds_id, {"model_types": ["RandomForest", "XGBoost", "SeasonalETS"], "horizon_hours": 48}
            )
            if wait_for_job_ui(job["job_id"], label="Training AI prediction models"):
                st.rerun()

    # Row 1: Demand Curve (with interactive window switcher) + Efficiency Gauge Cluster
    c_dem, c_gauge = st.columns([8, 4], gap="medium")
    with c_dem:
        win_choice = st.radio("Chart Time Window", ["Last 48 hrs", "Last 96 hrs", "All Data"], horizontal=True, index=1, label_visibility="collapsed")
        sliced = series[-48:] if win_choice == "Last 48 hrs" else (series[-96:] if win_choice == "Last 96 hrs" else series)
        st.plotly_chart(
            build_forecast_figure(sliced, title="Actual vs. Predicted Electricity Usage", height=365),
            use_container_width=True,
        )
    with c_gauge:
        st.plotly_chart(build_efficiency_gauges(k["efficiency_score"], k["load_factor_pct"]), use_container_width=True)
        st.markdown('<div class="gs-panel"><div class="gs-panel-title">Smart Energy Tips</div>', unsafe_allow_html=True)
        for ins in ov["insights"][:2]:
            st.markdown(
                f'<div class="gs-insight-item">'
                f'<div class="gs-insight-head">{html.escape(ins["category"])} · {html.escape(ins["title"])}</div>'
                f'<div class="gs-insight-body">{html.escape(ins["detail"])}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    # Row 2: Live Floor/Zone Matrix + Energy Flow Sankey
    z_snap = ov.get("zone_snapshot", [])
    c_sankey, c_alerts = st.columns([6, 6], gap="medium")
    with c_sankey:
        if ov["sankey_nodes"] and ov["sankey_links"]:
            st.plotly_chart(build_sankey_figure(ov["sankey_nodes"], ov["sankey_links"]), use_container_width=True)
        else:
            render_empty_state("Where Electricity Goes", "Room-by-room power flow appears when room/zone data is available.")

    with c_alerts:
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

    if z_snap:
        st.markdown('<div class="gs-panel"><div class="gs-panel-title"><span>Live Power by Floor & Room</span><span style="font-size:0.78rem;color:var(--gs-muted);">Latest Reading</span></div><div class="gs-zone-grid">', unsafe_allow_html=True)
        cards = []
        for z in z_snap:
            util = float(z["utilization_pct"])
            col = "var(--gs-coral)" if util >= 88 else ("var(--gs-amber)" if util >= 72 else "var(--gs-green)")
            cards.append(
                f'<div class="gs-zone-card">'
                f'<div class="gs-zone-head"><span>F{z["floor_number"]} · {html.escape(z["name"])}</span><span class="gs-zone-kw">{z["current_kw"]:.1f} kW</span></div>'
                f'<div class="gs-bar-bg"><div class="gs-bar-fill" style="width:{min(100, util)}%;background:{col};"></div></div>'
                f'<div class="gs-zone-meta">'
                f'<span>Max: {z["rated_kw"]:.0f} kW ({util:.0f}%)</span><span>{z["status"]}</span></div>'
                f"</div>"
            )
        st.markdown("".join(cards) + "</div></div>", unsafe_allow_html=True)
