"""Workspace 1: Command Center — Executive Energy Intelligence Overview."""

from __future__ import annotations

import html
import streamlit as st

from frontend.api_client import fetch_overview, get_cache_version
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
)


def render(dataset: dict) -> None:
    ds_id = int(dataset["id"])
    ov = fetch_overview(ds_id, get_cache_version())
    k = ov["kpis"]

    badge_var = "crit" if "anomaly" in k["building_status"].lower() or "stress" in k["building_status"].lower() else (
        "warn" if "elevated" in k["building_status"].lower() else "ok"
    )
    render_workspace_header(
        "Command Center",
        f"Real-time operational pulse for {ov['dataset_name']} · Recent Trend: {k['trend_label']} ({k['trend_pct']:+.1f}%)",
        badge_text=f"Status: {k['building_status']}",
        badge_variant=badge_var,
    )

    series = ov["demand_series"]
    actual_spark = [float(s["actual_kwh"]) for s in series if s.get("actual_kwh") is not None][-24:]
    pred_spark = [float(s["predicted_kwh"]) for s in series if s.get("predicted_kwh") is not None][-24:]

    pred_val = f"{k['predicted_horizon_kwh']:,.1f} kWh" if k["predicted_horizon_kwh"] is not None else "Untrained"
    pred_sub = f"Next {k['horizon_hours']}h AI projection" if k["horizon_hours"] else "Train in Forecast Lab"

    render_telemetry_strip(
        [
            {"label": "Total Consumption", "value": f"{k['total_kwh']:,.1f} kWh", "sub": f"Avg {k['avg_daily_kwh']:,.0f} kWh/day", "accent": "cyan", "sparkline": actual_spark},
            {"label": "Predicted Demand", "value": pred_val, "sub": pred_sub, "accent": "teal", "sparkline": pred_spark},
            {"label": "Peak Demand", "value": f"{k['peak_kw']:.2f} kW", "sub": f"At {k['peak_timestamp']}", "accent": "amber"},
            {"label": "Efficiency Score", "value": f"{k['efficiency_score']:.1f} / 100", "sub": f"Load factor {k['load_factor_pct']:.1f}%", "accent": "green"},
            {"label": "Flagged Anomalies", "value": f"{k['anomaly_count']}", "sub": f"{k['critical_anomaly_count']} open high/critical", "accent": "coral" if k["critical_anomaly_count"] > 0 else "teal"},
            {"label": "Est. Cost & Carbon", "value": f"${k['estimated_cost_usd']:,.0f}", "sub": f"{k['carbon_emissions_kg']:,.0f} kgCO2e net", "accent": "cyan"},
        ]
    )

    # Row 1: Demand Curve (with interactive window switcher) + Efficiency Gauge Cluster
    c_dem, c_gauge = st.columns([8, 4], gap="medium")
    with c_dem:
        win_choice = st.radio("Demand Horizon Window", ["Last 48 pts", "Last 96 pts", "Full Window"], horizontal=True, index=1, label_visibility="collapsed")
        sliced = series[-48:] if win_choice == "Last 48 pts" else (series[-96:] if win_choice == "Last 96 pts" else series)
        st.plotly_chart(
            build_forecast_figure(sliced, title="Actual vs Predicted Building Demand (with 90% CI)", height=365),
            use_container_width=True,
        )
    with c_gauge:
        st.plotly_chart(build_efficiency_gauges(k["efficiency_score"], k["load_factor_pct"]), use_container_width=True)
        st.markdown('<div class="gs-panel"><div class="gs-panel-title">AI Operational Insights</div>', unsafe_allow_html=True)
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
            render_empty_state("Energy Flow Topology", "Zone-level energy flow links appear when zone telemetry is present.")

    with c_alerts:
        st.markdown('<div class="gs-panel"><div class="gs-panel-title">Recent Anomaly & Grid Alerts</div>', unsafe_allow_html=True)
        alerts = ov["recent_alerts"]
        if not alerts:
            render_empty_state("All Clear", "No anomalous consumption spikes or drops detected in this dataset.")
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
        st.markdown('<div class="gs-panel"><div class="gs-panel-title"><span>Live Multi-Floor Zone Telemetry Matrix</span><span style="font-size:0.78rem;color:var(--gs-muted);">Latest Interval Snapshot</span></div><div class="gs-zone-grid">', unsafe_allow_html=True)
        cards = []
        for z in z_snap:
            util = float(z["utilization_pct"])
            col = "var(--gs-coral)" if util >= 88 else ("var(--gs-amber)" if util >= 72 else "var(--gs-green)")
            cards.append(
                f'<div class="gs-zone-card">'
                f'<div class="gs-zone-head"><span>F{z["floor_number"]} · {html.escape(z["name"])}</span><span class="gs-zone-kw">{z["current_kw"]:.1f} kW</span></div>'
                f'<div class="gs-bar-bg"><div class="gs-bar-fill" style="width:{min(100, util)}%;background:{col};"></div></div>'
                f'<div class="gs-zone-meta">'
                f'<span>Cap: {z["rated_kw"]:.0f} kW ({util:.0f}%)</span><span>{z["status"]}</span></div>'
                f"</div>"
            )
        st.markdown("".join(cards) + "</div></div>", unsafe_allow_html=True)
