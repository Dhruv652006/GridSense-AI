"""Workspace 2: Digital Twin Studio — Interactive 3D Building & What-If Simulator."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import fetch_twin_state, get_cache_version, simulate_twin
from frontend.components.charts import style_fig
from frontend.components.threejs_twin import render_threejs_digital_twin
from frontend.components.ui import render_telemetry_strip, render_workspace_header, status_pill_html
from frontend.theme import get_palette


def render(dataset: dict) -> None:
    ds_id = int(dataset["id"])
    initial_state = fetch_twin_state(ds_id, None, get_cache_version())
    total_ts = int(initial_state["total_timestamps"])

    render_workspace_header(
        "Digital Twin Studio",
        "Interactive 3D multi-floor spatial twin with equipment load diagnostics and real-time thermal/solar simulation.",
        badge_text=f"Twin Status: {initial_state['building_status']}",
        badge_variant="ok" if initial_state["building_status"] == "Optimal" else "warn",
    )

    # Time scrub & zone selection controls
    ctrl_a, ctrl_b = st.columns([6, 4])
    with ctrl_a:
        ts_idx = st.slider(
            "Historical Playback Timestamp Index",
            min_value=max(0, total_ts - 168),
            max_value=max(0, total_ts - 1),
            value=max(0, total_ts - 1),
            help="Scrub across the recent 168 intervals to inspect building load evolution in 3D.",
        )
    twin_state = fetch_twin_state(ds_id, ts_idx, get_cache_version())
    zones = twin_state["zones"]
    zone_options = {z["code"]: f"F{z['floor_number']} · {z['name']} ({z['current_kw']} kW)" for z in zones}

    with ctrl_b:
        sel_zone_code = st.selectbox(
            "Inspect Zone",
            options=list(zone_options.keys()),
            format_func=lambda c: zone_options[c],
        )

    render_telemetry_strip(
        [
            {"label": "Snapshot Time", "value": twin_state["selected_timestamp"], "sub": f"Index {twin_state['timestamp_index']} / {total_ts}", "accent": "cyan"},
            {"label": "Building Live Load", "value": f"{twin_state['total_kw']:.1f} kW", "sub": f"Rated capacity {twin_state['total_rated_kw']:.0f} kW", "accent": "teal"},
            {"label": "Capacity Utilization", "value": f"{twin_state['utilization_pct']:.1f}%", "sub": f"{len(twin_state['floors'])} Floors · {len(zones)} Zones", "accent": "green" if twin_state["utilization_pct"] < 75 else "amber"},
            {"label": "Ambient / Occupancy", "value": f"{twin_state['outdoor_temp_c'] or 'N/A'} °C", "sub": f"Occupancy: {twin_state['occupancy_pct'] or 'N/A'}%", "accent": "cyan"},
        ]
    )

    col_3d, col_sim = st.columns([8, 4], gap="medium")
    with col_sim:
        st.markdown('<div class="gs-panel"><div class="gs-panel-title">Twin What-If Simulation Controls</div>', unsafe_allow_html=True)
        sim_scope = st.radio("Simulation Target", ["Entire Building", "Selected Zone Only"], horizontal=True)
        hvac_sp = st.slider("HVAC Cooling Setpoint (°C)", 18.0, 28.0, 22.5, 0.5)
        ambient_delta = st.slider("Outdoor Weather Temp Delta (°C)", -8.0, 10.0, 0.0, 0.5)
        occ_mult = st.slider("Occupancy Multiplier", 0.25, 1.60, 1.00, 0.05)
        light_dim = st.slider("Daylight Harvesting / Dimming (%)", 0.0, 50.0, 0.0, 5.0)
        solar_pv = st.slider("Rooftop Solar PV Injection (kW)", 0.0, 180.0, 0.0, 5.0)

        sim_payload = {
            "ambient_temp_delta_c": ambient_delta,
            "occupancy_multiplier": occ_mult,
            "hvac_setpoint_c": hvac_sp,
            "lighting_dim_pct": light_dim,
            "solar_pv_kw": solar_pv,
            "selected_zone_code": sel_zone_code if sim_scope == "Selected Zone Only" else None,
            "timestamp_index": ts_idx,
        }
        sim_res = simulate_twin(ds_id, sim_payload)

        delta_color = "var(--gs-green)" if sim_res["delta_kw"] <= 0 else "var(--gs-coral)"
        st.markdown(
            f'<div class="gs-sim-box">'
            f'<div class="gs-sim-label">Simulated Net Grid Load</div>'
            f'<div class="gs-sim-val">{sim_res["simulated_net_grid_kw"]:.2f} kW '
            f'<span style="font-size:0.9rem;color:{delta_color};">({sim_res["delta_kw"]:+.2f} kW / {sim_res["delta_pct"]:+.1f}%)</span></div>'
            f'<div style="font-size:0.8rem;color:var(--gs-text);margin-top:0.25rem;">Comfort: {sim_res["comfort_index"]}</div>'
            f'<div style="font-size:0.78rem;color:var(--gs-muted);">Hourly Impact: ${sim_res["hourly_cost_delta_usd"]:+.2f}/h · {sim_res["hourly_carbon_delta_kg"]:+.2f} kgCO2e/h</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with col_3d:
        render_threejs_digital_twin(
            twin_state=twin_state,
            selected_zone_code=sel_zone_code,
            sim_result=sim_res,
            solar_pv_kw=float(solar_pv),
            height=550,
        )

    # Selected Zone Historical Telemetry & Equipment Breakdown
    sel_zone = next((z for z in zones if z["code"] == sel_zone_code), zones[0])
    z_col1, z_col2 = st.columns([6, 6], gap="medium")
    with z_col1:
        p = get_palette()
        hist = sel_zone.get("history", [])
        fig_hist = go.Figure(
            go.Scatter(
                x=[h["timestamp"] for h in hist],
                y=[h["kw"] for h in hist],
                mode="lines",
                fill="tozeroy",
                fillcolor=p["accent_soft"],
                line=dict(color=p["accent"], width=2.2),
                name=sel_zone["name"],
            )
        )
        st.plotly_chart(
            style_fig(fig_hist, title=f"{sel_zone['name']} — Recent 48-Interval Load Curve (kW)", height=320),
            use_container_width=True,
        )

    with z_col2:
        st.markdown(
            f'<div class="gs-panel"><div class="gs-panel-title"><span>Zone Equipment Telemetry — {sel_zone["name"]}</span>{status_pill_html(sel_zone["status"])}</div>',
            unsafe_allow_html=True,
        )
        for eq in sel_zone["equipment"]:
            util = eq["utilization_pct"]
            bar_col = "var(--gs-coral)" if util >= 88 else ("var(--gs-amber)" if util >= 72 else "var(--gs-green)")
            shift_lbl = " · Shiftable" if eq["is_shiftable"] else ""
            st.markdown(
                f'<div style="margin-bottom:0.65rem;">'
                f'<div style="display:flex;justify-content:space-between;font-size:0.84rem;color:var(--gs-text);">'
                f'<span><b>{eq["name"]}</b> <span style="color:var(--gs-muted);">({eq["category"]}{shift_lbl})</span></span>'
                f'<span style="font-family:JetBrains Mono,monospace;color:var(--gs-accent);">{eq["current_kw"]:.2f} / {eq["rated_kw"]:.1f} kW ({util:.0f}%)</span>'
                f"</div>"
                f'<div class="gs-bar-bg">'
                f'<div class="gs-bar-fill" style="width:{min(100, util)}%;background:{bar_col};"></div>'
                f"</div></div>",
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)
