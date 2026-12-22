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

    user = st.session_state.get("gs_user") or {}
    can_simulate = str(user.get("role", "Viewer")) in ("Admin", "Operator")

    render_workspace_header(
        "Explore Building",
        "Interactive 3D view of 4 floors, 8 rooms, and 16 devices. Inspect any room or test power-saving changes.",
        badge_text=f"Status: {initial_state['building_status']}",
        badge_variant="ok" if initial_state["building_status"] == "Optimal" else "warn",
    )

    # Time scrub & zone selection controls
    ctrl_a, ctrl_b = st.columns([6, 4])
    with ctrl_a:
        ts_idx = st.slider(
            "Pick Time to View",
            min_value=max(0, total_ts - 168),
            max_value=max(0, total_ts - 1),
            value=max(0, total_ts - 1),
            help="Slide through the last 7 days to see how power changes in 3D.",
        )
    twin_state = fetch_twin_state(ds_id, ts_idx, get_cache_version())
    zones = twin_state["zones"]
    zone_options = {z["code"]: f"F{z['floor_number']} · {z['name']} ({z['current_kw']} kW)" for z in zones}

    with ctrl_b:
        sel_zone_code = st.selectbox(
            "Select Room / Zone",
            options=list(zone_options.keys()),
            format_func=lambda c: zone_options[c],
        )

    render_telemetry_strip(
        [
            {"label": "Selected Time", "value": twin_state["selected_timestamp"], "sub": f"Reading {twin_state['timestamp_index']} of {total_ts}", "accent": "cyan"},
            {"label": "Building Power Now", "value": f"{twin_state['total_kw']:.1f} kW", "sub": f"Max limit {twin_state['total_rated_kw']:.0f} kW", "accent": "teal"},
            {"label": "Power Used (%)", "value": f"{twin_state['utilization_pct']:.1f}%", "sub": f"{len(twin_state['floors'])} Floors · {len(zones)} Rooms", "accent": "green" if twin_state["utilization_pct"] < 75 else "amber"},
            {"label": "Outside Temp / People", "value": f"{twin_state['outdoor_temp_c'] or 'N/A'} °C", "sub": f"People inside: {twin_state['occupancy_pct'] or 'N/A'}%", "accent": "cyan"},
        ]
    )

    col_3d, col_sim = st.columns([8, 4], gap="medium")
    sim_res = None
    solar_pv = 0.0
    with col_sim:
        st.markdown('<div class="gs-panel"><div class="gs-panel-title">What-If Power Simulator</div>', unsafe_allow_html=True)
        if not can_simulate:
            st.info(
                "Viewers can explore the 3D building, change time, and inspect all rooms & devices. "
                "Sign in as Operator or Admin to run custom What-If simulations."
            )
        else:
            sim_scope = st.radio("Apply Changes To", ["Entire Building", "Selected Zone Only"], horizontal=True)
            hvac_sp = st.slider("AC Temperature (°C)", 18.0, 28.0, 22.5, 0.5)
            ambient_delta = st.slider("Outside Weather Change (°C)", -8.0, 10.0, 0.0, 0.5)
            occ_mult = st.slider("People Inside (Multiplier)", 0.25, 1.60, 1.00, 0.05)
            light_dim = st.slider("Dim Lights to Save Power (%)", 0.0, 50.0, 0.0, 5.0)
            solar_pv = st.slider("Rooftop Solar Power (kW)", 0.0, 180.0, 0.0, 5.0)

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
                f'<div class="gs-sim-label">New Estimated Grid Power</div>'
                f'<div class="gs-sim-val">{sim_res["simulated_net_grid_kw"]:.2f} kW '
                f'<span style="font-size:0.9rem;color:{delta_color};">({sim_res["delta_kw"]:+.2f} kW / {sim_res["delta_pct"]:+.1f}%)</span></div>'
                f'<div style="font-size:0.8rem;color:var(--gs-text);margin-top:0.25rem;">Comfort: {sim_res["comfort_index"]}</div>'
                f'<div style="font-size:0.78rem;color:var(--gs-muted);">Change per Hour: ${sim_res["hourly_cost_delta_usd"]:+.2f}/hr · {sim_res["hourly_carbon_delta_kg"]:+.2f} kg CO2/hr</div>'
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
            style_fig(fig_hist, title=f"{sel_zone['name']} — Recent 48-Hour Power Usage (kW)", height=320),
            use_container_width=True,
        )

    with z_col2:
        st.markdown(
            f'<div class="gs-panel"><div class="gs-panel-title"><span>Devices Inside {sel_zone["name"]}</span>{status_pill_html(sel_zone["status"])}</div>',
            unsafe_allow_html=True,
        )
        for eq in sel_zone["equipment"]:
            util = eq["utilization_pct"]
            bar_col = "var(--gs-coral)" if util >= 88 else ("var(--gs-amber)" if util >= 72 else "var(--gs-green)")
            shift_lbl = " · Can Run Later" if eq["is_shiftable"] else ""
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
