"""Workspace 4: Save Energy — Simple Energy-Saving Plan, Cost Savings & Carbon Footprint."""

from __future__ import annotations

import html
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import (
    enqueue_optimization,
    fetch_carbon,
    fetch_latest_optimization,
    get_cache_version,
    update_carbon_config,
)
from frontend.components.charts import build_cost_waterfall, build_optimization_figure, style_fig
from frontend.components.ui import (
    render_empty_state,
    render_telemetry_strip,
    render_workspace_header,
    wait_for_job_ui,
)
from frontend.theme import get_palette


def render(dataset: dict) -> None:
    ds_id = int(dataset["id"])
    user = st.session_state.get("gs_user") or {}
    role = str(user.get("role", "Viewer"))
    is_privileged = role in ("Admin", "Operator")
    is_admin = role == "Admin"

    render_workspace_header(
        "Save Energy",
        "Practical energy-saving recommendations, estimated bill reductions, and carbon footprint.",
        badge_text=f"Data #{ds_id}",
        badge_variant="ok",
    )

    tab_save, tab_carbon = st.tabs(["Energy-Saving Plan & Cost Savings", "Carbon Footprint"])

    # --- TAB 1: ENERGY-SAVING PLAN ---
    with tab_save:
        latest = fetch_latest_optimization(ds_id)
        if is_privileged:
            with st.expander("Customize Energy-Saving Plan (Operator / Admin)", expanded=latest is None):
                c1, c2, c3 = st.columns(3)
                peak_rate = c1.number_input("Afternoon Peak Price ($/kWh)", 0.05, 1.00, 0.22, 0.01)
                mid_rate = c2.number_input("Normal Price ($/kWh)", 0.04, 0.80, 0.14, 0.01)
                off_rate = c3.number_input("Night Price ($/kWh)", 0.02, 0.50, 0.08, 0.01)

                bess_cap, bess_kw, shift_pct, hvac_pct, demand_chg, peak_cap = 220, 65, 18, 12, 15.0, None
                if st.checkbox("Show Advanced Battery & HVAC Settings", value=False):
                    a1, a2, a3 = st.columns(3)
                    bess_cap = a1.slider("Battery Storage (kWh)", 0, 800, 220, 20)
                    bess_kw = a2.slider("Battery Max Speed (kW)", 0, 250, 65, 5)
                    demand_chg = a3.number_input("Peak Power Fee ($/kW-mo)", 0.0, 60.0, 15.0, 1.0)
                    b1, b2 = st.columns(2)
                    shift_pct = b1.slider("Flexible Tasks You Can Shift (%)", 0, 40, 18, 2)
                    hvac_pct = b2.slider("Max Peak AC Trim (%)", 0, 25, 12, 1)

                if st.button("Update Energy-Saving Plan", type="primary"):
                    job = enqueue_optimization(
                        ds_id,
                        {
                            "peak_cap_kw": peak_cap,
                            "peak_rate_usd": peak_rate,
                            "mid_rate_usd": mid_rate,
                            "offpeak_rate_usd": off_rate,
                            "demand_charge_usd_per_kw": demand_chg,
                            "bess_capacity_kwh": float(bess_cap),
                            "bess_max_power_kw": float(bess_kw),
                            "bess_efficiency": 0.92,
                            "shiftable_load_pct": float(shift_pct),
                            "hvac_curtailment_pct": float(hvac_pct),
                        },
                    )
                    if wait_for_job_ui(job["job_id"], label="Creating your energy-saving plan"):
                        st.rerun()

        if latest is None:
            render_empty_state("No Energy-Saving Plan Yet", "Ask an Operator or Admin to calculate the energy-saving plan.")
        else:
            render_telemetry_strip(
                [
                    {"label": "Daily Money Saved", "value": f"${latest['cost_savings_usd']:.2f}", "sub": f"{latest['cost_savings_pct']:.1f}% lower than ${latest['baseline_cost_usd']:.2f}", "accent": "green"},
                    {"label": "Peak Power Cut", "value": f"-{latest['peak_reduction_kw']:.1f} kW", "sub": f"{latest['baseline_peak_kw']:.1f} → {latest['optimized_peak_kw']:.1f} kW", "accent": "cyan"},
                    {"label": "Energy Saved", "value": f"{latest['total_savings_kwh']:.1f} kWh/day", "sub": "Smart scheduling", "accent": "teal"},
                    {"label": "CO2 Reduced", "value": f"{latest['carbon_saved_kg']:.1f} kg/day", "sub": "Cleaner daily operation", "accent": "green"},
                ]
            )

            st.plotly_chart(build_optimization_figure(latest["schedule"]), use_container_width=True)
            c_wf, c_act = st.columns([5, 7], gap="medium")
            with c_wf:
                st.plotly_chart(build_cost_waterfall(latest), use_container_width=True)
            with c_act:
                st.markdown('<div class="gs-panel"><div class="gs-panel-title">Simple Actions to Save Power</div>', unsafe_allow_html=True)
                for act in latest["actions"]:
                    st.markdown(
                        f'<div class="gs-insight-item">'
                        f'<div class="gs-insight-head">{html.escape(act["category"])} · {html.escape(act["title"])} '
                        f'<span style="color:var(--gs-green);font-family:JetBrains Mono,monospace;">[{html.escape(act["impact"])}]</span></div>'
                        f'<div class="gs-insight-body">{html.escape(act["detail"])}</div>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                st.markdown("</div>", unsafe_allow_html=True)

    # --- TAB 2: CARBON FOOTPRINT ---
    with tab_carbon:
        rep = fetch_carbon(ds_id, get_cache_version())
        cfg = rep["config"]

        render_telemetry_strip(
            [
                {"label": "Final CO2", "value": f"{rep['net_emissions_kg']:,.1f} kg", "sub": f"{rep['net_emissions_tonnes']:.3f} tonnes CO2", "accent": "cyan"},
                {"label": "CO2 Before Solar", "value": f"{rep['gross_emissions_kg']:,.1f} kg", "sub": f"Rate: {cfg['grid_factor_kg_per_kwh']:.3f} kg/kWh", "accent": "amber"},
                {"label": "CO2 Saved by Clean Power", "value": f"-{rep['renewable_abated_kg']:,.1f} kg", "sub": f"{cfg['renewable_offset_pct']:.1f}% clean energy", "accent": "green"},
                {"label": "CO2 per Square Meter", "value": f"{rep['intensity_kg_per_sqm']:.2f} kg/m²", "sub": cfg["region_name"], "accent": "teal"},
            ]
        )

        if is_admin:
            with st.expander("Region & Solar Settings (Admin Only)", expanded=False):
                preset_names = ["Custom"] + [p["region"] for p in rep["presets"]]
                sel_preset = st.selectbox("Region Power Mix", preset_names)
                default_factor = float(cfg["grid_factor_kg_per_kwh"])
                default_region = cfg["region_name"]
                if sel_preset != "Custom":
                    match = next(p for p in rep["presets"] if p["region"] == sel_preset)
                    default_factor = float(match["factor_kg_per_kwh"])
                    default_region = match["region"]

                factor = st.number_input("CO2 per kWh (kg CO2 / kWh)", 0.010, 1.500, default_factor, 0.005, format="%.3f")
                offset = st.slider("Clean / Solar Power Share (%)", 0.0, 100.0, float(cfg["renewable_offset_pct"]), 1.0)
                if st.button("Save CO2 Settings", type="primary"):
                    update_carbon_config(
                        ds_id,
                        {
                            "grid_factor_kg_per_kwh": float(factor),
                            "renewable_offset_pct": float(offset),
                            "accounting_method": cfg["accounting_method"],
                            "region_name": default_region if sel_preset != "Custom" else "Custom Grid Mix",
                            "use_hourly_profile": True,
                        },
                    )
                    st.success("CO2 settings updated.")
                    st.rerun()

        p = get_palette()
        daily = rep["daily_emissions"]
        if daily:
            fig_d = go.Figure()
            fig_d.add_trace(go.Bar(x=[d["date"] for d in daily], y=[d["gross_kg"] for d in daily], name="Before Solar (kg CO2)", marker_color=p["muted"]))
            fig_d.add_trace(go.Scatter(x=[d["date"] for d in daily], y=[d["net_kg"] for d in daily], name="Final CO2 (kg CO2)", line=dict(color=p["green"], width=2.4)))
            st.plotly_chart(style_fig(fig_d, title="Daily CO2 Emissions (kg CO2)", height=340), use_container_width=True)
