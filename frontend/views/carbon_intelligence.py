"""Workspace 8: Carbon Intelligence — Configurable Factors & Scope 2 Audit."""

from __future__ import annotations

import html
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import fetch_carbon, get_cache_version, update_carbon_config
from frontend.components.charts import style_fig
from frontend.components.ui import render_telemetry_strip, render_workspace_header
from frontend.theme import get_palette


def render(dataset: dict) -> None:
    ds_id = int(dataset["id"])
    rep = fetch_carbon(ds_id, get_cache_version())
    cfg = rep["config"]

    render_workspace_header(
        "Carbon Footprint",
        "See how much CO2 your electricity creates and how clean or solar power lowers it.",
        badge_text=f"{cfg['accounting_method']} · {cfg['region_name']}",
        badge_variant="ok",
    )

    render_telemetry_strip(
        [
            {"label": "Final CO2", "value": f"{rep['net_emissions_kg']:,.1f} kg", "sub": f"{rep['net_emissions_tonnes']:.3f} tonnes CO2", "accent": "cyan"},
            {"label": "CO2 Before Clean Power", "value": f"{rep['gross_emissions_kg']:,.1f} kg", "sub": f"Rate: {cfg['grid_factor_kg_per_kwh']:.3f} kg/kWh", "accent": "amber"},
            {"label": "CO2 Saved by Clean Power", "value": f"-{rep['renewable_abated_kg']:,.1f} kg", "sub": f"{cfg['renewable_offset_pct']:.1f}% clean energy", "accent": "green"},
            {"label": "CO2 per Square Meter", "value": f"{rep['intensity_kg_per_sqm']:.2f} kg/m²", "sub": f"Actual rate: {rep['effective_factor_kg_per_kwh']:.4f} kg/kWh", "accent": "teal"},
        ]
    )

    c_cfg, c_chart = st.columns([4, 8], gap="medium")
    with c_cfg:
        st.markdown('<div class="gs-panel"><div class="gs-panel-title">Power Grid & Clean Energy Settings</div>', unsafe_allow_html=True)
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
        method = st.selectbox("Calculation Method", ["Location-Based", "Market-Based"], index=0 if cfg["accounting_method"] == "Location-Based" else 1)
        use_hourly = st.checkbox("Adjust CO2 by Time of Day", value=True)

        if st.button("Save & Recalculate CO2", type="primary", use_container_width=True):
            update_carbon_config(
                ds_id,
                {
                    "grid_factor_kg_per_kwh": float(factor),
                    "renewable_offset_pct": float(offset),
                    "accounting_method": method,
                    "region_name": default_region if sel_preset != "Custom" else "Custom Grid Mix",
                    "use_hourly_profile": use_hourly,
                },
            )
            st.success("CO2 settings saved and updated.")
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with c_chart:
        p = get_palette()
        daily = rep["daily_emissions"]
        if daily:
            fig_d = go.Figure()
            fig_d.add_trace(go.Bar(x=[d["date"] for d in daily], y=[d["gross_kg"] for d in daily], name="Before Solar (kg CO2)", marker_color=p["muted"]))
            fig_d.add_trace(go.Scatter(x=[d["date"] for d in daily], y=[d["net_kg"] for d in daily], name="Final CO2 (kg CO2)", line=dict(color=p["green"], width=2.4)))
            st.plotly_chart(style_fig(fig_d, title="Daily CO2: Before vs. After Clean Power (kg CO2)", height=360), use_container_width=True)

    c_hr, c_zn = st.columns([6, 6], gap="medium")
    with c_hr:
        hr_c = rep["hourly_intensity"]
        if hr_c:
            fig_h = go.Figure(
                go.Scatter(
                    x=[h["label"] for h in hr_c],
                    y=[h["factor_kg_per_kwh"] for h in hr_c],
                    mode="lines+markers",
                    line=dict(color=p["accent"], width=2.2),
                    fill="tozeroy",
                    fillcolor=p["accent_soft"],
                )
            )
            st.plotly_chart(style_fig(fig_h, title="24-Hour Grid CO2 Rate (kg CO2 per kWh)", height=320), use_container_width=True)

    with c_zn:
        ze = rep["zone_emissions"]
        if ze:
            fig_z = px.bar(ze, x="net_kg", y="zone", orientation="h", color="share_pct", color_continuous_scale="Tealgrn", text="share_pct")
            fig_z.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_z = style_fig(fig_z, title="CO2 by Room / Zone (kg CO2)", height=320)
            fig_z.update_layout(hovermode="y")
            st.plotly_chart(fig_z, use_container_width=True)

    st.markdown("### How These CO2 Numbers Are Calculated")
    for f in rep["formulas"]:
        st.markdown(
            f'<div class="gs-formula-row">'
            f'<div class="gs-formula-title">{html.escape(f["metric"])}</div>'
            f'<div class="gs-formula-code">{html.escape(f["formula"])}</div>'
            f'<div class="gs-formula-res">{html.escape(f["result"])}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
