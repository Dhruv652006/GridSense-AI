"""Workspace 3: Energy Analytics — Temporal Profiles, 3D Surface, Heatmaps & Zone EUI."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import fetch_analytics, get_cache_version
from frontend.components.charts import (
    build_3d_load_surface,
    build_heatmap_figure,
    build_ldc_figure,
    style_fig,
)
from frontend.components.ui import render_empty_state, render_telemetry_strip, render_workspace_header
from frontend.theme import get_palette


def render(dataset: dict) -> None:
    ds_id = int(dataset["id"])
    an = fetch_analytics(ds_id, get_cache_version())
    pc = an["period_comparison"]

    render_workspace_header(
        "Energy Analytics",
        "Granular temporal trends, 3D demand terrain, load duration curves & zone/equipment EUI benchmarks.",
        badge_text=f"Period Delta: {pc['half_delta_pct']:+.1f}%",
        badge_variant="info",
    )

    render_telemetry_strip(
        [
            {"label": "Weekday Avg Load", "value": f"{pc['weekday_avg_kw']:.2f} kW", "sub": "Mon–Fri operational mean", "accent": "cyan"},
            {"label": "Weekend Avg Load", "value": f"{pc['weekend_avg_kw']:.2f} kW", "sub": f"{pc['weekend_to_weekday_ratio_pct']:.1f}% of weekday load", "accent": "teal"},
            {"label": "First Half Energy", "value": f"{pc['first_half_kwh']:,.0f} kWh", "sub": "Baseline monitoring half", "accent": "green"},
            {"label": "Recent Half Energy", "value": f"{pc['second_half_kwh']:,.0f} kWh", "sub": f"{pc['half_delta_pct']:+.1f}% vs prior half", "accent": "amber" if pc["half_delta_pct"] > 5 else "green"},
        ]
    )

    tab_temp, tab_zones, tab_peak = st.tabs(["Temporal & 3D Terrain", "Zone & Equipment Benchmarks", "Peak & Load Duration"])

    with tab_temp:
        p = get_palette()
        gran = st.radio("Aggregation Granularity", ["Hourly Profile", "Daily Trend", "Weekly Trend", "Monthly Trend"], horizontal=True)
        if gran == "Hourly Profile":
            hp = an["hourly_profile"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[r["label"] for r in hp], y=[r["peak_kw"] for r in hp], name="Peak kW", line=dict(color=p["amber"], dash="dot")))
            fig.add_trace(go.Scatter(x=[r["label"] for r in hp], y=[r["avg_kw"] for r in hp], name="Average kW", line=dict(color=p["accent"], width=2.6), fill="tozeroy", fillcolor=p["accent_soft"]))
            fig.add_trace(go.Scatter(x=[r["label"] for r in hp], y=[r["min_kw"] for r in hp], name="Min kW", line=dict(color=p["green"], width=1.4)))
            st.plotly_chart(style_fig(fig, title="24-Hour Diurnal Load Envelope (kW)", height=365), use_container_width=True)
        elif gran == "Daily Trend":
            d = an["daily_series"]
            fig = go.Figure(go.Bar(x=[r["date"] for r in d], y=[r["total_kwh"] for r in d], marker_color=p["teal"], name="Daily kWh"))
            st.plotly_chart(style_fig(fig, title="Daily Total Electricity Consumption (kWh)", height=365), use_container_width=True)
        elif gran == "Weekly Trend":
            w = an["weekly_series"]
            fig = go.Figure(go.Bar(x=[r["week"] for r in w], y=[r["total_kwh"] for r in w], marker_color=p["accent"], name="Weekly kWh"))
            st.plotly_chart(style_fig(fig, title="Weekly Electricity Consumption (kWh)", height=365), use_container_width=True)
        else:
            m = an["monthly_series"]
            fig = go.Figure(go.Bar(x=[r["month"] for r in m], y=[r["total_kwh"] for r in m], marker_color=p["green"], name="Monthly kWh"))
            st.plotly_chart(style_fig(fig, title="Monthly Electricity Consumption (kWh)", height=365), use_container_width=True)

        c_hm, c_3d = st.columns(2, gap="medium")
        with c_hm:
            st.plotly_chart(build_heatmap_figure(an["heatmap"]), use_container_width=True)
        with c_3d:
            st.plotly_chart(build_3d_load_surface(an["heatmap"]), use_container_width=True)

    with tab_zones:
        z_data = an["zone_comparison"]
        e_data = an["equipment_comparison"]
        if not z_data and not e_data:
            render_empty_state("Single-Meter Dataset", "Upload a dataset with 'building_zone' and 'equipment' columns to unlock sub-meter comparisons.")
        else:
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                if z_data:
                    df_z = pd.DataFrame(z_data)
                    fig_z = px.bar(df_z, x="total_kwh", y="zone", orientation="h", color="eui_kwh_per_sqm", color_continuous_scale="Tealgrn", text="share_pct")
                    fig_z.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                    fig_z = style_fig(fig_z, title="Zone Consumption & Energy Use Intensity (kWh/m²)", height=390)
                    fig_z.update_layout(hovermode="y")
                    st.plotly_chart(fig_z, use_container_width=True)
                    st.dataframe(df_z, use_container_width=True, hide_index=True)
            with c2:
                if e_data:
                    df_e = pd.DataFrame(e_data)
                    fig_e = px.pie(df_e.head(10), values="total_kwh", names="equipment", hole=0.52, color_discrete_sequence=px.colors.sequential.Tealgrn)
                    fig_e = style_fig(fig_e, title="Equipment End-Use Share (%)", height=390)
                    fig_e.update_layout(hovermode="closest")
                    st.plotly_chart(fig_e, use_container_width=True)
                    st.dataframe(df_e, use_container_width=True, hide_index=True)

    with tab_peak:
        c_ldc, c_pk = st.columns([7, 5], gap="medium")
        with c_ldc:
            st.plotly_chart(build_ldc_figure(an["load_duration_curve"]), use_container_width=True)
        with c_pk:
            p = get_palette()
            hp = sorted(an["hourly_profile"], key=lambda r: r["peak_kw"], reverse=True)[:8]
            fig_pk = go.Figure(
                go.Bar(
                    x=[r["label"] for r in hp],
                    y=[r["peak_kw"] for r in hp],
                    marker_color=p["amber"],
                    text=[f"{r['peak_kw']:.1f}" for r in hp],
                    textposition="outside",
                )
            )
            st.plotly_chart(style_fig(fig_pk, title="Top 8 Peak Demand Hours (kW)", height=340), use_container_width=True)
