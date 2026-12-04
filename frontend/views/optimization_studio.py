"""Workspace 6: Optimization Studio — Constraint-Based MILP Scheduling & Waterfall."""

from __future__ import annotations

import html
import pandas as pd
import streamlit as st

from frontend.api_client import enqueue_optimization, fetch_latest_optimization
from frontend.components.charts import build_cost_waterfall, build_optimization_figure
from frontend.components.ui import (
    render_empty_state,
    render_telemetry_strip,
    render_workspace_header,
    wait_for_job_ui,
)


def render(dataset: dict) -> None:
    ds_id = int(dataset["id"])
    latest = fetch_latest_optimization(ds_id)

    render_workspace_header(
        "Save Power & Money",
        "Create a smart daily plan to cut peak electricity bills, shift flexible tasks, and use battery storage.",
        badge_text=f"Plan: {latest['solver_status']}" if latest else "Ready",
        badge_variant="ok" if latest else "info",
    )

    col_cfg, col_res = st.columns([4, 8], gap="medium")
    with col_cfg:
        st.markdown('<div class="gs-panel"><div class="gs-panel-title">Electricity Prices & Battery Settings</div>', unsafe_allow_html=True)
        peak_rate = st.number_input("Peak Hour Price (2 PM–8 PM, $/kWh)", 0.05, 1.00, 0.22, 0.01)
        mid_rate = st.number_input("Normal Hour Price ($/kWh)", 0.04, 0.80, 0.14, 0.01)
        off_rate = st.number_input("Night Price (10 PM–6 AM, $/kWh)", 0.02, 0.50, 0.08, 0.01)
        demand_chg = st.number_input("Peak Power Fee ($/kW-mo)", 0.0, 60.0, 15.0, 1.0)
        bess_cap = st.slider("Battery Size (kWh)", 0, 800, 220, 20)
        bess_kw = st.slider("Battery Max Speed (kW)", 0, 250, 65, 5)
        shift_pct = st.slider("Flexible Tasks You Can Move (%)", 0, 40, 18, 2)
        hvac_pct = st.slider("Max Peak AC Reduction (%)", 0, 25, 12, 1)
        use_cap = st.checkbox("Set Maximum Power Limit (kW)", value=False)
        peak_cap = st.number_input("Max Power Limit (kW)", 20.0, 2000.0, 135.0, 5.0) if use_cap else None

        if st.button("Calculate Best Power Plan", type="primary", use_container_width=True):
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
            done = wait_for_job_ui(job["job_id"], label="Calculating best power plan")
            if done:
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with col_res:
        if latest is None:
            render_empty_state("No Savings Plan Yet", "Set your prices and battery size on the left, then click Calculate Best Power Plan.")
            return

        render_telemetry_strip(
            [
                {"label": "Daily Money Saved", "value": f"${latest['cost_savings_usd']:.2f}", "sub": f"{latest['cost_savings_pct']:.1f}% less than ${latest['baseline_cost_usd']:.2f}", "accent": "green"},
                {"label": "Peak Power Cut", "value": f"-{latest['peak_reduction_kw']:.2f} kW", "sub": f"{latest['baseline_peak_kw']:.1f} → {latest['optimized_peak_kw']:.1f} kW", "accent": "cyan"},
                {"label": "Energy Saved", "value": f"{latest['total_savings_kwh']:.1f} kWh/d", "sub": "From smart AC settings", "accent": "teal"},
                {"label": "CO2 Saved", "value": f"{latest['carbon_saved_kg']:.1f} kg/d", "sub": "Pollution avoided per day", "accent": "green"},
            ]
        )

        st.plotly_chart(build_optimization_figure(latest["schedule"]), use_container_width=True)

        c_wf, c_act = st.columns([5, 7], gap="medium")
        with c_wf:
            st.plotly_chart(build_cost_waterfall(latest), use_container_width=True)
        with c_act:
            st.markdown('<div class="gs-panel"><div class="gs-panel-title">Simple Steps to Save Power</div>', unsafe_allow_html=True)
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

        with st.expander("View Hour-by-Hour Plan Table"):
            st.dataframe(pd.DataFrame(latest["schedule"]), use_container_width=True, hide_index=True)
