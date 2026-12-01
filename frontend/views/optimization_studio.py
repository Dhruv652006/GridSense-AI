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
        "Optimization Studio",
        "SciPy HiGHS linear optimization for peak shaving, TOU tariff arbitrage, BESS dispatch & HVAC scheduling.",
        badge_text=f"Solver: {latest['solver_status']}" if latest else "Ready to Solve",
        badge_variant="ok" if latest else "info",
    )

    col_cfg, col_res = st.columns([4, 8], gap="medium")
    with col_cfg:
        st.markdown('<div class="gs-panel"><div class="gs-panel-title">Constraint & Tariff Parameters</div>', unsafe_allow_html=True)
        peak_rate = st.number_input("Peak Tariff (14:00–20:00, $/kWh)", 0.05, 1.00, 0.22, 0.01)
        mid_rate = st.number_input("Mid Tariff ($/kWh)", 0.04, 0.80, 0.14, 0.01)
        off_rate = st.number_input("Off-Peak Tariff (22:00–06:00, $/kWh)", 0.02, 0.50, 0.08, 0.01)
        demand_chg = st.number_input("Peak Demand Charge ($/kW-mo)", 0.0, 60.0, 15.0, 1.0)
        bess_cap = st.slider("Battery Storage Capacity (kWh)", 0, 800, 220, 20)
        bess_kw = st.slider("Battery Max Power (kW)", 0, 250, 65, 5)
        shift_pct = st.slider("Shiftable Flexible Load (%)", 0, 40, 18, 2)
        hvac_pct = st.slider("Max Peak HVAC Setback Trim (%)", 0, 25, 12, 1)
        use_cap = st.checkbox("Enforce Hard Peak Cap (kW)", value=False)
        peak_cap = st.number_input("Target Peak Cap (kW)", 20.0, 2000.0, 135.0, 5.0) if use_cap else None

        if st.button("Solve Optimal Schedule (Async)", type="primary", use_container_width=True):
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
            done = wait_for_job_ui(job["job_id"], label="Running HiGHS Optimization Solver")
            if done:
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with col_res:
        if latest is None:
            render_empty_state("No Optimization Run Yet", "Configure tariff & BESS constraints on the left and click Solve Optimal Schedule.")
            return

        render_telemetry_strip(
            [
                {"label": "Daily Cost Savings", "value": f"${latest['cost_savings_usd']:.2f}", "sub": f"{latest['cost_savings_pct']:.1f}% vs baseline (${latest['baseline_cost_usd']:.2f})", "accent": "green"},
                {"label": "Peak Demand Reduction", "value": f"-{latest['peak_reduction_kw']:.2f} kW", "sub": f"{latest['baseline_peak_kw']:.1f} → {latest['optimized_peak_kw']:.1f} kW", "accent": "cyan"},
                {"label": "Energy Saved", "value": f"{latest['total_savings_kwh']:.1f} kWh/d", "sub": "From comfort-bounded setback", "accent": "teal"},
                {"label": "Carbon Abatement", "value": f"{latest['carbon_saved_kg']:.1f} kg/d", "sub": "CO2e avoided via dispatch", "accent": "green"},
            ]
        )

        st.plotly_chart(build_optimization_figure(latest["schedule"]), use_container_width=True)

        c_wf, c_act = st.columns([5, 7], gap="medium")
        with c_wf:
            st.plotly_chart(build_cost_waterfall(latest), use_container_width=True)
        with c_act:
            st.markdown('<div class="gs-panel"><div class="gs-panel-title">Recommended Control Actions</div>', unsafe_allow_html=True)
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

        with st.expander("Inspect Hourly Dispatch Schedule Table"):
            st.dataframe(pd.DataFrame(latest["schedule"]), use_container_width=True, hide_index=True)
