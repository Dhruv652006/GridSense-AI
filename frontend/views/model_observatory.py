"""Workspace 9: Model Observatory — Versions, Drift Detection & Job Telemetry."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import enqueue_forecast_training, fetch_observatory, get_cache_version
from frontend.components.charts import style_fig
from frontend.components.ui import (
    render_empty_state,
    render_telemetry_strip,
    render_workspace_header,
    wait_for_job_ui,
)
from frontend.theme import get_palette


def render(dataset: dict) -> None:
    ds_id = int(dataset["id"])
    scope = st.radio("Show Models For", ["Current Building Data", "All Saved Data"], horizontal=True)
    obs = fetch_observatory(ds_id if scope == "Current Building Data" else None, get_cache_version())

    versions = obs["versions"]
    drift_list = obs["drift_summary"]
    jobs = obs["recent_jobs"]

    render_workspace_header(
        "Model Health",
        "Check saved AI prediction models, accuracy over time, and recent background tasks.",
        badge_text=f"{len(versions)} Saved Models",
        badge_variant="info",
    )

    if not versions:
        render_empty_state("No Saved Models Yet", "Click below to train prediction models for this dataset now.")
        if st.button("Train Prediction Models Now", type="primary"):
            job = enqueue_forecast_training(
                ds_id, {"model_types": ["RandomForest", "XGBoost", "SeasonalETS"], "horizon_hours": 48}
            )
            if wait_for_job_ui(job["job_id"], label="Training AI prediction models"):
                st.rerun()
        return

    best_v = min(versions, key=lambda v: v["mae"])
    healthy_cnt = sum(1 for d in drift_list if d["status"] == "Healthy")
    render_telemetry_strip(
        [
            {"label": "Lowest Avg Error", "value": f"{best_v['mae']:.3f} kWh", "sub": f"{best_v['model_type']} ({best_v['version_tag']})", "accent": "green"},
            {"label": "Best Match Score (R²)", "value": f"{max(v['r2'] for v in versions):.3f}", "sub": "Tested on past data", "accent": "cyan"},
            {"label": "Models Working Well", "value": f"{healthy_cnt} / {len(drift_list)}", "sub": "Passed data change checks", "accent": "teal"},
            {"label": "Recent Tasks", "value": f"{len(jobs)}", "sub": "Training & report runs", "accent": "cyan"},
        ]
    )

    c1, c2 = st.columns([6, 6], gap="medium")
    p = get_palette()
    with c1:
        comp = obs["comparisons"][:15]
        fig_m = go.Figure()
        labels = [f"{c['model_type']} ({c['version_tag'][-6:]})" for c in comp]
        fig_m.add_trace(go.Bar(x=labels, y=[c["mae"] for c in comp], name="AI Error (kWh)", marker_color=p["accent"]))
        fig_m.add_trace(go.Bar(x=labels, y=[c["baseline_mae"] for c in comp], name="Simple Avg Error (kWh)", marker_color=p["muted"]))
        fig_m = style_fig(fig_m, title="Model Error vs. Simple Average Error", height=350)
        fig_m.update_layout(barmode="group")
        st.plotly_chart(fig_m, use_container_width=True)

    with c2:
        fig_d = go.Figure(
            go.Bar(
                x=[f"{d['model_type']} ({d['version_tag'][-6:]})" for d in drift_list],
                y=[d["psi"] for d in drift_list],
                marker_color=[p["green"] if d["psi"] <= 0.10 else (p["amber"] if d["psi"] <= 0.25 else p["coral"]) for d in drift_list],
                text=[d["status"] for d in drift_list],
                textposition="outside",
            )
        )
        fig_d.add_hline(y=0.10, line_dash="dot", line_color=p["amber"], annotation_text="Watch (0.10)")
        fig_d.add_hline(y=0.25, line_dash="dot", line_color=p["coral"], annotation_text="Retrain (0.25)")
        st.plotly_chart(style_fig(fig_d, title="Data Change Check (Lower Is Better)", height=350), use_container_width=True)

    st.markdown("### Saved Models & Health Check")
    reg_df = pd.DataFrame(
        [
            {
                "Dataset ID": v["dataset_id"],
                "Model": v["model_type"],
                "Version": v["version_tag"],
                "Active": v["is_active"],
                "MAE": v["mae"],
                "RMSE": v["rmse"],
                "R²": v["r2"],
                "MAPE %": v["mape"],
                "PSI": v["drift"].get("psi", 0.0),
                "KS p-val": v["drift"].get("ks_pvalue", 1.0),
                "Drift Status": v["drift"].get("status", "Healthy"),
            }
            for v in versions
        ]
    )
    st.dataframe(reg_df, use_container_width=True, hide_index=True)

    with st.expander("Background Job Execution History"):
        st.dataframe(pd.DataFrame(jobs), use_container_width=True, hide_index=True)
