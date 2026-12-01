"""Workspace 4: AI Forecast Lab — Multi-Model Training, Overlay, Parity & SHAP."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.api_client import enqueue_forecast_training, fetch_forecasts, get_cache_version
from frontend.components.charts import (
    build_forecast_figure,
    build_multimodel_overlay_figure,
    build_parity_scatter,
    build_shap_figure,
)
from frontend.components.ui import (
    render_empty_state,
    render_telemetry_strip,
    render_workspace_header,
    wait_for_job_ui,
)


def render(dataset: dict) -> None:
    ds_id = int(dataset["id"])
    fc_view = fetch_forecasts(ds_id, None, get_cache_version())
    active = fc_view.get("active_model")

    render_workspace_header(
        "AI Forecast Lab",
        "Chronological ML training & evaluation: Random Forest, XGBoost, Seasonal ETS, 90% confidence intervals & SHAP.",
        badge_text=f"Active: {active['model_type']} ({active['version_tag']})" if active else "No Model Trained",
        badge_variant="ok" if active else "warn",
    )

    with st.expander("Configure & Launch Background Model Training", expanded=active is None):
        c1, c2, c3 = st.columns(3)
        with c1:
            selected_models = st.multiselect(
                "Model Families",
                options=["RandomForest", "XGBoost", "SeasonalETS"],
                default=["RandomForest", "XGBoost", "SeasonalETS"],
            )
            horizon_h = st.select_slider("Forecast Horizon (Hours)", options=[12, 24, 48, 72, 120, 168], value=48)
        with c2:
            rf_trees = st.slider("Random Forest Trees", 50, 300, 150, 25)
            rf_depth = st.slider("Random Forest Max Depth", 4, 24, 12, 2)
        with c3:
            xgb_trees = st.slider("XGBoost Estimators", 50, 350, 180, 25)
            xgb_lr = st.slider("XGBoost Learning Rate", 0.01, 0.25, 0.06, 0.01)

        if st.button("Train Selected Models (Async Background Job)", type="primary"):
            if not selected_models:
                st.warning("Select at least one model family.")
            else:
                job = enqueue_forecast_training(
                    ds_id,
                    {
                        "model_types": selected_models,
                        "horizon_hours": int(horizon_h),
                        "rf_n_estimators": int(rf_trees),
                        "rf_max_depth": int(rf_depth),
                        "xgb_n_estimators": int(xgb_trees),
                        "xgb_max_depth": 6,
                        "xgb_learning_rate": float(xgb_lr),
                    },
                )
                done = wait_for_job_ui(job["job_id"], label="Training ML & Time-Series Models")
                if done:
                    st.rerun()

    models = fc_view.get("models", [])
    if not models:
        render_empty_state("No Trained Forecast Models", "Use the training panel above to train Random Forest, XGBoost, and Seasonal ETS.")
        return

    model_names = [m["model_type"] for m in models]
    default_idx = model_names.index(active["model_type"]) if active and active["model_type"] in model_names else 0
    inspected_type = st.selectbox("Inspect Model Curve, Parity & SHAP Explanations", model_names, index=default_idx)
    inspected_view = fetch_forecasts(ds_id, inspected_type, get_cache_version())
    m = inspected_view["active_model"]

    render_telemetry_strip(
        [
            {"label": "Test MAE", "value": f"{m['mae']:.3f} kWh", "sub": f"Baseline MAE: {m['baseline_mae']:.3f} kWh", "accent": "cyan"},
            {"label": "Test RMSE", "value": f"{m['rmse']:.3f} kWh", "sub": f"Baseline RMSE: {m['baseline_rmse']:.3f} kWh", "accent": "teal"},
            {"label": "R² Score", "value": f"{m['r2']:.3f}", "sub": f"MAPE: {m['mape']:.2f}%", "accent": "green"},
            {"label": "Gain vs Baseline", "value": f"{m['mae_improvement_pct']:+.1f}%", "sub": f"Horizon: {m['horizon_hours']}h", "accent": "green" if m["mae_improvement_pct"] > 0 else "amber"},
            {"label": "Data Drift Status", "value": m["drift"].get("status", "Healthy"), "sub": f"PSI: {m['drift'].get('psi', 0.0):.3f}", "accent": "green" if m["drift"].get("status") == "Healthy" else "amber"},
        ]
    )

    col_fc, col_shap = st.columns([7, 5], gap="medium")
    with col_fc:
        st.plotly_chart(
            build_forecast_figure(inspected_view["series"], title=f"{m['model_type']} — Test Validation & {m['horizon_hours']}h Horizon"),
            use_container_width=True,
        )
    with col_shap:
        shap_list = m.get("shap_importance", [])
        if shap_list:
            st.plotly_chart(build_shap_figure(shap_list), use_container_width=True)
        else:
            render_empty_state("SHAP Attribution", "Feature importance unavailable for this model run.")

    col_ov, col_par = st.columns([7, 5], gap="medium")
    with col_ov:
        all_curves = inspected_view.get("all_model_curves", {})
        if all_curves:
            st.plotly_chart(build_multimodel_overlay_figure(all_curves), use_container_width=True)
    with col_par:
        st.plotly_chart(build_parity_scatter(inspected_view["series"], m["model_type"]), use_container_width=True)

    st.markdown("### Model Benchmark Comparison")
    comp_df = pd.DataFrame(
        [
            {
                "Model": row["model_type"],
                "Version": row["version_tag"],
                "Active": "Yes" if row["is_active"] else "No",
                "MAE (kWh)": row["mae"],
                "RMSE (kWh)": row["rmse"],
                "R²": row["r2"],
                "MAPE (%)": row["mape"],
                "Baseline MAE": row["baseline_mae"],
                "Gain vs Baseline (%)": row["mae_improvement_pct"],
            }
            for row in models
        ]
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)
