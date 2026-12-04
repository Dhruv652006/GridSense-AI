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
        "Future Predictions",
        "Train AI models on past electricity data to predict upcoming demand and see what affects usage.",
        badge_text=f"Active: {active['model_type']} ({active['version_tag']})" if active else "No Model Trained",
        badge_variant="ok" if active else "warn",
    )

    with st.expander("Train AI Prediction Models", expanded=active is None):
        c1, c2, c3 = st.columns(3)
        with c1:
            selected_models = st.multiselect(
                "Choose AI Models",
                options=["RandomForest", "XGBoost", "SeasonalETS"],
                default=["RandomForest", "XGBoost", "SeasonalETS"],
            )
            horizon_h = st.select_slider("How Far Ahead to Predict (Hours)", options=[12, 24, 48, 72, 120, 168], value=48)
        with c2:
            rf_trees = st.slider("Random Forest Trees", 50, 300, 150, 25)
            rf_depth = st.slider("Random Forest Depth", 4, 24, 12, 2)
        with c3:
            xgb_trees = st.slider("XGBoost Steps", 50, 350, 180, 25)
            xgb_lr = st.slider("XGBoost Learning Speed", 0.01, 0.25, 0.06, 0.01)

        if st.button("Train Selected Models", type="primary"):
            if not selected_models:
                st.warning("Pick at least one AI model.")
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
                done = wait_for_job_ui(job["job_id"], label="Training AI prediction models")
                if done:
                    st.rerun()

    models = fc_view.get("models", [])
    if not models:
        render_empty_state("No Prediction Models Yet", "Open the panel above and click Train Selected Models.")
        return

    model_names = [m["model_type"] for m in models]
    default_idx = model_names.index(active["model_type"]) if active and active["model_type"] in model_names else 0
    inspected_type = st.selectbox("Pick a Model to View", model_names, index=default_idx)
    inspected_view = fetch_forecasts(ds_id, inspected_type, get_cache_version())
    m = inspected_view["active_model"]

    render_telemetry_strip(
        [
            {"label": "Average Error (MAE)", "value": f"{m['mae']:.3f} kWh", "sub": f"Simple avg error: {m['baseline_mae']:.3f} kWh", "accent": "cyan"},
            {"label": "Error Spread (RMSE)", "value": f"{m['rmse']:.3f} kWh", "sub": f"Simple avg spread: {m['baseline_rmse']:.3f} kWh", "accent": "teal"},
            {"label": "Match Score (R²)", "value": f"{m['r2']:.3f}", "sub": f"Avg % off: {m['mape']:.2f}%", "accent": "green"},
            {"label": "Better Than Avg", "value": f"{m['mae_improvement_pct']:+.1f}%", "sub": f"Next {m['horizon_hours']} hours", "accent": "green" if m["mae_improvement_pct"] > 0 else "amber"},
            {"label": "Data Health", "value": m["drift"].get("status", "Healthy"), "sub": f"Change score: {m['drift'].get('psi', 0.0):.3f}", "accent": "green" if m["drift"].get("status") == "Healthy" else "amber"},
        ]
    )

    col_fc, col_shap = st.columns([7, 5], gap="medium")
    with col_fc:
        st.plotly_chart(
            build_forecast_figure(inspected_view["series"], title=f"{m['model_type']} — Past Check & Next {m['horizon_hours']}h Prediction"),
            use_container_width=True,
        )
    with col_shap:
        shap_list = m.get("shap_importance", [])
        if shap_list:
            st.plotly_chart(build_shap_figure(shap_list), use_container_width=True)
        else:
            render_empty_state("What Affects Usage", "Factor chart is not available for this model.")

    col_ov, col_par = st.columns([7, 5], gap="medium")
    with col_ov:
        all_curves = inspected_view.get("all_model_curves", {})
        if all_curves:
            st.plotly_chart(build_multimodel_overlay_figure(all_curves), use_container_width=True)
    with col_par:
        st.plotly_chart(build_parity_scatter(inspected_view["series"], m["model_type"]), use_container_width=True)

    st.markdown("### Model Accuracy Comparison")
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
