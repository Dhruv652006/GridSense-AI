"""GridSense AI – Smart Energy Digital Twin with Predictive Optimization (Streamlit App)."""

from __future__ import annotations

import html
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from database.database import (
    delete_dataset,
    list_datasets,
    load_dataset_bundle,
    save_anomalies,
    save_forecasts,
    save_recommendations,
)
from modules.anomaly_detection import detect_anomalies
from modules.data_loader import (
    DataValidationError,
    generate_simulated_data,
    load_sample_dataset,
    validate_and_load_csv,
)
from modules.digital_twin import build_digital_twin_state
from modules.forecasting import ForecastingError, train_and_forecast
from modules.optimization import generate_recommendations
from modules.reporting import dataframe_to_csv_bytes, generate_markdown_report
from utils.helpers import (
    ASSETS_DIR,
    apply_plotly_theme,
    format_kw,
    format_kwh,
    render_kpi_card,
    render_status_badge,
)
from utils.pipeline import ensure_active_dataset, run_full_pipeline


st.set_page_config(
    page_title="GridSense AI | Smart Energy Digital Twin",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_css() -> None:
    css_path = ASSETS_DIR / "custom_styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def _init_session_state() -> None:
    if "active_bundle" not in st.session_state:
        try:
            st.session_state["active_bundle"] = ensure_active_dataset()
        except Exception as exc:
            st.session_state["active_bundle"] = None
            st.session_state["startup_error"] = str(exc)


def _refresh_bundle(dataset_id: int) -> None:
    bundle = load_dataset_bundle(dataset_id)
    if bundle is not None:
        bundle["twin_state"] = build_digital_twin_state(
            readings_df=bundle["readings_df"],
            building_series_df=bundle["building_series_df"],
            anomalies_df=bundle["anomalies_df"],
            interval_hours=float(bundle["meta"]["interval_hours"]),
        )
        st.session_state["active_bundle"] = bundle


def _extract_forecast_metrics(forecasts_df: pd.DataFrame) -> Dict[str, Any]:
    if forecasts_df is None or forecasts_df.empty:
        return {}
    first = forecasts_df.iloc[0]
    future_part = forecasts_df[forecasts_df["is_future"] == 1]
    test_part = forecasts_df[forecasts_df["is_future"] == 0]
    mae = float(first["mae"]) if pd.notna(first["mae"]) else 0.0
    base_mae = float(first["baseline_mae"]) if pd.notna(first["baseline_mae"]) else 0.0
    imp = ((base_mae - mae) / base_mae * 100.0) if base_mae > 0 else 0.0
    return {
        "mae": round(mae, 3),
        "rmse": round(float(first["rmse"]) if pd.notna(first["rmse"]) else 0.0, 3),
        "baseline_mae": round(base_mae, 3),
        "baseline_rmse": round(float(first["baseline_rmse"]) if pd.notna(first["baseline_rmse"]) else 0.0, 3),
        "mae_improvement_pct": round(imp, 1),
        "horizon_hours": int(first["horizon_hours"]) if pd.notna(first["horizon_hours"]) else 24,
        "test_samples": int(len(test_part)),
        "future_total_kwh": round(float(future_part["predicted_kwh"].sum()), 2) if not future_part.empty else 0.0,
        "future_avg_kwh": round(float(future_part["predicted_kwh"].mean()), 2) if not future_part.empty else 0.0,
        "future_peak_kwh": round(float(future_part["predicted_kwh"].max()), 2) if not future_part.empty else 0.0,
    }


def _render_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="gs-header">'
        f'<div class="gs-header-title">{html.escape(title)}</div>'
        f'<div class="gs-header-subtitle">{html.escape(subtitle)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def page_dashboard(bundle: Dict[str, Any]) -> None:
    _render_header(
        "GridSense AI – Energy Management Dashboard",
        "Real-time analytical overview of building energy consumption, ML forecasts, anomalies, and savings.",
    )
    meta = bundle["meta"]
    series = bundle["building_series_df"]
    forecasts_df = bundle["forecasts_df"]
    anomalies_df = bundle["anomalies_df"]
    recommendations = bundle["recommendations"]
    twin = bundle["twin_state"]
    f_metrics = _extract_forecast_metrics(forecasts_df)

    total_savings = sum(float(r.get("estimated_savings_kwh", 0.0)) for r in recommendations)
    pred_future_kwh = f_metrics.get("future_total_kwh", 0.0)
    horizon_h = f_metrics.get("horizon_hours", 24)

    # Top KPI Row
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        st.markdown(
            render_kpi_card(
                "Total Consumption",
                format_kwh(twin["total_kwh"], 1),
                f"{meta['unique_timestamps']} intervals",
                "teal",
            ),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            render_kpi_card(
                "Average Load",
                format_kwh(twin["mean_kwh"], 2),
                f"Avg power: {format_kw(twin['mean_kw'], 2)}",
                "emerald",
            ),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            render_kpi_card(
                "Peak Demand",
                format_kw(twin["peak_kw"], 2),
                f"Peak interval: {format_kwh(twin['peak_kwh'], 2)}",
                "amber",
            ),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            render_kpi_card(
                f"Predicted ({horizon_h}h)",
                format_kwh(pred_future_kwh, 1) if f_metrics else "N/A",
                f"MAE: {f_metrics.get('mae', 0):.2f} kWh" if f_metrics else "Train model first",
                "teal",
            ),
            unsafe_allow_html=True,
        )
    with c5:
        anom_count = len(anomalies_df) if anomalies_df is not None else 0
        st.markdown(
            render_kpi_card(
                "Unusuality Detected",
                str(anom_count),
                f"{(anom_count / max(1, len(series)) * 100):.1f}% of intervals",
                "rose" if anom_count > 0 else "emerald",
            ),
            unsafe_allow_html=True,
        )
    with c6:
        st.markdown(
            render_kpi_card(
                "Est. Potential Savings",
                format_kwh(total_savings, 1),
                f"{len(recommendations)} data-backed actions",
                "emerald",
            ),
            unsafe_allow_html=True,
        )

    # Row 2: Historical Consumption with Anomalies + Actual vs Predicted
    col_left, col_right = st.columns(2)
    with col_left:
        fig_hist = go.Figure()
        fig_hist.add_trace(
            go.Scatter(
                x=series["timestamp"],
                y=series["energy_consumption"],
                mode="lines",
                name="Consumption (kWh)",
                line=dict(color="#14B8A6", width=1.8),
            )
        )
        if anomalies_df is not None and not anomalies_df.empty:
            fig_hist.add_trace(
                go.Scatter(
                    x=anomalies_df["timestamp"],
                    y=anomalies_df["actual_kwh"],
                    mode="markers",
                    name="Detected Anomalies",
                    marker=dict(color="#F43F5E", size=8, symbol="diamond"),
                )
            )
        apply_plotly_theme(fig_hist, "Historical Electricity Consumption & Anomalies", height=380)
        fig_hist.update_yaxes(title_text="Energy (kWh)")
        st.plotly_chart(fig_hist, width="stretch")

    with col_right:
        if forecasts_df is not None and not forecasts_df.empty:
            test_part = forecasts_df[forecasts_df["is_future"] == 0]
            future_part = forecasts_df[forecasts_df["is_future"] == 1]
            fig_fc = go.Figure()
            if not test_part.empty:
                fig_fc.add_trace(
                    go.Scatter(
                        x=test_part["timestamp"],
                        y=test_part["actual_kwh"],
                        mode="lines",
                        name="Actual (Test Set)",
                        line=dict(color="#CBD5E1", width=1.8),
                    )
                )
                fig_fc.add_trace(
                    go.Scatter(
                        x=test_part["timestamp"],
                        y=test_part["predicted_kwh"],
                        mode="lines",
                        name="RF Predicted (Test)",
                        line=dict(color="#14B8A6", width=2),
                    )
                )
            if not future_part.empty:
                fig_fc.add_trace(
                    go.Scatter(
                        x=future_part["timestamp"],
                        y=future_part["predicted_kwh"],
                        mode="lines+markers",
                        name=f"Future Forecast ({horizon_h}h)",
                        line=dict(color="#10B981", width=2.2, dash="dot"),
                        marker=dict(size=4),
                    )
                )
            apply_plotly_theme(fig_fc, "Actual vs Predicted & Future Demand Forecast", height=380)
            fig_fc.update_yaxes(title_text="Energy (kWh)")
            st.plotly_chart(fig_fc, width="stretch")
        else:
            st.info("Forecast chart unavailable: dataset needs at least 25 valid intervals after lag creation.")

    # Row 3: Daily / Weekly / Monthly & Consumption Trends
    st.subheader("Consumption Breakdown & Trends")
    tab_daily, tab_weekly, tab_monthly, tab_hourly = st.tabs(
        ["Daily Analysis", "Weekly Analysis", "Monthly Analysis", "24-Hour Load Trend"]
    )

    with tab_daily:
        daily_df = twin["daily_df"]
        fig_d = px.bar(
            daily_df,
            x="date",
            y="total_kwh",
            color_discrete_sequence=["#14B8A6"],
            labels={"date": "Date", "total_kwh": "Daily Consumption (kWh)"},
        )
        apply_plotly_theme(fig_d, "Daily Electricity Consumption (kWh)", height=340)
        st.plotly_chart(fig_d, width="stretch")

    with tab_weekly:
        weekly_df = twin["weekly_df"]
        fig_w = px.bar(
            weekly_df,
            x="timestamp",
            y="total_kwh",
            color_discrete_sequence=["#10B981"],
            labels={"timestamp": "Week Ending", "total_kwh": "Weekly Consumption (kWh)"},
        )
        apply_plotly_theme(fig_w, "Weekly Electricity Consumption (kWh)", height=340)
        st.plotly_chart(fig_w, width="stretch")

    with tab_monthly:
        monthly_df = twin["monthly_df"]
        fig_m = px.bar(
            monthly_df,
            x="month_label",
            y="total_kwh",
            color_discrete_sequence=["#0EA5E9"],
            labels={"month_label": "Month", "total_kwh": "Monthly Consumption (kWh)"},
        )
        apply_plotly_theme(fig_m, "Monthly Electricity Consumption (kWh)", height=340)
        st.plotly_chart(fig_m, width="stretch")

    with tab_hourly:
        hourly_df = twin["hourly_profile"]
        fig_hr = go.Figure()
        fig_hr.add_trace(
            go.Scatter(
                x=hourly_df["hour"],
                y=hourly_df["avg_kw"],
                mode="lines+markers",
                name="Average Power (kW)",
                line=dict(color="#14B8A6", width=2.4),
                fill="tozeroy",
                fillcolor="rgba(20, 184, 166, 0.15)",
            )
        )
        fig_hr.add_trace(
            go.Scatter(
                x=hourly_df["hour"],
                y=hourly_df["peak_kw"],
                mode="lines",
                name="Peak Power (kW)",
                line=dict(color="#F59E0B", width=1.6, dash="dash"),
            )
        )
        apply_plotly_theme(fig_hr, "Average vs Peak 24-Hour Power Profile (kW)", height=340)
        fig_hr.update_xaxes(title_text="Hour of Day (0–23)", dtick=2)
        fig_hr.update_yaxes(title_text="Power (kW)")
        st.plotly_chart(fig_hr, width="stretch")

    # Row 4: Model Performance Snapshot + Recent Anomalies & Recommendations
    col_anom, col_rec = st.columns(2)
    with col_anom:
        st.subheader("Recent Anomaly Alerts")
        if anomalies_df is not None and not anomalies_df.empty:
            recent_anom = anomalies_df.sort_values("timestamp", ascending=False).head(5)
            display_anom = recent_anom[
                ["timestamp", "actual_kwh", "expected_max_kwh", "status", "severity"]
            ].rename(
                columns={
                    "timestamp": "Timestamp",
                    "actual_kwh": "Actual (kWh)",
                    "expected_max_kwh": "Expected Max (kWh)",
                    "status": "Status",
                    "severity": "Severity",
                }
            )
            st.dataframe(display_anom, width="stretch", hide_index=True)
        else:
            st.success("No anomalies detected in the current dataset.")

    with col_rec:
        st.subheader("Top Energy-Saving Recommendations")
        if recommendations:
            for rec in recommendations[:3]:
                st.markdown(
                    f'<div class="gs-card">'
                    f'<div class="gs-card-title">{html.escape(rec["title"])}</div>'
                    f'<div class="gs-card-meta">{html.escape(rec["priority"])} Priority · '
                    f'{html.escape(rec["category"])} · Est. {float(rec["estimated_savings_kwh"]):,.1f} kWh</div>'
                    f'<div class="gs-card-body">{html.escape(rec["description"])}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.info("No recommendations available yet.")


def page_data_management(bundle: Dict[str, Any]) -> None:
    _render_header(
        "Data Collection & Preprocessing",
        "Upload custom CSV datasets, load the bundled sample dataset, generate simulated readings, and inspect cleaning results.",
    )

    tab_upload, tab_sample, tab_sim, tab_history = st.tabs(
        ["Upload CSV", "Sample Dataset", "Simulate Readings", "Saved Datasets (SQLite)"]
    )

    with tab_upload:
        st.markdown(
            "Upload a CSV containing required columns `timestamp` and `energy_consumption` (kWh), "
            "plus optional `building_zone` and `equipment` columns."
        )
        uploaded_file = st.file_uploader("Choose an electricity dataset CSV", type=["csv"])
        if uploaded_file is not None:
            if st.button("Process & Activate Uploaded CSV", type="primary"):
                try:
                    raw_df, val_info = validate_and_load_csv(uploaded_file, source_name=uploaded_file.name)
                    with st.spinner("Cleaning data, updating Digital Twin, and training ML models..."):
                        new_bundle = run_full_pipeline(
                            raw_df=raw_df,
                            dataset_name=uploaded_file.name,
                            source_type="csv_upload",
                        )
                    st.session_state["active_bundle"] = new_bundle
                    st.success(
                        f"Loaded '{uploaded_file.name}' ({val_info['raw_rows']} raw rows) and updated Digital Twin!"
                    )
                    st.rerun()
                except DataValidationError as exc:
                    st.error(f"Validation Error: {exc}")
                except Exception as exc:
                    st.error(f"Processing failed: {exc}")

    with tab_sample:
        st.markdown(
            "Load the built-in 60-day multi-zone campus building electricity dataset (`sample_energy_data.csv`) "
            "to test all Digital Twin, ML Forecasting, Anomaly Detection, and Optimization features immediately."
        )
        if st.button("Load & Reset Sample Dataset", type="primary"):
            try:
                raw_df, _ = load_sample_dataset()
                with st.spinner("Running full pipeline on sample dataset..."):
                    new_bundle = run_full_pipeline(
                        raw_df=raw_df,
                        dataset_name="sample_energy_data.csv",
                        source_type="sample",
                    )
                st.session_state["active_bundle"] = new_bundle
                st.success("Sample dataset loaded and Digital Twin updated!")
                st.rerun()
            except Exception as exc:
                st.error(f"Failed to load sample dataset: {exc}")

    with tab_sim:
        st.markdown("Generate realistic synthetic electricity consumption readings with configurable patterns and anomalies.")
        c1, c2, c3 = st.columns(3)
        with c1:
            sim_days = st.slider("Duration (days)", min_value=10, max_value=90, value=30, step=5)
            sim_interval = st.selectbox("Interval (minutes)", options=[60, 30, 15], index=0)
        with c2:
            sim_base_kw = st.number_input("Base Building Power (kW)", min_value=10.0, max_value=500.0, value=42.0, step=2.0)
            sim_anom_rate = st.slider("Injected Anomaly Rate", min_value=0.01, max_value=0.08, value=0.03, step=0.01)
        with c3:
            sim_zones = st.checkbox("Include Building Zones & Equipment", value=True)
            sim_seed = st.number_input("Random Seed", min_value=1, max_value=9999, value=42, step=1)

        if st.button("Generate & Activate Simulated Data", type="primary"):
            try:
                raw_df, info = generate_simulated_data(
                    days=int(sim_days),
                    interval_minutes=int(sim_interval),
                    base_load_kw=float(sim_base_kw),
                    include_zones=bool(sim_zones),
                    anomaly_rate=float(sim_anom_rate),
                    seed=int(sim_seed),
                )
                with st.spinner("Simulating readings and updating Digital Twin..."):
                    new_bundle = run_full_pipeline(
                        raw_df=raw_df,
                        dataset_name=info["source_name"],
                        source_type="simulated",
                    )
                st.session_state["active_bundle"] = new_bundle
                st.success(f"Generated {len(raw_df):,} simulated readings and updated all modules!")
                st.rerun()
            except Exception as exc:
                st.error(f"Simulation failed: {exc}")

    with tab_history:
        datasets = list_datasets()
        if datasets:
            ds_df = pd.DataFrame(
                [
                    {
                        "ID": d["id"],
                        "Name": d["name"],
                        "Source": d["source_type"],
                        "Uploaded At": d["uploaded_at"],
                        "Raw Rows": d["raw_rows"],
                        "Cleaned Rows": d["cleaned_rows"],
                        "Interval (h)": d["interval_hours"],
                    }
                    for d in datasets
                ]
            )
            st.dataframe(ds_df, width="stretch", hide_index=True)
            col_sel, col_act1, col_act2 = st.columns([2, 1, 1])
            with col_sel:
                selected_id = st.selectbox(
                    "Select Dataset ID",
                    options=[d["id"] for d in datasets],
                    format_func=lambda x: f"ID {x}: {next(d['name'] for d in datasets if d['id'] == x)}",
                )
            with col_act1:
                if st.button("Activate Selected"):
                    _refresh_bundle(int(selected_id))
                    st.success(f"Activated dataset ID {selected_id}.")
                    st.rerun()
            with col_act2:
                if len(datasets) > 1 and st.button("Delete Selected"):
                    delete_dataset(int(selected_id))
                    new_bundle = ensure_active_dataset()
                    st.session_state["active_bundle"] = new_bundle
                    st.warning(f"Deleted dataset ID {selected_id}.")
                    st.rerun()
        else:
            st.info("No datasets stored in SQLite yet.")

    # Preprocessing summary for the active dataset
    st.divider()
    st.subheader("Active Dataset Preprocessing & Feature Engineering Summary")
    meta = bundle["meta"]
    summary = meta["summary"]
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Raw Rows", f"{summary.get('raw_rows', 0):,}")
    m2.metric("Cleaned Rows", f"{summary.get('cleaned_rows', 0):,}")
    m3.metric("Duplicates Removed", f"{summary.get('duplicates_removed', 0):,}")
    m4.metric("Missing/Invalid Dropped", f"{summary.get('missing_values_removed', 0) + summary.get('negative_or_zero_removed', 0) + summary.get('invalid_timestamps_removed', 0):,}")
    m5.metric("Interpolated Gaps", f"{summary.get('interpolated_gaps', 0):,}")
    m6.metric("Sampling Interval", f"{summary.get('interval_hours', 1.0)} h")

    st.caption(
        f"Active Dataset: **{meta['name']}** (`{meta['source_type']}`) · "
        f"Range: {summary.get('start_ts')} to {summary.get('end_ts')} · "
        f"Zones: {'Yes' if meta['has_zone'] else 'No'} · Equipment: {'Yes' if meta['has_equipment'] else 'No'}"
    )
    st.dataframe(bundle["building_series_df"].head(20), width="stretch", hide_index=True)


def page_digital_twin(bundle: Dict[str, Any]) -> None:
    _render_header(
        "Software-Based Building Energy Digital Twin",
        "Analytical state representation of building electricity behavior updated dynamically from dataset readings.",
    )
    st.info(
        "Digital Twin Scope: This is a software-based analytical Digital Twin built from historical, uploaded CSV, "
        "or simulated readings stored in SQLite. It does not claim live physical IoT smart-meter hardware."
    )

    twin = bundle["twin_state"]
    meta = bundle["meta"]

    # Status header
    badge_html = render_status_badge(twin["building_status"])
    st.markdown(
        f'<div class="gs-card">'
        f'<div class="gs-card-title">Current Building Energy Status: {badge_html}</div>'
        f'<div class="gs-card-body">Latest reading at <b>{twin["latest_timestamp"]}</b>: '
        f'<b>{format_kwh(twin["latest_kwh"], 2)}</b> ({format_kw(twin["latest_kw"], 2)}), '
        f'which is <b>{twin["delta_vs_avg_pct"]:+.1f}%</b> vs historical mean. '
        f'Recent window trend: <b>{twin["trend_label"]} ({twin["trend_pct"]:+.1f}%)</b> · '
        f'Building Load Factor: <b>{twin["load_factor_pct"]:.1f}%</b>.</div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latest Reading (Energy)", format_kwh(twin["latest_kwh"], 2), f"{twin['delta_vs_avg_pct']:+.1f}% vs avg")
    c2.metric("Latest Power Demand", format_kw(twin["latest_kw"], 2))
    c3.metric("Historical Peak Demand", format_kw(twin["peak_kw"], 2))
    c4.metric("Load Factor", f"{twin['load_factor_pct']:.1f}%")

    col_a, col_b = st.columns(2)
    with col_a:
        hourly_df = twin["hourly_profile"]
        fig_h = go.Figure()
        fig_h.add_trace(
            go.Bar(
                x=hourly_df["hour"],
                y=hourly_df["avg_kw"],
                name="Avg Power (kW)",
                marker_color="#14B8A6",
            )
        )
        apply_plotly_theme(fig_h, "Digital Twin 24-Hour Load Signature (kW)", height=350)
        fig_h.update_xaxes(title_text="Hour of Day", dtick=2)
        fig_h.update_yaxes(title_text="Average Power (kW)")
        st.plotly_chart(fig_h, width="stretch")

    with col_b:
        day_df = twin["day_type_df"]
        fig_dt = px.bar(
            day_df,
            x="day_type",
            y="avg_kw",
            color="day_type",
            color_discrete_map={"Weekday": "#14B8A6", "Weekend": "#10B981"},
            labels={"day_type": "Day Type", "avg_kw": "Average Power (kW)"},
        )
        apply_plotly_theme(fig_dt, "Weekday vs Weekend Power Demand (kW)", height=350)
        st.plotly_chart(fig_dt, width="stretch")

    # Zone & Equipment breakdowns
    col_z, col_e = st.columns(2)
    with col_z:
        st.subheader("Zone-Wise Consumption")
        zone_df = twin["zone_summary"]
        if not zone_df.empty:
            fig_z = px.pie(
                zone_df,
                names="building_zone",
                values="total_kwh",
                hole=0.45,
                color_discrete_sequence=["#14B8A6", "#10B981", "#0EA5E9", "#F59E0B", "#8B5CF6"],
            )
            apply_plotly_theme(fig_z, "Energy Share by Building Zone (kWh)", height=340)
            st.plotly_chart(fig_z, width="stretch")
            st.dataframe(zone_df, width="stretch", hide_index=True)
        else:
            st.info(f"Dataset '{meta['name']}' does not include a `building_zone` column.")

    with col_e:
        st.subheader("Equipment-Wise Consumption")
        eq_df = twin["equipment_summary"]
        if not eq_df.empty:
            fig_eq = px.bar(
                eq_df,
                x="equipment",
                y="total_kwh",
                color="equipment",
                color_discrete_sequence=["#10B981", "#14B8A6", "#0EA5E9", "#F59E0B", "#EC4899"],
                labels={"equipment": "Equipment", "total_kwh": "Total Energy (kWh)"},
            )
            apply_plotly_theme(fig_eq, "Total Consumption by Equipment (kWh)", height=340)
            st.plotly_chart(fig_eq, width="stretch")
            st.dataframe(eq_df, width="stretch", hide_index=True)
        else:
            st.info(f"Dataset '{meta['name']}' does not include an `equipment` column.")


def page_forecasting(bundle: Dict[str, Any]) -> None:
    _render_header(
        "Machine Learning – Electricity Demand Forecasting",
        "Chronological 80/20 train-test evaluation of Random Forest Regressor vs Hour-of-Day Baseline, plus future demand predictions.",
    )
    meta = bundle["meta"]
    series = bundle["building_series_df"]

    with st.expander("Forecast Model Configuration", expanded=True):
        c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
        with c1:
            horizon_label = st.selectbox(
                "Prediction Horizon",
                options=["Next 24 Hours", "Next 48 Hours", "Next 72 Hours", "Next 7 Days (168 Hours)"],
                index=0,
            )
            horizon_map = {
                "Next 24 Hours": 24,
                "Next 48 Hours": 48,
                "Next 72 Hours": 72,
                "Next 7 Days (168 Hours)": 168,
            }
            horizon_hours = horizon_map[horizon_label]
        with c2:
            n_estimators = st.number_input("RF Trees", min_value=50, max_value=400, value=150, step=50)
        with c3:
            max_depth = st.number_input("Max Depth", min_value=4, max_value=24, value=12, step=2)
        with c4:
            st.write("")
            retrain = st.button("Train & Forecast", type="primary")

    if retrain:
        try:
            with st.spinner("Training Random Forest Regressor chronologically and generating forecast..."):
                res = train_and_forecast(
                    building_series_df=series,
                    horizon_hours=int(horizon_hours),
                    interval_hours=float(meta["interval_hours"]),
                    n_estimators=int(n_estimators),
                    max_depth=int(max_depth),
                )
                save_forecasts(
                    dataset_id=int(meta["id"]),
                    forecast_df=res["forecast_df"],
                    horizon_hours=int(horizon_hours),
                    model_name=res["model_name"],
                    metrics=res["metrics"],
                )
                recs = generate_recommendations(
                    building_series_df=series,
                    readings_df=bundle["readings_df"],
                    anomalies_df=bundle["anomalies_df"],
                    forecast_df=res["forecast_df"],
                    interval_hours=float(meta["interval_hours"]),
                )
                save_recommendations(int(meta["id"]), recs)
                _refresh_bundle(int(meta["id"]))
                st.session_state["last_feature_importances"] = res["feature_importances"]
            st.success(f"Model trained and {horizon_hours}-hour forecast saved to SQLite!")
            st.rerun()
        except ForecastingError as exc:
            st.error(str(exc))

    forecasts_df = st.session_state["active_bundle"]["forecasts_df"]
    if forecasts_df is None or forecasts_df.empty:
        st.warning("No forecast generated yet for this dataset.")
        return

    metrics = _extract_forecast_metrics(forecasts_df)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("RF Test MAE", f"{metrics['mae']:.3f} kWh", f"{metrics['mae_improvement_pct']:+.1f}% vs baseline")
    k2.metric("RF Test RMSE", f"{metrics['rmse']:.3f} kWh")
    k3.metric("Baseline Test MAE", f"{metrics['baseline_mae']:.3f} kWh")
    k4.metric("Baseline Test RMSE", f"{metrics['baseline_rmse']:.3f} kWh")
    k5.metric(f"Future Total ({metrics['horizon_hours']}h)", format_kwh(metrics["future_total_kwh"], 1))

    test_part = forecasts_df[forecasts_df["is_future"] == 0]
    future_part = forecasts_df[forecasts_df["is_future"] == 1]

    fig = go.Figure()
    if not test_part.empty:
        fig.add_trace(
            go.Scatter(
                x=test_part["timestamp"],
                y=test_part["actual_kwh"],
                mode="lines",
                name="Actual (Chronological Test)",
                line=dict(color="#E2E8F0", width=2),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=test_part["timestamp"],
                y=test_part["predicted_kwh"],
                mode="lines",
                name="Random Forest (Test)",
                line=dict(color="#14B8A6", width=2),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=test_part["timestamp"],
                y=test_part["baseline_kwh"],
                mode="lines",
                name="Hourly Baseline (Test)",
                line=dict(color="#F59E0B", width=1.5, dash="dash"),
            )
        )
    if not future_part.empty:
        fig.add_trace(
            go.Scatter(
                x=future_part["timestamp"],
                y=future_part["predicted_kwh"],
                mode="lines+markers",
                name=f"Future Forecast ({metrics['horizon_hours']}h)",
                line=dict(color="#10B981", width=2.5, dash="dot"),
                marker=dict(size=5),
            )
        )
    apply_plotly_theme(fig, "Chronological Test Validation & Future Demand Forecast", height=420)
    fig.update_yaxes(title_text="Energy (kWh)")
    st.plotly_chart(fig, width="stretch")

    col_tbl, col_imp = st.columns([3, 2])
    with col_tbl:
        st.subheader("Future Horizon Predictions")
        if not future_part.empty:
            disp_f = future_part[["timestamp", "predicted_kwh", "baseline_kwh"]].rename(
                columns={
                    "timestamp": "Forecast Timestamp",
                    "predicted_kwh": "RF Predicted (kWh)",
                    "baseline_kwh": "Baseline Reference (kWh)",
                }
            )
            st.dataframe(disp_f, width="stretch", hide_index=True)
    with col_imp:
        st.subheader("Feature Importance")
        fi = st.session_state.get("last_feature_importances")
        if fi is not None and not fi.empty:
            fig_fi = px.bar(
                fi.sort_values("importance", ascending=True),
                x="importance",
                y="feature",
                orientation="h",
                color_discrete_sequence=["#14B8A6"],
            )
            apply_plotly_theme(fig_fi, "Random Forest Feature Importances", height=320)
            st.plotly_chart(fig_fi, width="stretch")
        else:
            st.info("Click 'Train & Forecast' to inspect feature importances for this run.")


def page_anomaly_detection(bundle: Dict[str, Any]) -> None:
    _render_header(
        "Anomaly Detection (Isolation Forest)",
        "Identify unexpected electricity spikes, off-hours surges, and readings outside normal hourly envelopes.",
    )
    meta = bundle["meta"]
    series = bundle["building_series_df"]

    c1, c2 = st.columns([3, 1])
    with c1:
        contamination = st.slider(
            "Isolation Forest Contamination Sensitivity",
            min_value=0.01,
            max_value=0.10,
            value=0.03,
            step=0.005,
            help="Approximate upper fraction of unusual intervals to flag.",
        )
    with c2:
        st.write("")
        if st.button("Run Anomaly Detection", type="primary"):
            anomalies_df, _ = detect_anomalies(series, contamination=float(contamination))
            save_anomalies(int(meta["id"]), anomalies_df)
            recs = generate_recommendations(
                building_series_df=series,
                readings_df=bundle["readings_df"],
                anomalies_df=anomalies_df,
                forecast_df=bundle["forecasts_df"],
                interval_hours=float(meta["interval_hours"]),
            )
            save_recommendations(int(meta["id"]), recs)
            _refresh_bundle(int(meta["id"]))
            st.success(f"Detected {len(anomalies_df)} anomalous intervals and updated recommendations.")
            st.rerun()

    anomalies_df = st.session_state["active_bundle"]["anomalies_df"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Intervals Analyzed", f"{len(series):,}")
    m2.metric("Flagged Anomalies", f"{len(anomalies_df) if anomalies_df is not None else 0}")
    high_count = (
        int((anomalies_df["severity"] == "High").sum())
        if anomalies_df is not None and not anomalies_df.empty
        else 0
    )
    m3.metric("High-Severity Spikes", str(high_count))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=series["timestamp"],
            y=series["energy_consumption"],
            mode="lines",
            name="Actual Consumption (kWh)",
            line=dict(color="#14B8A6", width=1.8),
        )
    )
    if anomalies_df is not None and not anomalies_df.empty:
        fig.add_trace(
            go.Scatter(
                x=anomalies_df["timestamp"],
                y=anomalies_df["actual_kwh"],
                mode="markers",
                name="Anomaly Flagged",
                marker=dict(color="#F43F5E", size=10, symbol="diamond", line=dict(color="#FFE4E6", width=1)),
                text=anomalies_df["explanation"],
                hovertemplate="%{x}<br>Actual: %{y:.2f} kWh<br>%{text}<extra></extra>",
            )
        )
    apply_plotly_theme(fig, "Electricity Consumption with Highlighted Anomalies", height=400)
    fig.update_yaxes(title_text="Energy (kWh)")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Detailed Anomaly Explanations")
    if anomalies_df is not None and not anomalies_df.empty:
        disp = anomalies_df.copy()
        disp["expected_range"] = disp.apply(
            lambda r: f"{r['expected_min_kwh']:.2f} – {r['expected_max_kwh']:.2f} kWh", axis=1
        )
        disp = disp[
            ["timestamp", "actual_kwh", "power_kw", "expected_range", "status", "severity", "explanation"]
        ].rename(
            columns={
                "timestamp": "Timestamp",
                "actual_kwh": "Actual (kWh)",
                "power_kw": "Power (kW)",
                "expected_range": "Normal Range",
                "status": "Status",
                "severity": "Severity",
                "explanation": "Why Flagged",
            }
        )
        st.dataframe(disp, width="stretch", hide_index=True)
    else:
        st.success("No anomalies flagged at the current sensitivity setting.")


def page_optimization(bundle: Dict[str, Any]) -> None:
    _render_header(
        "Energy Optimization & Recommendations",
        "Actionable energy-saving strategies derived directly from historical load, off-hours drift, anomalies, and forecasts.",
    )
    recommendations = bundle["recommendations"]
    total_savings = sum(float(r.get("estimated_savings_kwh", 0.0)) for r in recommendations)

    c1, c2 = st.columns(2)
    c1.metric("Actionable Recommendations", str(len(recommendations)))
    c2.metric("Estimated Potential Savings", format_kwh(total_savings, 2))

    st.caption(
        "Note: Estimated kWh savings are analytical projections computed from measured excess above "
        "normal baselines and detected anomaly spikes in the active dataset. Financial cost claims are "
        "excluded unless utility tariff schedules are provided."
    )

    if not recommendations:
        st.info("No optimization recommendations generated for this dataset.")
        return

    for idx, rec in enumerate(recommendations, start=1):
        prio = rec["priority"]
        badge_cls = (
            "gs-badge-critical"
            if prio == "High"
            else ("gs-badge-elevated" if prio == "Medium" else "gs-badge-normal")
        )
        st.markdown(
            f'<div class="gs-card">'
            f'<div class="gs-card-title">{idx}. {html.escape(rec["title"])} '
            f'<span class="gs-badge {badge_cls}">{html.escape(prio)} Priority</span></div>'
            f'<div class="gs-card-meta">Category: {html.escape(rec["category"])} · '
            f'Estimated Potential Reduction: {float(rec["estimated_savings_kwh"]):,.2f} kWh</div>'
            f'<div class="gs-card-body"><b>Recommended Action:</b> {html.escape(rec["description"])}<br/>'
            f'<b>Data Evidence:</b> {html.escape(rec["rationale"])}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )


def page_reports(bundle: Dict[str, Any]) -> None:
    _render_header(
        "Reports & Data Export",
        "Download cleaned datasets, ML forecasts, anomaly logs, and a complete Energy Analysis Report.",
    )
    meta = bundle["meta"]
    readings_df = bundle["readings_df"]
    series_df = bundle["building_series_df"]
    forecasts_df = bundle["forecasts_df"]
    anomalies_df = bundle["anomalies_df"]
    recommendations = bundle["recommendations"]
    twin = bundle["twin_state"]
    f_metrics = _extract_forecast_metrics(forecasts_df)

    report_md = generate_markdown_report(
        dataset_meta=meta,
        twin_state=twin,
        forecast_metrics=f_metrics,
        anomalies_df=anomalies_df,
        recommendations=recommendations,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.download_button(
            "Download Analysis Report (.md)",
            data=report_md.encode("utf-8"),
            file_name="gridsense_energy_report.md",
            mime="text/markdown",
        )
    with c2:
        st.download_button(
            "Processed Readings (.csv)",
            data=dataframe_to_csv_bytes(readings_df),
            file_name="gridsense_processed_readings.csv",
            mime="text/csv",
        )
    with c3:
        st.download_button(
            "Building Series (.csv)",
            data=dataframe_to_csv_bytes(series_df),
            file_name="gridsense_building_series.csv",
            mime="text/csv",
        )
    with c4:
        st.download_button(
            "Forecast Results (.csv)",
            data=dataframe_to_csv_bytes(forecasts_df),
            file_name="gridsense_forecast_results.csv",
            mime="text/csv",
            disabled=forecasts_df is None or forecasts_df.empty,
        )
    with c5:
        st.download_button(
            "Anomaly Report (.csv)",
            data=dataframe_to_csv_bytes(anomalies_df),
            file_name="gridsense_anomaly_report.csv",
            mime="text/csv",
            disabled=anomalies_df is None or anomalies_df.empty,
        )

    st.divider()
    st.subheader("Energy Analysis Report Preview")
    st.markdown(report_md)


def page_about() -> None:
    _render_header(
        "About GridSense AI",
        "System architecture, end-to-end data science workflow, and technical guide for project demonstrations.",
    )
    st.markdown(
        """
### End-to-End Architecture Pipeline
`COLLECT → CLEAN → REPRESENT → PREDICT → DETECT → OPTIMIZE → VISUALIZE`

1. **Collect (`modules/data_loader.py`)**: Ingests CSV uploads (with schema validation), bundled sample datasets, or configurable simulated electricity readings.
2. **Clean & Engineer Features (`modules/preprocessing.py`)**: Parses and sorts timestamps, removes duplicates and invalid/negative readings, interpolates minor interval gaps, converts interval energy (`kWh`) into average power (`kW = kWh / interval_hours`), creates time & lag features (`hour`, `day`, `day_of_week`, `month`, `is_weekend`, `lag_1`, `lag_2`, `lag_24`, `rolling_mean_24`), and computes Min-Max scaled load indices.
3. **Persist (`database/database.py`)**: Stores datasets, cleaned readings, building series, forecasts, anomalies, and recommendations in SQLite (`data/gridsense.db`) so state survives app restarts.
4. **Represent (`modules/digital_twin.py`)**: Constructs a software-based Digital Twin of the building with load status, load factor, diurnal curves, and zone/equipment breakdowns.
5. **Predict (`modules/forecasting.py`)**: Trains a Scikit-learn `RandomForestRegressor` using a strict chronological 80/20 split (preventing time-series leakage), benchmarks it against an Hour-of-Day + Weekend baseline using **MAE** and **RMSE**, and recursively forecasts 24h–7d horizons.
6. **Detect (`modules/anomaly_detection.py`)**: Runs `IsolationForest` combined with hourly contextual quantiles to highlight unexpected consumption spikes and explain why each reading was flagged.
7. **Optimize (`modules/optimization.py`)**: Produces practical, data-grounded energy-saving recommendations from detected spikes, night baseload drift, peak-hour clustering, and forecasted surges.
8. **Visualize & Export (`app.py`, `modules/reporting.py`)**: Interactive dark-navy Plotly dashboard with CSV & Markdown report exports.

### Energy (kWh) vs Power (kW) Quick Reference
- **Energy (kWh)**: Total electricity consumed over a time interval (e.g., 45 kWh consumed during 1 hour).
- **Power (kW)**: Instantaneous or interval-average rate of electricity demand (`Power [kW] = Energy [kWh] / Interval [hours]`).
        """
    )


def main() -> None:
    _load_css()
    _init_session_state()

    with st.sidebar:
        st.markdown("## ⚡ GridSense AI")
        st.caption("Smart Energy Digital Twin")
        nav = st.radio(
            "Navigation",
            options=[
                "Dashboard",
                "Data Management",
                "Digital Twin",
                "Energy Forecasting",
                "Anomaly Detection",
                "Energy Optimization",
                "Reports",
                "About Project",
            ],
            label_visibility="collapsed",
        )
        st.divider()
        bundle = st.session_state.get("active_bundle")
        if bundle:
            meta = bundle["meta"]
            twin = bundle["twin_state"]
            st.caption("Active Dataset")
            st.write(f"**{meta['name']}**")
            st.caption(f"Source: `{meta['source_type']}` · {meta['unique_timestamps']} intervals")
            st.markdown(f"Status: {render_status_badge(twin['building_status'])}", unsafe_allow_html=True)

    bundle = st.session_state.get("active_bundle")
    if nav == "About Project":
        page_about()
        return

    if bundle is None:
        st.error(f"Startup Error: {st.session_state.get('startup_error', 'No active dataset available.')}")
        return

    if nav == "Dashboard":
        page_dashboard(bundle)
    elif nav == "Data Management":
        page_data_management(bundle)
    elif nav == "Digital Twin":
        page_digital_twin(bundle)
    elif nav == "Energy Forecasting":
        page_forecasting(bundle)
    elif nav == "Anomaly Detection":
        page_anomaly_detection(bundle)
    elif nav == "Energy Optimization":
        page_optimization(bundle)
    elif nav == "Reports":
        page_reports(bundle)


if __name__ == "__main__":
    main()
