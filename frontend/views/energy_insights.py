"""Workspace 3: Energy Insights — Usage Charts, Future Predictions, Unusuality Detected, Verified Bills & Model Health."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import (
    enqueue_forecast_training,
    fetch_analytics,
    fetch_anomalies,
    fetch_forecasts,
    fetch_observatory,
    fetch_provider_tariffs,
    fetch_verified_billing_analytics,
    get_cache_version,
    predict_electricity_bill,
    run_anomaly_detection,
    update_anomaly_status,
    update_provider_tariff,
)
from frontend.components.charts import (
    build_3d_load_surface,
    build_forecast_figure,
    build_heatmap_figure,
    build_ldc_figure,
    build_multimodel_overlay_figure,
    build_parity_scatter,
    build_shap_figure,
    style_fig,
)
from frontend.components.ui import (
    render_empty_state,
    render_telemetry_strip,
    render_workspace_header,
    status_pill_html,
    wait_for_job_ui,
)
from frontend.theme import get_palette


def render(dataset: dict) -> None:
    ds_id = int(dataset["id"])
    user = st.session_state.get("gs_user") or {}
    role = str(user.get("role", "Viewer"))
    is_privileged = role in ("Admin", "Operator")

    render_workspace_header(
        "Energy Insights",
        "Simple view of your electricity patterns, future demand predictions, unusual spikes, and verified monthly bills.",
        badge_text=f"Data #{ds_id}",
        badge_variant="info",
    )

    show_advanced = False
    if is_privileged:
        show_advanced = st.toggle(
            "Show Advanced Technical View (SHAP, PSI, KS-Test, 3D Surface & Polar Clock)",
            value=False,
        )

    tab_usage, tab_pred, tab_unusual, tab_bills, tab_bill_pred, tab_health = st.tabs(
        [
            "Usage Charts",
            "Future Predictions",
            "Unusuality Detected",
            "Verified Monthly Bills",
            "Bill Prediction",
            "Model Performance",
        ]
    )

    # --- TAB 1: USAGE CHARTS ---
    with tab_usage:
        an = fetch_analytics(ds_id, get_cache_version())
        pc = an["period_comparison"]
        render_telemetry_strip(
            [
                {"label": "Weekday Avg Power", "value": f"{pc['weekday_avg_kw']:.2f} kW", "sub": "Mon–Fri average", "accent": "cyan"},
                {"label": "Weekend Avg Power", "value": f"{pc['weekend_avg_kw']:.2f} kW", "sub": f"{pc['weekend_to_weekday_ratio_pct']:.1f}% of weekday", "accent": "teal"},
                {"label": "First Half Energy", "value": f"{pc['first_half_kwh']:,.0f} kWh", "sub": "Earlier half of dates", "accent": "green"},
                {"label": "Second Half Energy", "value": f"{pc['second_half_kwh']:,.0f} kWh", "sub": f"{pc['half_delta_pct']:+.1f}% change", "accent": "amber" if pc["half_delta_pct"] > 5 else "green"},
            ]
        )

        p = get_palette()
        gran = st.radio("View By", ["Hourly Pattern", "Daily Total", "Weekly Total", "Monthly Total"], horizontal=True)
        if gran == "Hourly Pattern":
            hp = an["hourly_profile"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[r["label"] for r in hp], y=[r["avg_kw"] for r in hp], name="Average Power (kW)", line=dict(color=p["accent"], width=2.6), fill="tozeroy", fillcolor=p["accent_soft"]))
            fig.add_trace(go.Scatter(x=[r["label"] for r in hp], y=[r["peak_kw"] for r in hp], name="Highest Power (kW)", line=dict(color=p["amber"], dash="dot")))
            st.plotly_chart(style_fig(fig, title="24-Hour Power Pattern (kW)", height=350), use_container_width=True)
        elif gran == "Daily Total":
            d = an["daily_series"]
            fig = go.Figure(go.Bar(x=[r["date"] for r in d], y=[r["total_kwh"] for r in d], marker_color=p["teal"], name="Daily kWh"))
            st.plotly_chart(style_fig(fig, title="Daily Electricity Used (kWh)", height=350), use_container_width=True)
        elif gran == "Weekly Total":
            w = an["weekly_series"]
            fig = go.Figure(go.Bar(x=[r["week"] for r in w], y=[r["total_kwh"] for r in w], marker_color=p["accent"], name="Weekly kWh"))
            st.plotly_chart(style_fig(fig, title="Weekly Electricity Used (kWh)", height=350), use_container_width=True)
        else:
            m = an["monthly_series"]
            fig = go.Figure(go.Bar(x=[r["month"] for r in m], y=[r["total_kwh"] for r in m], marker_color=p["green"], name="Monthly kWh"))
            st.plotly_chart(style_fig(fig, title="Monthly Electricity Used (kWh)", height=350), use_container_width=True)

        st.plotly_chart(build_heatmap_figure(an["heatmap"]), use_container_width=True)

        z_data = an["zone_comparison"]
        e_data = an["equipment_comparison"]
        if z_data or e_data:
            c1, c2 = st.columns(2, gap="medium")
            if z_data:
                df_z = pd.DataFrame(z_data)
                fig_z = px.bar(df_z, x="total_kwh", y="zone", orientation="h", color="share_pct", color_continuous_scale="Tealgrn", text="share_pct")
                fig_z.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                c1.plotly_chart(style_fig(fig_z, title="Electricity Used by Room (kWh)", height=340), use_container_width=True)
            if e_data:
                df_e = pd.DataFrame(e_data)
                fig_e = px.pie(df_e.head(8), values="total_kwh", names="equipment", hole=0.52, color_discrete_sequence=px.colors.sequential.Tealgrn)
                c2.plotly_chart(style_fig(fig_e, title="Electricity Share by Device (%)", height=340), use_container_width=True)

        if show_advanced:
            st.markdown("#### Advanced Charts (Admin / Operator)")
            c_adv1, c_adv2 = st.columns(2, gap="medium")
            with c_adv1:
                st.plotly_chart(build_3d_load_surface(an["heatmap"]), use_container_width=True)
            with c_adv2:
                st.plotly_chart(build_ldc_figure(an["load_duration_curve"]), use_container_width=True)

    # --- TAB 2: FUTURE PREDICTIONS ---
    with tab_pred:
        fc_view = fetch_forecasts(ds_id, None, get_cache_version())
        active = fc_view.get("active_model")
        models = fc_view.get("models", [])

        if is_privileged:
            with st.expander("Update Future Predictions (Operator / Admin)", expanded=active is None):
                horizon_h = st.select_slider("How Far Ahead to Predict (Hours)", options=[12, 24, 48, 72, 120, 168], value=48)
                selected_models = ["RandomForest", "XGBoost", "SeasonalETS"]
                if show_advanced:
                    selected_models = st.multiselect(
                        "Model Families", options=["RandomForest", "XGBoost", "SeasonalETS"], default=["RandomForest", "XGBoost", "SeasonalETS"]
                    )
                if st.button("Update Predictions Now", type="primary"):
                    job = enqueue_forecast_training(ds_id, {"model_types": selected_models or ["RandomForest"], "horizon_hours": int(horizon_h)})
                    if wait_for_job_ui(job["job_id"], label="Updating future predictions"):
                        st.rerun()

        if not models:
            render_empty_state("No Predictions Ready Yet", "Ask an Operator or Admin to update predictions for this dataset.")
        else:
            m = active or models[0]
            if show_advanced:
                m_names = [row["model_type"] for row in models]
                sel_m = st.selectbox("Inspect Model", m_names, index=m_names.index(m["model_type"]))
                fc_view = fetch_forecasts(ds_id, sel_m, get_cache_version())
                m = fc_view["active_model"]

            render_telemetry_strip(
                [
                    {"label": "Prediction Horizon", "value": f"Next {m['horizon_hours']} hrs", "sub": "Using hourly building data", "accent": "cyan"},
                    {"label": "Typical Error", "value": f"{m['mae']:.2f} kWh", "sub": f"Simple average error: {m['baseline_mae']:.2f} kWh", "accent": "teal"},
                    {"label": "Accuracy Fit", "value": f"{max(0.0, m['r2']) * 100:.1f}%", "sub": f"Better than simple average by {m['mae_improvement_pct']:+.1f}%", "accent": "green"},
                    {"label": "Data Pattern Health", "value": m["drift"].get("status", "Healthy"), "sub": "Checks for changes in data patterns", "accent": "green" if m["drift"].get("status") == "Healthy" else "amber"},
                ]
            )
            st.plotly_chart(
                build_forecast_figure(fc_view["series"], title=f"Actual vs. Predicted Usage (Next {m['horizon_hours']} Hours)"),
                use_container_width=True,
            )

            if show_advanced:
                st.markdown("#### Advanced Model Diagnostics (SHAP, Parity & Multi-Model Comparison)")
                col_s, col_p = st.columns(2, gap="medium")
                with col_s:
                    shap_list = m.get("shap_importance", [])
                    if shap_list:
                        st.plotly_chart(build_shap_figure(shap_list), use_container_width=True)
                with col_p:
                    st.plotly_chart(build_parity_scatter(fc_view["series"], m["model_type"]), use_container_width=True)
                all_curves = fc_view.get("all_model_curves", {})
                if all_curves:
                    st.plotly_chart(build_multimodel_overlay_figure(all_curves), use_container_width=True)
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Model": row["model_type"],
                                "Active": "Yes" if row["is_active"] else "No",
                                "MAE (kWh)": row["mae"],
                                "RMSE (kWh)": row["rmse"],
                                "R²": row["r2"],
                                "MAPE (%)": row["mape"],
                            }
                            for row in models
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

    # --- TAB 3: UNUSUALITY DETECTED ---
    with tab_unusual:
        if is_privileged:
            with st.expander("Scan Again for Unusual Usage", expanded=False):
                c1, c2, c3 = st.columns([4, 4, 3])
                contam = c1.slider("Alert Sensitivity", 0.005, 0.12, 0.03, 0.005)
                z_thr = c2.slider("Strictness", 2.0, 4.5, 3.0, 0.1)
                if c3.button("Scan Now", type="primary"):
                    res = run_anomaly_detection(ds_id, contam, z_thr)
                    st.success(f"Found {res['total_flagged']} unusual readings.")
                    st.rerun()

        f1, f2, f3 = st.columns([3, 3, 2])
        sev_filter = f1.selectbox("Filter Urgency", ["All", "Critical", "High", "Medium", "Low"])
        stat_filter = f2.selectbox("Filter Alert Status", ["All", "Open", "Investigating", "Resolved"])
        page_num = f3.number_input("Page", min_value=1, value=1, step=1)

        anom_data = fetch_anomalies(ds_id, int(page_num), 20, sev_filter, stat_filter, get_cache_version())
        sev_c = anom_data["severity_counts"]
        stat_c = anom_data["status_counts"]

        render_telemetry_strip(
            [
                {"label": "Unusuality Detected", "value": f"{anom_data['total']}", "sub": f"Page {anom_data['page']} of {anom_data['total_pages']}", "accent": "cyan"},
                {"label": "Urgent & High", "value": f"{sev_c.get('Critical', 0) + sev_c.get('High', 0)}", "sub": "Needs quick check", "accent": "coral"},
                {"label": "Open / Checking", "value": f"{stat_c.get('Open', 0)} / {stat_c.get('Investigating', 0)}", "sub": f"Resolved: {stat_c.get('Resolved', 0)}", "accent": "teal"},
            ]
        )

        tl = anom_data["timeline_series"]
        p = get_palette()
        if tl:
            ts = [pt["timestamp"] for pt in tl]
            e_max = [pt.get("expected_max") for pt in tl]
            e_min = [pt.get("expected_min") for pt in tl]
            fig = go.Figure()
            if all(v is not None for v in e_max) and all(v is not None for v in e_min):
                fig.add_trace(
                    go.Scatter(
                        x=ts + ts[::-1],
                        y=e_max + e_min[::-1],
                        fill="toself",
                        fillcolor=p["green_soft"],
                        line=dict(color="rgba(0,0,0,0)"),
                        name="Normal usage range",
                        hoverinfo="skip",
                    )
                )
            fig.add_trace(go.Scatter(x=ts, y=[pt["actual_kwh"] for pt in tl], mode="lines", name="Energy (kWh)", line=dict(color=p["accent"], width=1.8)))
            flagged_pts = [pt for pt in tl if pt["is_anomaly"]]
            if flagged_pts:
                fig.add_trace(
                    go.Scatter(
                        x=[pt["timestamp"] for pt in flagged_pts],
                        y=[pt["actual_kwh"] for pt in flagged_pts],
                        mode="markers",
                        name="Unusuality Detected",
                        marker=dict(color=p["coral"], size=9, symbol="diamond"),
                    )
                )
            st.plotly_chart(style_fig(fig, title="Electricity Use vs. Normal Usage Range", height=350), use_container_width=True)

        items = anom_data["items"]
        if show_advanced and items:
            hr_counts = [0] * 24
            for a in items:
                hr_counts[int(a["drivers"].get("hour", 0))] += 1
            fig_pol = go.Figure(go.Barpolar(r=hr_counts, theta=[f"{h:02d}:00" for h in range(24)], marker_color=p["coral"], opacity=0.82))
            fig_pol.update_layout(title="24-Hour Spike Clock (Advanced)", height=320, paper_bgcolor=p["surface"])
            st.plotly_chart(fig_pol, use_container_width=True)

        if not items:
            render_empty_state("No Unusual Readings Found", "Everything looks within the normal usage range for these filters.")
        else:
            df_tbl = pd.DataFrame(
                [
                    {
                        "Time": a["timestamp"][:16].replace("T", " "),
                        "Used (kWh)": round(a["actual_kwh"], 2),
                        "Normal Usage Range": f"{a['expected_min_kwh']:.1f}–{a['expected_max_kwh']:.1f}",
                        "Difference from Expected": f"{a['drivers'].get('deviation_pct', 0):+.1f}%",
                        "Urgency": a["severity"],
                        "Alert Status": a["status"],
                        "Explanation": a["explanation"],
                    }
                    for a in items
                ]
            )
            st.dataframe(df_tbl, use_container_width=True, hide_index=True)

            if is_privileged:
                sel_id = st.selectbox(
                    "Update Alert Status",
                    options=[a["id"] for a in items],
                    format_func=lambda aid: next(f"#{a['id']} · {a['timestamp'][:16].replace('T', ' ')} ({a['severity']})" for a in items if a["id"] == aid),
                )
                sel = next(a for a in items if a["id"] == sel_id)
                new_status = st.selectbox("New Alert Status", ["Open", "Investigating", "Resolved"], index=["Open", "Investigating", "Resolved"].index(sel["status"]))
                note = st.text_area("Review Notes", value=sel.get("operator_note") or "", height=75)
                if st.button("Save Alert Status", type="primary"):
                    update_anomaly_status(sel["id"], new_status, note)
                    st.success("Alert status updated.")
                    st.rerun()

    # --- TAB 4: VERIFIED MONTHLY BILLS ---
    with tab_bills:
        bill_an = fetch_verified_billing_analytics(get_cache_version())
        st.info(
            "Verified Monthly Bills are kept strictly separate from hourly building sensor/interval predictions. "
            "Monthly bills are never turned into fake hourly readings."
        )
        if bill_an["confirmed_bill_count"] == 0:
            render_empty_state(
                "No Verified Bills Yet",
                "Go to Data & Reports → AI Electricity Bill Scanner to scan, review, and confirm your first electricity bill.",
            )
        else:
            cost_str = ", ".join(f"{curr} {amt:,.2f}" for curr, amt in bill_an["total_cost_by_currency"].items()) or "N/A"
            pop = bill_an.get("period_over_period_pct")
            render_telemetry_strip(
                [
                    {"label": "Confirmed Bills", "value": str(bill_an["confirmed_bill_count"]), "sub": "Verified by users", "accent": "cyan"},
                    {"label": "Total Billed Energy", "value": f"{bill_an['total_billed_kwh']:,.1f} kWh", "sub": f"Avg {bill_an['avg_daily_kwh']:.1f} kWh/day", "accent": "teal"},
                    {"label": "Total Billed Cost", "value": cost_str, "sub": "Across verified periods", "accent": "green"},
                    {"label": "Latest Bill Change", "value": f"{pop:+.1f}%" if pop is not None else "1st bill", "sub": f"Est. CO2: {bill_an['estimated_carbon_kg']:,.1f} kg", "accent": "amber" if (pop or 0) > 5 else "green"},
                ]
            )
            periods_df = pd.DataFrame(bill_an["periods"])
            fig_b = px.bar(
                periods_df,
                x="period_label",
                y="total_kwh",
                color="provider",
                text="total_kwh",
                labels={"period_label": "Billing Period", "total_kwh": "Verified Billed kWh"},
            )
            st.plotly_chart(style_fig(fig_b, title="Verified Monthly Electricity Consumption (kWh)", height=340), use_container_width=True)
            st.dataframe(periods_df, use_container_width=True, hide_index=True)

    # --- TAB 5: ELECTRICITY BILL PREDICTION ---
    with tab_bill_pred:
        tariffs = fetch_provider_tariffs(get_cache_version())
        tariff_codes = [t["provider_code"] for t in tariffs]
        priority_labels = {t["provider_code"]: f"{t['provider_code']} — {t['display_name']}" for t in tariffs}
        if "BESCOM" not in priority_labels:
            priority_labels["BESCOM"] = "BESCOM"
            tariff_codes.insert(0, "BESCOM")

        st.info(
            "Estimate your upcoming electricity bill using verified scanned bills, historical usage trends, and provider tariffs. "
            "**Predicted estimates are clearly marked separately from actual verified bills and hourly usage data.**"
        )

        c_p1, c_p2, c_p3 = st.columns([5, 3, 4])
        selected_provider = c_p1.selectbox(
            "Electricity Provider (Karnataka DISCOMs prioritized)",
            options=tariff_codes,
            format_func=lambda code: priority_labels.get(code, code),
            key=f"bill_pred_prov_{ds_id}",
        )
        billing_days_val = c_p2.slider(
            "Next Billing Period (Days)",
            min_value=7,
            max_value=60,
            value=30,
            key=f"bill_pred_days_{ds_id}",
        )
        reuse_verified_rate = c_p3.checkbox(
            "Reuse verified bill tariff if available",
            value=True,
            key=f"bill_pred_reuse_{ds_id}",
        )

        pred = predict_electricity_bill(
            {
                "provider_code": selected_provider,
                "dataset_id": ds_id,
                "billing_days": int(billing_days_val),
                "use_verified_bill_tariff_if_available": bool(reuse_verified_rate),
            }
        )

        for w_msg in pred.get("warnings", []):
            st.warning(w_msg)

        curr = pred.get("currency") or "INR"
        pred_kwh_txt = f"{pred['predicted_kwh']:,.1f} kWh" if pred.get("predicted_kwh") is not None else "Unavailable"
        range_txt = (
            f"Expected range: {pred['predicted_kwh_low']:,.0f}–{pred['predicted_kwh_high']:,.0f} kWh"
            if pred.get("predicted_kwh_low") is not None
            else pred.get("consumption_source", "")
        )
        pred_amt_txt = (
            f"{curr} {pred['predicted_total_amount']:,.2f} (Estimate)"
            if pred.get("predicted_total_amount") is not None
            else "Tariff Not Configured"
        )
        amt_sub = (
            f"Energy {pred['predicted_energy_charges']:,.0f} + Fixed {pred['predicted_fixed_charges']:,.0f} + Tax {pred['predicted_taxes']:,.0f}"
            if pred.get("predicted_energy_charges") is not None
            else "Configure tariff or confirm a bill"
        )
        prev_txt = (
            f"{curr} {pred['previous_actual_amount']:,.2f}"
            if pred.get("previous_actual_amount") is not None
            else (f"{pred['previous_actual_kwh']:,.1f} kWh" if pred.get("previous_actual_kwh") is not None else "No Actual Bill")
        )
        delta_sub = (
            f"Predicted vs actual: {pred['delta_pct']:+.1f}% ({pred['delta_kwh']:+.1f} kWh)"
            if pred.get("delta_pct") is not None and pred.get("delta_kwh") is not None
            else "Actual verified bill comparison"
        )
        rec_sav = pred.get("recommendation_savings") or {}
        sav_txt = (
            f"{curr} {rec_sav['estimated_cost_saved']:,.2f}"
            if rec_sav.get("available") and rec_sav.get("estimated_cost_saved") is not None
            else (
                f"-{rec_sav['estimated_kwh_saved']:,.1f} kWh"
                if rec_sav.get("available") and rec_sav.get("estimated_kwh_saved") is not None
                else "Not Estimated Yet"
            )
        )
        sav_sub = (
            f"With tips: ~{curr} {rec_sav['predicted_bill_after_savings']:,.2f}"
            if rec_sav.get("predicted_bill_after_savings") is not None
            else rec_sav.get("note", "")
        )

        render_telemetry_strip(
            [
                {"label": "Predicted Usage (Estimate)", "value": pred_kwh_txt, "sub": range_txt, "accent": "cyan"},
                {"label": "Predicted Next Bill", "value": pred_amt_txt, "sub": amt_sub, "accent": "amber"},
                {"label": "Previous Actual Bill", "value": prev_txt, "sub": delta_sub, "accent": "teal"},
                {"label": "Potential Bill Savings", "value": sav_txt, "sub": sav_sub, "accent": "green"},
            ]
        )

        trend_rows = pred.get("monthly_expenditure_trend", [])
        if trend_rows:
            tdf = pd.DataFrame(trend_rows)
            p_pal = get_palette()
            fig_col1, fig_col2 = st.columns([7, 5], gap="medium")
            with fig_col1:
                if tdf["amount"].notna().any():
                    fig_spend = px.bar(
                        tdf.dropna(subset=["amount"]),
                        x="period_label",
                        y="amount",
                        color="kind",
                        text="amount",
                        color_discrete_map={
                            "Actual Verified Bill": p_pal["teal"],
                            "Predicted Upcoming Bill": p_pal["amber"],
                        },
                        labels={"period_label": "Billing Period", "amount": f"Amount ({curr})", "kind": "Type"},
                    )
                    fig_spend.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
                    st.plotly_chart(
                        style_fig(fig_spend, title="Monthly Expenditure Trend: Actual vs. Predicted Bill", height=340),
                        use_container_width=True,
                    )
                else:
                    fig_kwh = px.bar(
                        tdf.dropna(subset=["kwh"]),
                        x="period_label",
                        y="kwh",
                        color="kind",
                        color_discrete_map={
                            "Actual Verified Bill": p_pal["teal"],
                            "Predicted Upcoming Bill": p_pal["amber"],
                        },
                    )
                    st.plotly_chart(
                        style_fig(fig_kwh, title="Consumption Trend: Actual Bills vs. Predicted Next Cycle (kWh)", height=340),
                        use_container_width=True,
                    )
            with fig_col2:
                st.markdown("#### Actual vs. Predicted Comparison")
                disp_cols = ["period_label", "kind", "kwh", "amount", "currency", "data_source"]
                st.dataframe(
                    tdf[disp_cols].rename(
                        columns={
                            "period_label": "Billing Period",
                            "kind": "Record Type",
                            "kwh": "Energy (kWh)",
                            "amount": "Amount",
                            "currency": "Currency",
                            "data_source": "Source",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

        c_fac, c_rec = st.columns(2, gap="medium")
        with c_fac:
            st.markdown("#### Factors Affecting This Prediction")
            for fac in pred.get("factors", []):
                st.markdown(f"- **{fac['factor']}** (`{fac['impact']}`): {fac['explanation']}")
        with c_rec:
            st.markdown("#### Estimated Savings from Recommendations")
            if rec_sav.get("available"):
                st.success(rec_sav.get("note", ""))
                for act in rec_sav.get("actions", [])[:3]:
                    st.markdown(f"- **{act.get('title', 'Recommendation')}** ({act.get('impact', '')})")
            else:
                st.info(rec_sav.get("note", "Run optimization recommendations in Save Energy to view savings."))

        if is_privileged:
            cur_t = next((t for t in tariffs if t["provider_code"] == selected_provider), None)
            with st.expander(f"Provider Tariff Configuration — {selected_provider} (Operator / Admin)", expanded=False):
                slabs_cur = (cur_t or {}).get("slab_rates") or [
                    {"upto_kwh": 100.0, "rate_per_kwh": 4.75},
                    {"upto_kwh": 200.0, "rate_per_kwh": 6.75},
                    {"upto_kwh": None, "rate_per_kwh": 8.20},
                ]
                s1_rate = st.number_input("Slab 1 Rate (0–100 kWh)", min_value=0.0, value=float(slabs_cur[0]["rate_per_kwh"]), step=0.1, key=f"t_s1_{selected_provider}_{ds_id}")
                s2_rate = st.number_input("Slab 2 Rate (101–200 kWh)", min_value=0.0, value=float(slabs_cur[1]["rate_per_kwh"] if len(slabs_cur) > 1 else slabs_cur[0]["rate_per_kwh"]), step=0.1, key=f"t_s2_{selected_provider}_{ds_id}")
                s3_rate = st.number_input("Slab 3 Rate (Above 200 kWh)", min_value=0.0, value=float(slabs_cur[-1]["rate_per_kwh"]), step=0.1, key=f"t_s3_{selected_provider}_{ds_id}")
                t_fixed = st.number_input("Monthly Fixed Charge", min_value=0.0, value=float((cur_t or {}).get("fixed_charge", 200.0)), step=10.0, key=f"t_fix_{selected_provider}_{ds_id}")
                t_tax = st.number_input("Electricity Duty / Tax (%)", min_value=0.0, max_value=50.0, value=float((cur_t or {}).get("tax_pct", 9.0)), step=0.5, key=f"t_tax_{selected_provider}_{ds_id}")
                if st.button(f"Save {selected_provider} Tariff Rates", type="primary", key=f"t_save_{selected_provider}_{ds_id}"):
                    update_provider_tariff(
                        selected_provider,
                        {
                            "slab_rates": [
                                {"upto_kwh": 100.0, "rate_per_kwh": float(s1_rate)},
                                {"upto_kwh": 200.0, "rate_per_kwh": float(s2_rate)},
                                {"upto_kwh": None, "rate_per_kwh": float(s3_rate)},
                            ],
                            "fixed_charge": float(t_fixed),
                            "tax_pct": float(t_tax),
                            "source_note": f"Configured by {user.get('username', 'operator')}",
                        },
                    )
                    st.success(f"Saved {selected_provider} tariff configuration.")
                    st.rerun()

    # --- TAB 6: MODEL PERFORMANCE ---
    with tab_health:
        obs = fetch_observatory(ds_id, get_cache_version())
        versions = obs["versions"]
        drift_list = obs["drift_summary"]
        if not versions:
            render_empty_state("No Prediction Models Saved Yet", "Train predictions in the Future Predictions tab.")
        else:
            best_v = min(versions, key=lambda v: v["mae"])
            healthy_cnt = sum(1 for d in drift_list if d["status"] == "Healthy")
            render_telemetry_strip(
                [
                    {"label": "Best Model Error", "value": f"{best_v['mae']:.2f} kWh", "sub": "Average prediction error", "accent": "green"},
                    {"label": "Accuracy Match", "value": f"{max(v['r2'] for v in versions) * 100:.1f}%", "sub": "Tested on past data", "accent": "cyan"},
                    {"label": "Changes in Data Patterns", "value": f"{healthy_cnt} / {len(drift_list)} Healthy", "sub": "Pattern stability check", "accent": "teal"},
                ]
            )
            if show_advanced:
                st.markdown("#### Advanced Model Registry, PSI & KS Diagnostics (Operator / Admin)")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Model": v["model_type"],
                                "Version": v["version_tag"],
                                "MAE": v["mae"],
                                "RMSE": v["rmse"],
                                "R²": v["r2"],
                                "PSI": v["drift"].get("psi", 0.0),
                                "KS p-val": v["drift"].get("ks_pvalue", 1.0),
                                "Changes in Data Patterns": v["drift"].get("status", "Healthy"),
                            }
                            for v in versions
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
