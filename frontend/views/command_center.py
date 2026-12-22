"""Workspace 1: Overview — Home Dashboard, Smart Energy Alerts & Verified Bills."""

from __future__ import annotations

import html
import streamlit as st

from frontend.api_client import (
    enqueue_forecast_training,
    evaluate_smart_alerts,
    fetch_overview,
    fetch_smart_alerts,
    fetch_verified_billing_analytics,
    get_cache_version,
    update_smart_alert_config,
    update_smart_alert_status,
)
from frontend.components.charts import build_forecast_figure
from frontend.components.ui import (
    render_empty_state,
    render_telemetry_strip,
    render_workspace_header,
    status_pill_html,
    wait_for_job_ui,
)


def _render_alert_rows(alerts: list[dict]) -> None:
    for a in alerts:
        sev_pill = status_pill_html(a["severity"])
        st_pill = status_pill_html(a["status"])
        ts_str = str(a["alert_time"])[:16].replace("T", " ")

        loc_parts = [x for x in (a.get("affected_floor"), a.get("affected_zone"), a.get("affected_equipment")) if x]
        loc_badge = (
            f" · Affected: {html.escape(' → '.join(loc_parts))}"
            if a.get("location_reliable") and loc_parts
            else ""
        )
        occ = int(a.get("occurrence_count", 1) or 1)
        occ_txt = f" · {occ} grouped readings" if occ > 1 else ""

        st.markdown(
            f'<div class="gs-alert-row">'
            f'<div style="padding-right:0.75rem;">'
            f'<div class="gs-alert-title">{html.escape(a["alert_type"])} · '
            f'<span class="gs-alert-ts">{html.escape(ts_str)}</span> · '
            f'{float(a["consumption_kwh"]):.1f} kWh ({float(a["power_kw"]):.1f} kW)'
            f'{loc_badge}{occ_txt}</div>'
            f'<div class="gs-alert-sub"><b>Reason:</b> {html.escape(a["reason"])}</div>'
            f'<div class="gs-alert-sub">{html.escape(a["explanation"])}</div>'
            f"</div>"
            f'<div style="white-space:nowrap; display:flex; gap:0.35rem; align-items:center;">{sev_pill} {st_pill}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )


def render(dataset: dict) -> None:
    ds_id = int(dataset["id"])
    ov = fetch_overview(ds_id, get_cache_version())
    smart_alerts = fetch_smart_alerts(ds_id, get_cache_version())
    bill_summary = fetch_verified_billing_analytics(get_cache_version())
    k = ov["kpis"]
    user = st.session_state.get("gs_user") or {}
    is_privileged = str(user.get("role", "Viewer")) in ("Admin", "Operator")

    badge_var = (
        "crit"
        if smart_alerts["high_priority_count"] > 0 or "anomaly" in k["building_status"].lower() or "stress" in k["building_status"].lower()
        else ("warn" if smart_alerts["active_count"] > 0 or "elevated" in k["building_status"].lower() else "ok")
    )
    render_workspace_header(
        "Overview",
        f"Simple electricity summary for {ov['dataset_name']} · Recent Trend: {k['trend_label']} ({k['trend_pct']:+.1f}%)",
        badge_text=f"Status: {k['building_status']}",
        badge_variant=badge_var,
    )

    series = ov["demand_series"]
    actual_spark = [float(s["actual_kwh"]) for s in series if s.get("actual_kwh") is not None][-24:]
    pred_spark = [float(s["predicted_kwh"]) for s in series if s.get("predicted_kwh") is not None][-24:]

    pred_val = f"{k['predicted_horizon_kwh']:,.1f} kWh" if k["predicted_horizon_kwh"] is not None else "Not Trained"
    pred_sub = f"Next {k['horizon_hours']}h prediction" if k["horizon_hours"] else "Ready to train"

    render_telemetry_strip(
        [
            {"label": "Total Energy Used", "value": f"{k['total_kwh']:,.1f} kWh", "sub": f"Avg {k['avg_daily_kwh']:,.0f} kWh/day", "accent": "cyan", "sparkline": actual_spark},
            {"label": "Predicted Usage", "value": pred_val, "sub": pred_sub, "accent": "teal", "sparkline": pred_spark},
            {"label": "Highest Power", "value": f"{k['peak_kw']:.2f} kW", "sub": f"At {k['peak_timestamp']}", "accent": "amber"},
            {
                "label": "Active Energy Alerts",
                "value": f"{smart_alerts['active_count']}",
                "sub": f"{smart_alerts['high_priority_count']} high priority · {smart_alerts['total_alerts']} total",
                "accent": "coral" if smart_alerts["high_priority_count"] > 0 else "teal",
            },
            {"label": "Energy-Saving Score", "value": f"{k['efficiency_score']:.1f} / 100", "sub": f"Est. CO2: {k['carbon_emissions_kg']:,.0f} kg", "accent": "green"},
        ]
    )

    if k["predicted_horizon_kwh"] is None and is_privileged:
        c_msg, c_btn = st.columns([8, 4])
        c_msg.info("No prediction model is trained for this dataset yet.")
        if c_btn.button("Train Prediction Model Now", type="primary", use_container_width=True):
            job = enqueue_forecast_training(
                ds_id, {"model_types": ["RandomForest", "XGBoost", "SeasonalETS"], "horizon_hours": 48}
            )
            if wait_for_job_ui(job["job_id"], label="Training AI prediction models"):
                st.rerun()

    # Verified Monthly Billing Summary (kept strictly separate from hourly telemetry)
    if bill_summary.get("confirmed_bill_count", 0) > 0:
        cost_str = ", ".join(f"{c} {v:,.2f}" for c, v in bill_summary["total_cost_by_currency"].items()) or "N/A"
        st.success(
            f"**Verified Monthly Bills ({bill_summary['confirmed_bill_count']} confirmed):** "
            f"{bill_summary['total_billed_kwh']:,.1f} kWh total · Spend: {cost_str} · "
            f"Est. CO2: {bill_summary['estimated_carbon_kg']:,.1f} kg  "
            "*(Monthly bill totals are tracked separately from hourly building predictions.)*"
        )

    c_dem, c_tips = st.columns([8, 4], gap="medium")
    with c_dem:
        win_choice = st.radio("Chart Time Window", ["Last 48 hrs", "Last 96 hrs", "All Data"], horizontal=True, index=1, label_visibility="collapsed")
        sliced = series[-48:] if win_choice == "Last 48 hrs" else (series[-96:] if win_choice == "Last 96 hrs" else series)
        st.plotly_chart(
            build_forecast_figure(sliced, title="Actual vs. Predicted Electricity Usage", height=365),
            use_container_width=True,
        )
    with c_tips:
        st.markdown('<div class="gs-panel"><div class="gs-panel-title">Energy-Saving Summary</div>', unsafe_allow_html=True)
        for ins in ov["insights"][:3]:
            st.markdown(
                f'<div class="gs-insight-item">'
                f'<div class="gs-insight-head">{html.escape(ins["category"])} · {html.escape(ins["title"])}</div>'
                f'<div class="gs-insight-body">{html.escape(ins["detail"])}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    # Smart Energy Alert System Panel
    st.markdown('<div class="gs-panel"><div class="gs-panel-title">Smart Energy Alerts</div>', unsafe_allow_html=True)
    st_counts = smart_alerts["status_counts"]
    st.caption(
        f"Open: {st_counts.get('Open', 0)} · Investigating: {st_counts.get('Investigating', 0)} · "
        f"Resolved: {st_counts.get('Resolved', 0)} · "
        f"Duplicate ongoing spikes grouped automatically: {smart_alerts.get('duplicates_prevented_count', 0)}"
    )

    tab_active, tab_high, tab_hist = st.tabs(
        [
            f"Active Alerts ({smart_alerts['active_count']})",
            f"High-Priority Alerts ({smart_alerts['high_priority_count']})",
            f"Recent Alert History ({smart_alerts['total_alerts']})",
        ]
    )
    with tab_active:
        active_list = smart_alerts["active_alerts"]
        if not active_list:
            render_empty_state("No Active Alerts", "All unusual usage spikes are resolved or none were triggered.")
        else:
            _render_alert_rows(active_list[:8])

    with tab_high:
        hp_list = smart_alerts["high_priority_alerts"]
        if not hp_list:
            render_empty_state("No High-Priority Alerts", "There are no active Critical or High severity alerts right now.")
        else:
            _render_alert_rows(hp_list[:8])

    with tab_hist:
        hist_list = smart_alerts["recent_history"]
        if not hist_list:
            render_empty_state("All Clear", "No smart energy alerts have been generated for this dataset.")
        else:
            _render_alert_rows(hist_list[:12])

    if is_privileged:
        cfg = smart_alerts["threshold_config"]
        c_cfg, c_tri = st.columns(2, gap="medium")
        with c_cfg:
            with st.expander("Alert Threshold Settings (Operator / Admin)", expanded=False):
                use_kwh_lim = st.checkbox(
                    "Set Maximum Usage Limit (kWh per reading)",
                    value=cfg.get("max_kwh_threshold") is not None,
                    key=f"alert_use_kwh_{ds_id}",
                )
                default_kwh = float(cfg.get("max_kwh_threshold") or cfg.get("suggested_kwh_threshold") or 180.0)
                max_kwh_val = st.number_input(
                    "Max Energy Limit (kWh)",
                    min_value=1.0,
                    value=default_kwh,
                    step=10.0,
                    disabled=not use_kwh_lim,
                    key=f"alert_max_kwh_{ds_id}",
                )
                use_kw_lim = st.checkbox(
                    "Set Maximum Power Limit (kW)",
                    value=cfg.get("max_kw_threshold") is not None,
                    key=f"alert_use_kw_{ds_id}",
                )
                default_kw = float(cfg.get("max_kw_threshold") or 200.0)
                max_kw_val = st.number_input(
                    "Max Power Limit (kW)",
                    min_value=1.0,
                    value=default_kw,
                    step=10.0,
                    disabled=not use_kw_lim,
                    key=f"alert_max_kw_{ds_id}",
                )
                surge_pct = st.slider(
                    "Sudden Increase Trigger (% above recent hours)",
                    min_value=15,
                    max_value=200,
                    value=int(cfg.get("sudden_increase_pct", 45)),
                    step=5,
                    key=f"alert_surge_{ds_id}",
                )
                cooldown_h = st.slider(
                    "Duplicate Suppression Window (hours)",
                    min_value=1,
                    max_value=12,
                    value=int(cfg.get("cooldown_hours", 3)),
                    key=f"alert_cooldown_{ds_id}",
                )
                b1, b2 = st.columns(2)
                if b1.button("Save Thresholds & Check Alerts", type="primary", use_container_width=True):
                    update_smart_alert_config(
                        ds_id,
                        {
                            "max_kwh_threshold": float(max_kwh_val) if use_kwh_lim else None,
                            "max_kw_threshold": float(max_kw_val) if use_kw_lim else None,
                            "sudden_increase_pct": float(surge_pct),
                            "cooldown_hours": int(cooldown_h),
                            "enabled": True,
                        },
                    )
                    st.success("Alert thresholds saved and dataset evaluated.")
                    st.rerun()
                if b2.button("Re-Check Alerts Now", use_container_width=True):
                    res = evaluate_smart_alerts(ds_id)
                    st.success(f"Evaluated alerts ({res['alerts']['active_alerts']} active).")
                    st.rerun()

        with c_tri:
            all_editable = smart_alerts["recent_history"]
            if all_editable:
                with st.expander("Update Alert Status (Open / Investigating / Resolved)", expanded=False):
                    sel_alert_id = st.selectbox(
                        "Select Alert",
                        options=[a["id"] for a in all_editable],
                        format_func=lambda aid: next(
                            f"#{a['id']} · {str(a['alert_time'])[:16].replace('T', ' ')} · {a['severity']} ({a['status']})"
                            for a in all_editable
                            if a["id"] == aid
                        ),
                        key=f"alert_sel_{ds_id}",
                    )
                    sel_a = next(a for a in all_editable if a["id"] == sel_alert_id)
                    new_stat = st.selectbox(
                        "Alert Status",
                        ["Open", "Investigating", "Resolved"],
                        index=["Open", "Investigating", "Resolved"].index(sel_a["status"]),
                        key=f"alert_stat_{ds_id}",
                    )
                    note_txt = st.text_area(
                        "Notes",
                        value=sel_a.get("operator_note") or "",
                        height=68,
                        key=f"alert_note_{ds_id}",
                    )
                    if st.button("Save Smart Alert Status", type="primary", use_container_width=True):
                        update_smart_alert_status(sel_a["id"], new_stat, note_txt)
                        st.success(f"Alert #{sel_a['id']} marked as {new_stat}.")
                        st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)
