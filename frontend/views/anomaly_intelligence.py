"""Workspace 5: Anomaly Intelligence — Envelope Timeline, Polar Radar & Triage."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import (
    fetch_anomalies,
    get_cache_version,
    run_anomaly_detection,
    update_anomaly_status,
)
from frontend.components.charts import style_fig
from frontend.components.ui import (
    render_empty_state,
    render_telemetry_strip,
    render_workspace_header,
    status_pill_html,
)
from frontend.theme import get_palette


def render(dataset: dict) -> None:
    ds_id = int(dataset["id"])

    render_workspace_header(
        "Anomaly Intelligence",
        "Ensemble Isolation Forest + Contextual MAD Z-Score + Forecast Residual detection with operational envelope & triage.",
        badge_text="Ensemble Active",
        badge_variant="info",
    )

    with st.expander("Re-Run Ensemble Anomaly Detector", expanded=False):
        c1, c2, c3 = st.columns([4, 4, 3])
        with c1:
            contam = st.slider("Isolation Forest Contamination", 0.005, 0.12, 0.03, 0.005)
        with c2:
            z_thr = st.slider("Statistical Robust Z-Threshold", 2.0, 4.5, 3.0, 0.1)
        with c3:
            st.write("")
            if st.button("Scan Dataset Now", type="primary"):
                res = run_anomaly_detection(ds_id, contam, z_thr)
                st.success(f"Ensemble scan complete: {res['total_flagged']} anomalies flagged.")
                st.rerun()

    f1, f2, f3 = st.columns([3, 3, 2])
    with f1:
        sev_filter = st.selectbox("Filter Severity", ["All", "Critical", "High", "Medium", "Low"])
    with f2:
        stat_filter = st.selectbox("Filter Triage Status", ["All", "Open", "Investigating", "Resolved"])
    with f3:
        page_num = st.number_input("Page", min_value=1, value=1, step=1)

    anom_data = fetch_anomalies(ds_id, int(page_num), 20, sev_filter, stat_filter, get_cache_version())
    sev_c = anom_data["severity_counts"]
    stat_c = anom_data["status_counts"]

    render_telemetry_strip(
        [
            {"label": "Filtered / Total", "value": f"{anom_data['total']}", "sub": f"Page {anom_data['page']} of {anom_data['total_pages']}", "accent": "cyan"},
            {"label": "Critical & High", "value": f"{sev_c.get('Critical', 0) + sev_c.get('High', 0)}", "sub": f"Critical: {sev_c.get('Critical', 0)} · High: {sev_c.get('High', 0)}", "accent": "coral"},
            {"label": "Medium & Low", "value": f"{sev_c.get('Medium', 0) + sev_c.get('Low', 0)}", "sub": f"Medium: {sev_c.get('Medium', 0)} · Low: {sev_c.get('Low', 0)}", "accent": "amber"},
            {"label": "Open / Investigating", "value": f"{stat_c.get('Open', 0)} / {stat_c.get('Investigating', 0)}", "sub": f"Resolved: {stat_c.get('Resolved', 0)}", "accent": "teal"},
        ]
    )

    tl = anom_data["timeline_series"]
    p = get_palette()
    c_tl, c_pol = st.columns([8, 4], gap="medium")
    with c_tl:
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
                        name="Expected Normal Envelope",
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
                        name="Flagged Anomaly",
                        marker=dict(color=p["coral"], size=9, symbol="diamond", line=dict(color=p["text"], width=1)),
                    )
                )
            st.plotly_chart(style_fig(fig, title="Anomaly Timeline vs Expected Operational Envelope (Last 240 Intervals)", height=350), use_container_width=True)

    with c_pol:
        items_all = anom_data["items"]
        hr_counts = [0] * 24
        for a in items_all:
            h = int(a["drivers"].get("hour", 0))
            hr_counts[h] += 1
        fig_pol = go.Figure(
            go.Barpolar(
                r=hr_counts,
                theta=[f"{h:02d}:00" for h in range(24)],
                marker_color=p["coral"],
                opacity=0.82,
            )
        )
        fig_pol.update_layout(
            title=dict(text="24h Anomaly Clock Distribution", font=dict(size=14, color=p["text"]), x=0.02),
            height=350,
            paper_bgcolor=p["surface"],
            polar=dict(bgcolor=p["canvas"], radialaxis=dict(gridcolor=p["grid"], tickfont=dict(color=p["muted"])), angularaxis=dict(gridcolor=p["grid"], tickfont=dict(color=p["text"], size=10))),
            margin=dict(l=30, r=30, t=50, b=30),
        )
        st.plotly_chart(fig_pol, use_container_width=True)

    items = anom_data["items"]
    if not items:
        render_empty_state("No Matching Anomalies", "Adjust severity/status filters or run a fresh ensemble scan.")
        return

    col_tbl, col_inv = st.columns([7, 5], gap="medium")
    with col_tbl:
        df_tbl = pd.DataFrame(
            [
                {
                    "ID": a["id"],
                    "Timestamp": a["timestamp"][:16].replace("T", " "),
                    "Actual kWh": round(a["actual_kwh"], 2),
                    "Expected Band": f"{a['expected_min_kwh']:.1f}–{a['expected_max_kwh']:.1f}",
                    "Z-Score": a["z_score"],
                    "Severity": a["severity"],
                    "Status": a["status"],
                    "Type": a["anomaly_type"],
                }
                for a in items
            ]
        )
        st.dataframe(df_tbl, use_container_width=True, hide_index=True, height=380)

    with col_inv:
        sel_id = st.selectbox(
            "Investigate Anomaly Event",
            options=[a["id"] for a in items],
            format_func=lambda aid: next(
                f"#{a['id']} · {a['timestamp'][:16].replace('T', ' ')} ({a['severity']})"
                for a in items
                if a["id"] == aid
            ),
        )
        sel = next(a for a in items if a["id"] == sel_id)
        drv = sel.get("drivers", {})
        st.markdown(
            f'<div class="gs-panel">'
            f'<div class="gs-panel-title"><span>Event #{sel["id"]} · {sel["anomaly_type"]}</span>{status_pill_html(sel["severity"])}</div>'
            f'<div style="font-size:0.85rem;color:var(--gs-text);margin-bottom:0.65rem;">{sel["explanation"]}</div>'
            f'<div style="font-family:JetBrains Mono,monospace;font-size:0.8rem;color:var(--gs-accent);">'
            f'Detectors: {sel["detector_source"]} | Score: {sel["anomaly_score"]} | Dev: {drv.get("deviation_pct", 0):+.1f}%'
            f"</div></div>",
            unsafe_allow_html=True,
        )
        new_status = st.selectbox(
            "Triage Status",
            ["Open", "Investigating", "Resolved"],
            index=["Open", "Investigating", "Resolved"].index(sel["status"]),
        )
        note = st.text_area("Operator Investigation Note", value=sel.get("operator_note") or "", height=85)
        if st.button("Save Investigation Update", type="primary"):
            update_anomaly_status(sel["id"], new_status, note)
            st.success("Anomaly triage state updated.")
            st.rerun()
