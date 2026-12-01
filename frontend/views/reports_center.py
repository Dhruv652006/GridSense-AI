"""Workspace 10: Reports Center — Data Ingestion, Simulator & PDF/CSV Exports."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import (
    delete_dataset,
    download_report_bytes,
    enqueue_forecast_training,
    enqueue_optimization,
    enqueue_report,
    fetch_datasets,
    fetch_reports,
    get_cache_version,
    run_anomaly_detection,
    simulate_new_dataset,
    upload_csv_dataset,
)
from frontend.components.ui import render_workspace_header, wait_for_job_ui


def render(dataset: dict) -> None:
    ds_id = int(dataset["id"])

    render_workspace_header(
        "Reports & Data Center",
        "Manage building datasets, generate synthetic telemetry, and export executive PDF & CSV bundles asynchronously.",
        badge_text=f"Active Dataset #{ds_id}",
        badge_variant="info",
    )

    tab_exp, tab_data = st.tabs(["Export Reports (PDF / CSV / MD)", "Data Ingestion & Simulator"])

    with tab_exp:
        st.markdown("### Generate Analytical Report (Background Export)")
        b1, b2, b3, b4, b5 = st.columns(5)
        triggers = [
            (b1, "Executive PDF Report", "pdf"),
            (b2, "Energy Series CSV", "csv_series"),
            (b3, "Anomalies CSV", "csv_anomalies"),
            (b4, "Forecasts CSV", "csv_forecasts"),
            (b5, "Optimization CSV", "csv_optimization"),
        ]
        for col, label, r_type in triggers:
            if col.button(label, type="primary" if r_type == "pdf" else "secondary", use_container_width=True):
                job = enqueue_report(ds_id, r_type)
                done = wait_for_job_ui(job["job_id"], label=f"Generating {label}")
                if done:
                    st.success(f"Generated: {done['result']['title']}")
                    st.rerun()

        if st.button("Generate Markdown Audit Brief"):
            job = enqueue_report(ds_id, "markdown")
            done = wait_for_job_ui(job["job_id"], label="Generating Markdown Audit")
            if done:
                st.rerun()

        st.markdown("### Available Downloads")
        reports = fetch_reports(ds_id)
        if not reports:
            st.info("No exported artifacts for this dataset yet. Click any export button above.")
        else:
            for r in reports[:12]:
                c_info, c_dl = st.columns([9, 3])
                c_info.markdown(
                    f"**{r['title']}**  \n"
                    f"<span style='font-size:0.8rem;color:var(--gs-muted);'>Type: `{r['report_type']}` · Size: {r['file_size_bytes']:,} bytes · Created: {r['created_at'][:19].replace('T', ' ')}</span>",
                    unsafe_allow_html=True,
                )
                ext = "pdf" if r["report_type"] == "pdf" else ("md" if r["report_type"] == "markdown" else "csv")
                mime = "application/pdf" if ext == "pdf" else ("text/markdown" if ext == "md" else "text/csv")
                file_bytes = download_report_bytes(r["id"])
                c_dl.download_button(
                    label=f"Download .{ext.upper()}",
                    data=file_bytes,
                    file_name=f"gridsense_{r['report_type']}_ds{ds_id}.{ext}",
                    mime=mime,
                    key=f"dl_rep_{r['id']}",
                    use_container_width=True,
                )

    with tab_data:
        c_up, c_sim = st.columns(2, gap="medium")
        with c_up:
            st.markdown('<div class="gs-panel"><div class="gs-panel-title">Upload Building Telemetry CSV</div>', unsafe_allow_html=True)
            st.caption("Required columns: `timestamp`, `energy_consumption`. Optional: `building_zone`, `equipment`, `outdoor_temp_c`, `occupancy_pct`.")
            up_file = st.file_uploader("Select CSV File", type=["csv"])
            auto_enrich = st.checkbox("Auto-run anomaly scan & baseline ML training after upload", value=True)
            if up_file is not None and st.button("Ingest Uploaded CSV", type="primary"):
                res = upload_csv_dataset(up_file.name, up_file.getvalue())
                new_id = res["dataset"]["id"]
                if auto_enrich:
                    run_anomaly_detection(new_id, 0.03, 3.0)
                    job = enqueue_forecast_training(new_id, {"model_types": ["RandomForest", "XGBoost"], "horizon_hours": 48})
                    wait_for_job_ui(job["job_id"], label="Training initial models on uploaded CSV")
                st.session_state["active_dataset_id"] = new_id
                st.success(f"Ingested dataset #{new_id}: {res['dataset']['name']}")
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

        with c_sim:
            st.markdown('<div class="gs-panel"><div class="gs-panel-title">Generate Synthetic Smart Campus Dataset</div>', unsafe_allow_html=True)
            sim_name = st.text_input("Dataset Name", value="Apex_Campus_Simulated.csv")
            s1, s2 = st.columns(2)
            sim_days = s1.slider("Days", 14, 120, 45)
            sim_kw = s2.number_input("Base Load (kW)", 30.0, 1000.0, 155.0, 10.0)
            sim_anom = st.slider("Injected Anomaly Rate", 0.01, 0.10, 0.03, 0.01)
            sim_zones = st.checkbox("Include 4-Floor / 8-Zone / 16-Equipment Topology", value=True)
            if st.button("Create & Enrich Simulated Dataset", type="primary"):
                res = simulate_new_dataset(
                    {
                        "name": sim_name,
                        "days": int(sim_days),
                        "interval_minutes": 60,
                        "base_load_kw": float(sim_kw),
                        "include_zones": sim_zones,
                        "anomaly_rate": float(sim_anom),
                        "seed": 101,
                    }
                )
                new_id = res["dataset"]["id"]
                run_anomaly_detection(new_id, float(sim_anom), 3.0)
                j_fc = enqueue_forecast_training(new_id, {"model_types": ["RandomForest", "XGBoost", "SeasonalETS"], "horizon_hours": 48})
                wait_for_job_ui(j_fc["job_id"], label="Training ML models on simulated building")
                j_opt = enqueue_optimization(new_id, {})
                wait_for_job_ui(j_opt["job_id"], label="Solving baseline MILP optimization")
                st.session_state["active_dataset_id"] = new_id
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("### Registered Datasets")
        ds_list = fetch_datasets(get_cache_version())["items"]
        for d in ds_list:
            dc1, dc2 = st.columns([10, 2])
            dc1.markdown(
                f"**#{d['id']} — {d['name']}** (`{d['source_type']}`) · {d['unique_timestamps']} intervals · "
                f"{d['start_ts'][:10]} to {d['end_ts'][:10]}"
            )
            if len(ds_list) > 1 and dc2.button("Delete", key=f"del_ds_{d['id']}"):
                delete_dataset(d["id"])
                if st.session_state.get("active_dataset_id") == d["id"]:
                    st.session_state.pop("active_dataset_id", None)
                st.rerun()
