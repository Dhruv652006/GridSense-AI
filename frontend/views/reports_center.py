"""Workspace 10: Reports Center — Data Ingestion, Simulator & PDF/CSV Exports."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import streamlit as st

from frontend.api_client import (
    delete_dataset,
    download_report_bytes,
    enqueue_forecast_training,
    enqueue_optimization,
    enqueue_report,
    fetch_bill_providers,
    fetch_datasets,
    fetch_reports,
    get_cache_version,
    run_anomaly_detection,
    simulate_new_dataset,
    submit_manual_dataset,
    update_bill_settings,
    upload_csv_dataset,
)
from frontend.components.ui import render_workspace_header, wait_for_job_ui
from frontend.views import access_control, bill_scanner


def _default_manual_df() -> pd.DataFrame:
    start = datetime.now().replace(minute=0, second=0, microsecond=0) - timedelta(hours=35)
    rows = []
    zones = ["Classroom_1", "Computer_Lab", "Main_Office"]
    devices = ["AC_Unit", "Computers", "Lights"]
    for i in range(36):
        ts = start + timedelta(hours=i)
        hr = ts.hour
        base = 18.0 if (hr < 7 or hr >= 21) else 34.0
        if i == 26:
            base = 62.0  # example spike users can keep or edit
        rows.append(
            {
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "energy_consumption": round(base + (hr % 5) * 1.5, 2),
                "building_zone": zones[i % len(zones)],
                "equipment": devices[i % len(devices)],
            }
        )
    return pd.DataFrame(rows)


def render(dataset: dict) -> None:
    ds_id = int(dataset["id"])
    user = st.session_state.get("gs_user") or {}
    role = str(user.get("role", "Viewer"))
    is_admin = role == "Admin"
    is_privileged = role in ("Admin", "Operator")

    render_workspace_header(
        "Data & Reports",
        "Scan electricity bills with AI, enter your own readings without CSV, upload CSV files, and download reports.",
        badge_text=f"Using Data #{ds_id}",
        badge_variant="info",
    )

    tab_names = [
        "AI Electricity Bill Scanner",
        "Enter My Own Data (No CSV)",
        "Download Reports (PDF / CSV)",
        "Upload CSV & Simulator",
    ]
    if is_admin:
        tab_names.append("Advanced Settings (Admin)")

    tabs = st.tabs(tab_names)
    tab_scanner = tabs[0]
    tab_manual = tabs[1]
    tab_exp = tabs[2]
    tab_data = tabs[3]

    with tab_scanner:
        bill_scanner.render(user_role=role)

    with tab_manual:
        st.markdown("### Put Your Own Electricity Data (Anyone Can Use This)")
        st.caption("No Excel, no CSV file, and no Admin login needed. Pick the easiest way below:")

        input_mode = st.radio(
            "How do you want to enter your numbers?",
            [
                "Option A: Just Type 4 Daily Numbers (Easiest)",
                "Option B: Type a List of Hourly Numbers (e.g. 20, 25, 30...)",
                "Option C: Edit Table Row by Row",
            ],
            horizontal=False,
        )

        if input_mode == "Option A: Just Type 4 Daily Numbers (Easiest)":
            m_name = st.text_input("Building Name", value="My_Building")
            c1, c2, c3, c4 = st.columns(4)
            morn_kwh = c1.number_input("Morning (6 AM–12 PM) kWh", min_value=1.0, max_value=5000.0, value=28.0, step=1.0)
            aft_kwh = c2.number_input("Afternoon (12 PM–6 PM) kWh", min_value=1.0, max_value=5000.0, value=45.0, step=1.0)
            eve_kwh = c3.number_input("Evening (6 PM–10 PM) kWh", min_value=1.0, max_value=5000.0, value=34.0, step=1.0)
            night_kwh = c4.number_input("Night (10 PM–6 AM) kWh", min_value=1.0, max_value=5000.0, value=16.0, step=1.0)

            d_col1, d_col2 = st.columns(2)
            num_days = d_col1.slider("How many days?", min_value=2, max_value=30, value=7)
            start_date = d_col2.date_input("Start Date", value=datetime.now().date() - timedelta(days=7))

            if st.button("Use My Numbers Now", type="primary"):
                start_dt = datetime.combine(start_date, datetime.min.time())
                rows = []
                for h_idx in range(num_days * 24):
                    ts = start_dt + timedelta(hours=h_idx)
                    hr = ts.hour
                    if 6 <= hr < 12:
                        val = morn_kwh
                    elif 12 <= hr < 18:
                        val = aft_kwh
                    elif 18 <= hr < 22:
                        val = eve_kwh
                    else:
                        val = night_kwh
                    rows.append(
                        {
                            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                            "energy_consumption": round(float(val), 2),
                        }
                    )
                with st.spinner("Saving your numbers and running charts, spikes & AI predictions..."):
                    res = submit_manual_dataset(
                        {
                            "name": m_name.strip() or "My_Building",
                            "readings": rows,
                            "auto_analyze": True,
                        }
                    )
                new_id = res["dataset"]["id"]
                st.session_state["active_dataset_id"] = new_id
                st.success(f"Done! Your data (#{new_id}: {res['dataset']['name']}) is now active on Home Dashboard.")
                st.rerun()

        elif input_mode == "Option B: Type a List of Hourly Numbers (e.g. 20, 25, 30...)":
            list_name = st.text_input("Name Your Data", value="My_Hourly_Numbers")
            start_date_b = st.date_input("Starting Date", value=datetime.now().date() - timedelta(days=2))
            raw_nums = st.text_area(
                "Type your electricity numbers (kWh) separated by commas or spaces (at least 10 numbers; 32+ unlocks AI predictions):",
                value="18, 17, 16, 16, 18, 22, 26, 31, 35, 38, 42, 45, 44, 43, 41, 39, 36, 33, 29, 25, 22, 20, 19, 18, 18, 17, 64, 17, 19, 23, 28, 34, 38, 41, 43, 42",
                height=110,
            )
            if st.button("Analyze My Numbers", type="primary"):
                tokens = [t.strip() for t in raw_nums.replace("\n", ",").replace(" ", ",").split(",") if t.strip()]
                parsed_vals = []
                bad_tokens = []
                for tok in tokens:
                    try:
                        v = float(tok)
                        if v > 0:
                            parsed_vals.append(v)
                        else:
                            bad_tokens.append(tok)
                    except ValueError:
                        bad_tokens.append(tok)

                if bad_tokens:
                    st.error(f"Please type only positive numbers. Could not read: {', '.join(bad_tokens[:5])}")
                elif len(parsed_vals) < 10:
                    st.warning(f"Please enter at least 10 numbers (you entered {len(parsed_vals)}).")
                else:
                    start_dt = datetime.combine(start_date_b, datetime.min.time())
                    rows = [
                        {
                            "timestamp": (start_dt + timedelta(hours=i)).strftime("%Y-%m-%d %H:%M:%S"),
                            "energy_consumption": round(float(v), 3),
                        }
                        for i, v in enumerate(parsed_vals)
                    ]
                    with st.spinner("Saving your numbers and checking for unusual spikes..."):
                        res = submit_manual_dataset(
                            {
                                "name": list_name.strip() or "My_Hourly_Numbers",
                                "readings": rows,
                                "auto_analyze": True,
                            }
                        )
                    new_id = res["dataset"]["id"]
                    st.session_state["active_dataset_id"] = new_id
                    st.success(f"Done! Saved {len(parsed_vals)} readings (#{new_id}: {res['dataset']['name']}). Open Home Dashboard to view!")
                    st.rerun()

        else:
            m_name = st.text_input("Give Your Data a Name", value="My_Building_Readings")
            if "manual_editor_df" not in st.session_state:
                st.session_state["manual_editor_df"] = _default_manual_df()

            if st.button("Reset Table to Starter Numbers"):
                st.session_state["manual_editor_df"] = _default_manual_df()
                st.rerun()

            edited_df = st.data_editor(
                st.session_state["manual_editor_df"],
                num_rows="dynamic",
                use_container_width=True,
                height=320,
                column_config={
                    "timestamp": st.column_config.TextColumn("Date & Time", required=True),
                    "energy_consumption": st.column_config.NumberColumn(
                        "Electricity Used (kWh)", min_value=0.1, step=0.5, required=True
                    ),
                    "building_zone": st.column_config.TextColumn("Room / Area (Optional)"),
                    "equipment": st.column_config.TextColumn("Device (Optional)"),
                },
            )

            if st.button("Save & Use My Table", type="primary"):
                clean_rows = []
                for _, r in edited_df.iterrows():
                    ts_val = str(r.get("timestamp") or "").strip()
                    en_val = pd.to_numeric(r.get("energy_consumption"), errors="coerce")
                    if not ts_val or pd.isna(en_val) or float(en_val) <= 0:
                        continue
                    z_val = str(r.get("building_zone") or "").strip()
                    e_val = str(r.get("equipment") or "").strip()
                    clean_rows.append(
                        {
                            "timestamp": ts_val,
                            "energy_consumption": float(en_val),
                            "building_zone": z_val or None,
                            "equipment": e_val or None,
                        }
                    )
                if len(clean_rows) < 10:
                    st.warning("Please enter at least 10 valid rows with Date & Time and positive kWh values.")
                else:
                    with st.spinner("Saving your data, checking unusual spikes, and updating charts..."):
                        res = submit_manual_dataset(
                            {
                                "name": m_name.strip() or "My_Building_Readings",
                                "readings": clean_rows,
                                "auto_analyze": True,
                            }
                        )
                    new_id = res["dataset"]["id"]
                    st.session_state["active_dataset_id"] = new_id
                    st.session_state["manual_editor_df"] = edited_df
                    st.success(f"Saved your data (#{new_id}: {res['dataset']['name']})! Check Home Dashboard to see your results.")
                    st.rerun()

    with tab_exp:
        st.markdown("### Create a Downloadable Report")
        if not is_privileged:
            st.info("Viewers can download any generated reports below. Sign in as Operator or Admin to create new PDF/CSV exports.")
        else:
            b1, b2, b3, b4, b5 = st.columns(5)
            triggers = [
                (b1, "Summary PDF Report", "pdf"),
                (b2, "Hourly Usage CSV", "csv_series"),
                (b3, "Unusuality Detected CSV", "csv_anomalies"),
                (b4, "Predictions CSV", "csv_forecasts"),
                (b5, "Savings Plan CSV", "csv_optimization"),
            ]
            for col, label, r_type in triggers:
                if col.button(label, type="primary" if r_type == "pdf" else "secondary", use_container_width=True):
                    job = enqueue_report(ds_id, r_type)
                    done = wait_for_job_ui(job["job_id"], label=f"Creating {label}")
                    if done:
                        st.success(f"Ready: {done['result']['title']}")
                        st.rerun()

            if st.button("Create Text Summary (.md)"):
                job = enqueue_report(ds_id, "markdown")
                done = wait_for_job_ui(job["job_id"], label="Creating text summary")
                if done:
                    st.rerun()

        st.markdown("### Ready to Download")
        reports = fetch_reports(ds_id)
        if not reports:
            st.info("No reports created yet. Click any button above to make one.")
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
        if not is_admin:
            st.info(
                "CSV uploads and synthetic campus generation require Admin access. "
                "Viewers can still scan electricity bills in 'AI Electricity Bill Scanner' or enter numbers in 'Enter My Own Data (No CSV)'."
            )
            return

        c_up, c_sim = st.columns(2, gap="medium")
        with c_up:
            st.markdown('<div class="gs-panel"><div class="gs-panel-title">Upload Your Electricity CSV File</div>', unsafe_allow_html=True)
            st.caption("Must include: `timestamp`, `energy_consumption`. Optional: `building_zone`, `equipment`, `outdoor_temp_c`, `occupancy_pct`.")
            up_file = st.file_uploader("Choose CSV File", type=["csv"])
            auto_enrich = st.checkbox("Automatically find spikes and train AI after upload", value=True)
            if up_file is not None and st.button("Upload & Use This CSV", type="primary"):
                res = upload_csv_dataset(up_file.name, up_file.getvalue())
                new_id = res["dataset"]["id"]
                if auto_enrich:
                    run_anomaly_detection(new_id, 0.03, 3.0)
                    job = enqueue_forecast_training(new_id, {"model_types": ["RandomForest", "XGBoost"], "horizon_hours": 48})
                    wait_for_job_ui(job["job_id"], label="Training AI models on your CSV")
                st.session_state["active_dataset_id"] = new_id
                st.success(f"Uploaded dataset #{new_id}: {res['dataset']['name']}")
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

        with c_sim:
            st.markdown('<div class="gs-panel"><div class="gs-panel-title">Create Sample Building Data</div>', unsafe_allow_html=True)
            sim_name = st.text_input("Name", value="Apex_Campus_Simulated.csv")
            s1, s2 = st.columns(2)
            sim_days = s1.slider("Number of Days", 14, 120, 45)
            sim_kw = s2.number_input("Normal Power (kW)", 30.0, 1000.0, 155.0, 10.0)
            sim_anom = st.slider("Extra Spikes Rate", 0.01, 0.10, 0.03, 0.01)
            sim_zones = st.checkbox("Include 4 Floors, 8 Rooms & 16 Devices", value=True)
            if st.button("Create Sample Data", type="primary"):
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
                wait_for_job_ui(j_fc["job_id"], label="Training AI models on sample data")
                j_opt = enqueue_optimization(new_id, {})
                wait_for_job_ui(j_opt["job_id"], label="Creating sample savings plan")
                st.session_state["active_dataset_id"] = new_id
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("### Saved Building Files")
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

    if is_admin:
        with tabs[4]:
            st.markdown("### Bill Scanner Providers & Retention Settings (Admin)")
            try:
                provs = fetch_bill_providers()
                st.dataframe(pd.DataFrame(provs), use_container_width=True, hide_index=True)
            except Exception as exc:
                st.warning(f"Could not load providers: {exc}")

            c_ret1, c_ret2, c_ret3 = st.columns(3)
            ret_days = c_ret1.number_input("Document Retention (Days)", min_value=7, max_value=3650, value=365)
            max_mb = c_ret2.number_input("Max Bill Size (MB)", min_value=1, max_value=25, value=10)
            if c_ret3.button("Save Bill Settings & Clean Expired", type="primary"):
                res_s = update_bill_settings({"retention_days": int(ret_days), "max_file_mb": int(max_mb)})
                st.success(f"Updated settings. Expired bills purged: {res_s['purged_expired_bills']}")

            st.divider()
            access_control.render(dataset)
