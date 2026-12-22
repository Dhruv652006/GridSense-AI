"""AI Electricity Bill Scanner UI (Sections A-E: Upload, Processing, Review, Confirm, History)."""

from __future__ import annotations

import html
import time
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from frontend.api_client import (
    APIClientError,
    bump_cache_version,
    confirm_bill_submission,
    fetch_bill_extraction,
    fetch_bill_history,
    fetch_bill_preview_bytes,
    fetch_bill_status,
    get_cache_version,
    review_bill_extraction,
    upload_bill_document,
)
from frontend.components.ui import status_pill_html


def _field_badge(field: Dict[str, Any]) -> str:
    status = field.get("verification_status", "missing")
    conf = float(field.get("confidence", 0.0) or 0.0)
    if status == "invalid":
        return '<span style="color:#f43f5e;font-size:0.76rem;font-weight:600;">Invalid — check value</span>'
    if status == "missing" or field.get("value") is None:
        return '<span style="color:#94a3b8;font-size:0.76rem;">Not found on bill</span>'
    if status == "confirmed":
        return '<span style="color:#10b981;font-size:0.76rem;font-weight:600;">Confirmed</span>'
    if status == "corrected":
        return '<span style="color:#38bdf8;font-size:0.76rem;font-weight:600;">Edited by you</span>'
    if status == "low_confidence" or conf < 0.65:
        return f'<span style="color:#f59e0b;font-size:0.76rem;font-weight:600;">Low confidence ({int(conf*100)}%)</span>'
    return f'<span style="color:#10b981;font-size:0.76rem;font-weight:600;">High confidence ({int(conf*100)}%)</span>'


def _quality_badge(quality: str) -> str:
    q = (quality or "").lower()
    if q == "complete":
        return '<span class="gs-pill gs-pill-ok">Data Quality: Complete</span>'
    if q == "partially complete":
        return '<span class="gs-pill gs-pill-warn">Data Quality: Partially complete</span>'
    return '<span class="gs-pill gs-pill-crit">Data Quality: Needs attention</span>'


def _opt_float(val: Any) -> float:
    try:
        return float(val) if val is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _opt_int(val: Any) -> int:
    try:
        return int(float(val)) if val is not None else 0
    except (TypeError, ValueError):
        return 0


def render(user_role: str = "Viewer") -> None:
    st.markdown("### AI Electricity Bill Scanner")
    st.caption(
        "Upload your electricity bill (BESCOM, MESCOM, HESCOM, GESCOM, CESC Karnataka, or any Indian/international bill). "
        "Nothing enters your verified data until you review and confirm it."
    )

    with st.expander("How to Use the Bill Scanner (Beginner Guide)", expanded=False):
        st.markdown(
            "1. **Upload** a clear photo (`JPG`, `JPEG`, `PNG`) or `PDF` of your electricity bill (up to 10 MB).\n"
            "2. **Review** the reading on the right next to your bill image—high-confidence fields appear in green, low-confidence in yellow, and missing fields are left blank.\n"
            "3. **Correct & Confirm** any missing or wrong numbers, then click **Confirm and Save**. Only confirmed bills update your monthly bill charts and carbon totals."
        )

    # --- SECTION A: UPLOAD ---
    st.markdown("#### 1. Upload Your Electricity Bill")
    up_col1, up_col2 = st.columns([8, 4])
    with up_col1:
        bill_file = st.file_uploader(
            "Drag and drop or browse your electricity bill",
            type=["pdf", "jpg", "jpeg", "png"],
            help="Supported formats: PDF, JPG, JPEG, PNG. Maximum size: 10 MB. Personal names and addresses are masked for privacy.",
            key="bill_scanner_uploader",
        )
    with up_col2:
        st.info("Supported: **PDF, JPG, JPEG, PNG**\n\nMax size: **10 MB**\n\nPersonal info is masked automatically.")

    if bill_file is not None and st.button("Scan This Electricity Bill", type="primary"):
        prog = st.progress(10, text="Uploading bill securely...")
        try:
            up_res = upload_bill_document(
                filename=bill_file.name,
                content_bytes=bill_file.getvalue(),
                content_type=bill_file.type or "application/octet-stream",
            )
            bill_id = int(up_res["bill_id"])
            st.session_state["active_bill_id"] = bill_id
            if up_res.get("duplicate_warning"):
                st.warning(up_res["duplicate_warning"])

            # --- SECTION B: PROCESSING ---
            stage_messages = [
                "Reading your bill",
                "Identifying electricity information",
                "Checking extracted values",
                "Preparing your results",
            ]
            for step_i in range(120):
                st_info = fetch_bill_status(bill_id)
                pct = int(st_info.get("progress_pct", 20))
                raw_stage = st_info.get("stage", "Reading your bill")
                friendly_msg = raw_stage if raw_stage in stage_messages else stage_messages[min(3, step_i // 4)]
                prog.progress(max(15, min(100, pct)), text=f"{friendly_msg} ({pct}%)")

                status_now = st_info.get("status")
                if status_now in ("Needs correction", "Awaiting confirmation", "Confirmed"):
                    prog.progress(100, text="Preparing your results (100%)")
                    time.sleep(0.25)
                    prog.empty()
                    bump_cache_version()
                    st.rerun()
                if status_now == "Failed":
                    prog.empty()
                    st.error(f"Could not read bill: {st_info.get('error_message') or 'Unknown error'}")
                    break
                time.sleep(0.35)
        except APIClientError as exc:
            prog.empty()
            st.error(str(exc))
        except Exception as exc:
            prog.empty()
            st.error(f"Upload failed: {exc}")

    # --- SECTION C & D: EXTRACTION RESULTS, REVIEW & CONFIRMATION ---
    active_bill_id: Optional[int] = st.session_state.get("active_bill_id")
    if active_bill_id is not None:
        try:
            detail = fetch_bill_extraction(int(active_bill_id))
            st.divider()
            st.markdown(
                f"#### 2. Review Extracted Information — `{html.escape(detail['original_filename'])}` "
                f"{status_pill_html(detail['status'])} {_quality_badge(detail['data_quality'])}",
                unsafe_allow_html=True,
            )

            if detail.get("duplicate_warning"):
                st.warning(f"Duplicate Bill Warning: {detail['duplicate_warning']}")
            for warn in detail.get("validation_warnings", []):
                st.warning(warn)

            st.caption(
                f"Submitted by **@{detail['owner_username']}** · "
                f"OCR: `{detail.get('ocr_engine') or 'N/A'}` · "
                f"Overall confidence: **{int(detail['overall_confidence'] * 100)}%**"
            )

            col_doc, col_form = st.columns([5, 7], gap="large")
            with col_doc:
                st.markdown("**Original Bill Preview (Private View)**")
                try:
                    img_bytes = fetch_bill_preview_bytes(int(active_bill_id))
                    st.image(img_bytes, use_container_width=True)
                except Exception as exc:
                    st.info(f"Preview unavailable: {exc}")
                with st.expander("View Masked OCR Text"):
                    st.text(detail.get("masked_ocr_preview") or "No OCR text recorded.")

            with col_form:
                ext = detail["extracted"]
                prov = ext["provider"]
                meter = ext["meter"]
                energy = ext["energy"]
                fin = ext["financial"]
                is_confirmed = detail["status"] == "Confirmed"

                edit_key = f"bill_edit_mode_{active_bill_id}"
                if edit_key not in st.session_state:
                    st.session_state[edit_key] = not is_confirmed

                btn_r1, btn_r2 = st.columns([4, 4])
                if is_confirmed and btn_r1.button("Edit Information", key=f"btn_enable_edit_{active_bill_id}"):
                    st.session_state[edit_key] = True
                    st.rerun()
                if btn_r2.button("Cancel / Close Review", key=f"btn_cancel_rev_{active_bill_id}"):
                    st.session_state.pop("active_bill_id", None)
                    st.rerun()

                disabled = not st.session_state[edit_key]

                with st.form(f"bill_review_form_{active_bill_id}"):
                    st.markdown("**Provider Information**")
                    p1, p2 = st.columns(2)
                    with p1:
                        st.markdown(_field_badge(prov["electricity_provider"]), unsafe_allow_html=True)
                        v_prov = st.text_input("Electricity Provider *", value=str(prov["electricity_provider"].get("value") or ""), disabled=disabled)
                        st.markdown(_field_badge(prov["country"]), unsafe_allow_html=True)
                        v_country = st.text_input("Country", value=str(prov["country"].get("value") or ""), disabled=disabled)
                        st.markdown(_field_badge(prov["bill_id_number"]), unsafe_allow_html=True)
                        v_bill_no = st.text_input("Bill Number (Masked)", value=str(prov["bill_id_number"].get("value") or ""), disabled=disabled)
                    with p2:
                        st.markdown(_field_badge(prov["state_region"]), unsafe_allow_html=True)
                        v_state = st.text_input("State / Region", value=str(prov["state_region"].get("value") or ""), disabled=disabled)
                        st.markdown(_field_badge(prov["tariff_category"]), unsafe_allow_html=True)
                        v_tariff = st.text_input("Tariff Category", value=str(prov["tariff_category"].get("value") or ""), disabled=disabled)

                    st.markdown("**Energy & Billing Period**")
                    e1, e2 = st.columns(2)
                    with e1:
                        st.markdown(_field_badge(energy["total_kwh"]), unsafe_allow_html=True)
                        v_kwh = st.number_input("Total Electricity Used (kWh) *", min_value=0.0, value=_opt_float(energy["total_kwh"].get("value")), step=1.0, disabled=disabled)
                        st.markdown(_field_badge(energy["billing_start_date"]), unsafe_allow_html=True)
                        v_sdate = st.text_input("Billing Start Date (YYYY-MM-DD) *", value=str(energy["billing_start_date"].get("value") or ""), disabled=disabled)
                        st.markdown(_field_badge(energy["previous_period_kwh"]), unsafe_allow_html=True)
                        v_prev_kwh = st.number_input("Previous Period (kWh)", min_value=0.0, value=_opt_float(energy["previous_period_kwh"].get("value")), step=1.0, disabled=disabled)
                    with e2:
                        st.markdown(_field_badge(energy["billing_days"]), unsafe_allow_html=True)
                        v_days = st.number_input("Billing Days", min_value=0, max_value=400, value=_opt_int(energy["billing_days"].get("value")), step=1, disabled=disabled)
                        st.markdown(_field_badge(energy["billing_end_date"]), unsafe_allow_html=True)
                        v_edate = st.text_input("Billing End Date (YYYY-MM-DD) *", value=str(energy["billing_end_date"].get("value") or ""), disabled=disabled)
                        st.markdown(_field_badge(energy["exported_kwh"]), unsafe_allow_html=True)
                        v_exp_kwh = st.number_input("Exported to Grid (kWh)", min_value=0.0, value=_opt_float(energy["exported_kwh"].get("value")), step=1.0, disabled=disabled)

                    st.markdown("**Meter Information**")
                    m1, m2 = st.columns(2)
                    with m1:
                        st.markdown(_field_badge(meter["meter_number"]), unsafe_allow_html=True)
                        v_meter = st.text_input("Meter Number", value=str(meter["meter_number"].get("value") or ""), disabled=disabled)
                        st.markdown(_field_badge(meter["previous_reading"]), unsafe_allow_html=True)
                        v_prev_rd = st.number_input("Previous Meter Reading", min_value=0.0, value=_opt_float(meter["previous_reading"].get("value")), step=1.0, disabled=disabled)
                    with m2:
                        st.markdown(_field_badge(meter["meter_multiplier"]), unsafe_allow_html=True)
                        v_mult = st.number_input("Meter Multiplier", min_value=0.0, value=_opt_float(meter["meter_multiplier"].get("value")) or 1.0, step=0.5, disabled=disabled)
                        st.markdown(_field_badge(meter["current_reading"]), unsafe_allow_html=True)
                        v_curr_rd = st.number_input("Current Meter Reading", min_value=0.0, value=_opt_float(meter["current_reading"].get("value")), step=1.0, disabled=disabled)

                    st.markdown("**Financial Summary**")
                    f1, f2 = st.columns(2)
                    with f1:
                        st.markdown(_field_badge(fin["currency"]), unsafe_allow_html=True)
                        v_curr = st.text_input("Currency (e.g. INR, USD)", value=str(fin["currency"].get("value") or ""), disabled=disabled)
                        st.markdown(_field_badge(fin["total_bill_amount"]), unsafe_allow_html=True)
                        v_tot_amt = st.number_input("Total Bill Amount", min_value=0.0, value=_opt_float(fin["total_bill_amount"].get("value")), step=1.0, disabled=disabled)
                        st.markdown(_field_badge(fin["energy_charges"]), unsafe_allow_html=True)
                        v_en_chg = st.number_input("Energy Charges", min_value=0.0, value=_opt_float(fin["energy_charges"].get("value")), step=1.0, disabled=disabled)
                    with f2:
                        st.markdown(_field_badge(fin["fixed_charges"]), unsafe_allow_html=True)
                        v_fix_chg = st.number_input("Fixed Charges", min_value=0.0, value=_opt_float(fin["fixed_charges"].get("value")), step=1.0, disabled=disabled)
                        st.markdown(_field_badge(fin["taxes"]), unsafe_allow_html=True)
                        v_taxes = st.number_input("Taxes", min_value=0.0, value=_opt_float(fin["taxes"].get("value")), step=1.0, disabled=disabled)
                        st.markdown(_field_badge(fin["payment_due_date"]), unsafe_allow_html=True)
                        v_due = st.text_input("Payment Due Date (YYYY-MM-DD)", value=str(fin["payment_due_date"].get("value") or ""), disabled=disabled)

                    save_edits = st.form_submit_button("Save Corrections", disabled=disabled)
                    if save_edits:
                        review_payload = {
                            "electricity_provider": v_prov or None,
                            "country": v_country or None,
                            "state_region": v_state or None,
                            "tariff_category": v_tariff or None,
                            "bill_id_number": v_bill_no or None,
                            "meter_number": v_meter or None,
                            "previous_reading": v_prev_rd if v_prev_rd > 0 else None,
                            "current_reading": v_curr_rd if v_curr_rd > 0 else None,
                            "meter_multiplier": v_mult if v_mult > 0 else None,
                            "total_kwh": v_kwh if v_kwh > 0 else None,
                            "billing_start_date": v_sdate or None,
                            "billing_end_date": v_edate or None,
                            "billing_days": int(v_days) if v_days > 0 else None,
                            "previous_period_kwh": v_prev_kwh if v_prev_kwh > 0 else None,
                            "exported_kwh": v_exp_kwh if v_exp_kwh > 0 else None,
                            "currency": v_curr or None,
                            "total_bill_amount": v_tot_amt if v_tot_amt > 0 else None,
                            "energy_charges": v_en_chg if v_en_chg > 0 else None,
                            "fixed_charges": v_fix_chg if v_fix_chg > 0 else None,
                            "taxes": v_taxes if v_taxes > 0 else None,
                            "payment_due_date": v_due or None,
                        }
                        try:
                            review_bill_extraction(int(active_bill_id), review_payload)
                            st.success("Corrections saved and re-checked!")
                            st.rerun()
                        except APIClientError as exc:
                            st.error(str(exc))

                if not is_confirmed:
                    st.markdown("**Final Confirmation**")
                    ack = st.checkbox(
                        "I reviewed the highlighted values above and confirm they match my electricity bill.",
                        key=f"ack_bill_{active_bill_id}",
                    )
                    if st.button("Confirm and Save to Verified Bills", type="primary", disabled=not ack, key=f"btn_confirm_bill_{active_bill_id}"):
                        try:
                            confirm_bill_submission(int(active_bill_id), confirm_accurate=True)
                            st.session_state[edit_key] = False
                            st.success("Verified electricity bill saved! Monthly billing dashboards have been updated.")
                            st.rerun()
                        except APIClientError as exc:
                            st.error(str(exc))
        except APIClientError as exc:
            st.error(str(exc))

    # --- SECTION E: SUBMISSION HISTORY ---
    st.divider()
    st.markdown("#### 3. Bill Submission History")
    try:
        hist = fetch_bill_history(get_cache_version())
        items = hist.get("items", [])
        if not items:
            st.info("No electricity bills uploaded yet.")
        else:
            df_h = pd.DataFrame(
                [
                    {
                        "Bill ID": it["bill_id"],
                        "File": it["original_filename"],
                        "Provider": it["provider_name"] or "Unknown",
                        "Billing Period": f"{it['billing_start_date'] or '?'} → {it['billing_end_date'] or '?'}",
                        "kWh": it["total_kwh"] if it["total_kwh"] is not None else "-",
                        "Amount": f"{it['currency'] or ''} {it['total_amount']:.2f}" if it["total_amount"] is not None else "-",
                        "Status": it["status"],
                        "Quality": it["data_quality"],
                        "Submitted By": f"@{it['owner_username']}",
                        "Uploaded": str(it["submitted_at"])[:16].replace("T", " "),
                    }
                    for it in items
                ]
            )
            st.dataframe(df_h, use_container_width=True, hide_index=True)

            pick_col1, pick_col2 = st.columns([6, 3])
            sel_bill = pick_col1.selectbox(
                "Open a Bill to Review or View Details",
                options=[it["bill_id"] for it in items],
                format_func=lambda bid: next(
                    f"#{b['bill_id']} · {b['original_filename']} ({b['status']})" for b in items if b["bill_id"] == bid
                ),
            )
            if pick_col2.button("Open Selected Bill", key="btn_open_hist_bill"):
                st.session_state["active_bill_id"] = int(sel_bill)
                st.rerun()
    except APIClientError as exc:
        st.error(str(exc))
