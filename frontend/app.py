"""GridSense AI — Energy Intelligence Command Center (Streamlit Frontend Shell)."""

from __future__ import annotations

import html
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.api_client import (
    APIClientError,
    bump_cache_version,
    check_health,
    fetch_datasets,
    fetch_me,
    get_cache_version,
    login_user,
    register_viewer,
)
from frontend.components.ui import render_global_bar, status_pill_html
from frontend.theme import THEME_OPTIONS, build_theme_variables_css
from frontend.views import (
    access_control,
    ai_energy_copilot,
    ai_forecast_lab,
    anomaly_intelligence,
    carbon_intelligence,
    command_center,
    digital_twin_studio,
    energy_analytics,
    model_observatory,
    optimization_studio,
    reports_center,
)

st.set_page_config(
    page_title="GridSense AI | Energy Intelligence Command Center",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

THEME_CSS_PATH = Path(__file__).resolve().parent / "styles" / "theme.css"

BASE_WORKSPACES = [
    ("Command Center", "01 · Command Center", command_center.render),
    ("Digital Twin Studio", "02 · Digital Twin Studio", digital_twin_studio.render),
    ("Energy Analytics", "03 · Energy Analytics", energy_analytics.render),
    ("AI Forecast Lab", "04 · AI Forecast Lab", ai_forecast_lab.render),
    ("Anomaly Intelligence", "05 · Anomaly Intelligence", anomaly_intelligence.render),
    ("Optimization Studio", "06 · Optimization Studio", optimization_studio.render),
    ("AI Energy Copilot", "07 · AI Energy Copilot", ai_energy_copilot.render),
    ("Carbon Intelligence", "08 · Carbon Intelligence", carbon_intelligence.render),
    ("Model Observatory", "09 · Model Observatory", model_observatory.render),
    ("Reports Center", "10 · Reports Center", reports_center.render),
]

ADMIN_WORKSPACE = ("Access & Users", "11 · Access & Users", access_control.render)


def _inject_theme() -> None:
    vars_css = build_theme_variables_css()
    base_css = THEME_CSS_PATH.read_text(encoding="utf-8") if THEME_CSS_PATH.exists() else ""
    st.markdown(f"<style>{vars_css}\n{base_css}</style>", unsafe_allow_html=True)


def _render_theme_selector(key_suffix: str) -> None:
    current = st.session_state.get("gs_theme_mode", "System Default")
    if current not in THEME_OPTIONS:
        current = "System Default"
    chosen = st.selectbox(
        "Appearance Theme",
        options=THEME_OPTIONS,
        index=THEME_OPTIONS.index(current),
        key=f"theme_sel_{key_suffix}",
    )
    if chosen != st.session_state.get("gs_theme_mode"):
        st.session_state["gs_theme_mode"] = chosen
        st.rerun()


def _render_login_portal() -> None:
    _, mid, _ = st.columns([3, 5, 3])
    with mid:
        t_col1, t_col2 = st.columns([7, 5])
        with t_col2:
            _render_theme_selector("login")

        st.markdown(
            '<div class="gs-workspace-header" style="margin-top:0.5rem;">'
            '<div>'
            '<div class="gs-ws-title">GRIDSENSE <span style="color:var(--gs-accent);">AI</span> · SECURE ACCESS</div>'
            '<div class="gs-ws-sub">Smart Energy Digital Twin & Predictive Optimization Platform</div>'
            "</div>"
            '<div><span class="gs-pill gs-pill-info">JWT + RBAC</span></div>'
            "</div>",
            unsafe_allow_html=True,
        )

        tab_login, tab_reg = st.tabs(["Sign In", "Create Viewer Account"])
        with tab_login:
            with st.form("gs_login_form"):
                uname = st.text_input("Username", placeholder="admin / operator / viewer")
                pwd = st.text_input("Password", type="password", placeholder="Enter password")
                submitted = st.form_submit_button("Sign In to Command Center", type="primary", use_container_width=True)
                if submitted:
                    try:
                        res = login_user(uname, pwd)
                        st.session_state["gs_access_token"] = res["access_token"]
                        st.session_state["gs_user"] = res["user"]
                        st.rerun()
                    except APIClientError as exc:
                        st.error(str(exc))

            with st.expander("Starter Credentials (Role-Based Access)"):
                st.markdown(
                    "- **Admin** (`admin` / `GridSense@2026`): Full access (upload/delete datasets, carbon settings, ML training, user management)\n"
                    "- **Operator** (`operator` / `Operator@2026`): Run Twin simulations, ML training, anomaly triage, MILP optimizer & reports\n"
                    "- **Viewer** (`viewer` / `Viewer@2026`): Read-only telemetry dashboards, AI Copilot queries & report downloads"
                )
                b1, b2, b3 = st.columns(3)
                for col, lbl, u, p in [
                    (b1, "Demo Admin", "admin", "GridSense@2026"),
                    (b2, "Demo Operator", "operator", "Operator@2026"),
                    (b3, "Demo Viewer", "viewer", "Viewer@2026"),
                ]:
                    if col.button(lbl, use_container_width=True):
                        try:
                            res = login_user(u, p)
                            st.session_state["gs_access_token"] = res["access_token"]
                            st.session_state["gs_user"] = res["user"]
                            st.rerun()
                        except APIClientError as exc:
                            st.error(str(exc))

        with tab_reg:
            with st.form("gs_register_form"):
                r_uname = st.text_input("Choose Username", placeholder="e.g. analyst01")
                r_fname = st.text_input("Full Name", placeholder="Alex Morgan")
                r_email = st.text_input("Email (optional)", placeholder="alex@company.com")
                r_pwd = st.text_input("Password (6+ chars)", type="password")
                if st.form_submit_button("Register Viewer Account", type="primary", use_container_width=True):
                    try:
                        res = register_viewer(r_uname, r_fname, r_email, r_pwd)
                        st.session_state["gs_access_token"] = res["access_token"]
                        st.session_state["gs_user"] = res["user"]
                        st.rerun()
                    except APIClientError as exc:
                        st.error(str(exc))


def main() -> None:
    if "gs_theme_mode" not in st.session_state:
        st.session_state["gs_theme_mode"] = "System Default"
    _inject_theme()

    try:
        health = check_health()
    except Exception as exc:
        st.error("FastAPI backend is unreachable. Start with `python scripts/run_gridsense.py`.")
        st.caption(str(exc))
        return

    auth_enabled = bool(health.get("auth_enabled", True))
    if auth_enabled:
        if "gs_access_token" not in st.session_state:
            _render_login_portal()
            return
        if "gs_user" not in st.session_state:
            try:
                st.session_state["gs_user"] = fetch_me()
            except APIClientError:
                _render_login_portal()
                return
        current_user = st.session_state["gs_user"]
    else:
        current_user = {"username": "local_admin", "full_name": "Local Workstation", "role": "Admin"}

    ws_list = list(BASE_WORKSPACES)
    if current_user.get("role") == "Admin":
        ws_list.append(ADMIN_WORKSPACE)

    ws_keys = [w[0] for w in ws_list]
    ws_labels = {w[0]: w[1] for w in ws_list}
    ws_render = {w[0]: w[2] for w in ws_list}

    with st.sidebar:
        st.markdown(
            '<div class="gs-brand">'
            '<div class="gs-brand-title">GRIDSENSE <span class="gs-brand-accent">AI</span></div>'
            '<div class="gs-brand-sub"><span class="gs-live-dot"></span>Command & Digital Twin</div>'
            "</div>",
            unsafe_allow_html=True,
        )

        if auth_enabled:
            role_str = str(current_user.get("role", "Viewer"))
            st.markdown(
                f'<div class="gs-panel" style="padding:0.65rem 0.8rem;margin-bottom:0.75rem;">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                f'<span style="font-size:0.84rem;font-weight:600;color:var(--gs-text);">{html.escape(str(current_user.get("full_name", "")))}</span>'
                f'{status_pill_html(role_str)}'
                f"</div>"
                f'<div style="font-size:0.74rem;color:var(--gs-muted);font-family:JetBrains Mono,monospace;">@{html.escape(str(current_user.get("username", "")))}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

        selected_ws = st.radio(
            "Workspaces",
            options=ws_keys,
            format_func=lambda k: ws_labels[k],
            label_visibility="collapsed",
            key="gs_active_workspace",
        )

        st.markdown("---")
        _render_theme_selector("sidebar")

        ds_page = fetch_datasets(get_cache_version(), page=1, page_size=50)
        datasets = ds_page.get("items", [])
        if not datasets:
            st.warning("No datasets registered yet.")
            return

        ds_map = {int(d["id"]): d for d in datasets}
        ds_ids = list(ds_map.keys())
        current_id = st.session_state.get("active_dataset_id")
        if current_id not in ds_map:
            current_id = ds_ids[0]
            st.session_state["active_dataset_id"] = current_id

        chosen_id = st.selectbox(
            "Active Facility / Dataset",
            options=ds_ids,
            index=ds_ids.index(current_id),
            format_func=lambda i: f"#{i} · {ds_map[i]['name']}",
        )
        if chosen_id != st.session_state.get("active_dataset_id"):
            st.session_state["active_dataset_id"] = chosen_id
            st.rerun()

        active_ds = ds_map[chosen_id]
        st.caption(f"Source: `{active_ds['source_type']}` · `{active_ds['unique_timestamps']:,}` pts")
        c_sync, c_out = st.columns(2)
        if c_sync.button("Sync Data", use_container_width=True):
            bump_cache_version()
            st.rerun()
        if auth_enabled and c_out.button("Sign Out", use_container_width=True):
            st.session_state.pop("gs_access_token", None)
            st.session_state.pop("gs_user", None)
            bump_cache_version()
            st.rerun()

    render_global_bar(active_ds, health)
    try:
        ws_render[selected_ws](active_ds)
    except APIClientError as exc:
        if "API 403" in str(exc):
            st.warning(f"Permission restricted for role '{current_user.get('role')}': {exc}")
        else:
            st.error(f"Backend communication error: {exc}")
    except Exception as exc:
        st.error(f"Unexpected workspace rendering error: {exc}")


if __name__ == "__main__":
    main()
