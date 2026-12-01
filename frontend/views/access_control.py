"""Workspace 11 (Admin Only): Role-Based Access & User Directory Management."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.api_client import create_user, fetch_users, update_user
from frontend.components.ui import render_telemetry_strip, render_workspace_header


def render(_dataset: dict) -> None:
    render_workspace_header(
        "Access & User Management",
        "Manage GridSense AI user accounts, RBAC roles (Admin / Operator / Viewer), and active access.",
        badge_text="Admin Security Console",
        badge_variant="ok",
    )

    users = fetch_users()
    active_cnt = sum(1 for u in users if u["is_active"])
    admin_cnt = sum(1 for u in users if u["role"] == "Admin")
    op_cnt = sum(1 for u in users if u["role"] == "Operator")

    render_telemetry_strip(
        [
            {"label": "Total Accounts", "value": f"{len(users)}", "sub": f"{active_cnt} active accounts", "accent": "cyan"},
            {"label": "Admins", "value": f"{admin_cnt}", "sub": "Full platform & dataset control", "accent": "green"},
            {"label": "Operators", "value": f"{op_cnt}", "sub": "Twin, ML, triage & optimization", "accent": "teal"},
            {"label": "Viewers", "value": f"{len(users) - admin_cnt - op_cnt}", "sub": "Read-only telemetry & downloads", "accent": "amber"},
        ]
    )

    c_tbl, c_mgmt = st.columns([7, 5], gap="medium")
    with c_tbl:
        st.markdown("### Registered Platform Users")
        df_u = pd.DataFrame(
            [
                {
                    "ID": u["id"],
                    "Username": u["username"],
                    "Full Name": u["full_name"],
                    "Email": u["email"] or "-",
                    "Role": u["role"],
                    "Active": "Yes" if u["is_active"] else "Disabled",
                    "Last Login": (u["last_login_at"] or "Never")[:19].replace("T", " "),
                }
                for u in users
            ]
        )
        st.dataframe(df_u, use_container_width=True, hide_index=True)

    with c_mgmt:
        tab_new, tab_edit = st.tabs(["Provision User", "Update Role / Status"])
        with tab_new:
            with st.form("create_user_form"):
                uname = st.text_input("Username", placeholder="e.g. jdoe")
                fname = st.text_input("Full Name", placeholder="Jane Doe")
                email = st.text_input("Email (optional)", placeholder="jane@company.com")
                role = st.selectbox("Role", ["Operator", "Viewer", "Admin"])
                pwd = st.text_input("Initial Password", type="password")
                if st.form_submit_button("Create Account", type="primary", use_container_width=True):
                    if not uname or not fname or len(pwd) < 6:
                        st.warning("Username, full name, and password (6+ chars) are required.")
                    else:
                        create_user(
                            {
                                "username": uname.strip(),
                                "full_name": fname.strip(),
                                "email": email.strip() or None,
                                "role": role,
                                "password": pwd,
                            }
                        )
                        st.success(f"Provisioned user '{uname}' as {role}.")
                        st.rerun()

        with tab_edit:
            sel_uid = st.selectbox(
                "Select User",
                options=[u["id"] for u in users],
                format_func=lambda uid: next(f"@{u['username']} ({u['role']})" for u in users if u["id"] == uid),
            )
            sel_u = next(u for u in users if u["id"] == sel_uid)
            new_role = st.selectbox("Assign Role", ["Admin", "Operator", "Viewer"], index=["Admin", "Operator", "Viewer"].index(sel_u["role"]))
            new_active = st.checkbox("Account Active", value=bool(sel_u["is_active"]))
            if st.button("Save User Permissions", type="primary", use_container_width=True):
                update_user(sel_uid, {"role": new_role, "is_active": new_active})
                st.success(f"Updated @{sel_u['username']}.")
                st.rerun()
