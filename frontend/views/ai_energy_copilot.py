"""Workspace 7: AI Energy Copilot — Grounded Conversational Energy Analyst."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.api_client import ask_copilot, fetch_copilot_history
from frontend.components.ui import render_workspace_header

SUGGESTED_PROMPTS = [
    "Give me an executive summary of building performance",
    "What anomalies were detected and what caused the worst spike?",
    "How accurate is our active forecast model and what are the top SHAP drivers?",
    "How much cost and peak kW can we save with optimization?",
    "Break down our carbon footprint and top consuming zones",
]


def render(dataset: dict) -> None:
    ds_id = int(dataset["id"])

    render_workspace_header(
        "AI Energy Copilot",
        "Data-grounded analytical assistant querying live building telemetry, trained ML models, anomalies & optimization runs.",
        badge_text="SQL & Model Grounded",
        badge_variant="ok",
    )

    st.markdown("**Quick Diagnostic Prompts**")
    q_cols = st.columns(len(SUGGESTED_PROMPTS))
    triggered_prompt = None
    for idx, prompt_text in enumerate(SUGGESTED_PROMPTS):
        short_lbl = ["Executive Summary", "Anomaly Root Cause", "Forecast & SHAP", "Cost & Peak Savings", "Carbon & Zones"][idx]
        if q_cols[idx].button(short_lbl, use_container_width=True):
            triggered_prompt = prompt_text

    history = fetch_copilot_history(ds_id)
    for msg in history:
        with st.chat_message("user" if msg["role"] == "user" else "assistant"):
            st.markdown(msg["content"])
            sdata = msg.get("structured_data") or {}
            if "top_anomalies" in sdata and sdata["top_anomalies"]:
                st.dataframe(pd.DataFrame(sdata["top_anomalies"]), use_container_width=True, hide_index=True)
            elif "shap_top" in sdata and sdata["shap_top"]:
                st.dataframe(pd.DataFrame(sdata["shap_top"]), use_container_width=True, hide_index=True)
            elif "top_zones" in sdata and sdata["top_zones"]:
                st.dataframe(pd.DataFrame(sdata["top_zones"]), use_container_width=True, hide_index=True)
            elif "zone_emissions" in sdata and sdata["zone_emissions"]:
                st.dataframe(pd.DataFrame(sdata["zone_emissions"]), use_container_width=True, hide_index=True)

            cites = msg.get("citations") or []
            if cites and msg["role"] == "assistant":
                cite_str = ", ".join(f"{c.get('source')}" for c in cites)
                st.caption(f"Verified sources: `{cite_str}`")

    user_input = st.chat_input("Ask about building load, anomalies, ML accuracy, optimization savings, or carbon emissions...")
    prompt_to_send = triggered_prompt or user_input
    if prompt_to_send:
        with st.spinner("Querying telemetry, models, and optimization ledger..."):
            ask_copilot(ds_id, prompt_to_send)
        st.rerun()
