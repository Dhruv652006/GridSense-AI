"""Reusable UI primitives, SVG sparklines, status pills, and non-blocking job tracker."""

from __future__ import annotations

import html
import time
from typing import Any, Dict, List, Optional

import streamlit as st

from frontend.api_client import bump_cache_version, fetch_job
from frontend.theme import get_palette


def _svg_sparkline(values: Optional[List[float]], stroke: str) -> str:
    if not values or len(values) < 3:
        return ""
    mn, mx = min(values), max(values)
    span = (mx - mn) or 1.0
    w, h = 68, 22
    pts = []
    for i, v in enumerate(values):
        x = (i / (len(values) - 1)) * w
        y = h - 2 - ((v - mn) / span) * (h - 4)
        pts.append(f"{x:.1f},{y:.1f}")
    poly = " ".join(pts)
    return (
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="overflow:visible;">'
        f'<polyline fill="none" stroke="{stroke}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" points="{poly}" />'
        f"</svg>"
    )


def render_global_bar(dataset: Dict[str, Any], health: Dict[str, Any]) -> None:
    st.markdown(
        f'<div class="gs-global-bar">'
        f'<div><span class="gs-live-dot"></span><span class="gs-gb-cyan">SYSTEM ONLINE</span> · '
        f'Building Data: <strong>{html.escape(str(dataset["name"]))}</strong></div>'
        f'<div>Readings: <strong>{dataset["unique_timestamps"]:,}</strong> · Every: <strong>{dataset["interval_hours"]}h</strong> · '
        f'Dates: <strong>{str(dataset["start_ts"])[:10]} → {str(dataset["end_ts"])[:10]}</strong></div>'
        f'<div>Version: <strong>v{html.escape(str(health["version"]))}</strong> · Running Tasks: <strong>{health["active_jobs"]} active</strong></div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_workspace_header(title: str, subtitle: str, badge_text: str = "", badge_variant: str = "info") -> None:
    badge_html = ""
    if badge_text:
        badge_html = f'<span class="gs-pill gs-pill-{html.escape(badge_variant)}">{html.escape(badge_text)}</span>'
    st.markdown(
        f'<div class="gs-workspace-header">'
        f'<div><div class="gs-ws-title">{html.escape(title)}</div>'
        f'<div class="gs-ws-sub">{html.escape(subtitle)}</div></div>'
        f"<div>{badge_html}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_telemetry_strip(tiles: List[Dict[str, Any]]) -> None:
    """Render a responsive control-room telemetry strip with theme-aware SVG sparklines."""
    p = get_palette()
    color_map = {
        "cyan": p["accent"],
        "teal": p["teal"],
        "green": p["green"],
        "amber": p["amber"],
        "coral": p["coral"],
    }
    parts = ['<div class="gs-telemetry-strip">']
    for t in tiles:
        accent = html.escape(str(t.get("accent", "cyan")))
        label = html.escape(str(t.get("label", "")))
        val = html.escape(str(t.get("value", "")))
        sub = html.escape(str(t.get("sub", "")))
        spark = _svg_sparkline(t.get("sparkline"), stroke=color_map.get(accent, p["accent"]))
        parts.append(
            f'<div class="gs-metric-tile gs-tile-{accent}">'
            f'<div class="gs-metric-top"><div class="gs-metric-label">{label}</div>{spark}</div>'
            f'<div class="gs-metric-value">{val}</div>'
            f'<div class="gs-metric-sub">{sub}</div>'
            f"</div>"
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def status_pill_html(label: str) -> str:
    low = (label or "").lower()
    if any(k in low for k in ("critical", "stress", "anomaly", "drift detected", "failed", "open")):
        cls = "crit"
    elif any(k in low for k in ("elevated", "high", "monitor", "investigating", "warning")):
        cls = "warn"
    elif any(k in low for k in ("optimal", "healthy", "normal", "resolved", "completed", "nominal")):
        cls = "ok"
    else:
        cls = "info"
    return f'<span class="gs-pill gs-pill-{cls}">{html.escape(label)}</span>'


def render_empty_state(title: str, message: str) -> None:
    st.markdown(
        f'<div class="gs-empty">'
        f'<div style="font-size:1.05rem;font-weight:600;color:var(--gs-text);margin-bottom:0.35rem;">{html.escape(title)}</div>'
        f'<div style="font-size:0.88rem;max-width:540px;margin:0 auto;color:var(--gs-muted);">{html.escape(message)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def wait_for_job_ui(job_id: str, label: str = "Processing background job...") -> Optional[Dict[str, Any]]:
    """Show live progress bar while polling FastAPI background job until completion."""
    bar = st.progress(5, text=label)
    for _ in range(180):
        info = fetch_job(job_id)
        pct = int(info.get("progress_pct", 0))
        stage = info.get("stage", "Running")
        status = info.get("status", "RUNNING")
        bar.progress(max(5, min(100, pct)), text=f"{label} — {stage} ({pct}%)")
        if status == "COMPLETED":
            bar.empty()
            bump_cache_version()
            return info
        if status == "FAILED":
            bar.empty()
            st.error(f"Background job failed: {info.get('error') or 'Unknown error'}")
            return None
        time.sleep(0.25)
    bar.empty()
    st.warning("Task is still running in the background. Check Model Health for progress.")
    return None
