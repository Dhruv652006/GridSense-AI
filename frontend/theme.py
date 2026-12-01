"""Adaptive Light / Dark / System Default theme engine for GridSense AI."""

from __future__ import annotations

from typing import Dict

import streamlit as st

THEME_OPTIONS = ["System Default", "Light Mode", "Dark Mode"]

LIGHT_PALETTE: Dict[str, str] = {
    "mode": "light",
    "canvas": "#F4F7FB",
    "sidebar": "#FFFFFF",
    "surface": "#FFFFFF",
    "elevated": "#EEF3F9",
    "border": "#D5E0EE",
    "grid": "#E2E8F0",
    "text": "#0F172A",
    "muted": "#475569",
    "accent": "#0284C7",
    "on_accent": "#FFFFFF",
    "teal": "#0D9488",
    "green": "#059669",
    "amber": "#D97706",
    "coral": "#E11D48",
    "violet": "#7C3AED",
    "accent_soft": "rgba(2, 132, 199, 0.10)",
    "green_soft": "rgba(5, 150, 105, 0.12)",
}

DARK_PALETTE: Dict[str, str] = {
    "mode": "dark",
    "canvas": "#070B14",
    "sidebar": "#0A101D",
    "surface": "#0F172A",
    "elevated": "#162136",
    "border": "#243451",
    "grid": "#172338",
    "text": "#F8FAFC",
    "muted": "#94A3B8",
    "accent": "#00E5FF",
    "on_accent": "#04121F",
    "teal": "#14B8A6",
    "green": "#10F59E",
    "amber": "#F59E0B",
    "coral": "#FF4D6D",
    "violet": "#A78BFA",
    "accent_soft": "rgba(0, 229, 255, 0.12)",
    "green_soft": "rgba(16, 245, 158, 0.12)",
}


def get_theme_choice() -> str:
    val = st.session_state.get("gs_theme_mode", "System Default")
    return val if val in THEME_OPTIONS else "System Default"


def resolve_effective_mode() -> str:
    """Resolve 'light' or 'dark' for Python-side Plotly & Three.js rendering."""
    choice = get_theme_choice()
    if choice == "Light Mode":
        return "light"
    if choice == "Dark Mode":
        return "dark"
    try:
        ctx_theme = getattr(st.context, "theme", None)
        if ctx_theme and getattr(ctx_theme, "type", None) in ("light", "dark"):
            return str(ctx_theme.type)
    except Exception:
        pass
    return "light"


def get_palette() -> Dict[str, str]:
    return DARK_PALETTE if resolve_effective_mode() == "dark" else LIGHT_PALETTE


def _vars_block(p: Dict[str, str]) -> str:
    return (
        f"--gs-canvas: {p['canvas']};"
        f"--gs-sidebar: {p['sidebar']};"
        f"--gs-surface: {p['surface']};"
        f"--gs-elevated: {p['elevated']};"
        f"--gs-border: {p['border']};"
        f"--gs-grid: {p['grid']};"
        f"--gs-text: {p['text']};"
        f"--gs-muted: {p['muted']};"
        f"--gs-accent: {p['accent']};"
        f"--gs-on-accent: {p['on_accent']};"
        f"--gs-teal: {p['teal']};"
        f"--gs-green: {p['green']};"
        f"--gs-amber: {p['amber']};"
        f"--gs-coral: {p['coral']};"
        f"--gs-accent-soft: {p['accent_soft']};"
        f"--gs-green-soft: {p['green_soft']};"
        f"color-scheme: {p['mode']};"
    )


def build_theme_variables_css() -> str:
    """Return CSS :root variables supporting System Default, Light Mode, and Dark Mode."""
    choice = get_theme_choice()
    if choice == "Light Mode":
        return f":root {{ {_vars_block(LIGHT_PALETTE)} }}"
    if choice == "Dark Mode":
        return f":root {{ {_vars_block(DARK_PALETTE)} }}"
    return (
        f":root {{ {_vars_block(LIGHT_PALETTE)} }}\n"
        f"@media (prefers-color-scheme: dark) {{ :root {{ {_vars_block(DARK_PALETTE)} }} }}"
    )
