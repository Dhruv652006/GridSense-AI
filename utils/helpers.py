"""Utility helpers for GridSense AI formatting, styling, and chart theming."""

from pathlib import Path
import html
import plotly.graph_objects as go


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"
DB_PATH = DATA_DIR / "gridsense.db"
SAMPLE_CSV_PATH = DATA_DIR / "sample_energy_data.csv"


def ensure_directories() -> None:
    """Ensure required runtime directories exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def format_kwh(value: float, decimals: int = 2) -> str:
    """Format an energy value in kWh."""
    if value is None:
        return "N/A"
    return f"{value:,.{decimals}f} kWh"


def format_kw(value: float, decimals: int = 2) -> str:
    """Format a power value in kW."""
    if value is None:
        return "N/A"
    return f"{value:,.{decimals}f} kW"


def render_kpi_card(label: str, value: str, delta: str = "", variant: str = "teal") -> str:
    """Return HTML markup for a styled KPI card."""
    variant_class = "" if variant == "teal" else f" {html.escape(variant)}"
    safe_label = html.escape(str(label))
    safe_value = html.escape(str(value))
    safe_delta = html.escape(str(delta))
    delta_html = f'<div class="gs-kpi-delta">{safe_delta}</div>' if safe_delta else ""
    return (
        f'<div class="gs-kpi-card{variant_class}">'
        f'<div class="gs-kpi-label">{safe_label}</div>'
        f'<div class="gs-kpi-value">{safe_value}</div>'
        f"{delta_html}"
        f"</div>"
    )


def render_status_badge(status: str) -> str:
    """Return HTML badge for building energy status."""
    s = (status or "").lower()
    if "critical" in s or "anomaly" in s or "stress" in s:
        cls = "gs-badge-critical"
    elif "elevated" in s or "high" in s:
        cls = "gs-badge-elevated"
    else:
        cls = "gs-badge-normal"
    return f'<span class="gs-badge {cls}">{html.escape(status)}</span>'


def apply_plotly_theme(fig: go.Figure, title: str = "", height: int = 400) -> go.Figure:
    """Apply consistent GridSense AI dark-navy and teal/emerald styling to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#F8FAFC"), x=0.01),
        height=height,
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#0B1120",
        font=dict(color="#CBD5E1", size=12),
        margin=dict(l=45, r=25, t=50, b=45),
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.75)",
            bordercolor="#1E293B",
            borderwidth=1,
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        xaxis=dict(gridcolor="#1E293B", zerolinecolor="#334155"),
        yaxis=dict(gridcolor="#1E293B", zerolinecolor="#334155"),
    )
    return fig
