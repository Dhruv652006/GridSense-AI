"""Theme-adaptive Plotly visualizations for GridSense AI (Light / Dark / System)."""

from __future__ import annotations

from typing import Any, Dict, List

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from frontend.theme import get_palette


def style_fig(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    p = get_palette()
    template = "plotly_dark" if p["mode"] == "dark" else "plotly_white"
    fig.update_layout(
        title=dict(text=title, font=dict(family="Space Grotesk, Inter, sans-serif", size=15, color=p["text"]), x=0.01),
        height=height,
        template=template,
        paper_bgcolor=p["surface"],
        plot_bgcolor=p["canvas"],
        font=dict(family="Inter, sans-serif", color=p["text"], size=12),
        margin=dict(l=46, r=24, t=48, b=40),
        hovermode="x unified",
        legend=dict(
            bgcolor=p["surface"],
            bordercolor=p["border"],
            borderwidth=1,
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(color=p["text"]),
        ),
        xaxis=dict(gridcolor=p["grid"], zerolinecolor=p["border"], tickfont=dict(color=p["muted"])),
        yaxis=dict(gridcolor=p["grid"], zerolinecolor=p["border"], tickfont=dict(color=p["muted"])),
    )
    return fig


def build_efficiency_gauges(efficiency_score: float, load_factor_pct: float) -> go.Figure:
    p = get_palette()
    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "indicator"}, {"type": "indicator"}]],
        horizontal_spacing=0.08,
    )
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=efficiency_score,
            number={"suffix": "/100", "font": {"size": 24, "color": p["green"], "family": "JetBrains Mono"}},
            title={"text": "Efficiency Index", "font": {"size": 13, "color": p["muted"]}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": p["muted"]},
                "bar": {"color": p["green"]},
                "bgcolor": p["elevated"],
                "bordercolor": p["border"],
                "steps": [
                    {"range": [0, 45], "color": "rgba(225,29,72,0.14)"},
                    {"range": [45, 75], "color": "rgba(217,119,6,0.14)"},
                    {"range": [75, 100], "color": p["green_soft"]},
                ],
            },
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=load_factor_pct,
            number={"suffix": "%", "font": {"size": 24, "color": p["accent"], "family": "JetBrains Mono"}},
            title={"text": "Load Factor", "font": {"size": 13, "color": p["muted"]}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": p["muted"]},
                "bar": {"color": p["accent"]},
                "bgcolor": p["elevated"],
                "bordercolor": p["border"],
                "steps": [
                    {"range": [0, 40], "color": "rgba(217,119,6,0.12)"},
                    {"range": [40, 100], "color": p["accent_soft"]},
                ],
            },
        ),
        row=1,
        col=2,
    )
    fig.update_layout(
        height=240,
        paper_bgcolor=p["surface"],
        margin=dict(l=18, r=18, t=30, b=10),
        font=dict(color=p["text"]),
    )
    return fig


def build_sankey_figure(nodes: List[Dict[str, str]], links: List[Dict[str, Any]]) -> go.Figure:
    p = get_palette()
    link_rgba = "rgba(0, 229, 255, 0.22)" if p["mode"] == "dark" else "rgba(2, 132, 199, 0.22)"
    fig = go.Figure(
        go.Sankey(
            arrangement="snap",
            node=dict(
                pad=18,
                thickness=18,
                line=dict(color=p["border"], width=1),
                label=[n["label"] for n in nodes],
                color=[n["color"] for n in nodes],
            ),
            link=dict(
                source=[l["source"] for l in links],
                target=[l["target"] for l in links],
                value=[l["value"] for l in links],
                color=link_rgba,
                hovertemplate="%{source.label} → %{target.label}: %{value:,.1f} kWh<extra></extra>",
            ),
        )
    )
    fig.update_layout(
        title=dict(text="Energy Flow Topology (Supply → Floors → End-Uses)", font=dict(size=15, color=p["text"]), x=0.01),
        height=370,
        paper_bgcolor=p["surface"],
        font=dict(family="Inter, sans-serif", color=p["text"], size=12),
        margin=dict(l=16, r=16, t=46, b=16),
    )
    return fig


def build_forecast_figure(series: List[Dict[str, Any]], title: str = "Actual vs Predicted Demand", height: int = 380) -> go.Figure:
    p = get_palette()
    fig = go.Figure()
    ts = [s["timestamp"] for s in series]
    actual = [s.get("actual_kwh") for s in series]
    pred = [s.get("predicted_kwh") for s in series]
    lower = [s.get("lower_ci_kwh") for s in series]
    upper = [s.get("upper_ci_kwh") for s in series]
    base = [s.get("baseline_kwh") for s in series]

    if any(v is not None for v in upper) and any(v is not None for v in lower):
        x_band = ts + ts[::-1]
        y_band = [u if u is not None else pr for u, pr in zip(upper, pred)] + [
            l if l is not None else pr for l, pr in zip(lower, pred)
        ][::-1]
        fig.add_trace(
            go.Scatter(
                x=x_band,
                y=y_band,
                fill="toself",
                fillcolor=p["accent_soft"],
                line=dict(color="rgba(0,0,0,0)"),
                name="90% Confidence Band",
                hoverinfo="skip",
            )
        )

    if any(v is not None for v in actual):
        fig.add_trace(go.Scatter(x=ts, y=actual, mode="lines", name="Actual (kWh)", line=dict(color=p["green"], width=2.2)))

    if any(v is not None for v in pred):
        fig.add_trace(go.Scatter(x=ts, y=pred, mode="lines", name="AI Forecast (kWh)", line=dict(color=p["accent"], width=2.2)))

    if any(v is not None for v in base):
        fig.add_trace(go.Scatter(x=ts, y=base, mode="lines", name="Baseline Mean", line=dict(color=p["muted"], width=1.4, dash="dot")))

    future_starts = [s["timestamp"] for s in series if s.get("is_future")]
    if future_starts:
        fig.add_vline(x=future_starts[0], line_dash="dash", line_color=p["amber"], opacity=0.8)

    return style_fig(fig, title=title, height=height)


def build_multimodel_overlay_figure(all_curves: Dict[str, List[Dict[str, Any]]]) -> go.Figure:
    p = get_palette()
    fig = go.Figure()
    palette = {"RandomForest": p["accent"], "XGBoost": p["violet"], "SeasonalETS": p["amber"]}
    actual_added = False
    for m_name, pts in all_curves.items():
        if not pts:
            continue
        ts = [pt["timestamp"] for pt in pts]
        if not actual_added:
            fig.add_trace(go.Scatter(x=ts, y=[pt["actual_kwh"] for pt in pts], mode="lines", name="Actual", line=dict(color=p["green"], width=2.4)))
            actual_added = True
        fig.add_trace(
            go.Scatter(x=ts, y=[pt["predicted_kwh"] for pt in pts], mode="lines", name=m_name, line=dict(color=palette.get(m_name, p["teal"]), width=1.9))
        )
    return style_fig(fig, title="Multi-Model Overlay (Random Forest vs XGBoost vs Seasonal ETS)", height=360)


def build_parity_scatter(series: List[Dict[str, Any]], model_name: str) -> go.Figure:
    p = get_palette()
    paired = [s for s in series if s.get("actual_kwh") is not None and s.get("predicted_kwh") is not None]
    if not paired:
        return style_fig(go.Figure(), title="Prediction Parity", height=320)
    act = [pt["actual_kwh"] for pt in paired]
    pred = [pt["predicted_kwh"] for pt in paired]
    lo, hi = min(min(act), min(pred)), max(max(act), max(pred))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Ideal 1:1", line=dict(color=p["muted"], dash="dash")))
    fig.add_trace(go.Scatter(x=act, y=pred, mode="markers", name=model_name, marker=dict(color=p["accent"], size=6, opacity=0.75)))
    fig = style_fig(fig, title=f"{model_name} — Actual vs Predicted Parity", height=320)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title_text="Actual (kWh)")
    fig.update_yaxes(title_text="Predicted (kWh)")
    return fig


def build_heatmap_figure(heatmap: Dict[str, Any]) -> go.Figure:
    p = get_palette()
    cscale = (
        [[0.0, "#070B14"], [0.35, "#0D4A5E"], [0.7, "#14B8A6"], [1.0, "#00E5FF"]]
        if p["mode"] == "dark"
        else [[0.0, "#EEF3F9"], [0.4, "#99F6E4"], [0.75, "#0D9488"], [1.0, "#0284C7"]]
    )
    fig = go.Figure(
        go.Heatmap(
            z=heatmap["z"],
            x=heatmap["hours"],
            y=heatmap["days"],
            colorscale=cscale,
            hovertemplate="%{y} %{x}: %{z:.1f} kW<extra></extra>",
            colorbar=dict(title="kW", tickfont=dict(color=p["muted"])),
        )
    )
    fig = style_fig(fig, title="Day-of-Week × Hour Demand Intensity Heatmap (kW)", height=360)
    fig.update_layout(hovermode="closest")
    return fig


def build_3d_load_surface(heatmap: Dict[str, Any]) -> go.Figure:
    p = get_palette()
    cscale = (
        [[0.0, "#09101D"], [0.4, "#14B8A6"], [0.8, "#00E5FF"], [1.0, "#10F59E"]]
        if p["mode"] == "dark"
        else [[0.0, "#E2E8F0"], [0.4, "#14B8A6"], [0.8, "#0284C7"], [1.0, "#059669"]]
    )
    fig = go.Figure(data=[go.Surface(z=heatmap["z"], x=heatmap["hours"], y=heatmap["days"], colorscale=cscale, showscale=False)])
    fig.update_layout(
        title=dict(text="3D Load Demand Terrain (Weekday × Hour × kW)", font=dict(size=15, color=p["text"]), x=0.01),
        height=390,
        paper_bgcolor=p["surface"],
        font=dict(color=p["text"]),
        margin=dict(l=10, r=10, t=44, b=10),
        scene=dict(
            bgcolor=p["canvas"],
            xaxis=dict(title="Hour", gridcolor=p["grid"]),
            yaxis=dict(title="Day", gridcolor=p["grid"]),
            zaxis=dict(title="Power (kW)", gridcolor=p["grid"]),
        ),
    )
    return fig


def build_ldc_figure(ldc: List[Dict[str, Any]]) -> go.Figure:
    p = get_palette()
    fig = go.Figure(
        go.Scatter(
            x=[pt["exceedance_pct"] for pt in ldc],
            y=[pt["power_kw"] for pt in ldc],
            mode="lines",
            fill="tozeroy",
            fillcolor=p["accent_soft"],
            line=dict(color=p["teal"], width=2.4),
            name="Power (kW)",
        )
    )
    fig = style_fig(fig, title="Load Duration Curve (% of Time Exceeded)", height=340)
    fig.update_xaxes(title_text="Time Exceeded (%)")
    fig.update_yaxes(title_text="Power Demand (kW)")
    return fig


def build_shap_figure(shap_items: List[Dict[str, Any]]) -> go.Figure:
    p = get_palette()
    top = list(reversed(shap_items[:10]))
    colors = [p["accent"] if item.get("direction") == "increases_load" else p["green"] for item in top]
    fig = go.Figure(
        go.Bar(
            x=[item["share_pct"] for item in top],
            y=[item["feature"] for item in top],
            orientation="h",
            marker_color=colors,
            text=[f"{item['share_pct']:.1f}% ({'+' if item.get('direction') == 'increases_load' else '-'})" for item in top],
            textposition="outside",
        )
    )
    fig = style_fig(fig, title="SHAP Feature Attribution & Directionality", height=360)
    fig.update_xaxes(title_text="Contribution Share (%)")
    fig.update_layout(hovermode="y")
    return fig


def build_optimization_figure(schedule: List[Dict[str, Any]]) -> go.Figure:
    p = get_palette()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    hrs = [s["hour_label"] for s in schedule]
    fig.add_trace(go.Scatter(x=hrs, y=[s["baseline_kw"] for s in schedule], name="Baseline Load (kW)", line=dict(color=p["muted"], width=2, dash="dash")), secondary_y=False)
    fig.add_trace(
        go.Scatter(x=hrs, y=[s["optimized_kw"] for s in schedule], name="Optimized Grid Load (kW)", line=dict(color=p["green"], width=2.8), fill="tonexty", fillcolor=p["green_soft"]),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(x=hrs, y=[s["bess_net_kw"] for s in schedule], name="BESS Charge(+) / Discharge(-) kW", marker_color=[p["accent"] if s["bess_net_kw"] >= 0 else p["amber"] for s in schedule], opacity=0.65),
        secondary_y=False,
    )
    fig.add_trace(go.Scatter(x=hrs, y=[s["bess_soc_pct"] for s in schedule], name="Battery SOC (%)", line=dict(color=p["violet"], width=1.8)), secondary_y=True)

    peak_labels = [s["hour_label"] for s in schedule if 14 <= int(s["hour_label"][:2]) <= 20]
    if peak_labels:
        fig.add_vrect(x0=peak_labels[0], x1=peak_labels[-1], fillcolor="rgba(225, 29, 72, 0.08)", line_width=0, annotation_text="TOU Peak Window", annotation_position="top left")

    fig = style_fig(fig, title="24-Hour MILP Optimized Dispatch, TOU Window & Battery SOC", height=400)
    fig.update_yaxes(title_text="Power (kW)", secondary_y=False)
    fig.update_yaxes(title_text="Battery SOC (%)", range=[0, 105], secondary_y=True, showgrid=False)
    return fig


def build_cost_waterfall(latest: Dict[str, Any]) -> go.Figure:
    p = get_palette()
    base = float(latest["baseline_cost_usd"])
    opt = float(latest["optimized_cost_usd"])
    save = float(latest["cost_savings_usd"])
    peak_sav = round(float(latest["peak_reduction_kw"]) * float(latest["constraints"].get("demand_charge_usd_per_kw", 15.0)) / 30.0, 2)
    arb_sav = round(max(0.0, save - peak_sav), 2)
    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=["absolute", "relative", "relative", "total"],
            x=["Baseline Daily Spend", "Peak Demand Shaving", "TOU & HVAC Shift", "Optimized Daily Spend"],
            y=[base, -peak_sav, -arb_sav, opt],
            text=[f"${base:.2f}", f"-${peak_sav:.2f}", f"-${arb_sav:.2f}", f"${opt:.2f}"],
            textposition="outside",
            decreasing={"marker": {"color": p["green"]}},
            increasing={"marker": {"color": p["coral"]}},
            totals={"marker": {"color": p["accent"]}},
        )
    )
    return style_fig(fig, title="Daily Utility Cost Waterfall ($/day)", height=340)
