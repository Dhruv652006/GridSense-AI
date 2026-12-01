"""Exportable PDF, CSV, and Markdown report generation service."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sqlalchemy.orm import Session

from backend.core.config import settings
from backend.db.models import Dataset, GeneratedReport
from backend.db.repositories import (
    get_active_model_version,
    get_anomalies_paginated,
    get_forecast_points_for_model,
    get_latest_optimization_run,
    load_building_series_df,
)
from backend.services.analytics_service import build_command_overview, build_energy_analytics
from backend.services.carbon_service import compute_carbon_report


def generate_report_artifact(
    db: Session,
    dataset: Dataset,
    report_type: str,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> Dict[str, Any]:
    """Generate PDF, Markdown, or CSV report file and register metadata in DB."""
    settings.ensure_directories()
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    if progress_cb:
        progress_cb(25, f"Collecting data for {report_type}")

    if report_type == "csv_series":
        df = load_building_series_df(db, dataset.id)
        out_path = settings.exports_dir / f"gridsense_series_ds{dataset.id}_{ts_tag}.csv"
        df.to_csv(out_path, index=False)
        title = f"Building Energy Time Series ({dataset.name})"

    elif report_type == "csv_anomalies":
        anoms, _ = get_anomalies_paginated(db, dataset.id, page=1, page_size=5000)
        df = pd.DataFrame(
            [
                {
                    "timestamp": a.timestamp,
                    "actual_kwh": a.actual_kwh,
                    "power_kw": a.power_kw,
                    "expected_min_kwh": a.expected_min_kwh,
                    "expected_max_kwh": a.expected_max_kwh,
                    "z_score": a.z_score,
                    "anomaly_score": a.anomaly_score,
                    "severity": a.severity,
                    "status": a.status,
                    "type": a.anomaly_type,
                    "explanation": a.explanation,
                }
                for a in anoms
            ]
        )
        out_path = settings.exports_dir / f"gridsense_anomalies_ds{dataset.id}_{ts_tag}.csv"
        df.to_csv(out_path, index=False)
        title = f"Anomaly Intelligence Log ({dataset.name})"

    elif report_type == "csv_forecasts":
        mv = get_active_model_version(db, dataset.id)
        pts = get_forecast_points_for_model(db, mv.id) if mv else []
        df = pd.DataFrame(
            [
                {
                    "timestamp": p.timestamp,
                    "actual_kwh": p.actual_kwh,
                    "predicted_kwh": p.predicted_kwh,
                    "lower_ci_kwh": p.lower_ci_kwh,
                    "upper_ci_kwh": p.upper_ci_kwh,
                    "baseline_kwh": p.baseline_kwh,
                    "is_future": p.is_future,
                }
                for p in pts
            ]
        )
        out_path = settings.exports_dir / f"gridsense_forecasts_ds{dataset.id}_{ts_tag}.csv"
        df.to_csv(out_path, index=False)
        title = f"ML Forecast Series ({dataset.name})"

    elif report_type == "csv_optimization":
        opt = get_latest_optimization_run(db, dataset.id)
        df = pd.DataFrame(opt.schedule_json if opt else [])
        out_path = settings.exports_dir / f"gridsense_optimization_ds{dataset.id}_{ts_tag}.csv"
        df.to_csv(out_path, index=False)
        title = f"24h Optimized Dispatch Schedule ({dataset.name})"

    elif report_type == "markdown":
        out_path = settings.exports_dir / f"gridsense_audit_ds{dataset.id}_{ts_tag}.md"
        md_text = _build_markdown_audit(db, dataset)
        out_path.write_text(md_text, encoding="utf-8")
        title = f"Executive Energy Audit Markdown ({dataset.name})"

    else:  # pdf
        out_path = settings.exports_dir / f"gridsense_executive_ds{dataset.id}_{ts_tag}.pdf"
        if progress_cb:
            progress_cb(60, "Rendering executive PDF report")
        _build_pdf_report(db, dataset, out_path)
        title = f"Executive Energy Intelligence PDF ({dataset.name})"

    size_bytes = out_path.stat().st_size if out_path.exists() else 0
    rec = GeneratedReport(
        dataset_id=dataset.id,
        report_type=report_type,
        title=title,
        file_path=str(out_path),
        file_size_bytes=int(size_bytes),
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)

    if progress_cb:
        progress_cb(95, "Finalizing downloadable artifact")

    return {
        "report_id": rec.id,
        "report_type": rec.report_type,
        "title": rec.title,
        "file_size_bytes": rec.file_size_bytes,
    }


def _build_markdown_audit(db: Session, dataset: Dataset) -> str:
    ov = build_command_overview(db, dataset)
    carbon = compute_carbon_report(db, dataset.id)
    k = ov["kpis"]
    mv = get_active_model_version(db, dataset.id)
    opt = get_latest_optimization_run(db, dataset.id)

    lines = [
        f"# GridSense AI — Energy Intelligence Executive Audit",
        f"**Dataset:** {dataset.name} | **Intervals:** {dataset.unique_timestamps} | **Period:** {dataset.start_ts} to {dataset.end_ts}",
        "",
        "## 1. Executive KPIs",
        f"- **Total Consumption:** {k['total_kwh']:,.1f} kWh",
        f"- **Mean / Peak Power:** {k['mean_kw']:.2f} kW / {k['peak_kw']:.2f} kW (at {k['peak_timestamp']})",
        f"- **Efficiency Score:** {k['efficiency_score']}/100 | **Load Factor:** {k['load_factor_pct']}%",
        f"- **Estimated Cost:** ${k['estimated_cost_usd']:,.2f}",
        f"- **Net Carbon Footprint:** {carbon['net_emissions_kg']:,.1f} kgCO2e ({carbon['net_emissions_tonnes']:.3f} tCO2e)",
        "",
        "## 2. Forecasting & Anomaly Status",
        f"- **Active Model:** {mv.model_type if mv else 'Not trained'} (MAE={mv.mae:.3f}, RMSE={mv.rmse:.3f}, R²={mv.r2:.3f})" if mv else "- **Active Model:** Not trained yet",
        f"- **Flagged Anomalies:** {k['anomaly_count']} ({k['critical_anomaly_count']} open high/critical)",
        "",
        "## 3. Optimization Summary",
        f"- **Cost Reduction:** ${opt.baseline_cost_usd:.2f} -> ${opt.optimized_cost_usd:.2f} (-{opt.peak_reduction_kw:.1f} kW peak)" if opt else "- **Optimization:** Not yet solved",
    ]
    return "\n".join(lines)


def _build_pdf_report(db: Session, dataset: Dataset, out_path: Path) -> None:
    ov = build_command_overview(db, dataset)
    an = build_energy_analytics(db, dataset)
    carbon = compute_carbon_report(db, dataset.id)
    mv = get_active_model_version(db, dataset.id)
    opt = get_latest_optimization_run(db, dataset.id)
    anoms, total_anoms = get_anomalies_paginated(db, dataset.id, page=1, page_size=10)
    k = ov["kpis"]

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "GSTitle", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#0F172A"), spaceAfter=4
    )
    sub_style = ParagraphStyle(
        "GSSub", parent=styles["Normal"], fontSize=9.5, textColor=colors.HexColor("#475569"), spaceAfter=12
    )
    h2_style = ParagraphStyle(
        "GSH2", parent=styles["Heading2"], fontSize=12.5, textColor=colors.HexColor("#0F766E"), spaceBefore=10, spaceAfter=6
    )

    story = [
        Paragraph("GRIDSENSE AI — ENERGY INTELLIGENCE EXECUTIVE REPORT", title_style),
        Paragraph(
            f"Dataset: <b>{dataset.name}</b> &nbsp;|&nbsp; Period: {dataset.start_ts:%Y-%m-%d} to {dataset.end_ts:%Y-%m-%d} &nbsp;|&nbsp; Generated UTC: {datetime.now(timezone.utc):%Y-%m-%d %H:%M}",
            sub_style,
        ),
        Paragraph("1. Executive Telemetry Summary", h2_style),
    ]

    kpi_rows = [
        ["Metric", "Value", "Metric", "Value"],
        ["Total Consumption", f"{k['total_kwh']:,.1f} kWh", "Building Status", k["building_status"]],
        ["Mean / Peak Load", f"{k['mean_kw']:.2f} / {k['peak_kw']:.2f} kW", "Load Factor", f"{k['load_factor_pct']}%"],
        ["Efficiency Score", f"{k['efficiency_score']} / 100", "Estimated Spend", f"${k['estimated_cost_usd']:,.2f}"],
        ["Net Carbon", f"{carbon['net_emissions_kg']:,.1f} kgCO2e", "Anomalies Flagged", f"{total_anoms} ({k['critical_anomaly_count']} open critical)"],
    ]
    story.append(_styled_table(kpi_rows, [1.55 * inch, 1.85 * inch, 1.55 * inch, 2.25 * inch]))
    story.append(Spacer(1, 8))

    if mv is not None:
        story.append(Paragraph("2. Active ML Forecasting Benchmark", h2_style))
        ml_rows = [
            ["Model", "Version", "MAE (kWh)", "RMSE (kWh)", "R²", "Drift Status"],
            [
                mv.model_type,
                mv.version_tag,
                f"{mv.mae:.3f}",
                f"{mv.rmse:.3f}",
                f"{mv.r2:.3f}",
                (mv.drift_json or {}).get("status", "Healthy"),
            ],
        ]
        story.append(_styled_table(ml_rows, [1.2 * inch, 1.4 * inch, 1.0 * inch, 1.0 * inch, 0.8 * inch, 1.8 * inch]))
        story.append(Spacer(1, 8))

    if opt is not None:
        story.append(Paragraph("3. MILP Optimization Studio Impact", h2_style))
        opt_rows = [
            ["Solver Status", "Baseline Cost", "Optimized Cost", "Peak Reduction", "Carbon Abated"],
            [
                opt.solver_status,
                f"${opt.baseline_cost_usd:.2f}/day",
                f"${opt.optimized_cost_usd:.2f}/day",
                f"-{opt.peak_reduction_kw:.2f} kW",
                f"{opt.carbon_saved_kg:.1f} kgCO2e",
            ],
        ]
        story.append(_styled_table(opt_rows, [1.5 * inch, 1.35 * inch, 1.35 * inch, 1.45 * inch, 1.55 * inch]))
        story.append(Spacer(1, 8))

    if an["zone_comparison"]:
        story.append(Paragraph("4. Zone Energy & Intensity Attribution", h2_style))
        z_rows = [["Zone", "Total kWh", "Avg kW", "Peak kW", "Share %", "EUI (kWh/m²)"]]
        for z in an["zone_comparison"][:8]:
            z_rows.append(
                [z["zone"], f"{z['total_kwh']:,.1f}", f"{z['avg_kw']:.1f}", f"{z['peak_kw']:.1f}", f"{z['share_pct']}%", f"{z['eui_kwh_per_sqm']:.1f}"]
            )
        story.append(_styled_table(z_rows, [1.9 * inch, 1.15 * inch, 0.9 * inch, 0.9 * inch, 0.9 * inch, 1.45 * inch]))
        story.append(Spacer(1, 8))

    if anoms:
        story.append(Paragraph("5. Recent Flagged Anomalies", h2_style))
        a_rows = [["Timestamp", "Actual kWh", "Severity", "Type", "Status"]]
        for a in anoms[:8]:
            a_rows.append(
                [a.timestamp.strftime("%Y-%m-%d %H:%M"), f"{a.actual_kwh:.1f}", a.severity, a.anomaly_type, a.status]
            )
        story.append(_styled_table(a_rows, [1.6 * inch, 1.1 * inch, 1.0 * inch, 2.2 * inch, 1.3 * inch]))

    doc.build(story)


def _styled_table(rows: list, col_widths: list) -> Table:
    tbl = Table(rows, colWidths=col_widths)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#F8FAFC")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl
