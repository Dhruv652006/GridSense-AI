"""Data-grounded AI Energy Copilot querying live telemetry, ML models, anomalies, and optimizer runs."""

from __future__ import annotations

from typing import Any, Dict, List

from sqlalchemy.orm import Session

from backend.db.models import BillSubmission, CopilotMessage, Dataset
from backend.db.repositories import (
    get_active_model_version,
    get_anomalies_paginated,
    get_latest_optimization_run,
)
from sqlalchemy import desc, select
from backend.services.analytics_service import build_command_overview, build_energy_analytics
from backend.services.carbon_service import compute_carbon_report


def ask_copilot(db: Session, dataset: Dataset, question: str) -> CopilotMessage:
    """Answer user question using strictly verified dataset metrics, models, and runs."""
    user_msg = CopilotMessage(
        dataset_id=dataset.id,
        role="user",
        content=question.strip(),
        citations_json=[],
        structured_data_json={},
    )
    db.add(user_msg)

    overview = build_command_overview(db, dataset)
    analytics = build_energy_analytics(db, dataset)
    carbon = compute_carbon_report(db, dataset.id)
    active_model = get_active_model_version(db, dataset.id)
    anomalies, total_anoms = get_anomalies_paginated(db, dataset.id, page=1, page_size=5)
    opt_run = get_latest_optimization_run(db, dataset.id)

    q = question.lower()
    kpis = overview["kpis"]
    citations: List[Dict[str, Any]] = []
    structured: Dict[str, Any] = {}
    sections: List[str] = []

    if any(w in q for w in ("anomal", "spike", "alert", "fault", "issue", "unusual")):
        if total_anoms == 0:
            sections.append(
                f"No anomalies are currently flagged in **{dataset.name}** across {dataset.unique_timestamps} monitoring intervals."
            )
        else:
            top = anomalies[0]
            sections.append(
                f"### Anomaly Intelligence Summary ({total_anoms} flagged)\n"
                f"- **Critical/High Open Alerts:** {kpis['critical_anomaly_count']}\n"
                f"- **Highest-Score Event:** `{top.timestamp.strftime('%Y-%m-%d %H:%M')}` — **{top.actual_kwh:.2f} kWh** "
                f"({top.severity} · {top.anomaly_type}, Z={top.z_score:+.2f})\n"
                f"- **Explanation:** {top.explanation}"
            )
            structured["top_anomalies"] = [
                {
                    "timestamp": a.timestamp.strftime("%Y-%m-%d %H:%M"),
                    "actual_kwh": round(a.actual_kwh, 2),
                    "severity": a.severity,
                    "status": a.status,
                    "type": a.anomaly_type,
                }
                for a in anomalies
            ]
        citations.append({"source": "anomalies_table", "count": total_anoms})

    elif any(w in q for w in ("forecast", "predict", "model", "shap", "accuracy", "mae", "rmse", "drift")):
        if active_model is None:
            sections.append(
                f"No forecast model has been trained yet for **{dataset.name}**. Open **AI Forecast Lab** to train Random Forest, XGBoost, and Seasonal ETS."
            )
        else:
            shap_top = (active_model.shap_json or {}).get("importance", [])[:4]
            shap_str = ", ".join(f"`{s['feature']}` ({s['share_pct']}%)" for s in shap_top)
            drift_st = (active_model.drift_json or {}).get("status", "Healthy")
            sections.append(
                f"### Active Forecast Model: `{active_model.model_type}` (`{active_model.version_tag}`)\n"
                f"- **Test Performance:** MAE = **{active_model.mae:.3f} kWh**, RMSE = **{active_model.rmse:.3f} kWh**, R² = **{active_model.r2:.3f}**\n"
                f"- **Next {active_model.horizon_hours}h Predicted Total:** **{kpis['predicted_horizon_kwh']} kWh**\n"
                f"- **Top SHAP Drivers:** {shap_str or 'N/A'}\n"
                f"- **Drift Status:** **{drift_st}** (PSI={(active_model.drift_json or {}).get('psi', 0.0)})"
            )
            structured["shap_top"] = shap_top
        citations.append({"source": "model_versions", "model": active_model.model_type if active_model else None})

    elif any(w in q for w in ("optim", "save", "saving", "battery", "bess", "schedule", "cost", "tariff")):
        if opt_run is None:
            sections.append(
                f"Current estimated utility spend for **{dataset.name}** is **${kpis['estimated_cost_usd']:,.2f}** "
                f"(peak demand **{kpis['peak_kw']:.2f} kW**). Run the MILP solver in **Optimization Studio** to compute exact BESS & load-shifting savings."
            )
        else:
            save_usd = max(0.0, opt_run.baseline_cost_usd - opt_run.optimized_cost_usd)
            save_pct = (save_usd / opt_run.baseline_cost_usd * 100.0) if opt_run.baseline_cost_usd > 0 else 0.0
            sections.append(
                f"### Optimization Studio Latest Run (`{opt_run.solver_status}`)\n"
                f"- **Daily Cost Reduction:** **${opt_run.baseline_cost_usd:.2f} → ${opt_run.optimized_cost_usd:.2f}** (saves **${save_usd:.2f}/day**, **{save_pct:.1f}%**)\n"
                f"- **Peak Demand Shaving:** **{opt_run.baseline_peak_kw:.1f} kW → {opt_run.optimized_peak_kw:.1f} kW** (-{opt_run.peak_reduction_kw:.1f} kW)\n"
                f"- **Carbon Abated:** **{opt_run.carbon_saved_kg:.1f} kgCO2e/day**"
            )
            structured["optimization_actions"] = opt_run.actions_json
        citations.append({"source": "optimization_runs", "estimated_cost_usd": kpis["estimated_cost_usd"]})

    elif any(w in q for w in ("carbon", "co2", "emission", "green", "scope", "renewable")):
        sections.append(
            f"### Carbon Intelligence Ledger ({carbon['config']['region_name']})\n"
            f"- **Net Emissions:** **{carbon['net_emissions_kg']:,.1f} kgCO2e** (**{carbon['net_emissions_tonnes']:.3f} tCO2e**)\n"
            f"- **Gross Emissions:** {carbon['gross_emissions_kg']:,.1f} kgCO2e | **Renewable Offset ({carbon['config']['renewable_offset_pct']}%):** -{carbon['renewable_abated_kg']:,.1f} kgCO2e\n"
            f"- **Carbon Intensity:** **{carbon['intensity_kg_per_sqm']:.2f} kgCO2e/m²** (effective factor `{carbon['effective_factor_kg_per_kwh']:.4f} kg/kWh`)"
        )
        structured["zone_emissions"] = carbon["zone_emissions"][:5]
        citations.append({"source": "carbon_configs", "method": carbon["config"]["accounting_method"]})

    elif any(w in q for w in ("bill", "bescom", "mescom", "hescom", "gescom", "cesc", "invoice", "monthly")):
        confirmed_bills = list(
            db.scalars(
                select(BillSubmission)
                .where(BillSubmission.status == "Confirmed")
                .order_by(desc(BillSubmission.billing_end_date), desc(BillSubmission.id))
                .limit(10)
            ).all()
        )
        if not confirmed_bills:
            sections.append(
                "No verified electricity bills have been confirmed yet. Upload and confirm a bill in **Data & Reports → AI Electricity Bill Scanner**."
            )
        else:
            tot_kwh = sum(float(b.total_kwh or 0.0) for b in confirmed_bills)
            latest_b = confirmed_bills[0]
            sections.append(
                f"### Verified Monthly Electricity Bills ({len(confirmed_bills)} confirmed)\n"
                f"- **Total Verified Billed Usage:** **{tot_kwh:,.1f} kWh**\n"
                f"- **Latest Confirmed Bill:** `{latest_b.provider_name or 'Provider'}` "
                f"({latest_b.billing_start_date} to {latest_b.billing_end_date}) — **{latest_b.total_kwh or 0:,.1f} kWh**"
                + (f" · **{latest_b.currency or ''} {latest_b.total_amount:,.2f}**" if latest_b.total_amount else "")
                + "\n- *Note: Monthly bills are kept separate from hourly building sensor/interval predictions.*"
            )
            structured["confirmed_bills"] = [
                {
                    "provider": b.provider_name,
                    "period": f"{b.billing_start_date} to {b.billing_end_date}",
                    "kwh": b.total_kwh,
                    "amount": b.total_amount,
                    "currency": b.currency,
                }
                for b in confirmed_bills[:5]
            ]
        citations.append({"source": "bill_submissions", "confirmed_count": len(confirmed_bills)})

    elif any(w in q for w in ("zone", "floor", "equipment", "chiller", "hvac", "twin")):
        zones = analytics["zone_comparison"][:5]
        equips = analytics["equipment_comparison"][:5]
        z_lines = "\n".join(
            f"- **{z['zone']}**: {z['total_kwh']:,.1f} kWh ({z['share_pct']}% share, peak {z['peak_kw']:.1f} kW, EUI {z['eui_kwh_per_sqm']:.1f} kWh/m²)"
            for z in zones
        )
        sections.append(
            f"### Zone & Equipment Breakdown\n"
            f"{z_lines or '- Zone-level telemetry is not present in this 2-column dataset.'}"
        )
        structured["top_zones"] = zones
        structured["top_equipment"] = equips
        citations.append({"source": "telemetry_readings", "zones_count": len(analytics["zone_comparison"])})

    else:
        top_zone = analytics["zone_comparison"][0] if analytics["zone_comparison"] else None
        zone_note = (
            f"\n- **Top Consuming Zone:** `{top_zone['zone']}` ({top_zone['share_pct']}% of total load)"
            if top_zone
            else ""
        )
        sections.append(
            f"### Executive Building Intelligence — {dataset.name}\n"
            f"- **Status:** `{kpis['building_status']}` ({kpis['trend_label']}, {kpis['trend_pct']:+.1f}%)\n"
            f"- **Total Consumption:** **{kpis['total_kwh']:,.1f} kWh** (Avg **{kpis['mean_kw']:.2f} kW**, Peak **{kpis['peak_kw']:.2f} kW** at `{kpis['peak_timestamp']}`)\n"
            f"- **Efficiency Score:** **{kpis['efficiency_score']}/100** | **Load Factor:** {kpis['load_factor_pct']}%\n"
            f"- **Est. Cost & Carbon:** **${kpis['estimated_cost_usd']:,.2f}** · **{kpis['carbon_emissions_kg']:,.1f} kgCO2e**\n"
            f"- **Anomalies Flagged:** **{kpis['anomaly_count']}** ({kpis['critical_anomaly_count']} open high/critical)"
            f"{zone_note}"
        )
        structured["kpis"] = kpis
        citations.append({"source": "command_overview", "dataset_id": dataset.id})

    assistant_msg = CopilotMessage(
        dataset_id=dataset.id,
        role="assistant",
        content="\n\n".join(sections),
        citations_json=citations,
        structured_data_json=structured,
    )
    db.add(assistant_msg)
    db.commit()
    db.refresh(assistant_msg)
    return assistant_msg
