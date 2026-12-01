"""Constraint-based Energy Optimization Studio powered by SciPy HiGHS LP solver."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sqlalchemy.orm import Session

from backend.core.cache import compute_cache
from backend.db.models import OptimizationRun
from backend.db.repositories import (
    get_active_model_version,
    get_forecast_points_for_model,
    get_or_create_carbon_config,
    load_building_series_df,
)
from backend.schemas.phase4 import OptimizationRequest


def _hourly_tariff(hour: int, req: OptimizationRequest) -> float:
    if 14 <= hour <= 20:
        return req.peak_rate_usd
    if hour >= 22 or hour < 6:
        return req.offpeak_rate_usd
    return req.mid_rate_usd


def solve_and_persist_optimization(
    db: Session,
    dataset_id: int,
    req: OptimizationRequest,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> Dict[str, Any]:
    """Solve 24-hour energy cost, peak-shaving, HVAC & BESS dispatch optimization via SciPy linprog."""
    if progress_cb:
        progress_cb(20, "Building 24h load & tariff profile")

    series_df = load_building_series_df(db, dataset_id)
    if series_df.empty:
        raise ValueError("Cannot optimize an empty dataset.")

    # Use active model's next 24h forecast if available, otherwise typical 24h profile
    active_model = get_active_model_version(db, dataset_id)
    hourly_base_kw = np.zeros(24, dtype=float)
    hours_seq = list(range(24))

    if active_model is not None:
        pts = [p for p in get_forecast_points_for_model(db, active_model.id) if p.is_future]
        if len(pts) >= 24:
            pts24 = pts[:24]
            hours_seq = [p.timestamp.hour for p in pts24]
            hourly_base_kw = np.array([max(1.0, float(p.predicted_kwh)) for p in pts24], dtype=float)

    if np.all(hourly_base_kw == 0.0):
        prof = series_df.groupby("hour")["power_kw"].mean().reindex(range(24)).ffill().bfill()
        hourly_base_kw = np.maximum(1.0, prof.values.astype(float))

    tariffs = np.array([_hourly_tariff(h, req) for h in hours_seq], dtype=float)
    carbon_cfg = get_or_create_carbon_config(db, dataset_id)
    hourly_carbon = {
        int(k): float(v) for k, v in (carbon_cfg.hourly_factors_json or {}).items()
    }
    carbon_factors = np.array(
        [hourly_carbon.get(h, float(carbon_cfg.grid_factor_kg_per_kwh)) for h in hours_seq],
        dtype=float,
    )

    T = 24
    # Split baseline load into rigid, shiftable, and curtailable HVAC portions
    shift_frac = req.shiftable_load_pct / 100.0
    hvac_curt_frac = req.hvac_curtailment_pct / 100.0
    flex_base = hourly_base_kw * shift_frac
    rigid_base = hourly_base_kw - flex_base
    total_flex_energy = float(np.sum(flex_base))

    # Variables layout (size = 5*T + 1):
    # [0..T-1]: shift_load[t]
    # [T..2T-1]: hvac_curt[t]
    # [2T..3T-1]: bess_chg[t]
    # [3T..4T-1]: bess_dis[t]
    # [4T..5T-1]: soc[t]
    # [5T]: peak_kw
    n_vars = 5 * T + 1
    idx_shift = lambda t: t
    idx_curt = lambda t: T + t
    idx_chg = lambda t: 2 * T + t
    idx_dis = lambda t: 3 * T + t
    idx_soc = lambda t: 4 * T + t
    idx_peak = 5 * T

    if progress_cb:
        progress_cb(50, "Solving LP/MILP constraints via HiGHS")

    # Objective: minimize sum_t tariff[t] * net_grid[t] + (demand_charge/30)*peak + small cycle penalty
    # net_grid[t] = rigid_base[t] + shift_load[t] - hvac_curt[t] + bess_chg[t] - bess_dis[t]
    c = np.zeros(n_vars, dtype=float)
    for t in range(T):
        c[idx_shift(t)] = tariffs[t]
        c[idx_curt(t)] = -tariffs[t]
        c[idx_chg(t)] = tariffs[t] + 0.003
        c[idx_dis(t)] = -tariffs[t] + 0.003
    c[idx_peak] = req.demand_charge_usd_per_kw / 30.0

    # Bounds
    bounds: List[tuple] = []
    max_shift_per_hour = max(total_flex_energy / T * 2.1, float(np.max(flex_base)) * 1.65)
    for t in range(T):
        bounds.append((0.0, max_shift_per_hour))
    for t in range(T):
        # Allow HVAC setback primarily during daytime/peak hours (08:00-21:00)
        curt_cap = float(hourly_base_kw[t] * hvac_curt_frac) if 8 <= hours_seq[t] <= 21 else 0.0
        bounds.append((0.0, curt_cap))
    for _t in range(T):
        bounds.append((0.0, req.bess_max_power_kw))
    for _t in range(T):
        bounds.append((0.0, req.bess_max_power_kw))

    soc_min = 0.15 * req.bess_capacity_kwh
    soc_max = 0.95 * req.bess_capacity_kwh
    soc_init = 0.50 * req.bess_capacity_kwh
    for _t in range(T):
        bounds.append((soc_min, soc_max))

    baseline_peak_kw = float(np.max(hourly_base_kw))
    peak_upper = float(req.peak_cap_kw) if (req.peak_cap_kw and req.peak_cap_kw >= baseline_peak_kw * 0.45) else baseline_peak_kw * 1.2
    bounds.append((0.0, peak_upper))

    # Equality constraints:
    # 1) Total shiftable energy conserved: sum(shift_load) == total_flex_energy
    # 2) Battery SOC dynamics for t=0..T-1
    A_eq = []
    b_eq = []

    row_shift = np.zeros(n_vars)
    for t in range(T):
        row_shift[idx_shift(t)] = 1.0
    A_eq.append(row_shift)
    b_eq.append(total_flex_energy)

    eff = req.bess_efficiency
    for t in range(T):
        row_soc = np.zeros(n_vars)
        row_soc[idx_soc(t)] = 1.0
        if t > 0:
            row_soc[idx_soc(t - 1)] = -1.0
        row_soc[idx_chg(t)] = -eff
        row_soc[idx_dis(t)] = 1.0 / eff
        A_eq.append(row_soc)
        b_eq.append(soc_init if t == 0 else 0.0)

    # Inequality constraints (A_ub @ x <= b_ub):
    # 1) net_grid[t] - peak_kw <= 0  => shift[t] - curt[t] + chg[t] - dis[t] - peak_kw <= -rigid_base[t]
    # 2) net_grid[t] >= 0 => -shift[t] + curt[t] - chg[t] + dis[t] <= rigid_base[t]
    # 3) End-of-day SOC >= soc_init => -soc[T-1] <= -soc_init
    A_ub = []
    b_ub = []
    for t in range(T):
        r_peak = np.zeros(n_vars)
        r_peak[idx_shift(t)] = 1.0
        r_peak[idx_curt(t)] = -1.0
        r_peak[idx_chg(t)] = 1.0
        r_peak[idx_dis(t)] = -1.0
        r_peak[idx_peak] = -1.0
        A_ub.append(r_peak)
        b_ub.append(-float(rigid_base[t]))

        r_nonneg = np.zeros(n_vars)
        r_nonneg[idx_shift(t)] = -1.0
        r_nonneg[idx_curt(t)] = 1.0
        r_nonneg[idx_chg(t)] = -1.0
        r_nonneg[idx_dis(t)] = 1.0
        A_ub.append(r_nonneg)
        b_ub.append(float(rigid_base[t]))

    r_end_soc = np.zeros(n_vars)
    r_end_soc[idx_soc(T - 1)] = -1.0
    A_ub.append(r_end_soc)
    b_ub.append(-soc_init)

    res = linprog(
        c=c,
        A_ub=np.array(A_ub),
        b_ub=np.array(b_ub),
        A_eq=np.array(A_eq),
        b_eq=np.array(b_eq),
        bounds=bounds,
        method="highs",
    )

    solver_status = "Optimal"
    if not res.success and req.peak_cap_kw is not None:
        # Relax hard peak cap if mathematically infeasible and solve best achievable peak
        bounds[-1] = (0.0, baseline_peak_kw * 1.2)
        res = linprog(
            c=c,
            A_ub=np.array(A_ub),
            b_ub=np.array(b_ub),
            A_eq=np.array(A_eq),
            b_eq=np.array(b_eq),
            bounds=bounds,
            method="highs",
        )
        solver_status = "Optimal (Peak Cap Relaxed)"

    if not res.success:
        raise RuntimeError(f"Optimization solver failed: {res.message}")

    x = res.x
    shift_opt = x[0:T]
    curt_opt = x[T : 2 * T]
    chg_opt = x[2 * T : 3 * T]
    dis_opt = x[3 * T : 4 * T]
    soc_opt = x[4 * T : 5 * T]

    optimized_kw = np.maximum(0.0, rigid_base + shift_opt - curt_opt + chg_opt - dis_opt)
    optimized_peak_kw = float(np.max(optimized_kw))

    base_energy_cost = float(np.sum(hourly_base_kw * tariffs))
    base_demand_cost = baseline_peak_kw * (req.demand_charge_usd_per_kw / 30.0)
    baseline_cost = base_energy_cost + base_demand_cost

    opt_energy_cost = float(np.sum(optimized_kw * tariffs))
    opt_demand_cost = optimized_peak_kw * (req.demand_charge_usd_per_kw / 30.0)
    optimized_cost = opt_energy_cost + opt_demand_cost

    cost_savings = max(0.0, baseline_cost - optimized_cost)
    cost_savings_pct = (cost_savings / baseline_cost * 100.0) if baseline_cost > 0 else 0.0
    peak_reduction = max(0.0, baseline_peak_kw - optimized_peak_kw)
    total_savings_kwh = float(max(0.0, np.sum(hourly_base_kw) - np.sum(optimized_kw)))
    carbon_saved_kg = float(np.sum((hourly_base_kw - optimized_kw) * carbon_factors))

    schedule = []
    for t in range(T):
        hr = hours_seq[t]
        bess_net = float(chg_opt[t] - dis_opt[t])
        soc_pct = (float(soc_opt[t]) / req.bess_capacity_kwh * 100.0) if req.bess_capacity_kwh > 0 else 0.0
        schedule.append(
            {
                "hour_index": t,
                "hour_label": f"{hr:02d}:00",
                "tariff_usd": round(float(tariffs[t]), 3),
                "baseline_kw": round(float(hourly_base_kw[t]), 2),
                "optimized_kw": round(float(optimized_kw[t]), 2),
                "shift_delta_kw": round(float(shift_opt[t] - flex_base[t]), 2),
                "hvac_curtail_kw": round(float(curt_opt[t]), 2),
                "bess_net_kw": round(bess_net, 2),
                "bess_soc_pct": round(soc_pct, 1),
            }
        )

    actions: List[Dict[str, Any]] = [
        {
            "category": "Peak Demand Shaving",
            "title": "Dispatch BESS & HVAC Setback During 14:00–20:00 TOU Peak",
            "impact": f"-{peak_reduction:.2f} kW peak reduction (-${cost_savings:.2f}/day)",
            "detail": f"Automated battery discharge (up to {req.bess_max_power_kw:.0f} kW) paired with {req.hvac_curtailment_pct:.0f}% peak-hour HVAC trim lowers peak demand from {baseline_peak_kw:.1f} kW to {optimized_peak_kw:.1f} kW.",
        },
        {
            "category": "Load Shifting",
            "title": "Reschedule EV Charging & Auxiliary Pumps to Off-Peak (22:00–06:00)",
            "impact": f"{total_flex_energy:.1f} kWh flexible demand time-shifted",
            "detail": f"Shifted flexible equipment loads out of ${req.peak_rate_usd:.2f}/kWh peak periods into ${req.offpeak_rate_usd:.2f}/kWh overnight intervals without losing daily throughput.",
        },
        {
            "category": "Carbon Arbitrage",
            "title": "Align Battery Charging With Low-Carbon Midday/Night Windows",
            "impact": f"{max(0.0, carbon_saved_kg):.1f} kgCO2e/day abated",
            "detail": "Charging BESS during lower-intensity hours and discharging during evening peak reduces both energy cost and Scope 2 carbon intensity.",
        },
    ]

    if progress_cb:
        progress_cb(90, "Saving optimization schedule")

    opt_run = OptimizationRun(
        dataset_id=dataset_id,
        solver_status=solver_status,
        constraints_json=req.model_dump(),
        baseline_cost_usd=round(baseline_cost, 2),
        optimized_cost_usd=round(optimized_cost, 2),
        baseline_peak_kw=round(baseline_peak_kw, 2),
        optimized_peak_kw=round(optimized_peak_kw, 2),
        peak_reduction_kw=round(peak_reduction, 2),
        total_savings_kwh=round(total_savings_kwh, 2),
        carbon_saved_kg=round(max(0.0, carbon_saved_kg), 2),
        schedule_json=schedule,
        actions_json=actions,
    )
    db.add(opt_run)
    db.commit()
    db.refresh(opt_run)
    compute_cache.invalidate_dataset(dataset_id)

    return serialize_optimization_run(opt_run)


def serialize_optimization_run(run: OptimizationRun) -> Dict[str, Any]:
    savings_usd = max(0.0, round(run.baseline_cost_usd - run.optimized_cost_usd, 2))
    savings_pct = round((savings_usd / run.baseline_cost_usd * 100.0) if run.baseline_cost_usd > 0 else 0.0, 1)
    return {
        "id": run.id,
        "dataset_id": run.dataset_id,
        "created_at": run.created_at,
        "solver_status": run.solver_status,
        "constraints": run.constraints_json or {},
        "baseline_cost_usd": run.baseline_cost_usd,
        "optimized_cost_usd": run.optimized_cost_usd,
        "cost_savings_usd": savings_usd,
        "cost_savings_pct": savings_pct,
        "baseline_peak_kw": run.baseline_peak_kw,
        "optimized_peak_kw": run.optimized_peak_kw,
        "peak_reduction_kw": run.peak_reduction_kw,
        "total_savings_kwh": run.total_savings_kwh,
        "carbon_saved_kg": run.carbon_saved_kg,
        "schedule": run.schedule_json or [],
        "actions": run.actions_json or [],
    }
