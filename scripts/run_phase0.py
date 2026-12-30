#!/usr/bin/env python3
"""Single documented reproducible entrypoint for SANITATION PARADOX Phase 0 proof-of-concept.

Generates all machine-readable CSV/JSON tables and synthetic proof-of-concept figures
under results/phase0/feasibility_results/ directly from config/phase0.yaml.
No hard-coded results; every plotted point and reported value is computed here.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import yaml

from sanitation.allocation import (
    SiteSpec,
    exact_enumerate_small_n,
    optimize_independent_dp,
    policy_baseline,
    policy_breadth,
    policy_depth_ex_ante,
    policy_depth_random,
)
from sanitation.ecology import (
    M0Params,
    M1ExposureParams,
    M2BioParams,
    evaluate_m1_exposure,
    m0_analytic_zero_immigration,
    simulate_m0,
    simulate_m2_bioaugmentation,
)
from sanitation.network import (
    exact_network_enumeration,
    make_hub_and_spoke,
    make_ring_network,
    make_source_sink_chain,
    simulate_network,
)

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "config" / "phase0.yaml"
OUT_DIR = ROOT / "results" / "phase0" / "feasibility_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

STATUS_COUNTS: dict[str, int] = {"CONVERGED": 0, "NONCONVERGED": 0, "FAILED": 0}


def track_status(status: str) -> None:
    STATUS_COUNTS[status] = STATUS_COUNTS.get(status, 0) + 1


def run_m0_m1_m2(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    sol_cfg = cfg["solver"]
    hs = np.linspace(0.0, 1.0, 21)
    rows: list[dict[str, Any]] = []

    for sc_name, sc_dict in cfg["m0_scenarios"].items():
        p = M0Params(**sc_dict)
        for h in hs:
            sim_eq = simulate_m0(
                p,
                float(h),
                t_horizon=sol_cfg["t_horizon_eq"],
                n_points=sol_cfg["n_eval_points"],
                method=sol_cfg["method"],
                rtol=sol_cfg["rtol"],
                atol=sol_cfg["atol"],
                eq_derivative_tol=sol_cfg["eq_derivative_tol"],
            )
            track_status(sim_eq.status)
            sim_tr = simulate_m0(
                p,
                float(h),
                t_horizon=sol_cfg["t_horizon_transient"],
                n_points=97,
                method=sol_cfg["method"],
                rtol=sol_cfg["rtol"],
                atol=sol_cfg["atol"],
                eq_derivative_tol=sol_cfg["eq_derivative_tol"],
            )
            ana_H = np.nan
            ana_C = np.nan
            regime = "open_or_bistable"
            if p.lambda_H0 == 0.0 and p.lambda_C0 == 0.0 and (p.delta > 0 or p.C0 == 0.0):
                ana = m0_analytic_zero_immigration(p, float(h))
                ana_H = ana.H_star
                ana_C = ana.C_star
                regime = ana.regime
            tot = sim_eq.H_end + sim_eq.C_end
            rel = (sim_eq.H_end / tot) if tot > 1e-12 else 0.0
            rows.append(
                {
                    "scenario": sc_name,
                    "h": round(float(h), 4),
                    "phi": p.release_ratio_phi,
                    "delta": p.delta,
                    "H_eq_ode": sim_eq.H_end,
                    "C_eq_ode": sim_eq.C_end,
                    "H_eq_analytic": ana_H,
                    "C_eq_analytic": ana_C,
                    "total_load_ode": tot,
                    "relative_share_H": rel,
                    "H_transient_24h_avg": sim_tr.H_time_avg,
                    "regime": regime,
                    "solver_status_eq": sim_eq.status,
                    "max_rhs_eq": sim_eq.max_rhs_end,
                }
            )

    df_m0 = pd.DataFrame(rows)
    df_m0.to_csv(OUT_DIR / "m0_dose_response_and_nulls.csv", index=False)

    # M1 exposure separation & M2 bioaugmentation regimes
    p_open = M0Params(**cfg["m0_scenarios"]["open_system_recontamination"])
    e_cfg = cfg["m1_exposure"]
    m1_rows: list[dict[str, Any]] = []
    for h in [0.0, 0.2, 0.35, 0.5, 0.75, 1.0]:
        for label, r_host in [("high_host_resistance", e_cfg["r_host_high"]), ("low_host_resistance", e_cfg["r_host_low"])]:
            m1p = M1ExposureParams(
                c_touch=e_cfg["c_touch"],
                area_contact=e_cfg["area_contact"],
                transfer_eff=e_cfg["transfer_eff"],
                k_dose=e_cfg["k_dose"],
                r_host=r_host,
            )
            res = evaluate_m1_exposure(p_open, m1p, h=h, t_horizon=sol_cfg["t_horizon_transient"])
            m1_rows.append(
                {
                    "module": "M1_exposure",
                    "regime": label,
                    "h": h,
                    "surface_H_avg": res.surface_H_avg,
                    "viable_intake_E": res.viable_intake_E,
                    "acquisition_prob": res.acquisition_prob,
                    "B_end": np.nan,
                }
            )
    base_eq = simulate_m0(p_open, h=0.0, t_horizon=sol_cfg["t_horizon_eq"])
    m1_rows.append(
        {
            "module": "M2_bioaugmentation",
            "regime": "baseline_no_bio",
            "h": 0.0,
            "surface_H_avg": base_eq.H_end,
            "viable_intake_E": np.nan,
            "acquisition_prob": np.nan,
            "B_end": 0.0,
        }
    )
    for b_name, b_dict in cfg["m2_bioaugmentation"].items():
        b_res = simulate_m2_bioaugmentation(p_open, M2BioParams(**b_dict), h=0.0, t_horizon=sol_cfg["t_horizon_eq"])
        track_status(b_res["status"])
        m1_rows.append(
            {
                "module": "M2_bioaugmentation",
                "regime": b_name,
                "h": 0.0,
                "surface_H_avg": b_res["H_end"],
                "viable_intake_E": np.nan,
                "acquisition_prob": np.nan,
                "B_end": b_res["B_end"],
            }
        )
    df_m1m2 = pd.DataFrame(m1_rows)
    df_m1m2.to_csv(OUT_DIR / "m1_m2_exposure_and_bioaugmentation.csv", index=False)
    return df_m0, df_m1m2


def run_allocation_comparisons(cfg: dict[str, Any]) -> pd.DataFrame:
    alloc_cfg = cfg["allocation"]
    seed = int(cfg["meta"]["seed"])
    n = int(alloc_cfg["n_sites_independent"])
    budgets_frac = alloc_cfg["budget_fractions"]

    p_peak = M0Params(**cfg["m0_scenarios"]["competitive_release_peak"])
    p_null = M0Params(**cfg["m0_scenarios"]["null_no_competition"])
    p_unused = M0Params(**cfg["m0_scenarios"]["unused_budget_worse_than_baseline"])

    fn_peak = lambda h: m0_analytic_zero_immigration(p_peak, h).H_star
    fn_null = lambda h: m0_analytic_zero_immigration(p_null, h).H_star
    fn_unused = lambda h: m0_analytic_zero_immigration(p_unused, h).H_star

    scenarios = [
        ("S1_identical_nonmonotone_linear", [SiteSpec(i, weight=1.0, cost_gamma=1.0) for i in range(n)], [fn_peak] * n),
        ("S2_heterogeneous_nonmonotone_linear", [SiteSpec(i, weight=0.5 + 0.3 * i, cost_gamma=1.0) for i in range(n)], [fn_peak] * n),
        ("S3_counterexample_convex_cost_monotone", [SiteSpec(i, weight=1.0, cost_gamma=alloc_cfg["cost_curvature_gamma_convex"]) for i in range(n)], [fn_null] * n),
        ("S4_unused_budget_worse_than_baseline", [SiteSpec(i, weight=1.0, cost_gamma=1.0) for i in range(n)], [fn_unused] * n),
    ]

    rows: list[dict[str, Any]] = []
    for sc_name, sites, fns in scenarios:
        max_cost = sum(s.cost(1.0) for s in sites)
        for frac in budgets_frac:
            B = float(frac * max_cost)
            A = policy_baseline(sites, fns, B)
            Bm = policy_breadth(sites, fns, B)
            Ct = policy_depth_ex_ante(sites, fns, B)
            Cr = policy_depth_random(sites, fns, B, n_replicates=alloc_cfg["random_focus_replicates"], seed=seed)
            D_ineq = optimize_independent_dp(sites, fns, B, grid_step=0.05, require_full_spend=False)
            D_eq = optimize_independent_dp(sites, fns, B, grid_step=0.05, require_full_spend=True)

            # Equal-cost check for B and C_targeted
            assert Bm.feasible and Ct.feasible and D_ineq.feasible and D_eq.feasible
            winner = min(
                [("A_baseline", A.objective_J), ("B_breadth", Bm.objective_J), ("C_depth_targeted", Ct.objective_J), ("D_opt_ineq", D_ineq.objective_J)],
                key=lambda x: x[1],
            )[0]
            rows.append(
                {
                    "scenario": sc_name,
                    "budget_fraction": frac,
                    "budget_B": B,
                    "J_A_baseline": A.objective_J,
                    "J_B_breadth": Bm.objective_J,
                    "cost_B": Bm.total_cost,
                    "J_C_depth_targeted": Ct.objective_J,
                    "cost_C_targeted": Ct.total_cost,
                    "J_C_depth_random_mean": Cr["mean_J"],
                    "J_C_depth_random_sd": Cr["sd_J"],
                    "J_D_opt_ineq": D_ineq.objective_J,
                    "cost_D_ineq": D_ineq.total_cost,
                    "J_D_opt_full_spend": D_eq.objective_J,
                    "cost_D_full_spend": D_eq.total_cost,
                    "B_minus_C_abs": Bm.objective_J - Ct.objective_J,
                    "B_worse_than_A": bool(Bm.objective_J > A.objective_J + 1e-9),
                    "winner": winner,
                }
            )

    # Also log small-N exact enumeration parity benchmark
    sites_5 = [SiteSpec(i, weight=1.0 + 0.25 * i) for i in range(5)]
    fns_5 = [fn_peak] * 5
    dp5 = optimize_independent_dp(sites_5, fns_5, budget=1.5, grid_step=0.25, require_full_spend=False)
    en5 = exact_enumerate_small_n(sites_5, fns_5, budget=1.5, grid_step=0.25)
    assert abs(dp5.objective_J - en5.objective_J) < 1e-9

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "allocation_equal_budget_comparison.csv", index=False)
    return df


def run_network_experiments(cfg: dict[str, Any]) -> pd.DataFrame:
    p_open = M0Params(**cfg["m0_scenarios"]["open_system_recontamination"])
    alloc_cfg = cfg["allocation"]
    mu_weak = float(alloc_cfg["network_migration_weak"])
    mu_strong = float(alloc_cfg["network_migration_strong"])

    rows: list[dict[str, Any]] = []
    for mu_label, mu in [("weak_migration", mu_weak), ("strong_migration", mu_strong)]:
        # 1. Hub-and-spoke N=5, Budget = 1.0
        hub = make_hub_and_spoke(5, p_open, mu_H=mu, mu_C=mu)
        policies_hub = {
            "A_baseline": np.zeros(5),
            "B_breadth": np.full(5, 0.20),
            "C_depth_hub": np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
            "C_depth_spoke": np.array([0.0, 1.0, 0.0, 0.0, 0.0]),
        }
        enum_hub = exact_network_enumeration(hub, budget=1.0, levels=(0.0, 0.5, 1.0), t_horizon=120.0)
        policies_hub["D_exact_enum"] = enum_hub["h_opt"]
        base_H_hub = simulate_network(hub, np.zeros(5), t_horizon=120.0)["H_avg"]
        for pname, hvec in policies_hub.items():
            res = simulate_network(hub, hvec, t_horizon=120.0)
            track_status(res["status"])
            untreated_idx = np.where(hvec < 1e-9)[0]
            spillover = float(np.mean(res["H_avg"][untreated_idx] - base_H_hub[untreated_idx])) if len(untreated_idx) > 0 else 0.0
            rows.append(
                {
                    "topology": "hub_and_spoke_N5",
                    "migration_regime": mu_label,
                    "mu": mu,
                    "budget": 1.0,
                    "policy": pname,
                    "cost": float(np.sum(hvec)),
                    "J_time_avg": res["J_time_avg"],
                    "J_eq": res["J_eq"],
                    "untreated_spillover_delta_H": spillover,
                    "status": res["status"],
                }
            )

        # 2. Source-sink chain N=5, Budget = 1.0
        ss = make_source_sink_chain(5, p_open, mu_H=mu, mu_C=mu)
        policies_ss = {
            "A_baseline": np.zeros(5),
            "B_breadth": np.full(5, 0.20),
            "C_depth_source": np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
            "C_depth_sink": np.array([0.0, 0.0, 0.0, 0.0, 1.0]),
        }
        enum_ss = exact_network_enumeration(ss, budget=1.0, levels=(0.0, 0.5, 1.0), t_horizon=120.0)
        policies_ss["D_exact_enum"] = enum_ss["h_opt"]
        base_H_ss = simulate_network(ss, np.zeros(5), t_horizon=120.0)["H_avg"]
        for pname, hvec in policies_ss.items():
            res = simulate_network(ss, hvec, t_horizon=120.0)
            track_status(res["status"])
            untreated_idx = np.where(hvec < 1e-9)[0]
            spillover = float(np.mean(res["H_avg"][untreated_idx] - base_H_ss[untreated_idx])) if len(untreated_idx) > 0 else 0.0
            rows.append(
                {
                    "topology": "source_sink_chain_N5",
                    "migration_regime": mu_label,
                    "mu": mu,
                    "budget": 1.0,
                    "policy": pname,
                    "cost": float(np.sum(hvec)),
                    "J_time_avg": res["J_time_avg"],
                    "J_eq": res["J_eq"],
                    "untreated_spillover_delta_H": spillover,
                    "status": res["status"],
                }
            )

        # 3. Ring N=6, Budget = 2.0: Clustered vs Dispersed placement vs Breadth
        ring = make_ring_network(6, p_open, mu_H=mu, mu_C=mu)
        policies_ring = {
            "A_baseline": np.zeros(6),
            "B_breadth": np.full(6, 2.0 / 6.0),
            "C_depth_clustered": np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
            "C_depth_dispersed": np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        }
        base_H_ring = simulate_network(ring, np.zeros(6), t_horizon=120.0)["H_avg"]
        for pname, hvec in policies_ring.items():
            res = simulate_network(ring, hvec, t_horizon=120.0)
            track_status(res["status"])
            untreated_idx = np.where(hvec < 1e-9)[0]
            spillover = float(np.mean(res["H_avg"][untreated_idx] - base_H_ring[untreated_idx])) if len(untreated_idx) > 0 else 0.0
            rows.append(
                {
                    "topology": "ring_N6_clustered_vs_dispersed",
                    "migration_regime": mu_label,
                    "mu": mu,
                    "budget": 2.0,
                    "policy": pname,
                    "cost": float(np.sum(hvec)),
                    "J_time_avg": res["J_time_avg"],
                    "J_eq": res["J_eq"],
                    "untreated_spillover_delta_H": spillover,
                    "status": res["status"],
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "network_allocation_comparison.csv", index=False)
    return df


def run_phase_diagrams(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    g = int(cfg["allocation"]["phase_grid_size"])
    base = M0Params(**cfg["m0_scenarios"]["competitive_release_peak"])

    # Phase Diagram 1: (k_C / k_H) vs (a_HC / a_CC) at fixed budget fraction b = 0.30, linear cost
    ratios_k = np.linspace(0.5, 4.0, g)
    ratios_a = np.linspace(0.0, 0.90, g)
    n = 10
    sites = [SiteSpec(i, weight=1.0, cost_gamma=1.0) for i in range(n)]
    B = 3.0
    rows1: list[dict[str, Any]] = []
    for rk in ratios_k:
        for ra in ratios_a:
            p = M0Params(
                r_H=base.r_H,
                r_C=base.r_C,
                m_H0=base.m_H0,
                m_C0=base.m_C0,
                k_H=base.k_H,
                k_C=base.k_H * float(rk),
                a_HH=1.0,
                a_CC=1.0,
                a_HC=float(ra),
                a_CH=0.25,
            )
            fn = lambda h, pp=p: m0_analytic_zero_immigration(pp, h).H_star
            fns = [fn] * n
            A = policy_baseline(sites, fns, B)
            Bm = policy_breadth(sites, fns, B)
            Ct = policy_depth_ex_ante(sites, fns, B)
            if abs(Bm.objective_J - Ct.objective_J) <= 1e-6:
                if A.objective_J < Bm.objective_J - 1e-6:
                    win = "Unused_Baseline"
                else:
                    win = "Tie_Linear"
            elif A.objective_J < min(Bm.objective_J, Ct.objective_J) - 1e-6:
                win = "Unused_Baseline"
            elif Ct.objective_J < Bm.objective_J:
                win = "Depth"
            else:
                win = "Breadth"
            rel_regret = (Bm.objective_J - Ct.objective_J) / max(A.objective_J, 1e-9)
            rows1.append(
                {
                    "kC_over_kH": float(rk),
                    "aHC_over_aCC": float(ra),
                    "Phi": float(rk * ra),
                    "J_A": A.objective_J,
                    "J_B": Bm.objective_J,
                    "J_C": Ct.objective_J,
                    "B_minus_C_over_A": float(rel_regret),
                    "winner": win,
                }
            )
    df_p1 = pd.DataFrame(rows1)
    df_p1.to_csv(OUT_DIR / "phase_diagram_ecology_control.csv", index=False)

    # Phase Diagram 2: Budget fraction b vs cost curvature gamma under canonical competitive_release_peak
    b_vals = np.linspace(0.10, 0.90, g)
    gammas = np.linspace(0.60, 2.00, g)
    fn_peak = lambda h: m0_analytic_zero_immigration(base, h).H_star
    rows2: list[dict[str, Any]] = []
    for bv in b_vals:
        for gam in gammas:
            s_list = [SiteSpec(i, weight=1.0, cost_gamma=float(gam)) for i in range(n)]
            fns = [fn_peak] * n
            B_val = float(bv * n)
            A = policy_baseline(s_list, fns, B_val)
            Bm = policy_breadth(s_list, fns, B_val)
            Ct = policy_depth_ex_ante(s_list, fns, B_val)
            if A.objective_J < min(Bm.objective_J, Ct.objective_J) - 1e-6:
                win = "Unused_Baseline"
            elif Ct.objective_J < Bm.objective_J - 1e-6:
                win = "Depth"
            elif Bm.objective_J < Ct.objective_J - 1e-6:
                win = "Breadth"
            else:
                win = "Tie"
            rows2.append(
                {
                    "budget_fraction": float(bv),
                    "cost_gamma": float(gam),
                    "J_A": A.objective_J,
                    "J_B": Bm.objective_J,
                    "J_C": Ct.objective_J,
                    "B_minus_C_over_A": float((Bm.objective_J - Ct.objective_J) / max(A.objective_J, 1e-9)),
                    "winner": win,
                }
            )
    df_p2 = pd.DataFrame(rows2)
    df_p2.to_csv(OUT_DIR / "phase_diagram_budget_curvature.csv", index=False)
    return df_p1, df_p2


def run_crct_power_illustration(cfg: dict[str, Any]) -> pd.DataFrame:
    """Bounded analytical/simulation power illustration for equal-budget C vs B cRCT.

    NOTE: Strictly a planning/calibration framework over hypothetical standardized effect
    sizes (Cohen's d on log10 viable CFU/cm^2); NOT an empirical power claim.
    """
    rows: list[dict[str, Any]] = []
    z_alpha = 1.959963984540054  # two-sided alpha = 0.05
    m_sites_per_cluster = 10
    for n_clusters_per_arm in [6, 12, 18, 24]:
        for icc in [0.02, 0.05, 0.10]:
            deff = 1.0 + (m_sites_per_cluster - 1) * icc
            for d_std in [0.30, 0.40, 0.50]:
                # Effective sample size per arm: n_eff = (n_clusters_per_arm * m) / deff
                n_eff = (n_clusters_per_arm * m_sites_per_cluster) / deff
                se = np.sqrt(2.0 / n_eff)
                ncp = d_std / se
                # Two-sided normal-approx power (conservative DF note in crct_design_concept.md)
                from scipy.stats import norm
                power = float(1.0 - norm.cdf(z_alpha - ncp) + norm.cdf(-z_alpha - ncp))
                rows.append(
                    {
                        "clusters_per_arm": n_clusters_per_arm,
                        "total_clusters_2arm": 2 * n_clusters_per_arm,
                        "sites_per_cluster": m_sites_per_cluster,
                        "icc": icc,
                        "design_effect": round(deff, 3),
                        "hypothetical_std_effect_d": d_std,
                        "approx_power_alpha05": round(power, 4),
                        "status_note": "hypothetical_planning_framework_only",
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "crct_power_simulation_framework.csv", index=False)
    return df


def make_figures(
    df_m0: pd.DataFrame,
    df_m1m2: pd.DataFrame,
    df_alloc: pd.DataFrame,
    df_net: pd.DataFrame,
    df_p1: pd.DataFrame,
    df_p2: pd.DataFrame,
) -> None:
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})

    # Figure 1: M0 Ecology, Nulls, Compositional Artifact, M2 Bioaugmentation
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=180)
    ax = axes[0]
    styles = {
        "competitive_release_peak": ("#b2182b", "-", "Competitive release (closed, Phi>1)"),
        "open_system_recontamination": ("#ef8a62", "--", "Open system (smooth peak + floor)"),
        "null_no_competition": ("#2166ac", "-", "Null: No competition"),
        "null_symmetric_suppression": ("#4393c3", "-.", "Null: Symmetric suppression"),
        "null_competitor_absent": ("#67a9cf", ":", "Null: Competitor absent"),
        "null_immigration_dominant": ("#1b7837", "--", "Null: Immigration dominant"),
    }
    for sc, (col, ls, lbl) in styles.items():
        sub = df_m0[df_m0["scenario"] == sc]
        ax.plot(sub["h"], sub["H_eq_ode"], color=col, linestyle=ls, linewidth=1.8, label=lbl)
    ax.set_xlabel("Incremental hygiene intensity h")
    ax.set_ylabel("Equilibrium harmful burden H* (10^3 CFU/cm^2)")
    ax.set_title("A. M0 Competitive Release vs Critical Nulls")
    ax.legend(fontsize=7.2, loc="upper right")

    ax = axes[1]
    sub_ca = df_m0[df_m0["scenario"] == "compositional_artifact"]
    l1 = ax.plot(sub_ca["h"], sub_ca["H_eq_ode"], color="#2166ac", lw=2.0, label="Absolute burden H* (falls)")
    ax2 = ax.twinx()
    l2 = ax2.plot(sub_ca["h"], sub_ca["relative_share_H"], color="#d6604d", lw=2.0, ls="--", label="Relative share H*/(H*+C*) (rises)")
    ax.set_xlabel("Incremental hygiene intensity h")
    ax.set_ylabel("Absolute H* (10^3 CFU/cm^2)", color="#2166ac")
    ax2.set_ylabel("Relative share H*/(H*+C*)", color="#d6604d")
    ax.set_title("B. Compositional Artifact Counterexample")
    lns = l1 + l2
    ax.legend(lns, [l.get_label() for l in lns], fontsize=7.5, loc="center right")

    ax = axes[2]
    sub_m2 = df_m1m2[df_m1m2["module"] == "M2_bioaugmentation"]
    labels = ["Baseline\n(no B)", "Beneficial\nexclusion", "Engraftment\nfailure (null)", "Adverse\ndisplacement"]
    order = ["baseline_no_bio", "beneficial_exclusion", "engraftment_failure_null", "adverse_commensal_displacement"]
    vals = [float(sub_m2[sub_m2["regime"] == r]["surface_H_avg"].iloc[0]) for r in order]
    colors = ["#636363", "#1b7837", "#3182bd", "#b2182b"]
    ax.bar(range(len(order)), vals, color=colors, width=0.58)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Equilibrium H* at h=0 (10^3 CFU/cm^2)")
    ax.set_title("C. M2 Bioaugmentation: 3 Regimes (Hypothetical)")
    fig.suptitle("Figure 1 (Synthetic Proof-of-Concept): Ecological Mechanism, Nulls, Compositional Artifact & Bioaugmentation", fontsize=10, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_m0_ecology_and_nulls.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Equal-budget allocation comparisons (4 panels)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), dpi=180)
    panel_meta = [
        ("S1_identical_nonmonotone_linear", "A. Identical Sites, Nonmonotone M0 (Linear Cost)"),
        ("S2_heterogeneous_nonmonotone_linear", "B. Heterogeneous Weights, Nonmonotone M0"),
        ("S3_counterexample_convex_cost_monotone", "C. Counterexample: Convex Cost + Monotone (Breadth Wins)"),
        ("S4_unused_budget_worse_than_baseline", "D. Unused-Budget Regime (Full Spend Worse than Baseline)"),
    ]
    for ax, (sc, title) in zip(axes.flat, panel_meta):
        sub = df_alloc[df_alloc["scenario"] == sc]
        ax.plot(sub["budget_fraction"], sub["J_A_baseline"], color="#636363", ls=":", lw=1.6, label="A: Baseline (cost=0)")
        ax.plot(sub["budget_fraction"], sub["J_B_breadth"], color="#d6604d", lw=2.0, marker="o", ms=3.5, label="B: Breadth (equal h)")
        ax.plot(sub["budget_fraction"], sub["J_C_depth_targeted"], color="#2166ac", lw=2.0, marker="s", ms=3.5, label="C: Depth (ex-ante targeted)")
        ax.plot(sub["budget_fraction"], sub["J_C_depth_random_mean"], color="#74add1", ls="--", lw=1.5, label="C_rand: Random focus (mean)")
        ax.plot(sub["budget_fraction"], sub["J_D_opt_ineq"], color="#1b7837", ls="-.", lw=1.8, label="D: Exact DP Opt (cost <= B)")
        ax.set_xlabel("Incremental budget fraction B / B_max")
        ax.set_ylabel("Objective J (weighted viable H*)")
        ax.set_title(title)
        ax.legend(fontsize=7.2, loc="best")
    fig.suptitle("Figure 2 (Synthetic Proof-of-Concept): Equal-Budget Allocation Policy Rankings Across Curvature & Ecology", fontsize=10.5, y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_allocation_breadth_vs_depth.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Network topologies under weak vs strong migration
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=180)
    topo_meta = [
        ("hub_and_spoke_N5", "A. Hub-and-Spoke (N=5, B=1.0)"),
        ("source_sink_chain_N5", "B. Source-Sink Chain (N=5, B=1.0)"),
        ("ring_N6_clustered_vs_dispersed", "C. Ring N=6: Clustered vs Dispersed (B=2.0)"),
    ]
    for ax, (topo, title) in zip(axes, topo_meta):
        sub = df_net[df_net["topology"] == topo]
        pols = list(dict.fromkeys(sub["policy"]))
        x = np.arange(len(pols))
        w = 0.36
        weak_vals = [float(sub[(sub["policy"] == p) & (sub["migration_regime"] == "weak_migration")]["J_time_avg"].iloc[0]) for p in pols]
        strong_vals = [float(sub[(sub["policy"] == p) & (sub["migration_regime"] == "strong_migration")]["J_time_avg"].iloc[0]) for p in pols]
        ax.bar(x - w / 2, weak_vals, width=w, color="#4393c3", label="Weak migration (mu=0.02)")
        ax.bar(x + w / 2, strong_vals, width=w, color="#d6604d", label="Strong migration (mu=0.20)")
        ax.set_xticks(x)
        ax.set_xticklabels([p.replace("_", "\n") for p in pols], fontsize=7.3)
        ax.set_ylabel("Time-averaged network objective J")
        ax.set_title(title)
        ax.legend(fontsize=7.3)
    fig.suptitle("Figure 3 (Synthetic Proof-of-Concept): Mass-Balanced Network Transport, Spillover & Recolonization", fontsize=10, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_network_spillover_and_recolonization.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 4: 2D Phase Diagrams (Ecology control & Budget-Curvature)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=180)
    piv1 = df_p1.pivot(index="aHC_over_aCC", columns="kC_over_kH", values="B_minus_C_over_A")
    im1 = axes[0].imshow(
        piv1.values,
        origin="lower",
        aspect="auto",
        extent=[piv1.columns.min(), piv1.columns.max(), piv1.index.min(), piv1.index.max()],
        cmap="RdBu_r",
        vmin=-0.35,
        vmax=0.35,
    )
    # Overlay analytic Phi = (k_C/k_H)*(a_HC/a_CC) = 1 curve
    rk_line = np.linspace(1.0 / 0.90, piv1.columns.max(), 200)
    axes[0].plot(rk_line, 1.0 / rk_line, color="black", lw=1.8, ls="--", label="Analytic threshold Phi = 1")
    axes[0].set_xlabel("Differential suppression ratio k_C / k_H")
    axes[0].set_ylabel("Competition strength a_HC / a_CC")
    axes[0].set_title("A. Relative Regret (J_B - J_C) / J_A (Linear Cost, B/N=0.3)")
    axes[0].legend(fontsize=7.8, loc="lower left")
    cbar1 = fig.colorbar(im1, ax=axes[0])
    cbar1.set_label(">0: Depth wins | <0: Breadth wins")

    piv2 = df_p2.pivot(index="cost_gamma", columns="budget_fraction", values="B_minus_C_over_A")
    im2 = axes[1].imshow(
        piv2.values,
        origin="lower",
        aspect="auto",
        extent=[piv2.columns.min(), piv2.columns.max(), piv2.index.min(), piv2.index.max()],
        cmap="RdBu_r",
        vmin=-0.40,
        vmax=0.40,
    )
    axes[1].contour(
        piv2.columns.values,
        piv2.index.values,
        piv2.values,
        levels=[0.0],
        colors="black",
        linewidths=1.6,
        linestyles="--",
    )
    axes[1].set_xlabel("Budget fraction B / N")
    axes[1].set_ylabel("Cost curvature exponent gamma (C = h^gamma)")
    axes[1].set_title("B. Depth vs Breadth Boundary under Cost Curvature")
    cbar2 = fig.colorbar(im2, ax=axes[1])
    cbar2.set_label(">0: Depth wins | <0: Breadth wins")

    fig.suptitle("Figure 4 (Synthetic Proof-of-Concept): Dimensionless Phase Diagrams & Policy Regret", fontsize=10.5, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_phase_diagrams_regret.png", bbox_inches="tight")
    plt.close(fig)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.perf_counter()
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    np.random.seed(int(cfg["meta"]["seed"]))

    df_m0, df_m1m2 = run_m0_m1_m2(cfg)
    df_alloc = run_allocation_comparisons(cfg)
    df_net = run_network_experiments(cfg)
    df_p1, df_p2 = run_phase_diagrams(cfg)
    df_pwr = run_crct_power_illustration(cfg)
    make_figures(df_m0, df_m1m2, df_alloc, df_net, df_p1, df_p2)

    elapsed = time.perf_counter() - t0
    artifacts = {}
    for p in sorted(OUT_DIR.glob("*")):
        if p.is_file() and p.name != "run_manifest.json":
            artifacts[p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "invocation": " ".join(sys.argv),
        "python_version": sys.version,
        "platform": platform.platform(),
        "packages": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "config_path": str(CFG_PATH.relative_to(ROOT)),
        "config_sha256": sha256_file(CFG_PATH),
        "seed": cfg["meta"]["seed"],
        "runtime_seconds": round(elapsed, 3),
        "solver_status_counts": STATUS_COUNTS,
        "artifacts": artifacts,
    }
    (OUT_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Phase 0 pipeline completed in {elapsed:.2f}s | Status counts: {STATUS_COUNTS} | Artifacts: {len(artifacts)}")


if __name__ == "__main__":
    main()
