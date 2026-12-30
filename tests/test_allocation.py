"""Tests for finite-budget spatial allocation, exact benchmarks, counterexamples, and network transport (Phase 0.5)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from sanitation.allocation import (
    SiteSpec,
    exact_enumerate_small_n,
    optimize_independent_dp,
    policy_baseline,
    policy_breadth,
    policy_depth_ex_ante,
    policy_depth_random,
    select_winner,
)
from sanitation.ecology import M0Params, m0_analytic_zero_immigration
from sanitation.network import (
    exact_network_enumeration,
    make_hub_and_spoke,
    make_ring_network,
    make_source_sink_chain,
    simulate_network,
)

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "phase0.yaml").read_text(encoding="utf-8"))


def test_dp_matches_exact_small_n_enumeration_and_labels_surrogate_on_nonlinear_cost() -> None:
    p = M0Params(**CFG["m0_scenarios"]["competitive_release_peak"])
    fn = lambda h: m0_analytic_zero_immigration(p, h).H_star
    # Exact integer grid costs -> exact_global_grid
    sites_lin = [SiteSpec(i, weight=1.0 + 0.2 * i, cost_gamma=1.0) for i in range(5)]
    fns = [fn] * 5
    dp_lin = optimize_independent_dp(sites_lin, fns, budget=1.5, grid_step=0.25, require_full_spend=False)
    en_lin = exact_enumerate_small_n(sites_lin, fns, budget=1.5, grid_step=0.25)
    assert dp_lin.cert_type == "exact_global_grid"
    assert abs(dp_lin.objective_J - en_lin.objective_J) < 1e-9

    # Nonlinear power cost gamma=1.5 -> ceiling-rounded costs MUST be labeled conservative_grid_surrogate
    sites_nl = [SiteSpec(i, weight=1.0, cost_gamma=1.5) for i in range(5)]
    dp_nl = optimize_independent_dp(sites_nl, fns, budget=1.5, grid_step=0.25, require_full_spend=False)
    en_nl = exact_enumerate_small_n(sites_nl, fns, budget=1.5, grid_step=0.25)
    assert dp_nl.cert_type == "conservative_grid_surrogate"
    assert dp_nl.feasible and en_nl.feasible
    assert dp_nl.objective_J >= en_nl.objective_J - 1e-9  # Conservative surrogate cannot beat unrounded exact


def test_external_regression_finite_n_convex_envelope_not_attainable() -> None:
    """External audit regression: lower convex envelope is a relaxation, not always attainable for finite N=2."""
    knots_x = np.array([0.0, 0.1, 0.4, 0.5, 0.6, 0.9, 1.0])
    knots_y = np.array([3.0, 3.0, 0.0, 1.0, 3.0, 0.0, 3.0])

    def R(h: float) -> float:
        return float(np.interp(h, knots_x, knots_y))

    # Relaxed lower convex envelope at h=0.5 is 0 via 0.8*R(0.4) + 0.2*R(0.9) = 0 (since 0.8*0.4 + 0.2*0.9 = 0.5)
    assert abs(0.8 * 0.4 + 0.2 * 0.9 - 0.5) < 1e-12
    assert abs(0.8 * R(0.4) + 0.2 * R(0.9) - 0.0) < 1e-12

    # Yet for finite N=2, B=1 (h1 + h2 = 1), check fine sweep of all feasible pairs (h, 1-h)
    hs = np.linspace(0.0, 1.0, 1001)
    sums = np.array([R(float(h)) + R(float(1.0 - h)) for h in hs])
    min_sum = float(np.min(sums))
    assert abs(min_sum - 2.0) < 1e-9  # Strictly above relaxed bound 0!
    assert abs((R(0.5) + R(0.5)) - min_sum) < 1e-9  # Achieved at Breadth (0.5, 0.5)!


def test_nonlinear_cost_convex_gamma_can_concavify_increasing_branch() -> None:
    """External audit regression: for C(h)=h^gamma, sign of d2 R_tilde / dx2 is governed by h R'' - (gamma-1) R'."""
    # Linear strictly increasing branch R(h) = 1 + 2h -> R' = 2 > 0, R'' = 0
    # Under convex cost gamma = 1.5, x = h^1.5 => h = x^(2/3), R_tilde(x) = 1 + 2 x^(2/3) is STRICTLY CONCAVE!
    gamma = 1.5
    R_tilde = lambda x: 1.0 + 2.0 * (x ** (1.0 / gamma))
    xs = np.array([0.2, 0.5, 0.8])
    # Concavity check: R_tilde(0.5) > 0.5*(R_tilde(0.2) + R_tilde(0.8))
    assert R_tilde(0.5) > 0.5 * (R_tilde(0.2) + R_tilde(0.8))


def test_nonmonotone_peak_depth_beats_breadth_and_equal_cost_parity() -> None:
    p = M0Params(**CFG["m0_scenarios"]["competitive_release_peak"])
    fn = lambda h: m0_analytic_zero_immigration(p, h).H_star
    n = 10
    sites = [SiteSpec(i, weight=1.0) for i in range(n)]
    fns = [fn] * n
    budget = 3.0

    A = policy_baseline(sites, fns, budget)
    B = policy_breadth(sites, fns, budget)
    C = policy_depth_ex_ante(sites, fns, budget)
    C_rand = policy_depth_random(sites, fns, budget, n_replicates=20, seed=42)

    assert abs(B.total_cost - budget) < 1e-9
    assert abs(C.total_cost - budget) < 1e-9
    assert C_rand["max_cost_err"] < 1e-9
    assert B.objective_J > A.objective_J
    assert C.objective_J < A.objective_J < B.objective_J
    assert abs(C_rand["mean_J"] - C.objective_J) < 1e-9


def test_counterexample_convex_response_breadth_beats_depth() -> None:
    p = M0Params(**CFG["m0_scenarios"]["null_no_competition"])
    fn = lambda h: m0_analytic_zero_immigration(p, h).H_star
    n = 10
    sites = [SiteSpec(i, weight=1.0, cost_gamma=1.5) for i in range(n)]
    fns = [fn] * n
    budget = 3.0

    B = policy_breadth(sites, fns, budget)
    C = policy_depth_ex_ante(sites, fns, budget)
    assert abs(B.total_cost - budget) < 1e-6
    assert abs(C.total_cost - budget) < 1e-6
    assert B.objective_J < C.objective_J


def test_unused_budget_weak_vs_strict_and_tie_handling() -> None:
    p = M0Params(**CFG["m0_scenarios"]["unused_budget_worse_than_baseline"])
    fn = lambda h: m0_analytic_zero_immigration(p, h).H_star
    sites = [SiteSpec(i, weight=1.0) for i in range(5)]
    fns = [fn] * 5

    # At b=0.10 (B=0.5), h=0.10 is still in C-only exclusion (H*=0), so Baseline and Breadth TIE at 0!
    A_tie = policy_baseline(sites, fns, budget=0.5)
    B_tie = policy_breadth(sites, fns, budget=0.5)
    assert abs(A_tie.objective_J - 0.0) < 1e-12 and abs(B_tie.objective_J - 0.0) < 1e-12
    assert select_winner([("A_baseline", A_tie.objective_J), ("B_breadth", B_tie.objective_J)]) == "Tie(A_baseline+B_breadth)"

    # At B=2.0, unused budget strictly beats forced full spend
    opt_ineq = optimize_independent_dp(sites, fns, budget=2.0, grid_step=0.1, require_full_spend=False)
    opt_eq = optimize_independent_dp(sites, fns, budget=2.0, grid_step=0.1, require_full_spend=True)
    assert opt_ineq.total_cost < 1e-9
    assert opt_eq.feasible and abs(opt_eq.total_cost - 2.0) < 1e-6
    assert opt_ineq.objective_J < opt_eq.objective_J


def test_network_strict_validation_mass_balance_and_enumeration_cert() -> None:
    p = M0Params(**CFG["m0_scenarios"]["open_system_recontamination"])
    net = make_hub_and_spoke(5, p, mu_H=0.05, mu_C=0.05)

    # Strict h validation (no silent clipping)
    with pytest.raises(ValueError):
        simulate_network(net, np.array([-0.1, 0.0, 0.0, 0.0, 0.0]))
    with pytest.raises(ValueError):
        simulate_network(net, np.array([1.2, 0.0, 0.0, 0.0, 0.0]))

    # Mass balance on equal-area sites
    W = net.adjacency
    out_deg = np.sum(W, axis=1)
    x = np.array([1.2, 0.3, 0.7, 0.1, 0.5])
    assert abs(float(np.sum(W.T @ x - out_deg * x))) < 1e-12

    # Enumeration certification fields and tolerance sensitivity
    ring = make_ring_network(4, p, mu_H=0.10, mu_C=0.10)
    en1 = exact_network_enumeration(ring, budget=1.0, levels=(0.0, 0.5, 1.0), t_horizon=60.0, rtol=1e-8, atol=1e-10)
    en2 = exact_network_enumeration(ring, budget=1.0, levels=(0.0, 0.5, 1.0), t_horizon=60.0, rtol=1e-10, atol=1e-12)
    assert en1["search_complete"] and en1["status_counts"]["FAILED"] == 0
    assert en1["cert_type"] == "exact_discrete_finite_horizon"
    assert abs(en1["J_time_avg"] - en2["J_time_avg"]) < 1e-6
    assert en1["best_quad_err"] < 1e-3

    # Source-sink smoke check
    ss = make_source_sink_chain(4, p, mu_H=0.05, mu_C=0.05)
    assert simulate_network(ss, np.array([1.0, 0.0, 0.0, 0.0]), t_horizon=80.0)["status"] == "CONVERGED"
