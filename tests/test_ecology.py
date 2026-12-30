"""Unit and mathematical verification tests for M0, M1, and M2 ecological models (Phase 0.5)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from sanitation.ecology import (
    M0Params,
    M1ExposureParams,
    M2BioParams,
    evaluate_m1_exposure,
    m0_analytic_zero_immigration,
    m0_open_implicit_dH_dh,
    simulate_m0,
    simulate_m2_bioaugmentation,
)

CFG_PATH = Path(__file__).resolve().parents[1] / "config" / "phase0.yaml"
CFG = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))


def make_m0(name: str) -> M0Params:
    return M0Params(**CFG["m0_scenarios"][name])


def test_m0_analytic_vs_ode_parity_competitive_release_peak() -> None:
    p = make_m0("competitive_release_peak")
    assert p.delta > 0
    assert p.release_ratio_phi > 1.0

    hs = [0.0, 0.10, 0.20, 0.30, 0.50, 0.60, 0.70, 0.80, 1.0]
    H_vals = []
    for h in hs:
        ana = m0_analytic_zero_immigration(p, float(h))
        sim = simulate_m0(p, float(h), t_horizon=400.0)
        assert sim.status == "CONVERGED", f"Failed convergence at h={h}: rhs={sim.max_rhs_end}"
        assert sim.H_end >= 0.0 and sim.C_end >= 0.0
        assert abs(sim.H_end - ana.H_star) < 1e-4
        assert abs(sim.C_end - ana.C_star) < 1e-4
        H_vals.append(ana.H_star)

    assert H_vals[0] > 0.0
    idx_peak = int(np.argmax(H_vals))
    assert 0 < idx_peak < len(hs) - 1
    assert H_vals[idx_peak] > H_vals[0]
    assert H_vals[-1] < H_vals[0]


def test_external_regression_symmetric_removal_competitive_release() -> None:
    """External audit regression: k_H == k_C is NOT universally a null when a_HC > a_CC."""
    p = M0Params(
        r_H=2.0, r_C=0.8, m_H0=0.0, m_C0=0.0, k_H=0.5, k_C=0.5,
        a_HH=3.0, a_CC=1.0, a_HC=2.0, a_CH=0.2,
        lambda_H0=0.0, lambda_C0=0.0, H0=0.1, C0=0.1,
    )
    assert abs(p.delta - 2.6) < 1e-12
    assert abs(p.release_ratio_phi - 2.0) < 1e-12  # Phi > 1 despite k_H == k_C!

    a0 = m0_analytic_zero_immigration(p, 0.0)
    a1 = m0_analytic_zero_immigration(p, 0.1)
    assert abs(a0.H_star - (2.0 / 13.0)) < 1e-12
    assert abs(a1.H_star - (9.0 / 52.0)) < 1e-12
    assert a1.H_star > a0.H_star

    s0 = simulate_m0(p, 0.0, t_horizon=200.0)
    s1 = simulate_m0(p, 0.1, t_horizon=200.0)
    assert s0.status == "CONVERGED" and s1.status == "CONVERGED"
    assert abs(s0.H_end - a0.H_star) < 1e-6
    assert abs(s1.H_end - a1.H_star) < 1e-6


def test_external_regression_invariant_axis_H0_zero_and_both_zero() -> None:
    """External audit regression: m0_analytic_zero_immigration must honor H0 == 0 invariant axis."""
    p = M0Params(
        r_H=0.5, r_C=0.7, m_H0=0.0, m_C0=0.0, k_H=0.55, k_C=1.6,
        a_HH=1.0, a_CC=1.0, a_HC=0.65, a_CH=0.25,
        lambda_H0=0.0, lambda_C0=0.0, H0=0.0, C0=0.6,
    )
    ana = m0_analytic_zero_immigration(p, 0.3)
    sim = simulate_m0(p, 0.3, t_horizon=200.0)
    assert ana.regime == "H_zero_invariant_axis"
    assert ana.H_star == 0.0
    assert sim.H_end == 0.0
    assert abs(sim.C_end - ana.C_star) < 1e-5
    # Positive invasion fitness is separated from reachable zero equilibrium
    assert ana.invasion_fitness_H is not None and ana.invasion_fitness_H > 0.0

    # Both zero invariant axis
    p00 = M0Params(
        r_H=0.5, r_C=0.7, m_H0=0.0, m_C0=0.0, k_H=0.55, k_C=1.6,
        a_HH=1.0, a_CC=1.0, a_HC=0.65, a_CH=0.25, H0=0.0, C0=0.0,
    )
    a00 = m0_analytic_zero_immigration(p00, 0.3)
    s00 = simulate_m0(p00, 0.3, t_horizon=100.0)
    assert a00.regime == "both_zero_invariant_axis"
    assert a00.H_star == 0.0 and a00.C_star == 0.0
    assert s00.H_end == 0.0 and s00.C_end == 0.0


def test_degenerate_cases_kH_zero_kC_zero_delta_zero() -> None:
    # k_H = 0, k_C > 0
    p_kh0 = M0Params(r_H=0.6, r_C=0.8, m_H0=0.1, m_C0=0.1, k_H=0.0, k_C=0.5, a_HH=1.0, a_CC=1.0, a_HC=0.5, a_CH=0.2)
    assert p_kh0.release_ratio_phi == float("inf")
    a = m0_analytic_zero_immigration(p_kh0, 0.2)
    assert a.h_ext_H is None and a.dH_dh > 0.0

    # k_C = 0, k_H > 0
    p_kc0 = M0Params(r_H=0.6, r_C=0.8, m_H0=0.1, m_C0=0.1, k_H=0.5, k_C=0.0, a_HH=1.0, a_CC=1.0, a_HC=0.5, a_CH=0.2)
    assert p_kc0.release_ratio_phi == 0.0
    a_kc0 = m0_analytic_zero_immigration(p_kc0, 0.1)
    assert a_kc0.dH_dh <= 0.0

    # Delta == 0 raises ValueError for analytic formula (must use ODE)
    p_d0 = M0Params(r_H=0.6, r_C=0.8, m_H0=0.1, m_C0=0.1, k_H=0.5, k_C=0.5, a_HH=1.0, a_CC=1.0, a_HC=1.0, a_CH=1.0)
    assert abs(p_d0.delta) < 1e-12
    with pytest.raises(ValueError):
        m0_analytic_zero_immigration(p_d0, 0.1)


def test_m0_open_system_implicit_derivative_parity() -> None:
    p = make_m0("open_system_recontamination")
    h0 = 0.20
    eps = 1e-4
    s0 = simulate_m0(p, h0, t_horizon=300.0)
    sp = simulate_m0(p, h0 + eps, t_horizon=300.0)
    sm = simulate_m0(p, h0 - eps, t_horizon=300.0)
    assert s0.status == "CONVERGED"
    fd = (sp.H_end - sm.H_end) / (2 * eps)
    exact = m0_open_implicit_dH_dh(p, h0, s0.H_end, s0.C_end)
    assert abs(fd - exact) < 1e-3
    assert exact > 0.0
    s1 = simulate_m0(p, 1.0, t_horizon=300.0)
    assert s1.H_end > 0.0


def test_critical_nulls_monotone_decline() -> None:
    for null_name in (
        "null_no_competition",
        "null_symmetric_suppression",
        "null_competitor_absent",
        "null_immigration_dominant",
    ):
        p = make_m0(null_name)
        hs = np.linspace(0.0, 1.0, 11)
        H_vals = [simulate_m0(p, float(h), t_horizon=250.0).H_end for h in hs]
        diffs = np.diff(H_vals)
        assert np.all(diffs <= 1e-5), f"{null_name} should be monotone non-increasing; diffs={diffs}"


def test_compositional_artifact_counterexample() -> None:
    p = make_m0("compositional_artifact")
    assert p.release_ratio_phi < 1.0
    a0 = m0_analytic_zero_immigration(p, 0.0)
    a1 = m0_analytic_zero_immigration(p, 0.4)
    assert a1.H_star < a0.H_star
    assert a1.relative_share > a0.relative_share


def test_bistable_priority_effects_branch_dependence() -> None:
    p = make_m0("bistable_priority_effects")
    assert p.delta < 0
    s_Cdom = simulate_m0(p, 0.0, t_horizon=300.0, y0=(0.10, 0.75))
    s_Hdom = simulate_m0(p, 0.0, t_horizon=300.0, y0=(0.75, 0.10))
    assert s_Cdom.status == "CONVERGED" and s_Hdom.status == "CONVERGED"
    assert s_Cdom.H_end < 1e-4 and s_Cdom.C_end > 0.5
    assert s_Hdom.H_end > 0.5 and s_Hdom.C_end < 1e-4


def test_m1_exposure_and_quadrature_error_control() -> None:
    p = make_m0("competitive_release_peak")
    e_cfg = CFG["m1_exposure"]
    m1_high = M1ExposureParams(e_cfg["c_touch"], e_cfg["area_contact"], e_cfg["transfer_eff"], e_cfg["k_dose"], e_cfg["r_host_high"])
    m1_low = M1ExposureParams(e_cfg["c_touch"], e_cfg["area_contact"], e_cfg["transfer_eff"], e_cfg["k_dose"], e_cfg["r_host_low"])
    r_hi = evaluate_m1_exposure(p, m1_high, h=0.3, t_horizon=24.0, n_points=241)
    r_lo = evaluate_m1_exposure(p, m1_low, h=0.3, t_horizon=24.0, n_points=241)
    assert abs(r_hi.viable_intake_E - r_lo.viable_intake_E) < 1e-12
    assert r_lo.acquisition_prob > r_hi.acquisition_prob
    assert r_hi.quad_err_H_avg < 1e-5


def test_m2_bioaugmentation_all_three_regimes() -> None:
    p = make_m0("open_system_recontamination")
    base = simulate_m0(p, h=0.0, t_horizon=300.0)
    assert base.status == "CONVERGED"

    ben = simulate_m2_bioaugmentation(p, M2BioParams(**CFG["m2_bioaugmentation"]["beneficial_exclusion"]), h=0.0, t_horizon=300.0)
    nul = simulate_m2_bioaugmentation(p, M2BioParams(**CFG["m2_bioaugmentation"]["engraftment_failure_null"]), h=0.0, t_horizon=300.0)
    adv = simulate_m2_bioaugmentation(p, M2BioParams(**CFG["m2_bioaugmentation"]["adverse_commensal_displacement"]), h=0.0, t_horizon=300.0)

    assert ben["status"] == "CONVERGED" and ben["H_end"] < base.H_end - 0.05
    assert nul["status"] == "CONVERGED" and abs(nul["H_end"] - base.H_end) < 1e-3 and nul["B_end"] < 1e-4
    assert adv["status"] == "CONVERGED" and adv["H_end"] > base.H_end + 0.05


def test_solver_classifies_nonconverged_short_horizon() -> None:
    p = make_m0("competitive_release_peak")
    short = simulate_m0(p, h=0.3, t_horizon=0.5, eq_derivative_tol=1e-6)
    assert short.status == "NONCONVERGED"


def test_parameter_validation_rejects_invalid_and_nonfinite_inputs() -> None:
    with pytest.raises(ValueError):
        M0Params(r_H=0.5, r_C=0.5, m_H0=0.1, m_C0=0.1, k_H=0.5, k_C=0.5, a_HH=0.0, a_CC=1.0, a_HC=0.1, a_CH=0.1)
    with pytest.raises(ValueError):
        M0Params(r_H=float("nan"), r_C=0.5, m_H0=0.1, m_C0=0.1, k_H=0.5, k_C=0.5, a_HH=1.0, a_CC=1.0, a_HC=0.1, a_CH=0.1)
    with pytest.raises(ValueError):
        M0Params(r_H=0.5, r_C=float("inf"), m_H0=0.1, m_C0=0.1, k_H=0.5, k_C=0.5, a_HH=1.0, a_CC=1.0, a_HC=0.1, a_CH=0.1)
    with pytest.raises(ValueError):
        M0Params(r_H=-0.1, r_C=0.5, m_H0=0.1, m_C0=0.1, k_H=0.5, k_C=0.5, a_HH=1.0, a_CC=1.0, a_HC=0.1, a_CH=0.1)
    p = make_m0("competitive_release_peak")
    with pytest.raises(ValueError):
        simulate_m0(p, h=-0.1)
    with pytest.raises(ValueError):
        simulate_m0(p, h=float("nan"))
