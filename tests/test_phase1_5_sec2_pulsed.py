"""Unit tests for Phase 1.5 Section 2: Integrated-state pulsed ODE, zero u=0 false positives, periodic convergence."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from sanitation.ecology import M0Params, simulate_m0
from sanitation.pulsed import classify_pulse_delta, simulate_pulsed_m0_integrated

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "phase0.yaml").read_text(encoding="utf-8"))
BASE = M0Params(**CFG["m0_scenarios"]["competitive_release_peak"])
NULL_NC = M0Params(**CFG["m0_scenarios"]["null_no_competition"])


def test_zero_false_positives_across_all_51_u0_cells() -> None:
    """All 51 u=0 schedules have identical continuous dynamics and must classify TIE_ZERO (zero false positives)."""
    ref = simulate_pulsed_m0_integrated(BASE, u=0.0, tau=144.0, t_horizon=144.0, rtol=1e-11, atol=1e-13)
    taus = np.linspace(4.0, 48.0, 51)
    max_abs_delta = 0.0
    for tau in taus:
        res = simulate_pulsed_m0_integrated(BASE, u=0.0, tau=float(tau), t_horizon=144.0)
        assert res.finite_horizon_valid
        delta = res.H_time_avg - ref.H_time_avg
        max_abs_delta = max(max_abs_delta, abs(delta))
        cls = classify_pulse_delta(delta, err_bound=1e-8, base_tol=1e-6)
        assert cls == "TIE_ZERO", f"False positive at u=0, tau={tau}: delta={delta}, cls={cls}"
    assert max_abs_delta < 1e-7


def test_no_competition_null_zero_false_positives() -> None:
    """With a_HC = a_CH = 0, pulsed cleaning must NEVER increase time-averaged H."""
    ref = simulate_pulsed_m0_integrated(NULL_NC, u=0.0, tau=144.0, t_horizon=144.0, rtol=1e-11, atol=1e-13)
    for u in [0.0, 0.1, 0.3, 0.6, 1.0]:
        for tau in [4.0, 12.0, 24.0, 48.0]:
            res = simulate_pulsed_m0_integrated(NULL_NC, u=u, tau=tau, t_horizon=144.0)
            delta = res.H_time_avg - ref.H_time_avg
            cls = classify_pulse_delta(delta, err_bound=1e-8, base_tol=1e-6)
            assert cls != "CLEAR_POSITIVE"


def test_insufficient_cycles_never_marked_periodic_converged() -> None:
    """Fewer than 2 completed cycles (< 3 pulses) cannot be marked PERIODIC_CONVERGED."""
    res = simulate_pulsed_m0_integrated(BASE, u=0.3, tau=60.0, t_horizon=144.0)
    assert res.n_scheduled_pulses == 2
    assert res.periodic_status == "INSUFFICIENT_CYCLES_FINITE_HORIZON"
    assert res.finite_horizon_valid


def test_tighter_tolerance_parity() -> None:
    for u, tau in [(0.3, 4.0), (0.3, 24.0), (0.8, 12.0), (0.02, 48.0)]:
        r_std = simulate_pulsed_m0_integrated(BASE, u=u, tau=tau, t_horizon=144.0, rtol=1e-9, atol=1e-11)
        r_tight = simulate_pulsed_m0_integrated(BASE, u=u, tau=tau, t_horizon=144.0, rtol=1e-11, atol=1e-13)
        assert abs(r_std.H_time_avg - r_tight.H_time_avg) < 1e-7


def test_open_system_matched_continuous_limit_eta_zero() -> None:
    """Open-system pulsed ODE with fixed baseline immigration converges to continuous M0 with eta_H=eta_C=0."""
    p_open = M0Params(
        r_H=BASE.r_H, r_C=BASE.r_C, m_H0=BASE.m_H0, m_C0=BASE.m_C0,
        k_H=BASE.k_H, k_C=BASE.k_C, a_HH=BASE.a_HH, a_CC=BASE.a_CC,
        a_HC=BASE.a_HC, a_CH=BASE.a_CH,
        lambda_H0=0.015, lambda_C0=0.025, eta_H=0.0, eta_C=0.0,
        H0=BASE.H0, C0=BASE.C0,
    )
    cont = simulate_m0(p_open, h=0.30, t_horizon=48.0, n_points=481)
    e12 = abs(simulate_pulsed_m0_integrated(p_open, u=0.30, tau=12.0, t_horizon=48.0).H_time_avg - cont.H_time_avg)
    e2 = abs(simulate_pulsed_m0_integrated(p_open, u=0.30, tau=2.0, t_horizon=48.0).H_time_avg - cont.H_time_avg)
    assert e2 < e12 and e2 < 5e-3
