"""Gate 1C tests: log10/ln conversion, tau->0 continuous limit, invariant axes, nonnegativity, and pulse cost accounting."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from sanitation.ecology import M0Params, simulate_m0
from sanitation.pulsed import (
    log10_reduction_to_survival,
    natural_dose_to_log10,
    pulse_schedule_cost,
    simulate_pulsed_m0,
)

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "phase0.yaml").read_text(encoding="utf-8"))
BASE = M0Params(**CFG["m0_scenarios"]["competitive_release_peak"])


def test_log10_natural_unit_conversion() -> None:
    # 1 log10 reduction = 0.1 survival = exp(-ln(10))
    assert abs(log10_reduction_to_survival(1.0) - 0.1) < 1e-12
    assert abs(natural_dose_to_log10(math.log(10.0)) - 1.0) < 1e-12
    assert abs(log10_reduction_to_survival(natural_dose_to_log10(2.302585092994046)) - 0.1) < 1e-12


def test_pulsed_converges_to_continuous_m0_as_tau_shrinks() -> None:
    """As pulse period tau -> 0 under matched cumulative log-removal, impulsive ODE converges to continuous M0."""
    u = 0.30
    T = 48.0
    cont = simulate_m0(BASE, h=u, t_horizon=T, n_points=481)
    errs = []
    for tau in [12.0, 4.0, 1.0]:
        res = simulate_pulsed_m0(BASE, u=u, tau=tau, t_horizon=T, n_substeps_per_interval=15)
        assert res.status != "FAILED"
        errs.append(abs(res.H_time_avg - cont.H_time_avg))
    # Monotone error shrinkage toward continuous limit
    assert errs[2] < errs[1] < errs[0]
    assert errs[2] < 5e-3


def test_pulsed_invariant_axis_and_nonnegativity() -> None:
    p_h0 = M0Params(
        r_H=BASE.r_H, r_C=BASE.r_C, m_H0=BASE.m_H0, m_C0=BASE.m_C0,
        k_H=BASE.k_H, k_C=BASE.k_C, a_HH=BASE.a_HH, a_CC=BASE.a_CC,
        a_HC=BASE.a_HC, a_CH=BASE.a_CH, lambda_H0=0.0, lambda_C0=0.0,
        H0=0.0, C0=0.5,
    )
    res = simulate_pulsed_m0(p_h0, u=0.4, tau=12.0, t_horizon=72.0)
    assert res.H_time_avg == 0.0 and res.H_pre_pulse_last == 0.0 and res.H_post_pulse_last == 0.0


def test_pulse_cost_accounting_setup_penalty() -> None:
    # With c_setup > 0, higher frequency (tau=6h) is strictly more expensive than lower frequency (tau=24h) at same u
    c_freq = pulse_schedule_cost(u=0.5, tau=6.0, t_horizon=120.0, c_setup=0.05, c_var=1.0 / 120.0, gamma=1.0)
    c_rare = pulse_schedule_cost(u=0.5, tau=24.0, t_horizon=120.0, c_setup=0.05, c_var=1.0 / 120.0, gamma=1.0)
    assert c_freq > c_rare
    assert pulse_schedule_cost(u=0.0, tau=6.0, t_horizon=120.0, c_setup=0.05) == 0.0
