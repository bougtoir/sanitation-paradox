"""Unit tests for Phase 1.5 Section 1: Policy envelope, budget-optional depth, exact costs, tol-aware crossings."""
from __future__ import annotations

import numpy as np
import pandas as pd

from sanitation.policy_envelope import (
    eval_policy_envelope_vec,
    exact_global_optimum_gamma1_finite_n,
    extract_zero_crossing_points_tol,
    write_deterministic_gzip_csv,
)


def _canonical_kwargs() -> dict[str, float]:
    return dict(
        r_H=0.60, r_C=0.80, m_H0=0.10, m_C0=0.10,
        k_H=0.55, k_C=1.60, a_HH=1.00, a_CC=1.00, a_HC=0.65, a_CH=0.25,
        H0=0.20, C0=0.60,
    )


def test_external_audit_b014_exact_numbers() -> None:
    """Verify exact external-audit numbers at canonical gamma=1, N=10, b=0.14."""
    out = eval_policy_envelope_vec(**_canonical_kwargs(), b_frac=0.14, gamma=1.0, n_sites=10)
    assert abs(float(out["J_A"]) - 0.5373134328) < 1e-9
    assert abs(float(out["J_B"]) - 1.3564179104) < 1e-9
    assert abs(float(out["J_C_full"]) - 0.7098507463) < 1e-9
    assert abs(float(out["J_C_leave"]) - 0.4835820896) < 1e-9
    assert abs(float(out["cost_C_leave"]) - 1.0) < 1e-12
    assert abs(float(out["unspent_C_leave"]) - 0.4) < 1e-12
    assert abs(float(out["cost_B"]) - 1.4) < 1e-12
    assert abs(float(out["cost_C_full"]) - 1.4) < 1e-12
    assert abs(float(out["cost_A"]) - 0.0) < 1e-12

    # Global finite-N <= B optimum at gamma=1 must be <= C_best <= C_leave <= A
    kw_glob = {k: v for k, v in _canonical_kwargs().items() if k not in ("H0", "C0")}
    j_glob, c_glob, _ = exact_global_optimum_gamma1_finite_n(**kw_glob, B_total=1.4, n_sites=10)
    assert c_glob <= 1.4 + 1e-12
    assert j_glob <= float(out["J_C_best"]) + 1e-11
    assert float(out["J_C_best"]) <= float(out["J_C_leave"]) + 1e-11
    assert float(out["J_C_leave"]) <= float(out["J_A"]) + 1e-11


def test_when_h1_worse_than_h0_leave_residual_spends_zero() -> None:
    """When H*(1) > H*(0), C_leave_residual must NEVER blindly fill sites."""
    kw = _canonical_kwargs()
    kw["k_H"] = 0.4  # Makes H*(1) > H*(0) (unused-budget regime)
    b_vals = np.linspace(0.0, 1.0, 51)
    out = eval_policy_envelope_vec(**kw, b_frac=b_vals, gamma=1.0, n_sites=10)
    assert np.all(out["cost_C_leave"] == 0.0)
    assert np.allclose(out["J_C_leave"], out["J_A"], atol=1e-12)
    assert np.all(out["J_C_best"] <= out["J_A"] + 1e-12)


def test_inequality_budget_monotonicity_in_b() -> None:
    """Under inequality budget (<= B), C_leave_residual, C_best_depth_family, and global gamma=1 opt are nonincreasing in b."""
    b_vals = np.linspace(0.0, 1.0, 101)
    out = eval_policy_envelope_vec(**_canonical_kwargs(), b_frac=b_vals, gamma=1.0, n_sites=10)
    assert np.all(np.diff(out["J_C_leave"]) <= 1e-11)
    assert np.all(np.diff(out["J_C_best"]) <= 1e-11)
    # Global optimum nonincreasing on coarse check
    kw_glob = {k: v for k, v in _canonical_kwargs().items() if k not in ("H0", "C0")}
    j_globs = [exact_global_optimum_gamma1_finite_n(**kw_glob, B_total=10 * b, n_sites=10)[0] for b in np.linspace(0, 1, 21)]
    assert np.all(np.diff(j_globs) <= 1e-11)


def test_tol_aware_crossing_excludes_tie_plateau() -> None:
    """Tol-aware zero crossing must exclude numerical tie plateaus |Z| <= tol."""
    x = np.linspace(0.0, 1.0, 11)
    y = np.linspace(0.0, 1.0, 11)
    Z = np.zeros((11, 11), dtype=float)
    Z[:, :5] = 1e-12
    Z[:, 5:] = -1e-12
    valid = np.ones((11, 11), dtype=bool)
    pts = extract_zero_crossing_points_tol(Z, valid, x, y, tol=1e-9)
    assert len(pts) == 0

    Z2 = np.where(np.meshgrid(x, y)[0] < 0.45, -1.0, 1.0)
    pts2 = extract_zero_crossing_points_tol(Z2, valid, x, y, tol=1e-9)
    assert len(pts2) == 11


def test_deterministic_gzip_csv(tmp_path) -> None:
    df = pd.DataFrame({"a": [1, 2, 3], "b": [0.1, 0.2, 0.3]})
    p1 = tmp_path / "f1.csv.gz"
    p2 = tmp_path / "f2.csv.gz"
    fsha1, dsha1 = write_deterministic_gzip_csv(df, str(p1))
    fsha2, dsha2 = write_deterministic_gzip_csv(df, str(p2))
    assert fsha1 == fsha2
    assert dsha1 == dsha2
