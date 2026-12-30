"""Gate 1A tests: vectorized-vs-scalar parity across all 625 Phase 0.5 nodes, edge cases, nested grids, and root-finding."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from sanitation.allocation import SiteSpec, policy_baseline, policy_breadth, policy_depth_ex_ante, select_winner
from sanitation.ecology import M0Params, m0_analytic_zero_immigration
from sanitation.highres_maps import (
    CAT_INVALID,
    CAT_LABELS,
    bisect_root_1d,
    eval_identical_sites_abc_vec,
    m0_equilibrium_vec,
    spatial_area_fractions,
)

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "phase0.yaml").read_text(encoding="utf-8"))
BASE = M0Params(**CFG["m0_scenarios"]["competitive_release_peak"])


def test_vectorized_matches_scalar_on_all_625_phase0_5_p1_nodes() -> None:
    ratios_k = np.linspace(0.5, 4.0, 25)
    ratios_a = np.linspace(0.0, 0.90, 25)
    RK, RA = np.meshgrid(ratios_k, ratios_a, indexing="xy")

    vec = eval_identical_sites_abc_vec(
        r_H=BASE.r_H, r_C=BASE.r_C, m_H0=BASE.m_H0, m_C0=BASE.m_C0,
        k_H=BASE.k_H, k_C=BASE.k_H * RK,
        a_HH=1.0, a_CC=1.0, a_HC=RA, a_CH=0.25,
        b_frac=0.30, gamma=1.0, n_sites=10, tol=1e-9,
    )
    sites = [SiteSpec(i, weight=1.0, cost_gamma=1.0) for i in range(10)]
    for iy, ra in enumerate(ratios_a):
        for ix, rk in enumerate(ratios_k):
            p = M0Params(
                r_H=BASE.r_H, r_C=BASE.r_C, m_H0=BASE.m_H0, m_C0=BASE.m_C0,
                k_H=BASE.k_H, k_C=BASE.k_H * float(rk),
                a_HH=1.0, a_CC=1.0, a_HC=float(ra), a_CH=0.25,
            )
            fn = lambda h, pp=p: m0_analytic_zero_immigration(pp, h).H_star
            fns = [fn] * 10
            A = policy_baseline(sites, fns, 3.0)
            Bm = policy_breadth(sites, fns, 3.0)
            Ct = policy_depth_ex_ante(sites, fns, 3.0)
            assert abs(vec["J_A"][iy, ix] - A.objective_J) < 1e-12
            assert abs(vec["J_B"][iy, ix] - Bm.objective_J) < 1e-12
            assert abs(vec["J_C"][iy, ix] - Ct.objective_J) < 1e-12
            # Zero-baseline parity
            if A.objective_J <= 1e-12:
                assert vec["zero_baseline"][iy, ix]
                assert np.isnan(vec["contrast_rel"][iy, ix])


def test_vectorized_matches_scalar_on_all_625_phase0_5_p2_nodes_and_exact_j_over_n() -> None:
    b_vals = np.linspace(0.10, 0.90, 25)
    gammas = np.linspace(0.60, 2.00, 25)
    BV, GV = np.meshgrid(b_vals, gammas, indexing="xy")

    vec = eval_identical_sites_abc_vec(
        r_H=BASE.r_H, r_C=BASE.r_C, m_H0=BASE.m_H0, m_C0=BASE.m_C0,
        k_H=BASE.k_H, k_C=BASE.k_C,
        a_HH=BASE.a_HH, a_CC=BASE.a_CC, a_HC=BASE.a_HC, a_CH=BASE.a_CH,
        b_frac=BV, gamma=GV, n_sites=10, tol=1e-9,
    )
    fn_peak = lambda h: m0_analytic_zero_immigration(BASE, h).H_star
    fns = [fn_peak] * 10
    for iy, gam in enumerate(gammas):
        sites = [SiteSpec(i, weight=1.0, cost_gamma=float(gam)) for i in range(10)]
        for ix, bv in enumerate(b_vals):
            B_val = float(bv * 10)
            A = policy_baseline(sites, fns, B_val)
            Bm = policy_breadth(sites, fns, B_val)
            Ct = policy_depth_ex_ante(sites, fns, B_val)
            assert abs(vec["J_A"][iy, ix] - A.objective_J) < 1e-12
            assert abs(vec["J_B"][iy, ix] - Bm.objective_J) < 1e-10
            assert abs(vec["J_C"][iy, ix] - Ct.objective_J) < 1e-10

    # Explicit edge budgets b in {0.0, 0.1, 0.2, ..., 1.0}
    b_edges = np.linspace(0.0, 1.0, 11)
    vec_e = eval_identical_sites_abc_vec(
        r_H=BASE.r_H, r_C=BASE.r_C, m_H0=BASE.m_H0, m_C0=BASE.m_C0,
        k_H=BASE.k_H, k_C=BASE.k_C,
        a_HH=BASE.a_HH, a_CC=BASE.a_CC, a_HC=BASE.a_HC, a_CH=BASE.a_CH,
        b_frac=b_edges, gamma=1.35, n_sites=10, tol=1e-9,
    )
    sites_e = [SiteSpec(i, weight=1.0, cost_gamma=1.35) for i in range(10)]
    for i, bv in enumerate(b_edges):
        Ct = policy_depth_ex_ante(sites_e, fns, float(bv * 10))
        Bm = policy_breadth(sites_e, fns, float(bv * 10))
        assert abs(vec_e["J_B"][i] - Bm.objective_J) < 1e-10
        assert abs(vec_e["J_C"][i] - Ct.objective_J) < 1e-10


def test_vectorized_masks_delta_le_zero_and_handles_kC_zero_and_invariant_axes() -> None:
    # Delta <= 0 when a_HC * a_CH >= a_HH * a_CC (e.g., a_HC=2.0, a_CH=0.6 -> Delta = 1 - 1.2 = -0.2 < 0)
    res = eval_identical_sites_abc_vec(
        r_H=BASE.r_H, r_C=BASE.r_C, m_H0=BASE.m_H0, m_C0=BASE.m_C0,
        k_H=BASE.k_H, k_C=np.array([0.0, 1.0]),
        a_HH=1.0, a_CC=1.0, a_HC=np.array([0.5, 2.0]), a_CH=0.6,
        b_frac=0.30, gamma=1.0, n_sites=10,
    )
    assert res["valid"][0] and np.isfinite(res["J_B"][0])  # k_C = 0, Delta = 0.7 > 0
    assert (not res["valid"][1]) and res["category"][1] == CAT_INVALID and np.isnan(res["J_B"][1])

    # Invariant axis H0 = 0
    H_s, C_s, _ = m0_equilibrium_vec(
        BASE.r_H, BASE.r_C, BASE.m_H0, BASE.m_C0, BASE.k_H, BASE.k_C,
        BASE.a_HH, BASE.a_CC, BASE.a_HC, BASE.a_CH, np.array([0.0, 0.3]), H0=0.0, C0=0.5,
    )
    assert np.all(H_s == 0.0) and np.all(C_s > 0.0)


def test_nested_grids_share_exact_nodes_and_bisect_root_precision() -> None:
    g101 = np.linspace(0.1, 0.9, 101)
    g201 = np.linspace(0.1, 0.9, 201)
    g401 = np.linspace(0.1, 0.9, 401)
    g801 = np.linspace(0.1, 0.9, 801)
    assert np.allclose(g801[::2], g401, atol=0.0)
    assert np.allclose(g401[::2], g201, atol=0.0)
    assert np.allclose(g201[::2], g101, atol=0.0)

    # Bisect reversal root for P2 at gamma=1.0 between b=0.80 and b=0.95
    def diff_fn(b: float) -> float:
        r = eval_identical_sites_abc_vec(
            BASE.r_H, BASE.r_C, BASE.m_H0, BASE.m_C0, BASE.k_H, BASE.k_C,
            BASE.a_HH, BASE.a_CC, BASE.a_HC, BASE.a_CH, b, 1.0, n_sites=10,
        )
        return float(r["contrast_abs"])

    root, width, resid = bisect_root_1d(diff_fn, 0.80, 0.95, tol=1e-11)
    assert width <= 1e-10 and abs(resid) <= 1e-10
    assert 0.88 < root < 0.91
