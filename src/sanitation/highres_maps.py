"""Vectorized high-resolution analytic M0 phase maps, boundary root-finding, and nested-grid convergence (Gate 1A).

Strictly preserves Phase 0.5 scalar semantics:
- No ODEs, no Python cell loops, no interpolation disguised as resolution.
- Exact handling of Delta <= 0 (masked invalid/bistable), k_C = 0, invariant axes,
  zero-baseline masking (no 1e-9 pseudo-denominator), exact b = j/N remainders,
  and explicit tie tolerance (tol = 1e-9).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

# Ecological branch codes
BR_INVALID_DELTA = 0
BR_COEX = 1
BR_H_ONLY = 2
BR_C_ONLY = 3
BR_EXTINCTION = 4
BR_H_ZERO_AXIS = 5
BR_C_ZERO_AXIS = 6
BR_BOTH_ZERO_AXIS = 7

# Categorical best-among-A/B/C codes
CAT_INVALID = 0
CAT_A = 1
CAT_B = 2
CAT_C = 3
CAT_TIE_AB = 4
CAT_TIE_AC = 5
CAT_TIE_BC = 6
CAT_TIE_ABC = 7

CAT_LABELS: dict[int, str] = {
    CAT_INVALID: "Invalid(Delta<=0)",
    CAT_A: "A_baseline",
    CAT_B: "B_breadth",
    CAT_C: "C_depth",
    CAT_TIE_AB: "Tie(A+B)",
    CAT_TIE_AC: "Tie(A+C)",
    CAT_TIE_BC: "Tie(B+C)",
    CAT_TIE_ABC: "Tie(A+B+C)",
}


def m0_equilibrium_vec(
    r_H: np.ndarray | float,
    r_C: np.ndarray | float,
    m_H0: np.ndarray | float,
    m_C0: np.ndarray | float,
    k_H: np.ndarray | float,
    k_C: np.ndarray | float,
    a_HH: np.ndarray | float,
    a_CC: np.ndarray | float,
    a_HC: np.ndarray | float,
    a_CH: np.ndarray | float,
    h: np.ndarray | float,
    H0: float = 0.25,
    C0: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact closed-system (lambda=0) reachable equilibrium matching m0_analytic_zero_immigration."""
    r_H, r_C, m_H0, m_C0, k_H, k_C, a_HH, a_CC, a_HC, a_CH, h = np.broadcast_arrays(
        np.asarray(r_H, dtype=np.float64),
        np.asarray(r_C, dtype=np.float64),
        np.asarray(m_H0, dtype=np.float64),
        np.asarray(m_C0, dtype=np.float64),
        np.asarray(k_H, dtype=np.float64),
        np.asarray(k_C, dtype=np.float64),
        np.asarray(a_HH, dtype=np.float64),
        np.asarray(a_CC, dtype=np.float64),
        np.asarray(a_HC, dtype=np.float64),
        np.asarray(a_CH, dtype=np.float64),
        np.asarray(h, dtype=np.float64),
    )
    if np.any(h < -1e-12) or np.any(h > 1.0 + 1e-12):
        raise ValueError("h outside [0, 1] in m0_equilibrium_vec.")
    h_c = np.clip(h, 0.0, 1.0)
    rho_H = r_H - m_H0 - k_H * h_c
    rho_C = r_C - m_C0 - k_C * h_c

    shape = rho_H.shape
    H_star = np.full(shape, np.nan, dtype=np.float64)
    C_star = np.full(shape, np.nan, dtype=np.float64)
    branch = np.full(shape, BR_INVALID_DELTA, dtype=np.int8)

    # Invariant axes handled identically to scalar reference
    if H0 == 0.0 and C0 == 0.0:
        H_star.fill(0.0)
        C_star.fill(0.0)
        branch.fill(BR_BOTH_ZERO_AXIS)
        return H_star, C_star, branch
    if H0 == 0.0:
        H_star.fill(0.0)
        C_star = np.maximum(0.0, rho_C / a_CC)
        branch = np.where(rho_C > 0.0, BR_H_ZERO_AXIS, BR_EXTINCTION).astype(np.int8)
        return H_star, C_star, branch
    if C0 == 0.0:
        C_star.fill(0.0)
        H_star = np.maximum(0.0, rho_H / a_HH)
        branch = np.where(rho_H > 0.0, BR_C_ZERO_AXIS, BR_EXTINCTION).astype(np.int8)
        return H_star, C_star, branch

    delta = a_HH * a_CC - a_HC * a_CH
    valid = delta > 1e-12

    # Safe division on valid cells only
    safe_delta = np.where(valid, delta, 1.0)
    H_coex = (a_CC * rho_H - a_HC * rho_C) / safe_delta
    C_coex = (a_HH * rho_C - a_CH * rho_H) / safe_delta

    is_coex = valid & (H_coex > 0.0) & (C_coex > 0.0)
    H_only_val = rho_H / a_HH
    C_only_val = rho_C / a_CC
    is_H_only = valid & (~is_coex) & (rho_H > 0.0) & ((rho_C - a_CH * H_only_val) <= 0.0)
    is_C_only = valid & (~is_coex) & (~is_H_only) & (rho_C > 0.0) & ((rho_H - a_HC * C_only_val) <= 0.0)
    is_ext = valid & (~is_coex) & (~is_H_only) & (~is_C_only)

    H_star = np.where(is_coex, H_coex, H_star)
    C_star = np.where(is_coex, C_coex, C_star)
    branch = np.where(is_coex, BR_COEX, branch)

    H_star = np.where(is_H_only, H_only_val, H_star)
    C_star = np.where(is_H_only, 0.0, C_star)
    branch = np.where(is_H_only, BR_H_ONLY, branch)

    H_star = np.where(is_C_only, 0.0, H_star)
    C_star = np.where(is_C_only, C_only_val, C_star)
    branch = np.where(is_C_only, BR_C_ONLY, branch)

    H_star = np.where(is_ext, 0.0, H_star)
    C_star = np.where(is_ext, 0.0, C_star)
    branch = np.where(is_ext, BR_EXTINCTION, branch)

    return H_star, C_star, branch.astype(np.int8)


def classify_abc_vec(
    J_A: np.ndarray,
    J_B: np.ndarray,
    J_C: np.ndarray,
    valid: np.ndarray,
    tol: float = 1e-9,
) -> np.ndarray:
    """Vectorized best-among-A/B/C classification with exact tie tolerance matching select_winner."""
    cat = np.full(J_A.shape, CAT_INVALID, dtype=np.int8)
    m = np.minimum(np.minimum(J_A, J_B), J_C)
    a_win = valid & (np.abs(J_A - m) <= tol)
    b_win = valid & (np.abs(J_B - m) <= tol)
    c_win = valid & (np.abs(J_C - m) <= tol)

    cat = np.where(a_win & (~b_win) & (~c_win), CAT_A, cat)
    cat = np.where((~a_win) & b_win & (~c_win), CAT_B, cat)
    cat = np.where((~a_win) & (~b_win) & c_win, CAT_C, cat)
    cat = np.where(a_win & b_win & (~c_win), CAT_TIE_AB, cat)
    cat = np.where(a_win & (~b_win) & c_win, CAT_TIE_AC, cat)
    cat = np.where((~a_win) & b_win & c_win, CAT_TIE_BC, cat)
    cat = np.where(a_win & b_win & c_win, CAT_TIE_ABC, cat)
    return cat


def eval_identical_sites_abc_vec(
    r_H: np.ndarray | float,
    r_C: np.ndarray | float,
    m_H0: np.ndarray | float,
    m_C0: np.ndarray | float,
    k_H: np.ndarray | float,
    k_C: np.ndarray | float,
    a_HH: np.ndarray | float,
    a_CC: np.ndarray | float,
    a_HC: np.ndarray | float,
    a_CH: np.ndarray | float,
    b_frac: np.ndarray | float,
    gamma: np.ndarray | float,
    n_sites: int = 10,
    tol: float = 1e-9,
    H0: float = 0.25,
    C0: float = 0.50,
) -> dict[str, np.ndarray]:
    """Vectorized equal-budget A/B/C evaluation for N identical unit-weight sites with cost h^gamma."""
    b_arr, g_arr = np.broadcast_arrays(np.asarray(b_frac, dtype=np.float64), np.asarray(gamma, dtype=np.float64))
    if np.any(b_arr < -1e-12) or np.any(b_arr > 1.0 + 1e-12):
        raise ValueError("Budget fraction b_frac outside [0, 1].")
    b_c = np.clip(b_arr, 0.0, 1.0)
    B_total = n_sites * b_c

    # Uniform Breadth intensity h_B = b^(1/gamma)
    h_B = np.where(b_c <= 0.0, 0.0, np.where(b_c >= 1.0, 1.0, np.power(b_c, 1.0 / g_arr)))

    # Depth allocation: k_full full sites at h=1, optional 1 residual site at h_res, rest at h=0
    k_full = np.floor(B_total + 1e-12).astype(np.int64)
    k_full = np.clip(k_full, 0, n_sites)
    rem = np.maximum(0.0, B_total - k_full)
    has_res = (rem > 1e-12) & (k_full < n_sites)
    h_res = np.where(has_res, np.power(np.clip(rem, 0.0, 1.0), 1.0 / g_arr), 0.0)
    n_zero = n_sites - k_full - has_res.astype(np.int64)

    H0_eq, _, br_A = m0_equilibrium_vec(r_H, r_C, m_H0, m_C0, k_H, k_C, a_HH, a_CC, a_HC, a_CH, 0.0, H0=H0, C0=C0)
    H1_eq, _, br_1 = m0_equilibrium_vec(r_H, r_C, m_H0, m_C0, k_H, k_C, a_HH, a_CC, a_HC, a_CH, 1.0, H0=H0, C0=C0)
    HB_eq, _, br_B = m0_equilibrium_vec(r_H, r_C, m_H0, m_C0, k_H, k_C, a_HH, a_CC, a_HC, a_CH, h_B, H0=H0, C0=C0)
    Hr_eq, _, _ = m0_equilibrium_vec(r_H, r_C, m_H0, m_C0, k_H, k_C, a_HH, a_CC, a_HC, a_CH, h_res, H0=H0, C0=C0)

    # Broadcast all to common shape
    H0_eq, H1_eq, HB_eq, Hr_eq, k_full_f, has_res_f, n_zero_f, B_tot_b, br_A, br_B = np.broadcast_arrays(
        H0_eq, H1_eq, HB_eq, Hr_eq, k_full.astype(np.float64), has_res.astype(np.float64),
        n_zero.astype(np.float64), B_total, br_A, br_B,
    )

    valid = (br_A != BR_INVALID_DELTA) & np.isfinite(H0_eq) & np.isfinite(HB_eq) & np.isfinite(H1_eq)
    J_A = n_sites * H0_eq
    J_B = n_sites * HB_eq
    J_C = k_full_f * H1_eq + has_res_f * Hr_eq + n_zero_f * H0_eq

    contrast_abs = J_B - J_C
    zero_baseline = valid & (J_A <= 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        contrast_rel = np.where(valid & (~zero_baseline), contrast_abs / J_A, np.nan)

    cat = classify_abc_vec(J_A, J_B, J_C, valid, tol=tol)
    return {
        "J_A": J_A,
        "J_B": J_B,
        "J_C": J_C,
        "cost_B": B_tot_b,
        "cost_C": B_tot_b,
        "contrast_abs": contrast_abs,
        "contrast_rel": contrast_rel,
        "valid": valid,
        "zero_baseline": zero_baseline,
        "category": cat,
        "branch_A": br_A,
        "branch_B": br_B,
    }


def spatial_area_fractions(cat: np.ndarray, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Compute exact 2D trapezoidal spatial-measure area fractions (endpoint cells get half width)."""
    nx, ny = len(x), len(y)
    wx = np.empty(nx, dtype=np.float64)
    wx[0] = 0.5 * (x[1] - x[0])
    wx[-1] = 0.5 * (x[-1] - x[-2])
    wx[1:-1] = 0.5 * (x[2:] - x[:-2])

    wy = np.empty(ny, dtype=np.float64)
    wy[0] = 0.5 * (y[1] - y[0])
    wy[-1] = 0.5 * (y[-1] - y[-2])
    wy[1:-1] = 0.5 * (y[2:] - y[:-2])

    W = np.outer(wy, wx)  # matches meshgrid indexing='xy' where axis 0 is y, axis 1 is x
    total_area = float(np.sum(W))
    out: dict[str, float] = {}
    for code, label in CAT_LABELS.items():
        out[label] = float(np.sum(W[cat == code]) / total_area)
    return out


def extract_zero_crossing_points(Z: np.ndarray, valid: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Extract sub-cell linearly localized sign-change points of Z=0 on valid grid edges for Hausdorff comparison."""
    pts: list[tuple[float, float]] = []
    # Horizontal edges
    vh = valid[:, :-1] & valid[:, 1:]
    z0, z1 = Z[:, :-1], Z[:, 1:]
    cross_h = vh & (((z0 < 0.0) & (z1 > 0.0)) | ((z0 > 0.0) & (z1 < 0.0)))
    iy, ix = np.where(cross_h)
    if len(ix) > 0:
        t = -z0[iy, ix] / (z1[iy, ix] - z0[iy, ix])
        xs = x[ix] + t * (x[ix + 1] - x[ix])
        ys = y[iy]
        pts.extend(zip(xs.tolist(), ys.tolist()))
    # Vertical edges
    vv = valid[:-1, :] & valid[1:, :]
    z0, z1 = Z[:-1, :], Z[1:, :]
    cross_v = vv & (((z0 < 0.0) & (z1 > 0.0)) | ((z0 > 0.0) & (z1 < 0.0)))
    iy, ix = np.where(cross_v)
    if len(ix) > 0:
        t = -z0[iy, ix] / (z1[iy, ix] - z0[iy, ix])
        xs = x[ix]
        ys = y[iy] + t * (y[iy + 1] - y[iy])
        pts.extend(zip(xs.tolist(), ys.tolist()))
    if not pts:
        return np.empty((0, 2), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)


def normalized_hausdorff(pts_a: np.ndarray, pts_b: np.ndarray, x_span: float, y_span: float) -> float:
    """Normalized directed/symmetric Hausdorff distance in [0, 1]^2 normalized axis coordinates."""
    if len(pts_a) == 0 or len(pts_b) == 0:
        return float("nan")
    A = np.column_stack([pts_a[:, 0] / x_span, pts_a[:, 1] / y_span])
    B = np.column_stack([pts_b[:, 0] / x_span, pts_b[:, 1] / y_span])
    # Chunked min distance to keep memory O(chunk * len(B))
    def directed(P: np.ndarray, Q: np.ndarray) -> float:
        dmax = 0.0
        step = 512
        for i in range(0, len(P), step):
            diff = P[i : i + step, None, :] - Q[None, :, :]
            dists = np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))
            dmax = max(dmax, float(np.max(dists)))
        return dmax
    return max(directed(A, B), directed(B, A))


def bisect_root_1d(fn: Any, lo: float, hi: float, tol: float = 1e-10, max_iter: int = 80) -> tuple[float, float, float]:
    """Bracketed bisection against analytic/vectorized kernel; returns (root, bracket_width, residual)."""
    flo = float(fn(lo))
    fhi = float(fn(hi))
    if not (math.isfinite(flo) and math.isfinite(fhi)) or flo * fhi > 0.0:
        raise ValueError(f"Root not bracketed: f({lo})={flo}, f({hi})={fhi}")
    a, b = lo, hi
    fa, fb = flo, fhi
    for _ in range(max_iter):
        mid = 0.5 * (a + b)
        fmid = float(fn(mid))
        if abs(fmid) <= tol or (b - a) <= tol:
            return mid, (b - a), fmid
        if fa * fmid <= 0.0:
            b, fb = mid, fmid
        else:
            a, fa = mid, fmid
    mid = 0.5 * (a + b)
    return mid, (b - a), float(fn(mid))
