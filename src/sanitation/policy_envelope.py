"""Phase 1.5 Section 1: Finite-budget policy envelope, budget-optional depth variants,
exact allocation-recomputed costs, and tol-aware boundary geometry.

Explicitly distinguishes:
- Forced equal-budget spend (cost == B_total): B_breadth, C_full_spend
- Inequality budget (cost <= B_total): A_baseline (cost=0), C_leave_residual (full sites only,
  optimal k* in {0, ..., floor(Nb)}), C_best_depth_family (exact min over k full sites + at most
  1 optimal residual site h_res in [0, h_max(k)]).
- Never claims global continuous optimality across arbitrary mixed allocations from a restricted family.
"""
from __future__ import annotations

import gzip
import hashlib
import io
from typing import Any

import numpy as np

from sanitation.highres_maps import (
    BR_INVALID_DELTA,
    m0_equilibrium_vec,
)

# Policy envelope category codes (best among {A, B, C_full_spend, C_leave_residual, C_best_depth})
ENV_INVALID = 0
ENV_A_ONLY = 1
ENV_B_ONLY = 2
ENV_C_FULL_ONLY = 3
ENV_C_OPT_DEPTH = 4  # C_leave_residual / C_best_depth strictly beats A, B, and C_full_spend
ENV_TIE_DEPTH_FAMILY = 5  # C_full_spend ties C_leave_residual/C_best_depth (strictly beats A, B)
ENV_TIE_A_DEPTH = 6  # A ties C_leave_residual/C_best_depth (e.g., b < 1/N or H*(1) >= H*(0))
ENV_TIE_B_DEPTH = 7  # B ties depth family
ENV_TIE_OTHER = 8

ENV_LABELS: dict[int, str] = {
    ENV_INVALID: "Invalid(Delta<=0)",
    ENV_A_ONLY: "A_baseline_only",
    ENV_B_ONLY: "B_breadth_only",
    ENV_C_FULL_ONLY: "C_full_spend_only",
    ENV_C_OPT_DEPTH: "C_opt_depth_beats_C_full",
    ENV_TIE_DEPTH_FAMILY: "Depth_family_tie(C_full=C_opt)",
    ENV_TIE_A_DEPTH: "Tie(A=C_opt_depth)",
    ENV_TIE_B_DEPTH: "Tie(B=Depth)",
    ENV_TIE_OTHER: "Tie(Other)",
}


def m0_piecewise_breakpoints(
    r_H: float,
    r_C: float,
    m_H0: float,
    m_C0: float,
    k_H: float,
    k_C: float,
    a_HH: float,
    a_CC: float,
    a_HC: float,
    a_CH: float,
) -> list[float]:
    """Exact interior breakpoints of closed-system M0 equilibrium H*(h) on (0, 1).

    Because H*(h) is continuous and piecewise linear in h on [0, 1] when lambda=0 and Delta>0,
    any local/global extremum of H*(h) on [0, h_max] occurs at 0, h_max, or one of these breakpoints.
    """
    pts = []
    # rho_H(h) = 0
    if k_H > 1e-15:
        h_val = (r_H - m_H0) / k_H
        if 0.0 < h_val < 1.0:
            pts.append(float(h_val))
    # rho_C(h) = 0
    if k_C > 1e-15:
        h_val = (r_C - m_C0) / k_C
        if 0.0 < h_val < 1.0:
            pts.append(float(h_val))
    # H_coex(h) = 0  <=>  a_CC*(r_H - m_H0 - k_H*h) - a_HC*(r_C - m_C0 - k_C*h) = 0
    denom_H = a_CC * k_H - a_HC * k_C
    if abs(denom_H) > 1e-15:
        h_val = (a_CC * (r_H - m_H0) - a_HC * (r_C - m_C0)) / denom_H
        if 0.0 < h_val < 1.0:
            pts.append(float(h_val))
    # C_coex(h) = 0  <=>  a_HH*(r_C - m_C0 - k_C*h) - a_CH*(r_H - m_H0 - k_H*h) = 0
    denom_C = a_HH * k_C - a_CH * k_H
    if abs(denom_C) > 1e-15:
        h_val = (a_HH * (r_C - m_C0) - a_CH * (r_H - m_H0)) / denom_C
        if 0.0 < h_val < 1.0:
            pts.append(float(h_val))
    return sorted(set(round(v, 14) for v in pts))


def eval_policy_envelope_vec(
    r_H: float,
    r_C: float,
    m_H0: float,
    m_C0: float,
    k_H: float,
    k_C: float,
    a_HH: float,
    a_CC: float,
    a_HC: float,
    a_CH: float,
    b_frac: np.ndarray | float,
    gamma: np.ndarray | float,
    n_sites: int = 10,
    tol: float = 1e-9,
    H0: float = 0.25,
    C0: float = 0.50,
) -> dict[str, np.ndarray]:
    """Vectorized evaluation of predefined policies AND budget-optional depth envelope on N identical sites.

    Costs are ALWAYS recomputed from actual site allocations h_i^gamma (never copied from B_total).
    Policies evaluated:
    - A_baseline: all sites h=0 (cost = 0)
    - B_breadth: all sites h_B = b^(1/gamma) (forced full spend)
    - C_full_spend: floor(Nb) sites at h=1, 1 residual site at h_res = (Nb - floor(Nb))^(1/gamma) (forced full spend)
    - C_leave_residual: k* sites at h=1, rest at h=0, where k* in {0, ..., floor(Nb)} minimizes J (<= B)
    - C_best_depth_family: exact min over k in {0, ..., floor(Nb)} full sites + at most 1 residual site
      h_res in [0, h_max(k)] (<= B), exploiting exact piecewise-linearity of closed-system M0 H*(h).
    """
    b_arr, g_arr = np.broadcast_arrays(
        np.asarray(b_frac, dtype=np.float64),
        np.asarray(gamma, dtype=np.float64),
    )
    if np.any(b_arr < -1e-12) or np.any(b_arr > 1.0 + 1e-12):
        raise ValueError("Budget fraction b_frac outside [0, 1].")
    b_c = np.clip(b_arr, 0.0, 1.0)
    B_total = n_sites * b_c

    # 1. Predefined Breadth & Full-Spend Depth
    h_B = np.where(b_c <= 0.0, 0.0, np.where(b_c >= 1.0, 1.0, np.power(b_c, 1.0 / g_arr)))
    k_floor = np.clip(np.floor(B_total + 1e-12).astype(np.int64), 0, n_sites)
    rem = np.maximum(0.0, B_total - k_floor)
    has_res = (rem > 1e-12) & (k_floor < n_sites)
    h_res_full = np.where(has_res, np.power(np.clip(rem, 0.0, 1.0), 1.0 / g_arr), 0.0)
    n_zero_full = n_sites - k_floor - has_res.astype(np.int64)

    # Recompute exact costs from allocations (never copy B_total blindly)
    cost_A = np.zeros_like(B_total)
    cost_B = n_sites * np.where(h_B > 0.0, np.power(h_B, g_arr), 0.0)
    cost_C_full = k_floor.astype(np.float64) * 1.0 + np.where(
        has_res, np.power(h_res_full, g_arr), 0.0
    )

    H0_eq_s, _, br_A_s = m0_equilibrium_vec(r_H, r_C, m_H0, m_C0, k_H, k_C, a_HH, a_CC, a_HC, a_CH, 0.0, H0=H0, C0=C0)
    H1_eq_s, _, _ = m0_equilibrium_vec(r_H, r_C, m_H0, m_C0, k_H, k_C, a_HH, a_CC, a_HC, a_CH, 1.0, H0=H0, C0=C0)
    H0_val = float(H0_eq_s)
    H1_val = float(H1_eq_s)
    valid_scalar = (int(br_A_s) != BR_INVALID_DELTA) and np.isfinite(H0_val) and np.isfinite(H1_val)

    HB_eq, _, br_B = m0_equilibrium_vec(r_H, r_C, m_H0, m_C0, k_H, k_C, a_HH, a_CC, a_HC, a_CH, h_B, H0=H0, C0=C0)
    Hr_eq, _, _ = m0_equilibrium_vec(r_H, r_C, m_H0, m_C0, k_H, k_C, a_HH, a_CC, a_HC, a_CH, h_res_full, H0=H0, C0=C0)

    valid = np.full_like(B_total, valid_scalar, dtype=bool) & np.isfinite(HB_eq) & np.isfinite(Hr_eq)

    J_A = np.full_like(B_total, n_sites * H0_val)
    J_B = n_sites * HB_eq
    J_C_full = k_floor * H1_val + np.where(has_res, Hr_eq, 0.0) + n_zero_full * H0_val

    # 2. C_leave_residual: full sites only, optimal k* in {0, ..., k_floor}
    if H1_val < H0_val - tol:
        k_leave = k_floor
    else:
        # When H*(1) >= H*(0), spending on full sites never improves over baseline
        k_leave = np.zeros_like(k_floor)
    J_C_leave = k_leave * H1_val + (n_sites - k_leave) * H0_val
    cost_C_leave = k_leave.astype(np.float64) * 1.0  # since 1^gamma = 1

    # 3. C_best_depth_family: exact min over k in {0, ..., k_floor} full sites + at most 1 residual h_res in [0, h_max(k)]
    # Start from C_leave_residual (which covers h_res = 0 for all k)
    J_C_best = J_C_leave.copy()
    cost_C_best = cost_C_leave.copy()

    # Also consider C_full_spend (k = k_floor, h_res = h_res_full)
    better_full = J_C_full < J_C_best - tol
    J_C_best = np.where(better_full, J_C_full, J_C_best)
    cost_C_best = np.where(better_full, cost_C_full, cost_C_best)

    # Check interior breakpoints of H*(h) as residual site intensity (exact because H*(h) is piecewise linear)
    bps = m0_piecewise_breakpoints(r_H, r_C, m_H0, m_C0, k_H, k_C, a_HH, a_CC, a_HC, a_CH)
    for h_bp in bps:
        H_bp_s, _, _ = m0_equilibrium_vec(r_H, r_C, m_H0, m_C0, k_H, k_C, a_HH, a_CC, a_HC, a_CH, h_bp, H0=H0, C0=C0)
        H_bp = float(H_bp_s)
        cost_bp = np.power(h_bp, g_arr)
        # Feasible whenever cost_bp <= B_total; max full sites with this residual is floor(B_total - cost_bp)
        feas_bp = (B_total + 1e-12 >= cost_bp) & (n_sites >= 1)
        k_max_bp = np.clip(np.floor(np.maximum(0.0, B_total - cost_bp) + 1e-12).astype(np.int64), 0, n_sites - 1)
        k_opt_bp = k_max_bp if H1_val < H0_val - tol else np.zeros_like(k_max_bp)
        J_cand = k_opt_bp * H1_val + H_bp + (n_sites - 1 - k_opt_bp) * H0_val
        cost_cand = k_opt_bp.astype(np.float64) + cost_bp
        better = feas_bp & (J_cand < J_C_best - tol)
        J_C_best = np.where(better, J_cand, J_C_best)
        cost_C_best = np.where(better, cost_cand, cost_C_best)

    # Also check k = k_floor - 1 with h_res = 1.0 (already covered by k_floor) or k = 0 with h_res = min(1, B^(1/gamma))
    # (already covered when k_floor == 0 by C_full_spend; when k_floor >= 1, h_max = 1 is covered by k+1 full sites).

    # Classify envelope winner among {A, B, C_full_spend, C_best_depth_family}
    m_all = np.minimum(np.minimum(J_A, J_B), np.minimum(J_C_full, J_C_best))
    a_w = valid & (np.abs(J_A - m_all) <= tol)
    b_w = valid & (np.abs(J_B - m_all) <= tol)
    cf_w = valid & (np.abs(J_C_full - m_all) <= tol)
    cb_w = valid & (np.abs(J_C_best - m_all) <= tol)

    env_cat = np.full(B_total.shape, ENV_INVALID, dtype=np.int8)
    env_cat = np.where(valid, ENV_TIE_OTHER, env_cat)
    env_cat = np.where(a_w & (~b_w) & (~cf_w) & (~cb_w), ENV_A_ONLY, env_cat)
    env_cat = np.where((~a_w) & b_w & (~cf_w) & (~cb_w), ENV_B_ONLY, env_cat)
    env_cat = np.where((~a_w) & (~b_w) & cf_w & (~cb_w), ENV_C_FULL_ONLY, env_cat)
    env_cat = np.where((~a_w) & (~b_w) & (~cf_w) & cb_w, ENV_C_OPT_DEPTH, env_cat)
    env_cat = np.where((~a_w) & (~b_w) & cf_w & cb_w, ENV_TIE_DEPTH_FAMILY, env_cat)
    env_cat = np.where(a_w & (~b_w) & cb_w, ENV_TIE_A_DEPTH, env_cat)
    env_cat = np.where((~a_w) & b_w & (cf_w | cb_w), ENV_TIE_B_DEPTH, env_cat)

    return {
        "B_total": B_total,
        "J_A": J_A,
        "J_B": J_B,
        "J_C_full": J_C_full,
        "J_C_leave": J_C_leave,
        "J_C_best": J_C_best,
        "cost_A": cost_A,
        "cost_B": cost_B,
        "cost_C_full": cost_C_full,
        "cost_C_leave": cost_C_leave,
        "cost_C_best": cost_C_best,
        "unspent_C_leave": B_total - cost_C_leave,
        "unspent_C_best": B_total - cost_C_best,
        "valid": valid,
        "env_category": env_cat,
    }


def exact_global_optimum_gamma1_finite_n(
    r_H: float,
    r_C: float,
    m_H0: float,
    m_C0: float,
    k_H: float,
    k_C: float,
    a_HH: float,
    a_CC: float,
    a_HC: float,
    a_CH: float,
    B_total: float,
    n_sites: int,
) -> tuple[float, float, str]:
    """Exact global finite-N <= B optimum for linear cost (gamma = 1) on identical M0 sites.

    Because H*(h) is piecewise linear on [0, 1] with finite vertices V = {0, bps..., 1},
    the global minimum of sum_{i=1}^N H*(h_i) subject to sum h_i <= B_total is attained
    by placing sites at vertices in V plus at most ONE fractional site on an edge between
    adjacent vertices (by the fundamental theorem of linear programming on the piecewise-linear
    epigraph). For small N (<= 50) and <= 6 vertices, we evaluate all exact vertex counts +
    optional residual edge exactly.
    """
    bps = m0_piecewise_breakpoints(r_H, r_C, m_H0, m_C0, k_H, k_C, a_HH, a_CC, a_HC, a_CH)
    verts = [0.0] + bps + [1.0]
    vals = []
    for v in verts:
        Hv, _, _ = m0_equilibrium_vec(r_H, r_C, m_H0, m_C0, k_H, k_C, a_HH, a_CC, a_HC, a_CH, v)
        vals.append(float(Hv))

    # Precompute exact piecewise-linear evaluator H*(h) from vertices (exact for closed-system M0!)
    def eval_pwl(h_val: float) -> float:
        for i in range(len(verts) - 1):
            if verts[i] - 1e-15 <= h_val <= verts[i + 1] + 1e-15:
                t = (h_val - verts[i]) / (verts[i + 1] - verts[i])
                return vals[i] + t * (vals[i + 1] - vals[i])
        return vals[-1]

    best_J = n_sites * vals[0]
    best_cost = 0.0
    best_desc = f"{n_sites}x(h=0)"

    # Enumerate integer counts of non-zero vertices (at most 3 non-zero vertices in M0!)
    nz_verts = verts[1:]
    nz_vals = vals[1:]
    m = len(nz_verts)

    def rec(idx: int, rem_sites: int, used_cost: float, cur_J: float, counts: list[int]) -> None:
        nonlocal best_J, best_cost, best_desc
        if idx == m:
            J0 = cur_J + rem_sites * vals[0]
            if J0 < best_J - 1e-12:
                best_J = J0
                best_cost = used_cost
                best_desc = f"verts={counts}, res=0"
            if rem_sites >= 1 and B_total - used_cost > 1e-12:
                h_max = min(1.0, B_total - used_cost)
                J1 = cur_J + eval_pwl(h_max) + (rem_sites - 1) * vals[0]
                if J1 < best_J - 1e-12:
                    best_J = J1
                    best_cost = used_cost + h_max
                    best_desc = f"verts={counts}, res={h_max:.6f}"
            return
        v_cost = nz_verts[idx]
        v_val = nz_vals[idx]
        max_c = min(rem_sites, int(np.floor((B_total - used_cost) / v_cost + 1e-12)))
        for c in range(max_c + 1):
            counts.append(c)
            rec(idx + 1, rem_sites - c, used_cost + c * v_cost, cur_J + c * v_val, counts)
            counts.pop()

    rec(0, n_sites, 0.0, 0.0, [])
    return best_J, best_cost, best_desc


def extract_zero_crossing_points_tol(
    Z: np.ndarray,
    valid: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    tol: float = 1e-9,
) -> np.ndarray:
    """Tol-aware grid sign-change geometry estimate (excludes numerical ties/plateaus |Z| <= tol).

    Explicitly qualified as a grid-edge linear interpolation estimate, NOT a mathematically
    certified continuous boundary.
    """
    pts: list[tuple[float, float]] = []
    # Horizontal edges
    vh = valid[:, :-1] & valid[:, 1:]
    z0, z1 = Z[:, :-1], Z[:, 1:]
    cross_h = vh & (np.abs(z0) > tol) & (np.abs(z1) > tol) & (
        ((z0 < -tol) & (z1 > tol)) | ((z0 > tol) & (z1 < -tol))
    )
    iy, ix = np.where(cross_h)
    if len(ix) > 0:
        t = -z0[iy, ix] / (z1[iy, ix] - z0[iy, ix])
        xs = x[ix] + t * (x[ix + 1] - x[ix])
        ys = y[iy]
        pts.extend(zip(xs.tolist(), ys.tolist()))
    # Vertical edges
    vv = valid[:-1, :] & valid[1:, :]
    z0, z1 = Z[:-1, :], Z[1:, :]
    cross_v = vv & (np.abs(z0) > tol) & (np.abs(z1) > tol) & (
        ((z0 < -tol) & (z1 > tol)) | ((z0 > tol) & (z1 < -tol))
    )
    iy, ix = np.where(cross_v)
    if len(ix) > 0:
        t = -z0[iy, ix] / (z1[iy, ix] - z0[iy, ix])
        xs = x[ix]
        ys = y[iy] + t * (y[iy + 1] - y[iy])
        pts.extend(zip(xs.tolist(), ys.tolist()))
    if not pts:
        return np.empty((0, 2), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)


def write_deterministic_gzip_csv(df: Any, path: str) -> tuple[str, str]:
    """Write DataFrame to gzip CSV with fixed mtime=0 and empty filename header.

    Returns (gzip_file_sha256, decompressed_csv_sha256).
    """
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    decomp_sha = hashlib.sha256(csv_bytes).hexdigest()
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
        gz.write(csv_bytes)
    gz_bytes = buf.getvalue()
    with open(path, "wb") as f:
        f.write(gz_bytes)
    file_sha = hashlib.sha256(gz_bytes).hexdigest()
    return file_sha, decomp_sha


def spatial_area_fractions_generic(
    cat: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    labels: dict[int, str],
) -> dict[str, float]:
    """2D trapezoidal spatial-measure area fractions for any label dictionary."""
    nx, ny = len(x), len(y)
    wx = np.empty(nx, dtype=np.float64)
    wx[0] = 0.5 * (x[1] - x[0])
    wx[-1] = 0.5 * (x[-1] - x[-2])
    wx[1:-1] = 0.5 * (x[2:] - x[:-2])
    wy = np.empty(ny, dtype=np.float64)
    wy[0] = 0.5 * (y[1] - y[0])
    wy[-1] = 0.5 * (y[-1] - y[-2])
    wy[1:-1] = 0.5 * (y[2:] - y[:-2])
    W = np.outer(wy, wx)
    total = float(np.sum(W))
    return {lbl: float(np.sum(W[cat == code]) / total) for code, lbl in labels.items()}
