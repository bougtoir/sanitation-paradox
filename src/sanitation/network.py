"""Mass-balanced multi-site network model with pathogen and competitor migration/recolonization.

Phase 0.5 updates:
- Explicitly restricts to equal-area sites (A_i = A = 1) so linear transport W^T X - deg*X
  conserves total microbial mass exactly. (Unequal-area extension requires area-weighted flux.)
- Strict validation of input h_vec in [0, 1] (no silent clipping).
- exact_network_enumeration logs every candidate status (CONVERGED / NONCONVERGED / FAILED),
  never silently skips FAILED, flags INCOMPLETE_SEARCH if any candidate fails, and reports
  best, runner-up, and margin.
- Computes Richardson quadrature error bound for finite-time integral J_time_avg.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from sanitation.ecology import M0Params, SolverStatus


@dataclass(frozen=True)
class NetworkScenario:
    name: str
    n_sites: int
    weights: np.ndarray
    adjacency: np.ndarray  # W[j, i] = transport weight from j -> i (zero diagonal; equal site area)
    mu_H: float
    mu_C: float
    site_params: list[M0Params]
    equal_site_area: bool = True

    def __post_init__(self) -> None:
        if not self.equal_site_area:
            raise ValueError("Phase 0.5 mass-balanced operator requires equal_site_area=True.")
        W = self.adjacency
        if W.shape != (self.n_sites, self.n_sites):
            raise ValueError("Adjacency shape mismatch.")
        if np.any(~np.isfinite(W)) or np.any(W < 0.0) or np.any(np.diag(W) != 0.0):
            raise ValueError("Adjacency must be finite, nonnegative, with zero diagonal.")
        if not (math.isfinite(self.mu_H) and math.isfinite(self.mu_C) and self.mu_H >= 0.0 and self.mu_C >= 0.0):
            raise ValueError("Migration rates must be finite and nonnegative.")


def make_hub_and_spoke(n_sites: int, base_p: M0Params, mu_H: float, mu_C: float) -> NetworkScenario:
    W = np.zeros((n_sites, n_sites), dtype=float)
    for j in range(1, n_sites):
        W[0, j] = 1.0
        W[j, 0] = 1.0
    weights = np.ones(n_sites, dtype=float)
    weights[0] = 2.0
    return NetworkScenario(
        name="hub_and_spoke",
        n_sites=n_sites,
        weights=weights,
        adjacency=W,
        mu_H=mu_H,
        mu_C=mu_C,
        site_params=[base_p] * n_sites,
    )


def make_source_sink_chain(n_sites: int, base_p: M0Params, mu_H: float, mu_C: float) -> NetworkScenario:
    W = np.zeros((n_sites, n_sites), dtype=float)
    for i in range(n_sites - 1):
        W[i, i + 1] = 1.0
    weights = np.ones(n_sites, dtype=float)
    p_source = M0Params(
        r_H=base_p.r_H,
        r_C=base_p.r_C,
        m_H0=base_p.m_H0,
        m_C0=base_p.m_C0,
        k_H=base_p.k_H,
        k_C=base_p.k_C,
        a_HH=base_p.a_HH,
        a_CC=base_p.a_CC,
        a_HC=base_p.a_HC,
        a_CH=base_p.a_CH,
        lambda_H0=max(0.08, base_p.lambda_H0),
        lambda_C0=base_p.lambda_C0,
        eta_H=0.60,
        eta_C=base_p.eta_C,
        H0=base_p.H0,
        C0=base_p.C0,
    )
    return NetworkScenario(
        name="source_sink_chain",
        n_sites=n_sites,
        weights=weights,
        adjacency=W,
        mu_H=mu_H,
        mu_C=mu_C,
        site_params=[p_source] + [base_p] * (n_sites - 1),
    )


def make_ring_network(n_sites: int, base_p: M0Params, mu_H: float, mu_C: float) -> NetworkScenario:
    W = np.zeros((n_sites, n_sites), dtype=float)
    for i in range(n_sites):
        W[i, (i + 1) % n_sites] = 1.0
        W[(i + 1) % n_sites, i] = 1.0
    return NetworkScenario(
        name="ring",
        n_sites=n_sites,
        weights=np.ones(n_sites, dtype=float),
        adjacency=W,
        mu_H=mu_H,
        mu_C=mu_C,
        site_params=[base_p] * n_sites,
    )


def simulate_network(
    net: NetworkScenario,
    h_vec: np.ndarray,
    t_horizon: float = 120.0,
    n_points: int = 121,
    rtol: float = 1e-8,
    atol: float = 1e-10,
    eq_derivative_tol: float = 1e-5,
) -> dict[str, Any]:
    """Integrate equal-area mass-balanced N-site ecological network ODE with strict h validation."""
    n = net.n_sites
    h = np.asarray(h_vec, dtype=float)
    if h.shape != (n,):
        raise ValueError(f"h_vec shape {h.shape} != ({n},).")
    if np.any(~np.isfinite(h)) or np.any(h < -1e-12) or np.any(h > 1.0 + 1e-12):
        raise ValueError("Network allocation h_vec must be finite and within [0, 1] (no silent clipping).")
    h = np.where(h < 0.0, 0.0, np.where(h > 1.0, 1.0, h))

    if n_points < 5:
        n_points = 5
    if n_points % 2 == 0:
        n_points += 1

    W = net.adjacency
    out_deg = np.sum(W, axis=1)
    y0 = np.concatenate([[p.H0 for p in net.site_params], [p.C0 for p in net.site_params]])

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        H = np.maximum(0.0, y[:n])
        C = np.maximum(0.0, y[n:])
        dH = np.zeros(n, dtype=float)
        dC = np.zeros(n, dtype=float)
        trans_H = net.mu_H * (W.T @ H - out_deg * H)
        trans_C = net.mu_C * (W.T @ C - out_deg * C)
        for i, p in enumerate(net.site_params):
            hi = float(h[i])
            dH[i] = H[i] * (p.rho_H(hi) - p.a_HH * H[i] - p.a_HC * C[i]) + p.lam_H(hi) + trans_H[i]
            dC[i] = C[i] * (p.rho_C(hi) - p.a_CC * C[i] - p.a_CH * H[i]) + p.lam_C(hi) + trans_C[i]
        return np.concatenate([dH, dC])

    t_eval = np.linspace(0.0, t_horizon, n_points)
    try:
        sol = solve_ivp(rhs, (0.0, t_horizon), y0, method="Radau", t_eval=t_eval, rtol=rtol, atol=atol)
    except Exception as exc:
        return {"status": "FAILED", "J_eq": float("nan"), "J_time_avg": float("nan"), "message": str(exc)}

    if not sol.success or sol.y.shape[1] != len(t_eval):
        return {"status": "FAILED", "J_eq": float("nan"), "J_time_avg": float("nan"), "message": sol.message}

    H_traj = np.maximum(0.0, sol.y[:n, :])
    C_traj = np.maximum(0.0, sol.y[n:, :])
    H_end = H_traj[:, -1]
    C_end = C_traj[:, -1]
    H_avg_fine = np.trapezoid(H_traj, t_eval, axis=1) / t_horizon
    H_avg_coarse = np.trapezoid(H_traj[:, ::2], t_eval[::2], axis=1) / t_horizon
    J_avg_fine = float(np.dot(net.weights, H_avg_fine))
    J_avg_coarse = float(np.dot(net.weights, H_avg_coarse))
    quad_err = abs(J_avg_fine - J_avg_coarse) / 3.0

    max_rhs = float(np.max(np.abs(rhs(t_horizon, np.concatenate([H_end, C_end])))))
    status: SolverStatus = "CONVERGED" if max_rhs <= eq_derivative_tol else "NONCONVERGED"
    return {
        "status": status,
        "H_end": H_end,
        "C_end": C_end,
        "H_avg": H_avg_fine,
        "J_eq": float(np.dot(net.weights, H_end)),
        "J_time_avg": J_avg_fine,
        "J_time_avg_quad_err": quad_err,
        "max_rhs_end": max_rhs,
    }


def exact_network_enumeration(
    net: NetworkScenario,
    budget: float,
    levels: tuple[float, ...] = (0.0, 0.5, 1.0),
    t_horizon: float = 120.0,
    n_points: int = 121,
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> dict[str, Any]:
    """Exhaustive discrete policy search for finite-horizon numerical objective J_time_avg.

    Logs every candidate's status; never silently skips FAILED; reports best, runner-up,
    margin, status counts, and whether the discrete search is complete.
    """
    candidates: list[dict[str, Any]] = []
    status_counts = {"CONVERGED": 0, "NONCONVERGED": 0, "FAILED": 0}

    for combo in product(levels, repeat=net.n_sites):
        cost = float(sum(combo))
        if cost <= budget + 1e-9:
            h_arr = np.array(combo, dtype=float)
            res = simulate_network(net, h_arr, t_horizon=t_horizon, n_points=n_points, rtol=rtol, atol=atol)
            st = res["status"]
            status_counts[st] = status_counts.get(st, 0) + 1
            candidates.append(
                {
                    "h": h_arr,
                    "cost": cost,
                    "status": st,
                    "J_time_avg": res["J_time_avg"],
                    "J_eq": res["J_eq"],
                    "quad_err": res.get("J_time_avg_quad_err", float("nan")),
                }
            )

    valid = [c for c in candidates if c["status"] != "FAILED" and math.isfinite(c["J_time_avg"])]
    valid.sort(key=lambda c: c["J_time_avg"])
    search_complete = status_counts["FAILED"] == 0 and len(valid) > 0

    best = valid[0] if valid else None
    runner_up = valid[1] if len(valid) > 1 else None
    margin = (runner_up["J_time_avg"] - best["J_time_avg"]) if (best and runner_up) else float("nan")

    return {
        "h_opt": best["h"] if best else np.full(net.n_sites, np.nan),
        "cost": best["cost"] if best else float("nan"),
        "J_time_avg": best["J_time_avg"] if best else float("nan"),
        "J_eq": best["J_eq"] if best else float("nan"),
        "best_quad_err": best["quad_err"] if best else float("nan"),
        "runner_up_h": runner_up["h"] if runner_up else None,
        "runner_up_J_time_avg": runner_up["J_time_avg"] if runner_up else float("nan"),
        "margin_to_runner_up": float(margin),
        "n_evals": len(candidates),
        "status_counts": status_counts,
        "search_complete": search_complete,
        "cert_type": "exact_discrete_finite_horizon" if search_complete else "INCOMPLETE_SEARCH_HAS_FAILED",
    }
