"""Finite-budget spatial allocation models, equal-budget policy comparisons, and exact benchmarks.

Phase 0.5 updates:
- Strict input validation on h_i in [0, 1] (no silent clipping).
- Explicit tie-handling helper with declared tolerance (no incidental iteration-order winners).
- Honest certification labels for optimize_independent_dp: distinguishes exact_global_grid
  (integer grid costs) vs conservative_grid_surrogate (ceiling-rounded nonlinear costs) vs
  equality_unreachable_on_grid (when exact equality = B cannot be met on grid).
- Unrounded small-N exact enumeration supporting both <= B and = B constraints.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class SiteSpec:
    site_id: int
    weight: float
    cost_scale: float = 1.0
    cost_gamma: float = 1.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.weight) and self.weight > 0.0):
            raise ValueError(f"weight={self.weight} must be finite and positive.")
        if not (math.isfinite(self.cost_scale) and self.cost_scale > 0.0):
            raise ValueError(f"cost_scale={self.cost_scale} must be finite and positive.")
        if not (math.isfinite(self.cost_gamma) and self.cost_gamma > 0.0):
            raise ValueError(f"cost_gamma={self.cost_gamma} must be finite and positive.")

    def cost(self, h: float) -> float:
        if not isinstance(h, (int, float)) or not math.isfinite(float(h)) or h < -1e-12 or h > 1.0 + 1e-12:
            raise ValueError(f"h={h!r} outside [0, 1].")
        h_val = 0.0 if h < 0.0 else (1.0 if h > 1.0 else float(h))
        return float(self.cost_scale * (h_val ** self.cost_gamma))

    def inv_cost(self, budget_share: float) -> float:
        if budget_share <= 0.0:
            return 0.0
        val = (budget_share / self.cost_scale) ** (1.0 / self.cost_gamma)
        return float(min(1.0, max(0.0, val)))


@dataclass(frozen=True)
class PolicyEvaluation:
    name: str
    h: np.ndarray
    total_cost: float
    budget_limit: float
    objective_J: float
    feasible: bool
    cert_type: str


def select_winner(candidates: list[tuple[str, float]], tol: float = 1e-9) -> str:
    """Select minimum-objective policy with explicit tie detection at declared tolerance."""
    finite_cands = [(name, val) for name, val in candidates if math.isfinite(val)]
    if not finite_cands:
        return "NONE_FEASIBLE"
    min_val = min(val for _, val in finite_cands)
    tied = sorted(name for name, val in finite_cands if abs(val - min_val) <= tol)
    if len(tied) == 1:
        return tied[0]
    return "Tie(" + "+".join(tied) + ")"


def evaluate_policy(
    name: str,
    h: np.ndarray,
    sites: list[SiteSpec],
    response_fns: list[Callable[[float], float]],
    budget: float,
    cert_type: str = "policy",
) -> PolicyEvaluation:
    h_arr = np.asarray(h, dtype=float)
    if len(h_arr) != len(sites) or len(sites) != len(response_fns):
        raise ValueError("Length mismatch among h, sites, and response_fns.")
    if np.any(~np.isfinite(h_arr)) or np.any(h_arr < -1e-12) or np.any(h_arr > 1.0 + 1e-12):
        raise ValueError("Allocation violates finite baseline floor h_i >= 0 or cap h_i <= 1.")
    h_clean = np.where(h_arr < 0.0, 0.0, np.where(h_arr > 1.0, 1.0, h_arr))
    total_cost = sum(s.cost(float(hi)) for s, hi in zip(sites, h_clean))
    feasible = total_cost <= budget + 1e-9
    J = sum(s.weight * float(fn(float(hi))) for s, fn, hi in zip(sites, response_fns, h_clean))
    return PolicyEvaluation(
        name=name,
        h=h_clean,
        total_cost=float(total_cost),
        budget_limit=float(budget),
        objective_J=float(J),
        feasible=feasible,
        cert_type=cert_type,
    )


def policy_baseline(sites: list[SiteSpec], response_fns: list[Callable[[float], float]], budget: float) -> PolicyEvaluation:
    return evaluate_policy("A_baseline", np.zeros(len(sites)), sites, response_fns, budget)


def policy_breadth(sites: list[SiteSpec], response_fns: list[Callable[[float], float]], budget: float) -> PolicyEvaluation:
    """Equal incremental intensity h_bar across all sites solving sum_i c_i * h_bar^gamma_i = budget."""
    max_cost = sum(s.cost(1.0) for s in sites)
    if budget >= max_cost - 1e-12:
        h_bar = 1.0
    elif budget <= 0.0:
        h_bar = 0.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            if sum(s.cost(mid) for s in sites) <= budget:
                lo = mid
            else:
                hi = mid
        h_bar = lo
    return evaluate_policy("B_breadth", np.full(len(sites), h_bar), sites, response_fns, budget)


def policy_depth_ex_ante(sites: list[SiteSpec], response_fns: list[Callable[[float], float]], budget: float) -> PolicyEvaluation:
    """Ex ante weight-per-cost targeting (no oracle outcome inspection): h_i = 1 on top sites."""
    order = sorted(range(len(sites)), key=lambda idx: sites[idx].weight / sites[idx].cost_scale, reverse=True)
    h = np.zeros(len(sites))
    rem = float(budget)
    for idx in order:
        if rem <= 1e-12:
            break
        full_c = sites[idx].cost(1.0)
        if rem >= full_c:
            h[idx] = 1.0
            rem -= full_c
        else:
            h[idx] = sites[idx].inv_cost(rem)
            rem = 0.0
    return evaluate_policy("C_depth_targeted", h, sites, response_fns, budget)


def policy_depth_random(
    sites: list[SiteSpec],
    response_fns: list[Callable[[float], float]],
    budget: float,
    n_replicates: int = 50,
    seed: int = 20261230,
) -> dict[str, float]:
    """Randomly focused high-intensity allocation to isolate depth gain from ex ante weight targeting."""
    rng = np.random.default_rng(seed)
    n = len(sites)
    J_vals = []
    costs = []
    for _ in range(n_replicates):
        order = rng.permutation(n)
        h = np.zeros(n)
        rem = float(budget)
        for idx in order:
            if rem <= 1e-12:
                break
            full_c = sites[int(idx)].cost(1.0)
            if rem >= full_c:
                h[int(idx)] = 1.0
                rem -= full_c
            else:
                h[int(idx)] = sites[int(idx)].inv_cost(rem)
                rem = 0.0
        ev = evaluate_policy("C_depth_random", h, sites, response_fns, budget)
        assert ev.feasible
        J_vals.append(ev.objective_J)
        costs.append(ev.total_cost)
    arr = np.array(J_vals, dtype=float)
    c_arr = np.array(costs, dtype=float)
    return {
        "mean_J": float(np.mean(arr)),
        "sd_J": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min_J": float(np.min(arr)),
        "max_J": float(np.max(arr)),
        "mean_cost": float(np.mean(c_arr)),
        "max_cost_err": float(np.max(np.abs(c_arr - min(budget, sum(s.cost(1.0) for s in sites))))),
    }


def optimize_independent_dp(
    sites: list[SiteSpec],
    response_fns: list[Callable[[float], float]],
    budget: float,
    grid_step: float = 0.05,
    require_full_spend: bool = False,
    cost_unit: float = 1e-3,
    eq_tol: float = 1e-6,
) -> PolicyEvaluation:
    """Dynamic programming on discrete intensity grid.

    Certification honesty:
    - If every site's grid costs and the budget are exact integer multiples of `cost_unit`
      (within 1e-10), `cert_type = 'exact_global_grid'`.
    - Otherwise, ceiling-rounded costs yield a conservatively feasible surrogate optimum
      labeled `cert_type = 'conservative_grid_surrogate'`.
    - When `require_full_spend=True`, checks whether exact equality `|cost - budget| <= eq_tol`
      is reachable on the discretized grid; if not, returns `feasible=False` and
      `cert_type='equality_unreachable_on_grid'`.
    """
    n = len(sites)
    grid = np.round(np.arange(0.0, 1.0 + 1e-9, grid_step), 10)
    B_scaled = budget / cost_unit
    B_exact_int = abs(B_scaled - round(B_scaled)) <= 1e-9
    B_units = int(math.floor(B_scaled + 1e-9))

    any_rounded = not B_exact_int
    site_costs: list[list[int]] = []
    site_objs: list[list[float]] = []
    for s, fn in zip(sites, response_fns):
        c_row: list[int] = []
        o_row: list[float] = []
        for h in grid:
            raw_c = s.cost(float(h)) / cost_unit
            if abs(raw_c - round(raw_c)) > 1e-9:
                any_rounded = True
                c_u = int(math.ceil(raw_c - 1e-12))
            else:
                c_u = int(round(raw_c))
            c_row.append(c_u)
            o_row.append(s.weight * float(fn(float(h))))
        site_costs.append(c_row)
        site_objs.append(o_row)

    inf = float("inf")
    dp = np.full((n + 1, B_units + 1), inf, dtype=float)
    parent = np.full((n + 1, B_units + 1), -1, dtype=int)
    dp[0, 0] = 0.0

    for i in range(n):
        prev = dp[i]
        curr = dp[i + 1]
        par = parent[i + 1]
        for g_idx, (c_u, val) in enumerate(zip(site_costs[i], site_objs[i])):
            if c_u > B_units:
                continue
            cand = prev[: B_units + 1 - c_u] + val
            mask = cand < curr[c_u:]
            if np.any(mask):
                idx_upd = np.where(mask)[0] + c_u
                curr[idx_upd] = cand[mask]
                par[idx_upd] = g_idx

    label = "D_opt_full_spend" if require_full_spend else "D_opt_ineq_budget"
    if require_full_spend:
        # Check exact equality reachability at B_units (only valid if B_units*cost_unit matches budget)
        if not np.isfinite(dp[n, B_units]) or abs(B_units * cost_unit - budget) > eq_tol:
            return PolicyEvaluation(
                name=label,
                h=np.full(n, np.nan),
                total_cost=float("nan"),
                budget_limit=float(budget),
                objective_J=float("inf"),
                feasible=False,
                cert_type="equality_unreachable_on_grid",
            )
        best_b = B_units
    else:
        best_b = int(np.argmin(dp[n]))

    h_opt = np.zeros(n, dtype=float)
    b_cur = best_b
    for i in range(n, 0, -1):
        g_idx = int(parent[i, b_cur])
        h_opt[i - 1] = float(grid[g_idx])
        b_cur -= site_costs[i - 1][g_idx]

    cert = "conservative_grid_surrogate" if any_rounded else "exact_global_grid"
    ev = evaluate_policy(label, h_opt, sites, response_fns, budget, cert_type=cert)
    if require_full_spend and abs(ev.total_cost - budget) > eq_tol:
        return PolicyEvaluation(
            name=label,
            h=ev.h,
            total_cost=ev.total_cost,
            budget_limit=float(budget),
            objective_J=ev.objective_J,
            feasible=False,
            cert_type="equality_unreachable_on_grid",
        )
    return ev


def exact_enumerate_small_n(
    sites: list[SiteSpec],
    response_fns: list[Callable[[float], float]],
    budget: float,
    grid_step: float = 0.25,
    require_full_spend: bool = False,
    eq_tol: float = 1e-6,
) -> PolicyEvaluation:
    """Brute-force global optimum certificate on unrounded original costs for small N."""
    grid = np.round(np.arange(0.0, 1.0 + 1e-9, grid_step), 10)
    best_J = float("inf")
    best_h: np.ndarray | None = None
    for combo in product(grid, repeat=len(sites)):
        c = sum(s.cost(float(hi)) for s, hi in zip(sites, combo))
        if require_full_spend:
            ok = abs(c - budget) <= eq_tol
        else:
            ok = c <= budget + 1e-9
        if ok:
            J = sum(s.weight * float(fn(float(hi))) for s, fn, hi in zip(sites, response_fns, combo))
            if J < best_J:
                best_J = J
                best_h = np.array(combo, dtype=float)
    if best_h is None:
        return PolicyEvaluation(
            name="D_exact_enum",
            h=np.full(len(sites), np.nan),
            total_cost=float("nan"),
            budget_limit=float(budget),
            objective_J=float("inf"),
            feasible=False,
            cert_type="equality_unreachable_on_grid" if require_full_spend else "infeasible",
        )
    return evaluate_policy("D_exact_enum", best_h, sites, response_fns, budget, cert_type="exact_enumeration_unrounded")
