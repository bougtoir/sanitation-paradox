"""Ecological models M0 (minimal), M1 (surface-to-host exposure), and M2 (bioaugmentation).

Phase 0.5 updates:
- Strict finite nonnegative parameter validation across all fields.
- m0_analytic_zero_immigration honors reachable equilibrium on BOTH invariant axes (H0=0 and C0=0),
  handles k_H=0, k_C=0, Delta=0, and threshold equalities, and explicitly separates invasion fitness
  from actual inoculation/immigration.
- Explicit finite-time quadrature error check via Richardson/subgrid comparison.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Literal

import numpy as np
from scipy.integrate import solve_ivp

SolverStatus = Literal["CONVERGED", "NONCONVERGED", "FAILED"]


@dataclass(frozen=True)
class M0Params:
    r_H: float
    r_C: float
    m_H0: float
    m_C0: float
    k_H: float
    k_C: float
    a_HH: float
    a_CC: float
    a_HC: float
    a_CH: float
    lambda_H0: float = 0.0
    lambda_C0: float = 0.0
    eta_H: float = 0.0
    eta_C: float = 0.0
    H0: float = 0.2
    C0: float = 0.6

    def __post_init__(self) -> None:
        for f in fields(self):
            val = getattr(self, f.name)
            if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"Parameter {f.name}={val!r} must be a finite real number.")
        if self.a_HH <= 0.0 or self.a_CC <= 0.0:
            raise ValueError("Self-limitation a_HH and a_CC must be strictly positive.")
        nonneg = (
            "r_H", "r_C", "m_H0", "m_C0", "k_H", "k_C",
            "a_HC", "a_CH", "lambda_H0", "lambda_C0", "H0", "C0",
        )
        for name in nonneg:
            if getattr(self, name) < 0.0:
                raise ValueError(f"Parameter {name}={getattr(self, name)} must be nonnegative.")
        if not (0.0 <= self.eta_H <= 1.0 and 0.0 <= self.eta_C <= 1.0):
            raise ValueError("Immigration attenuation eta_H, eta_C must lie in [0, 1].")

    @property
    def delta(self) -> float:
        """Competition determinant Delta = a_HH*a_CC - a_HC*a_CH."""
        return self.a_HH * self.a_CC - self.a_HC * self.a_CH

    @property
    def release_ratio_phi(self) -> float:
        """Dimensionless competitive release ratio Phi = (a_HC * k_C) / (a_CC * k_H)."""
        if self.k_H == 0.0:
            return float("inf") if (self.a_HC * self.k_C > 0.0) else 0.0
        return (self.a_HC * self.k_C) / (self.a_CC * self.k_H)

    def rho_H(self, h: float) -> float:
        return self.r_H - (self.m_H0 + self.k_H * h)

    def rho_C(self, h: float) -> float:
        return self.r_C - (self.m_C0 + self.k_C * h)

    def lam_H(self, h: float) -> float:
        return max(0.0, self.lambda_H0 * (1.0 - self.eta_H * h))

    def lam_C(self, h: float) -> float:
        return max(0.0, self.lambda_C0 * (1.0 - self.eta_C * h))


@dataclass(frozen=True)
class M0AnalyticEquilibrium:
    h: float
    H_star: float
    C_star: float
    regime: str
    dH_dh: float
    relative_share: float
    total_load: float
    h_crit: float | None
    h_inv: float | None
    h_ext_H: float | None
    invasion_fitness_H: float | None = None
    invasion_fitness_C: float | None = None


def m0_analytic_zero_immigration(p: M0Params, h: float) -> M0AnalyticEquilibrium:
    """Exact reachable equilibrium of M0 for lambda_H0 = lambda_C0 = 0.

    Explicitly honors invariant axes (H0 == 0 and/or C0 == 0) and separates invasion fitness
    from realized equilibrium. For strictly positive initial states (H0 > 0, C0 > 0), requires
    Delta > 0 for unique global attraction on R_{>0}^2 (Delta <= 0 raises ValueError because
    asymptotic state is degenerate or branch-dependent and requires ODE integration).
    """
    if p.lambda_H0 > 0.0 or p.lambda_C0 > 0.0:
        raise ValueError("Analytic zero-immigration formula requires lambda_H0 == lambda_C0 == 0.")
    if not isinstance(h, (int, float)) or not math.isfinite(float(h)) or not (0.0 <= h <= 1.0):
        raise ValueError(f"h={h!r} must be a finite number in [0, 1].")

    rH = p.rho_H(h)
    rC = p.rho_C(h)
    rH0 = p.rho_H(0.0)
    rC0 = p.rho_C(0.0)
    h_ext_H = (rH0 / p.k_H) if p.k_H > 0.0 else None

    # Invariant axis: both zero
    if p.H0 == 0.0 and p.C0 == 0.0:
        return M0AnalyticEquilibrium(
            h=h,
            H_star=0.0,
            C_star=0.0,
            regime="both_zero_invariant_axis",
            dH_dh=0.0,
            relative_share=0.0,
            total_load=0.0,
            h_crit=None,
            h_inv=None,
            h_ext_H=h_ext_H,
            invasion_fitness_H=rH,
            invasion_fitness_C=rC,
        )

    # Invariant axis: H0 == 0, C0 > 0 (H cannot spontaneously appear when lambda_H == 0)
    if p.H0 == 0.0 and p.C0 > 0.0:
        C_star = max(0.0, rC / p.a_CC)
        inv_H = rH - p.a_HC * C_star
        return M0AnalyticEquilibrium(
            h=h,
            H_star=0.0,
            C_star=C_star,
            regime="H_zero_invariant_axis",
            dH_dh=0.0,
            relative_share=0.0,
            total_load=C_star,
            h_crit=None,
            h_inv=None,
            h_ext_H=h_ext_H,
            invasion_fitness_H=inv_H,
            invasion_fitness_C=None,
        )

    # Invariant axis: C0 == 0, H0 > 0
    if p.C0 == 0.0 and p.H0 > 0.0:
        H_star = max(0.0, rH / p.a_HH)
        dH_dh = (-p.k_H / p.a_HH) if rH > 0.0 else 0.0
        inv_C = rC - p.a_CH * H_star
        return M0AnalyticEquilibrium(
            h=h,
            H_star=H_star,
            C_star=0.0,
            regime="C_zero_invariant_axis" if H_star > 0.0 else "extinction",
            dH_dh=dH_dh,
            relative_share=1.0 if H_star > 0.0 else 0.0,
            total_load=H_star,
            h_crit=0.0,
            h_inv=None,
            h_ext_H=h_ext_H,
            invasion_fitness_H=None,
            invasion_fitness_C=inv_C,
        )

    # Strictly positive initial populations (H0 > 0, C0 > 0)
    if p.delta <= 0.0:
        raise ValueError(
            f"Unique global-equilibrium formula requires Delta > 0 (got Delta={p.delta:.6g}); "
            "use simulate_m0() with explicit initial conditions for degenerate (Delta=0) or bistable (Delta<0) regimes."
        )

    denom_crit = p.a_HH * p.k_C - p.a_CH * p.k_H
    h_crit = ((p.a_HH * rC0 - p.a_CH * rH0) / denom_crit) if abs(denom_crit) > 1e-12 else None

    denom_inv = p.a_HC * p.k_C - p.a_CC * p.k_H
    h_inv = ((p.a_HC * rC0 - p.a_CC * rH0) / denom_inv) if abs(denom_inv) > 1e-12 else None

    H_int = (p.a_CC * rH - p.a_HC * rC) / p.delta
    C_int = (p.a_HH * rC - p.a_CH * rH) / p.delta

    tol = 1e-12
    if H_int > tol and C_int > tol:
        H_star, C_star = H_int, C_int
        dH_dh = (p.a_HC * p.k_C - p.a_CC * p.k_H) / p.delta
        regime = "coexistence"
        inv_H, inv_C = None, None
    elif rH <= tol and rC <= tol:
        H_star, C_star = 0.0, 0.0
        dH_dh = 0.0
        regime = "extinction"
        inv_H, inv_C = rH, rC
    elif rC > tol and (rH - p.a_HC * (rC / p.a_CC)) <= tol:
        H_star, C_star = 0.0, rC / p.a_CC
        dH_dh = 0.0
        regime = "C_only_exclusion"
        inv_H = rH - p.a_HC * C_star
        inv_C = None
    elif rH > tol and (rC - p.a_CH * (rH / p.a_HH)) <= tol:
        H_star, C_star = rH / p.a_HH, 0.0
        dH_dh = -p.k_H / p.a_HH
        regime = "H_only_competitor_extinct"
        inv_H = None
        inv_C = rC - p.a_CH * H_star
    else:
        H_star = max(0.0, rH / p.a_HH)
        C_star = max(0.0, rC / p.a_CC) if H_star == 0.0 else 0.0
        dH_dh = (-p.k_H / p.a_HH) if H_star > 0.0 else 0.0
        regime = "threshold_boundary"
        inv_H = rH - p.a_HC * C_star if H_star == 0.0 else None
        inv_C = rC - p.a_CH * H_star if C_star == 0.0 else None

    tot = H_star + C_star
    rel = (H_star / tot) if tot > 0.0 else 0.0
    return M0AnalyticEquilibrium(
        h=h,
        H_star=H_star,
        C_star=C_star,
        regime=regime,
        dH_dh=dH_dh,
        relative_share=rel,
        total_load=tot,
        h_crit=h_crit,
        h_inv=h_inv,
        h_ext_H=h_ext_H,
        invasion_fitness_H=inv_H,
        invasion_fitness_C=inv_C,
    )


def m0_rhs(t: float, y: np.ndarray, p: M0Params, h: float) -> np.ndarray:
    H = max(0.0, float(y[0]))
    C = max(0.0, float(y[1]))
    dH = H * (p.rho_H(h) - p.a_HH * H - p.a_HC * C) + p.lam_H(h)
    dC = C * (p.rho_C(h) - p.a_CC * C - p.a_CH * H) + p.lam_C(h)
    return np.array([dH, dC], dtype=float)


def m0_open_implicit_dH_dh(p: M0Params, h: float, H_star: float, C_star: float) -> float:
    """Exact implicit derivative dH*/dh at a strictly positive open-system equilibrium."""
    if H_star <= 0.0 or C_star <= 0.0:
        raise ValueError("Implicit derivative formula requires strictly positive H*, C*.")
    lam_H = p.lam_H(h)
    lam_C = p.lam_C(h)
    dlam_H = -p.eta_H * p.lambda_H0
    dlam_C = -p.eta_C * p.lambda_C0

    j11 = p.a_HH * H_star + lam_H / H_star
    j22 = p.a_CC * C_star + lam_C / C_star
    det_neg_J = j11 * j22 - p.a_HC * p.a_CH * H_star * C_star
    num = j22 * (dlam_H - p.k_H * H_star) - p.a_HC * H_star * (dlam_C - p.k_C * C_star)
    return float(num / det_neg_J)


@dataclass
class ODEResult:
    status: SolverStatus
    t: np.ndarray
    H: np.ndarray
    C: np.ndarray
    H_end: float
    C_end: float
    H_time_avg: float
    H_time_avg_quad_err: float
    max_rhs_end: float
    message: str


def simulate_m0(
    p: M0Params,
    h: float,
    t_horizon: float = 200.0,
    n_points: int = 201,
    method: str = "Radau",
    rtol: float = 1e-9,
    atol: float = 1e-11,
    eq_derivative_tol: float = 1e-6,
    y0: tuple[float, float] | None = None,
) -> ODEResult:
    """Integrate M0 ODE with explicit status classification and finite-time quadrature error estimate."""
    if not isinstance(h, (int, float)) or not math.isfinite(float(h)) or not (0.0 <= h <= 1.0):
        raise ValueError(f"h={h!r} must be a finite number in [0, 1].")
    if t_horizon <= 0.0 or not math.isfinite(t_horizon):
        raise ValueError(f"t_horizon={t_horizon!r} must be finite and positive.")
    # Ensure odd n_points >= 5 so half-grid Richardson quadrature error estimate is well-defined
    if n_points < 5:
        n_points = 5
    if n_points % 2 == 0:
        n_points += 1

    init = np.array([p.H0, p.C0] if y0 is None else list(y0), dtype=float)
    if np.any(~np.isfinite(init)) or np.any(init < 0.0):
        raise ValueError(f"Initial condition y0={init} must be finite and nonnegative.")
    t_eval = np.linspace(0.0, t_horizon, n_points)
    try:
        sol = solve_ivp(
            fun=lambda t, y: m0_rhs(t, y, p, h),
            t_span=(0.0, t_horizon),
            y0=init,
            method=method,
            t_eval=t_eval,
            rtol=rtol,
            atol=atol,
        )
    except Exception as exc:
        return ODEResult(
            status="FAILED",
            t=t_eval,
            H=np.full_like(t_eval, np.nan),
            C=np.full_like(t_eval, np.nan),
            H_end=float("nan"),
            C_end=float("nan"),
            H_time_avg=float("nan"),
            H_time_avg_quad_err=float("nan"),
            max_rhs_end=float("nan"),
            message=f"Solver exception: {exc}",
        )

    if not sol.success or sol.y.shape[1] != len(t_eval):
        return ODEResult(
            status="FAILED",
            t=t_eval,
            H=np.full_like(t_eval, np.nan),
            C=np.full_like(t_eval, np.nan),
            H_end=float("nan"),
            C_end=float("nan"),
            H_time_avg=float("nan"),
            H_time_avg_quad_err=float("nan"),
            max_rhs_end=float("nan"),
            message=f"Solver unsuccessful: {sol.message}",
        )

    H = np.maximum(0.0, sol.y[0])
    C = np.maximum(0.0, sol.y[1])
    rhs_end = m0_rhs(t_horizon, np.array([H[-1], C[-1]]), p, h)
    max_rhs = float(np.max(np.abs(rhs_end)))
    status: SolverStatus = "CONVERGED" if max_rhs <= eq_derivative_tol else "NONCONVERGED"
    h_avg_fine = float(np.trapezoid(H, t_eval) / t_horizon)
    h_avg_coarse = float(np.trapezoid(H[::2], t_eval[::2]) / t_horizon)
    quad_err = abs(h_avg_fine - h_avg_coarse) / 3.0  # Richardson O(dt^2) estimate
    return ODEResult(
        status=status,
        t=t_eval,
        H=H,
        C=C,
        H_end=float(H[-1]),
        C_end=float(C[-1]),
        H_time_avg=h_avg_fine,
        H_time_avg_quad_err=quad_err,
        max_rhs_end=max_rhs,
        message=sol.message,
    )


@dataclass(frozen=True)
class M1ExposureParams:
    c_touch: float
    area_contact: float
    transfer_eff: float
    k_dose: float
    r_host: float


@dataclass(frozen=True)
class M1Result:
    h: float
    surface_H_avg: float
    viable_intake_E: float
    acquisition_prob: float
    quad_err_H_avg: float
    solver_status: SolverStatus


def evaluate_m1_exposure(
    p: M0Params,
    m1: M1ExposureParams,
    h: float,
    t_horizon: float = 24.0,
    **solver_kwargs: Any,
) -> M1Result:
    """Couple finite-time surface trajectory H_s(t; h) to contact-weighted intake E and host acquisition P_acq.

    Note: Finite-time exposure integral E does NOT require equilibrium convergence at T=24h;
    solver_status records whether equilibrium was reached by T while quad_err_H_avg bounds integration error.
    """
    sim = simulate_m0(p, h, t_horizon=t_horizon, **solver_kwargs)
    if sim.status == "FAILED":
        return M1Result(
            h=h,
            surface_H_avg=float("nan"),
            viable_intake_E=float("nan"),
            acquisition_prob=float("nan"),
            quad_err_H_avg=float("nan"),
            solver_status="FAILED",
        )
    integral_H = sim.H_time_avg * t_horizon
    E = m1.c_touch * m1.area_contact * m1.transfer_eff * integral_H
    p_acq = 1.0 - float(np.exp(-(m1.k_dose / (1.0 + m1.r_host)) * E))
    return M1Result(
        h=h,
        surface_H_avg=sim.H_time_avg,
        viable_intake_E=E,
        acquisition_prob=p_acq,
        quad_err_H_avg=sim.H_time_avg_quad_err,
        solver_status=sim.status,
    )


@dataclass(frozen=True)
class M2BioParams:
    r_B: float
    m_B0: float
    k_B: float
    a_BB: float
    a_HB: float
    a_CB: float
    a_BH: float
    a_BC: float
    lambda_B: float
    B0: float


def simulate_m2_bioaugmentation(
    p: M0Params,
    bio: M2BioParams,
    h: float,
    t_horizon: float = 200.0,
    n_points: int = 201,
    rtol: float = 1e-9,
    atol: float = 1e-11,
    eq_derivative_tol: float = 1e-6,
) -> dict[str, Any]:
    """3-state ODE (H, C, B) for optional conceptual bioaugmentation sensitivity only."""
    if not (0.0 <= h <= 1.0):
        raise ValueError(f"h={h} outside [0, 1].")

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        H = max(0.0, float(y[0]))
        C = max(0.0, float(y[1]))
        B = max(0.0, float(y[2]))
        dH = H * (p.rho_H(h) - p.a_HH * H - p.a_HC * C - bio.a_HB * B) + p.lam_H(h)
        dC = C * (p.rho_C(h) - p.a_CC * C - p.a_CH * H - bio.a_CB * B) + p.lam_C(h)
        dB = B * (bio.r_B - (bio.m_B0 + bio.k_B * h) - bio.a_BB * B - bio.a_BH * H - bio.a_BC * C) + bio.lambda_B
        return np.array([dH, dC, dB], dtype=float)

    t_eval = np.linspace(0.0, t_horizon, n_points)
    sol = solve_ivp(rhs, (0.0, t_horizon), np.array([p.H0, p.C0, bio.B0], dtype=float), method="Radau", t_eval=t_eval, rtol=rtol, atol=atol)
    if not sol.success:
        return {"status": "FAILED", "H_end": float("nan"), "C_end": float("nan"), "B_end": float("nan")}
    H = np.maximum(0.0, sol.y[0])
    C = np.maximum(0.0, sol.y[1])
    B = np.maximum(0.0, sol.y[2])
    max_rhs = float(np.max(np.abs(rhs(t_horizon, np.array([H[-1], C[-1], B[-1]])))))
    status = "CONVERGED" if max_rhs <= eq_derivative_tol else "NONCONVERGED"
    return {
        "status": status,
        "H_end": float(H[-1]),
        "C_end": float(C[-1]),
        "B_end": float(B[-1]),
        "H_time_avg": float(np.trapezoid(H, t_eval) / t_horizon),
        "max_rhs_end": max_rhs,
    }
