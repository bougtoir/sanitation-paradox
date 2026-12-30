"""Gate 1C: Discrete periodic pulsed cleaning impulsive ODE model and continuous-limit bridge.

Explicitly models:
- Monotone survival fractions S_i = exp(-d_i) = 10^(-LR_i) with documented ln <-> log10 conversion.
- Regrowth, competition, and baseline immigration between pulse events t_m = m * tau.
- Pre-pulse, post-pulse, time-integrated, and phase-dependent contact-weighted viable burden.
- Separate operational cost accounting (fixed setup cost per pulse + variable intensity cost).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp

from sanitation.ecology import M0Params

LN10 = math.log(10.0)


def log10_reduction_to_survival(lr_log10: float) -> float:
    """Convert log10 reduction (>= 0) to survival fraction S = 10^(-LR) = exp(-LR * ln 10)."""
    if not (math.isfinite(lr_log10) and lr_log10 >= 0.0):
        raise ValueError(f"log10 reduction must be finite and >= 0, got {lr_log10}")
    return float(10.0 ** (-lr_log10))


def natural_dose_to_log10(d_nat: float) -> float:
    """Convert natural-log removal dose d = k * u * tau to log10 reduction LR = d / ln(10)."""
    if not (math.isfinite(d_nat) and d_nat >= 0.0):
        raise ValueError(f"natural dose must be finite and >= 0, got {d_nat}")
    return float(d_nat / LN10)


def pulse_schedule_cost(
    u: float,
    tau: float,
    t_horizon: float,
    c_setup: float = 0.0,
    c_var: float = 1.0,
    gamma: float = 1.0,
) -> float:
    """Explicit operational cost over horizon T for periodic pulses of intensity u every tau hours.

    When c_setup = 0, c_var = 1/T, gamma = 1, reduces to continuous linear cost u.
    With c_setup > 0, higher-frequency (smaller tau) schedules incur proportionally higher setup/labor cost.
    """
    if u < -1e-12 or u > 1.0 + 1e-12 or tau <= 0.0 or t_horizon <= 0.0:
        raise ValueError("Invalid pulse schedule parameters.")
    u_c = max(0.0, min(1.0, float(u)))
    if u_c <= 1e-12:
        return 0.0
    n_pulses = int(math.floor(t_horizon / tau + 1e-12))
    return float(n_pulses * (c_setup + c_var * ((u_c * tau) ** gamma)))


@dataclass(frozen=True)
class PulsedResult:
    u: float
    tau: float
    t_horizon: float
    n_pulses: int
    lr_H_per_pulse_log10: float
    lr_C_per_pulse_log10: float
    H_time_avg: float
    H_contact_weighted_avg: float
    H_pre_pulse_last: float
    H_post_pulse_last: float
    C_pre_pulse_last: float
    periodic_diff_H: float
    quad_err_H: float
    status: str


def simulate_pulsed_m0(
    p: M0Params,
    u: float,
    tau: float,
    t_horizon: float = 120.0,
    n_substeps_per_interval: int = 25,
    contact_weight_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> PulsedResult:
    """Integrate impulsive periodic cleaning ODE over [0, t_horizon] with pulses at t_m = m * tau."""
    if not (math.isfinite(u) and -1e-12 <= u <= 1.0 + 1e-12):
        raise ValueError(f"Pulse intensity u={u} outside [0, 1].")
    if not (math.isfinite(tau) and tau > 0.0 and math.isfinite(t_horizon) and t_horizon > 0.0):
        raise ValueError("tau and t_horizon must be finite and positive.")
    u_c = max(0.0, min(1.0, float(u)))

    # Ensure odd substeps >= 5 for Richardson trapezoidal error estimate
    n_sub = max(5, int(n_substeps_per_interval))
    if n_sub % 2 == 0:
        n_sub += 1

    # Matched cumulative natural-log removal per pulse: d_i = k_i * u * tau
    d_H = p.k_H * u_c * tau
    d_C = p.k_C * u_c * tau
    lr_H = natural_dose_to_log10(d_H)
    lr_C = natural_dose_to_log10(d_C)
    S_H = log10_reduction_to_survival(lr_H)
    S_C = log10_reduction_to_survival(lr_C)

    # Baseline continuous dynamics between pulses (h = 0)
    rH0 = p.rho_H(0.0)
    rC0 = p.rho_C(0.0)
    lH0 = p.lam_H(0.0)
    lC0 = p.lam_C(0.0)

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        H = max(0.0, float(y[0]))
        C = max(0.0, float(y[1]))
        dH = H * (rH0 - p.a_HH * H - p.a_HC * C) + lH0
        dC = C * (rC0 - p.a_CC * C - p.a_CH * H) + lC0
        return np.array([dH, dC], dtype=float)

    # Build event times: 0, tau, 2*tau, ..., <= t_horizon
    n_full = int(math.floor(t_horizon / tau + 1e-12))
    times = [m * tau for m in range(n_full + 1)]
    if t_horizon - times[-1] > 1e-9:
        times.append(t_horizon)

    y_cur = np.array([p.H0, p.C0], dtype=float)
    int_H_fine = 0.0
    int_H_coarse = 0.0
    int_wH = 0.0
    int_w = 0.0
    pre_H_hist: list[float] = []
    post_H_last = float(y_cur[0])
    pre_C_last = float(y_cur[1])

    for idx in range(len(times) - 1):
        t0, t1 = times[idx], times[idx + 1]
        t_eval = np.linspace(t0, t1, n_sub)
        sol = solve_ivp(rhs, (t0, t1), y_cur, method="RK45", t_eval=t_eval, rtol=rtol, atol=atol)
        if not sol.success:
            sol = solve_ivp(rhs, (t0, t1), y_cur, method="Radau", t_eval=t_eval, rtol=rtol, atol=atol)
        if not sol.success:
            return PulsedResult(
                u=u_c, tau=tau, t_horizon=t_horizon, n_pulses=n_full,
                lr_H_per_pulse_log10=lr_H, lr_C_per_pulse_log10=lr_C,
                H_time_avg=float("nan"), H_contact_weighted_avg=float("nan"),
                H_pre_pulse_last=float("nan"), H_post_pulse_last=float("nan"),
                C_pre_pulse_last=float("nan"), periodic_diff_H=float("nan"),
                quad_err_H=float("nan"), status="FAILED",
            )
        H_seg = np.maximum(0.0, sol.y[0])
        C_seg = np.maximum(0.0, sol.y[1])
        # Exact invariant axis enforcement when lambda == 0 and initial == 0
        if p.H0 == 0.0 and lH0 == 0.0:
            H_seg[:] = 0.0
        if p.C0 == 0.0 and lC0 == 0.0:
            C_seg[:] = 0.0

        int_H_fine += float(np.trapezoid(H_seg, t_eval))
        int_H_coarse += float(np.trapezoid(H_seg[::2], t_eval[::2]))
        if contact_weight_fn is not None:
            w_seg = np.asarray(contact_weight_fn(t_eval), dtype=float)
            int_wH += float(np.trapezoid(w_seg * H_seg, t_eval))
            int_w += float(np.trapezoid(w_seg, t_eval))
        else:
            int_wH += float(np.trapezoid(H_seg, t_eval))
            int_w += (t1 - t0)

        H_end = float(H_seg[-1])
        C_end = float(C_seg[-1])
        # Apply discrete pulse if t1 is a scheduled pulse multiple
        if idx < n_full:
            pre_H_hist.append(H_end)
            pre_C_last = C_end
            H_post = S_H * H_end
            C_post = S_C * C_end
            post_H_last = H_post
            y_cur = np.array([H_post, C_post], dtype=float)
        else:
            y_cur = np.array([H_end, C_end], dtype=float)

    H_avg = int_H_fine / t_horizon
    H_avg_c = int_H_coarse / t_horizon
    quad_err = abs(H_avg - H_avg_c) / 3.0
    H_wavg = int_wH / int_w if int_w > 0.0 else H_avg
    pdiff = abs(pre_H_hist[-1] - pre_H_hist[-2]) if len(pre_H_hist) >= 2 else 0.0
    status = "PERIODIC_CONVERGED" if pdiff <= 1e-4 else "FINITE_HORIZON_TRANSIENT"

    return PulsedResult(
        u=u_c,
        tau=tau,
        t_horizon=t_horizon,
        n_pulses=n_full,
        lr_H_per_pulse_log10=lr_H,
        lr_C_per_pulse_log10=lr_C,
        H_time_avg=H_avg,
        H_contact_weighted_avg=H_wavg,
        H_pre_pulse_last=pre_H_hist[-1] if pre_H_hist else float(y_cur[0]),
        H_post_pulse_last=post_H_last,
        C_pre_pulse_last=pre_C_last,
        periodic_diff_H=pdiff,
        quad_err_H=quad_err,
        status=status,
    )


@dataclass(frozen=True)
class PulsedResultV2:
    """Phase 1.5 integrated-state impulsive ODE result with exact quadrature & full H/C periodic convergence."""
    u: float
    tau: float
    t_horizon: float
    n_scheduled_pulses: int
    n_effective_pulses: int  # pulses strictly before T (pulse at t=T has zero integral contribution)
    delivered_dose_H: float
    delivered_dose_C: float
    lr_H_per_pulse_log10: float
    lr_C_per_pulse_log10: float
    H_time_avg: float
    H_contact_weighted_avg: float
    H_late_window_avg: float
    H_late_contact_weighted_avg: float
    H_pre_pulse_last: float
    H_post_pulse_last: float
    C_pre_pulse_last: float
    C_post_pulse_last: float
    periodic_rel_diff_HC: float
    n_completed_cycles: int
    finite_horizon_valid: bool
    periodic_status: str  # PERIODIC_CONVERGED | FINITE_HORIZON_TRANSIENT | INSUFFICIENT_CYCLES_FINITE_HORIZON | FAILED
    solver_rtol: float
    solver_atol: float
    solver_method: str = "RK45"
    solver_warning: str = ""
    min_post_H: float = float("nan")
    min_post_C: float = float("nan")


def _rel_diff_pair(a: tuple[float, float], b: tuple[float, float]) -> float:
    dH = abs(a[0] - b[0]) / max(1e-6, abs(a[0]), abs(b[0]))
    dC = abs(a[1] - b[1]) / max(1e-6, abs(a[1]), abs(b[1]))
    return max(dH, dC)


def simulate_pulsed_m0_integrated(
    p: M0Params,
    u: float,
    tau: float,
    t_horizon: float = 144.0,
    contact_weight_scalar: Callable[[float], float] | None = None,
    late_window_start: float = 96.0,
    rtol: float = 1e-9,
    atol: float = 1e-11,
    method: str = "RK45",
) -> PulsedResultV2:
    """Integrate impulsive periodic cleaning ODE with cumulative exposure states inside the adaptive solver.

    State vector y = [H, C, I_H, I_wH, I_w, I_H_late, I_wH_late, I_w_late] where:
    - dI_H/dt = H
    - dI_wH/dt = w(t) * H
    - dI_w/dt = w(t)
    Eliminates coarse trapezoidal quadrature jitter (zero false positives at u=0 across all tau).
    """
    if not (math.isfinite(u) and -1e-12 <= u <= 1.0 + 1e-12):
        raise ValueError(f"Pulse intensity u={u} outside [0, 1].")
    if not (math.isfinite(tau) and tau > 0.0 and math.isfinite(t_horizon) and t_horizon > 0.0):
        raise ValueError("tau and t_horizon must be finite and positive.")
    u_c = max(0.0, min(1.0, float(u)))

    d_H = p.k_H * u_c * tau
    d_C = p.k_C * u_c * tau
    lr_H = natural_dose_to_log10(d_H)
    lr_C = natural_dose_to_log10(d_C)
    S_H = log10_reduction_to_survival(lr_H)
    S_C = log10_reduction_to_survival(lr_C)

    rH0 = p.rho_H(0.0)
    rC0 = p.rho_C(0.0)
    lH0 = p.lam_H(0.0)
    lC0 = p.lam_C(0.0)

    inv_H_zero = (p.H0 == 0.0 and lH0 == 0.0)
    inv_C_zero = (p.C0 == 0.0 and lC0 == 0.0)

    n_full = int(math.floor(t_horizon / tau + 1e-12))
    pulse_times = [m * tau for m in range(1, n_full + 1)]
    n_eff = sum(1 for tm in pulse_times if tm < t_horizon - 1e-12)

    # Breakpoints include pulse times AND late_window_start so the late-window indicator is smooth on every sub-interval
    raw_breaks = [0.0, t_horizon] + pulse_times
    if 0.0 < late_window_start < t_horizon:
        raw_breaks.append(late_window_start)
    # Deduplicate within 1e-12
    raw_breaks.sort()
    breaks: list[float] = [raw_breaks[0]]
    for tb in raw_breaks[1:]:
        if tb - breaks[-1] > 1e-11:
            breaks.append(tb)

    pulse_set = set(round(tm, 9) for tm in pulse_times)

    # For u == 0, there are NO impulses (S_H = S_C = 1.0), so continuous dynamics are identical across all tau.
    # Even when stepping through breaks, adaptive integration of [H, C, I_H, ...] gives machine-precision parity.
    y_cur = np.array([p.H0, p.C0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    pre_hist: list[tuple[float, float]] = []
    post_hist: list[tuple[float, float]] = []
    warn_msgs: list[str] = []
    import warnings as _warnings

    for idx in range(len(breaks) - 1):
        t0, t1 = breaks[idx], breaks[idx + 1]
        in_late = (0.5 * (t0 + t1)) >= late_window_start - 1e-12

        def rhs(t: float, y: np.ndarray, _late: bool = in_late) -> np.ndarray:
            H = 0.0 if inv_H_zero else max(0.0, float(y[0]))
            C = 0.0 if inv_C_zero else max(0.0, float(y[1]))
            dH = 0.0 if inv_H_zero else (H * (rH0 - p.a_HH * H - p.a_HC * C) + lH0)
            dC = 0.0 if inv_C_zero else (C * (rC0 - p.a_CC * C - p.a_CH * H) + lC0)
            w = 1.0 if contact_weight_scalar is None else float(contact_weight_scalar(t))
            wH = w * H
            if _late:
                return np.array([dH, dC, H, wH, w, H, wH, w], dtype=float)
            return np.array([dH, dC, H, wH, w, 0.0, 0.0, 0.0], dtype=float)

        with _warnings.catch_warnings(record=True) as caught:
            _warnings.simplefilter("always")
            sol = solve_ivp(rhs, (t0, t1), y_cur, method=method, rtol=rtol, atol=atol)
            for cw in caught:
                warn_msgs.append(f"{cw.category.__name__}:{cw.message}")
            if not sol.success and method != "Radau":
                warn_msgs.append(f"{method}_failed_fallback_Radau:{sol.message}")
                sol = solve_ivp(rhs, (t0, t1), y_cur, method="Radau", rtol=rtol, atol=atol)
        if not sol.success:
            warn_msgs.append(f"solver_failed:{sol.message}")
            return PulsedResultV2(
                u=u_c, tau=tau, t_horizon=t_horizon,
                n_scheduled_pulses=n_full, n_effective_pulses=n_eff,
                delivered_dose_H=p.k_H * u_c * tau * n_eff,
                delivered_dose_C=p.k_C * u_c * tau * n_eff,
                lr_H_per_pulse_log10=lr_H, lr_C_per_pulse_log10=lr_C,
                H_time_avg=float("nan"), H_contact_weighted_avg=float("nan"),
                H_late_window_avg=float("nan"), H_late_contact_weighted_avg=float("nan"),
                H_pre_pulse_last=float("nan"), H_post_pulse_last=float("nan"),
                C_pre_pulse_last=float("nan"), C_post_pulse_last=float("nan"),
                periodic_rel_diff_HC=float("nan"), n_completed_cycles=0,
                finite_horizon_valid=False, periodic_status="FAILED",
                solver_rtol=rtol, solver_atol=atol,
                solver_method=method, solver_warning="; ".join(warn_msgs),
                min_post_H=float("nan"), min_post_C=float("nan"),
            )
        y_end = sol.y[:, -1].copy()
        y_end[0] = 0.0 if inv_H_zero else max(0.0, float(y_end[0]))
        y_end[1] = 0.0 if inv_C_zero else max(0.0, float(y_end[1]))

        if round(t1, 9) in pulse_set:
            H_pre, C_pre = float(y_end[0]), float(y_end[1])
            pre_hist.append((H_pre, C_pre))
            H_post, C_post = S_H * H_pre, S_C * C_pre
            post_hist.append((H_post, C_post))
            y_end[0] = H_post
            y_end[1] = C_post
        y_cur = y_end

    H_avg = float(y_cur[2]) / t_horizon
    H_wavg = float(y_cur[3]) / float(y_cur[4]) if float(y_cur[4]) > 0.0 else H_avg
    late_dur = max(0.0, t_horizon - late_window_start)
    H_late_avg = float(y_cur[5]) / late_dur if late_dur > 0.0 else H_avg
    H_late_wavg = float(y_cur[6]) / float(y_cur[7]) if float(y_cur[7]) > 0.0 else H_late_avg

    # Periodic convergence requires BOTH H and C pre- and post-pulse sustained across >= 2 completed cycles
    # (i.e., at least 3 recorded pulses so we can check cycles (m-2 -> m-1) AND (m-1 -> m))
    n_completed_cycles = len(pre_hist)
    if n_completed_cycles < 3:
        periodic_rel_diff = float("nan")
        p_status = "INSUFFICIENT_CYCLES_FINITE_HORIZON"
    else:
        d_pre_1 = _rel_diff_pair(pre_hist[-1], pre_hist[-2])
        d_pre_2 = _rel_diff_pair(pre_hist[-2], pre_hist[-3])
        d_post_1 = _rel_diff_pair(post_hist[-1], post_hist[-2])
        d_post_2 = _rel_diff_pair(post_hist[-2], post_hist[-3])
        periodic_rel_diff = max(d_pre_1, d_pre_2, d_post_1, d_post_2)
        p_status = "PERIODIC_CONVERGED" if periodic_rel_diff <= 1e-4 else "FINITE_HORIZON_TRANSIENT"

    return PulsedResultV2(
        u=u_c,
        tau=tau,
        t_horizon=t_horizon,
        n_scheduled_pulses=n_full,
        n_effective_pulses=n_eff,
        delivered_dose_H=p.k_H * u_c * tau * n_eff,
        delivered_dose_C=p.k_C * u_c * tau * n_eff,
        lr_H_per_pulse_log10=lr_H,
        lr_C_per_pulse_log10=lr_C,
        H_time_avg=H_avg,
        H_contact_weighted_avg=H_wavg,
        H_late_window_avg=H_late_avg,
        H_late_contact_weighted_avg=H_late_wavg,
        H_pre_pulse_last=pre_hist[-1][0] if pre_hist else float(y_cur[0]),
        H_post_pulse_last=post_hist[-1][0] if post_hist else float(y_cur[0]),
        C_pre_pulse_last=pre_hist[-1][1] if pre_hist else float(y_cur[1]),
        C_post_pulse_last=post_hist[-1][1] if post_hist else float(y_cur[1]),
        periodic_rel_diff_HC=periodic_rel_diff,
        n_completed_cycles=n_completed_cycles,
        finite_horizon_valid=True,
        periodic_status=p_status,
        solver_rtol=rtol,
        solver_atol=atol,
        solver_method=method,
        solver_warning="; ".join(warn_msgs),
        min_post_H=min(v[0] for v in post_hist) if post_hist else float(p.H0),
        min_post_C=min(v[1] for v in post_hist) if post_hist else float(p.C0),
    )


def classify_pulse_delta(delta: float, err_bound: float, base_tol: float = 1e-6) -> str:
    """Classify pulse delta = H_avg(u, tau) - H_avg(0) with explicit error-band protection."""
    if not (math.isfinite(delta) and math.isfinite(err_bound)):
        return "FAILED"
    thresh = max(base_tol, 5.0 * err_bound)
    if delta > thresh:
        return "CLEAR_POSITIVE"
    if delta < -thresh:
        return "CLEAR_NEGATIVE"
    if err_bound > base_tol and abs(delta) > base_tol:
        return "NUMERICALLY_UNRESOLVED"
    return "TIE_ZERO"

