"""Phase 1.6 bounded-closure unit tests (pulsed multi-solver parity, empirical classification, deterministic NPZ)."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import yaml

from sanitation.ecology import M0Params
from sanitation.pulsed import simulate_pulsed_m0_integrated
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_phase1_6_sec1_pulsed_closure import classify_empirical
from run_phase1_6_sec2_policy_envelope import write_deterministic_npz


def _base_params() -> M0Params:
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "phase0.yaml").read_text(encoding="utf-8"))
    return M0Params(**cfg["m0_scenarios"]["competitive_release_peak"])


def test_pulsed_small_state_dop853_vs_radau_parity() -> None:
    """Verify extreme small-state cell (u=0.84, tau=48) agrees across DOP853 and Radau within 1e-6."""
    p = _base_params()
    r_d12 = simulate_pulsed_m0_integrated(p, u=0.84, tau=48.0, t_horizon=144.0, rtol=1e-12, atol=1e-15, method="DOP853")
    r_rad = simulate_pulsed_m0_integrated(p, u=0.84, tau=48.0, t_horizon=144.0, rtol=1e-11, atol=1e-14, method="Radau")
    assert r_d12.finite_horizon_valid and r_rad.finite_horizon_valid
    assert abs(r_d12.H_time_avg - r_rad.H_time_avg) < 1e-6
    assert r_d12.min_post_H < 1e-9


def test_pulsed_u_zero_exact_identity_dop853() -> None:
    """Verify u=0 yields exact identity across tau values under DOP853 (zero false positives)."""
    p = _base_params()
    ref = simulate_pulsed_m0_integrated(p, u=0.0, tau=144.0, t_horizon=144.0, rtol=1e-12, atol=1e-15, method="DOP853")
    for tau in (4.0, 12.0, 24.0, 48.0):
        r = simulate_pulsed_m0_integrated(p, u=0.0, tau=tau, t_horizon=144.0, rtol=1e-12, atol=1e-15, method="DOP853")
        assert abs(r.H_time_avg - ref.H_time_avg) < 1e-12
        assert classify_empirical(0.0, r.H_time_avg - ref.H_time_avg, 1e-12, r.finite_horizon_valid) == "TIE_ZERO"


def test_classify_empirical_unresolved_and_failed_never_silent() -> None:
    """Verify UNRESOLVED and FAILED states are never silently coerced to positive or negative."""
    assert classify_empirical(0.5, float("nan"), 1e-9, False) == "FAILED"
    assert classify_empirical(0.5, 1e-5, 1e-4, True) == "UNRESOLVED"
    assert classify_empirical(0.5, -1e-5, 1e-4, True) == "UNRESOLVED"
    assert classify_empirical(0.5, 1e-2, 1e-6, True) == "CLEAR_POSITIVE"
    assert classify_empirical(0.5, -1e-2, 1e-6, True) == "CLEAR_NEGATIVE"


def test_deterministic_npz_byte_identity(tmp_path: Path) -> None:
    """Verify deterministic NPZ writer yields identical SHA-256 across repeated writes."""
    arrs = {"a": np.arange(16, dtype=np.int8), "b": np.linspace(0.0, 1.0, 16, dtype=np.float32)}
    p1 = tmp_path / "m1.npz"
    p2 = tmp_path / "m2.npz"
    write_deterministic_npz(p1, arrs)
    write_deterministic_npz(p2, arrs)
    assert hashlib.sha256(p1.read_bytes()).hexdigest() == hashlib.sha256(p2.read_bytes()).hexdigest()
