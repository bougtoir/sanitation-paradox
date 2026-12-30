#!/usr/bin/env python3
"""Single-command executable reproduction & verification entrypoint for Phase 1.6.

Executes:
1. Full pytest suite (Phase 0 / 0.5 / 1 / 1.5 / 1.6)
2. Section 1: Full 51x51 dual-solver pulsed closure (RK45 + DOP853) + 3rd-level audit (DOP853 1e-13 + Radau)
3. Section 2: 801x801 policy envelope, deterministic NPZ array export, and boundary qualification
4. Executable manifest & canonical array hash verification (`scripts/verify_phase1_6.py`)

Exits nonzero if ANY test, regeneration step, or hash/invariant check fails.
Note: Live literature API verification (`scripts/05_phase1_6_verify_all_references.py`) requires network access
and is archived separately under `references/raw/phase1_6/`; offline reproduction does not claim live literature replay.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "results" / "phase1_6" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


def run_step(label: str, cmd: list[str], log_name: str) -> None:
    t0 = time.perf_counter()
    print(f"\n=== [{label}] {' '.join(cmd)} ===", flush=True)
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    log_path = LOG_DIR / log_name
    log_path.write_text(
        f"$ {' '.join(cmd)}\nexit_code={proc.returncode} elapsed_sec={dt:.2f}\n\n--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n",
        encoding="utf-8",
    )
    if proc.stdout:
        print(proc.stdout, end="", flush=True)
    if proc.stderr:
        print(proc.stderr, end="", file=sys.stderr, flush=True)
    if proc.returncode != 0:
        raise SystemExit(f"Step failed ({proc.returncode}): {label} (see {log_path})")


def main() -> None:
    py = sys.executable
    run_step("Tests (All Phases 0..1.6)", [py, "-m", "pytest", "-v"], "pytest_phase1_6.log")
    run_step("Section 1: Pulsed Numerical Closure", [py, "scripts/run_phase1_6_sec1_pulsed_closure.py"], "sec1_pulsed_closure.log")
    run_step("Section 2: Policy Envelope & 801x801 Arrays", [py, "scripts/run_phase1_6_sec2_policy_envelope.py"], "sec2_policy_envelope.log")
    run_step("Executable Manifest & Semantic Hash Verifier", [py, "scripts/verify_phase1_6.py"], "verify_phase1_6.log")
    print("\nALL PHASE 1.6 REPRODUCTION AND VERIFICATION STEPS PASSED.")


if __name__ == "__main__":
    main()
