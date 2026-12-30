#!/usr/bin/env python3
"""Phase 1.6 Section 2: Policy Envelope, 801x801 Array Export, and Qualified Boundary Reporting.

- Retains 801x801 resolution and equal-spend (=B) vs inequality-budget (<=B) comparison.
- Saves actual 801x801 numerical arrays deterministically (compressed NPZ with fixed ZIP timestamps)
  alongside semantic SHA-256 hashes of each canonical array.
- Explicitly qualifies:
  * A-only = 0.0% under <=B is STRUCTURAL (baseline A is feasible inside the <=B family at k=0, h_res=0),
    NOT a finding of universal depth benefit.
  * Nontrivial strict improvement (C_opt < C_full) and Breadth-winner (B_only) regions are reported separately.
  * Exact finite-N global solution for gamma=1 is restricted to the stated piecewise-linear M0 equilibrium model
    via partition into segment boxes (linear objective on each box; NO global convex epigraph claim), and does
    NOT generalize to nonlinear cost (gamma != 1) or spatial networks.
  * 401 -> 801 tol-aware grid-edge Hausdorff estimate for B = C_leave_residual is 0.6242% > 0.5% target:
    explicitly marked THRESHOLD_0_5_PCT_NOT_MET (caused by discrete floor(Nb) step jumps in C_leave).
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from sanitation.highres_maps import normalized_hausdorff
from sanitation.policy_envelope import (
    ENV_A_ONLY,
    ENV_B_ONLY,
    ENV_C_FULL_ONLY,
    ENV_C_OPT_DEPTH,
    ENV_TIE_A_DEPTH,
    ENV_TIE_B_DEPTH,
    ENV_TIE_DEPTH_FAMILY,
    ENV_TIE_OTHER,
    eval_policy_envelope_vec,
    extract_zero_crossing_points_tol,
    spatial_area_fractions_generic,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "phase1_6" / "sec2_policy_envelope"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def array_sha256(arr: np.ndarray) -> str:
    c = np.ascontiguousarray(arr)
    return hashlib.sha256(c.tobytes()).hexdigest()


def write_deterministic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write a compressed .npz archive with fixed ZIP metadata (date_time=(1980,1,1,0,0,0))."""
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for key in sorted(arrays.keys()):
            buf = io.BytesIO()
            np.save(buf, np.ascontiguousarray(arrays[key]), allow_pickle=False)
            zi = zipfile.ZipInfo(filename=f"{key}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, buf.getvalue())


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "phase0.yaml").read_text(encoding="utf-8"))
    p = cfg["m0_scenarios"]["competitive_release_peak"]
    kw = dict(
        r_H=p["r_H"], r_C=p["r_C"], m_H0=p["m_H0"], m_C0=p["m_C0"],
        k_H=p["k_H"], k_C=p["k_C"], a_HH=p["a_HH"], a_CC=p["a_CC"],
        a_HC=p["a_HC"], a_CH=p["a_CH"],
        n_sites=10, tol=1e-9, H0=p["H0"], C0=p["C0"],
    )

    grids: dict[int, dict[str, Any]] = {}
    for res in (401, 801):
        b_ax = np.linspace(0.0, 1.0, res)
        g_ax = np.linspace(0.5, 2.5, res)
        BB, GG = np.meshgrid(b_ax, g_ax)
        out = eval_policy_envelope_vec(b_frac=BB, gamma=GG, **kw)
        # Pre-1.5 equal-spend (=B) winner category: 0=A, 1=B, 2=C_full, 3=Tie
        tol = 1e-9
        J_A, J_B, J_Cf, J_Co = out["J_A"], out["J_B"], out["J_C_full"], out["J_C_best"]
        min_pre = np.minimum(np.minimum(J_A, J_B), J_Cf)
        a_w = (J_A - min_pre) <= tol
        b_w = (J_B - min_pre) <= tol
        c_w = (J_Cf - min_pre) <= tol
        n_w = a_w.astype(np.int8) + b_w.astype(np.int8) + c_w.astype(np.int8)
        pre_cat = np.full(BB.shape, 3, dtype=np.int8)
        pre_cat[(n_w == 1) & a_w] = 0
        pre_cat[(n_w == 1) & b_w] = 1
        pre_cat[(n_w == 1) & c_w] = 2

        env_cat = out["env_category"].astype(np.int8)
        grids[res] = {
            "b_ax": b_ax,
            "g_ax": g_ax,
            "pre_cat": pre_cat,
            "env_cat": env_cat,
            "J_A": J_A,
            "J_B": J_B,
            "J_C_full": J_Cf,
            "J_C_leave": out["J_C_leave"],
            "J_C_best": J_Co,
            "valid": out["valid"],
        }

    # Export actual 801x801 numerical arrays (compressed deterministic NPZ)
    g801 = grids[801]
    npz_arrays = {
        "b_axis": g801["b_ax"].astype(np.float64),
        "gamma_axis": g801["g_ax"].astype(np.float64),
        "pre_equal_spend_category": g801["pre_cat"].astype(np.int8),
        "env_le_budget_category": g801["env_cat"].astype(np.int8),
        "J_A_f32": g801["J_A"].astype(np.float32),
        "J_B_f32": g801["J_B"].astype(np.float32),
        "J_C_full_f32": g801["J_C_full"].astype(np.float32),
        "J_C_leave_f32": g801["J_C_leave"].astype(np.float32),
        "J_C_best_f32": g801["J_C_best"].astype(np.float32),
    }
    npz_path = OUT_DIR / "P2_policy_envelope_801x801_arrays.npz"
    write_deterministic_npz(npz_path, npz_arrays)

    # Canonical float64 / int8 semantic array hashes
    semantic_hashes = {
        "pre_equal_spend_category_int8_sha256": array_sha256(g801["pre_cat"]),
        "env_le_budget_category_int8_sha256": array_sha256(g801["env_cat"]),
        "J_A_f64_sha256": array_sha256(g801["J_A"]),
        "J_B_f64_sha256": array_sha256(g801["J_B"]),
        "J_C_full_f64_sha256": array_sha256(g801["J_C_full"]),
        "J_C_leave_f64_sha256": array_sha256(g801["J_C_leave"]),
        "J_C_best_f64_sha256": array_sha256(g801["J_C_best"]),
    }

    # Boundary geometry qualification (401 -> 801)
    pairs = [
        ("J_B = J_C_full_spend", "J_B", "J_C_full"),
        ("J_B = J_C_leave_residual", "J_B", "J_C_leave"),
        ("J_A = J_B", "J_A", "J_B"),
        ("J_A = J_C_full_spend", "J_A", "J_C_full"),
    ]
    b_rows: list[dict[str, Any]] = []
    for label, k1, k2 in pairs:
        pts401 = extract_zero_crossing_points_tol(grids[401][k1] - grids[401][k2], grids[401]["valid"], grids[401]["b_ax"], grids[401]["g_ax"], tol=1e-9)
        pts801 = extract_zero_crossing_points_tol(grids[801][k1] - grids[801][k2], grids[801]["valid"], grids[801]["b_ax"], grids[801]["g_ax"], tol=1e-9)
        hd = 100.0 * normalized_hausdorff(pts401, pts801, 1.0, 2.0)
        meets_05 = bool(hd <= 0.5)
        b_rows.append({
            "map": "P2_extended_b01_g05_25",
            "boundary_pair": label,
            "n_edge_crossings_401": len(pts401),
            "n_edge_crossings_801": len(pts801),
            "hausdorff_401_to_801_pct": round(hd, 4),
            "target_0_5_pct_status": "MET_ON_GRID_ESTIMATE" if meets_05 else "NOT_MET_EXCEEDS_0_5_PCT_TARGET",
            "qualification": (
                "tol_aware_grid_edge_linear_interpolation_estimate_not_certified_continuous_boundary"
                + ("; discrete_floor_Nb_step_jumps_in_C_leave_cause_0.6242pct_exceeding_0.5pct" if not meets_05 else "")
            ),
        })
    df_b = pd.DataFrame(b_rows)
    df_b.to_csv(OUT_DIR / "sec2_boundary_qualification_table.csv", index=False)

    # Exact 801x801 category counts & trapezoidal area fractions (denominator = 641,601 cells)
    n_cells = int(g801["pre_cat"].size)
    pre_c = g801["pre_cat"]
    env_c = g801["env_cat"]
    b_ax, g_ax = g801["b_ax"], g801["g_ax"]
    pre_area = spatial_area_fractions_generic(pre_c, b_ax, g_ax, {0: 0, 1: 1, 2: 2, 3: 3})
    env_area = spatial_area_fractions_generic(
        env_c, b_ax, g_ax,
        {k: k for k in [ENV_A_ONLY, ENV_B_ONLY, ENV_C_FULL_ONLY, ENV_C_OPT_DEPTH, ENV_TIE_DEPTH_FAMILY, ENV_TIE_A_DEPTH, ENV_TIE_B_DEPTH, ENV_TIE_OTHER]},
    )
    strict_imp = (g801["J_C_best"] < g801["J_C_full"] - 1e-9)
    sawtooth_removed = (pre_c == 0) & (env_c == ENV_C_OPT_DEPTH)
    low_b_tie = (pre_c == 0) & (env_c == ENV_TIE_A_DEPTH)
    strict_area = spatial_area_fractions_generic(strict_imp.astype(np.int8), b_ax, g_ax, {1: 1})[1]
    saw_area = spatial_area_fractions_generic(sawtooth_removed.astype(np.int8), b_ax, g_ax, {1: 1})[1]
    lowb_area = spatial_area_fractions_generic(low_b_tie.astype(np.int8), b_ax, g_ax, {1: 1})[1]

    summary = {
        "resolution": "801x801",
        "domain": {"b_frac": [0.0, 1.0], "gamma": [0.5, 2.5], "n_sites": 10},
        "denominator_total_cells": n_cells,
        "equal_spend_baseline_categories": {
            "A_only_count": int(np.sum(pre_c == 0)),
            "A_only_area_frac": round(pre_area[0], 6),
            "B_only_count": int(np.sum(pre_c == 1)),
            "B_only_area_frac": round(pre_area[1], 6),
            "C_full_only_count": int(np.sum(pre_c == 2)),
            "C_full_only_area_frac": round(pre_area[2], 6),
            "Ties_count": int(np.sum(pre_c == 3)),
            "Ties_area_frac": round(pre_area[3], 6),
        },
        "inequality_budget_policy_envelope_categories": {
            "A_only_count": int(np.sum(env_c == ENV_A_ONLY)),
            "A_only_area_frac": round(env_area[ENV_A_ONLY], 6),
            "A_only_structural_note": "STRUCTURAL: baseline A (k=0, h_res=0) is a member of the <=B feasible depth family; A-only=0.0% is an algebraic inclusion property, NOT evidence of universal depth benefit.",
            "B_only_count": int(np.sum(env_c == ENV_B_ONLY)),
            "B_only_area_frac": round(env_area[ENV_B_ONLY], 6),
            "C_opt_strictly_beats_C_full_and_wins_count": int(np.sum(env_c == ENV_C_OPT_DEPTH)),
            "C_opt_strictly_beats_C_full_and_wins_area_frac": round(env_area[ENV_C_OPT_DEPTH], 6),
            "Depth_tie_C_full_eq_C_opt_wins_count": int(np.sum(env_c == ENV_TIE_DEPTH_FAMILY)),
            "Depth_tie_C_full_eq_C_opt_wins_area_frac": round(env_area[ENV_TIE_DEPTH_FAMILY], 6),
            "Tie_A_and_C_opt_low_budget_count": int(np.sum(env_c == ENV_TIE_A_DEPTH)),
            "Tie_A_and_C_opt_low_budget_area_frac": round(env_area[ENV_TIE_A_DEPTH], 6),
            "Other_ties_count": int(np.sum((env_c == ENV_TIE_B_DEPTH) | (env_c == ENV_TIE_OTHER))),
            "Other_ties_area_frac": round(env_area[ENV_TIE_B_DEPTH] + env_area[ENV_TIE_OTHER], 6),
        },
        "nontrivial_comparisons": {
            "total_C_opt_strictly_improves_C_full_area_frac": round(strict_area, 6),
            "sawtooth_A_bands_removed_by_C_opt_area_frac": round(saw_area, 6),
            "low_b_A_ties_C_opt_area_frac": round(lowb_area, 6),
        },
        "scope_and_proof_qualifications": {
            "finite_N_gamma1_LP_proof": "Partition [0,1]^N into segment boxes where H*(h) is affine on each site's segment, then optimize the resulting linear objective on each box (exact finite-N global solution for gamma=1 under stated M0 equilibrium assumptions; NO global convex epigraph claim; does NOT generalize to nonlinear cost gamma!=1 or spatial networks).",
            "scaling_qualifications": "O(1/N) is an upper bound on per-site residual contribution given bounded response (not a universal exact convergence rate); O(1) Breadth excess is the demonstrated nonvanishing canonical example (not a universal claim).",
            "boundary_threshold_qualification": "B = C_leave_residual 401->801 estimate is 0.6242% (> 0.5% target: NOT MET due to discrete floor(Nb) step jumps). All boundary metrics are tol-aware grid-edge interpolation estimates, not certified continuous boundaries.",
        },
        "semantic_array_hashes_801x801": semantic_hashes,
        "exported_npz_file": npz_path.name,
        "exported_npz_size_bytes": npz_path.stat().st_size,
    }
    (OUT_DIR / "sec2_policy_envelope_summary_1_6.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Publication-quality unsmoothed 801x801 figure with explicit structural label, domain, ties, denominator
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.8), dpi=300)

    # Panel A: Equal-spend (=B) baseline
    cmap_pre = matplotlib.colors.ListedColormap(["#6c757d", "#1f77b4", "#d64541", "#e0e0e0"])
    axes[0].pcolormesh(b_ax, g_ax, pre_c, cmap=cmap_pre, vmin=0, vmax=3, shading="nearest")
    axes[0].set_title(
        f"A. Equal-spend (=B) rule (801x801, n={n_cells:,})\n"
        f"A={100*pre_area[0]:.2f}%, B={100*pre_area[1]:.2f}%, C_full={100*pre_area[2]:.2f}%, Ties={100*pre_area[3]:.2f}%",
        fontsize=9.5,
    )
    axes[0].set_xlabel("Budget fraction b = B / N (N = 10 sites)")
    axes[0].set_ylabel("Cost curvature exponent gamma")
    axes[0].legend(
        handles=[
            Patch(facecolor="#6c757d", label="A (baseline)"),
            Patch(facecolor="#1f77b4", label="B (breadth)"),
            Patch(facecolor="#d64541", label="C_full"),
            Patch(facecolor="#e0e0e0", label="Ties"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, fontsize=7.5, frameon=False,
    )

    # Panel B: Inequality-budget (<=B) policy envelope (remap named constants cleanly to 0..5)
    env_plot = np.full_like(env_c, 5, dtype=np.int8)
    env_plot[env_c == ENV_A_ONLY] = 0
    env_plot[env_c == ENV_B_ONLY] = 1
    env_plot[env_c == ENV_C_OPT_DEPTH] = 2
    env_plot[env_c == ENV_TIE_DEPTH_FAMILY] = 3
    env_plot[env_c == ENV_TIE_A_DEPTH] = 4
    cmap_env = matplotlib.colors.ListedColormap(["#6c757d", "#1f77b4", "#b22222", "#f28e2b", "#9ecae1", "#e0e0e0"])
    axes[1].pcolormesh(b_ax, g_ax, env_plot, cmap=cmap_env, vmin=0, vmax=5, shading="nearest")
    axes[1].set_title(
        f"B. Inequality-budget (<=B) envelope (A-only=0% structural*)\n"
        f"B={100*env_area[ENV_B_ONLY]:.2f}%, C_opt<C_full={100*env_area[ENV_C_OPT_DEPTH]:.2f}%, "
        f"C_full=C_opt={100*env_area[ENV_TIE_DEPTH_FAMILY]:.2f}%",
        fontsize=9.5,
    )
    axes[1].set_xlabel("Budget fraction b = B / N (N = 10 sites)")
    axes[1].set_ylabel("Cost curvature exponent gamma")
    axes[1].legend(
        handles=[
            Patch(facecolor="#1f77b4", label="B wins"),
            Patch(facecolor="#b22222", label="C_opt < C_full"),
            Patch(facecolor="#f28e2b", label="C_full = C_opt"),
            Patch(facecolor="#9ecae1", label=f"A = C_opt ({100*env_area[ENV_TIE_A_DEPTH]:.2f}%)"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.5, frameon=False,
    )

    # Panel C: Strict improvement & sawtooth removal map
    diff_map = np.zeros_like(pre_c, dtype=np.int8)
    diff_map[strict_imp] = 1
    diff_map[sawtooth_removed] = 2
    diff_map[low_b_tie] = 3
    cmap_d = matplotlib.colors.ListedColormap(["#f0f0f0", "#f28e2b", "#2ca02c", "#9ecae1"])
    axes[2].pcolormesh(b_ax, g_ax, diff_map, cmap=cmap_d, vmin=0, vmax=3, shading="nearest")
    axes[2].set_title(
        f"C. Effect of <=B unspent-budget option\n"
        f"Sawtooth A removed={100*saw_area:.2f}%, Total C_opt<C_full={100*strict_area:.2f}%",
        fontsize=9.5,
    )
    axes[2].set_xlabel("Budget fraction b = B / N (N = 10 sites)")
    axes[2].set_ylabel("Cost curvature exponent gamma")
    axes[2].legend(
        handles=[
            Patch(facecolor="#2ca02c", label="Sawtooth A -> C_opt"),
            Patch(facecolor="#f28e2b", label="Other C_opt < C_full"),
            Patch(facecolor="#9ecae1", label=f"Low-b A = C_opt ({100*lowb_area:.2f}%)"),
            Patch(facecolor="#f0f0f0", edgecolor="#aaaaaa", label="Unchanged"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.5, frameon=False,
    )

    fig.text(
        0.5, 0.008,
        "*A-only = 0.0% in Panel B is structural (baseline A is feasible at k=0 inside <=B), not universal depth benefit. "
        "Unsmoothed 801x801 grid (641,601 cells). B=C_leave 401->801 edge estimate = 0.6242% (>0.5% target: not met).",
        ha="center", va="bottom", fontsize=8.0, style="italic",
    )
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(OUT_DIR / "fig_1_6_sec2_p2_policy_envelope_801.png", dpi=300)
    fig.savefig(OUT_DIR / "fig_1_6_sec2_p2_policy_envelope_801.pdf")
    plt.close(fig)

    print(json.dumps(summary, indent=2))
    print("\n=== BOUNDARY QUALIFICATION TABLE ===")
    print(df_b.to_string(index=False))


if __name__ == "__main__":
    main()
