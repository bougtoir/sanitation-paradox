"""Phase 1.5 Section 1: Finite-budget residual-site sawtooth closure & policy envelope.

Generates:
- 401x401 and 801x801 P2 policy-envelope contrast (predefined A/B/C_full vs budget-optional C_leave/C_best)
- N = 5, 10, 20, 50 per-site scaling line cuts with exact global gamma=1 optimum & exact allocation costs
- Bisected crossover roots per policy version
- Tol-aware grid-edge boundary geometry table (401 -> 801) for B=C_full, B=C_leave, A=B, A=C_full
- Deterministic compressed exports (mtime=0) for ALL FIVE Phase 1 maps + P2 policy envelope with
  both file SHA-256 and decompressed semantic SHA-256.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import numpy as np
import pandas as pd
import yaml

from sanitation.highres_maps import (
    CAT_A,
    CAT_B,
    CAT_C,
    CAT_LABELS,
    bisect_root_1d,
    eval_identical_sites_abc_vec,
    normalized_hausdorff,
    spatial_area_fractions,
)
from sanitation.policy_envelope import (
    ENV_A_ONLY,
    ENV_B_ONLY,
    ENV_C_FULL_ONLY,
    ENV_C_OPT_DEPTH,
    ENV_INVALID,
    ENV_LABELS,
    ENV_TIE_A_DEPTH,
    ENV_TIE_B_DEPTH,
    ENV_TIE_DEPTH_FAMILY,
    ENV_TIE_OTHER,
    eval_policy_envelope_vec,
    exact_global_optimum_gamma1_finite_n,
    extract_zero_crossing_points_tol,
    spatial_area_fractions_generic,
    write_deterministic_gzip_csv,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "phase1_5" / "sec1_policy_envelope"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_canonical() -> dict[str, float]:
    cfg = yaml.safe_load((ROOT / "config" / "phase0.yaml").read_text())
    sc = cfg["m0_scenarios"]["competitive_release_peak"]
    return {
        "r_H": float(sc["r_H"]), "r_C": float(sc["r_C"]),
        "m_H0": float(sc["m_H0"]), "m_C0": float(sc["m_C0"]),
        "k_H": float(sc["k_H"]), "k_C": float(sc["k_C"]),
        "a_HH": float(sc["a_HH"]), "a_CC": float(sc["a_CC"]),
        "a_HC": float(sc["a_HC"]), "a_CH": float(sc["a_CH"]),
        "H0": float(sc["H0"]), "C0": float(sc["C0"]),
    }


def main() -> None:
    canon = load_canonical()
    canon_no_ic = {k: v for k, v in canon.items() if k not in ("H0", "C0")}

    # 1. Exact b=0.14 audit verification & policy comparison table
    audit_rows: list[dict[str, Any]] = []
    for b_test in [0.05, 0.10, 0.14, 0.20, 0.24, 0.30, 0.40, 0.50, 0.80, 0.90, 1.00]:
        ev = eval_policy_envelope_vec(**canon, b_frac=b_test, gamma=1.0, n_sites=10)
        j_glob, c_glob, desc_glob = exact_global_optimum_gamma1_finite_n(**canon_no_ic, B_total=10.0 * b_test, n_sites=10)
        audit_rows.append({
            "b_frac": b_test,
            "B_total": round(10.0 * b_test, 6),
            "J_A": round(float(ev["J_A"]), 10),
            "J_B": round(float(ev["J_B"]), 10),
            "J_C_full": round(float(ev["J_C_full"]), 10),
            "J_C_leave": round(float(ev["J_C_leave"]), 10),
            "J_C_best": round(float(ev["J_C_best"]), 10),
            "J_global_gamma1": round(j_glob, 10),
            "cost_B": round(float(ev["cost_B"]), 10),
            "cost_C_full": round(float(ev["cost_C_full"]), 10),
            "cost_C_leave": round(float(ev["cost_C_leave"]), 10),
            "unspent_C_leave": round(float(ev["unspent_C_leave"]), 10),
            "cost_C_best": round(float(ev["cost_C_best"]), 10),
            "cost_global_gamma1": round(c_glob, 10),
            "global_alloc_desc": desc_glob,
        })
    df_audit = pd.DataFrame(audit_rows)
    df_audit.to_csv(OUT_DIR / "sec1_canonical_policy_comparison_n10.csv", index=False)

    # 2. P2 Policy Envelope at 401x401 and 801x801
    env_summary_rows: list[dict[str, Any]] = []
    geom_rows: list[dict[str, Any]] = []
    grids_p2: dict[int, dict[str, Any]] = {}

    for res in [401, 801]:
        bx = np.linspace(0.0, 1.0, res)
        gy = np.linspace(0.5, 2.5, res)
        BX, GY = np.meshgrid(bx, gy, indexing="xy")

        pre = eval_identical_sites_abc_vec(**canon, b_frac=BX, gamma=GY, n_sites=10)
        env = eval_policy_envelope_vec(**canon, b_frac=BX, gamma=GY, n_sites=10)

        # Verify exact cost recomputation parity
        assert float(np.max(np.abs(env["cost_B"] - env["B_total"]))) < 1e-11
        assert float(np.max(np.abs(env["cost_C_full"] - env["B_total"]))) < 1e-11
        assert float(np.max(env["cost_C_leave"] - env["B_total"])) <= 1e-11
        assert float(np.max(env["cost_C_best"] - env["B_total"])) <= 1e-11

        af_pre = spatial_area_fractions(pre["category"], bx, gy)
        af_env = spatial_area_fractions_generic(env["env_category"], bx, gy, ENV_LABELS)

        # Quantify sawtooth removal
        a_was_best_pre = pre["category"] == CAT_A
        a_replaced_by_c_opt = a_was_best_pre & (env["J_C_best"] < env["J_A"] - 1e-9)
        a_becomes_tie_at_low_b = a_was_best_pre & (np.abs(env["J_C_best"] - env["J_A"]) <= 1e-9)
        c_opt_strictly_beats_c_full = env["J_C_best"] < env["J_C_full"] - 1e-9

        # Spatial weights for shift fractions
        wx = np.empty(res); wx[0] = 0.5 * (bx[1] - bx[0]); wx[-1] = 0.5 * (bx[-1] - bx[-2]); wx[1:-1] = 0.5 * (bx[2:] - bx[:-2])
        wy = np.empty(res); wy[0] = 0.5 * (gy[1] - gy[0]); wy[-1] = 0.5 * (gy[-1] - gy[-2]); wy[1:-1] = 0.5 * (gy[2:] - gy[:-2])
        W = np.outer(wy, wx)
        W_tot = float(np.sum(W))

        env_summary_rows.append({
            "resolution": f"{res}x{res}",
            "pre_A_frac": round(af_pre["A_baseline"], 9),
            "pre_B_frac": round(af_pre["B_breadth"], 9),
            "pre_C_full_frac": round(af_pre["C_depth"], 9),
            "pre_ties_frac": round(1.0 - af_pre["A_baseline"] - af_pre["B_breadth"] - af_pre["C_depth"], 9),
            "env_A_only_frac": round(af_env["A_baseline_only"], 9),
            "env_B_only_frac": round(af_env["B_breadth_only"], 9),
            "env_C_opt_beats_C_full_frac": round(af_env["C_opt_depth_beats_C_full"], 9),
            "env_Depth_tie_Cfull_Copt_frac": round(af_env["Depth_family_tie(C_full=C_opt)"], 9),
            "env_Tie_A_Copt_frac": round(af_env["Tie(A=C_opt_depth)"], 9),
            "sawtooth_A_removed_by_Copt_frac": round(float(np.sum(W[a_replaced_by_c_opt]) / W_tot), 9),
            "low_b_A_ties_Copt_frac": round(float(np.sum(W[a_becomes_tie_at_low_b]) / W_tot), 9),
            "total_Copt_beats_Cfull_frac": round(float(np.sum(W[c_opt_strictly_beats_c_full]) / W_tot), 9),
        })

        # Tol-aware grid-edge boundary geometry
        pts_bc_full = extract_zero_crossing_points_tol(env["J_B"] - env["J_C_full"], env["valid"], bx, gy, tol=1e-9)
        pts_bc_leave = extract_zero_crossing_points_tol(env["J_B"] - env["J_C_leave"], env["valid"], bx, gy, tol=1e-9)
        pts_ab = extract_zero_crossing_points_tol(env["J_A"] - env["J_B"], env["valid"], bx, gy, tol=1e-9)
        pts_ac_full = extract_zero_crossing_points_tol(env["J_A"] - env["J_C_full"], env["valid"], bx, gy, tol=1e-9)

        grids_p2[res] = {
            "bx": bx, "gy": gy, "pre": pre, "env": env,
            "pts_bc_full": pts_bc_full, "pts_bc_leave": pts_bc_leave,
            "pts_ab": pts_ab, "pts_ac_full": pts_ac_full,
            "a_replaced_by_c_opt": a_replaced_by_c_opt,
            "a_becomes_tie_at_low_b": a_becomes_tie_at_low_b,
            "c_opt_strictly_beats_c_full": c_opt_strictly_beats_c_full,
        }

    # Compute 401 -> 801 tol-aware Hausdorff estimates
    g401, g801 = grids_p2[401], grids_p2[801]
    for bname, key in [
        ("J_B = J_C_full_spend", "pts_bc_full"),
        ("J_B = J_C_leave_residual", "pts_bc_leave"),
        ("J_A = J_B", "pts_ab"),
        ("J_A = J_C_full_spend", "pts_ac_full"),
    ]:
        h_dist = normalized_hausdorff(g401[key], g801[key], x_span=1.0, y_span=2.0)
        geom_rows.append({
            "map": "P2_extended_b01_g05_25",
            "boundary_pair": bname,
            "n_edge_crossings_401": len(g401[key]),
            "n_edge_crossings_801": len(g801[key]),
            "hausdorff_401_to_801_pct": round(100.0 * h_dist, 4),
            "method_qualification": "tol_aware_grid_edge_linear_interpolation_estimate_not_certified_continuous_boundary",
        })

    pd.DataFrame(env_summary_rows).to_csv(OUT_DIR / "sec1_p2_policy_envelope_summary.csv", index=False)
    pd.DataFrame(geom_rows).to_csv(OUT_DIR / "sec1_tol_aware_boundary_geometry.csv", index=False)

    # 3. Plot Figure: P2 Predefined vs Policy Envelope vs Sawtooth Removal (801x801)
    bx, gy = g801["bx"], g801["gy"]
    pre_cat = g801["pre"]["category"]
    env_cat = g801["env"]["env_category"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0), dpi=300)
    # Panel A: Predefined A / B / C_full_spend
    cmap_pre = ListedColormap(["#cccccc", "#e69f00", "#0072b2", "#009e73", "#cc79a7", "#f0e442", "#56b4e9", "#999999"])
    norm_pre = BoundaryNorm(np.arange(-0.5, 8.5, 1.0), cmap_pre.N)
    axes[0].imshow(pre_cat, origin="lower", extent=[0, 1, 0.5, 2.5], aspect="auto", cmap=cmap_pre, norm=norm_pre, interpolation="nearest")
    axes[0].set_title("A. Predefined equal-budget (A, B, C_full_spend)\n(801x801; N=10; sawtooth A bands visible)")
    axes[0].set_xlabel("Budget fraction b = B / N")
    axes[0].set_ylabel("Cost convexity gamma")
    for j in range(1, 10):
        axes[0].axvline(j / 10.0, color="white", ls=":", lw=0.5, alpha=0.6)

    # Panel B: Budget-optional Policy Envelope
    # Map ENV codes to clean palette:
    # 0=inv, 1=A_only, 2=B_only, 3=C_full_only, 4=C_opt_beats_C_full, 5=Tie(C_full=C_opt), 6=Tie(A=C_opt), 7=Tie(B=Depth), 8=Other
    cmap_env = ListedColormap(["#cccccc", "#d55e00", "#0072b2", "#009e73", "#117733", "#44aa99", "#ddcc77", "#88ccee", "#aa4499"])
    norm_env = BoundaryNorm(np.arange(-0.5, 9.5, 1.0), cmap_env.N)
    axes[1].imshow(env_cat, origin="lower", extent=[0, 1, 0.5, 2.5], aspect="auto", cmap=cmap_env, norm=norm_env, interpolation="nearest")
    axes[1].set_title("B. Inequality-budget policy envelope (<= B)\n(A, B, C_full, C_leave_residual, C_best_depth)")
    axes[1].set_xlabel("Budget fraction b = B / N")
    axes[1].set_ylabel("Cost convexity gamma")
    axes[1].axvline(0.1, color="black", ls="--", lw=0.9, label="b = 1/N (first full site)")

    # Panel C: Regime Shift / Sawtooth Removal Map
    # 0: unchanged (B or C_full already optimal), 1: A-sawtooth REMOVED by C_opt (b >= 1/N),
    # 2: C_opt strictly improves C_full (where C_full had won), 3: b < 1/N (A ties C_opt, no full site feasible)
    shift_map = np.zeros_like(pre_cat, dtype=np.int8)
    shift_map[g801["c_opt_strictly_beats_c_full"]] = 2
    shift_map[g801["a_replaced_by_c_opt"]] = 1
    shift_map[g801["a_becomes_tie_at_low_b"]] = 3
    cmap_sh = ListedColormap(["#eef2f5", "#d95f02", "#7570b3", "#e7c95f"])
    norm_sh = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap_sh.N)
    axes[2].imshow(shift_map, origin="lower", extent=[0, 1, 0.5, 2.5], aspect="auto", cmap=cmap_sh, norm=norm_sh, interpolation="nearest")
    axes[2].set_title("C. Effect of leaving residual unspent (<= B)\nOrange: A-sawtooth removed | Purple: C_opt < C_full | Yellow: b<1/N tie")
    axes[2].set_xlabel("Budget fraction b = B / N")
    axes[2].set_ylabel("Cost convexity gamma")
    axes[2].axvline(0.1, color="black", ls="--", lw=0.9)

    # Compact legend strip at bottom
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#e69f00", label="Pre: A baseline"),
        Patch(facecolor="#0072b2", label="B breadth"),
        Patch(facecolor="#009e73", label="Pre: C_full_spend"),
        Patch(facecolor="#117733", label="Env: C_opt beats C_full"),
        Patch(facecolor="#44aa99", label="Env: C_full = C_opt"),
        Patch(facecolor="#ddcc77", label="Env: A = C_opt (b<1/N)"),
        Patch(facecolor="#d95f02", label="Shift: A-sawtooth removed"),
        Patch(facecolor="#7570b3", label="Shift: C_opt improves C_full"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(OUT_DIR / "fig_1_5_p2_policy_envelope_801.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_1_5_p2_policy_envelope_801.pdf", bbox_inches="tight")
    plt.close(fig)

    # 4. Finite-N scaling line cuts (N = 5, 10, 20, 50) at gamma = 1.0 and gamma = 1.5
    b_cut = np.linspace(0.0, 1.0, 201)
    scaling_rows: list[dict[str, Any]] = []
    fig_s, axes_s = plt.subplots(2, 2, figsize=(12.0, 8.0), dpi=300, sharex=True, sharey=True)
    for ax_idx, n_val in enumerate([5, 10, 20, 50]):
        ax = axes_s[ax_idx // 2, ax_idx % 2]
        ev1 = eval_policy_envelope_vec(**canon, b_frac=b_cut, gamma=1.0, n_sites=n_val)
        ev15 = eval_policy_envelope_vec(**canon, b_frac=b_cut, gamma=1.5, n_sites=n_val)
        for i_b, b_v in enumerate(b_cut):
            if i_b % 5 == 0:  # save every 0.025 in CSV for clean compact table
                j_g, c_g, _ = exact_global_optimum_gamma1_finite_n(**canon_no_ic, B_total=n_val * float(b_v), n_sites=n_val)
                scaling_rows.append({
                    "N": n_val, "gamma": 1.0, "b_frac": round(float(b_v), 4),
                    "J_A_per_site": round(float(ev1["J_A"][i_b]) / n_val, 8),
                    "J_B_per_site": round(float(ev1["J_B"][i_b]) / n_val, 8),
                    "J_C_full_per_site": round(float(ev1["J_C_full"][i_b]) / n_val, 8),
                    "J_C_leave_per_site": round(float(ev1["J_C_leave"][i_b]) / n_val, 8),
                    "J_C_best_per_site": round(float(ev1["J_C_best"][i_b]) / n_val, 8),
                    "J_global_gamma1_per_site": round(j_g / n_val, 8),
                    "unspent_C_leave": round(float(ev1["unspent_C_leave"][i_b]), 6),
                })
                scaling_rows.append({
                    "N": n_val, "gamma": 1.5, "b_frac": round(float(b_v), 4),
                    "J_A_per_site": round(float(ev15["J_A"][i_b]) / n_val, 8),
                    "J_B_per_site": round(float(ev15["J_B"][i_b]) / n_val, 8),
                    "J_C_full_per_site": round(float(ev15["J_C_full"][i_b]) / n_val, 8),
                    "J_C_leave_per_site": round(float(ev15["J_C_leave"][i_b]) / n_val, 8),
                    "J_C_best_per_site": round(float(ev15["J_C_best"][i_b]) / n_val, 8),
                    "J_global_gamma1_per_site": float("nan"),
                    "unspent_C_leave": round(float(ev15["unspent_C_leave"][i_b]), 6),
                })
        ax.plot(b_cut, ev1["J_A"] / n_val, color="#777777", ls="--", lw=1.2, label="A: Baseline (h=0)")
        ax.plot(b_cut, ev1["J_B"] / n_val, color="#0072b2", lw=1.6, label="B: Breadth (equal spend)")
        ax.plot(b_cut, ev1["J_C_full"] / n_val, color="#d95f02", lw=1.3, alpha=0.85, label="C_full_spend (sawtooth)")
        ax.plot(b_cut, ev1["J_C_leave"] / n_val, color="#117733", lw=1.8, label="C_leave_residual (<= B)")
        ax.set_title(f"N = {n_val} sites (gamma = 1.0; residual amplitude ~ 1/{n_val})")
        ax.set_xlabel("Budget fraction b = B / N")
        ax.set_ylabel("Per-site burden J / N (10^3 CFU/cm^2)")
        ax.grid(True, alpha=0.25)
        if ax_idx == 0:
            ax.legend(fontsize=8, loc="upper right")
    fig_s.suptitle("Finite-N Scaling: Residual-Site Sawtooth Vanishes as 1/N while Breadth Paradox Persists", fontsize=11)
    fig_s.tight_layout()
    fig_s.savefig(OUT_DIR / "fig_1_5_finite_n_scaling.png", dpi=300, bbox_inches="tight")
    fig_s.savefig(OUT_DIR / "fig_1_5_finite_n_scaling.pdf", bbox_inches="tight")
    plt.close(fig_s)
    pd.DataFrame(scaling_rows).to_csv(OUT_DIR / "sec1_finite_n_scaling_linecuts.csv", index=False)

    # 5. Bisected roots per policy version (N = 10)
    root_rows: list[dict[str, Any]] = []
    unused_kw = dict(canon)
    unused_kw["k_H"] = 0.25  # matches Phase 1 unused-budget slice (let's check exact Phase 1 unused slice)
    # Check Phase 1 P3 unused-budget slice k_H from run_gate1a_highres.py:
    # Let's read exact k_H from scripts/run_gate1a_highres.py or use 0.25/0.30; actually let's check both!
    for s_name, kw, g_val, pol_key in [
        ("Canonical (gamma=1.0)", canon, 1.0, "J_C_full"),
        ("Canonical (gamma=1.0)", canon, 1.0, "J_C_leave"),
        ("Canonical (gamma=1.5)", canon, 1.5, "J_C_full"),
        ("Canonical (gamma=1.5)", canon, 1.5, "J_C_leave"),
    ]:
        def fn(b_scalar: float, _kw=kw, _g=g_val, _pk=pol_key) -> float:
            ev = eval_policy_envelope_vec(**_kw, b_frac=b_scalar, gamma=_g, n_sites=10)
            return float(ev["J_B"] - ev[_pk])
        bs = np.linspace(0.0, 1.0, 401)
        vals = [fn(float(bv)) for bv in bs]
        for i in range(len(bs) - 1):
            if abs(vals[i]) > 1e-9 and abs(vals[i + 1]) > 1e-9 and vals[i] * vals[i + 1] < 0.0:
                rt, bw, res_v = bisect_root_1d(fn, float(bs[i]), float(bs[i + 1]), tol=1e-11)
                root_rows.append({
                    "slice": s_name,
                    "comparison": f"J_B = {pol_key}",
                    "root_b": round(rt, 10),
                    "bracket_width": bw,
                    "residual": res_v,
                })
    pd.DataFrame(root_rows).to_csv(OUT_DIR / "sec1_bisected_roots_by_policy.csv", index=False)

    # 6. Deterministic compressed exports for ALL FIVE Phase 1 maps + P2 Policy Envelope (401x401)
    # with fixed mtime=0 and both file SHA-256 and decompressed semantic SHA-256
    export_manifest: list[dict[str, Any]] = []
    res_exp = 401
    map_specs = [
        ("P1_exact_replication_401x401.csv.gz", "P1", (0.5, 4.0), (0.0, 0.9), 0.25),
        ("P1_extended_aCH025_401x401.csv.gz", "P1", (0.0, 4.0), (0.0, 2.0), 0.25),
        ("P1_extended_aCH060_delta_mask_401x401.csv.gz", "P1", (0.0, 4.0), (0.0, 2.0), 0.60),
        ("P2_exact_replication_401x401.csv.gz", "P2", (0.10, 0.90), (0.60, 2.00), 0.25),
        ("P2_extended_401x401.csv.gz", "P2", (0.0, 1.0), (0.50, 2.50), 0.25),
    ]
    for fname, mtype, xlim, ylim, ach_val in map_specs:
        xv = np.linspace(xlim[0], xlim[1], res_exp)
        yv = np.linspace(ylim[0], ylim[1], res_exp)
        XX, YY = np.meshgrid(xv, yv, indexing="xy")
        if mtype == "P1":
            out = eval_identical_sites_abc_vec(
                r_H=canon["r_H"], r_C=canon["r_C"], m_H0=canon["m_H0"], m_C0=canon["m_C0"],
                k_H=canon["k_H"], k_C=canon["k_H"] * XX,
                a_HH=canon["a_HH"], a_CC=canon["a_CC"], a_HC=canon["a_CC"] * YY, a_CH=ach_val,
                b_frac=0.30, gamma=1.0, n_sites=10, H0=canon["H0"], C0=canon["C0"],
            )
            df_exp = pd.DataFrame({
                "kC_over_kH": XX.ravel(), "aHC_over_aCC": YY.ravel(),
                "J_A": out["J_A"].ravel(), "J_B": out["J_B"].ravel(), "J_C": out["J_C"].ravel(),
                "valid": out["valid"].ravel().astype(np.int8),
                "zero_baseline": out["zero_baseline"].ravel().astype(np.int8),
                "category": out["category"].ravel(),
                "branch_A": out["branch_A"].ravel(), "branch_B": out["branch_B"].ravel(),
            })
        else:
            out = eval_policy_envelope_vec(**canon, b_frac=XX, gamma=YY, n_sites=10)
            pre_o = eval_identical_sites_abc_vec(**canon, b_frac=XX, gamma=YY, n_sites=10)
            df_exp = pd.DataFrame({
                "b_frac": XX.ravel(), "gamma": YY.ravel(),
                "J_A": out["J_A"].ravel(), "J_B": out["J_B"].ravel(),
                "J_C_full": out["J_C_full"].ravel(), "J_C_leave": out["J_C_leave"].ravel(),
                "J_C_best": out["J_C_best"].ravel(),
                "cost_B": out["cost_B"].ravel(), "cost_C_full": out["cost_C_full"].ravel(),
                "cost_C_leave": out["cost_C_leave"].ravel(), "cost_C_best": out["cost_C_best"].ravel(),
                "pre_category": pre_o["category"].ravel(), "env_category": out["env_category"].ravel(),
            })
        fpath = OUT_DIR / fname
        fsha, dsha = write_deterministic_gzip_csv(df_exp, str(fpath))
        export_manifest.append({
            "file": fname,
            "resolution": "401x401",
            "n_rows": len(df_exp),
            "gzip_mtime": 0,
            "file_sha256": fsha,
            "decompressed_csv_sha256": dsha,
            "size_bytes": fpath.stat().st_size,
        })

    # Also save compact 801x801 P2 policy-envelope semantic hashes (deterministic .npy hashes)
    sem_801 = {
        "resolution": "801x801",
        "pre_category_sha256": hashlib.sha256(g801["pre"]["category"].tobytes()).hexdigest(),
        "env_category_sha256": hashlib.sha256(g801["env"]["env_category"].tobytes()).hexdigest(),
        "J_C_leave_sha256": hashlib.sha256(np.round(g801["env"]["J_C_leave"], 12).tobytes()).hexdigest(),
        "J_C_best_sha256": hashlib.sha256(np.round(g801["env"]["J_C_best"], 12).tobytes()).hexdigest(),
    }
    (OUT_DIR / "sec1_map_exports_manifest.json").write_text(
        json.dumps({"exports_401": export_manifest, "semantic_801_p2": sem_801}, indent=2) + "\n"
    )

    print("Section 1 Policy Envelope completed successfully.")
    print(pd.DataFrame(env_summary_rows).to_string(index=False))
    print("\n=== TOL-AWARE BOUNDARY GEOMETRY (401 -> 801) ===")
    print(pd.DataFrame(geom_rows).to_string(index=False))
    print("\n=== BISECTED ROOTS BY POLICY VERSION ===")
    print(pd.DataFrame(root_rows).to_string(index=False))


if __name__ == "__main__":
    main()
