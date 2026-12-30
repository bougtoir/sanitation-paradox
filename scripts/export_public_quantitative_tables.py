#!/usr/bin/env python3
"""Export all four reported quantitative tables and a deterministic numerical summary
directly from verified scientific data (no private manuscript prose or author declarations)."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "public_tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "phase0.yaml").read_text(encoding="utf-8"))
    m0 = cfg["m0_scenarios"]["competitive_release_peak"]
    delta = m0["a_HH"] * m0["a_CC"] - m0["a_HC"] * m0["a_CH"]
    phi = (m0["a_HC"] * m0["k_C"]) / (m0["a_CC"] * m0["k_H"])

    # Table 1: Canonical model parameters & quantities
    t1_rows = [
        ["r_H, r_C", "Intrinsic growth rates of H and C", "h^-1", f"r_H={m0['r_H']:.2f}, r_C={m0['r_C']:.2f}"],
        ["m_H0, m_C0", "Baseline mortality under mandatory baseline hygiene (h=0)", "h^-1", f"m_H0={m0['m_H0']:.2f}, m_C0={m0['m_C0']:.2f}"],
        ["k_H, k_C", "Incremental hygiene removal rates for h in [0,1]", "h^-1", f"k_H={m0['k_H']:.2f}, k_C={m0['k_C']:.2f}"],
        ["a_HH, a_CC", "Intraspecific self-limitation coefficients", "(burden*h)^-1", f"a_HH={m0['a_HH']:.2f}, a_CC={m0['a_CC']:.2f}"],
        ["a_HC, a_CH", "Interspecific competition coefficients", "(burden*h)^-1", f"a_HC={m0['a_HC']:.2f}, a_CH={m0['a_CH']:.2f}"],
        ["Delta, Phi", "Competition determinant and competitive-release ratio", "Delta:(burden*h)^-2; Phi:1", f"Delta={delta:.4f}, Phi={phi:.4f}"],
        ["J_total, J_mean, J_w", "Identical-site total/mean and weighted N=24 network burden (sum w_i=27)", "Model burden units", "N=10 (5..50); N=24 (hub=2.0, src=1.5, other=1.0)"],
    ]
    write_csv(OUT_DIR / "table1_model_parameters.csv", ["Symbol", "Definition", "Units_Domain", "Canonical_PoC_Value"], t1_rows)

    # Table 2: 801x801 policy envelope & boundary qualification
    env = json.loads((ROOT / "results" / "phase1_6" / "sec2_policy_envelope" / "sec2_policy_envelope_summary_1_6.json").read_text(encoding="utf-8"))
    b_df = pd.read_csv(ROOT / "results" / "phase1_6" / "sec2_policy_envelope" / "sec2_boundary_qualification_table.csv")
    eq = env["equal_spend_baseline_categories"]
    en = env["inequality_budget_policy_envelope_categories"]
    nt = env["nontrivial_comparisons"]
    t2_rows = [
        ["Equal-spend (=B): A-only", f"{100*eq['A_only_area_frac']:.4f}", eq["A_only_count"], "Zero-effort external benchmark"],
        ["Equal-spend (=B): B-only", f"{100*eq['B_only_area_frac']:.4f}", eq["B_only_count"], "Breadth winner among compared families"],
        ["Equal-spend (=B): C_full-only", f"{100*eq['C_full_only_area_frac']:.4f}", eq["C_full_only_count"], "Forced full-spend depth"],
        ["Equal-spend (=B): Ties", f"{100*eq['Ties_area_frac']:.4f}", eq["Ties_count"], "Exact or tolerance-band ties"],
        ["Optional-spend (<=B): B-only", f"{100*en['B_only_area_frac']:.4f}", en["B_only_count"], "High budget or convex cost"],
        ["Optional-spend (<=B): C_opt strict", f"{100*en['C_opt_strictly_beats_C_full_and_wins_area_frac']:.4f}", en["C_opt_strictly_beats_C_full_and_wins_count"], "Strictly improves on C_full and beats B"],
        ["Optional-spend (<=B): Winning Depth tie", f"{100*en['Depth_tie_C_full_eq_C_opt_wins_area_frac']:.4f}", en["Depth_tie_C_full_eq_C_opt_wins_count"], "C_opt = C_full winning over B and A"],
        ["Optional-spend (<=B): A=C_opt tie", f"{100*en['Tie_A_and_C_opt_low_budget_area_frac']:.4f}", en["Tie_A_and_C_opt_low_budget_count"], "Structural zero-spend inclusion"],
        ["Optional-spend (<=B): Other ties", f"{100*en['Other_ties_area_frac']:.4f}", en["Other_ties_count"], "Remaining multi-policy ties"],
        ["Total C_opt strictly improves C_full", f"{100*nt['total_C_opt_strictly_improves_C_full_area_frac']:.4f}", "area-weighted", "Across full 801x801 domain"],
        ["Sawtooth A bands removed", f"{100*nt['sawtooth_A_bands_removed_by_C_opt_area_frac']:.4f}", "area-weighted", "b >= 1/N residual-site bands"],
    ]
    for _, r in b_df.iterrows():
        t2_rows.append([f"Boundary {r['boundary_pair']}", f"{r['hausdorff_401_to_801_pct']:.4f}", "grid-edge", str(r["target_0_5_pct_status"])])
    write_csv(OUT_DIR / "table2_policy_envelope_801x801.csv", ["Category_or_Metric", "Area_or_Pct", "Vertex_Count_or_Type", "Qualification"], t2_rows)

    # Table 3: 51x51 pulsed numerical closure
    ps = json.loads((ROOT / "results" / "phase1_6" / "sec1_pulsed" / "sec1_pulsed_closure_summary.json").read_text(encoding="utf-8"))
    vc = ps["verified_counts_all_2601"]
    per = ps["periodic_status_counts"]
    t3_rows = [
        ["Full-grid RK45 vs DOP853 max |diff|", f"{ps['max_deviation_rk45_vs_dop853_all_2601']:.6e}", ps["n_total_cells"], "All 51x51 grid cells audited"],
        ["Small-delta subset max |diff|", f"{ps['max_deviation_rk45_vs_dop853_on_small_delta']:.6e}", ps["n_small_delta_nonzero_u_cells_lt_1e-3"], "|delta| < 1e-3 nonzero-u subset"],
        ["3rd-level DOP12 vs DOP13 max |diff|", f"{ps['max_deviation_dop12_vs_dop13_on_3rd_level']:.6e}", ps["n_3rd_level_audited_nonzero_u_cells"], "Flagged nonzero-u cells only"],
        ["3rd-level DOP12 vs Radau max |diff|", f"{ps['max_deviation_dop12_vs_radau_on_3rd_level']:.6e}", ps["n_3rd_level_audited_nonzero_u_cells"], "0 sign reversals; 0 failed; 0 unresolved"],
        ["u=0 shared baseline spread / Pass1 max", f"{ps['precision_floor_baseline_spread']:.3e} / {ps['u_zero_max_abs_delta']:.3e}", ps["n_u_zero_cells"], "Shared zero-dose identity check"],
        ["Verified counts (+ / - / 0)", f"{vc['CLEAR_POSITIVE']} / {vc['CLEAR_NEGATIVE']} / {vc['TIE_ZERO']}", ps["n_total_cells"], f"Trapezoid pos area frac = {ps['area_weighted_verified_clear_positive_frac_not_prevalence']:.4f}"],
        ["Periodic converged (<=1e-4) / transient / insuff", f"{per['PERIODIC_CONVERGED']} / {per['FINITE_HORIZON_TRANSIENT']} / {per.get('INSUFFICIENT_CYCLES_FINITE_HORIZON', 0)}", ps["n_total_cells"], f"Terminal-pulse cells = {ps['terminal_pulse_cells_where_scheduled_gt_effective']}"],
    ]
    write_csv(OUT_DIR / "table3_pulsed_numerical_audit.csv", ["Audit_Metric", "Observed_Value", "Cell_Count", "Qualification"], t3_rows)

    # Table 4: Network N=24 weighted J_w + Hypothetical cRCT MC power/censoring
    net_df = pd.read_csv(ROOT / "results" / "phase1_5" / "sec4_network_crct" / "sec4_network_n24_repaired.csv")
    net_df = net_df.rename(columns={"total_J_H_avg": "weighted_J_w"})
    net_df["weighted_mean_J_w_over_27"] = net_df["weighted_J_w"] / 27.0
    net_df.to_csv(OUT_DIR / "table4a_network_n24_weighted_Jw.csv", index=False)

    crct_df = pd.read_csv(
        ROOT / "results" / "phase1_5" / "sec4_network_crct" / "sec4_crct_mc_censoring_repaired.csv",
        keep_default_na=False,
    )
    crct_df.to_csv(OUT_DIR / "table4b_crct_mc_censoring.csv", index=False)

    summary = {
        "canonical_Delta": round(delta, 8),
        "canonical_Phi": round(phi, 8),
        "n_vertices_801x801": env["denominator_total_cells"],
        "B_only_area_frac": en["B_only_area_frac"],
        "total_C_opt_improves_C_full_area_frac": nt["total_C_opt_strictly_improves_C_full_area_frac"],
        "pulsed_verified_counts": vc,
        "pulsed_periodic_counts": per,
        "network_total_weight": 27.0,
        "table_csv_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(OUT_DIR.glob("table*.csv"))
        },
    }
    (OUT_DIR / "public_quantitative_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"[PUBLIC TABLES] Exported {len(summary['table_csv_sha256'])} CSV tables + public_quantitative_summary.json")


if __name__ == "__main__":
    main()
