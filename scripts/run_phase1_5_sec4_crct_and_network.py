"""Phase 1.5 Section 4: Targeted repair of cRCT Monte Carlo planning (realized 0/5/20/40% LOD censoring,
2000 MC reps with Wilson 95% CIs, latent log ICC vs original-scale arithmetic ICC, cluster vs individual
estimands) and N=24 network audit (separating random_policy_sample_sd from max_quad_err_H + cost parity).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import stats

from sanitation.ecology import M0Params
from sanitation.network import NetworkScenario, simulate_network

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "phase1_5" / "sec4_network_crct"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Exact Wilson score 95% confidence interval for a Monte Carlo binomial proportion."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def lognormal_arith_icc(icc_log: float, sigma_tot: float) -> float:
    """Exact analytic original-scale (arithmetic) ICC for lognormal random-intercept model."""
    sb2 = icc_log * (sigma_tot ** 2)
    st2 = sigma_tot ** 2
    return float((math.exp(sb2) - 1.0) / (math.exp(st2) - 1.0))


def run_mc_scenario_v2(
    k_per_arm: int,
    icc_log: float,
    log_shift: float,
    target_cens_label: str,
    lod: float,
    mu_B: float = 0.0,
    sigma_tot: float = 0.80,
    n_mc: int = 2000,
    seed: int = 20261230,
) -> dict[str, Any]:
    """Vectorized whole-cluster cRCT policy ITT Monte Carlo with realized LOD censoring & Wilson CIs.

    Explicitly notes:
    - Noninformative unequal cluster sizes m_g in {8, 10, 12} (equal expectation for cluster-weighted
      and individual-weighted estimands; both reported).
    - LOD/2 substitution is an ad hoc sensitivity rule, NOT a censored-likelihood (Tobit) analysis.
    """
    rng = np.random.default_rng(seed)
    sigma_b = math.sqrt(icc_log) * sigma_tot
    sigma_w = math.sqrt(1.0 - icc_log) * sigma_tot
    m_sizes = np.array([8, 10, 12] * ((k_per_arm + 2) // 3))[:k_per_arm]
    M_tot = int(np.sum(m_sizes))
    df_t = 2 * k_per_arm - 2
    t_crit = float(stats.t.ppf(0.975, df_t))

    true_arith_diff = math.exp(mu_B + log_shift + 0.5 * sigma_tot ** 2) - math.exp(mu_B + 0.5 * sigma_tot ** 2)
    true_log_diff = log_shift

    # Generate all n_mc reps in compact loop over cluster sizes (fast: <0.2s for 2000 reps)
    arith_cw_est = np.empty(n_mc); arith_cw_rej = np.zeros(n_mc, dtype=bool); arith_cw_cov = np.zeros(n_mc, dtype=bool)
    arith_iw_est = np.empty(n_mc)
    log_cw_est = np.empty(n_mc); log_cw_rej = np.zeros(n_mc, dtype=bool); log_cw_cov = np.zeros(n_mc, dtype=bool)
    cens_B_sum = 0.0; cens_C_sum = 0.0

    # Vectorize across n_mc for each cluster index? Even simpler: generate (n_mc, M_tot) directly!
    cluster_ids = np.repeat(np.arange(k_per_arm), m_sizes)

    for arm_idx, mu_arm in enumerate([mu_B, mu_B + log_shift]):
        u_g = rng.normal(0.0, sigma_b, size=(n_mc, k_per_arm))
        e_gi = rng.normal(0.0, sigma_w, size=(n_mc, M_tot))
        log_y = mu_arm + u_g[:, cluster_ids] + e_gi
        y_raw = np.exp(log_y)
        is_cens = y_raw < lod
        y_obs = np.where(is_cens, 0.5 * lod, y_raw)
        ly_obs = np.log(y_obs)

        # Cluster-level means (n_mc, k_per_arm)
        c_means_arith = np.empty((n_mc, k_per_arm))
        c_means_log = np.empty((n_mc, k_per_arm))
        pos = 0
        for g in range(k_per_arm):
            mg = int(m_sizes[g])
            c_means_arith[:, g] = np.mean(y_obs[:, pos:pos + mg], axis=1)
            c_means_log[:, g] = np.mean(ly_obs[:, pos:pos + mg], axis=1)
            pos += mg

        iw_mean_arith = np.mean(y_obs, axis=1)
        if arm_idx == 0:
            B_arith_c = c_means_arith; B_log_c = c_means_log; B_arith_iw = iw_mean_arith
            cens_B_sum = float(np.mean(is_cens))
        else:
            C_arith_c = c_means_arith; C_log_c = c_means_log; C_arith_iw = iw_mean_arith
            cens_C_sum = float(np.mean(is_cens))

    # Two-sample equal-variance t-test on cluster means (cluster-weighted policy ITT)
    # Arithmetic scale
    mB_a = np.mean(B_arith_c, axis=1); mC_a = np.mean(C_arith_c, axis=1)
    vB_a = np.var(B_arith_c, axis=1, ddof=1); vC_a = np.var(C_arith_c, axis=1, ddof=1)
    se_a = np.sqrt((vB_a + vC_a) / k_per_arm)
    diff_a = mC_a - mB_a
    t_a = diff_a / np.maximum(se_a, 1e-15)
    arith_cw_est = diff_a
    arith_cw_rej = np.abs(t_a) > t_crit
    arith_cw_cov = (diff_a - t_crit * se_a <= true_arith_diff) & (true_arith_diff <= diff_a + t_crit * se_a)
    arith_iw_est = C_arith_iw - B_arith_iw

    # Log / GMR scale
    mB_l = np.mean(B_log_c, axis=1); mC_l = np.mean(C_log_c, axis=1)
    vB_l = np.var(B_log_c, axis=1, ddof=1); vC_l = np.var(C_log_c, axis=1, ddof=1)
    se_l = np.sqrt((vB_l + vC_l) / k_per_arm)
    diff_l = mC_l - mB_l
    t_l = diff_l / np.maximum(se_l, 1e-15)
    log_cw_est = diff_l
    log_cw_rej = np.abs(t_l) > t_crit
    log_cw_cov = (diff_l - t_crit * se_l <= true_log_diff) & (true_log_diff <= diff_l + t_crit * se_l)

    k_rej_a = int(np.sum(arith_cw_rej)); k_cov_a = int(np.sum(arith_cw_cov))
    k_rej_l = int(np.sum(log_cw_rej)); k_cov_l = int(np.sum(log_cw_cov))
    ci_rej_a = wilson_ci(k_rej_a, n_mc); ci_cov_a = wilson_ci(k_cov_a, n_mc)
    ci_rej_l = wilson_ci(k_rej_l, n_mc); ci_cov_l = wilson_ci(k_cov_l, n_mc)

    return {
        "k_per_arm": k_per_arm,
        "icc_log_latent": icc_log,
        "icc_arith_analytic": round(lognormal_arith_icc(icc_log, sigma_tot), 5),
        "log_shift_true": log_shift,
        "regime": "NULL" if abs(log_shift) < 1e-12 else "ALT_LOGNORMAL_SHIFT",
        "target_censoring": target_cens_label,
        "lod_threshold": round(lod, 5),
        "realized_cens_pct_B": round(100.0 * cens_B_sum, 2),
        "realized_cens_pct_C": round(100.0 * cens_C_sum, 2),
        "n_mc": n_mc,
        "arith_cw_bias": round(float(np.mean(arith_cw_est) - true_arith_diff), 5),
        "arith_iw_bias": round(float(np.mean(arith_iw_est) - true_arith_diff), 5),
        "arith_rej_rate": round(k_rej_a / n_mc, 4),
        "arith_rej_ci95_lo": round(ci_rej_a[0], 4),
        "arith_rej_ci95_hi": round(ci_rej_a[1], 4),
        "arith_cov_rate": round(k_cov_a / n_mc, 4),
        "arith_cov_ci95_lo": round(ci_cov_a[0], 4),
        "arith_cov_ci95_hi": round(ci_cov_a[1], 4),
        "log_cw_bias": round(float(np.mean(log_cw_est) - true_log_diff), 5),
        "log_rej_rate": round(k_rej_l / n_mc, 4),
        "log_rej_ci95_lo": round(ci_rej_l[0], 4),
        "log_rej_ci95_hi": round(ci_rej_l[1], 4),
        "log_cov_rate": round(k_cov_l / n_mc, 4),
        "log_cov_ci95_lo": round(ci_cov_l[0], 4),
        "log_cov_ci95_hi": round(ci_cov_l[1], 4),
        "estimator_note": "LOD/2_substitution_not_censored_likelihood",
    }


def make_ward_corridor_n24(base_p: M0Params, mu_H: float, mu_C: float) -> NetworkScenario:
    """Hypothetical N=24 equal-area 2-ward facility network (exact Phase 1 topology)."""
    n = 24
    W = np.zeros((n, n), dtype=float)
    weights = np.ones(n, dtype=float)
    W[0, 12] = 1.0
    W[12, 0] = 1.0
    for offset in (0, 12):
        hub = offset
        src = offset + 1
        weights[hub] = 2.0
        weights[src] = 1.5
        W[src, hub] = 1.5
        for r in range(offset + 2, offset + 5):
            W[src, r] = 1.0
        for r in range(offset + 2, offset + 12):
            W[hub, r] = 0.5
            W[r, hub] = 0.5

    p_src = M0Params(
        r_H=base_p.r_H, r_C=base_p.r_C, m_H0=base_p.m_H0, m_C0=base_p.m_C0,
        k_H=base_p.k_H, k_C=base_p.k_C, a_HH=base_p.a_HH, a_CC=base_p.a_CC,
        a_HC=base_p.a_HC, a_CH=base_p.a_CH, lambda_H0=0.08, lambda_C0=base_p.lambda_C0,
        eta_H=0.60, eta_C=base_p.eta_C, H0=base_p.H0, C0=base_p.C0,
    )
    site_params = [p_src if i in (1, 13) else base_p for i in range(n)]
    return NetworkScenario(
        name=f"hypothetical_2ward_corridor_N24_mu{mu_H:.2f}",
        n_sites=n,
        weights=weights,
        adjacency=W,
        mu_H=mu_H,
        mu_C=mu_C,
        site_params=site_params,
        equal_site_area=True,
    )


def main() -> None:
    # 1. Bounded cRCT Monte Carlo across realized LOD censoring levels (0%, 5%, 20%, 40%)
    sigma_tot = 0.80
    lod_levels = [
        ("negligible_0pct", 0.05),
        ("mild_5pct", math.exp(stats.norm.ppf(0.05) * sigma_tot)),
        ("moderate_20pct", math.exp(stats.norm.ppf(0.20) * sigma_tot)),
        ("heavy_40pct", math.exp(stats.norm.ppf(0.40) * sigma_tot)),
    ]
    mc_rows: list[dict[str, Any]] = []
    seed_i = 20261230
    for cens_lbl, lod_val in lod_levels:
        for log_shift in [0.0, -0.35]:
            for k_arm in [12, 18]:
                seed_i += 1
                mc_rows.append(run_mc_scenario_v2(
                    k_per_arm=k_arm, icc_log=0.10, log_shift=log_shift,
                    target_cens_label=cens_lbl, lod=lod_val,
                    sigma_tot=sigma_tot, n_mc=2000, seed=seed_i,
                ))
    df_mc = pd.DataFrame(mc_rows)
    df_mc.to_csv(OUT_DIR / "sec4_crct_mc_censoring_repaired.csv", index=False)

    # 2. Repaired N=24 Network Audit (separating random_policy_sample_sd from max_quad_err_H + cost parity)
    cfg = yaml.safe_load((ROOT / "config" / "phase0.yaml").read_text(encoding="utf-8"))
    base_p = M0Params(**cfg["m0_scenarios"]["open_system_recontamination"])
    N = 24
    B_tot = 6.0  # 6 full sites at h=1, or 24 sites at h=0.25
    T_net = 120.0

    net_rows: list[dict[str, Any]] = []
    rng_net = np.random.default_rng(20261230)
    for mu in [0.02, 0.15]:
        sc = make_ward_corridor_n24(base_p, mu_H=mu, mu_C=mu)
        h_hub_src = np.zeros(N); h_hub_src[[0, 12, 1, 13, 2, 14]] = 1.0
        h_src_down = np.zeros(N); h_src_down[[1, 13, 2, 3, 14, 15]] = 1.0
        policies = {
            "A_baseline": np.zeros(N),
            "B_breadth_h025": np.full(N, B_tot / N),
            "C_ex_ante_hub_plus_source": h_hub_src,
            "C_ex_ante_source_plus_downstream": h_src_down,
        }
        j_map: dict[str, float] = {}
        q_map: dict[str, float] = {}
        for pname, h_vec in policies.items():
            res = simulate_network(sc, h_vec, t_horizon=T_net)
            cost_val = float(np.sum(h_vec))
            expected_cost = 0.0 if pname == "A_baseline" else B_tot
            j_val = float(res["J_time_avg"])
            q_val = float(res["J_time_avg_quad_err"])
            st_val = str(res["status"])
            j_map[pname] = j_val
            q_map[pname] = q_val
            net_rows.append({
                "mu": mu,
                "policy": pname,
                "policy_scope": "ex_ante_heuristic_not_global_optimum",
                "total_J_H_avg": round(j_val, 6),
                "total_cost": round(cost_val, 6),
                "budget_parity_err": round(abs(cost_val - expected_cost), 12),
                "max_quad_err_H": q_val,
                "random_policy_sample_sd": float("nan"),
                "random_policy_min_J": float("nan"),
                "random_policy_max_J": float("nan"),
                "n_draws": 1,
                "n_failed": 0 if st_val != "FAILED" else 1,
                "status": st_val,
            })

        # Random depth (20 draws): strictly separate random_policy_sample_sd from max_quad_err_H!
        rand_Js = []
        rand_quads = []
        n_fail_r = 0
        for _ in range(20):
            chosen = rng_net.choice(N, size=int(B_tot), replace=False)
            h_r = np.zeros(N); h_r[chosen] = 1.0
            rr = simulate_network(sc, h_r, t_horizon=T_net)
            rand_Js.append(float(rr["J_time_avg"]))
            rand_quads.append(float(rr["J_time_avg_quad_err"]))
            if rr["status"] == "FAILED":
                n_fail_r += 1
        net_rows.append({
            "mu": mu,
            "policy": "C_random_depth_mean_20draws",
            "policy_scope": "ex_ante_random_benchmark_not_global_optimum",
            "total_J_H_avg": round(float(np.mean(rand_Js)), 6),
            "total_cost": round(B_tot, 6),
            "budget_parity_err": 0.0,
            "max_quad_err_H": float(np.max(rand_quads)),
            "random_policy_sample_sd": round(float(np.std(rand_Js, ddof=1)), 6),
            "random_policy_min_J": round(float(np.min(rand_Js)), 6),
            "random_policy_max_J": round(float(np.max(rand_Js)), 6),
            "n_draws": 20,
            "n_failed": n_fail_r,
            "status": "FINITE_HORIZON_VALID_ALL_20" if n_fail_r == 0 else "HAS_FAILURES",
        })
        margin = abs(j_map["C_ex_ante_hub_plus_source"] - j_map["C_ex_ante_source_plus_downstream"])
        max_q = max(q_map["C_ex_ante_hub_plus_source"], q_map["C_ex_ante_source_plus_downstream"])
        print(f"Network N=24 mu={mu}: Hub+Source={j_map['C_ex_ante_hub_plus_source']:.6f}, Source+Down={j_map['C_ex_ante_source_plus_downstream']:.6f}, margin={margin:.6f}, max_quad_err={max_q:.3e}, ratio={margin / max(max_q, 1e-15):.1f}x")

    df_net = pd.DataFrame(net_rows)
    df_net.to_csv(OUT_DIR / "sec4_network_n24_repaired.csv", index=False)

    # 3. Publication Figure: 2-panel Section 4 summary
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), dpi=300)

    # Panel A: cRCT Power across realized LOD censoring (K=18/arm, ICC_log=0.10, shift=-0.35, 2000 reps)
    sub_alt = df_mc[(df_mc["regime"] == "ALT_LOGNORMAL_SHIFT") & (df_mc["k_per_arm"] == 18)].reset_index(drop=True)
    x_c = np.arange(len(sub_alt))
    x_lbls = [f"{r['target_censoring'].split('_')[1]}\n(B:{r['realized_cens_pct_B']:.0f}%/C:{r['realized_cens_pct_C']:.0f}%)" for _, r in sub_alt.iterrows()]
    w = 0.34
    y_a = sub_alt["arith_rej_rate"].values
    err_a = np.vstack([y_a - sub_alt["arith_rej_ci95_lo"].values, sub_alt["arith_rej_ci95_hi"].values - y_a])
    y_l = sub_alt["log_rej_rate"].values
    err_l = np.vstack([y_l - sub_alt["log_rej_ci95_lo"].values, sub_alt["log_rej_ci95_hi"].values - y_l])
    axes[0].bar(x_c - w / 2, y_a, width=w, yerr=err_a, capsize=3, color="#d95f02", label="Arithmetic cluster mean")
    axes[0].bar(x_c + w / 2, y_l, width=w, yerr=err_l, capsize=3, color="#0072b2", label="Log/GMR cluster mean")
    axes[0].axhline(0.80, color="black", ls="--", lw=0.9, alpha=0.6)
    axes[0].set_xticks(x_c)
    axes[0].set_xticklabels(x_lbls, fontsize=8.5)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("Rejection rate (Power; Wilson 95% MC CI)")
    axes[0].set_title("A. cRCT MC power vs realized LOD censoring\n(K=18/arm, n_mc=2000, ICC_log=0.10, ICC_arith=0.074)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.25)

    # Panel B: N=24 Network with separated random_policy_sample_sd error bars
    pol_order = ["A_baseline", "B_breadth_h025", "C_ex_ante_hub_plus_source", "C_ex_ante_source_plus_downstream", "C_random_depth_mean_20draws"]
    short_lbl = ["Baseline", "Breadth", "Hub+Src", "Src+Down", "Random\n(+-SD)"]
    x_n = np.arange(len(pol_order))
    for offset, mu_val, col in [(-0.18, 0.02, "#44aa99"), (0.18, 0.15, "#882255")]:
        sub_n = df_net[df_net["mu"] == mu_val].set_index("policy").loc[pol_order]
        vals = sub_n["total_J_H_avg"].values
        sds = np.nan_to_num(sub_n["random_policy_sample_sd"].values, nan=0.0)
        axes[1].bar(x_n + offset, vals, width=0.34, yerr=sds, capsize=3, color=col, label=f"mu = {mu_val:.2f}")
    axes[1].set_xticks(x_n)
    axes[1].set_xticklabels(short_lbl, fontsize=8.5)
    axes[1].set_ylabel("Total 24-site burden J (10^3 CFU/cm^2)")
    max_q_all = float(df_net["max_quad_err_H"].max())
    axes[1].set_title(f"B. Bounded N=24 two-ward network (ex ante heuristics)\nError bar = random-policy sample SD (max quad_err = {max_q_all:.2e})")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_1_5_sec4_crct_censoring_and_network.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_1_5_sec4_crct_censoring_and_network.pdf", bbox_inches="tight")
    plt.close(fig)

    print("\n=== cRCT MC CENSORING SUMMARY (K=18/arm, n_mc=2000) ===")
    cols_show = ["regime", "target_censoring", "realized_cens_pct_B", "realized_cens_pct_C", "arith_rej_rate", "log_rej_rate", "arith_cov_rate", "log_cov_rate", "log_cw_bias"]
    print(df_mc[df_mc["k_per_arm"] == 18][cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
