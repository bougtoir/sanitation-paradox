#!/usr/bin/env python3
"""Phase 2.1: Recover complete verified bibliography (38 active references with full author lists
from archived Crossref/CDC metadata, valid BibTeX 'and' separators, and Bulletin of Mathematical
Biology author-year style) and generate 5 publication-grade figures (300 dpi PNG + compact PDF)
with explicit J_total vs J_mean separation and strict semantic alignment."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "manuscript" / "phase2"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 9.0,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.6,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_YELLOW = "#E69F00"
C_GRAY = "#666666"
C_DARK = "#222222"


def _initials(given: str) -> str:
    tokens = [t.strip(".") for t in re.split(r"[\s\-]+", given.strip()) if t.strip(".")]
    return "".join(t[0].upper() for t in tokens if t)


def _extract_year(msg: dict[str, Any], fallback_year: int) -> int:
    for field in ("published-print", "published", "issued", "published-online"):
        dp = msg.get(field, {}).get("date-parts")
        if dp and dp[0] and dp[0][0]:
            return int(dp[0][0])
    return int(fallback_year)


def _build_full_author_fields(msg: dict[str, Any], rid: str) -> tuple[str, str, str, str]:
    """Return (bibtex_author, bmb_authors_str, in_text_cite_prefix, sort_surname)."""
    if rid == "R33":
        inst = "Centers for Disease Control and Prevention"
        return (f"{{{inst}}}", "Centers for Disease Control and Prevention (CDC)", "CDC", "Centers for Disease Control and Prevention")

    authors = msg.get("author", [])
    if not authors:
        raise ValueError(f"Missing author array in raw Crossref JSON for {rid}")

    bib_parts = []
    bmb_parts = []
    fams = []
    for a in authors:
        fam = a.get("family", "").strip()
        giv = a.get("given", "").strip()
        if not fam:
            name = a.get("name", "Unknown").strip()
            bib_parts.append(f"{{{name}}}")
            bmb_parts.append(name)
            fams.append(name)
        else:
            bib_parts.append(f"{fam}, {giv}" if giv else fam)
            init = _initials(giv) if giv else ""
            bmb_parts.append(f"{fam} {init}".strip())
            fams.append(fam)

    bibtex_author = " and ".join(bib_parts)
    if len(bmb_parts) == 1:
        bmb_authors = bmb_parts[0]
        cite_prefix = fams[0]
    elif len(bmb_parts) == 2:
        bmb_authors = f"{bmb_parts[0]}, {bmb_parts[1]}"
        cite_prefix = f"{fams[0]} and {fams[1]}"
    else:
        bmb_authors = ", ".join(bmb_parts)
        cite_prefix = f"{fams[0]} et al."

    return (bibtex_author, bmb_authors, cite_prefix, fams[0])


def build_verified_bibliography() -> list[dict[str, Any]]:
    l16 = json.loads((ROOT / "references" / "raw" / "phase1_6" / "phase1_6_bibliography_acquisition_ledger.json").read_text(encoding="utf-8"))
    l2 = json.loads((ROOT / "references" / "raw" / "phase2" / "phase2_new_references_acquisition_ledger.json").read_text(encoding="utf-8"))

    raw_map: dict[str, dict[str, Any]] = {}
    for p in list((ROOT / "references" / "raw" / "phase1_6").glob("crossref_R*.json")) + list((ROOT / "references" / "raw" / "phase2").glob("crossref_R*.json")):
        rid = p.name.split("_")[1]
        raw_map[rid] = json.loads(p.read_text(encoding="utf-8")).get("message", {})

    base_entries = l16 + l2["records"]
    enriched: list[dict[str, Any]] = []
    for e in base_entries:
        rid = e.get("ref_id") or e.get("id")
        msg = raw_map.get(rid, {})
        bib_auth, bmb_auth, cite_prefix, sort_surname = _build_full_author_fields(msg, rid)
        if rid == "R33":
            year = 2024
            title = "Best Practices for Environmental Cleaning in Healthcare Facilities in Resource-Limited Settings"
            journal = "U.S. Centers for Disease Control and Prevention"
            volume = ""; issue = ""; pages = ""; publisher = ""
            doi = ""; url = e.get("url", "https://www.cdc.gov/healthcare-associated-infections/hcp/cleaning-global/index.html")
            is_book = False
        else:
            year = _extract_year(msg, 2026)
            title = (msg.get("title", [""])[0] if msg.get("title") else "").strip()
            title = re.sub(r"\s+", " ", title)
            journal = (msg.get("container-title", [""])[0] if msg.get("container-title") else "").strip()
            volume = str(msg.get("volume", "") or "").strip()
            issue = str(msg.get("issue", "") or "").strip()
            pages = str(msg.get("page", "") or msg.get("article-number", "") or "").strip()
            publisher = str(msg.get("publisher", "") or "").strip()
            doi = str(e.get("doi", "") or msg.get("DOI", "") or "").strip()
            url = f"https://doi.org/{doi}" if doi else str(e.get("url", "") or "").strip()
            is_book = msg.get("type", "") in ("monograph", "book") or rid in ("R02", "R27")

        # Format Springer Basic (Bulletin of Mathematical Biology published article style)
        if is_book:
            pub_str = publisher if publisher else journal
            bmb_line = f"{bmb_auth} ({year}) {title}. {pub_str}." + (f" https://doi.org/{doi}" if doi else "")
        elif rid == "R33":
            bmb_line = f"{bmb_auth} ({year}) {title}. {journal}. {url}"
        else:
            vol_str = f" {volume}" if volume else ""
            if volume and issue:
                vol_str = f" {volume}({issue})"
            pg_str = f":{pages}" if pages else ""
            bmb_line = f"{bmb_auth} ({year}) {title}. {journal}{vol_str}{pg_str}." + (f" https://doi.org/{doi}" if doi else "")

        enriched.append({
            "id": rid,
            "bib_key": f"{re.sub(r'[^A-Za-z0-9]', '', sort_surname)}{year}_{rid}",
            "bibtex_author": bib_auth,
            "bmb_authors": bmb_auth,
            "in_text_cite": f"{cite_prefix} {year}",
            "sort_key": (sort_surname.lower(), year, rid),
            "year": year,
            "title": title,
            "journal": journal,
            "publisher": publisher,
            "volume": volume,
            "issue": issue,
            "pages": pages,
            "doi": doi,
            "url": url,
            "is_book": is_book,
            "n_authors": len(msg.get("author", [])) if rid != "R33" else 1,
            "bmb_ref_line": bmb_line,
            "verified_status": e.get("status", "VERIFIED"),
        })

    # Verify zero duplicate in-text citation keys
    cites = [r["in_text_cite"] for r in enriched]
    assert len(cites) == len(set(cites)), f"Duplicate author-year cites: {cites}"

    # Sort alphabetically for Springer Basic / BMB style
    enriched_sorted = sorted(enriched, key=lambda x: x["sort_key"])

    # Write valid BibTeX with full author names separated by ' and '
    bib_lines = [
        "% Verified Phase 2.1 Bibliography (38 active references; complete author lists recovered from Crossref/CDC raw JSONs)",
        "% Quarantined IDs (Q_E3 PMC13182500, Q_E4 PMC7320708) strictly excluded.",
        "",
    ]
    for r in enriched_sorted:
        entry_type = "book" if r["is_book"] else ("misc" if r["id"] == "R33" else "article")
        bib_lines.append(f"@{entry_type}{{{r['bib_key']},")
        bib_lines.append(f"  author = {{{r['bibtex_author']}}},")
        bib_lines.append(f"  title = {{{{{r['title']}}}}},")
        if entry_type == "book":
            bib_lines.append(f"  publisher = {{{r['publisher'] or r['journal']}}},")
        elif entry_type == "article":
            bib_lines.append(f"  journal = {{{r['journal']}}},")
        else:
            bib_lines.append(f"  howpublished = {{{r['journal']}}},")
        bib_lines.append(f"  year = {{{r['year']}}},")
        if r["volume"]:
            bib_lines.append(f"  volume = {{{r['volume']}}},")
        if r["issue"]:
            bib_lines.append(f"  number = {{{r['issue']}}},")
        if r["pages"]:
            bib_lines.append(f"  pages = {{{r['pages']}}},")
        if r["doi"]:
            bib_lines.append(f"  doi = {{{r['doi']}}},")
        if r["url"]:
            bib_lines.append(f"  url = {{{r['url']}}},")
        bib_lines.append("}")
        bib_lines.append("")

    (OUT_DIR / "references_verified_phase2.bib").write_text("\n".join(bib_lines), encoding="utf-8")
    (OUT_DIR / "references_verified_phase2.json").write_text(
        json.dumps({"n_active": len(enriched_sorted), "style": "Bulletin of Mathematical Biology (Springer Basic author-year, alphabetical)", "entries": enriched_sorted}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[BIB] Wrote {len(enriched_sorted)} complete verified entries (zero 'et al.' truncation) to references_verified_phase2.bib")
    return enriched_sorted


def make_fig1_mechanism() -> None:
    df = pd.read_csv(ROOT / "results" / "phase0" / "feasibility_results" / "m0_dose_response_and_nulls.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.55), dpi=300)

    s1 = df[df["scenario"] == "competitive_release_peak"].sort_values("h")
    ax = axes[0]
    ax.plot(s1["h"], s1["H_eq_analytic"], color=C_ORANGE, lw=2.0, label=r"Harmful burden $H^\star(h)$")
    ax.plot(s1["h"], s1["C_eq_analytic"], color=C_BLUE, lw=1.8, ls="--", label=r"Competitor $C^\star(h)$")
    ax.plot(s1["h"], s1["total_load_ode"], color=C_GRAY, lw=1.5, ls=":", label=r"Total load $H^\star + C^\star$")
    ax.axhline(s1["H_eq_analytic"].iloc[0], color=C_DARK, lw=0.8, ls="-.", alpha=0.55, label=r"Baseline $H^\star(0)$")
    idx_pk = s1["H_eq_analytic"].idxmax()
    hp, Hp = float(s1.loc[idx_pk, "h"]), float(s1.loc[idx_pk, "H_eq_analytic"])
    ax.scatter([hp], [Hp], color=C_ORANGE, s=26, zorder=5)
    ax.annotate(f"Peak $h_C^{{\\mathrm{{ext}}}}={hp:.2f}$\n$H^\\star={Hp:.2f}$ (5.21x)",
                xy=(hp, Hp), xytext=(hp + 0.10, Hp - 0.11),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=C_DARK), fontsize=7.6)
    ax.set_title(r"A. Canonical competitive release ($\Phi=1.89>1$)", fontweight="bold")
    ax.set_xlabel("Incremental hygiene intensity $h$")
    ax.set_ylabel("Equilibrium burden (model units)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 0.85)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.22)

    ax = axes[1]
    null_specs = [
        ("null_no_competition", r"No competition ($a_{HC}=0$)", C_GREEN, "-"),
        ("null_symmetric_suppression", r"Symmetric removal ($\Phi\leq 1$)", C_BLUE, "--"),
        ("null_competitor_absent", r"Competitor absent ($C_0=0$)", C_PURPLE, "-."),
        ("null_immigration_dominant", "Immigration-dominant turnover", C_YELLOW, ":"),
    ]
    for sc, lbl, col, ls in null_specs:
        sub = df[df["scenario"] == sc].sort_values("h")
        if len(sub):
            ax.plot(sub["h"], sub["H_eq_ode"], color=col, lw=1.8, ls=ls, label=lbl)
    ax.set_title(r"B. Illustrative null scenarios (nonincreasing $H^\star$)", fontweight="bold")
    ax.set_xlabel("Incremental hygiene intensity $h$")
    ax.set_ylabel("Equilibrium harmful burden $H^\\star(h)$")
    ax.set_xlim(0, 1)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.2)
    ax.grid(True, alpha=0.22)

    ax = axes[2]
    comp = df[df["scenario"] == "compositional_artifact"].sort_values("h")
    ax2 = ax.twinx()
    l1 = ax.plot(comp["h"], comp["H_eq_analytic"], color=C_ORANGE, lw=2.0, label=r"Absolute $H^\star(h)$ (declines)")
    l2 = ax2.plot(comp["h"], comp["relative_share_H"], color=C_BLUE, lw=1.8, ls="--", label=r"Relative fraction $R_H(h)$ (rises)")
    ax.set_title(r"C. Same-target compositional bias ($\Phi=0.55<1$)", fontweight="bold")
    ax.set_xlabel("Incremental hygiene intensity $h$")
    ax.set_ylabel(r"Absolute burden $H^\star(h)$", color=C_ORANGE)
    ax2.set_ylabel(r"Relative fraction $H^\star/(H^\star+C^\star)$", color=C_BLUE)
    ax.set_xlim(0, 1)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="lower left", frameon=True, framealpha=0.92, fontsize=7.3)
    ax.grid(True, alpha=0.22)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig1_ecological_mechanism_and_nulls.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[FIG 1] Generated fig1_ecological_mechanism_and_nulls.{png,pdf}")


def make_fig2_policy_envelope() -> None:
    npz = np.load(ROOT / "results" / "phase1_6" / "sec2_policy_envelope" / "P2_policy_envelope_801x801_arrays.npz")
    summ = json.loads((ROOT / "results" / "phase1_6" / "sec2_policy_envelope" / "sec2_policy_envelope_summary_1_6.json").read_text(encoding="utf-8"))
    n10 = pd.read_csv(ROOT / "results" / "phase1_5" / "sec1_policy_envelope" / "sec1_canonical_policy_comparison_n10.csv")

    b_vals = npz["b_axis"]; g_vals = npz["gamma_axis"]
    pre_cat = npz["pre_equal_spend_category"]; env_cat = npz["env_le_budget_category"]
    extent = [float(b_vals[0]), float(b_vals[-1]), float(g_vals[0]), float(g_vals[-1])]

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.75), dpi=300)

    cmap_pre = ListedColormap([C_YELLOW, C_BLUE, C_GREEN, "#999999"])
    axes[0].imshow(pre_cat, origin="lower", extent=extent, aspect="auto", cmap=cmap_pre, vmin=0, vmax=3, interpolation="nearest", rasterized=True)
    axes[0].set_title(r"A. Forced-spend vs benchmark $A$ ($801\times 801$)", fontweight="bold")
    axes[0].set_xlabel(r"Per-site budget $b = B/N$")
    axes[0].set_ylabel(r"Cost curvature $\gamma$")
    eq = summ["equal_spend_baseline_categories"]
    axes[0].legend(handles=[
        Patch(facecolor=C_YELLOW, label=f"Benchmark A wins ({100*eq['A_only_area_frac']:.2f}%)"),
        Patch(facecolor=C_BLUE, label=f"Breadth B wins ({100*eq['B_only_area_frac']:.2f}%)"),
        Patch(facecolor=C_GREEN, label=f"C_full wins ({100*eq['C_full_only_area_frac']:.2f}%)"),
        Patch(facecolor="#999999", label=f"Ties ({100*eq['Ties_area_frac']:.2f}%)"),
    ], loc="upper left", fontsize=6.7, frameon=True, framealpha=0.93)

    env_mapped = np.zeros_like(env_cat, dtype=np.int8)
    env_mapped[env_cat == 2] = 0
    env_mapped[env_cat == 4] = 1
    env_mapped[env_cat == 5] = 2
    env_mapped[env_cat == 6] = 3
    env_mapped[(env_cat == 7) | (env_cat == 8)] = 4
    cmap_env = ListedColormap([C_BLUE, C_GREEN, "#66C2A5", C_YELLOW, "#999999"])
    axes[1].imshow(env_mapped, origin="lower", extent=extent, aspect="auto", cmap=cmap_env, vmin=0, vmax=4, interpolation="nearest", rasterized=True)
    axes[1].set_title(r"B. Policy envelope ($\leq B$; $A$ included)", fontweight="bold")
    axes[1].set_xlabel(r"Per-site budget $b = B/N$")
    axes[1].set_ylabel(r"Cost curvature $\gamma$")
    en = summ["inequality_budget_policy_envelope_categories"]
    axes[1].legend(handles=[
        Patch(facecolor=C_BLUE, label=f"Breadth B sole ({100*en['B_only_area_frac']:.2f}%)"),
        Patch(facecolor=C_GREEN, label=f"C_opt sole ({100*en['C_opt_strictly_beats_C_full_and_wins_area_frac']:.2f}%)"),
        Patch(facecolor="#66C2A5", label=f"Depth tie ({100*en['Depth_tie_C_full_eq_C_opt_wins_area_frac']:.2f}%)"),
        Patch(facecolor=C_YELLOW, label=f"A = C_opt tie ({100*en['Tie_A_and_C_opt_low_budget_area_frac']:.2f}%)"),
        Patch(facecolor="#999999", label=f"Other ties ({100*en['Other_ties_area_frac']:.2f}%)"),
    ], loc="upper left", fontsize=6.6, frameon=True, framealpha=0.93)

    ax = axes[2]
    ax.plot(n10["b_frac"], n10["J_A"], color=C_DARK, ls=":", lw=1.4, label="Benchmark A (cost 0)")
    ax.plot(n10["b_frac"], n10["J_B"], color=C_BLUE, lw=1.8, marker="o", ms=2.6, label="Breadth B (cost B)")
    ax.plot(n10["b_frac"], n10["J_C_full"], color=C_ORANGE, lw=1.5, ls="--", label=r"Forced $C_{\mathrm{full}}$ (cost B)")
    ax.plot(n10["b_frac"], n10["J_C_best"], color=C_GREEN, lw=2.0, marker="s", ms=2.5, label=r"Optional $C_{\mathrm{opt}}$ (= $J_{\mathrm{LP}}$)")
    r14 = n10[np.isclose(n10["b_frac"], 0.14)].iloc[0]
    ax.annotate(f"b=0.14 sawtooth:\n$C_{{full}}={r14['J_C_full']:.3f}$\n$C_{{opt}}={r14['J_C_best']:.3f}$",
                xy=(0.14, float(r14["J_C_full"])), xytext=(0.30, 1.38),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=C_ORANGE), fontsize=7.0)
    ax.set_title(r"C. Canonical $\gamma=1, N=10$ linecut ($J_{\mathrm{total}}$)", fontweight="bold")
    ax.set_xlabel(r"Per-site budget $b = B/N$")
    ax.set_ylabel(r"Total 10-site burden $J_{\mathrm{total}}$ (model units)")
    ax.set_xlim(0, 1)
    ax.legend(loc="upper right", fontsize=6.7, frameon=True, framealpha=0.93)
    ax.grid(True, alpha=0.22)

    fig.text(0.5, -0.02,
             "Native 801x801 grids (641,601 cells, unsmoothed; trapezoid area-weighted). Panel C plots J_total = sum_{i=1}^{10} H_i* (J_mean = J_total / 10). B=C_leave 401->801 est. 0.6242% (>0.5% target).",
             ha="center", fontsize=7.3, style="italic", color=C_DARK)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig2_policy_envelope_801x801.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[FIG 2] Generated fig2_policy_envelope_801x801.{png,pdf}")


def make_fig3_scaling() -> None:
    df = pd.read_csv(ROOT / "results" / "phase1_5" / "sec1_policy_envelope" / "sec1_finite_n_scaling_linecuts.csv")
    df1 = df[np.isclose(df["gamma"], 1.0)].copy()
    df1["sawtooth_excess_per_site"] = df1["J_C_full_per_site"] - df1["J_C_leave_per_site"]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.55), dpi=300)
    cols = {5: C_ORANGE, 10: C_YELLOW, 20: C_BLUE, 50: C_GREEN}
    Ns = [5, 10, 20, 50]
    max_saw, b04_exc = [], []
    for N in Ns:
        sub = df1[df1["N"] == N].sort_values("b_frac")
        axes[0].plot(sub["b_frac"], sub["sawtooth_excess_per_site"], color=cols[N], lw=1.4, label=f"$N = {N}$")
        max_saw.append(float(sub["sawtooth_excess_per_site"].max()))
        row04 = sub[np.isclose(sub["b_frac"], 0.40)].iloc[0]
        b04_exc.append(float(row04["J_B_per_site"] - row04["J_A_per_site"]))

    axes[0].set_title(r"A. Per-site residual sawtooth ($J_{\mathrm{mean},C_{\mathrm{full}}} - J_{\mathrm{mean},C_{\mathrm{leave}}}$)", fontweight="bold")
    axes[0].set_xlabel(r"Per-site budget $b = B/N$")
    axes[0].set_ylabel(r"Per-site mean burden excess ($J_{\mathrm{mean}}$)")
    axes[0].set_xlim(0, 1); axes[0].legend(loc="upper right", frameon=True); axes[0].grid(True, alpha=0.22)

    axes[1].plot(Ns, max_saw, color=C_ORANGE, marker="s", lw=2.0, label=r"Max residual sawtooth ($\leq O(1/N)$ bound)")
    axes[1].plot(Ns, b04_exc, color=C_BLUE, marker="o", lw=2.0, ls="--", label=r"Canonical Breadth excess at $b=0.40$ ($O(1)$ example)")
    axes[1].set_title(r"B. Scaling separation across site count $N$ ($J_{\mathrm{mean}}$)", fontweight="bold")
    axes[1].set_xlabel("Number of sites $N$")
    axes[1].set_ylabel(r"Per-site mean burden excess ($J_{\mathrm{mean}}$)")
    axes[1].set_xticks(Ns)
    axes[1].legend(loc="center right", frameon=True, fontsize=7.6)
    axes[1].grid(True, alpha=0.22)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig3_finite_n_scaling_and_sawtooth.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[FIG 3] Generated fig3_finite_n_scaling_and_sawtooth.{png,pdf}")


def make_fig4_pulsed() -> None:
    grid_df = pd.read_csv(ROOT / "results" / "phase1_6" / "sec1_pulsed" / "sec1_pulsed_51x51_closure.csv")
    cont_df = pd.read_csv(ROOT / "results" / "phase1_5" / "sec2_pulsed" / "sec2_matched_horizon_and_continuous_limit.csv")
    setup_df = pd.read_csv(ROOT / "results" / "phase1_5" / "sec2_pulsed" / "sec2_setup_cost_4way_comparison.csv")

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.65), dpi=300)

    u_vals = np.sort(grid_df["u"].unique())
    t_vals = np.sort(grid_df["tau_h"].unique())
    cls_map = {"TIE_ZERO": 0, "CLEAR_NEGATIVE": 1, "CLEAR_POSITIVE": 2}
    Z = np.zeros((len(t_vals), len(u_vals)), dtype=int)
    for _, r in grid_df.iterrows():
        iu = int(np.searchsorted(u_vals, r["u"]))
        it = int(np.searchsorted(t_vals, r["tau_h"]))
        Z[it, iu] = cls_map[r["verified_class"]]
    cmap_p = ListedColormap(["#BBBBBB", C_BLUE, C_ORANGE])
    axes[0].imshow(Z, origin="lower", extent=[u_vals[0], u_vals[-1], t_vals[0], t_vals[-1]], aspect="auto", cmap=cmap_p, vmin=0, vmax=2, interpolation="nearest", rasterized=True)
    axes[0].set_title(r"A. Pulsed $51\times 51$ finite-horizon $\Delta\bar{H}$", fontweight="bold")
    axes[0].set_xlabel(r"Time-averaged effort $u$")
    axes[0].set_ylabel(r"Pulse interval $\tau$ (h)")
    axes[0].legend(handles=[
        Patch(facecolor=C_ORANGE, label="Increased burden (1930/2550)"),
        Patch(facecolor=C_BLUE, label="Decreased burden (620/2550)"),
        Patch(facecolor="#BBBBBB", label="u=0 baseline (51/51)"),
    ], loc="upper right", fontsize=6.6, frameon=True, framealpha=0.92)

    ax = axes[1]
    for reg, col, lbl in [("Closed_system_lambda0", C_BLUE, r"Closed ($\lambda=0$)"), ("Open_system_eta0", C_ORANGE, r"Open ($\lambda>0, \eta=0$)")]:
        sub = cont_df[cont_df["model"] == reg].sort_values("tau_h")
        if len(sub):
            ax.loglog(sub["tau_h"], sub["abs_err_vs_continuous"], marker="o", ms=4.0, lw=1.8, color=col, label=lbl)
    taus_ref = np.array([1.0, 24.0])
    ax.loglog(taus_ref, 0.001 * taus_ref, ls=":", color=C_DARK, lw=1.1, label=r"$O(\tau)$ slope ref.")
    ax.set_title(r"B. Continuous-limit convergence ($\tau \to 0$)", fontweight="bold")
    ax.set_xlabel(r"Pulse interval $\tau$ (h, log)")
    ax.set_ylabel(r"$|\bar{H}_{\mathrm{pulsed}} - \bar{H}_{\mathrm{cont}}|$ (log)")
    ax.legend(loc="lower right", fontsize=7.0, frameon=True)
    ax.grid(True, which="both", alpha=0.22)

    ax = axes[2]
    s1 = setup_df[setup_df["cost_structure"] == "S1_normalized_full_site_cost_1"].copy()
    b3 = s1[np.isclose(s1["B_total"], 3.0) & s1["B_feasible"]].sort_values("c_setup_per_pulse")
    b8 = s1[np.isclose(s1["B_total"], 8.0) & s1["B_feasible"]].sort_values("c_setup_per_pulse")
    ax.plot(b3["c_setup_per_pulse"], b3["J_B_minus_J_C"], color=C_ORANGE, marker="s", lw=1.9, label=r"Low budget $B=3$ (shrinks $\to$ infeas.)")
    ax.plot(b8["c_setup_per_pulse"], b8["J_B_minus_J_C"], color=C_BLUE, marker="o", lw=1.9, label=r"High budget $B=8$ (widens)")
    ax.axhline(0, color=C_DARK, lw=0.8, ls="--", alpha=0.6)
    ax.set_title(r"C. Bidirectional setup-cost effect ($J_{\mathrm{total}}$)", fontweight="bold")
    ax.set_xlabel(r"Per-pulse setup cost $c_{\mathrm{setup}}$")
    ax.set_ylabel(r"Burden gap $J_{\mathrm{total},B} - J_{\mathrm{total},C}$")
    ax.legend(loc="upper right", fontsize=6.9, frameon=True)
    ax.grid(True, alpha=0.22)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig4_pulsed_cleaning_closure.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[FIG 4] Generated fig4_pulsed_cleaning_closure.{png,pdf}")


def make_fig5_network_crct() -> None:
    net_df = pd.read_csv(ROOT / "results" / "phase1_5" / "sec4_network_crct" / "sec4_network_n24_repaired.csv")
    mc_df = pd.read_csv(ROOT / "results" / "phase1_5" / "sec4_network_crct" / "sec4_crct_mc_censoring_repaired.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.85), dpi=300)

    ax = axes[0]
    order = ["A_baseline", "B_breadth_h025", "C_ex_ante_hub_plus_source", "C_ex_ante_source_plus_downstream", "C_random_depth_mean_20draws"]
    labels = ["Benchmark A\n(cost 0)", "Breadth B\n(cost 6)", "Depth:\nHub+Src", "Depth:\nSrc+Down", "Random Depth\n(20 draws)"]
    x = np.arange(len(order))
    w = 0.36
    w02 = net_df[np.isclose(net_df["mu"], 0.02)].set_index("policy").loc[order]
    w15 = net_df[np.isclose(net_df["mu"], 0.15)].set_index("policy").loc[order]
    ax.bar(x - w/2, w02["total_J_H_avg"], width=w, color=C_BLUE, label=r"Weak coupling ($\mu=0.02$)", yerr=w02["random_policy_sample_sd"].fillna(0.0), capsize=3)
    ax.bar(x + w/2, w15["total_J_H_avg"], width=w, color=C_ORANGE, label=r"Strong coupling ($\mu=0.15$)", yerr=w15["random_policy_sample_sd"].fillna(0.0), capsize=3)
    ax.set_title(r"A. $N=24$ two-ward network (weighted $J_w$ heuristics)", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel(r"Weighted burden $J_w = \sum w_i \bar{H}_i$ ($\sum w_i = 27$)")
    ax.legend(loc="upper right", fontsize=7.4, frameon=True)
    ax.grid(True, axis="y", alpha=0.22)

    ax = axes[1]
    alt = mc_df[mc_df["regime"] == "ALT_LOGNORMAL_SHIFT"].copy()
    cens_order = ["negligible_0pct", "mild_5pct", "moderate_20pct", "heavy_40pct"]
    cx = np.arange(len(cens_order))
    for k, col, ls_a in [(12, C_BLUE, "--"), (18, C_GREEN, "--")]:
        sub = alt[alt["k_per_arm"] == k].set_index("target_censoring").loc[cens_order]
        ax.errorbar(cx, sub["log_rej_rate"],
                    yerr=[sub["log_rej_rate"] - sub["log_rej_ci95_lo"], sub["log_rej_ci95_hi"] - sub["log_rej_rate"]],
                    color=col, lw=1.9, marker="o", ms=4.2, capsize=3, label=f"$K={k}$/arm, Log/GMR estimand")
        ax.errorbar(cx, sub["arith_rej_rate"],
                    yerr=[sub["arith_rej_rate"] - sub["arith_rej_ci95_lo"], sub["arith_rej_ci95_hi"] - sub["arith_rej_rate"]],
                    color=C_ORANGE if k == 18 else C_SKY, lw=1.5, ls=ls_a, marker="s", ms=3.8, capsize=3, label=f"$K={k}$/arm, Arith-mean estimand")
    ax.axhline(0.80, color=C_DARK, lw=0.8, ls=":", alpha=0.6)
    ax.set_title(r"B. Hypothetical cRCT power (LOD/2 sensitivity, $\Delta_{\log}=-0.35$)", fontweight="bold")
    ax.set_xticks(cx); ax.set_xticklabels(["0%", "5%", "20%", "40%"])
    ax.set_xlabel("Target baseline LOD censoring (C arm up to 57.4%)")
    ax.set_ylabel("Rejection rate (Wilson 95% CI, $n_{MC}=2000$)")
    ax.set_ylim(0.45, 0.92)
    ax.legend(loc="lower left", fontsize=7.0, frameon=True)
    ax.grid(True, alpha=0.22)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig5_network_and_crct_planning.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[FIG 5] Generated fig5_network_and_crct_planning.{png,pdf}")


def main() -> None:
    build_verified_bibliography()
    make_fig1_mechanism()
    make_fig2_policy_envelope()
    make_fig3_scaling()
    make_fig4_pulsed()
    make_fig5_network_crct()
    print("\nALL PHASE 2.1 BIBLIOGRAPHY & 5 PUBLICATION FIGURES GENERATED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
