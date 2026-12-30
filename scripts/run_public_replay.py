#!/usr/bin/env python3
"""Single-command public scientific replay entrypoint (Mode A: fast replay from verified frozen inputs).

Executes:
1) Full pytest suite (41 unit & regression tests),
2) Phase 1.6 immutable manifest & 801x801 canonical array verifier,
3) Immutable scientific input verification (all 14 consumed CSV/JSON/NPZ & reference metadata files),
4) Regeneration of 38 verified complete-author BibTeX entries + all 5 publication figures (including weighted J_w Fig 5A),
5) Regeneration of all reported quantitative tables (CSV + deterministic JSON summary),
6) Exact SHA-256 verification of all regenerated PNG figures, BibTeX, and quantitative tables against expected manifest.

Note: Unpublished manuscript prose (DOCX/PDF, title page, cover letter, personal declarations) is retained
in the private submission archive only and is intentionally excluded from this public scientific replay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IN_MANIFEST = ROOT / "results" / "manifests" / "EXPECTED_INPUT_MANIFEST_PUBLIC.json"
OUT_MANIFEST = ROOT / "results" / "manifests" / "EXPECTED_OUTPUT_MANIFEST_PUBLIC.json"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(label: str, cmd: list[str]) -> None:
    print(f"\n=== [{label}] {' '.join(cmd)} ===", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def collect_output_summary() -> dict[str, object]:
    fig_dir = ROOT / "manuscript" / "phase2" / "figures"
    tbl_dir = ROOT / "results" / "public_tables"
    bib_path = ROOT / "manuscript" / "phase2" / "references_verified_phase2.bib"
    fig_hashes = {
        p.name: sha256(p)
        for p in sorted(fig_dir.glob("fig*.png"))
    }
    pdf_valid = {
        p.name: (p.read_bytes().startswith(b"%PDF-") and p.stat().st_size > 1000)
        for p in sorted(fig_dir.glob("fig*.pdf"))
    }
    table_hashes = {
        p.name: sha256(p)
        for p in sorted(tbl_dir.glob("table*.csv"))
    }
    summary_path = tbl_dir / "public_quantitative_summary.json"
    return {
        "bibtex_sha256": sha256(bib_path),
        "figure_png_sha256": fig_hashes,
        "figure_pdf_valid": pdf_valid,
        "table_csv_sha256": table_hashes,
        "quantitative_summary_sha256": sha256(summary_path),
        "pdf_note": "Matplotlib PDF metadata timestamps can vary; PNGs, BibTeX, and CSV/JSON tables are verified by exact SHA-256.",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-expected", action="store_true", help="Write expected public output manifest")
    args = ap.parse_args()

    t0 = time.perf_counter()
    py = sys.executable

    run("1. Full Pytest Suite (41 tests)", [py, "-m", "pytest", "-q"])
    run("2. Phase 1.6 Immutable Manifest & 801x801 Array Verifier", [py, "scripts/verify_phase1_6.py"])

    print("\n=== [3. Verify All 14 Immutable Scientific Inputs] ===", flush=True)
    expected_in = json.loads(IN_MANIFEST.read_text(encoding="utf-8"))
    for rel, meta in sorted(expected_in.items()):
        p = ROOT / rel
        assert p.exists(), f"Missing immutable input: {rel}"
        h = sha256(p)
        assert h == meta["sha256"], f"Input SHA-256 mismatch for {rel}: {h} != {meta['sha256']}"
    print(f"[OK] All {len(expected_in)} immutable scientific/reference inputs matched exact SHA-256.")

    run("4. Regenerate 38 Verified BibTeX & 5 Publication Figures", [py, "scripts/build_phase2_bib_and_figures.py"])
    run("5. Export Quantitative Tables (CSV + JSON)", [py, "scripts/export_public_quantitative_tables.py"])

    print("\n=== [6. Verify Regenerated Figures, BibTeX & Quantitative Tables] ===", flush=True)
    actual_out = collect_output_summary()
    if args.write_expected:
        OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        OUT_MANIFEST.write_text(json.dumps(actual_out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote {OUT_MANIFEST.relative_to(ROOT)}")
    else:
        expected_out = json.loads(OUT_MANIFEST.read_text(encoding="utf-8"))
        assert actual_out == expected_out, (
            f"Public output manifest mismatch!\nExpected: {json.dumps(expected_out, indent=2)}\n"
            f"Actual: {json.dumps(actual_out, indent=2)}"
        )
        print("[OK] All 5 figure PNGs, 5 PDFs, 38-entry BibTeX, 5 quantitative CSV tables, and JSON summary MATCHED.")

    dt = time.perf_counter() - t0
    print(f"\nALL PUBLIC SCIENTIFIC REPLAY STEPS PASSED in {dt:.2f}s.")


if __name__ == "__main__":
    main()
