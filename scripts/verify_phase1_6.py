#!/usr/bin/env python3
"""Executable manifest & canonical semantic array verifier for Phase 1.6.

Compares current generated artifacts against the immutable reference manifest
`results/phase1_6/EXPECTED_MANIFEST_PHASE1_6.json` (stored separately from the
runtime-generated `results/phase1_6/GENERATED_MANIFEST_PHASE1_6.json` to avoid
circular self-hashing).

Distinguishes:
- Deterministic files (CSV, JSON, PNG, NPZ): exact byte SHA-256 parity
  (with runtime-seconds fields stripped from JSON semantic checks so timing
  variations across machines do not break semantic verification).
- Metadata-variable PDFs: non-empty valid `%PDF-` header verification
  (no false byte-identity claim for matplotlib PDF timestamps).
- Canonical 801x801 arrays inside `P2_policy_envelope_801x801_arrays.npz`:
  exact array-byte SHA-256 parity.

Exits nonzero on ANY mismatch or missing file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_PATH = ROOT / "results" / "phase1_6" / "EXPECTED_MANIFEST_PHASE1_6.json"
GENERATED_PATH = ROOT / "results" / "phase1_6" / "GENERATED_MANIFEST_PHASE1_6.json"

DETERMINISTIC_FILES = [
    "results/phase1_6/sec1_pulsed/sec1_pulsed_51x51_closure.csv",
    "results/phase1_6/sec1_pulsed/sec1_pulsed_3rd_level_audit_cells.csv",
    "results/phase1_6/sec1_pulsed/fig_1_6_sec1_pulsed_closure.png",
    "results/phase1_6/sec2_policy_envelope/sec2_boundary_qualification_table.csv",
    "results/phase1_6/sec2_policy_envelope/sec2_policy_envelope_summary_1_6.json",
    "results/phase1_6/sec2_policy_envelope/P2_policy_envelope_801x801_arrays.npz",
    "results/phase1_6/sec2_policy_envelope/fig_1_6_sec2_p2_policy_envelope_801.png",
]

SEMANTIC_JSON_FILES = [
    "results/phase1_6/sec1_pulsed/sec1_pulsed_closure_summary.json",
]

PDF_FILES = [
    "results/phase1_6/sec1_pulsed/fig_1_6_sec1_pulsed_closure.pdf",
    "results/phase1_6/sec2_policy_envelope/fig_1_6_sec2_p2_policy_envelope_801.pdf",
]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def semantic_json_sha256(path: Path) -> str:
    """Hash JSON after removing wall-clock runtime fields so parity holds across machines."""
    obj = json.loads(path.read_text(encoding="utf-8"))
    cleaned = {k: v for k, v in obj.items() if not k.startswith("runtime_seconds")}
    canonical = json.dumps(cleaned, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def npz_array_hashes(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with np.load(path) as data:
        for k in sorted(data.files):
            arr = np.ascontiguousarray(data[k])
            out[k] = hashlib.sha256(arr.tobytes()).hexdigest()
    return out


def build_manifest() -> dict[str, Any]:
    det: dict[str, dict[str, Any]] = {}
    for rel in DETERMINISTIC_FILES:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing deterministic artifact: {rel}")
        det[rel] = {"sha256": file_sha256(p), "size_bytes": p.stat().st_size}

    sem: dict[str, str] = {}
    for rel in SEMANTIC_JSON_FILES:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing semantic JSON artifact: {rel}")
        sem[rel] = semantic_json_sha256(p)

    pdfs: dict[str, dict[str, Any]] = {}
    for rel in PDF_FILES:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing PDF artifact: {rel}")
        raw = p.read_bytes()
        pdfs[rel] = {
            "valid_pdf_header": raw.startswith(b"%PDF-"),
            "min_size_ok": len(raw) > 1000,
            "note": "PDF metadata timestamps vary across runs; verified by structure rather than byte hash.",
        }

    npz_p = ROOT / "results/phase1_6/sec2_policy_envelope/P2_policy_envelope_801x801_arrays.npz"
    arr_hashes = npz_array_hashes(npz_p)

    # Hard scientific invariants from pulsed closure summary
    s1 = json.loads((ROOT / "results/phase1_6/sec1_pulsed/sec1_pulsed_closure_summary.json").read_text(encoding="utf-8"))
    invariants = {
        "u_zero_false_positives_verified": s1["u_zero_false_positives_verified"],
        "no_competition_null_121_cells_positive_count": s1["no_competition_null_121_cells_positive_count"],
        "failed_cells_verified": s1["failed_cells_verified"],
        "sign_reversals_nominal_vs_verified": s1["sign_reversals_nominal_vs_verified"],
    }

    return {
        "schema_version": "phase1_6_manifest_v1",
        "deterministic_file_sha256": det,
        "semantic_json_sha256": sem,
        "canonical_801x801_npz_array_sha256": arr_hashes,
        "pdf_structural_checks": pdfs,
        "hard_scientific_invariants": invariants,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Phase 1.6 generated artifacts against immutable expected manifest.")
    parser.add_argument("--write-expected", action="store_true", help="Write the immutable EXPECTED_MANIFEST_PHASE1_6.json.")
    args = parser.parse_args()

    current = build_manifest()
    GENERATED_PATH.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")

    if args.write_expected:
        EXPECTED_PATH.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote immutable expected manifest: {EXPECTED_PATH}")
        return

    if not EXPECTED_PATH.exists():
        print(f"FAIL: Expected manifest missing: {EXPECTED_PATH}", file=sys.stderr)
        raise SystemExit(1)

    expected = json.loads(EXPECTED_PATH.read_text(encoding="utf-8"))
    mismatches: list[str] = []

    for rel, exp_info in expected["deterministic_file_sha256"].items():
        got = current["deterministic_file_sha256"].get(rel)
        if not got or got["sha256"] != exp_info["sha256"]:
            mismatches.append(f"DET_SHA256_MISMATCH: {rel} expected={exp_info['sha256']} got={got}")

    for rel, exp_h in expected["semantic_json_sha256"].items():
        got_h = current["semantic_json_sha256"].get(rel)
        if got_h != exp_h:
            mismatches.append(f"SEMANTIC_JSON_MISMATCH: {rel} expected={exp_h} got={got_h}")

    for arr_k, exp_h in expected["canonical_801x801_npz_array_sha256"].items():
        got_h = current["canonical_801x801_npz_array_sha256"].get(arr_k)
        if got_h != exp_h:
            mismatches.append(f"NPZ_ARRAY_MISMATCH: {arr_k} expected={exp_h} got={got_h}")

    for rel, pdf_info in current["pdf_structural_checks"].items():
        if not (pdf_info["valid_pdf_header"] and pdf_info["min_size_ok"]):
            mismatches.append(f"PDF_INVALID: {rel} -> {pdf_info}")

    for inv_k, inv_v in expected["hard_scientific_invariants"].items():
        if current["hard_scientific_invariants"].get(inv_k) != inv_v:
            mismatches.append(f"INVARIANT_MISMATCH: {inv_k} expected={inv_v} got={current['hard_scientific_invariants'].get(inv_k)}")

    if mismatches:
        print("PHASE 1.6 VERIFICATION FAILED:", file=sys.stderr)
        for m in mismatches:
            print(f"  - {m}", file=sys.stderr)
        raise SystemExit(1)

    print(
        f"PHASE 1.6 VERIFICATION PASSED: "
        f"{len(current['deterministic_file_sha256'])} deterministic files, "
        f"{len(current['semantic_json_sha256'])} semantic JSON, "
        f"{len(current['canonical_801x801_npz_array_sha256'])} canonical 801x801 arrays, "
        f"{len(current['pdf_structural_checks'])} PDFs, and all hard invariants MATCHED."
    )


if __name__ == "__main__":
    main()
