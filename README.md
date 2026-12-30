# Sanitation Paradox — Ecological Competition, Resource Allocation, and Pulsed Cleaning Framework

Reproducible mathematical and computational code, verified numerical datasets, and figure/table generation scripts for:

> *"The sanitation paradox: when incremental environmental hygiene increases target microbial burden and how finite supplementary resources should be allocated"*
> Author: Onishi Tatsuki (ORCID: `0000-0001-7261-9062`)

## Scope, Modeling Assumptions, and Limitations

- **Mandatory baseline hygiene floor**: The control variable $h \in [0, 1]$ represents **incremental** supplementary hygiene above an established mandatory baseline standard ($h = 0$ is baseline hygiene, not absence of hygiene; $h = 1$ is maximal incremental model intensity, not sterilization).
- **Hypothetical proof-of-concept parameters**: Because the dimensionless competitive-release ratio $\Phi = (a_{HC} k_C) / (a_{CC} k_H)$ is not currently identifiable from audited environmental microbiology literature, all numerical evaluations use hypothetical proof-of-concept parameters.
- **No clinical or operational policy recommendation**: This repository contains abstract mathematical ecology and operations-research models only. It makes no claim of clinical efficacy, disease causation, or real-world sanitation policy guidance.
- **Numerical error qualification**: Inter-solver agreement (RK45, DOP853, Radau) and Richardson quadrature diagnostics provide empirical convergence evidence, not certified mathematical error bounds.
- **Public vs. private archive boundary**: This public repository contains core source code, unit/regression tests, verified scientific numerical inputs/manifests, reference provenance metadata (DOI/Crossref JSON), and scripts that regenerate all 5 publication figures (including the weighted $N=24$ network objective $J_w = \sum_{i=1}^{24} w_i \bar{H}_i$ with $\sum_i w_i = 27$) and quantitative tables. Unpublished manuscript prose (DOCX/PDF, title page, cover letter, and personal author declarations) is retained in the private submission archive only; public DOCX regeneration is intentionally not provided here.
- **Third-party full text excluded**: Copyrighted or NC-ND open-access full-text XML articles (e.g., Kotay et al. 2026, CC BY-NC-ND 4.0, `PMC13852261`) are never redistributed here; only machine-readable bibliographic provenance ledgers with persistent DOIs/PMCIDs and access metadata are included.

## System Prerequisites (Validated Environment)

- **Python**: `>= 3.10` (validated on Python `3.10.12`, Ubuntu Linux)
- **Authoritative pinned dependencies**: `requirements.lock` (key pinned versions: `numpy==2.2.6`, `scipy==1.15.3`, `pandas==2.3.3`, `matplotlib==3.10.9`, `PyYAML==6.0.5`, `pytest==9.2.0`)

## Portable Environment Setup (Zero Absolute Paths)

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip setuptools wheel
.venv/bin/pip install -r requirements.lock
.venv/bin/pip install --no-deps -e .
```

## Two Explicitly Separated Reproduction Modes

### Mode A — Fast Replay from Verified Frozen Numerical Inputs (~22 s)

Runs all 41 unit/regression tests, verifies the immutable numerical manifests and all 14 immutable scientific/reference inputs by SHA-256, regenerates the 38-entry complete-author BibTeX file, regenerates all 5 publication figures (PNG + PDF, including weighted $J_w$ Figure 5A), exports all quantitative CSV/JSON tables, and verifies exact output SHA-256 parity:

```bash
.venv/bin/python scripts/run_public_replay.py
```

*(Note: Matplotlib PDF output embeds nondeterministic timestamps; PNG figures, BibTeX, NPZ arrays, and CSV/JSON tables are verified deterministically by SHA-256.)*

### Mode B — Full Numerical Regeneration from Scratch (~8–10 min sequential)

Recomputes all underlying numerical datasets from scratch prior to running Mode A:

```bash
.venv/bin/python scripts/run_phase0.py
.venv/bin/python scripts/run_phase1_5_sec1_policy_envelope.py
.venv/bin/python scripts/run_phase1_5_sec2_pulsed.py
.venv/bin/python scripts/run_phase1_5_sec4_crct_and_network.py
.venv/bin/python scripts/run_all_phase1_6.py
.venv/bin/python scripts/run_public_replay.py
```

*(Cross-platform note: Floating-point BLAS/ODE tolerances may cause minor last-bit differences across OS/CPU architectures when running Mode B from scratch; semantic invariants and classification counts are checked in `tests/` and `scripts/verify_phase1_6.py`.)*

## Licensing

- **Author-owned code and scripts** (`src/`, `tests/`, `scripts/`, `config/`, `pyproject.toml`): **MIT License** — see [`LICENSE-CODE`](./LICENSE-CODE) (Copyright (c) 2026 Onishi Tatsuki).
- **Author-owned generated figures, numerical datasets, and tables** (`manuscript/phase2/figures/`, `results/`): **CC BY 4.0** — see [`LICENSE-DATA-FIGURES`](./LICENSE-DATA-FIGURES) (Copyright (c) 2026 Onishi Tatsuki).
- **Third-party bibliographic metadata** (`references/raw/`): Remains under original third-party terms; see [`LICENSE`](./LICENSE).

## Citation

See [`CITATION.cff`](./CITATION.cff) or use:

```bibtex
@software{onishi2026sanitation_paradox,
  author       = {Onishi, Tatsuki},
  title        = {Sanitation Paradox: Mathematical Modeling, Resource Allocation, and Pulsed Cleaning Code},
  year         = {2026},
  url          = {https://github.com/bougtoir/sanitation-paradox},
  note         = {ORCID: 0000-0001-7261-9062}
}
```
