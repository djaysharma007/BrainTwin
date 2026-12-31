# Decisions

Implementation choices made where PRD.md left details open.

## Setup and layout
- Repository root holds `ml/`, `backend/`, `frontend/`, `artifacts/`, `AGENTS.md`, `CLAUDE.md`, `README.md`, `PRD.md`, and `images/`.
- Raw ABIDE I downloads are stored in `data/abide/` (gitignored) instead of `~/nilearn_data`.
- Fixed random seed across split, numpy, scikit-learn, and PyTorch: `42`.
- Python environment: `.venv/` at repository root (Python 3.11.9). On Windows PowerShell, `npm.cmd` is used because `npm.ps1` is blocked by execution policy.

## Phase 1: Data and preprocessing
- **Missing / invalid phenotypic values:** Subjects with `NaN`, empty string, or ABIDE sentinel values (`-9999`, `<= 0` for `AGE_AT_SCAN`, `DX_GROUP` not in `{1, 2}`, `SEX` not in `{1, 2}`, empty `SITE_ID`) are excluded and logged in `artifacts/exclusions.csv`.
- **Diagnosis & sex codes:** In ABIDE I, `DX_GROUP == 1` maps to `autistic` and `2` maps to `typical`; `SEX == 1` maps to `male` and `2` maps to `female`.
- **ROI shape and correlation checks:** Subjects whose `rois_aal` array does not have 116 columns, has fewer than 2 time points, contains `NaN`/`Inf`, or has any region with zero variance (`std == 0`) are excluded and logged with the specific reason and affected region names/indices.
- **Stratified split for small strata:** Within each `(site, diagnosis)` cell, shuffle subject IDs with seed `42` (after sorting IDs for determinism), assign `round(0.15 * n)` to `validation` and `round(0.15 * n)` to `test`, and assign the remainder to `train`. Python's `round` (banker's rounding) is used consistently; for every cell size `n >= 1`, `train >= 1` is asserted, and every site is asserted to appear in `train`. Per-cell counts are saved in `artifacts/preprocessing_summary.json`. The split file `artifacts/split.json` is never overwritten once created.
- **Fisher z clipping:** Before `np.arctanh`, Pearson correlations are clipped to `[-1 + 1e-6, 1 - 1e-6]` strictly to avoid `inf` on rare exact ±1 off-diagonal pairs; any `NaN`/`Inf` remaining aborts/logs as exclusion.
- **ComBat (`neuroHarmonize`):** Fitted on `train` upper-triangle (6,670) Fisher-z vectors only, preserving `AGE_AT_SCAN` (continuous), `SEX` (binary 0/1), and `DX_GROUP` (binary 0/1) as covariates, with `SITE` set to `SITE_ID`. Validation, test, and test half-scan matrices are transformed with `harmonizationApply` using the fitted model. No extra scaling is applied after ComBat.
- **Half-scan matrices:** Each test subject's time series is split at `T // 2` into first half (`[:mid]`) and second half (`[mid:]`). If either half has a flat region (`std == 0`), NaN/Inf, or fewer than 2 time points, that subject is flagged and excluded from the fingerprinting check only (logged in `artifacts/half_scan_exclusions.csv` and `preprocessing_summary.json`). Both pre-ComBat and post-ComBat half-scan matrices are saved for valid test subjects.
- **AAL region names:** Loaded from `nilearn.datasets.fetch_atlas_aal(version="SPM12", data_dir="data/abide")` (nilearn 0.14.1 defaults to `3v2`, which does not match ABIDE PCP's 116 AAL indices `2001..9170`). Column order and index mapping are verified directly against every downloaded `.1D` file's header line.
- **Parallel prefetch for ABIDE `.1D` files:** `nilearn.datasets.fetch_abide_pcp` downloads files sequentially (~13 files/min on this connection, >1 hour total). `ml/download.py` prefetches the exact same S3 URLs using `ThreadPoolExecutor(max_workers=16)` into nilearn's cache folder with atomic `.tmp` renames, then calls `fetch_abide_pcp` verbatim to load them.
