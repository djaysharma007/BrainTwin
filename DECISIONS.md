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
- **Git author config:** Local git had no `user.name` or `user.email` configured; set repo-local identity to `Dhananjay` / `djaysharma007@users.noreply.github.com` (derived from `PRD.md` and the repository URL). Update with `git config user.name` / `git config user.email` if desired.

## Phase 2: Baselines and evaluation
- **No scaling before PCA or site classifier:** Consistent with the decision not to apply extra scaling after ComBat, PCA (32 components) and the site-prediction `LogisticRegression` are fitted directly on Fisher-z training matrices.
- **Fingerprinting similarity metric:** Pearson correlation across features between each test subject's first-half representation and all valid test subjects' second-half representations (`half1 -> half2`). Reports top-1 accuracy, top-5 accuracy, mean rank (1 = exact self match), and chance accuracy (`1 / n_valid`).
- **Reconstruction correlation:** Computed per test subject (`pearsonr(x_true[i], x_pred[i])`), then averaged across subjects (alongside MSE, RMSE, MAE). For the training-average baseline, every test subject is compared against `train_X.mean(axis=0)`.
- **Site-prediction check:** `LogisticRegression(C=1.0, max_iter=1000, random_state=42)` fitted on `train` sites and evaluated on `test` sites separately on pre-ComBat and post-ComBat Fisher-z matrices. Reports accuracy, balanced accuracy, chance accuracy (`1 / n_test_sites`), and majority-class accuracy.

## Phase 3: CVAE training and evaluation
- **CPU PyTorch:** Installed CPU-only `torch` wheel (`https://download.pytorch.org/whl/cpu`) to match the CPU-only deployment target in `PRD.md`.
- **Conditioning covariates:** Age is standardized with training-set mean and standard deviation (`(age - train_mean) / train_std`) and paired with binary `sex_code` (`0=male`, `1=female`). Connectivity features themselves have no extra scaling after ComBat.
- **Loss formulation & β warmup:** `MSE(mean over batch and 6,670 features) + β * KL(sum over 32 latent dims, mean over batch)`. Because sum-over-latent KL scales differently from mean-over-features MSE, canonical ELBO corresponds to `β ≈ 1 / 6670 ≈ 1.5e-4`. Linear warmup over the first 30 epochs; early stopping (patience 25, max 200 epochs) begins only after warmup finishes so β ramp-up does not halt training prematurely.
- **Validation-only tuning:** Sweep `beta_max` in `(5e-5, 1e-4, 1.5e-4, 5e-4)` with Adam (`lr=1e-3`, batch size 32, dropout 0.3, seed 42), selecting the winner strictly by lowest validation reconstruction MSE. The test set is not used until final evaluation.
- **Display conversion for Pearson r:** As specified, model inference and the shift `x_sim = x + decode(z') - decode(z)` operate in Fisher-z space; displayed original, simulated, and difference matrices use `tanh(x)`, `tanh(x_sim)`, and `tanh(x_sim) - tanh(x)`.
- **Simulation direction & control checks:** Evaluated on all 125 test subjects across `α ∈ {0.0, 0.25, 0.5, 0.75, 1.0}`, reporting exact `α = 0` error (`max_abs_diff`), mean latent Euclidean distance `||z'(α) - c||_2`, reference window/count summary, and side-by-side change magnitudes for autistic vs typical test subjects at `α = 0.5` and `α = 1.0`.

## Phase 4: Simulation and API
- **Strict test-split access:** `GET /subjects`, `GET /subjects/{id}/connectivity`, and `POST /subjects/{id}/simulate` expose test subjects only. Requesting an unknown ID or a train/validation ID returns HTTP 404.
- **Matrix payloads:** Values are rounded to 6 decimals after `tanh` conversion (`pearson_r`) for compact JSON payloads while preserving exact equality between `original_matrix` and `simulated_matrix` and exact `0.0` across `difference_matrix` when `α = 0`.
- **Simulate response:** Returns `original_matrix`, `simulated_matrix`, `difference_matrix`, the 20 largest absolute changes (`top_changes`), `reference_group` (`sex`, `age_window_years`, `count`, `min_required`), latent distances before/after, and the fixed disclaimer string.
- **CORS:** Explicitly allows `http://localhost:5173` and `http://127.0.0.1:5173` for `GET` and `POST`.
- **Missing artifacts fail loudly:** Startup (`lifespan`) raises `FileNotFoundError` listing missing files if Phases 1–3 outputs are absent.

## Phase 5: Frontend
- **Dependencies:** Minimal set only — `react`, `react-dom`, `typescript`, `vite`, `@vitejs/plugin-react`, `tailwindcss`, `@tailwindcss/vite`, and `@fontsource/ibm-plex-sans` (weights 400 and 600 bundled locally, zero external CDN requests). No icon library, no chart library, no UI component kit.
- **Matrix rendering & colour scales:** Rendered with HTML5 `<canvas>` (`imageRendering: pixelated`) using exact token RGB stops (`#403D39` → `#FFFCF2` → `#EB5E28`). Original and Simulated matrices use fixed symmetric `[-1.00, +1.00]` Pearson `r`; Difference matrix uses fixed symmetric `[-0.25, +0.25]` Pearson `Δr` (clamped at ends in colour only; hover tooltip always shows exact un-clamped value). Scale `±0.25` was chosen from real `α = 1.0` test-set `|Δr|` distribution (median max `0.185`, p95 max `0.3695`, max `0.4503`).
- **Charts:** Flat inline SVG plots for training/validation MSE curves and simulation direction distance curve, using only design tokens and no gradients.
- **API base URL:** Defaults to `http://127.0.0.1:8000` and can be overridden with `VITE_API_BASE`.
- **Browser verification limit:** Automated Chrome visual inspection via `chrome_devtools` could not connect because Chrome remote debugging was not active (`DevToolsActivePort` missing). Live HTTP + CORS checks, TypeScript/Vite build, programmatic WCAG contrast calculation, and static anti-slop/terminology audits all passed.

## Part A: Twin personalisation (PRD Phase 7)
- **Diagnosis of v1 (`latent_dim=32, beta_max=1e-4`):** Only 5/32 dims had `KL > 0.1` (median posterior variance `0.802` test / `0.808` val), total KL was `4.40` (test), and between-subject output std was `0.4345` of true. Half-scan audit found no bugs (`half_test_ids` matched `test_ids`, full-vs-mean-half correlation `0.9964`, and all 4 similarity metrics reproduced the gap).
- **Validation half-scan matrices:** Computed from cached ABIDE I `.1D` files using the already-fitted `artifacts/combat_model.pkl` via `harmonizationApply`, leaving `artifacts/split.json` untouched (`125/125` valid, `0` excluded). Saved in `artifacts/val_half_scans.npz` and mirrored in `ml/preprocess.py` for clean reruns.
- **Resumable sweep & selection rule:** `ml/train.py` sweeps `latent_dim ∈ {32, 64, 128, 256}` × `beta_max ∈ {1e-6, 1e-5, 5e-5, 1e-4}` (16 configs, seed `42`), saving each checkpoint, history, and atomic `results.json` update immediately. Selected strictly on validation: highest half-scan top-1 accuracy, breaking ties by lowest validation MSE.
- **Winner & honest result:** Selected `d64_b1e-06` (`9/125` = `7.2%` val top-1, MSE `0.03804`, `64/64` active dims). Evaluated once on test: MSE improved slightly (`0.03795` → `0.03759`), KL rose `4.40` → `88.49` (`64/64` active, median posterior variance `0.064`), and test half-scan top-1 rose 3.5× (`2/125` → `7/125`, `5.6%`). It still loses to PCA-32 (`38/125`, MSE `0.02589`), matched PCA-64 (`47/125`, MSE `0.02274`), and raw matrices (`112/125`). Output std ratio remained `0.3967`, indicating `Dropout(0.3)` + 567 training subjects still heavily smooth the nonlinear decoder.
- **Disclosure:** Old v1 test results were backed up to `artifacts/metrics_v1.json` and explicitly flagged inside `metrics.json`, the Model report screen, the Limits screen, and `README.md` as having been seen prior to Part A tuning.
