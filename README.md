# BrainTwin-ASD

Research web app that models individual functional brain connectivity from ABIDE I (116-region AAL atlas, 6,670 connections) with a conditional variational autoencoder (CVAE) and lets a researcher test a latent shift toward matched typical training subjects.

Model-generated hypothesis. Not a diagnosis or a treatment prediction.

## Prerequisites

- Python 3.11
- Node.js (tested with Node 26.15.0)
- On Windows PowerShell, use `npm.cmd` if script execution policy blocks `npm.ps1`.

## Setup

Create a virtual environment at the repository root and install Python packages (CPU-only PyTorch):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\pip.exe install -r ml/requirements.txt
.\.venv\Scripts\pip.exe install -r backend/requirements.txt
```

Install frontend packages:

```powershell
Set-Location frontend
npm.cmd ci
Set-Location ..
```

Note: `ml/requirements.txt` pins `torch==2.16.0+cpu`; install it from the PyTorch CPU index command above before installing the remaining packages in `ml/requirements.txt` (or pass `--extra-index-url https://download.pytorch.org/whl/cpu`).

## Run the offline pipeline

Raw data go into `data/abide/` and outputs go into `artifacts/`. Both folders are gitignored and must never be committed.

```powershell
# 1. Download ABIDE I (CPAC, rois_aal, band-pass, no GSR, quality-checked),
#    filter flat regions, create frozen 70/15/15 split, compute full- and
#    half-scan Fisher-z matrices, fit ComBat on training data only.
.\.venv\Scripts\python.exe -m ml.preprocess

# 2. Compute training-average, PCA-32, fingerprinting, and pre/post-ComBat
#    site-prediction baselines.
.\.venv\Scripts\python.exe -m ml.evaluate

# 3. Tune beta_max on validation only, train the CVAE, and evaluate all checks
#    on the untouched test set.
.\.venv\Scripts\python.exe -m ml.train
```

`artifacts/split.json` is never overwritten once created.

## Run tests and the web app

Run the backend API tests (against real artifacts):

```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests/test_api.py -v
```

Start the FastAPI backend (CPU only, no training at request time):

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In a second terminal, start the React frontend:

```powershell
Set-Location frontend
npm.cmd run dev -- --host 127.0.0.1 --port 5173
```

Open `http://127.0.0.1:5173`. To build the frontend bundle instead:

```powershell
Set-Location frontend
npm.cmd run build
```

Override the API URL if needed with `VITE_API_BASE` (default `http://127.0.0.1:8000`).

## Results (ABIDE I, seed 42)

- **Data:** 871 quality-checked recordings fetched; 54 excluded for flat (zero-variance) AAL regions; 817 kept across 20 sites (377 autistic, 440 typical group; 678 male, 139 female).
- **Split:** 567 train, 125 validation, 125 test. All 20 sites appear in train. All 125 test subjects passed the half-scan check (0 excluded).
- **Validation sweep (`beta_max`):** `5e-5` (val MSE 0.03948), `1e-4` (0.03807, selected, best epoch 185/200), `1.5e-4` (0.03995), `5e-4` (0.03971).

| Check | Result |
| --- | --- |
| Reconstruction (test, Fisher z) | Training avg MSE 0.05071 (`r` = 0.6884) · PCA-32 MSE 0.02589 (`r` = 0.7972) · CVAE MSE 0.03795 (`r` = 0.7075) |
| Beats training average / PCA-32 | Yes / No |
| Site prediction (test, 20 sites, chance 5.0%, majority 20.0%) | Pre-ComBat 79.2% (balanced 65.6%) · Post-ComBat 7.2% (balanced 3.9%) |
| Half-scan fingerprinting (`n` = 125, chance 0.8%) | Raw 89.6% (112) · PCA-32 30.4% (38) · CVAE 1.6% (2) |
| Simulation at `alpha = 0` | Max absolute diff 0.00e+00 (Fisher z and Pearson `r`), pass |
| Simulation direction (`alpha` 0 → 1) | Mean L2 distance to `c`: 1.513 → 1.134 → 0.756 → 0.378 → 0.000, monotonic |
| Control (`alpha = 1.0`, mean `\|delta r\|`) | Autistic 0.06999 (`n` = 57) · Typical group 0.06546 (`n` = 68) |

## Limits

- Simulations are mathematical latent shifts, not predictions of real brain changes or therapy effects.
- The CVAE improves over predicting the training average but does not beat linear PCA-32, and its latent mean fingerprints only 2 of 125 test subjects.
- Autistic and typical group change magnitudes at `alpha = 1.0` are close (0.070 vs 0.065 mean `|delta r|`).
- ComBat preserves age, sex, and dataset diagnosis group; harmonising validation and test matrices therefore uses their ABIDE dataset labels.
- ABIDE I is predominantly male (678 male, 139 female), so test reconstruction metrics are reported by sex on the Model report screen.
- ABIDE I is for non-commercial research use only (Di Martino et al., 2014; Preprocessed Connectomes Project).

See `DECISIONS.md` for implementation choices made where `PRD.md` left details open.
