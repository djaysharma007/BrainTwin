# BrainTwin-ASD

Research web app that models individual functional brain connectivity from ABIDE I (116-region AAL atlas, 6,670 connections) with a conditional variational autoencoder (CVAE) and lets a researcher inspect networks in matrix and interactive 3D brain views or test a latent shift toward matched typical training subjects.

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

Note: `ml/requirements.txt` pins `torch==2.16.0+cpu`; install it from the PyTorch CPU index command above before installing the remaining packages in `ml/requirements.txt`.

## Run the offline pipeline

Raw data go into `data/abide/` and model/subject artifacts go into `artifacts/`. Both folders are gitignored and must never be committed. The generic 116-region SPM12 AAL template meshes in `frontend/public/brain/` contain no ABIDE subject data or model outputs and can be regenerated with `ml.build_meshes`.

```powershell
# 1. Download ABIDE I (CPAC, rois_aal, band-pass, no GSR, quality-checked),
#    filter flat regions, create frozen 70/15/15 split, compute full- and
#    half-scan Fisher-z matrices (validation and test), fit ComBat on train only.
.\.venv\Scripts\python.exe -m ml.preprocess

# 2. Compute training-average, PCA-32, fingerprinting, and pre/post-ComBat
#    site-prediction baselines.
.\.venv\Scripts\python.exe -m ml.evaluate

# 3. (Optional if regenerating v1 diagnosis/val half-scans on an existing split)
.\.venv\Scripts\python.exe -m ml.diagnose

# 4. Run resumable Part A validation-only sweep (latent_dim x beta_max, 16 configs),
#    select by validation half-scan top-1 accuracy then lowest validation MSE,
#    and evaluate the chosen model once on the test set.
.\.venv\Scripts\python.exe -u -m ml.train

# 5. Regenerate and verify the 116 SPM12 AAL 3D marching-cubes meshes.
.\.venv\Scripts\python.exe -m ml.build_meshes
```

`artifacts/split.json` is never overwritten once created. `ml.train` persists each finished config under `artifacts/part_a_sweep/` so a rerun skips completed configs.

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
- **Split:** 567 train, 125 validation, 125 test. All 20 sites appear in train. Validation and test half-scans: 125/125 valid each (0 excluded).
- **Part A disclosure:** The earlier v1 test results (`CVAE-32`, `beta_max=1e-4`) were seen before Part A tuning. Part A selection used validation data only (`latent_dim ∈ {32, 64, 128, 256}` × `beta_max ∈ {1e-6, 1e-5, 5e-5, 1e-4}`), choosing `d64_b1e-06` (`9/125` = 7.2% validation top-1, validation MSE `0.03804`, best epoch `70/95`), and evaluated it once on the test set.
- **Validation half-scan baselines (`n = 125`):** raw matrices `115/125` (92.0%), PCA-32 `41/125` (32.8%).

| Check | Result (test set, Fisher z) |
| --- | --- |
| Reconstruction MSE / `r` | Training avg `0.05071` (`r = 0.6884`) · PCA-32 `0.02589` (`r = 0.7972`) · PCA-64 `0.02274` (`r = 0.8237`) · v1 CVAE-32 `0.03795` (`r = 0.7075`) · v2 CVAE-64 `0.03759` (`r = 0.7093`) |
| Beats training average / PCA-32 / PCA-64 | Yes / No / No |
| Site prediction (20 sites, chance 5.0%, majority 20.0%) | Pre-ComBat 79.2% (balanced 65.6%) · Post-ComBat 7.2% (balanced 3.9%) |
| Half-scan fingerprinting (`n = 125`, chance 0.8%) | Raw 89.6% (112) · PCA-32 30.4% (38) · PCA-64 37.6% (47) · v1 CVAE-32 1.6% (2) · v2 CVAE-64 5.6% (7) |
| Latent collapse diagnosis (v1 → v2, test) | Total KL `4.40` → `88.49` · Active dims (`KL > 0.1`): `5/32` → `64/64` · Median posterior var `0.802` → `0.064` · Output std ratio `0.435` → `0.397` |
| Simulation at `alpha = 0` | Max absolute diff `0.00e+00` (Fisher z and Pearson `r`), pass |
| Simulation direction (`alpha` 0 → 1) | Mean L2 distance to `c`: `3.680 → 2.760 → 1.840 → 0.920 → 0.000`, monotonic |
| Control (`alpha = 1.0`, mean `\|delta r\|`) | Autistic `0.06280` (`n = 57`) · Typical group `0.06291` (`n = 68`) |

## 3D Brain meshes (Part B)

- Generated offline from `data/abide/aal_SPM12/aal/atlas/AAL.nii` (`91 × 109 × 91`, `axcodes=('L','A','S')`, `det=-8.0`): 116 meshes, 165,342 vertices, 331,108 triangles, 5.68 MB binary (`frontend/public/brain/aal_meshes.bin`).
- Verified: 116/116 match `artifacts/region_names.json` column order, every `_L` region has MNI `x < 0`, every `_R` region has MNI `x > 0`, every midline region has `|x| < 15 mm`, and all 116 meshes have positive outward signed volume.
- Both `Network` and `Simulate` screens include a `Matrix view | Brain view` toggle, Left / Right / Top / Reset camera buttons, hover tooltip, click selection, 10 strongest connection lines, and a searchable keyboard-accessible region list to reach inner structures.

## Limits

- Simulations are mathematical latent shifts, not predictions of real brain changes or therapy effects.
- Waking up all 64 latent dimensions raised CVAE fingerprinting 3.5× (`2/125` → `7/125`), but the CVAE still loses to PCA-32 (`38/125`), matched PCA-64 (`47/125`), and raw matrices (`112/125`). Reconstructed between-subject standard deviation remains ~40% of real data, consistent with strong smoothing from `Dropout(0.3)` and 567 training subjects.
- Autistic and typical group change magnitudes at `alpha = 1.0` are nearly identical (`0.06280` vs `0.06291` mean `|delta r|`).
- ComBat preserves age, sex, and dataset diagnosis group; harmonising validation and test matrices therefore uses their ABIDE dataset labels.
- ABIDE I is predominantly male (678 male, 139 female), so test reconstruction metrics are reported by sex on the Model report screen.
- ABIDE I is for non-commercial research use only (Di Martino et al., 2014; Preprocessed Connectomes Project).

See `DECISIONS.md` for implementation choices made where `PRD.md` left details open.
