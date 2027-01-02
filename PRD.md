# BrainTwin-ASD: Product requirements

Dec 31, 2026 · @Dhananjay

## Overview

BrainTwin-ASD is a research web app that models one person’s functional brain connectivity and simulates how it could differ. It does not diagnose, treat or predict therapy outcomes.

**Problem.** Group averages hide how much individual autistic brains differ. The app lets a researcher inspect one person’s network and test a defined “what if” on it.

**User.** A student or researcher exploring ABIDE subjects. The question they bring: *which connections of this person would change if their network moved toward the typical range for their age and sex?*

**Version 1 must**

- Turn ABIDE I recordings into one connectivity matrix per subject.
- Train a conditional variational autoencoder (CVAE) that rebuilds those matrices.
- Let a user pick a test subject, set a simulation strength and compare original with simulated in matrix and 3D brain views.
- Report model quality against simple baselines, including results that look bad.

**Not in version 1:** login, database, file upload, patient data, chatbot, diagnosis classifier, mobile app.

**Stretch goals:** external testing on ABIDE II, then a comparison with a second brain atlas.

## Data and preprocessing

Version 1 uses [ABIDE I from the Preprocessed Connectomes Project](https://nilearn.github.io/dev/modules/description/ABIDE_pcp.html): 539 autistic and 573 typical participants before quality filtering, for non-commercial research. About 870 remain after filtering; the pipeline must log the exact count.

**Download** with [`nilearn.datasets.fetch_abide_pcp`](https://nilearn.github.io/dev/modules/generated/nilearn.datasets.fetch_abide_pcp.html): `pipeline="cpac"`, `derivatives=["rois_aal"]`, `band_pass_filtering=True`, `global_signal_regression=False`, `quality_checked=True`.

The AAL atlas gives 116 named regions and 6,670 connections per person. Names make the interface readable, and there are fewer features than with a 200-region atlas (19,900).

**Pipeline, in order**

1. Drop subjects with missing diagnosis, age, sex or site, or with a flat (zero-variance) region. Log each exclusion and its reason.
2. Split by subject into 70% train, 15% validation and 15% test, stratified by site and diagnosis. Save the IDs to a file and never reshuffle.
3. Compute Pearson correlation between every pair of regions, then apply the Fisher z transform.
4. Keep the upper triangle as a vector of 6,670 values.
5. Fit ComBat site correction on the training set only, preserving age, sex and diagnosis. Apply the fitted model to validation and test, plus first-half and second-half matrices for both validation and test subjects (excluding flat half-scan subjects from fingerprinting only, logging each exclusion).

Raw data is never committed to the repository.

## Model, simulation and evaluation

The twin is a person’s position in the CVAE’s latent space, conditioned on age and sex. Site is handled by ComBat, so it is not a model input.

**Starting architecture** (tune on validation only): encoder 6,670 → 512 → 128 → `latent_dim` latent values; mirrored decoder; dropout 0.3; loss = mean squared error + β × KL divergence, with β warmed up from 0; early stopping; fixed random seed.

**Personalisation tuning (Part A):** Before tuning, diagnose latent collapse (KL per dimension, active dimensions, between-subject output variance, and half-scan comparison audit). Keeping the split file unchanged, sweep `beta_max` in `{1e-6, 1e-5, 5e-5, 1e-4}` and `latent_dim` in `{32, 64, 128, 256}` using validation data only: choose the configuration with the highest validation half-scan identification accuracy, breaking ties by lowest validation reconstruction MSE. Evaluate the chosen model on the test set once, reporting old and new results and stating clearly that the earlier test results were seen before this change.

**Simulation**

1. Encode the subject to `z` (use the mean, so results repeat exactly).
2. Find `c`, the average `z` of typical training subjects of the same sex within ±3 years. Widen the age window until at least 20 match, and show the window and count used.
3. Shift: `z' = z + α (c − z)`, where the user sets `α` from 0 to 1.
4. Show `x + decode(z') − decode(z)`. Adding only the decoded difference means `α = 0` returns the original exactly.

**Evaluation on the test set**

| Check | Method | Pass condition |
| --- | --- | --- |
| Reconstruction | Error and correlation between real and rebuilt | Beats predicting the training average |
| Against PCA | Same 32 dimensions (and matched `latent_dim` if > 32) | Reported either way |
| Is the twin personal? | Build from the first half of a scan; find the same person among second halves | Well above chance, compared with PCA and raw matrices |
| Simulation at zero | α = 0 | Output equals input |
| Simulation direction | α from 0 to 1 | Latent distance to `c` falls steadily |
| Control | Run on typical subjects | Change sizes reported beside autistic subjects |

These checks show that the model behaves consistently. None of them shows that a simulated change would happen in a real brain.

## Features and screens

The app opens straight on the subject list. There is no landing page, hero section or sign-up.

| Screen | What it shows | What the user does |
| --- | --- | --- |
| Subjects | Table of test subjects: ID, site, age, sex, dataset group | Sort, filter, open one |
| Network | 116 × 116 matrix with plain region names; interactive 3D Brain view (`three`, `@react-three/fiber`, `@react-three/drei`) with fsaverage6 cortex (sulcal shading), smoothed deep/cerebellum/vermis meshes, and Harvard-Oxford brainstem (grey, no data); strongest connections | Toggle Matrix / Brain view; Surface, Deep and Split views; Left, Right, Top, Front, Back, Reset cameras; click or search list; top 5 (or 10) curved tube connections with labelled ends |
| Simulate | Original, simulated and difference matrices; interactive 3D Brain view with Original / Change toggle coloured by mean absolute connection change with labelled legend (including no-data grey swatch and L/R marks); table of the 20 largest changes | Toggle Matrix / Brain view and Original / Change; Surface, Deep and Split views; set α with a slider or number box; inspect 10 strongest connections (original, simulated, change); export CSV |
| Model report | Metrics, baselines, training curves, split sizes by site and sex | Read |
| Limits | What the model cannot tell you, data source and terms | Read |

**Rules for every screen**

- The Simulate screen always shows: “Model-generated hypothesis. Not a diagnosis or a treatment prediction.”
- The diagnosis group is labelled as coming from the dataset. The app never predicts it.
- Use neutral words: “autistic” and “typical group”, never “abnormal”, “healthy”, “damaged”, “fix” or “cure”.
- 3D Brain view uses an offline-built anatomical atlas: `fsaverage6` pial cortical surfaces (nilearn/FreeSurfer, transformed MNI305 → MNI152 and painted with SPM12 AAL cortical regions, shaded with sulcal depth), Taubin-smoothed marching-cubes meshes for deep subcortical regions, cerebellum and vermis from the same SPM12 AAL volume, and a smoothed Harvard-Oxford subcortical brainstem mesh (flat grey, non-clickable, labelled “Not in this dataset”). No stacked transparency, no wireframes, solid orange selection with dark outline and plain region-name label, curved tubes for top 5 (toggleable to 10) connections, flat design-token colours, matte lighting, no glow, no auto-rotation, L/R orientation marks, legend with grey no-data swatch, and a searchable keyboard-accessible region list.
- Show loading, empty, error and long-name states.

## Architecture, API and repository

The web app never trains anything: it loads saved files and runs the model on a CPU.

![Diagram: Training runs offline; the app only reads its outputs (system architecture)](images/chart-9964f330dcadbf8a.png)

+ Offline, run once
+ ABIDE I · region time series
+ ml/ pipeline · matrices, ComBat, training
+ artifacts/ · model, matrices, metrics
+ Web app, every request
+ React frontend · five screens
+ FastAPI backend · encode, shift, decode
+ ABIDE I → ml/ pipeline
+ ml/ pipeline → artifacts/
+ artifacts/ → FastAPI backend
+ React frontend ↔ FastAPI backend: JSON over HTTP

**Stack:** Python, nilearn, PyTorch, neuroHarmonize (ComBat), scikit-image (marching cubes offline), FastAPI, React with TypeScript and Vite, Tailwind with the tokens below, Three.js (`three`, `@react-three/fiber`, `@react-three/drei`). No database.

| Endpoint | Returns |
| --- | --- |
| `GET /subjects` | Test subjects and their details |
| `GET /subjects/{id}/connectivity` | Original matrix and region names |
| `POST /subjects/{id}/simulate` with `{alpha}` | Simulated values, top changes, reference group window and size |
| `GET /report` | Metrics and split summary |

An unknown ID returns 404 and `alpha` outside 0 to 1 returns 422. Target response time for a simulation: under 1 second.

```text
braintwin/
  ml/          download, preprocess, split, train, evaluate
  backend/     FastAPI app and tests
  frontend/    React app
  artifacts/   generated files (not committed)
  AGENTS.md    rules for the coding agent
  README.md
```

## Design system

The interface should read like a lab instrument: mostly neutral, dense, with orange marking only what the user changed or can act on.

| Token | Hex | Use |
| --- | --- | --- |
| `paper` | #FFFCF2 | Page background |
| `stone` | #CCC5B9 | Borders, dividers, disabled fills |
| `graphite` | #403D39 | Secondary text, negative end of matrix scale |
| `ink` | #252422 | Body text, top bar |
| `signal` | #EB5E28 | Primary button, slider, selection, positive end of matrix scale |

**Contrast limits** (calculated WCAG ratios)

- Ink on paper is 15.1:1 and graphite on paper 10.5:1. Use these for text.
- Orange on paper is only 3.3:1, so never use it for small text.
- A button with an orange fill takes ink text (4.55:1), not cream.
- Orange on stone is 2.0:1. Never pair them.

**Matrix colours:** graphite (negative) → paper (zero) → orange (positive), on a fixed symmetric scale with a labelled legend. Show values on hover so colour is not the only cue.

**Type:** IBM Plex Sans, self-hosted, weights 400 and 600, tabular figures in tables. No serif headings and no monospace labels.

**Layout:** top bar with text navigation, left-aligned content, 8 px spacing steps, 4 px corners, 1 px stone borders, no shadows except on tooltips.

**Icons:** prefer words. **Motion:** only to show a value changing, and respect reduced-motion settings.

## Anti-slop rules

Slop is a default nobody chose, so every item below is banned unless this document asks for it. No checklist can guarantee a project never looks AI-made; review each screen by eye as well.

| Area | Banned | Do instead |
| --- | --- | --- |
| Colour | Purple or blue gradients, gradient text, glows, blobs, glass blur | The five tokens, flat |
| Layout | Centred hero, three icon cards, cards inside cards, big-number stat tiles | Tables and working controls first |
| Components | Untouched shadcn look, large rounded corners, shadows everywhere, pill badges, pulsing dots | 4 px corners, borders, spacing |
| Type | Inter, all-caps labels, monospace labels, one accented word in a heading | Sentence case in IBM Plex Sans |
| Imagery | Emoji, sparkle icons, stock brain art, the default Lucide set | Real plots from real data |
| Motion | Fade-up on scroll, hover lift, typing effects, count-ups | Change only what changed |
| Words | “Seamless”, “powerful”, “revolutionary”, “unlock”, “AI-powered” | State what the control does, with numbers |
| Proof | Invented metrics, testimonials, fake users, mock results | Real output, or a visible “not yet computed” |
| Code | Unrequested features, placeholder TODOs, silent fallbacks, empty catch blocks, weakened tests | Small diffs that fail loudly |
| Docs | Long generated README, emoji headings, claims the code does not support | Setup steps, results, limits |

One caution on this palette: [cream with a terracotta accent is now itself listed as an AI default](https://github.com/funboy322/avoid-ai-design). Keeping ink and data dominant, orange rare and headings sans-serif is what keeps it from reading that way.

**Sources:** [avoid-ai-design](https://github.com/funboy322/avoid-ai-design) and [How to stop AI slop in UI design](https://pravin.app/ui/stop-ai-slop). The code and docs rows are project rules.

## Build plan, acceptance and risks

Give the agent one phase at a time and move on only when its check passes.

| Phase | Build | Done when |
| --- | --- | --- |
| 1 | Repository, AGENTS.md, download and preprocessing | One command produces matrices, split file and exclusion log |
| 2 | Group-average and PCA baselines, evaluation script | Metrics written to a file |
| 3 | CVAE training and evaluation | All checks in the evaluation table run |
| 4 | Simulation and API | Tests pass, including α = 0 and invalid input |
| 5 | Frontend | Five screens work on real API data; keyboard use and contrast checked |
| 6 | README, limits page, demo | A teammate can run it from the README alone |
| 7 | Part A: latent collapse diagnosis, validation half-scans, `{beta_max} × {latent_dim}` sweep | Chosen model evaluated once on test; old and new results reported honestly |
| 8 | Part B: anatomical 3D Brain view (`fsaverage6` cortex, smoothed AAL deep/cerebellum/vermis, Harvard-Oxford brainstem) | All 116 AAL regions match matrix columns and sides and are selectable in Surface/Deep/Split views; no-data areas stay grey and unclickable; matte flat design verified via tests and visual previews |

**AGENTS.md starter**

```markdown
Read the PRD before writing code. Work on one phase at a time.
Plan first and list the files you will change.
Add no feature, abstraction or dependency the PRD does not ask for.
Never use mock or invented data in the app. If something is missing, say so.
Fit ComBat and any scaling on training data only. Never touch the split file.
Let errors surface. No empty catch blocks or silent defaults.
Never delete or weaken a test to make it pass.
Follow the Design system and Anti-slop rules sections exactly.
Finish each phase by running its check and reporting what failed.
```

| Risk | Response |
| --- | --- |
| 6,670 features and about 610 training subjects cause overfitting | Small latent size, dropout, early stopping, PCA baseline |
| Model learns the scanner site | ComBat; report how well site can be predicted before and after |
| ABIDE is mostly male | Report results by sex and state the limit |
| Simulation is read as a treatment effect | Fixed disclaimer, neutral wording |
| CVAE does not beat PCA | Report it honestly; it is a valid finding |

**Open questions**

- [ ] What is the submission deadline?
- [ ] Does faculty require a particular generative model or document format?
