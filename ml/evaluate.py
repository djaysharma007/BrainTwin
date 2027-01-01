"""Evaluation script for Phase 2 baselines (training average, PCA, site check) and Phase 3 CVAE."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from ml.split import SEED

ARTIFACTS_DIR = Path("artifacts")
LATENT_DIM = 32


def rowwise_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute Pearson correlation between corresponding rows of 2D arrays a and b."""
    a_c = a - np.mean(a, axis=1, keepdims=True)
    b_c = b - np.mean(b, axis=1, keepdims=True)
    num = np.sum(a_c * b_c, axis=1)
    den = np.sqrt(np.sum(a_c * a_c, axis=1) * np.sum(b_c * b_c, axis=1))
    if np.any(den == 0.0):
        raise ValueError("Zero-variance row encountered when computing Pearson correlation.")
    return num / den


def reconstruction_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    meta_df: pd.DataFrame | None = None,
) -> dict[str, object]:
    """Compute reconstruction error and per-subject Pearson correlation (plus sex/diagnosis breakdown)."""
    diff = y_true - y_pred
    sq_err_per_subj = np.mean(diff * diff, axis=1)
    abs_err_per_subj = np.mean(np.abs(diff), axis=1)
    corr_per_subj = rowwise_pearson(y_true, y_pred)

    out: dict[str, object] = {
        "n_subjects": int(len(y_true)),
        "mse": float(np.mean(sq_err_per_subj)),
        "rmse": float(np.sqrt(np.mean(sq_err_per_subj))),
        "mae": float(np.mean(abs_err_per_subj)),
        "mean_subject_pearson_r": float(np.mean(corr_per_subj)),
        "median_subject_pearson_r": float(np.median(corr_per_subj)),
        "std_subject_pearson_r": float(np.std(corr_per_subj)),
    }

    if meta_df is not None:
        by_sex: dict[str, dict[str, object]] = {}
        for sex in sorted(meta_df["sex"].unique()):
            mask = (meta_df["sex"] == sex).to_numpy()
            by_sex[str(sex)] = {
                "n_subjects": int(np.sum(mask)),
                "mse": float(np.mean(sq_err_per_subj[mask])),
                "rmse": float(np.sqrt(np.mean(sq_err_per_subj[mask]))),
                "mae": float(np.mean(abs_err_per_subj[mask])),
                "mean_subject_pearson_r": float(np.mean(corr_per_subj[mask])),
            }
        by_dx: dict[str, dict[str, object]] = {}
        for dx in sorted(meta_df["diagnosis"].unique()):
            mask = (meta_df["diagnosis"] == dx).to_numpy()
            by_dx[str(dx)] = {
                "n_subjects": int(np.sum(mask)),
                "mse": float(np.mean(sq_err_per_subj[mask])),
                "rmse": float(np.sqrt(np.mean(sq_err_per_subj[mask]))),
                "mae": float(np.mean(abs_err_per_subj[mask])),
                "mean_subject_pearson_r": float(np.mean(corr_per_subj[mask])),
            }
        out["by_sex"] = by_sex
        out["by_diagnosis"] = by_dx

    return out


def fingerprinting_metrics(emb_half1: np.ndarray, emb_half2: np.ndarray) -> dict[str, object]:
    """Identify each subject's second-half representation from their first-half representation."""
    n = emb_half1.shape[0]
    if n < 2 or emb_half2.shape != emb_half1.shape:
        raise ValueError(f"Invalid shapes for fingerprinting: {emb_half1.shape}, {emb_half2.shape}")

    h1 = emb_half1 - np.mean(emb_half1, axis=1, keepdims=True)
    h2 = emb_half2 - np.mean(emb_half2, axis=1, keepdims=True)
    h1_norm = np.linalg.norm(h1, axis=1, keepdims=True)
    h2_norm = np.linalg.norm(h2, axis=1, keepdims=True)
    if np.any(h1_norm == 0.0) or np.any(h2_norm == 0.0):
        raise ValueError("Zero-variance embedding encountered in fingerprinting check.")

    sim = (h1 / h1_norm) @ (h2 / h2_norm).T  # (n, n), row i = similarity of half1[i] to all half2[j]
    ranks = np.empty(n, dtype=int)
    for i in range(n):
        order = np.argsort(-sim[i])
        ranks[i] = int(np.where(order == i)[0][0]) + 1

    return {
        "n_subjects": int(n),
        "top1_accuracy": float(np.mean(ranks == 1)),
        "top1_hits": int(np.sum(ranks == 1)),
        "top5_accuracy": float(np.mean(ranks <= 5)),
        "top5_hits": int(np.sum(ranks <= 5)),
        "mean_rank": float(np.mean(ranks)),
        "median_rank": float(np.median(ranks)),
        "chance_top1_accuracy": float(1.0 / n),
    }


def site_prediction_check(
    train_X: np.ndarray,
    train_sites: np.ndarray,
    test_X: np.ndarray,
    test_sites: np.ndarray,
) -> dict[str, object]:
    """Fit LogisticRegression on training sites and evaluate site predictability on test sites."""
    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    clf.fit(train_X, train_sites)
    preds = clf.predict(test_X)

    test_unique, test_counts = np.unique(test_sites, return_counts=True)
    n_test_sites = len(test_unique)
    majority_acc = float(np.max(test_counts) / len(test_sites))

    return {
        "n_train": int(len(train_X)),
        "n_test": int(len(test_X)),
        "n_train_sites": int(len(np.unique(train_sites))),
        "n_test_sites": int(n_test_sites),
        "accuracy": float(accuracy_score(test_sites, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(test_sites, preds)),
        "chance_uniform_accuracy": float(1.0 / n_test_sites),
        "majority_class_accuracy": majority_acc,
        "converged_n_iter_max": int(np.max(clf.n_iter_)),
    }


def evaluate_baselines(artifacts_dir: Path = ARTIFACTS_DIR) -> dict[str, object]:
    """Compute Phase 2 baseline metrics (training average, PCA-32, fingerprinting, site prediction)."""
    subjects_df = pd.read_csv(artifacts_dir / "subjects.csv", dtype={"subject_id": str})
    pre = np.load(artifacts_dir / "connectivity_pre_combat.npz", allow_pickle=False)
    post = np.load(artifacts_dir / "connectivity_post_combat.npz", allow_pickle=False)
    summary = json.loads((artifacts_dir / "preprocessing_summary.json").read_text(encoding="utf-8"))

    train_ids = post["train_ids"].astype(str)
    val_ids = post["val_ids"].astype(str)
    test_ids = post["test_ids"].astype(str)
    half_ids = post["half_test_ids"].astype(str)

    meta_by_id = subjects_df.set_index("subject_id")
    train_meta = meta_by_id.loc[train_ids].reset_index()
    val_meta = meta_by_id.loc[val_ids].reset_index()
    test_meta = meta_by_id.loc[test_ids].reset_index()

    train_X = post["train_X"]
    val_X = post["val_X"]
    test_X = post["test_X"]
    half1_X = post["half1_X"]
    half2_X = post["half2_X"]

    # Baseline 1: training average
    train_mean = np.mean(train_X, axis=0, keepdims=True)
    mean_pred_val = np.repeat(train_mean, len(val_X), axis=0)
    mean_pred_test = np.repeat(train_mean, len(test_X), axis=0)
    train_avg_val = reconstruction_metrics(val_X, mean_pred_val, val_meta)
    train_avg_test = reconstruction_metrics(test_X, mean_pred_test, test_meta)

    # Baseline 2: PCA with 32 components (fitted on training set only)
    pca = PCA(n_components=LATENT_DIM, random_state=SEED)
    pca.fit(train_X)
    pca_val_hat = pca.inverse_transform(pca.transform(val_X))
    pca_test_hat = pca.inverse_transform(pca.transform(test_X))
    pca_val = reconstruction_metrics(val_X, pca_val_hat, val_meta)
    pca_test = reconstruction_metrics(test_X, pca_test_hat, test_meta)

    with (artifacts_dir / "pca_model.pkl").open("wb") as f:
        pickle.dump(
            {
                "model": pca,
                "n_components": LATENT_DIM,
                "fit_split": "train",
                "n_train": int(len(train_X)),
                "seed": SEED,
            },
            f,
        )

    # Fingerprinting (raw post-ComBat matrices and PCA 32-dim)
    fp_raw = fingerprinting_metrics(half1_X, half2_X)
    fp_pca = fingerprinting_metrics(pca.transform(half1_X), pca.transform(half2_X))

    # Site prediction before and after ComBat
    site_pre = site_prediction_check(
        pre["train_X"],
        train_meta["site"].to_numpy(dtype=str),
        pre["test_X"],
        test_meta["site"].to_numpy(dtype=str),
    )
    site_post = site_prediction_check(
        post["train_X"],
        train_meta["site"].to_numpy(dtype=str),
        post["test_X"],
        test_meta["site"].to_numpy(dtype=str),
    )

    baselines: dict[str, object] = {
        "seed": SEED,
        "space": "fisher_z_post_combat",
        "latent_dim": LATENT_DIM,
        "reconstruction": {
            "train_average": {"validation": train_avg_val, "test": train_avg_test},
            "pca_32": {
                "explained_variance_ratio_sum": float(np.sum(pca.explained_variance_ratio_)),
                "validation": pca_val,
                "test": pca_test,
            },
        },
        "fingerprinting_half1_to_half2": {
            "metric": "pearson_correlation",
            "n_valid_test_subjects": int(len(half_ids)),
            "n_excluded_test_subjects": int(summary["half_scan_test"]["excluded_subjects"]),
            "raw_matrices": fp_raw,
            "pca_32": fp_pca,
        },
        "site_prediction": {
            "classifier": "LogisticRegression(C=1.0, max_iter=1000, random_state=42)",
            "pre_combat": site_pre,
            "post_combat": site_post,
        },
        "split_summary": {
            "fetched_count": summary["fetched_count"],
            "excluded_count": summary["excluded_count"],
            "excluded_by_reason": summary["excluded_by_reason"],
            "kept_count": summary["kept_count"],
            "diagnosis_counts": summary["diagnosis_counts"],
            "split_counts": summary["split_counts"],
            "n_sites": summary["n_sites"],
            "split_by_site": summary["split_by_site"],
            "split_by_sex": summary["split_by_sex"],
            "split_by_site_and_diagnosis": summary["split_by_site_and_diagnosis"],
            "half_scan_test": summary["half_scan_test"],
        },
    }

    (artifacts_dir / "baseline_metrics.json").write_text(json.dumps(baselines, indent=2), encoding="utf-8")
    return baselines


def evaluate_cvae(artifacts_dir: Path = ARTIFACTS_DIR, baselines: dict[str, object] | None = None) -> dict[str, object]:
    """Evaluate trained CVAE checkpoint on all checks in PRD.md."""
    import torch

    from ml.cvae import (
        ConnectivityCVAE,
        encode_means,
        make_condition_matrix,
        reconstruct_deterministic,
        simulate_subject,
    )

    if baselines is None:
        baselines = json.loads((artifacts_dir / "baseline_metrics.json").read_text(encoding="utf-8"))

    ckpt = torch.load(artifacts_dir / "cvae_model.pt", map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    cond_stats = ckpt["conditioning"]
    age_mean = float(cond_stats["age_mean"])
    age_std = float(cond_stats["age_std"])

    model = ConnectivityCVAE(
        input_dim=int(cfg["input_dim"]),
        cond_dim=int(cfg["cond_dim"]),
        hidden_dims=(int(cfg["hidden_dims"][0]), int(cfg["hidden_dims"][1])),
        latent_dim=int(cfg["latent_dim"]),
        dropout=float(cfg["dropout"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    subjects_df = pd.read_csv(artifacts_dir / "subjects.csv", dtype={"subject_id": str})
    meta_by_id = subjects_df.set_index("subject_id")
    post = np.load(artifacts_dir / "connectivity_post_combat.npz", allow_pickle=False)
    ref_npz = np.load(artifacts_dir / "train_typical_latents.npz", allow_pickle=False)
    training_history = json.loads((artifacts_dir / "training_history.json").read_text(encoding="utf-8"))

    val_ids = post["val_ids"].astype(str)
    test_ids = post["test_ids"].astype(str)
    half_ids = post["half_test_ids"].astype(str)

    val_meta = meta_by_id.loc[val_ids].reset_index()
    test_meta = meta_by_id.loc[test_ids].reset_index()
    half_meta = meta_by_id.loc[half_ids].reset_index()

    val_X = post["val_X"]
    test_X = post["test_X"]
    half1_X = post["half1_X"]
    half2_X = post["half2_X"]

    val_cond = make_condition_matrix(
        val_meta["age"].to_numpy(dtype=np.float64),
        val_meta["sex_code"].to_numpy(dtype=np.float64),
        age_mean,
        age_std,
    )
    test_cond = make_condition_matrix(
        test_meta["age"].to_numpy(dtype=np.float64),
        test_meta["sex_code"].to_numpy(dtype=np.float64),
        age_mean,
        age_std,
    )
    half_cond = make_condition_matrix(
        half_meta["age"].to_numpy(dtype=np.float64),
        half_meta["sex_code"].to_numpy(dtype=np.float64),
        age_mean,
        age_std,
    )

    # 1. Reconstruction (deterministic via mu)
    val_hat = reconstruct_deterministic(model, val_X, val_cond)
    test_hat = reconstruct_deterministic(model, test_X, test_cond)
    rec_val = reconstruction_metrics(val_X, val_hat, val_meta)
    rec_test = reconstruction_metrics(test_X, test_hat, test_meta)

    ta_test = baselines["reconstruction"]["train_average"]["test"]
    pca_test = baselines["reconstruction"]["pca_32"]["test"]
    beats_avg = (rec_test["mse"] < ta_test["mse"]) and (
        rec_test["mean_subject_pearson_r"] > ta_test["mean_subject_pearson_r"]
    )
    beats_pca = (rec_test["mse"] < pca_test["mse"]) and (
        rec_test["mean_subject_pearson_r"] > pca_test["mean_subject_pearson_r"]
    )

    # 2. Fingerprinting (half1 -> half2) using latent means
    z_h1 = encode_means(model, half1_X, half_cond)
    z_h2 = encode_means(model, half2_X, half_cond)
    fp_cvae = fingerprinting_metrics(z_h1, z_h2)

    # 3. Simulation checks across all test subjects
    ref_ages = ref_npz["age"].astype(np.float64)
    ref_sex_codes = ref_npz["sex_code"].astype(np.int64)
    ref_latents = ref_npz["z"].astype(np.float64)

    alphas = (0.0, 0.25, 0.5, 0.75, 1.0)
    dist_by_alpha: dict[float, list[float]] = {a: [] for a in alphas}
    dist_by_alpha_dx: dict[str, dict[float, list[float]]] = {
        "autistic": {a: [] for a in alphas},
        "typical": {a: [] for a in alphas},
    }
    max_abs_diff_z = 0.0
    max_abs_diff_r = 0.0
    windows_used: list[int] = []
    ref_counts_used: list[int] = []

    control_stats: dict[str, dict[str, list[float]]] = {
        "alpha_0_5": {"autistic_abs_r": [], "autistic_l2_z": [], "typical_abs_r": [], "typical_l2_z": []},
        "alpha_1_0": {"autistic_abs_r": [], "autistic_l2_z": [], "typical_abs_r": [], "typical_l2_z": []},
    }

    for i, row in test_meta.iterrows():
        x_vec = test_X[i]
        age = float(row["age"])
        sex_code = int(row["sex_code"])
        dx = str(row["diagnosis"])

        for a in alphas:
            sim = simulate_subject(
                model=model,
                x_fisher_z=x_vec,
                age=age,
                sex_code=sex_code,
                alpha=a,
                age_mean=age_mean,
                age_std=age_std,
                ref_ages=ref_ages,
                ref_sex_codes=ref_sex_codes,
                ref_latents=ref_latents,
            )
            dist_by_alpha[a].append(float(sim["latent_distance_after"]))
            dist_by_alpha_dx[dx][a].append(float(sim["latent_distance_after"]))

            if a == 0.0:
                dz = float(np.max(np.abs(sim["x_sim_fisher_z"] - x_vec)))
                dr = float(np.max(np.abs(sim["r_diff"])))
                if dz > max_abs_diff_z:
                    max_abs_diff_z = dz
                if dr > max_abs_diff_r:
                    max_abs_diff_r = dr
                windows_used.append(int(sim["age_window_years"]))
                ref_counts_used.append(int(sim["reference_count"]))
            elif a == 0.5:
                control_stats["alpha_0_5"][f"{dx}_abs_r"].append(float(np.mean(np.abs(sim["r_diff"]))))
                control_stats["alpha_0_5"][f"{dx}_l2_z"].append(float(np.linalg.norm(sim["x_sim_fisher_z"] - x_vec)))
            elif a == 1.0:
                control_stats["alpha_1_0"][f"{dx}_abs_r"].append(float(np.mean(np.abs(sim["r_diff"]))))
                control_stats["alpha_1_0"][f"{dx}_l2_z"].append(float(np.linalg.norm(sim["x_sim_fisher_z"] - x_vec)))

    curve = [
        {
            "alpha": float(a),
            "mean_latent_distance_to_c": float(np.mean(dist_by_alpha[a])),
            "autistic_mean_latent_distance_to_c": float(np.mean(dist_by_alpha_dx["autistic"][a])),
            "typical_mean_latent_distance_to_c": float(np.mean(dist_by_alpha_dx["typical"][a])),
        }
        for a in alphas
    ]
    dists = [pt["mean_latent_distance_to_c"] for pt in curve]
    monotonically_decreasing = all(dists[i + 1] <= dists[i] for i in range(len(dists) - 1)) and dists[-1] < dists[0]

    def _summarize_ctrl(key: str) -> dict[str, dict[str, float | int]]:
        out_c: dict[str, dict[str, float | int]] = {}
        for dx in ("autistic", "typical"):
            ar = np.asarray(control_stats[key][f"{dx}_abs_r"], dtype=np.float64)
            lz = np.asarray(control_stats[key][f"{dx}_l2_z"], dtype=np.float64)
            out_c[dx] = {
                "n_subjects": int(len(ar)),
                "mean_abs_delta_r": float(np.mean(ar)),
                "median_abs_delta_r": float(np.median(ar)),
                "std_abs_delta_r": float(np.std(ar)),
                "mean_l2_delta_fisher_z": float(np.mean(lz)),
                "std_l2_delta_fisher_z": float(np.std(lz)),
            }
        return out_c

    return {
        "config": cfg,
        "conditioning": cond_stats,
        "validation_sweep": training_history["validation_sweep"],
        "training_curves": training_history["curves"],
        "reconstruction": {"validation": rec_val, "test": rec_test},
        "checks": {
            "beats_train_average": bool(beats_avg),
            "beats_pca_32": bool(beats_pca),
        },
        "fingerprinting_half1_to_half2": fp_cvae,
        "simulation_at_zero": {
            "n_subjects": int(len(test_meta)),
            "max_abs_diff_fisher_z": float(max_abs_diff_z),
            "max_abs_diff_r": float(max_abs_diff_r),
            "passed": bool(max_abs_diff_z == 0.0 and max_abs_diff_r == 0.0),
        },
        "simulation_direction": {
            "curve": curve,
            "monotonically_decreasing": bool(monotonically_decreasing),
        },
        "reference_group_summary": {
            "min_age_window_years": int(min(windows_used)),
            "max_age_window_years": int(max(windows_used)),
            "mean_age_window_years": float(np.mean(windows_used)),
            "min_reference_count": int(min(ref_counts_used)),
            "max_reference_count": int(max(ref_counts_used)),
            "mean_reference_count": float(np.mean(ref_counts_used)),
            "total_typical_train_subjects": int(len(ref_ages)),
        },
        "control_comparison": {
            "alpha_0_5": _summarize_ctrl("alpha_0_5"),
            "alpha_1_0": _summarize_ctrl("alpha_1_0"),
        },
    }


def evaluate_all(artifacts_dir: Path = ARTIFACTS_DIR) -> dict[str, object]:
    """Run baseline evaluation (if needed), CVAE evaluation, and Part A comparison."""
    import torch

    from ml.cvae import ConnectivityCVAE, make_condition_matrix
    from ml.diagnose import diagnose_model

    baselines_path = artifacts_dir / "baseline_metrics.json"
    if baselines_path.exists():
        baselines = json.loads(baselines_path.read_text(encoding="utf-8"))
    else:
        baselines = evaluate_baselines(artifacts_dir=artifacts_dir)
    cvae = evaluate_cvae(artifacts_dir=artifacts_dir, baselines=baselines)

    # Part A: matched-dimension PCA baseline + v1 vs v2 comparison & collapse diagnostics
    chosen_dim = int(cvae["config"]["latent_dim"])
    subjects_df = pd.read_csv(artifacts_dir / "subjects.csv", dtype={"subject_id": str}).set_index("subject_id")
    post = np.load(artifacts_dir / "connectivity_post_combat.npz", allow_pickle=False)

    train_X = post["train_X"]
    val_X = post["val_X"]
    test_X = post["test_X"]
    half1_X = post["half1_X"]
    half2_X = post["half2_X"]
    val_ids = post["val_ids"].astype(str)
    test_ids = post["test_ids"].astype(str)
    val_meta = subjects_df.loc[val_ids].reset_index()
    test_meta = subjects_df.loc[test_ids].reset_index()

    pca_matched: dict[str, object] | None = None
    if chosen_dim != LATENT_DIM:
        pca_m = PCA(n_components=chosen_dim, random_state=SEED)
        pca_m.fit(train_X)
        pm_test_hat = pca_m.inverse_transform(pca_m.transform(test_X))
        pm_rec = reconstruction_metrics(test_X, pm_test_hat, test_meta)
        pm_fp = fingerprinting_metrics(pca_m.transform(half1_X), pca_m.transform(half2_X))
        pca_matched = {
            "n_components": chosen_dim,
            "explained_variance_ratio_sum": float(np.sum(pca_m.explained_variance_ratio_)),
            "reconstruction_test": pm_rec,
            "fingerprinting_half1_to_half2": pm_fp,
        }
        cvae["checks"]["beats_pca_matched"] = bool(
            (cvae["reconstruction"]["test"]["mse"] < pm_rec["mse"])
            and (cvae["reconstruction"]["test"]["mean_subject_pearson_r"] > pm_rec["mean_subject_pearson_r"])
        )

    # Validation fingerprinting baselines (raw and PCA-32) for transparent sweep context
    val_fp_context: dict[str, object] | None = None
    val_halves_path = artifacts_dir / "val_half_scans.npz"
    if val_halves_path.exists():
        vh = np.load(val_halves_path, allow_pickle=False)
        with (artifacts_dir / "pca_model.pkl").open("rb") as f:
            pca_32 = pickle.load(f)["model"]
        val_fp_context = {
            "n_valid_subjects": int(len(vh["val_half_ids"])),
            "raw_matrices": fingerprinting_metrics(vh["val_half1_X_post"], vh["val_half2_X_post"]),
            "pca_32": fingerprinting_metrics(
                pca_32.transform(vh["val_half1_X_post"]), pca_32.transform(vh["val_half2_X_post"])
            ),
        }

    # Diagnosis for chosen v2 model
    ckpt = torch.load(artifacts_dir / "cvae_model.pt", map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    cs = ckpt["conditioning"]
    model = ConnectivityCVAE(
        input_dim=int(cfg["input_dim"]),
        cond_dim=int(cfg["cond_dim"]),
        hidden_dims=(int(cfg["hidden_dims"][0]), int(cfg["hidden_dims"][1])),
        latent_dim=int(cfg["latent_dim"]),
        dropout=float(cfg["dropout"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    val_cond = make_condition_matrix(val_meta["age"].to_numpy(float), val_meta["sex_code"].to_numpy(float), cs["age_mean"], cs["age_std"])
    test_cond = make_condition_matrix(test_meta["age"].to_numpy(float), test_meta["sex_code"].to_numpy(float), cs["age_mean"], cs["age_std"])
    diag_v2 = {
        "validation": diagnose_model(model, val_X, val_cond),
        "test": diagnose_model(model, test_X, test_cond),
    }

    diag_v1_path = artifacts_dir / "diagnosis_v1.json"
    metrics_v1_path = artifacts_dir / "metrics_v1.json"
    diag_v1 = json.loads(diag_v1_path.read_text(encoding="utf-8")) if diag_v1_path.exists() else None
    v1_summary: dict[str, object] | None = None
    if metrics_v1_path.exists():
        mv1 = json.loads(metrics_v1_path.read_text(encoding="utf-8"))
        v1_summary = {
            "config": mv1["cvae"]["config"],
            "reconstruction_test": mv1["cvae"]["reconstruction"]["test"],
            "fingerprinting_half1_to_half2": mv1["cvae"]["fingerprinting_half1_to_half2"],
            "control_comparison_alpha_1_0": mv1["cvae"]["control_comparison"]["alpha_1_0"],
        }

    part_a = {
        "old_test_results_seen_before_part_a": True,
        "disclosure": (
            "The initial v1 test results (latent_dim=32, beta_max=1e-4) were seen before Part A tuning. "
            "Part A model selection used validation data only (best validation half-scan top-1 identification accuracy, "
            "then lowest validation MSE), and the chosen model was evaluated once on the untouched split's test set."
        ),
        "v1_summary": v1_summary,
        "diagnosis_v1": diag_v1,
        "diagnosis_v2": diag_v2,
        "validation_fingerprinting_baselines": val_fp_context,
        "pca_matched": pca_matched,
    }

    combined = {"baselines": baselines, "cvae": cvae, "part_a": part_a}
    (artifacts_dir / "metrics.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BrainTwin-ASD baselines.")
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    args = parser.parse_args()

    baselines = evaluate_baselines(artifacts_dir=args.artifacts_dir)
    # Write/initialize metrics.json with baseline results; Phase 3 adds CVAE + simulation checks.
    metrics_path = args.artifacts_dir / "metrics.json"
    if not metrics_path.exists():
        metrics_path.write_text(json.dumps({"baselines": baselines, "cvae": None}, indent=2), encoding="utf-8")

    print("Phase 2 baseline evaluation complete.")
    ta = baselines["reconstruction"]["train_average"]["test"]
    pc = baselines["reconstruction"]["pca_32"]["test"]
    ev = baselines["reconstruction"]["pca_32"]["explained_variance_ratio_sum"]
    print(f"  Train average (test): MSE={ta['mse']:.5f}, RMSE={ta['rmse']:.5f}, r={ta['mean_subject_pearson_r']:.4f}")
    print(
        f"  PCA-32 (test):        MSE={pc['mse']:.5f}, RMSE={pc['rmse']:.5f}, r={pc['mean_subject_pearson_r']:.4f}, "
        f"explained_var={ev:.4f}"
    )
    fp = baselines["fingerprinting_half1_to_half2"]
    print(
        f"  Fingerprinting (n={fp['n_valid_test_subjects']}, chance={fp['raw_matrices']['chance_top1_accuracy']:.4f}): "
        f"raw top-1={fp['raw_matrices']['top1_accuracy']:.4f} ({fp['raw_matrices']['top1_hits']}), "
        f"PCA-32 top-1={fp['pca_32']['top1_accuracy']:.4f} ({fp['pca_32']['top1_hits']})"
    )
    sp = baselines["site_prediction"]
    print(
        f"  Site prediction (test acc, chance={sp['pre_combat']['chance_uniform_accuracy']:.4f}, "
        f"majority={sp['pre_combat']['majority_class_accuracy']:.4f}): "
        f"pre-ComBat={sp['pre_combat']['accuracy']:.4f} (bal={sp['pre_combat']['balanced_accuracy']:.4f}), "
        f"post-ComBat={sp['post_combat']['accuracy']:.4f} (bal={sp['post_combat']['balanced_accuracy']:.4f})"
    )


if __name__ == "__main__":
    main()
