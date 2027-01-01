"""Train the BrainTwin-ASD CVAE with Part A resumable validation-only sweep, then evaluate once on test."""

import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from ml.cvae import (
    DROPOUT,
    HIDDEN_DIMS,
    N_FEATURES,
    ConnectivityCVAE,
    encode_means,
    make_condition_matrix,
)
from ml.diagnose import diagnose_model
from ml.evaluate import evaluate_all, fingerprinting_metrics
from ml.split import SEED

ARTIFACTS_DIR = Path("artifacts")

BATCH_SIZE = 32
LEARNING_RATE = 1e-3
MAX_EPOCHS = 200
WARMUP_EPOCHS = 30
EARLY_STOP_PATIENCE = 25
BETA_CANDIDATES = (1e-6, 1e-5, 5e-5, 1e-4)
LATENT_DIM_CANDIDATES = (32, 64, 128, 256)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_loss(
    x_hat: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Loss = mean squared error (mean over batch & features) + beta * KL (sum over latent, mean over batch)."""
    mse = F.mse_loss(x_hat, x, reduction="mean")
    kl = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
    total = mse + beta * kl
    return total, mse, kl


def train_one_config(
    train_X: np.ndarray,
    train_cond: np.ndarray,
    val_X: np.ndarray,
    val_cond: np.ndarray,
    beta_max: float,
    latent_dim: int,
    seed: int = SEED,
) -> tuple[ConnectivityCVAE, dict[str, object]]:
    """Train one CVAE configuration with linear beta warmup and early stopping on validation."""
    set_seed(seed)
    model = ConnectivityCVAE(
        input_dim=N_FEATURES,
        cond_dim=train_cond.shape[1],
        hidden_dims=HIDDEN_DIMS,
        latent_dim=latent_dim,
        dropout=DROPOUT,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    train_ds = TensorDataset(
        torch.from_numpy(train_X.astype(np.float32)),
        torch.from_numpy(train_cond.astype(np.float32)),
    )
    train_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=train_gen)

    val_x_t = torch.from_numpy(val_X.astype(np.float32))
    val_c_t = torch.from_numpy(val_cond.astype(np.float32))

    history: list[dict[str, float | int]] = []
    best_val_total = float("inf")
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    best_val_mse = float("inf")
    best_val_kl = float("inf")
    epochs_since_best = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        beta = float(beta_max * min(1.0, epoch / WARMUP_EPOCHS))
        model.train()
        sum_total = 0.0
        sum_mse = 0.0
        sum_kl = 0.0
        n_samples = 0

        for bx, bc in train_loader:
            optimizer.zero_grad()
            x_hat, mu, logvar = model(bx, bc)
            loss, mse, kl = compute_loss(x_hat, bx, mu, logvar, beta)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite training loss at epoch {epoch} (latent_dim={latent_dim}, beta_max={beta_max})."
                )
            loss.backward()
            optimizer.step()

            bs = bx.size(0)
            sum_total += float(loss.item()) * bs
            sum_mse += float(mse.item()) * bs
            sum_kl += float(kl.item()) * bs
            n_samples += bs

        train_total = sum_total / n_samples
        train_mse = sum_mse / n_samples
        train_kl = sum_kl / n_samples

        model.eval()
        with torch.no_grad():
            val_hat, val_mu, val_logvar = model(val_x_t, val_c_t)
            val_total_t, val_mse_t, val_kl_t = compute_loss(val_hat, val_x_t, val_mu, val_logvar, beta)
            val_total = float(val_total_t.item())
            val_mse = float(val_mse_t.item())
            val_kl = float(val_kl_t.item())

        history.append(
            {
                "epoch": epoch,
                "beta": beta,
                "train_total": train_total,
                "train_mse": train_mse,
                "train_kl": train_kl,
                "val_total": val_total,
                "val_mse": val_mse,
                "val_kl": val_kl,
            }
        )

        # Start early stopping only after beta warmup finishes.
        if epoch >= WARMUP_EPOCHS:
            if val_total < best_val_total:
                best_val_total = val_total
                best_val_mse = val_mse
                best_val_kl = val_kl
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                epochs_since_best = 0
            else:
                epochs_since_best += 1
                if epochs_since_best >= EARLY_STOP_PATIENCE:
                    break

    if best_state is None:
        raise RuntimeError(f"Training ended before warmup completed (latent_dim={latent_dim}, beta_max={beta_max}).")

    model.load_state_dict(best_state)
    info = {
        "latent_dim": int(latent_dim),
        "beta_max": float(beta_max),
        "best_epoch": int(best_epoch),
        "epochs_ran": int(len(history)),
        "best_val_total": float(best_val_total),
        "best_val_mse": float(best_val_mse),
        "best_val_kl": float(best_val_kl),
        "history": history,
    }
    return model, info


def _config_key(latent_dim: int, beta_max: float) -> str:
    return f"d{latent_dim}_b{beta_max:.0e}"


def main(artifacts_dir: Path = ARTIFACTS_DIR) -> None:
    subjects_df = pd.read_csv(artifacts_dir / "subjects.csv", dtype={"subject_id": str})
    post = np.load(artifacts_dir / "connectivity_post_combat.npz", allow_pickle=False)
    val_halves_path = artifacts_dir / "val_half_scans.npz"
    if not val_halves_path.exists():
        raise FileNotFoundError(
            "artifacts/val_half_scans.npz missing. Run `python -m ml.diagnose` (or `ml.preprocess`) first."
        )
    val_halves = np.load(val_halves_path, allow_pickle=False)

    meta_by_id = subjects_df.set_index("subject_id")
    train_ids = post["train_ids"].astype(str)
    val_ids = post["val_ids"].astype(str)
    val_half_ids = val_halves["val_half_ids"].astype(str)

    train_meta = meta_by_id.loc[train_ids].reset_index()
    val_meta = meta_by_id.loc[val_ids].reset_index()
    val_half_meta = meta_by_id.loc[val_half_ids].reset_index()

    train_X = post["train_X"]
    val_X = post["val_X"]
    val_h1 = val_halves["val_half1_X_post"]
    val_h2 = val_halves["val_half2_X_post"]

    # Fit age conditioning standardization strictly on training data.
    age_mean = float(np.mean(train_meta["age"].to_numpy(dtype=np.float64)))
    age_std = float(np.std(train_meta["age"].to_numpy(dtype=np.float64)))
    if age_std <= 0.0:
        raise ValueError("Training age standard deviation is zero.")

    train_cond = make_condition_matrix(
        train_meta["age"].to_numpy(dtype=np.float64),
        train_meta["sex_code"].to_numpy(dtype=np.float64),
        age_mean=age_mean,
        age_std=age_std,
    )
    val_cond = make_condition_matrix(
        val_meta["age"].to_numpy(dtype=np.float64),
        val_meta["sex_code"].to_numpy(dtype=np.float64),
        age_mean=age_mean,
        age_std=age_std,
    )
    val_half_cond = make_condition_matrix(
        val_half_meta["age"].to_numpy(dtype=np.float64),
        val_half_meta["sex_code"].to_numpy(dtype=np.float64),
        age_mean=age_mean,
        age_std=age_std,
    )

    sweep_dir = artifacts_dir / "part_a_sweep"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    progress_path = sweep_dir / "results.json"

    completed: dict[str, dict[str, object]] = {}
    if progress_path.exists():
        completed = json.loads(progress_path.read_text(encoding="utf-8"))

    total_cfgs = len(LATENT_DIM_CANDIDATES) * len(BETA_CANDIDATES)
    print(
        f"Part A sweep (validation only, {total_cfgs} configs): "
        f"latent_dims={LATENT_DIM_CANDIDATES}, beta_max={BETA_CANDIDATES} "
        f"(already completed: {len(completed)})",
        flush=True,
    )

    idx = 0
    for latent_dim in LATENT_DIM_CANDIDATES:
        for beta_max in BETA_CANDIDATES:
            idx += 1
            ckey = _config_key(latent_dim, beta_max)
            ckpt_file = sweep_dir / f"{ckey}.pt"
            hist_file = sweep_dir / f"{ckey}_history.json"

            if ckey in completed and ckpt_file.exists() and hist_file.exists():
                r = completed[ckey]
                print(
                    f"[{idx:2d}/{total_cfgs}] SKIP {ckey} (cached): "
                    f"val_fp={r['val_fp_top1_hits']:3d}/{r['val_fp_n_subjects']} ({r['val_fp_top1_accuracy']:.3f}) "
                    f"mse={r['best_val_mse']:.5f} kl={r['best_val_kl']:6.2f}",
                    flush=True,
                )
                continue

            print(f"[{idx:2d}/{total_cfgs}] START {ckey} (latent_dim={latent_dim}, beta_max={beta_max:.0e})...", flush=True)
            model, info = train_one_config(
                train_X,
                train_cond,
                val_X,
                val_cond,
                beta_max=beta_max,
                latent_dim=latent_dim,
                seed=SEED,
            )
            zh1 = encode_means(model, val_h1, val_half_cond)
            zh2 = encode_means(model, val_h2, val_half_cond)
            val_fp = fingerprinting_metrics(zh1, zh2)
            val_diag = diagnose_model(model, val_X, val_cond)

            row: dict[str, object] = {
                "config_key": ckey,
                "latent_dim": int(latent_dim),
                "beta_max": float(beta_max),
                "best_epoch": int(info["best_epoch"]),
                "epochs_ran": int(info["epochs_ran"]),
                "best_val_total": float(info["best_val_total"]),
                "best_val_mse": float(info["best_val_mse"]),
                "best_val_kl": float(info["best_val_kl"]),
                "val_fp_n_subjects": int(val_fp["n_subjects"]),
                "val_fp_top1_accuracy": float(val_fp["top1_accuracy"]),
                "val_fp_top1_hits": int(val_fp["top1_hits"]),
                "val_fp_top5_accuracy": float(val_fp["top5_accuracy"]),
                "val_fp_mean_rank": float(val_fp["mean_rank"]),
                "val_active_dims_kl_gt_0_01": int(val_diag["active_dims_kl_gt_0_01"]),
                "val_active_dims_kl_gt_0_1": int(val_diag["active_dims_kl_gt_0_1"]),
                "val_output_std_ratio": float(val_diag["output_std_ratio"]),
            }

            # Persist checkpoint, history, and updated sweep results immediately (atomic JSON write).
            torch.save(model.state_dict(), ckpt_file)
            hist_file.write_text(json.dumps(info["history"]), encoding="utf-8")
            completed[ckey] = row
            tmp_progress = sweep_dir / "results.json.tmp"
            tmp_progress.write_text(json.dumps(completed, indent=2), encoding="utf-8")
            tmp_progress.replace(progress_path)

            print(
                f"[{idx:2d}/{total_cfgs}] DONE  {ckey}: ep={info['best_epoch']:3d}/{info['epochs_ran']:3d} "
                f"val_fp={val_fp['top1_hits']:3d}/{val_fp['n_subjects']} ({val_fp['top1_accuracy']:.3f}) "
                f"top5={val_fp['top5_accuracy']:.3f} mse={info['best_val_mse']:.5f} kl={info['best_val_kl']:6.2f} "
                f"active={val_diag['active_dims_kl_gt_0_01']}/{latent_dim} std_r={val_diag['output_std_ratio']:.3f}",
                flush=True,
            )

    # Order sweep results deterministically and select winner strictly on validation.
    sweep_results: list[dict[str, object]] = []
    best_row: dict[str, object] | None = None
    best_key: tuple[float, float] | None = None
    for latent_dim in LATENT_DIM_CANDIDATES:
        for beta_max in BETA_CANDIDATES:
            ckey = _config_key(latent_dim, beta_max)
            row = completed[ckey]
            sweep_results.append(row)
            key = (float(row["val_fp_top1_accuracy"]), -float(row["best_val_mse"]))
            if best_key is None or key > best_key:
                best_key = key
                best_row = row

    assert best_row is not None and best_key is not None
    best_ckey = str(best_row["config_key"])
    print(
        f"Selected {best_ckey} (d={best_row['latent_dim']}, beta_max={best_row['beta_max']:.0e}, "
        f"val_fp_top1={best_key[0]:.4f}, val_mse={-best_key[1]:.5f}).",
        flush=True,
    )

    best_model = ConnectivityCVAE(
        input_dim=N_FEATURES,
        cond_dim=train_cond.shape[1],
        hidden_dims=HIDDEN_DIMS,
        latent_dim=int(best_row["latent_dim"]),
        dropout=DROPOUT,
    )
    best_model.load_state_dict(torch.load(sweep_dir / f"{best_ckey}.pt", map_location="cpu", weights_only=True))
    best_model.eval()
    best_history = json.loads((sweep_dir / f"{best_ckey}_history.json").read_text(encoding="utf-8"))

    checkpoint = {
        "state_dict": best_model.state_dict(),
        "config": {
            "input_dim": N_FEATURES,
            "cond_dim": int(train_cond.shape[1]),
            "hidden_dims": list(HIDDEN_DIMS),
            "latent_dim": int(best_row["latent_dim"]),
            "dropout": DROPOUT,
            "beta_max": float(best_row["beta_max"]),
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "warmup_epochs": WARMUP_EPOCHS,
            "early_stop_patience": EARLY_STOP_PATIENCE,
            "best_epoch": int(best_row["best_epoch"]),
            "epochs_ran": int(best_row["epochs_ran"]),
            "seed": SEED,
            "selection_rule": "best validation half-scan top-1 accuracy, then lowest validation MSE",
        },
        "conditioning": {
            "age_mean": age_mean,
            "age_std": age_std,
            "fit_split": "train",
        },
    }
    torch.save(checkpoint, artifacts_dir / "cvae_model.pt")

    typical_mask = (train_meta["diagnosis"] == "typical").to_numpy()
    train_latents_typical = encode_means(best_model, train_X[typical_mask], train_cond[typical_mask])
    np.savez_compressed(
        artifacts_dir / "train_typical_latents.npz",
        subject_id=train_meta.loc[typical_mask, "subject_id"].to_numpy(dtype=str),
        age=train_meta.loc[typical_mask, "age"].to_numpy(dtype=np.float64),
        sex_code=train_meta.loc[typical_mask, "sex_code"].to_numpy(dtype=np.int64),
        z=train_latents_typical.astype(np.float64),
    )

    training_history = {
        "selected_config": checkpoint["config"],
        "conditioning": checkpoint["conditioning"],
        "validation_sweep": sweep_results,
        "curves": best_history,
    }
    (artifacts_dir / "training_history.json").write_text(json.dumps(training_history, indent=2), encoding="utf-8")

    print("Evaluating chosen model ONCE on the test set...", flush=True)
    metrics = evaluate_all(artifacts_dir=artifacts_dir)

    cvae_rec = metrics["cvae"]["reconstruction"]["test"]
    ta_rec = metrics["baselines"]["reconstruction"]["train_average"]["test"]
    pca_rec = metrics["baselines"]["reconstruction"]["pca_32"]["test"]
    fp = metrics["cvae"]["fingerprinting_half1_to_half2"]
    print("Part A training and test evaluation complete.", flush=True)
    print(
        f"  Test MSE: train_avg={ta_rec['mse']:.5f}, PCA-32={pca_rec['mse']:.5f}, "
        f"CVAE-{best_row['latent_dim']}={cvae_rec['mse']:.5f} "
        f"(beats_avg={metrics['cvae']['checks']['beats_train_average']}, "
        f"beats_pca32={metrics['cvae']['checks']['beats_pca_32']})",
        flush=True,
    )
    print(
        f"  Test r:   train_avg={ta_rec['mean_subject_pearson_r']:.4f}, "
        f"PCA-32={pca_rec['mean_subject_pearson_r']:.4f}, "
        f"CVAE-{best_row['latent_dim']}={cvae_rec['mean_subject_pearson_r']:.4f}",
        flush=True,
    )
    print(
        f"  Fingerprinting top-1: raw={metrics['baselines']['fingerprinting_half1_to_half2']['raw_matrices']['top1_accuracy']:.4f}, "
        f"PCA-32={metrics['baselines']['fingerprinting_half1_to_half2']['pca_32']['top1_accuracy']:.4f}, "
        f"CVAE-{best_row['latent_dim']}={fp['top1_accuracy']:.4f} ({fp['top1_hits']}/{fp['n_subjects']})",
        flush=True,
    )
    sim0 = metrics["cvae"]["simulation_at_zero"]
    print(
        f"  Simulation alpha=0: max_abs_diff_fisher_z={sim0['max_abs_diff_fisher_z']:.2e}, "
        f"max_abs_diff_r={sim0['max_abs_diff_r']:.2e}, passed={sim0['passed']}",
        flush=True,
    )
    sdir = metrics["cvae"]["simulation_direction"]
    print(
        f"  Simulation direction monotonic={sdir['monotonically_decreasing']}: "
        + ", ".join(f"a={p['alpha']}:{p['mean_latent_distance_to_c']:.3f}" for p in sdir["curve"]),
        flush=True,
    )
    if metrics.get("part_a", {}).get("pca_matched"):
        pm = metrics["part_a"]["pca_matched"]
        print(
            f"  Matched PCA-{pm['n_components']}: test MSE={pm['reconstruction_test']['mse']:.5f}, "
            f"r={pm['reconstruction_test']['mean_subject_pearson_r']:.4f}, "
            f"fp top-1={pm['fingerprinting_half1_to_half2']['top1_accuracy']:.4f} "
            f"({pm['fingerprinting_half1_to_half2']['top1_hits']}/{pm['fingerprinting_half1_to_half2']['n_subjects']})",
            flush=True,
        )


if __name__ == "__main__":
    main()
