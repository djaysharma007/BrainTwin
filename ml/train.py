"""Train the BrainTwin-ASD CVAE with validation-only tuning, then run full Phase 3 evaluation."""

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
    LATENT_DIM,
    N_FEATURES,
    ConnectivityCVAE,
    encode_means,
    make_condition_matrix,
)
from ml.evaluate import evaluate_all
from ml.split import SEED

ARTIFACTS_DIR = Path("artifacts")

BATCH_SIZE = 32
LEARNING_RATE = 1e-3
MAX_EPOCHS = 200
WARMUP_EPOCHS = 30
EARLY_STOP_PATIENCE = 25
BETA_CANDIDATES = (5e-5, 1e-4, 1.5e-4, 5e-4)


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
    seed: int = SEED,
) -> tuple[ConnectivityCVAE, dict[str, object]]:
    """Train one CVAE configuration with linear beta warmup and early stopping on validation."""
    set_seed(seed)
    model = ConnectivityCVAE(
        input_dim=N_FEATURES,
        cond_dim=train_cond.shape[1],
        hidden_dims=HIDDEN_DIMS,
        latent_dim=LATENT_DIM,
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
                raise RuntimeError(f"Non-finite training loss at epoch {epoch} (beta_max={beta_max}).")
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

        # Start early-stopping tracking once beta warmup completes so warmup does not cut training short.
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
        raise RuntimeError(f"Training ended before warmup completed for beta_max={beta_max}.")

    model.load_state_dict(best_state)
    info = {
        "beta_max": float(beta_max),
        "best_epoch": int(best_epoch),
        "epochs_ran": int(len(history)),
        "best_val_total": float(best_val_total),
        "best_val_mse": float(best_val_mse),
        "best_val_kl": float(best_val_kl),
        "history": history,
    }
    return model, info


def main(artifacts_dir: Path = ARTIFACTS_DIR) -> None:
    subjects_df = pd.read_csv(artifacts_dir / "subjects.csv", dtype={"subject_id": str})
    post = np.load(artifacts_dir / "connectivity_post_combat.npz", allow_pickle=False)

    meta_by_id = subjects_df.set_index("subject_id")
    train_ids = post["train_ids"].astype(str)
    val_ids = post["val_ids"].astype(str)
    train_meta = meta_by_id.loc[train_ids].reset_index()
    val_meta = meta_by_id.loc[val_ids].reset_index()

    train_X = post["train_X"]
    val_X = post["val_X"]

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

    print(f"Tuning beta_max on validation set only: {BETA_CANDIDATES}")
    sweep_results: list[dict[str, object]] = []
    best_model: ConnectivityCVAE | None = None
    best_info: dict[str, object] | None = None

    for beta_max in BETA_CANDIDATES:
        model, info = train_one_config(train_X, train_cond, val_X, val_cond, beta_max=beta_max, seed=SEED)
        sweep_results.append(
            {
                "beta_max": info["beta_max"],
                "best_epoch": info["best_epoch"],
                "epochs_ran": info["epochs_ran"],
                "best_val_total": info["best_val_total"],
                "best_val_mse": info["best_val_mse"],
                "best_val_kl": info["best_val_kl"],
            }
        )
        print(
            f"  beta_max={beta_max:.1e}: best_epoch={info['best_epoch']:3d}/{info['epochs_ran']:3d}, "
            f"val_mse={info['best_val_mse']:.5f}, val_kl={info['best_val_kl']:.3f}, "
            f"val_total={info['best_val_total']:.5f}"
        )
        # Select strictly by lowest validation reconstruction MSE.
        if best_info is None or info["best_val_mse"] < best_info["best_val_mse"]:
            best_model = model
            best_info = info

    assert best_model is not None and best_info is not None
    print(f"Selected beta_max={best_info['beta_max']:.1e} (best validation MSE={best_info['best_val_mse']:.5f}).")

    # Save checkpoint and age standardization parameters
    checkpoint = {
        "state_dict": best_model.state_dict(),
        "config": {
            "input_dim": N_FEATURES,
            "cond_dim": int(train_cond.shape[1]),
            "hidden_dims": list(HIDDEN_DIMS),
            "latent_dim": LATENT_DIM,
            "dropout": DROPOUT,
            "beta_max": float(best_info["beta_max"]),
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "warmup_epochs": WARMUP_EPOCHS,
            "early_stop_patience": EARLY_STOP_PATIENCE,
            "best_epoch": int(best_info["best_epoch"]),
            "epochs_ran": int(best_info["epochs_ran"]),
            "seed": SEED,
        },
        "conditioning": {
            "age_mean": age_mean,
            "age_std": age_std,
            "fit_split": "train",
        },
    }
    torch.save(checkpoint, artifacts_dir / "cvae_model.pt")

    # Pre-encode typical training subjects for deterministic CPU simulation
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
        "curves": best_info["history"],
    }
    (artifacts_dir / "training_history.json").write_text(json.dumps(training_history, indent=2), encoding="utf-8")

    print("Running full Phase 3 evaluation on untouched test set...")
    metrics = evaluate_all(artifacts_dir=artifacts_dir)

    cvae_rec = metrics["cvae"]["reconstruction"]["test"]
    ta_rec = metrics["baselines"]["reconstruction"]["train_average"]["test"]
    pca_rec = metrics["baselines"]["reconstruction"]["pca_32"]["test"]
    print("Phase 3 complete.")
    print(
        f"  Test MSE: train_avg={ta_rec['mse']:.5f}, PCA-32={pca_rec['mse']:.5f}, CVAE={cvae_rec['mse']:.5f} "
        f"(beats_avg={metrics['cvae']['checks']['beats_train_average']}, beats_pca={metrics['cvae']['checks']['beats_pca_32']})"
    )
    print(
        f"  Test r:   train_avg={ta_rec['mean_subject_pearson_r']:.4f}, "
        f"PCA-32={pca_rec['mean_subject_pearson_r']:.4f}, CVAE={cvae_rec['mean_subject_pearson_r']:.4f}"
    )
    fp = metrics["cvae"]["fingerprinting_half1_to_half2"]
    print(
        f"  Fingerprinting top-1: raw={metrics['baselines']['fingerprinting_half1_to_half2']['raw_matrices']['top1_accuracy']:.4f}, "
        f"PCA-32={metrics['baselines']['fingerprinting_half1_to_half2']['pca_32']['top1_accuracy']:.4f}, "
        f"CVAE={fp['top1_accuracy']:.4f} ({fp['top1_hits']}/{fp['n_subjects']}, chance={fp['chance_top1_accuracy']:.4f})"
    )
    sim0 = metrics["cvae"]["simulation_at_zero"]
    print(
        f"  Simulation alpha=0: max_abs_diff_fisher_z={sim0['max_abs_diff_fisher_z']:.2e}, "
        f"max_abs_diff_r={sim0['max_abs_diff_r']:.2e}, passed={sim0['passed']}"
    )
    sdir = metrics["cvae"]["simulation_direction"]
    print(
        f"  Simulation direction monotonic={sdir['monotonically_decreasing']}: "
        + ", ".join(f"a={p['alpha']}:{p['mean_latent_distance_to_c']:.3f}" for p in sdir["curve"])
    )
    ctrl = metrics["cvae"]["control_comparison"]["alpha_1_0"]
    print(
        f"  Control (alpha=1.0 mean |delta r|): autistic={ctrl['autistic']['mean_abs_delta_r']:.5f} "
        f"(n={ctrl['autistic']['n_subjects']}), typical={ctrl['typical']['mean_abs_delta_r']:.5f} "
        f"(n={ctrl['typical']['n_subjects']})"
    )


if __name__ == "__main__":
    main()
