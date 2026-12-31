"""Conditional Variational Autoencoder (CVAE) and deterministic simulation helpers."""

import numpy as np
import torch
from torch import nn

N_FEATURES = 6670
LATENT_DIM = 32
HIDDEN_DIMS = (512, 128)
DROPOUT = 0.3
COND_DIM = 2  # standardized age, binary sex_code (0=male, 1=female)


class ConnectivityCVAE(nn.Module):
    """CVAE: 6670 -> 512 -> 128 -> 32 latent, mirrored decoder, conditioned on age and sex."""

    def __init__(
        self,
        input_dim: int = N_FEATURES,
        cond_dim: int = COND_DIM,
        hidden_dims: tuple[int, int] = HIDDEN_DIMS,
        latent_dim: int = LATENT_DIM,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        h1, h2 = hidden_dims
        self.input_dim = input_dim
        self.cond_dim = cond_dim
        self.hidden_dims = hidden_dims
        self.latent_dim = latent_dim
        self.dropout = dropout

        self.encoder = nn.Sequential(
            nn.Linear(input_dim + cond_dim, h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.fc_mu = nn.Linear(h2, latent_dim)
        self.fc_logvar = nn.Linear(h2, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + cond_dim, h2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h2, h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, input_dim),
        )

    def encode(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(torch.cat([x, cond], dim=1))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.decoder(torch.cat([z, cond], dim=1))

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x, cond)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z, cond)
        return x_hat, mu, logvar


def make_condition_matrix(
    ages: np.ndarray,
    sex_codes: np.ndarray,
    age_mean: float,
    age_std: float,
) -> np.ndarray:
    """Build (n, 2) float32 condition matrix from age and binary sex_code (0=male, 1=female)."""
    if age_std <= 0.0:
        raise ValueError(f"age_std must be positive, got {age_std}")
    age_scaled = (np.asarray(ages, dtype=np.float64) - age_mean) / age_std
    sex_arr = np.asarray(sex_codes, dtype=np.float64)
    return np.column_stack([age_scaled, sex_arr]).astype(np.float32)


def encode_means(
    model: ConnectivityCVAE,
    X: np.ndarray,
    cond: np.ndarray,
) -> np.ndarray:
    """Deterministically encode matrices to latent mean vectors (mu)."""
    model.eval()
    with torch.no_grad():
        x_t = torch.from_numpy(np.asarray(X, dtype=np.float32))
        c_t = torch.from_numpy(np.asarray(cond, dtype=np.float32))
        mu, _ = model.encode(x_t, c_t)
    return mu.numpy().astype(np.float64)


def reconstruct_deterministic(
    model: ConnectivityCVAE,
    X: np.ndarray,
    cond: np.ndarray,
) -> np.ndarray:
    """Deterministically reconstruct matrices using latent mean (mu)."""
    model.eval()
    with torch.no_grad():
        x_t = torch.from_numpy(np.asarray(X, dtype=np.float32))
        c_t = torch.from_numpy(np.asarray(cond, dtype=np.float32))
        mu, _ = model.encode(x_t, c_t)
        x_hat = model.decode(mu, c_t)
    return x_hat.numpy().astype(np.float64)


def find_reference_group(
    subject_age: float,
    subject_sex_code: int,
    ref_ages: np.ndarray,
    ref_sex_codes: np.ndarray,
    ref_latents: np.ndarray,
    initial_window: int = 3,
    min_count: int = 20,
) -> tuple[np.ndarray, int, int]:
    """Find centroid of typical training subjects of the same sex within a widening age window."""
    same_sex_mask = ref_sex_codes == subject_sex_code
    total_same_sex = int(np.sum(same_sex_mask))
    if total_same_sex < min_count:
        raise ValueError(
            f"Fewer than {min_count} typical training subjects exist for sex_code={subject_sex_code} "
            f"(found {total_same_sex})."
        )

    age_diffs = np.abs(ref_ages - subject_age)
    max_diff = int(np.ceil(float(np.max(age_diffs[same_sex_mask]))))
    window = initial_window
    while window <= max_diff:
        mask = same_sex_mask & (age_diffs <= window)
        count = int(np.sum(mask))
        if count >= min_count:
            centroid = np.mean(ref_latents[mask], axis=0).astype(np.float64)
            return centroid, int(window), count
        window += 1

    # Fallback unreachable when total_same_sex >= min_count, kept loud as an assertion.
    raise RuntimeError("Failed to find reference group despite sufficient typical training subjects.")


def simulate_subject(
    model: ConnectivityCVAE,
    x_fisher_z: np.ndarray,
    age: float,
    sex_code: int,
    alpha: float,
    age_mean: float,
    age_std: float,
    ref_ages: np.ndarray,
    ref_sex_codes: np.ndarray,
    ref_latents: np.ndarray,
    initial_window: int = 3,
    min_count: int = 20,
) -> dict[str, object]:
    """Run deterministic latent shift simulation for one subject.

    Returns x + decode(z') - decode(z) in Fisher-z space and tanh-converted Pearson r values.
    """
    if not np.isfinite(alpha) or alpha < 0.0 or alpha > 1.0:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}")

    x_vec = np.asarray(x_fisher_z, dtype=np.float64)
    cond_np = make_condition_matrix(
        np.array([age], dtype=np.float64),
        np.array([sex_code], dtype=np.float64),
        age_mean=age_mean,
        age_std=age_std,
    )

    model.eval()
    with torch.no_grad():
        x_t = torch.from_numpy(x_vec.astype(np.float32)).unsqueeze(0)
        c_t = torch.from_numpy(cond_np)
        mu_t, _ = model.encode(x_t, c_t)
        z = mu_t.squeeze(0).numpy().astype(np.float64)

        centroid, window_years, ref_count = find_reference_group(
            subject_age=float(age),
            subject_sex_code=int(sex_code),
            ref_ages=ref_ages,
            ref_sex_codes=ref_sex_codes,
            ref_latents=ref_latents,
            initial_window=initial_window,
            min_count=min_count,
        )

        z_prime = z + float(alpha) * (centroid - z)

        dec_z = model.decode(torch.from_numpy(z.astype(np.float32)).unsqueeze(0), c_t).squeeze(0).numpy().astype(np.float64)
        dec_z_prime = (
            model.decode(torch.from_numpy(z_prime.astype(np.float32)).unsqueeze(0), c_t)
            .squeeze(0)
            .numpy()
            .astype(np.float64)
        )

    delta_z = dec_z_prime - dec_z
    x_sim = x_vec + delta_z

    r_orig = np.tanh(x_vec)
    r_sim = np.tanh(x_sim)
    r_diff = r_sim - r_orig

    return {
        "x_sim_fisher_z": x_sim,
        "r_orig": r_orig,
        "r_sim": r_sim,
        "r_diff": r_diff,
        "z": z,
        "z_prime": z_prime,
        "centroid": centroid,
        "latent_distance_before": float(np.linalg.norm(z - centroid)),
        "latent_distance_after": float(np.linalg.norm(z_prime - centroid)),
        "age_window_years": int(window_years),
        "reference_count": int(ref_count),
    }
