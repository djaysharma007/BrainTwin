"""FastAPI backend serving BrainTwin-ASD test subjects, connectivity, simulation, and report."""

import json
import math
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from ml.cvae import ConnectivityCVAE, simulate_subject

ARTIFACTS_DIR = Path("artifacts")
DISCLAIMER = "Model-generated hypothesis. Not a diagnosis or a treatment prediction."
TOP_CHANGES_COUNT = 20
N_REGIONS = 116


class SimulateRequest(BaseModel):
    alpha: float = Field(..., ge=0.0, le=1.0, description="Simulation strength in [0, 1].")

    @field_validator("alpha")
    @classmethod
    def check_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("alpha must be a finite number between 0 and 1.")
        return value


@dataclass
class AppState:
    subjects: list[dict[str, object]]
    subject_by_id: dict[str, dict[str, object]]
    test_index_by_id: dict[str, int]
    test_X: np.ndarray
    triu_i: np.ndarray
    triu_j: np.ndarray
    region_names: list[str]
    region_indices: list[str]
    model: ConnectivityCVAE
    age_mean: float
    age_std: float
    ref_ages: np.ndarray
    ref_sex_codes: np.ndarray
    ref_latents: np.ndarray
    report: dict[str, object]


def _vector_to_matrix(vec: np.ndarray, triu_i: np.ndarray, triu_j: np.ndarray, diag_value: float) -> np.ndarray:
    mat = np.full((N_REGIONS, N_REGIONS), diag_value, dtype=np.float64)
    mat[triu_i, triu_j] = vec
    mat[triu_j, triu_i] = vec
    return mat


def load_app_state(artifacts_dir: Path = ARTIFACTS_DIR) -> AppState:
    required = [
        artifacts_dir / "subjects.csv",
        artifacts_dir / "region_names.json",
        artifacts_dir / "connectivity_post_combat.npz",
        artifacts_dir / "cvae_model.pt",
        artifacts_dir / "train_typical_latents.npz",
        artifacts_dir / "metrics.json",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Required artifact(s) missing: {', '.join(missing)}. Run Phases 1–3 before starting the API."
        )

    subjects_df = pd.read_csv(artifacts_dir / "subjects.csv", dtype={"subject_id": str})
    test_df = subjects_df[subjects_df["split"] == "test"].sort_values("subject_id").reset_index(drop=True)

    post = np.load(artifacts_dir / "connectivity_post_combat.npz", allow_pickle=False)
    test_ids = post["test_ids"].astype(str).tolist()
    test_X = post["test_X"].astype(np.float64)
    triu_i = post["triu_i"].astype(np.int64)
    triu_j = post["triu_j"].astype(np.int64)

    if test_ids != test_df["subject_id"].tolist():
        raise ValueError("Mismatch between subjects.csv test IDs and connectivity_post_combat.npz test_ids.")

    subjects: list[dict[str, object]] = []
    subject_by_id: dict[str, dict[str, object]] = {}
    for _, row in test_df.iterrows():
        sid = str(row["subject_id"])
        rec = {
            "subject_id": sid,
            "site": str(row["site"]),
            "age": float(row["age"]),
            "sex": str(row["sex"]),
            "sex_code": int(row["sex_code"]),
            "diagnosis": str(row["diagnosis"]),
            "diagnosis_label": "autistic" if str(row["diagnosis"]) == "autistic" else "typical group",
            "n_timepoints": int(row["n_timepoints"]),
        }
        subjects.append(rec)
        subject_by_id[sid] = rec

    test_index_by_id = {sid: idx for idx, sid in enumerate(test_ids)}

    regions_json = json.loads((artifacts_dir / "region_names.json").read_text(encoding="utf-8"))
    region_names = list(regions_json["names"])
    region_indices = list(regions_json["indices"])
    if len(region_names) != N_REGIONS:
        raise ValueError(f"Expected {N_REGIONS} region names, got {len(region_names)}.")

    ckpt = torch.load(artifacts_dir / "cvae_model.pt", map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    cond_stats = ckpt["conditioning"]
    model = ConnectivityCVAE(
        input_dim=int(cfg["input_dim"]),
        cond_dim=int(cfg["cond_dim"]),
        hidden_dims=(int(cfg["hidden_dims"][0]), int(cfg["hidden_dims"][1])),
        latent_dim=int(cfg["latent_dim"]),
        dropout=float(cfg["dropout"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    ref_npz = np.load(artifacts_dir / "train_typical_latents.npz", allow_pickle=False)
    report = json.loads((artifacts_dir / "metrics.json").read_text(encoding="utf-8"))

    return AppState(
        subjects=subjects,
        subject_by_id=subject_by_id,
        test_index_by_id=test_index_by_id,
        test_X=test_X,
        triu_i=triu_i,
        triu_j=triu_j,
        region_names=region_names,
        region_indices=region_indices,
        model=model,
        age_mean=float(cond_stats["age_mean"]),
        age_std=float(cond_stats["age_std"]),
        ref_ages=ref_npz["age"].astype(np.float64),
        ref_sex_codes=ref_npz["sex_code"].astype(np.int64),
        ref_latents=ref_npz["z"].astype(np.float64),
        report=report,
    )


def create_app(artifacts_dir: Path = ARTIFACTS_DIR) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.brain = load_app_state(artifacts_dir=artifacts_dir)
        yield

    app = FastAPI(title="BrainTwin-ASD API", version="1.0.0", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    def _get_state() -> AppState:
        return app.state.brain

    def _require_subject(subject_id: str) -> tuple[dict[str, object], int]:
        state = _get_state()
        if subject_id not in state.subject_by_id:
            raise HTTPException(status_code=404, detail=f"Test subject '{subject_id}' not found.")
        return state.subject_by_id[subject_id], state.test_index_by_id[subject_id]

    @app.get("/subjects")
    def list_subjects() -> dict[str, object]:
        state = _get_state()
        return {
            "count": len(state.subjects),
            "dataset_group_note": "Diagnosis labels come directly from the ABIDE I dataset. This app never predicts diagnosis.",
            "subjects": state.subjects,
        }

    @app.get("/subjects/{subject_id}/connectivity")
    def get_connectivity(subject_id: str) -> dict[str, object]:
        state = _get_state()
        subject, idx = _require_subject(subject_id)
        x_fisher_z = state.test_X[idx]
        r_vec = np.tanh(x_fisher_z)
        matrix_r = _vector_to_matrix(r_vec, state.triu_i, state.triu_j, diag_value=1.0)
        return {
            "subject": subject,
            "value_scale": "pearson_r",
            "region_indices": state.region_indices,
            "region_names": state.region_names,
            "matrix": np.round(matrix_r, 6).tolist(),
        }

    @app.post("/subjects/{subject_id}/simulate")
    def simulate(subject_id: str, payload: SimulateRequest) -> dict[str, object]:
        state = _get_state()
        subject, idx = _require_subject(subject_id)
        x_fisher_z = state.test_X[idx]

        result = simulate_subject(
            model=state.model,
            x_fisher_z=x_fisher_z,
            age=float(subject["age"]),
            sex_code=int(subject["sex_code"]),
            alpha=float(payload.alpha),
            age_mean=state.age_mean,
            age_std=state.age_std,
            ref_ages=state.ref_ages,
            ref_sex_codes=state.ref_sex_codes,
            ref_latents=state.ref_latents,
        )

        r_orig = result["r_orig"]
        r_sim = result["r_sim"]
        r_diff = result["r_diff"]

        orig_mat = _vector_to_matrix(r_orig, state.triu_i, state.triu_j, diag_value=1.0)
        sim_mat = _vector_to_matrix(r_sim, state.triu_i, state.triu_j, diag_value=1.0)
        diff_mat = _vector_to_matrix(r_diff, state.triu_i, state.triu_j, diag_value=0.0)

        abs_diff = np.abs(r_diff)
        top_idx = np.argsort(-abs_diff)[:TOP_CHANGES_COUNT]
        top_changes = []
        for edge_idx in top_idx:
            ri = int(state.triu_i[edge_idx])
            rj = int(state.triu_j[edge_idx])
            top_changes.append(
                {
                    "region_i": ri,
                    "region_j": rj,
                    "region_a": state.region_names[ri],
                    "region_b": state.region_names[rj],
                    "original_r": float(r_orig[edge_idx]),
                    "simulated_r": float(r_sim[edge_idx]),
                    "delta_r": float(r_diff[edge_idx]),
                    "abs_delta_r": float(abs_diff[edge_idx]),
                }
            )

        return {
            "subject": subject,
            "alpha": float(payload.alpha),
            "disclaimer": DISCLAIMER,
            "value_scale": "pearson_r",
            "region_indices": state.region_indices,
            "region_names": state.region_names,
            "original_matrix": np.round(orig_mat, 6).tolist(),
            "simulated_matrix": np.round(sim_mat, 6).tolist(),
            "difference_matrix": np.round(diff_mat, 6).tolist(),
            "top_changes": top_changes,
            "summary": {
                "mean_abs_delta_r": float(np.mean(abs_diff)),
                "max_abs_delta_r": float(np.max(abs_diff)),
                "latent_distance_before": float(result["latent_distance_before"]),
                "latent_distance_after": float(result["latent_distance_after"]),
            },
            "reference_group": {
                "group": "typical training subjects",
                "sex": str(subject["sex"]),
                "age_window_years": int(result["age_window_years"]),
                "count": int(result["reference_count"]),
                "min_required": 20,
            },
        }

    @app.get("/report")
    def get_report() -> dict[str, object]:
        state = _get_state()
        return state.report

    return app


app = create_app()
