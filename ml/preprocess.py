"""Single-command Phase 1 pipeline: download, filter, split, connectivity, ComBat."""

import csv
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from neuroHarmonize import harmonizationApply, harmonizationLearn

from ml.download import DATA_DIR, N_AAL_REGIONS, fetch_abide_and_atlas, get_phenotypic_dataframe
from ml.split import SEED, load_or_create_split

ARTIFACTS_DIR = Path("artifacts")
N_FEATURES = N_AAL_REGIONS * (N_AAL_REGIONS - 1) // 2  # 6670
EPS_CLIP = 1e-6

DX_MAP = {1: "autistic", 2: "typical"}
SEX_MAP = {1: "male", 2: "female"}


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    text = str(value).strip()
    return text == "" or text.lower() in {"nan", "none", "null", "na"}


def _parse_site(value: object) -> str | None:
    if _is_missing(value):
        return None
    site = str(value).strip()
    if site == "-9999":
        return None
    return site


def _parse_age(value: object) -> float | None:
    if _is_missing(value):
        return None
    try:
        age = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(age) or age <= 0 or age == -9999:
        return None
    return age


def _parse_code(value: object, valid_codes: set[int]) -> int | None:
    if _is_missing(value):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(numeric) or not numeric.is_integer():
        return None
    code = int(numeric)
    if code not in valid_codes:
        return None
    return code


def compute_fisher_z_vector(
    ts: np.ndarray,
    triu_i: np.ndarray,
    triu_j: np.ndarray,
) -> tuple[np.ndarray | None, str | None, list[int]]:
    """Compute upper-triangle Fisher-z connectivity vector for a (T, 116) time series."""
    arr = np.asarray(ts, dtype=np.float64)
    if arr.ndim != 2:
        return None, "invalid_ndim", []
    if arr.shape[1] != N_AAL_REGIONS:
        return None, f"wrong_region_count_{arr.shape[1]}", []
    if arr.shape[0] < 2:
        return None, "too_few_timepoints", []
    if not np.isfinite(arr).all():
        return None, "non_finite_timeseries", []

    stds = np.std(arr, axis=0)
    flat_idx = np.where(stds == 0.0)[0].tolist()
    if flat_idx:
        return None, "flat_region", flat_idx

    corr = np.corrcoef(arr, rowvar=False)
    if corr.shape != (N_AAL_REGIONS, N_AAL_REGIONS) or not np.isfinite(corr).all():
        return None, "non_finite_correlation", []

    vec_r = corr[triu_i, triu_j]
    vec_r_clipped = np.clip(vec_r, -1.0 + EPS_CLIP, 1.0 - EPS_CLIP)
    vec_z = np.arctanh(vec_r_clipped)
    if not np.isfinite(vec_z).all():
        return None, "non_finite_fisher_z", []

    return vec_z.astype(np.float64), None, []


def _build_covars(df: pd.DataFrame) -> pd.DataFrame:
    """Build numeric covariate DataFrame for neuroHarmonize."""
    return pd.DataFrame(
        {
            "SITE": df["site"].astype(str).to_numpy(),
            "AGE_AT_SCAN": df["age"].astype(np.float64).to_numpy(),
            "SEX": df["sex_code"].astype(np.float64).to_numpy(),
            "DX_GROUP": df["diagnosis_code"].astype(np.float64).to_numpy(),
        }
    ).reset_index(drop=True)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_pipeline(data_dir: Path = DATA_DIR, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    triu_i, triu_j = np.triu_indices(N_AAL_REGIONS, k=1)
    assert len(triu_i) == N_FEATURES

    print("Step 1: Fetching ABIDE I (CPAC, rois_aal, band-pass, no GSR, quality-checked) and AAL labels...")
    abide, region_indices, region_names = fetch_abide_and_atlas(data_dir=data_dir)
    pheno = get_phenotypic_dataframe(abide)
    rois_list = abide.rois_aal

    if len(pheno) != len(rois_list):
        raise ValueError(f"Mismatch between phenotypic rows ({len(pheno)}) and ROI arrays ({len(rois_list)}).")

    fetched_count = len(pheno)
    print(f"Fetched {fetched_count} quality-checked subjects from nilearn.")

    required_pheno_cols = {"SUB_ID", "SITE_ID", "AGE_AT_SCAN", "SEX", "DX_GROUP"}
    missing_cols = required_pheno_cols - set(pheno.columns)
    if missing_cols:
        raise ValueError(f"Expected phenotypic columns missing: {sorted(missing_cols)}")

    print("Step 1b: Filtering subjects and computing full-scan Fisher-z connectivity...")
    exclusions: list[dict[str, object]] = []
    kept_rows: list[dict[str, object]] = []
    kept_vectors: list[np.ndarray] = []
    kept_ts: dict[str, np.ndarray] = {}

    for i in range(fetched_count):
        row = pheno.iloc[i]
        raw_id = row["SUB_ID"]
        subject_id = str(raw_id).strip() if not _is_missing(raw_id) else f"row_{i}"
        site = _parse_site(row["SITE_ID"])
        age = _parse_age(row["AGE_AT_SCAN"])
        sex_raw = _parse_code(row["SEX"], {1, 2})
        dx_raw = _parse_code(row["DX_GROUP"], {1, 2})

        missing_fields: list[str] = []
        if _is_missing(raw_id):
            missing_fields.append("SUB_ID")
        if site is None:
            missing_fields.append("SITE_ID")
        if age is None:
            missing_fields.append(f"AGE_AT_SCAN={row['AGE_AT_SCAN']}")
        if sex_raw is None:
            missing_fields.append(f"SEX={row['SEX']}")
        if dx_raw is None:
            missing_fields.append(f"DX_GROUP={row['DX_GROUP']}")

        if missing_fields:
            exclusions.append(
                {
                    "subject_id": subject_id,
                    "site": site or "",
                    "reason": "missing_phenotypic",
                    "details": "; ".join(missing_fields),
                }
            )
            continue

        ts = np.asarray(rois_list[i], dtype=np.float64)
        vec_z, reason, flat_idx = compute_fisher_z_vector(ts, triu_i, triu_j)
        if reason is not None:
            if flat_idx:
                details = ", ".join(f"{idx}:{region_names[idx]}" for idx in flat_idx)
            else:
                details = f"shape={ts.shape}"
            exclusions.append(
                {
                    "subject_id": subject_id,
                    "site": site,
                    "reason": reason,
                    "details": details,
                }
            )
            continue

        assert vec_z is not None
        assert sex_raw is not None and dx_raw is not None and age is not None and site is not None
        # Binary encoding for ComBat covariates: sex 0=male, 1=female; diagnosis 0=typical, 1=autistic
        kept_rows.append(
            {
                "subject_id": subject_id,
                "site": site,
                "age": float(age),
                "sex": SEX_MAP[sex_raw],
                "sex_code": 0 if sex_raw == 1 else 1,
                "diagnosis": DX_MAP[dx_raw],
                "diagnosis_code": 0 if dx_raw == 2 else 1,
                "n_timepoints": int(ts.shape[0]),
            }
        )
        kept_vectors.append(vec_z)
        kept_ts[subject_id] = ts

    subjects_df = pd.DataFrame(kept_rows)
    if subjects_df.empty:
        raise RuntimeError("No subjects remained after filtering.")
    if subjects_df["subject_id"].duplicated().any():
        dups = subjects_df.loc[subjects_df["subject_id"].duplicated(), "subject_id"].tolist()
        raise ValueError(f"Duplicate SUB_IDs found in kept subjects: {dups[:10]}")

    # Keep deterministic ordering by subject_id
    id_to_vec = {r["subject_id"]: v for r, v in zip(kept_rows, kept_vectors)}
    subjects_df = subjects_df.sort_values("subject_id").reset_index(drop=True)

    print(f"Kept {len(subjects_df)} subjects; excluded {len(exclusions)}.")

    print("Step 2: Creating or loading frozen stratified split (70/15/15 by site and diagnosis)...")
    split_path = artifacts_dir / "split.json"
    split, cell_counts, created_new = load_or_create_split(subjects_df, split_path, seed=SEED)
    print(
        f"{'Created' if created_new else 'Loaded existing'} split.json: "
        f"train={len(split['train'])}, validation={len(split['validation'])}, test={len(split['test'])}."
    )

    split_map: dict[str, str] = {}
    for split_name in ("train", "validation", "test"):
        for sid in split[split_name]:
            split_map[str(sid)] = split_name
    subjects_df["split"] = subjects_df["subject_id"].map(split_map)

    train_df = subjects_df[subjects_df["split"] == "train"].sort_values("subject_id").reset_index(drop=True)
    val_df = subjects_df[subjects_df["split"] == "validation"].sort_values("subject_id").reset_index(drop=True)
    test_df = subjects_df[subjects_df["split"] == "test"].sort_values("subject_id").reset_index(drop=True)

    train_X_pre = np.vstack([id_to_vec[sid] for sid in train_df["subject_id"]])
    val_X_pre = np.vstack([id_to_vec[sid] for sid in val_df["subject_id"]])
    test_X_pre = np.vstack([id_to_vec[sid] for sid in test_df["subject_id"]])

    # Compute half-scan matrices for validation and test subjects
    print("Step 3: Computing first-half and second-half matrices for validation and test subjects...")

    def _compute_halves(split_df: pd.DataFrame) -> tuple[list[dict[str, object]], list[str], np.ndarray, np.ndarray, pd.DataFrame]:
        excl: list[dict[str, object]] = []
        valid_ids: list[str] = []
        h1_list: list[np.ndarray] = []
        h2_list: list[np.ndarray] = []

        for _, srow in split_df.iterrows():
            sid = str(srow["subject_id"])
            site = str(srow["site"])
            ts = kept_ts[sid]
            mid = ts.shape[0] // 2
            if mid < 2 or (ts.shape[0] - mid) < 2:
                excl.append(
                    {
                        "subject_id": sid,
                        "site": site,
                        "half": "both",
                        "reason": "too_few_timepoints",
                        "details": f"n_timepoints={ts.shape[0]}",
                    }
                )
                continue

            vec1, r1, flat1 = compute_fisher_z_vector(ts[:mid], triu_i, triu_j)
            vec2, r2, flat2 = compute_fisher_z_vector(ts[mid:], triu_i, triu_j)
            if r1 is not None or r2 is not None:
                if r1 is not None:
                    details1 = ", ".join(f"{idx}:{region_names[idx]}" for idx in flat1) if flat1 else f"half1_T={mid}"
                    excl.append(
                        {"subject_id": sid, "site": site, "half": "first", "reason": r1, "details": details1}
                    )
                if r2 is not None:
                    details2 = (
                        ", ".join(f"{idx}:{region_names[idx]}" for idx in flat2)
                        if flat2
                        else f"half2_T={ts.shape[0] - mid}"
                    )
                    excl.append(
                        {"subject_id": sid, "site": site, "half": "second", "reason": r2, "details": details2}
                    )
                continue

            assert vec1 is not None and vec2 is not None
            valid_ids.append(sid)
            h1_list.append(vec1)
            h2_list.append(vec2)

        valid_set = set(valid_ids)
        h1_pre = np.vstack(h1_list) if h1_list else np.empty((0, N_FEATURES), dtype=np.float64)
        h2_pre = np.vstack(h2_list) if h2_list else np.empty((0, N_FEATURES), dtype=np.float64)
        valid_df = split_df[split_df["subject_id"].isin(valid_set)].sort_values("subject_id").reset_index(drop=True)
        assert valid_df["subject_id"].tolist() == valid_ids
        return excl, valid_ids, h1_pre, h2_pre, valid_df

    half_scan_exclusions, half_valid_ids, half1_X_pre, half2_X_pre, half_df = _compute_halves(test_df)
    half_test_ids = np.array(half_valid_ids, dtype=str)
    half_valid_set = set(half_valid_ids)

    val_half_scan_exclusions, val_half_valid_ids, val_half1_X_pre, val_half2_X_pre, val_half_df = _compute_halves(val_df)
    val_half_ids = np.array(val_half_valid_ids, dtype=str)

    subjects_df["half_scan_valid"] = subjects_df["subject_id"].apply(
        lambda sid: (sid in half_valid_set) if split_map[sid] == "test" else ((sid in set(val_half_valid_ids)) if split_map[sid] == "validation" else "")
    )

    # Step 4: Fit ComBat on training set only, then apply to val, test, and validation/test half-scans
    print("Step 4: Fitting ComBat (neuroHarmonize) on training set only...")
    train_covars = _build_covars(train_df)
    val_covars = _build_covars(val_df)
    test_covars = _build_covars(test_df)
    half_covars = _build_covars(half_df)
    val_half_covars = _build_covars(val_half_df)

    # Check every feature has non-zero variance in train before ComBat
    train_feature_std = np.std(train_X_pre, axis=0)
    zero_var_features = int(np.sum(train_feature_std == 0.0))
    if zero_var_features > 0:
        raise ValueError(f"Found {zero_var_features} zero-variance connectivity features in training data.")

    combat_model, train_X_post = harmonizationLearn(train_X_pre, train_covars, seed=SEED)
    val_X_post = harmonizationApply(val_X_pre, val_covars, combat_model)
    test_X_post = harmonizationApply(test_X_pre, test_covars, combat_model)
    if len(half_df) > 0:
        half1_X_post = harmonizationApply(half1_X_pre, half_covars, combat_model)
        half2_X_post = harmonizationApply(half2_X_pre, half_covars, combat_model)
    else:
        half1_X_post = np.empty((0, N_FEATURES), dtype=np.float64)
        half2_X_post = np.empty((0, N_FEATURES), dtype=np.float64)
    if len(val_half_df) > 0:
        val_half1_X_post = harmonizationApply(val_half1_X_pre, val_half_covars, combat_model)
        val_half2_X_post = harmonizationApply(val_half2_X_pre, val_half_covars, combat_model)
    else:
        val_half1_X_post = np.empty((0, N_FEATURES), dtype=np.float64)
        val_half2_X_post = np.empty((0, N_FEATURES), dtype=np.float64)

    for name, arr in (
        ("train_X_pre", train_X_pre),
        ("val_X_pre", val_X_pre),
        ("test_X_pre", test_X_pre),
        ("half1_X_pre", half1_X_pre),
        ("half2_X_pre", half2_X_pre),
        ("val_half1_X_pre", val_half1_X_pre),
        ("val_half2_X_pre", val_half2_X_pre),
        ("train_X_post", train_X_post),
        ("val_X_post", val_X_post),
        ("test_X_post", test_X_post),
        ("half1_X_post", half1_X_post),
        ("half2_X_post", half2_X_post),
        ("val_half1_X_post", val_half1_X_post),
        ("val_half2_X_post", val_half2_X_post),
    ):
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values detected in {name}!")

    print("Step 5: Saving artifacts...")
    _write_csv(
        artifacts_dir / "exclusions.csv",
        ["subject_id", "site", "reason", "details"],
        exclusions,
    )
    _write_csv(
        artifacts_dir / "half_scan_exclusions.csv",
        ["subject_id", "site", "half", "reason", "details"],
        half_scan_exclusions,
    )
    _write_csv(
        artifacts_dir / "val_half_scan_exclusions.csv",
        ["subject_id", "site", "half", "reason", "details"],
        val_half_scan_exclusions,
    )
    np.savez_compressed(
        artifacts_dir / "val_half_scans.npz",
        val_half_ids=val_half_ids,
        val_half1_X_pre=val_half1_X_pre.astype(np.float64),
        val_half2_X_pre=val_half2_X_pre.astype(np.float64),
        val_half1_X_post=val_half1_X_post.astype(np.float64),
        val_half2_X_post=val_half2_X_post.astype(np.float64),
    )
    subjects_df.to_csv(artifacts_dir / "subjects.csv", index=False)

    with (artifacts_dir / "region_names.json").open("w", encoding="utf-8") as f:
        json.dump({"indices": region_indices, "names": region_names}, f, indent=2)

    np.savez_compressed(
        artifacts_dir / "connectivity_pre_combat.npz",
        train_ids=train_df["subject_id"].to_numpy(dtype=str),
        train_X=train_X_pre.astype(np.float64),
        val_ids=val_df["subject_id"].to_numpy(dtype=str),
        val_X=val_X_pre.astype(np.float64),
        test_ids=test_df["subject_id"].to_numpy(dtype=str),
        test_X=test_X_pre.astype(np.float64),
        half_test_ids=half_test_ids,
        half1_X=half1_X_pre.astype(np.float64),
        half2_X=half2_X_pre.astype(np.float64),
        triu_i=triu_i,
        triu_j=triu_j,
    )
    np.savez_compressed(
        artifacts_dir / "connectivity_post_combat.npz",
        train_ids=train_df["subject_id"].to_numpy(dtype=str),
        train_X=train_X_post.astype(np.float64),
        val_ids=val_df["subject_id"].to_numpy(dtype=str),
        val_X=val_X_post.astype(np.float64),
        test_ids=test_df["subject_id"].to_numpy(dtype=str),
        test_X=test_X_post.astype(np.float64),
        half_test_ids=half_test_ids,
        half1_X=half1_X_post.astype(np.float64),
        half2_X=half2_X_post.astype(np.float64),
        triu_i=triu_i,
        triu_j=triu_j,
    )

    with (artifacts_dir / "combat_model.pkl").open("wb") as f:
        pickle.dump(
            {
                "model": combat_model,
                "covariates": ["SITE", "AGE_AT_SCAN", "SEX", "DX_GROUP"],
                "fit_split": "train",
                "n_train": len(train_df),
                "seed": SEED,
            },
            f,
        )

    exclusion_reason_counts: dict[str, int] = {}
    for ex in exclusions:
        r = str(ex["reason"])
        exclusion_reason_counts[r] = exclusion_reason_counts.get(r, 0) + 1

    half_excluded_unique = sorted({str(ex["subject_id"]) for ex in half_scan_exclusions})

    # Split counts by site and by sex
    by_site: list[dict[str, object]] = []
    for site, grp in subjects_df.groupby("site", sort=True):
        sc = grp["split"].value_counts()
        dc = grp["diagnosis"].value_counts()
        by_site.append(
            {
                "site": str(site),
                "total": int(len(grp)),
                "train": int(sc.get("train", 0)),
                "validation": int(sc.get("validation", 0)),
                "test": int(sc.get("test", 0)),
                "autistic": int(dc.get("autistic", 0)),
                "typical": int(dc.get("typical", 0)),
            }
        )

    by_sex: list[dict[str, object]] = []
    for sex, grp in subjects_df.groupby("sex", sort=True):
        sc = grp["split"].value_counts()
        dc = grp["diagnosis"].value_counts()
        by_sex.append(
            {
                "sex": str(sex),
                "total": int(len(grp)),
                "train": int(sc.get("train", 0)),
                "validation": int(sc.get("validation", 0)),
                "test": int(sc.get("test", 0)),
                "autistic": int(dc.get("autistic", 0)),
                "typical": int(dc.get("typical", 0)),
            }
        )

    by_dx: dict[str, int] = {
        str(k): int(v) for k, v in subjects_df["diagnosis"].value_counts().sort_index().items()
    }

    summary = {
        "dataset": "ABIDE I (Preprocessed Connectomes Project)",
        "fetch_params": {
            "pipeline": "cpac",
            "derivatives": ["rois_aal"],
            "band_pass_filtering": True,
            "global_signal_regression": False,
            "quality_checked": True,
        },
        "seed": SEED,
        "n_regions": N_AAL_REGIONS,
        "n_features": N_FEATURES,
        "fetched_count": fetched_count,
        "excluded_count": len(exclusions),
        "excluded_by_reason": exclusion_reason_counts,
        "kept_count": int(len(subjects_df)),
        "diagnosis_counts": by_dx,
        "split_counts": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "n_sites": int(subjects_df["site"].nunique()),
        "split_by_site_and_diagnosis": cell_counts,
        "split_by_site": by_site,
        "split_by_sex": by_sex,
        "half_scan_test": {
            "total_test_subjects": int(len(test_df)),
            "valid_subjects": int(len(half_valid_ids)),
            "excluded_subjects": int(len(half_excluded_unique)),
            "excluded_subject_ids": half_excluded_unique,
        },
        "fisher_z_stats": {
            "pre_combat_train_mean": float(np.mean(train_X_pre)),
            "pre_combat_train_std": float(np.std(train_X_pre)),
            "post_combat_train_mean": float(np.mean(train_X_post)),
            "post_combat_train_std": float(np.std(train_X_post)),
            "post_combat_test_min": float(np.min(test_X_post)),
            "post_combat_test_max": float(np.max(test_X_post)),
        },
        "combat_note": "ComBat fitted on training set only, preserving AGE_AT_SCAN, SEX, and DX_GROUP. Applied to validation, test, and test half-scan matrices using their dataset labels.",
    }

    with (artifacts_dir / "preprocessing_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Phase 1 complete.")
    print(f"  Fetched: {fetched_count} | Excluded: {len(exclusions)} ({exclusion_reason_counts}) | Kept: {len(subjects_df)}")
    print(f"  Split: train={len(train_df)}, validation={len(val_df)}, test={len(test_df)} across {summary['n_sites']} sites")
    print(f"  Half-scan test valid: {len(half_valid_ids)} / {len(test_df)} (excluded: {len(half_excluded_unique)})")
    print(
        f"  Fisher-z train mean/std: pre=({summary['fisher_z_stats']['pre_combat_train_mean']:.4f}, "
        f"{summary['fisher_z_stats']['pre_combat_train_std']:.4f}), "
        f"post=({summary['fisher_z_stats']['post_combat_train_mean']:.4f}, "
        f"{summary['fisher_z_stats']['post_combat_train_std']:.4f})"
    )


if __name__ == "__main__":
    run_pipeline()
