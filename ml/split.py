"""Fixed, stratified subject split (70% train / 15% validation / 15% test)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42


def make_stratified_split(
    subjects_df: pd.DataFrame,
    seed: int = SEED,
) -> tuple[dict[str, list[str]], list[dict[str, object]]]:
    """Split subjects within each (site, diagnosis) cell.

    Per project decision:
    - Drop nobody.
    - Within each (site, diagnosis) cell, sort subject IDs, shuffle with fixed seed,
      take round(0.15 * n) for validation and round(0.15 * n) for test, and put the
      rest in train.
    - Assert every cell has >= 1 subject in train and every site appears in train.
    """
    required_cols = {"subject_id", "site", "diagnosis"}
    missing = required_cols - set(subjects_df.columns)
    if missing:
        raise ValueError(f"Missing columns required for split: {sorted(missing)}")

    if subjects_df["subject_id"].duplicated().any():
        dups = subjects_df.loc[subjects_df["subject_id"].duplicated(), "subject_id"].tolist()
        raise ValueError(f"Duplicate subject IDs found before splitting: {dups[:10]}")

    rng = np.random.default_rng(seed)
    train_ids: list[str] = []
    val_ids: list[str] = []
    test_ids: list[str] = []
    cell_counts: list[dict[str, object]] = []

    grouped = subjects_df.sort_values(["site", "diagnosis", "subject_id"]).groupby(
        ["site", "diagnosis"], sort=True
    )

    for (site, diagnosis), group in grouped:
        ids = sorted(group["subject_id"].astype(str).tolist())
        perm = rng.permutation(len(ids))
        shuffled = [ids[i] for i in perm]

        n = len(shuffled)
        n_val = round(0.15 * n)
        n_test = round(0.15 * n)
        n_train = n - n_val - n_test

        if n_train < 1:
            raise ValueError(
                f"Cell ({site}, {diagnosis}) has n={n}, giving n_train={n_train}. "
                "Cannot guarantee every site appears in train."
            )

        cell_val = sorted(shuffled[:n_val])
        cell_test = sorted(shuffled[n_val : n_val + n_test])
        cell_train = sorted(shuffled[n_val + n_test :])

        train_ids.extend(cell_train)
        val_ids.extend(cell_val)
        test_ids.extend(cell_test)
        cell_counts.append(
            {
                "site": str(site),
                "diagnosis": str(diagnosis),
                "total": int(n),
                "train": int(len(cell_train)),
                "validation": int(len(cell_val)),
                "test": int(len(cell_test)),
            }
        )

    split = {
        "seed": seed,
        "train": sorted(train_ids),
        "validation": sorted(val_ids),
        "test": sorted(test_ids),
    }

    _validate_split(split, subjects_df)
    return split, cell_counts


def _validate_split(split: dict[str, object], subjects_df: pd.DataFrame) -> None:
    train_set = set(split["train"])
    val_set = set(split["validation"])
    test_set = set(split["test"])

    if (train_set & val_set) or (train_set & test_set) or (val_set & test_set):
        raise ValueError("Split sets overlap — subjects must appear in exactly one split.")

    expected_set = set(subjects_df["subject_id"].astype(str).tolist())
    union_set = train_set | val_set | test_set
    if union_set != expected_set:
        missing = sorted(expected_set - union_set)[:10]
        extra = sorted(union_set - expected_set)[:10]
        raise ValueError(f"Split IDs do not match kept subjects. Missing={missing}, Extra={extra}")

    all_sites = set(subjects_df["site"].astype(str).tolist())
    train_sites = set(
        subjects_df.loc[subjects_df["subject_id"].astype(str).isin(train_set), "site"].astype(str).tolist()
    )
    missing_sites = sorted(all_sites - train_sites)
    if missing_sites:
        raise ValueError(f"Sites missing from train split: {missing_sites}")


def load_or_create_split(
    subjects_df: pd.DataFrame,
    split_path: Path,
    seed: int = SEED,
) -> tuple[dict[str, object], list[dict[str, object]], bool]:
    """Load existing split file (never overwriting it) or create it once.

    Returns (split_dict, cell_counts, created_new).
    """
    if split_path.exists():
        with split_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        _validate_split(existing, subjects_df)
        cell_counts = _summarize_cells(existing, subjects_df)
        return existing, cell_counts, False

    split, cell_counts = make_stratified_split(subjects_df, seed=seed)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    with split_path.open("w", encoding="utf-8") as f:
        json.dump(split, f, indent=2)
    return split, cell_counts, True


def _summarize_cells(split: dict[str, object], subjects_df: pd.DataFrame) -> list[dict[str, object]]:
    assignment: dict[str, str] = {}
    for name in ("train", "validation", "test"):
        for sid in split[name]:
            assignment[str(sid)] = name

    df = subjects_df.copy()
    df["split"] = df["subject_id"].astype(str).map(assignment)
    rows: list[dict[str, object]] = []
    for (site, diagnosis), group in df.groupby(["site", "diagnosis"], sort=True):
        counts = group["split"].value_counts()
        rows.append(
            {
                "site": str(site),
                "diagnosis": str(diagnosis),
                "total": int(len(group)),
                "train": int(counts.get("train", 0)),
                "validation": int(counts.get("validation", 0)),
                "test": int(counts.get("test", 0)),
            }
        )
    return rows
