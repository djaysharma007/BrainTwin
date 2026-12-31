"""Download ABIDE I CPAC AAL ROI time series and AAL region labels."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from nilearn import datasets

DATA_DIR = Path("data/abide")
N_AAL_REGIONS = 116
ABIDE_S3_BASE = "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative"
PHENO_CSV_NAME = "Phenotypic_V1_0b_preprocessed1.csv"


def _prefetch_missing_rois(data_dir: Path, max_workers: int = 16) -> None:
    """Download missing quality-checked rois_aal .1D files concurrently into nilearn's cache dir.

    nilearn's fetch_abide_pcp downloads files sequentially; prefetching the exact same URLs
    into nilearn's cache directory lets fetch_abide_pcp load everything locally afterwards.
    """
    abide_root = data_dir / "ABIDE_pcp"
    pheno_path = abide_root / PHENO_CSV_NAME
    if not pheno_path.exists():
        abide_root.mkdir(parents=True, exist_ok=True)
        resp = requests.get(f"{ABIDE_S3_BASE}/{PHENO_CSV_NAME}", timeout=60)
        resp.raise_for_status()
        pheno_path.write_bytes(resp.content)

    pheno_df = pd.read_csv(pheno_path)
    qc_mask = (
        (pheno_df["FILE_ID"] != "no_filename")
        & (pheno_df["qc_rater_1"] == "OK")
        & (pheno_df["qc_anat_rater_2"].isin(["OK", "maybe"]))
        & (pheno_df["qc_func_rater_2"].isin(["OK", "maybe"]))
        & (pheno_df["qc_anat_rater_3"] == "OK")
        & (pheno_df["qc_func_rater_3"] == "OK")
    )
    file_ids = pheno_df.loc[qc_mask, "FILE_ID"].astype(str).tolist()

    target_dir = abide_root / "cpac" / "filt_noglobal"
    target_dir.mkdir(parents=True, exist_ok=True)

    missing = [fid for fid in file_ids if not (target_dir / f"{fid}_rois_aal.1D").exists()]
    if not missing:
        print(f"All {len(file_ids)} rois_aal .1D files already cached.")
        return

    print(f"Prefetching {len(missing)} missing rois_aal .1D files ({len(file_ids) - len(missing)} already cached)...")

    def _download_one(fid: str) -> str:
        filename = f"{fid}_rois_aal.1D"
        url = f"{ABIDE_S3_BASE}/Outputs/cpac/filt_noglobal/rois_aal/{filename}"
        dest = target_dir / filename
        tmp = target_dir / f"{filename}.tmp"
        with requests.get(url, timeout=60) as resp:
            resp.raise_for_status()
            content = resp.content
        if not content:
            raise ValueError(f"Downloaded empty file from {url}")
        tmp.write_bytes(content)
        tmp.replace(dest)
        return fid

    done = 0
    errors: list[tuple[str, Exception]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_download_one, fid): fid for fid in missing}
        for fut in as_completed(futures):
            fid = futures[fut]
            try:
                fut.result()
                done += 1
                if done % 100 == 0 or done == len(missing):
                    print(f"  Prefetched {done}/{len(missing)}")
            except Exception as exc:
                errors.append((fid, exc))

    if errors:
        sample = "; ".join(f"{fid}: {exc}" for fid, exc in errors[:5])
        raise RuntimeError(f"Failed to download {len(errors)} ABIDE files. Sample errors: {sample}")


def fetch_abide_and_atlas(data_dir: Path = DATA_DIR) -> tuple[object, list[str], list[str]]:
    """Fetch ABIDE I (CPAC, rois_aal, band-pass, no GSR, quality-checked) and AAL labels.

    Returns (abide_bunch, region_indices, region_names) where region_names are aligned
    to the exact column order of the downloaded CPAC rois_aal .1D files.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    data_dir_str = str(data_dir)

    _prefetch_missing_rois(data_dir)

    abide = datasets.fetch_abide_pcp(
        data_dir=data_dir_str,
        pipeline="cpac",
        derivatives=["rois_aal"],
        band_pass_filtering=True,
        global_signal_regression=False,
        quality_checked=True,
        verbose=0,
    )

    atlas = datasets.fetch_atlas_aal(version="SPM12", data_dir=data_dir_str)
    label_by_index = {str(idx).strip(): str(name).strip() for idx, name in zip(atlas.indices, atlas.labels)}

    # Verify exact column order against downloaded .1D header lines
    ts_dir = data_dir / "ABIDE_pcp" / "cpac" / "filt_noglobal"
    one_d_files = sorted(ts_dir.glob("*_rois_aal.1D"))
    if not one_d_files:
        raise FileNotFoundError(f"Expected *_rois_aal.1D files in {ts_dir}, found none.")

    header_indices: list[str] | None = None
    for path in one_d_files:
        with path.open("r", encoding="utf-8") as f:
            first_line = f.readline().strip()
        # CPAC .1D headers look like "#2001\t#2002\t..." or "#Mean_2001\t..."
        tokens = [tok.lstrip("#").removeprefix("Mean_").strip() for tok in first_line.split()]
        if len(tokens) != N_AAL_REGIONS:
            raise ValueError(f"Unexpected header length ({len(tokens)}) in {path}: {first_line[:120]}")
        if header_indices is None:
            header_indices = tokens
        elif tokens != header_indices:
            raise ValueError(f"Column order mismatch in {path} compared with {one_d_files[0]}")

    assert header_indices is not None
    missing_from_atlas = [idx for idx in header_indices if idx not in label_by_index]
    if missing_from_atlas:
        raise KeyError(f"AAL indices in .1D header missing from fetch_atlas_aal: {missing_from_atlas}")

    region_names = [label_by_index[idx] for idx in header_indices]
    if len(set(region_names)) != N_AAL_REGIONS:
        raise ValueError(f"Expected {N_AAL_REGIONS} unique AAL region names, got {len(set(region_names))}.")

    return abide, header_indices, region_names


def get_phenotypic_dataframe(abide: object) -> pd.DataFrame:
    """Convert nilearn's structured phenotypic record array to a pandas DataFrame."""
    df = pd.DataFrame(abide.phenotypic)
    # Decode byte strings if any
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].apply(
                lambda v: v.decode("utf-8", errors="strict").strip() if isinstance(v, (bytes, np.bytes_)) else v
            )
    return df


if __name__ == "__main__":
    abide, indices, names = fetch_abide_and_atlas()
    pheno = get_phenotypic_dataframe(abide)
    print(f"Fetched {len(pheno)} subjects, {len(abide.rois_aal)} ROI arrays, {len(names)} AAL regions.")
    print(f"First 5 regions: {list(zip(indices[:5], names[:5]))}")
