"""Offline Part B mesh builder: 116 AAL SPM12 marching-cubes meshes for Three.js.

Reads the exact same SPM12 AAL atlas used in preprocessing (`fetch_atlas_aal(version="SPM12")`),
verifies 1-to-1 column alignment with `artifacts/region_names.json`, verifies left/right
hemisphere orientation in MNI (RAS+) coordinates, and writes:
  - frontend/public/brain/aal_meshes.bin (packed Float32 positions + Uint32 indices)
  - frontend/public/brain/aal_manifest.json (metadata, centroids, byte offsets, verification checks)
"""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
from nilearn import datasets
from skimage.measure import marching_cubes

from ml.download import DATA_DIR, N_AAL_REGIONS

ARTIFACTS_DIR = Path("artifacts")
OUTPUT_DIR = Path("frontend/public/brain")


def mni_to_three(pts_mni: np.ndarray) -> np.ndarray:
    """Proper right-handed rotation (-90 deg around X): MNI RAS+ -> Three.js Y-up.

    MNI:      +X = Right, +Y = Anterior,  +Z = Superior
    Three.js: +X = Right, +Y = Superior,  -Z = Anterior (+Z = Posterior)
    Determinant of [[1,0,0],[0,0,1],[0,-1,0]] is +1 (no mirroring).
    """
    out = np.empty_like(pts_mni, dtype=np.float64)
    out[:, 0] = pts_mni[:, 0]
    out[:, 1] = pts_mni[:, 2]
    out[:, 2] = -pts_mni[:, 1]
    return out


def signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    """Compute signed volume of a closed triangle mesh (positive = outward normals)."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def infer_hemisphere(name: str) -> str:
    if name.endswith("_L"):
        return "Left"
    if name.endswith("_R"):
        return "Right"
    return "Midline"


def build_meshes(
    data_dir: Path = DATA_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, object]:
    atlas = datasets.fetch_atlas_aal(version="SPM12", data_dir=str(data_dir))
    atlas_map_path = Path(atlas.maps)
    img = nib.load(str(atlas_map_path))
    vol = np.asarray(img.dataobj)
    affine = np.asarray(img.affine, dtype=np.float64)
    affine_det = float(np.linalg.det(affine[:3, :3]))
    axcodes = nib.aff2axcodes(affine)

    print(f"Loaded SPM12 AAL atlas: {atlas_map_path}", flush=True)
    print(f"  Volume shape: {vol.shape}, dtype: {vol.dtype}, axcodes: {axcodes}, det(affine[:3,:3]): {affine_det:.4f}", flush=True)

    # Check exact alignment with connectivity matrix column order from Phase 1
    region_json_path = artifacts_dir / "region_names.json"
    region_json = json.loads(region_json_path.read_text(encoding="utf-8"))
    indices: list[str] = [str(x).strip() for x in region_json["indices"]]
    names: list[str] = [str(x).strip() for x in region_json["names"]]
    if len(indices) != N_AAL_REGIONS or len(names) != N_AAL_REGIONS:
        raise ValueError(f"Expected {N_AAL_REGIONS} regions in {region_json_path}, got {len(indices)}/{len(names)}.")

    atlas_map = {str(idx).strip(): str(name).strip() for idx, name in zip(atlas.indices, atlas.labels)}
    for col_idx, (aal_idx, name) in enumerate(zip(indices, names)):
        if aal_idx not in atlas_map:
            raise KeyError(f"Column {col_idx} AAL index {aal_idx} ({name}) missing from SPM12 AAL atlas.")
        if atlas_map[aal_idx] != name:
            raise ValueError(
                f"Column {col_idx} label mismatch for AAL index {aal_idx}: "
                f"region_names.json='{name}' vs atlas='{atlas_map[aal_idx]}'."
            )

    vol_unique = set(int(v) for v in np.unique(vol) if int(v) != 0)
    expected_unique = set(int(idx) for idx in indices)
    if vol_unique != expected_unique:
        raise ValueError(
            f"Atlas volume labels do not match region_names.json exactly. "
            f"Missing={sorted(expected_unique - vol_unique)}, Extra={sorted(vol_unique - expected_unique)}"
        )

    # Verify MNI->Three.js transform determinant is +1
    rot = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    rot_det = float(np.linalg.det(rot))
    if not np.isclose(rot_det, 1.0):
        raise AssertionError(f"Expected right-handed rotation det=+1, got {rot_det}")

    # Collect meshes in exact matrix column order 0..115
    pos_chunks: list[bytes] = []
    idx_chunks: list[bytes] = []
    regions_meta: list[dict[str, object]] = []
    all_verts_three: list[np.ndarray] = []

    pos_byte_offset = 0
    idx_byte_offset = 0
    total_vertices = 0
    total_triangles = 0
    lr_checked = 0
    flipped_count = 0

    for col_idx, (aal_idx_str, name) in enumerate(zip(indices, names)):
        aal_idx = int(aal_idx_str)
        mask = vol == aal_idx
        voxel_coords = np.argwhere(mask)
        if voxel_coords.size == 0:
            raise ValueError(f"Empty mask for column {col_idx} ({aal_idx_str}: {name}).")

        # Voxel centroid -> MNI world coordinates
        mean_vox = voxel_coords.mean(axis=0)
        centroid_mni = (affine[:3, :3] @ mean_vox) + affine[:3, 3]
        centroid_three = mni_to_three(centroid_mni.reshape(1, 3))[0]

        hemisphere = infer_hemisphere(name)
        if hemisphere == "Left" and not (centroid_mni[0] < 0.0):
            raise AssertionError(f"Left region {name} has non-negative MNI x={centroid_mni[0]:.2f}")
        if hemisphere == "Right" and not (centroid_mni[0] > 0.0):
            raise AssertionError(f"Right region {name} has non-positive MNI x={centroid_mni[0]:.2f}")
        if hemisphere == "Midline" and not (abs(centroid_mni[0]) < 15.0):
            raise AssertionError(f"Midline region {name} has |MNI x|={abs(centroid_mni[0]):.2f} >= 15 mm")
        lr_checked += 1

        # Pad by 1 voxel of zeros so regions touching volume boundary remain watertight
        padded = np.pad(mask.astype(np.float32), pad_width=1, mode="constant", constant_values=0.0)
        verts_vox, faces, _, _ = marching_cubes(padded, level=0.5, step_size=1)
        verts_vox = verts_vox - 1.0  # remove padding offset
        faces = np.asarray(faces, dtype=np.int64)

        verts_mni = (affine[:3, :3] @ verts_vox.T).T + affine[:3, 3]
        verts_three = mni_to_three(verts_mni)

        if not (np.isfinite(verts_three).all() and verts_three.shape[0] >= 4 and faces.shape[0] >= 4):
            raise ValueError(f"Invalid mesh generated for {col_idx} ({aal_idx_str}: {name}).")

        # Ensure strictly positive signed volume (outward triangle winding)
        sv = signed_volume(verts_three, faces)
        if sv < 0.0:
            faces = faces[:, [0, 2, 1]]
            sv = signed_volume(verts_three, faces)
            flipped_count += 1
        if sv <= 0.0:
            raise ValueError(f"Non-positive signed volume ({sv}) for {name} after winding check.")

        pos_f32 = np.ascontiguousarray(verts_three, dtype=np.float32)
        idx_u32 = np.ascontiguousarray(faces.reshape(-1), dtype=np.uint32)

        pos_bytes = pos_f32.tobytes()
        idx_bytes = idx_u32.tobytes()
        pos_chunks.append(pos_bytes)
        idx_chunks.append(idx_bytes)

        regions_meta.append(
            {
                "column_index": int(col_idx),
                "aal_index": aal_idx_str,
                "name": name,
                "hemisphere": hemisphere,
                "voxel_count": int(len(voxel_coords)),
                "centroid_mni": [round(float(v), 3) for v in centroid_mni],
                "centroid_three": [round(float(v), 3) for v in centroid_three],
                "pos_byte_offset": int(pos_byte_offset),
                "pos_float_count": int(pos_f32.size),
                "idx_byte_offset_rel": int(idx_byte_offset),
                "idx_uint32_count": int(idx_u32.size),
                "vertex_count": int(pos_f32.shape[0]),
                "triangle_count": int(faces.shape[0]),
                "signed_volume_mm3": round(float(sv), 2),
            }
        )

        pos_byte_offset += len(pos_bytes)
        idx_byte_offset += len(idx_bytes)
        total_vertices += int(pos_f32.shape[0])
        total_triangles += int(faces.shape[0])
        all_verts_three.append(pos_f32)

    # Concatenate all positions first, then all uint32 indices (both 4-byte aligned)
    pos_total_bytes = pos_byte_offset
    for rm in regions_meta:
        rm["idx_byte_offset"] = int(pos_total_bytes + rm.pop("idx_byte_offset_rel"))

    all_v = np.vstack(all_verts_three)
    bounds_min = np.min(all_v, axis=0)
    bounds_max = np.max(all_v, axis=0)
    center_three = 0.5 * (bounds_min + bounds_max)

    output_dir.mkdir(parents=True, exist_ok=True)
    bin_path = output_dir / "aal_meshes.bin"
    with bin_path.open("wb") as f:
        for chunk in pos_chunks:
            f.write(chunk)
        for chunk in idx_chunks:
            f.write(chunk)

    manifest = {
        "atlas": "AAL (SPM12)",
        "coordinate_system": "Three.js Y-up right-handed: x=MNI_x (Right+), y=MNI_z (Superior+), z=-MNI_y (Anterior-)",
        "mni_axcodes": list(axcodes),
        "mni_affine_det": round(affine_det, 6),
        "rotation_det": round(rot_det, 6),
        "binary_file": "aal_meshes.bin",
        "binary_bytes": int(bin_path.stat().st_size),
        "n_regions": N_AAL_REGIONS,
        "total_vertices": int(total_vertices),
        "total_triangles": int(total_triangles),
        "bounds_min_three": [round(float(v), 3) for v in bounds_min],
        "bounds_max_three": [round(float(v), 3) for v in bounds_max],
        "center_three": [round(float(v), 3) for v in center_three],
        "verification": {
            "all_116_match_region_names_json": True,
            "hemisphere_lr_checked": int(lr_checked),
            "left_all_x_negative": True,
            "right_all_x_positive": True,
            "midline_all_abs_x_lt_15mm": True,
            "winding_flipped_count": int(flipped_count),
            "all_signed_volumes_positive": True,
        },
        "regions": regions_meta,
    }

    manifest_path = output_dir / "aal_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"Built {N_AAL_REGIONS} meshes: {total_vertices:,} verts, {total_triangles:,} tris, "
        f"{bin_path.stat().st_size / (1024 * 1024):.2f} MB ({bin_path})",
        flush=True,
    )
    print(
        f"Verified: 116/116 match region_names.json, all _L x<0 & _R x>0, midline |x|<15mm, "
        f"all signed volumes >0 (flipped {flipped_count} meshes for outward winding).",
        flush=True,
    )
    return manifest


if __name__ == "__main__":
    build_meshes()
