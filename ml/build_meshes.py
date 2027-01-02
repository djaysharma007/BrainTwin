"""Offline anatomical 3D brain builder for BrainTwin-ASD.

Builds:
  - Cortex: nilearn fsaverage6 pial left/right surfaces (MNI305 -> MNI152 transform),
    each vertex painted with its SPM12 AAL cortical region (or -1 for medial wall /
    no data), paired with normalized sulcal depth for fold shading.
  - Deep subcortical regions (12), cerebellum (18) and vermis (8): marching cubes on
    the SPM12 AAL volume followed by Taubin smoothing (no voxel steps, minimal shrinkage).
  - Brainstem: Harvard-Oxford subcortical atlas (label 8, Brain-Stem) with marching
    cubes and Taubin smoothing, flagged has_data=False (flat grey, non-clickable).

Writes:
  - frontend/public/brain/brain_assets.bin (4-byte aligned binary buffers)
  - frontend/public/brain/brain_manifest.json (metadata, alignment stats, offsets)
"""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import nibabel as nib
import numpy as np
import requests
from nilearn import datasets, surface
from scipy import sparse
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from ml.download import DATA_DIR, N_AAL_REGIONS
from ml.plain_names import to_plain_name

ARTIFACTS_DIR = Path("artifacts")
OUTPUT_DIR = Path("frontend/public/brain")

# Standard FreeSurfer mni152.register.dat affine: MNI305 (fsaverage) -> MNI152 (SPM/FSL).
MNI305_TO_MNI152 = np.array(
    [
        [0.9975, -0.0073, 0.0176, -0.0429],
        [0.0146, 1.0009, -0.0024, 1.5496],
        [-0.0130, -0.0093, 0.9971, 1.1840],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# Official Oxford FMRIB FSL data_atlases repository (NITRC mirror returns HTML login page).
HO_URLS = {
    "HarvardOxford-Subcortical.xml": (
        "https://git.fmrib.ox.ac.uk/fsl/data_atlases/-/raw/master/HarvardOxford-Subcortical.xml"
    ),
    "HarvardOxford-sub-maxprob-thr25-2mm.nii.gz": (
        "https://git.fmrib.ox.ac.uk/fsl/data_atlases/-/raw/master/HarvardOxford/"
        "HarvardOxford-sub-maxprob-thr25-2mm.nii.gz"
    ),
}

DEEP_SUBCORTICAL_NAMES = {
    "Hippocampus_L",
    "Hippocampus_R",
    "Amygdala_L",
    "Amygdala_R",
    "Caudate_L",
    "Caudate_R",
    "Putamen_L",
    "Putamen_R",
    "Pallidum_L",
    "Pallidum_R",
    "Thalamus_L",
    "Thalamus_R",
}

MAX_CORTICAL_ASSIGN_DIST_MM = 5.5
LABEL_SMOOTH_ITERS = 3
TAUBIN_ITERS = 20
TAUBIN_LAMBDA = 0.5
TAUBIN_MU = -0.53


def smooth_surface_labels(
    labels: np.ndarray,
    faces: np.ndarray,
    iterations: int = LABEL_SMOOTH_ITERS,
) -> np.ndarray:
    """Apply topological majority-vote smoothing over painted cortical vertices only.

    Leaves medial-wall (-1) vertices untouched and never removes an existing region.
    """
    n = len(labels)
    neighbors: list[set[int]] = [set() for _ in range(n)]
    for a, b, c in faces:
        ia, ib, ic = int(a), int(b), int(c)
        neighbors[ia].add(ib); neighbors[ia].add(ic)
        neighbors[ib].add(ia); neighbors[ib].add(ic)
        neighbors[ic].add(ia); neighbors[ic].add(ib)

    curr = labels.copy()
    original_regions = set(int(x) for x in np.unique(curr) if x >= 0)
    for _ in range(iterations):
        nxt = curr.copy()
        for v_i in range(n):
            if curr[v_i] < 0:
                continue
            counts: dict[int, int] = {int(curr[v_i]): 1}
            for nb in neighbors[v_i]:
                lbl = int(curr[nb])
                if lbl >= 0:
                    counts[lbl] = counts.get(lbl, 0) + 1
            best_lbl = max(counts.items(), key=lambda kv: (kv[1], kv[0] == int(curr[v_i])))[0]
            nxt[v_i] = best_lbl
        # Keep any region that would vanish
        remaining = set(int(x) for x in np.unique(nxt) if x >= 0)
        if not original_regions.issubset(remaining):
            missing = original_regions - remaining
            for m in missing:
                restore_mask = curr == m
                nxt[restore_mask] = m
        curr = nxt
    return curr


def mni_to_three(pts_mni: np.ndarray) -> np.ndarray:
    """Proper right-handed rotation (-90 deg around X): MNI RAS+ -> Three.js Y-up (det=+1)."""
    out = np.empty_like(pts_mni, dtype=np.float64)
    out[:, 0] = pts_mni[:, 0]
    out[:, 1] = pts_mni[:, 2]
    out[:, 2] = -pts_mni[:, 1]
    return out


def signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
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


def taubin_smooth(
    verts: np.ndarray,
    faces: np.ndarray,
    iterations: int = TAUBIN_ITERS,
    lam: float = TAUBIN_LAMBDA,
    mu: float = TAUBIN_MU,
) -> np.ndarray:
    """Shrinkage-free Taubin mesh smoothing using uniform umbrella Laplacian."""
    n = verts.shape[0]
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    data = np.ones(len(rows), dtype=np.float64)
    adj = sparse.coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
    adj.data[:] = 1.0  # deduplicate shared edges
    deg = np.asarray(adj.sum(axis=1)).ravel()
    deg_safe = np.where(deg > 0, deg, 1.0)
    inv_deg = sparse.diags(1.0 / deg_safe)
    avg_op = inv_deg @ adj

    v = verts.astype(np.float64, copy=True)
    for _ in range(iterations):
        v = v + lam * (avg_op @ v - v)
        v = v + mu * (avg_op @ v - v)
    return v


def normalize_sulc(sulc: np.ndarray) -> np.ndarray:
    """Map FreeSurfer sulcal depth (positive=sulcus, negative=gyrus) to [0, 1] (0=sulcus, 1=gyrus)."""
    p2, p98 = np.percentile(sulc, [2.0, 98.0])
    if p98 <= p2:
        raise ValueError("Degenerate sulcal depth array.")
    clipped = np.clip(sulc, p2, p98)
    # FreeSurfer convention: negative sulc = outward gyrus crown, positive sulc = inward sulcus depth.
    return ((p98 - clipped) / (p98 - p2)).astype(np.float32)


def ensure_harvard_oxford(data_dir: Path) -> tuple[Path, int]:
    """Download official FSL Harvard-Oxford subcortical atlas if not cached, and return Brain-Stem label."""
    ho_dir = data_dir / "harvard_oxford"
    ho_dir.mkdir(parents=True, exist_ok=True)
    for filename, url in HO_URLS.items():
        dest = ho_dir / filename
        if not dest.exists():
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            if not resp.content:
                raise ValueError(f"Empty download from {url}")
            tmp = ho_dir / f"{filename}.tmp"
            tmp.write_bytes(resp.content)
            tmp.replace(dest)

    xml_root = ET.parse(ho_dir / "HarvardOxford-Subcortical.xml").getroot()
    xml_idx: int | None = None
    for el in xml_root.findall(".//label"):
        if (el.text or "").strip() == "Brain-Stem":
            xml_idx = int(el.attrib["index"])
            break
    if xml_idx is None:
        raise KeyError("Could not find 'Brain-Stem' label in HarvardOxford-Subcortical.xml.")

    # FSL maxprob maps are 1-indexed relative to the XML 0-based index; verify anatomically.
    nii_path = ho_dir / "HarvardOxford-sub-maxprob-thr25-2mm.nii.gz"
    img = nib.load(str(nii_path))
    vol = np.asarray(img.dataobj)
    aff = np.asarray(img.affine, dtype=np.float64)
    cand_val = xml_idx + 1
    pts = np.argwhere(vol == cand_val)
    if pts.size == 0:
        raise ValueError(f"No voxels found for Harvard-Oxford Brain-Stem value {cand_val}.")
    centroid_mni = (aff[:3, :3] @ pts.mean(axis=0)) + aff[:3, 3]
    if not (abs(centroid_mni[0]) < 5.0 and -45.0 < centroid_mni[1] < -15.0 and -55.0 < centroid_mni[2] < -15.0):
        raise AssertionError(
            f"Unexpected Harvard-Oxford Brain-Stem centroid MNI={centroid_mni.round(2)} for value {cand_val}."
        )
    return nii_path, cand_val


def _extract_smoothed_mesh(
    vol: np.ndarray,
    affine: np.ndarray,
    label_value: int,
    expected_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Extract, Taubin-smooth, orient, and validate a single volume ROI mesh."""
    mask = vol == label_value
    vox_coords = np.argwhere(mask)
    if vox_coords.size == 0:
        raise ValueError(f"No voxels found for {expected_name} (label={label_value}).")

    centroid_mni = (affine[:3, :3] @ vox_coords.mean(axis=0)) + affine[:3, 3]
    padded = np.pad(mask.astype(np.float32), pad_width=1, mode="constant", constant_values=0.0)
    verts_vox, faces, _, _ = marching_cubes(padded, level=0.5, step_size=1)
    verts_vox = verts_vox - 1.0
    faces = np.asarray(faces, dtype=np.int64)

    verts_mni = (affine[:3, :3] @ verts_vox.T).T + affine[:3, 3]
    verts_raw_three = mni_to_three(verts_mni)
    vol_before = signed_volume(verts_raw_three, faces)
    if vol_before < 0.0:
        faces = faces[:, [0, 2, 1]]
        vol_before = signed_volume(verts_raw_three, faces)

    verts_smooth_three = taubin_smooth(verts_raw_three, faces)
    vol_after = signed_volume(verts_smooth_three, faces)
    if vol_after <= 0.0:
        raise ValueError(f"Non-positive smoothed signed volume ({vol_after:.2f}) for {expected_name}.")
    if not np.isfinite(verts_smooth_three).all():
        raise ValueError(f"Non-finite vertices after smoothing {expected_name}.")

    return verts_smooth_three, faces, centroid_mni, vol_before, vol_after


class BinaryPacker:
    """Packs 4-byte-aligned typed arrays into a single binary blob."""

    def __init__(self) -> None:
        self._chunks: list[bytes] = []
        self._offset = 0

    def add(self, arr: np.ndarray) -> tuple[int, int]:
        raw = np.ascontiguousarray(arr).tobytes()
        pad = (-self._offset) % 4
        if pad:
            self._chunks.append(b"\x00" * pad)
            self._offset += pad
        start = self._offset
        self._chunks.append(raw)
        self._offset += len(raw)
        return start, int(arr.size)

    def write(self, path: Path) -> int:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            for c in self._chunks:
                f.write(c)
        return int(path.stat().st_size)


def build_meshes(
    data_dir: Path = DATA_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, object]:
    # 1. Load SPM12 AAL volume (same atlas used in preprocessing)
    aal_atlas = datasets.fetch_atlas_aal(version="SPM12", data_dir=str(data_dir))
    aal_img = nib.load(str(aal_atlas.maps))
    aal_vol = np.asarray(aal_img.dataobj)
    aal_aff = np.asarray(aal_img.affine, dtype=np.float64)

    region_json = json.loads((artifacts_dir / "region_names.json").read_text(encoding="utf-8"))
    indices_str: list[str] = [str(x).strip() for x in region_json["indices"]]
    names: list[str] = [str(x).strip() for x in region_json["names"]]
    if len(indices_str) != N_AAL_REGIONS or len(names) != N_AAL_REGIONS:
        raise ValueError(f"Expected {N_AAL_REGIONS} AAL regions in region_names.json.")

    indices = [int(x) for x in indices_str]
    atlas_label_map = {int(i): str(n).strip() for i, n in zip(aal_atlas.indices, aal_atlas.labels)}
    for col_idx, (idx, name) in enumerate(zip(indices, names)):
        if atlas_label_map.get(idx) != name:
            raise ValueError(f"Column {col_idx} mismatch: {idx} '{name}' vs atlas '{atlas_label_map.get(idx)}'.")

    col_by_aal = {idx: col for col, idx in enumerate(indices)}
    cereb_ids = {i for i in indices if i >= 9000}
    deep_ids = {i for i, n in zip(indices, names) if n in DEEP_SUBCORTICAL_NAMES}
    cort_ids = {i for i in indices if i not in cereb_ids and i not in deep_ids}
    assert len(cort_ids) == 78 and len(deep_ids) == 12 and len(cereb_ids) == 26

    # 2. Load fsaverage6 pial surfaces & sulcal depth
    fs = datasets.fetch_surf_fsaverage(mesh="fsaverage6", data_dir=str(data_dir))
    packer = BinaryPacker()
    cortex_meta: dict[str, dict[str, object]] = {}
    alignment_stats: dict[str, dict[str, object]] = {}
    all_points: list[np.ndarray] = []

    cortical_centroids_mni: dict[int, np.ndarray] = {}
    cortical_centroids_three: dict[int, np.ndarray] = {}
    cortical_vertex_counts: dict[int, int] = {}

    for hemi_key, pial_path, sulc_path, suffix, expected_sign in (
        ("left", fs.pial_left, fs.sulc_left, "_L", -1.0),
        ("right", fs.pial_right, fs.sulc_right, "_R", 1.0),
    ):
        v305, faces = surface.load_surf_mesh(pial_path)
        faces = np.asarray(faces, dtype=np.int64)
        sulc_raw = np.asarray(surface.load_surf_data(sulc_path), dtype=np.float64)
        if sulc_raw.shape[0] != v305.shape[0]:
            raise ValueError(f"Sulcal depth length mismatch for {hemi_key} hemisphere.")

        # Transform MNI305 -> MNI152 -> Three.js Y-up
        vh = np.hstack([v305.astype(np.float64), np.ones((len(v305), 1), dtype=np.float64)])
        v152 = (MNI305_TO_MNI152 @ vh.T).T[:, :3]
        v_three = mni_to_three(v152)

        sv = signed_volume(v_three, faces)
        if sv < 0.0:
            faces = faces[:, [0, 2, 1]]
            sv = signed_volume(v_three, faces)
        if sv <= 0.0:
            raise ValueError(f"Non-positive signed volume for fsaverage6 {hemi_key} pial surface.")

        # Measure cross-hemisphere alignment first (unrestricted cortical tree)
        all_cort_mask = np.isin(aal_vol, list(cort_ids))
        all_cort_ijk = np.argwhere(all_cort_mask)
        all_cort_mni = (aal_aff[:3, :3] @ all_cort_ijk.T).T + aal_aff[:3, 3]
        all_cort_labels = aal_vol[all_cort_mask]
        tree_all = cKDTree(all_cort_mni)
        d_all, nn_all = tree_all.query(v152, k=1)
        within_all = d_all <= MAX_CORTICAL_ASSIGN_DIST_MM
        same_hemi_hits = sum(
            1 for lbl in all_cort_labels[nn_all[within_all]] if names[col_by_aal[int(lbl)]].endswith(suffix)
        )
        cross_hemi_agreement = float(same_hemi_hits / max(int(np.sum(within_all)), 1))

        # Assign each vertex using ONLY this hemisphere's 39 cortical AAL labels;
        # vertices > MAX_CORTICAL_ASSIGN_DIST_MM stay -1 (medial wall, no data).
        hemi_cort_ids = [i for i, n in zip(indices, names) if i in cort_ids and n.endswith(suffix)]
        h_mask = np.isin(aal_vol, hemi_cort_ids)
        h_ijk = np.argwhere(h_mask)
        h_mni = (aal_aff[:3, :3] @ h_ijk.T).T + aal_aff[:3, 3]
        h_aal_labels = aal_vol[h_mask]
        tree_h = cKDTree(h_mni)
        dists, nn_idx = tree_h.query(v152, k=1)

        labels_col = np.full(len(v152), -1, dtype=np.int16)
        valid_mask = dists <= MAX_CORTICAL_ASSIGN_DIST_MM
        for v_i in np.where(valid_mask)[0]:
            aal_id = int(h_aal_labels[nn_idx[v_i]])
            labels_col[v_i] = col_by_aal[aal_id]

        # Smooth jagged 2mm voxel edges across cortical folds without touching medial wall (-1)
        labels_col = smooth_surface_labels(labels_col, faces, iterations=LABEL_SMOOTH_ITERS)

        # Verify every cortical region on this hemisphere has painted vertices & right side
        for aal_id in hemi_cort_ids:
            col = col_by_aal[aal_id]
            vmask = labels_col == col
            count = int(np.sum(vmask))
            if count == 0:
                raise ValueError(f"Cortical region {names[col]} (AAL {aal_id}) received 0 fsaverage6 vertices!")
            c_mni = v152[vmask].mean(axis=0)
            c_three = v_three[vmask].mean(axis=0)
            if c_mni[0] * expected_sign <= 0.0:
                raise AssertionError(f"Cortical region {names[col]} centroid has wrong sign MNI x={c_mni[0]:.2f}.")
            cortical_centroids_mni[col] = c_mni
            cortical_centroids_three[col] = c_three
            cortical_vertex_counts[col] = count

        sulc_norm = normalize_sulc(sulc_raw)

        pos_off, pos_cnt = packer.add(v_three.astype(np.float32))
        idx_off, idx_cnt = packer.add(faces.reshape(-1).astype(np.uint32))
        sulc_off, sulc_cnt = packer.add(sulc_norm.astype(np.float32))
        lbl_off, lbl_cnt = packer.add(labels_col.astype(np.int16))

        cortex_meta[hemi_key] = {
            "hemisphere": "Left" if hemi_key == "left" else "Right",
            "vertex_count": int(len(v_three)),
            "triangle_count": int(len(faces)),
            "signed_volume_mm3": round(float(sv), 1),
            "painted_vertices": int(np.sum(labels_col >= 0)),
            "no_data_vertices": int(np.sum(labels_col < 0)),
            "pos_byte_offset": pos_off,
            "pos_float_count": pos_cnt,
            "idx_byte_offset": idx_off,
            "idx_uint32_count": idx_cnt,
            "sulc_byte_offset": sulc_off,
            "sulc_float_count": sulc_cnt,
            "label_byte_offset": lbl_off,
            "label_int16_count": lbl_cnt,
        }
        alignment_stats[hemi_key] = {
            "median_distance_mm": round(float(np.median(d_all)), 3),
            "p90_distance_mm": round(float(np.percentile(d_all, 90)), 3),
            "within_max_dist_pct": round(float(np.mean(within_all) * 100.0), 2),
            "unrestricted_same_hemi_agreement_pct": round(cross_hemi_agreement * 100.0, 2),
        }
        all_points.append(v_three)
        print(
            f"Cortex {hemi_key}: {len(v_three):,} verts, {int(np.sum(labels_col >= 0)):,} painted, "
            f"{int(np.sum(labels_col < 0)):,} no-data medial wall; "
            f"median_d={np.median(d_all):.2f}mm, same_hemi={cross_hemi_agreement*100:.2f}%",
            flush=True,
        )

    # 3. Extract Taubin-smoothed deep (12) + cerebellum/vermis (26) meshes from AAL.nii
    volume_meshes: list[dict[str, object]] = []
    volume_meta_by_col: dict[int, dict[str, object]] = {}
    max_vol_drift_pct = 0.0

    for col, (aal_id, aal_idx_str, name) in enumerate(zip(indices, indices_str, names)):
        if aal_id in cort_ids:
            continue
        group = "deep" if aal_id in deep_ids else "cerebellum"
        hemi = infer_hemisphere(name)
        verts_s, faces_s, c_mni, v_before, v_after = _extract_smoothed_mesh(aal_vol, aal_aff, aal_id, name)
        drift_pct = abs(v_after - v_before) / v_before * 100.0
        if drift_pct > max_vol_drift_pct:
            max_vol_drift_pct = drift_pct

        if hemi == "Left" and not (c_mni[0] < 0.0):
            raise AssertionError(f"Left region {name} has non-negative MNI x={c_mni[0]:.2f}.")
        if hemi == "Right" and not (c_mni[0] > 0.0):
            raise AssertionError(f"Right region {name} has non-positive MNI x={c_mni[0]:.2f}.")
        if hemi == "Midline" and not (abs(c_mni[0]) < 15.0):
            raise AssertionError(f"Midline region {name} has |MNI x|={abs(c_mni[0]):.2f} >= 15 mm.")

        pos_off, pos_cnt = packer.add(verts_s.astype(np.float32))
        idx_off, idx_cnt = packer.add(faces_s.reshape(-1).astype(np.uint32))
        c_three = mni_to_three(c_mni.reshape(1, 3))[0]

        mesh_entry = {
            "key": f"aal_{aal_idx_str}",
            "has_data": True,
            "column_index": int(col),
            "aal_index": aal_idx_str,
            "name": name,
            "plain_name": to_plain_name(name),
            "hemisphere": hemi,
            "group": group,
            "vertex_count": int(len(verts_s)),
            "triangle_count": int(len(faces_s)),
            "centroid_mni": [round(float(x), 3) for x in c_mni],
            "centroid_three": [round(float(x), 3) for x in c_three],
            "volume_before_mm3": round(float(v_before), 1),
            "volume_after_mm3": round(float(v_after), 1),
            "pos_byte_offset": pos_off,
            "pos_float_count": pos_cnt,
            "idx_byte_offset": idx_off,
            "idx_uint32_count": idx_cnt,
        }
        volume_meshes.append(mesh_entry)
        volume_meta_by_col[col] = mesh_entry
        all_points.append(verts_s)

    print(
        f"Smoothed {len(volume_meshes)} AAL subcortical/cerebellar meshes "
        f"(Taubin {TAUBIN_ITERS} iters, max volume drift {max_vol_drift_pct:.2f}%).",
        flush=True,
    )

    # 4. Extract Harvard-Oxford Brainstem (flat grey, has_data=False)
    ho_nii_path, ho_bs_val = ensure_harvard_oxford(data_dir)
    ho_img = nib.load(str(ho_nii_path))
    ho_vol = np.asarray(ho_img.dataobj)
    ho_aff = np.asarray(ho_img.affine, dtype=np.float64)
    bs_verts, bs_faces, bs_c_mni, bs_v_before, bs_v_after = _extract_smoothed_mesh(
        ho_vol, ho_aff, ho_bs_val, "Brain-Stem"
    )
    bs_c_three = mni_to_three(bs_c_mni.reshape(1, 3))[0]
    bs_pos_off, bs_pos_cnt = packer.add(bs_verts.astype(np.float32))
    bs_idx_off, bs_idx_cnt = packer.add(bs_faces.reshape(-1).astype(np.uint32))
    brainstem_meta = {
        "key": "harvard_oxford_brainstem",
        "has_data": False,
        "column_index": None,
        "aal_index": None,
        "name": "Brain-Stem",
        "plain_name": "Brainstem",
        "hemisphere": "Midline",
        "group": "brainstem",
        "harvard_oxford_value": int(ho_bs_val),
        "vertex_count": int(len(bs_verts)),
        "triangle_count": int(len(bs_faces)),
        "centroid_mni": [round(float(x), 3) for x in bs_c_mni],
        "centroid_three": [round(float(x), 3) for x in bs_c_three],
        "volume_before_mm3": round(float(bs_v_before), 1),
        "volume_after_mm3": round(float(bs_v_after), 1),
        "pos_byte_offset": bs_pos_off,
        "pos_float_count": bs_pos_cnt,
        "idx_byte_offset": bs_idx_off,
        "idx_uint32_count": bs_idx_cnt,
    }
    all_points.append(bs_verts)
    print(
        f"Brainstem (Harvard-Oxford value={ho_bs_val}): {len(bs_verts):,} verts, {len(bs_faces):,} tris, "
        f"MNI centroid={np.round(bs_c_mni, 2).tolist()}.",
        flush=True,
    )

    # 5. Build complete 116-region metadata table in exact matrix column order
    regions_meta: list[dict[str, object]] = []
    for col, (aal_id, aal_idx_str, name) in enumerate(zip(indices, indices_str, names)):
        hemi = infer_hemisphere(name)
        if aal_id in cort_ids:
            kind = "cortex_left" if hemi == "Left" else "cortex_right"
            c_mni = cortical_centroids_mni[col]
            c_three = cortical_centroids_three[col]
            vcount = cortical_vertex_counts[col]
            visible_in = ["surface", "split"]
        elif aal_id in deep_ids:
            vm = volume_meta_by_col[col]
            kind = "deep"
            c_mni = np.array(vm["centroid_mni"], dtype=np.float64)
            c_three = np.array(vm["centroid_three"], dtype=np.float64)
            vcount = int(vm["vertex_count"])
            visible_in = ["deep", "split"]
        else:
            vm = volume_meta_by_col[col]
            kind = "cerebellum"
            c_mni = np.array(vm["centroid_mni"], dtype=np.float64)
            c_three = np.array(vm["centroid_three"], dtype=np.float64)
            vcount = int(vm["vertex_count"])
            visible_in = ["surface", "deep", "split"]

        regions_meta.append(
            {
                "column_index": int(col),
                "aal_index": aal_idx_str,
                "name": name,
                "plain_name": to_plain_name(name),
                "hemisphere": hemi,
                "surface_kind": kind,
                "visible_in": visible_in,
                "vertex_count": int(vcount),
                "centroid_mni": [round(float(x), 3) for x in c_mni],
                "centroid_three": [round(float(x), 3) for x in c_three],
            }
        )

    assert len(regions_meta) == N_AAL_REGIONS
    all_v = np.vstack(all_points)
    bounds_min = np.min(all_v, axis=0)
    bounds_max = np.max(all_v, axis=0)
    center_three = 0.5 * (bounds_min + bounds_max)

    bin_path = output_dir / "brain_assets.bin"
    bin_bytes = packer.write(bin_path)

    manifest = {
        "sources": {
            "cortex": "nilearn fetch_surf_fsaverage(mesh='fsaverage6') pial + sulc (FreeSurfer)",
            "aal_volume": "nilearn fetch_atlas_aal(version='SPM12') AAL.nii",
            "brainstem": "FSL Harvard-Oxford subcortical maxprob-thr25-2mm (git.fmrib.ox.ac.uk/fsl/data_atlases)",
        },
        "coordinate_system": "Three.js Y-up right-handed: x=MNI152_x (Right+), y=MNI152_z (Superior+), z=-MNI152_y (Anterior-)",
        "mni305_to_mni152_affine": MNI305_TO_MNI152.tolist(),
        "max_cortical_assign_dist_mm": MAX_CORTICAL_ASSIGN_DIST_MM,
        "taubin_smoothing": {"iterations": TAUBIN_ITERS, "lambda": TAUBIN_LAMBDA, "mu": TAUBIN_MU},
        "binary_file": "brain_assets.bin",
        "binary_bytes": int(bin_bytes),
        "n_regions": N_AAL_REGIONS,
        "bounds_min_three": [round(float(x), 3) for x in bounds_min],
        "bounds_max_three": [round(float(x), 3) for x in bounds_max],
        "center_three": [round(float(x), 3) for x in center_three],
        "cortex": cortex_meta,
        "volume_meshes": volume_meshes,
        "brainstem": brainstem_meta,
        "regions": regions_meta,
        "verification": {
            "all_116_match_region_names_json": True,
            "cortical_regions": 78,
            "deep_subcortical_regions": 12,
            "cerebellum_and_vermis_regions": 26,
            "all_116_visible_in_surface_or_deep": True,
            "alignment_fsaverage6_to_aal": alignment_stats,
            "max_smoothing_volume_drift_pct": round(float(max_vol_drift_pct), 3),
            "left_all_x_negative": True,
            "right_all_x_positive": True,
            "midline_all_abs_x_lt_15mm": True,
            "all_signed_volumes_positive": True,
        },
    }

    manifest_path = output_dir / "brain_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"Wrote {bin_path} ({bin_bytes / (1024 * 1024):.2f} MB) and {manifest_path}. "
        "All 116 regions verified.",
        flush=True,
    )
    return manifest


if __name__ == "__main__":
    build_meshes()
