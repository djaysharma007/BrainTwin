"""Verification tests for the offline Part B anatomical 3D brain atlas."""

import json
from pathlib import Path

import numpy as np


def _signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def test_brain_manifest_matches_all_116_matrix_columns() -> None:
    reg_json = json.loads(Path("artifacts/region_names.json").read_text(encoding="utf-8"))
    manifest = json.loads(Path("frontend/public/brain/brain_manifest.json").read_text(encoding="utf-8"))
    bin_path = Path("frontend/public/brain") / manifest["binary_file"]
    assert bin_path.exists()
    buf = bin_path.read_bytes()
    assert len(buf) == manifest["binary_bytes"]

    assert manifest["n_regions"] == 116
    assert len(manifest["regions"]) == 116

    for col, (aal_idx, name) in enumerate(zip(reg_json["indices"], reg_json["names"])):
        r = manifest["regions"][col]
        assert r["column_index"] == col
        assert r["aal_index"] == str(aal_idx)
        assert r["name"] == name
        assert r["plain_name"] and "_" not in r["plain_name"]
        assert r["vertex_count"] > 0
        # Every region must be visible in Surface or Deep view
        assert ("surface" in r["visible_in"]) or ("deep" in r["visible_in"])
        # Side check in both MNI and Three.js coordinates
        if name.endswith("_L"):
            assert r["hemisphere"] == "Left"
            assert r["centroid_mni"][0] < 0 and r["centroid_three"][0] < 0
        elif name.endswith("_R"):
            assert r["hemisphere"] == "Right"
            assert r["centroid_mni"][0] > 0 and r["centroid_three"][0] > 0
        else:
            assert r["hemisphere"] == "Midline"
            assert abs(r["centroid_mni"][0]) < 15.0 and abs(r["centroid_three"][0]) < 15.0


def test_cortex_alignment_and_no_data_structures() -> None:
    manifest = json.loads(Path("frontend/public/brain/brain_manifest.json").read_text(encoding="utf-8"))
    buf = Path("frontend/public/brain/brain_assets.bin").read_bytes()

    for hemi_key in ("left", "right"):
        cm = manifest["cortex"][hemi_key]
        stats = manifest["verification"]["alignment_fsaverage6_to_aal"][hemi_key]
        assert stats["median_distance_mm"] < 2.0
        assert stats["unrestricted_same_hemi_agreement_pct"] > 97.0
        verts = np.frombuffer(buf, np.float32, cm["pos_float_count"], cm["pos_byte_offset"]).reshape(-1, 3)
        faces = np.frombuffer(buf, np.uint32, cm["idx_uint32_count"], cm["idx_byte_offset"]).reshape(-1, 3)
        labels = np.frombuffer(buf, np.int16, cm["label_int16_count"], cm["label_byte_offset"])
        assert np.isfinite(verts).all()
        assert _signed_volume(verts, faces) > 0
        # Medial wall exists as no-data (-1)
        assert int(np.sum(labels < 0)) > 500
        # All painted cortical labels belong to valid 0..115 range and matching hemisphere
        painted = np.unique(labels[labels >= 0])
        expected_hemi = "Left" if hemi_key == "left" else "Right"
        assert len(painted) == 39
        for col in painted:
            assert manifest["regions"][int(col)]["hemisphere"] == expected_hemi

    # Brainstem must explicitly carry no data
    bs = manifest["brainstem"]
    assert bs["has_data"] is False
    assert bs["column_index"] is None
    assert bs["aal_index"] is None
    assert bs["plain_name"] == "Brainstem"
    bs_v = np.frombuffer(buf, np.float32, bs["pos_float_count"], bs["pos_byte_offset"]).reshape(-1, 3)
    bs_f = np.frombuffer(buf, np.uint32, bs["idx_uint32_count"], bs["idx_byte_offset"]).reshape(-1, 3)
    assert np.isfinite(bs_v).all() and _signed_volume(bs_v, bs_f) > 0

    # All 38 deep + cerebellar meshes are valid, smoothed, outward-oriented
    assert len(manifest["volume_meshes"]) == 38
    assert manifest["verification"]["max_smoothing_volume_drift_pct"] < 10.0
    for vm in manifest["volume_meshes"]:
        vv = np.frombuffer(buf, np.float32, vm["pos_float_count"], vm["pos_byte_offset"]).reshape(-1, 3)
        ff = np.frombuffer(buf, np.uint32, vm["idx_uint32_count"], vm["idx_byte_offset"]).reshape(-1, 3)
        assert np.isfinite(vv).all() and _signed_volume(vv, ff) > 0
