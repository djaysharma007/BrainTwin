"""API tests against real artifacts, covering endpoints, alpha=0 exactness, errors, and latency."""

import json
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.main import create_app


def _client() -> TestClient:
    return TestClient(create_app(Path("artifacts")))


def test_list_subjects_returns_test_split_only() -> None:
    split = json.loads(Path("artifacts/split.json").read_text(encoding="utf-8"))
    expected_ids = set(split["test"])
    with _client() as client:
        resp = client.get("/subjects")
        assert resp.status_code == 200
        data = resp.json()
        assert data["count"] == len(expected_ids)
        returned_ids = {s["subject_id"] for s in data["subjects"]}
        assert returned_ids == expected_ids
        assert "autistic" in {s["diagnosis"] for s in data["subjects"]}
        assert "typical" in {s["diagnosis"] for s in data["subjects"]}


def test_connectivity_returns_symmetric_116_matrix_and_names() -> None:
    with _client() as client:
        sid = client.get("/subjects").json()["subjects"][0]["subject_id"]
        resp = client.get(f"/subjects/{sid}/connectivity")
        assert resp.status_code == 200
        data = resp.json()
        assert data["value_scale"] == "pearson_r"
        assert len(data["region_names"]) == 116
        mat = np.asarray(data["matrix"], dtype=np.float64)
        assert mat.shape == (116, 116)
        assert np.allclose(mat, mat.T)
        assert np.allclose(np.diag(mat), 1.0)
        assert np.all(mat >= -1.0) and np.all(mat <= 1.0)


def test_unknown_and_non_test_subject_return_404() -> None:
    split = json.loads(Path("artifacts/split.json").read_text(encoding="utf-8"))
    train_id = split["train"][0]
    with _client() as client:
        assert client.get("/subjects/does-not-exist/connectivity").status_code == 404
        assert client.post("/subjects/does-not-exist/simulate", json={"alpha": 0.5}).status_code == 404
        assert client.get(f"/subjects/{train_id}/connectivity").status_code == 404
        assert client.post(f"/subjects/{train_id}/simulate", json={"alpha": 0.5}).status_code == 404


def test_invalid_alpha_returns_422() -> None:
    with _client() as client:
        sid = client.get("/subjects").json()["subjects"][0]["subject_id"]
        for payload in ({"alpha": -0.01}, {"alpha": 1.01}, {"alpha": 2}, {"alpha": "bad"}, {}):
            resp = client.post(f"/subjects/{sid}/simulate", json=payload)
            assert resp.status_code == 422, f"Expected 422 for {payload}, got {resp.status_code}"


def test_simulation_at_zero_returns_exact_original() -> None:
    with _client() as client:
        sid = client.get("/subjects").json()["subjects"][0]["subject_id"]
        resp = client.post(f"/subjects/{sid}/simulate", json={"alpha": 0})
        assert resp.status_code == 200
        data = resp.json()
        assert data["disclaimer"] == "Model-generated hypothesis. Not a diagnosis or a treatment prediction."
        orig = np.asarray(data["original_matrix"], dtype=np.float64)
        sim = np.asarray(data["simulated_matrix"], dtype=np.float64)
        diff = np.asarray(data["difference_matrix"], dtype=np.float64)
        assert np.array_equal(orig, sim)
        assert np.all(diff == 0.0)
        assert len(data["top_changes"]) == 20
        assert all(c["delta_r"] == 0.0 for c in data["top_changes"])
        assert data["reference_group"]["count"] >= 20
        assert data["reference_group"]["age_window_years"] >= 3


def test_simulation_direction_and_latency_under_one_second() -> None:
    with _client() as client:
        sid = client.get("/subjects").json()["subjects"][0]["subject_id"]
        t0 = time.perf_counter()
        r0 = client.post(f"/subjects/{sid}/simulate", json={"alpha": 0.0})
        r05 = client.post(f"/subjects/{sid}/simulate", json={"alpha": 0.5})
        r1 = client.post(f"/subjects/{sid}/simulate", json={"alpha": 1.0})
        elapsed_per_call = (time.perf_counter() - t0) / 3.0

        assert r0.status_code == 200
        assert r05.status_code == 200
        assert r1.status_code == 200
        assert elapsed_per_call < 1.0, f"Average simulation took {elapsed_per_call:.3f}s (target < 1.0s)"

        d0 = r0.json()["summary"]["latent_distance_after"]
        d05 = r05.json()["summary"]["latent_distance_after"]
        d1 = r1.json()["summary"]["latent_distance_after"]
        assert d1 < d05 < d0 or (d0 == 0.0 and d05 == 0.0 and d1 == 0.0)
        assert np.isclose(d1, 0.0, atol=1e-6)


def test_report_endpoint_contains_all_evaluation_sections() -> None:
    with _client() as client:
        resp = client.get("/report")
        assert resp.status_code == 200
        data = resp.json()
        assert "baselines" in data and "cvae" in data
        assert "site_prediction" in data["baselines"]
        assert "pre_combat" in data["baselines"]["site_prediction"]
        assert "post_combat" in data["baselines"]["site_prediction"]
        assert "split_summary" in data["baselines"]
        assert "training_curves" in data["cvae"]
        assert "simulation_at_zero" in data["cvae"]
        assert "simulation_direction" in data["cvae"]
        assert "control_comparison" in data["cvae"]
        assert "fingerprinting_half1_to_half2" in data["cvae"]
