"""Neighborhood agreement is exact, ID-aligned, and independent of viewport bounds."""
from unittest.mock import patch

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from fastapi import HTTPException

from webapp.backend.app import main
from webapp.backend.app.neighborhood_agreement import neighborhood_agreement
from webapp.backend.app.store import Store


def test_shared_false_missing_and_effective_k():
    features = np.array([[0., 0.], [1., 0.], [2., 0.], [20., 0.]])
    xy = np.array([[0., 0.], [1., 0.], [20., 0.], [2., 0.]])
    result = neighborhood_agreement(features, xy, 0, 2)
    assert result["k"] == 2 and result["shared"] == 1
    points = {p["category"]: p for p in result["neighbors"]}
    assert points["shared"]["row"] == 1
    assert points["shared"]["source_rank"] == points["shared"]["map_rank"] == 1
    assert points["false"]["row"] == 3 and points["false"]["source_rank"] is None
    assert points["missing"]["row"] == 2 and points["missing"]["map_rank"] is None
    assert points["missing"]["map_distance"] == 20.
    assert neighborhood_agreement(features, xy, 0, 15)["shared"] == 3
    assert neighborhood_agreement(features[:1], xy[:1], 0, 15)["k"] == 0


def test_sparse_cosine_uses_source_distance_and_deterministic_ties():
    features = csr_matrix([[1., 0.], [10., 0.], [1., 1.], [0., 1.]])
    xy = np.array([[0., 0.], [10., 0.], [1., 0.], [2., 0.]])
    result = neighborhood_agreement(features, xy, 0, 1, "cosine")
    assert result["shared"] == 0
    assert [(p["category"], p["row"]) for p in result["neighbors"]] == [("false", 2), ("missing", 1)]
    assert result["neighbors"][1]["source_distance"] == pytest.approx(0.)
    duplicate = neighborhood_agreement(np.zeros((4, 2)), np.zeros((4, 2)), 1, 2)
    assert [p["row"] for p in duplicate["neighbors"]] == [0, 2]


def test_api_uses_local_feature_row_ids_and_original_map_coordinates(tmp_path):
    store = Store(tmp_path)
    ds = store.create_dataset("Agreement", "tabular", [{"id": str(i), "vector": [float(i), 0.]} for i in range(7)])
    local_rows = [1, 2, 4, 6]
    run = store.create_run(ds["id"], {"viewport_refit": {"rows": local_rows}, "estimator": {"metric": "euclidean"}}, "Local")
    directory = store.run_dir(run["id"])
    cp, fp = directory / "coordinates.npy", directory / "features.npy"
    xy = np.array([[0., 0.], [1., 0.], [20., 0.], [2., 0.]])
    np.save(cp, xy)
    np.save(fp, np.array([[0., 0.], [1., 0.], [2., 0.], [20., 0.]]))
    store.update_run(run["id"], status="succeeded", coordinate_path=str(cp), feature_path=str(fp))
    with patch.object(main, "store", store):
        result = main.run_neighborhood_agreement(run["id"], "1", 2)
        assert result["total"] == 4 and result["shared"] == 1 and result["metric"] == "euclidean"
        points = {p["category"]: p for p in result["neighbors"]}
        assert points["shared"]["id"] == "2"
        assert points["false"]["id"] == "6"
        assert points["missing"]["id"] == "4" and points["missing"]["x"] == 20.
        with pytest.raises(HTTPException) as exc:
            main.run_neighborhood_agreement(run["id"], "0", 2)
        assert exc.value.status_code == 404
        fp.unlink()
        with pytest.raises(HTTPException) as exc:
            main.run_neighborhood_agreement(run["id"], "1", 2)
        assert exc.value.status_code == 409
    np.testing.assert_array_equal(np.load(cp), xy)
