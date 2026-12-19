from unittest.mock import patch

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from imste import IteratedMinimumSpanningTreeEmbedder as IMSTE
from imste._neighbor_repair import centroid_repair, feature_neighbors, layout_neighbors, mutual_links


def test_only_stray_with_connected_anchors_moves_to_the_centroid():
    xy = np.array([[0., 0.], [2., 0.], [8., 0.], [10., 0.], [11., 0.]])
    original = np.array([[1, 2], [0, 2], [0, 1], [0, 2], [0, 2]])
    projected = np.array([[1, 3], [0, 3], [3, 4], [2, 4], [2, 3]])
    with patch("imste._neighbor_repair.feature_neighbors", return_value=original),          patch("imste._neighbor_repair.layout_neighbors", return_value=projected):
        fixed, n = centroid_repair(xy, xy, k=2, min_mutual=2, metric="euclidean", random_state=0)
    assert n == 1
    np.testing.assert_array_equal(fixed, np.array([[0.,0.], [2.,0.], [1.,0.], [10.,0.], [11.,0.]]))

    disconnected = projected.copy()
    disconnected[0] = [3, 4]
    with patch("imste._neighbor_repair.feature_neighbors", return_value=original),          patch("imste._neighbor_repair.layout_neighbors", return_value=disconnected):
        fixed, n = centroid_repair(xy, xy, k=2, min_mutual=2, metric="euclidean", random_state=0)
    assert n == 0
    np.testing.assert_array_equal(fixed, xy)


def test_layout_top_k_ties_have_a_deterministic_order_and_exclude_self():
    xy = np.array([[0.,0.], [0.,0.], [0.,0.], [0.,0.], [1.,0.]])
    np.testing.assert_array_equal(layout_neighbors(xy, 2), [[1,2], [0,2], [0,1], [0,1], [0,1]])
    np.testing.assert_array_equal(layout_neighbors(xy, 4)[0], [1,2,3,4])
    np.testing.assert_array_equal(layout_neighbors(xy.astype(np.float32), 2), layout_neighbors(xy, 2))
    assert mutual_links(np.array([[1],[0],[1]])) == [{1},{0},set()]
    for features in (xy, csr_matrix(xy)):
        got = feature_neighbors(features, 2, "euclidean", 0)
        assert not np.any(got == np.arange(len(xy))[:, None])


def test_default_runs_after_compaction_and_off_skips_computation():
    x = np.random.default_rng(3).normal(size=(28, 4))
    model = IMSTE(n_epochs=2, n_msts=2, device="cpu")
    with patch("imste._neighbor_repair.centroid_repair", side_effect=lambda X, xy, **kw: (xy, 7)) as repair:
        model.fit(x)
        assert model.density_compaction_candidates_ == len(x)
        assert model.neighbor_repair_moved_ == 7
        assert repair.call_args.kwargs["k"] == 5
        assert repair.call_args.kwargs["min_mutual"] == 2
        np.testing.assert_array_equal(repair.call_args.args[1], model.embedding_)
    with patch("imste._neighbor_repair.centroid_repair", side_effect=AssertionError("must skip")):
        model.set_params(neighbor_repair=False).fit(x)
        assert model.neighbor_repair_time_ == 0 and model.neighbor_repair_moved_ == 0
        model.set_params(neighbor_repair=True, n_components=3).fit(x)
        assert model.neighbor_repair_time_ == 0


@pytest.mark.parametrize("opts", [
    {"neighbor_repair": 1}, {"neighbor_repair_neighbors": 2.5},
    {"neighbor_repair_min_mutual": 1}, {"neighbor_repair_min_mutual": 6},
])
def test_invalid_repair_parameters(opts):
    with pytest.raises(ValueError):
        IMSTE(**opts).fit(np.arange(32.).reshape(8, 4))


def test_explorer_defaults_and_validation():
    from fastapi import HTTPException
    from webapp.backend.app.main import estimator_parameters, _fit_estimator_options

    defaults = {p["name"]: p["default"] for p in estimator_parameters()}
    expected = {"neighbor_repair": True, "neighbor_repair_neighbors": 5, "neighbor_repair_min_mutual": 2}
    assert {key: defaults[key] for key in expected} == expected
    assert {key: _fit_estimator_options({})[key] for key in expected} == expected
    assert not _fit_estimator_options({"neighbor_repair": False})["neighbor_repair"]
    with pytest.raises(HTTPException):
        _fit_estimator_options({"neighbor_repair_min_mutual": 6})
