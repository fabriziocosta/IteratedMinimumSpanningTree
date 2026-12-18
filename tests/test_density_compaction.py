from unittest.mock import patch

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from imste import IteratedMinimumSpanningTreeEmbedder as IMSTE
from imste._density_compaction import compact_layout


def test_all_direct_edges_are_considered_and_only_sparse_points_move():
    X = np.arange(24, dtype=float).reshape(12, 2)
    xy = np.c_[np.linspace(0, 1, 12), np.zeros(12)]
    xy[0] = [20, 20]
    radii = np.array([1., 2., 9., 10., 8., 7., 2., 3., 2., 1., 2., 2.])
    edges = np.array([[3, 6], [3, 0], [2, 5], [4, 3], [5, 6]])
    with patch("imste._density_compaction.feature_radius", return_value=radii):
        out, considered, moved = compact_layout(
            X, xy, edges, .9, .25, metric="euclidean", random_state=1
        )
    assert (considered, moved) == (3, 2)
    np.testing.assert_allclose(out[3], .1 * xy[3] + .9 * xy[0])
    np.testing.assert_allclose(out[2], .1 * xy[2] + .9 * xy[5])
    np.testing.assert_array_equal(out[[0, 4, 5, 6]], xy[[0, 4, 5, 6]])


def test_none_skips_density_search_and_refit_resets_counts():
    X = np.random.default_rng(8).normal(size=(60, 4))
    opts = dict(n_msts=2, n_epochs=2, device="cpu", random_state=11)
    model = IMSTE(**opts, density_compaction=.9).fit(X)
    assert model.density_compaction_candidates_ == 15
    with patch("imste._density_compaction.feature_radius", side_effect=AssertionError("disabled")):
        model.set_params(density_compaction=None).fit(X)
        control = IMSTE(**opts).fit(X)
    assert model.density_compaction_moved_ == 0
    assert model.density_compaction_time_ == 0
    np.testing.assert_array_equal(model.embedding_, control.embedding_)


def test_sparse_graph_requires_reference_features_only_if_enabled():
    X = np.random.default_rng(8).normal(size=(24, 4))
    distances = np.linalg.norm(X[:, None] - X[None, :], axis=2)
    graph = csr_matrix(distances)
    opts = dict(n_msts=2, n_epochs=2, random_state=11, device="cpu")
    IMSTE(**opts).fit_graph(graph)
    model = IMSTE(**opts, density_compaction=.9)
    with pytest.raises(ValueError, match="requires init_features"):
        model.fit_graph(graph)
    model.fit_graph(graph, init_features=X)
    assert model.density_compaction_candidates_ == 6
    assert model.fit_graph_transform(graph, X=X).shape == (24, 2)
    assert model.density_compaction_candidates_ == 6


@pytest.mark.parametrize("params", [
    {"density_compaction": True}, {"density_compaction": 0}, {"density_compaction": 1.1},
    {"density_compaction_sparse_fraction": -0.1},
    {"density_compaction_sparse_fraction": 1.1},
    {"density_compaction": .9, "n_components": 3},
])
def test_invalid_settings(params):
    with pytest.raises(ValueError):
        IMSTE(**params).fit(np.arange(36.).reshape(12, 3))


def test_explorer_can_clear_strength_and_keeps_sparse_default():
    from webapp.backend.app.main import _fit_estimator_options, estimator_parameters

    fields = {row["name"]: row for row in estimator_parameters()}
    assert fields["density_compaction"]["kind"] == "float"
    assert fields["density_compaction"]["default"] is None
    assert fields["density_compaction_sparse_fraction"]["default"] == .25
    assert _fit_estimator_options({"density_compaction": None})["density_compaction"] is None
